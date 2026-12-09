"""Unit tests for Option A calibration hardening (C1 fresh_mask, C3 G1/G2 freeze padding,
C4 pause/HMD-age parity, C5 Rao-score + I_AUTOCAL_VERIFIED_MASK handoff, and 8T !has_waist arms).

Invariant: Pure-logic Tier 1 parallel-safe unit tests (zero shared mutable state, 1 thread, < 100 MB RAM).
"""
from __future__ import annotations

import math
import numpy as np

from shark_py.io.calib_eval import create_calib_rig, raw_default_offsets, _set_tracker_pose, _set_imu_tracker
from shark_py.shark.calib_first_time_setup import FirstTimeSetupCalibrator
from shark_py.shark.calib_mounting import ContinuousMountingCalibrator, MountingResult, SolveOutcome
from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator
from shark_py.shark.calib_unified import solve_unified_calibration
from shark_py.shark.calib_unified_map import StateLayout, _build_box_bounds
from shark_py.shark.calib_unified_s012 import preprocess_capture
from shark_py.shark.calib_unified_s012_kernels import prep_ctrl_pos
from shark_py.shark.calib_unified_types import (
    ARM_KSTA_LB,
    ARM_KSTA_UB,
    BONE_LOWER_ARM,
    BONE_SHOULDERS_DISTANCE,
    BONE_SHOULDERS_WIDTH,
    BONE_UPPER_ARM,
    CaptureInput,
    DEFAULT_BONES13_M,
    MAX_BODY_SLOTS,
    SLOT_L_UA,
    SLOT_R_UA,
    SLOT_WAIST,
    SolveConfig,
    StrapFitCode,
    StrapPriorFitReport,
)
from shark_py.shark.ik_heading_manager import IkHeadingManager
from shark_py.shark.otpe import (
    ALL_EDGES,
    EB_GREEN,
    EB_WARM,
    I_AUTOCAL_VERIFIED_MASK,
    OnlineTrackerPositionEstimator,
)
from shark_py.slimevr.math_quat import Quaternion
from shark_py.tests import _wave3_fixtures as fx


def test_c1_fresh_mask_rejects_10s_frozen_stale_tracker() -> None:
    """C1: A 10 s stale/frozen IMU (conn=1, fresh=0) is masked out of imu_ok and accel binning."""
    n = 1200  # 30 s @ 40 Hz
    k = 9
    t = np.arange(n, dtype=np.float64) * 0.025
    hmd_pos = np.zeros((n, 3), dtype=np.float64)
    hmd_pos[:, 1] = 1.60 + 0.05 * np.sin(2.0 * math.pi * 0.3 * t)
    hmd_rot = np.zeros((n, 4), dtype=np.float64)
    hmd_rot[:, 0] = 1.0
    q_raw = np.zeros((n, k, 4), dtype=np.float64)
    q_raw[:, :, 0] = 1.0
    a_raw = np.zeros((n, k, 3), dtype=np.float64)
    # Give slot 5 (L_SH) active motion, then freeze it stale for 10 s [400..800) with bogus DC accel
    ang = 0.25 * np.sin(2.0 * math.pi * 0.5 * t)
    q_raw[:, :, 0] = np.cos(0.5 * ang)[:, None]
    q_raw[:, :, 1] = np.sin(0.5 * ang)[:, None]
    a_raw[:, :, 1] = 1.5 * np.sin(2.0 * math.pi * 0.8 * t)[:, None]
    a_raw[400:800, 5, :] = np.array((18.0, -14.0, 12.0), dtype=np.float64)

    conn_mask = np.full(n, (1 << k) - 1, dtype=np.int32)
    fresh_mask = conn_mask.copy()
    fresh_mask[400:800] &= ~(1 << 5)  # 10 s RF freeze on slot 5 while conn=1

    cap = CaptureInput(
        n_frames=n,
        k_slots=k,
        t_sec=t,
        hmd_pos=hmd_pos,
        hmd_rot=hmd_rot,
        conn_mask=conn_mask,
        fresh_mask=fresh_mask,
        conn_per_slot=None,
        fresh_per_slot=None,
        q_raw=q_raw,
        a_raw=a_raw,
        quat_order="wxyz",
    )
    cfg = SolveConfig(fixed_bone_lengths=True, initial_bone_lengths_m=DEFAULT_BONES13_M.copy())
    proc = preprocess_capture(cap, cfg)
    assert proc is not None
    ok5 = proc.imu_ok[5]
    assert ok5 is not None
    # Interior of [10.0 s .. 20.0 s] must be strictly masked False on slot 5, while slot 6 stays True
    mid = (proc.t_sec >= 10.5) & (proc.t_sec <= 19.5)
    assert int(np.count_nonzero(mid)) > 100
    assert not bool(np.any(ok5[mid])), "Stale frozen frames (conn=1, fresh=0) leaked into imu_ok!"
    assert proc.imu_ok[6] is not None and bool(np.all(proc.imu_ok[6][mid]))
    # Bogus DC accel during stale window must not contaminate a_filt on valid frames
    a5 = proc.a_filt[5]
    assert a5 is not None
    assert float(np.max(np.abs(a5[ok5]))) < 6.0


def test_c3_controller_freeze_onset_and_unfreeze_snap_padding() -> None:
    """C3: Bit-identical controller freeze masks onset u-2..u-1 and pads unfreeze snap transitions."""
    n = 240  # 6.0 s @ 40 Hz
    fs = 40.0
    t = np.arange(n, dtype=np.float64) / fs
    near_idx = np.arange(n, dtype=np.int32)
    gap_ok = np.ones(n, dtype=np.bool_)
    y_step_corr = np.zeros(n, dtype=np.float64)
    hh = np.ones(n, dtype=np.bool_)
    hmd_pos = np.zeros((n, 3), dtype=np.float64)
    hmd_pos[:, 1] = 1.60

    hp = np.zeros((n, 3), dtype=np.float64)
    hp[:, 0] = -0.35 + 0.15 * np.sin(2.0 * math.pi * 0.6 * t)
    hp[:, 1] = 1.25 + 0.10 * np.cos(2.0 * math.pi * 0.5 * t)
    hp[:, 2] = -0.35
    # Inject a 1.0 s bit-identical freeze [80..120), followed by a 0.65 m unfreeze snap at u=120
    hp[80:120] = hp[80]
    hp[120:, 0] += 0.35
    hp[120:, 1] -= 0.25

    work3 = np.zeros((n, 3), dtype=np.float64)
    valid_u = np.zeros(n, dtype=np.bool_)
    filt_valid_u = np.zeros(n, dtype=np.bool_)
    coreset_valid_u = np.zeros(n, dtype=np.bool_)

    rc = prep_ctrl_pos(
        t, t, near_idx, gap_ok, y_step_corr, hh, hp, hmd_pos, hmd_pos, 0, n, fs,
        work3, valid_u, filt_valid_u, coreset_valid_u,
    )
    assert rc == 1
    # Freeze onset frames (81, 82) + frozen interior [83..119] must be False in valid_u
    assert not bool(np.any(valid_u[81:120])), "Freeze onset prefix leaked into valid_u!"
    # Transition padding (+/-5 frames @ 40 Hz) must mask both freeze entry and unfreeze exit in coreset_valid_u
    assert not bool(np.any(coreset_valid_u[77:125])), "Unpadded freeze entry/exit leaked into coreset_valid_u!"
    # Clean distant regions must remain valid
    assert bool(np.all(coreset_valid_u[10:70]))
    assert bool(np.all(coreset_valid_u[135:230]))


def test_c4_pause_and_stale_hmd_gate_proportions_and_first_time_setup() -> None:
    """C4: pause_tracking, stale HMD (>100 ms), zero quat, compacted interval preservation, and manager routing."""
    rig = create_calib_rig(raw_default_offsets(), False, False, True)
    mgr = IkHeadingManager(rig.skel, startBackgroundWorker=False)
    try:
        ns0 = 10_000_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 0.0, ns0)
        for imu in rig.imus:
            _set_imu_tracker(imu, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0, ns0)

        pcal = PhysicsProportionsCalibrator()
        pcal.startCapture()
        fts = FirstTimeSetupCalibrator()
        fts.start(rig.skel)
        mcal = ContinuousMountingCalibrator()
        mcal.start(ns0)
        # Advance mcal past SETTLING_SEC (1.0 s) into STANDING so it ingests live samples
        ns_settle = ns0 + 1_100_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 0.0, ns_settle)
        for imu in rig.imus:
            _set_imu_tracker(imu, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0, ns_settle)
        mcal.tickFromSkeleton(rig.skel, ns_settle)

        # 1) Normal live tick accepted across all 3 calibrators
        ns_live = ns_settle + 25_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 0.0, ns_live)
        for imu in rig.imus:
            _set_imu_tracker(imu, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0, ns_live)
        pcal.captureTickFromSkeleton(rig.skel, ns_live)
        fts.captureTickFromSkeleton(rig.skel, ns_live)
        mcal.tickFromSkeleton(rig.skel, ns_live)
        assert pcal.capBuf.count == 1
        assert fts._cap_buf is not None and fts._cap_buf.count == 1
        assert mcal._st_cnt == 1
        assert pcal.hasLivePrev is True
        assert pcal.captureHelper._has_last_sample is True
        assert fts._capture_helper._has_last_sample is True
        assert mcal._helper._has_last_sample is True

        # Simulate prior 100 Hz compaction (min_sample_interval_ns = 10 ms) before pause
        pcal.captureHelper.double_sample_interval()
        fts._capture_helper.double_sample_interval()
        mcal._helper.double_sample_interval()
        assert pcal.captureHelper.min_sample_interval_ns == 10_000_000
        assert fts._capture_helper.min_sample_interval_ns == 10_000_000
        assert mcal._helper.min_sample_interval_ns == 10_000_000

        # 2) pause_tracking=True dropped cleanly, resets tick state, and preserves compacted interval
        ns1 = ns_live + 25_000_000
        rig.skel.pause_tracking = True
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 0.0, ns1)
        pcal.captureTickFromSkeleton(rig.skel, ns1)
        fts.captureTickFromSkeleton(rig.skel, ns1)
        mcal.tickFromSkeleton(rig.skel, ns1)
        assert pcal.capBuf.count == 1
        assert fts._cap_buf.count == 1
        assert mcal._st_cnt == 1
        assert pcal.hasLivePrev is False
        assert pcal.captureHelper._has_last_sample is False
        assert int(fts._st_i[0]) == 0
        assert fts._capture_helper._has_last_sample is False
        assert mcal._helper._has_last_sample is False
        assert pcal.captureHelper.min_sample_interval_ns == 10_000_000
        assert fts._capture_helper.min_sample_interval_ns == 10_000_000
        assert mcal._helper.min_sample_interval_ns == 10_000_000

        # 3) Stale HMD (>100 ms age) dropped cleanly across all 3 calibrators
        rig.skel.pause_tracking = False
        ns2 = ns1 + 25_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 150.0, ns2)
        pcal.captureTickFromSkeleton(rig.skel, ns2)
        fts.captureTickFromSkeleton(rig.skel, ns2)
        mcal.tickFromSkeleton(rig.skel, ns2)
        assert pcal.capBuf.count == 1
        assert fts._cap_buf.count == 1
        assert mcal._st_cnt == 1

        # 4) Degenerate zero-norm HMD quaternion dropped cleanly across all 3 calibrators
        ns2b = ns2 + 25_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 0.0, 0.0, 0.0, 0.0, True, 2.0, ns2b)
        pcal.captureTickFromSkeleton(rig.skel, ns2b)
        fts.captureTickFromSkeleton(rig.skel, ns2b)
        mcal.tickFromSkeleton(rig.skel, ns2b)
        assert pcal.capBuf.count == 1
        assert fts._cap_buf.count == 1
        assert mcal._st_cnt == 1

        # 5) Fresh live HMD resumes capture cleanly
        ns3 = ns2b + 25_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 5.0, ns3)
        for imu in rig.imus:
            _set_imu_tracker(imu, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0, ns3)
        pcal.captureTickFromSkeleton(rig.skel, ns3)
        fts.captureTickFromSkeleton(rig.skel, ns3)
        mcal.tickFromSkeleton(rig.skel, ns3)
        assert pcal.capBuf.count == 2
        assert fts._cap_buf.count == 2
        assert mcal._st_cnt == 2

        # 6) IkHeadingManager.pre_update_pose routes pause & stale HMD cleanly to all 3 calibrators
        ns_m0 = ns3 + 100_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 0.0, ns_m0)
        for imu in rig.imus:
            _set_imu_tracker(imu, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0, ns_m0)
        mgr.mounting.start(ns_m0)
        mgr.proportions.startCapture()
        mgr.first_time_setup.start(rig.skel)
        ns_m1 = ns_m0 + 1_100_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 0.0, ns_m1)
        for imu in rig.imus:
            _set_imu_tracker(imu, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0, ns_m1)
        mgr.pre_update_pose(ns_m1)  # transitions mounting SETTLING -> STANDING
        ns_m2 = ns_m1 + 25_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 0.0, ns_m2)
        for imu in rig.imus:
            _set_imu_tracker(imu, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0, ns_m2)
        mgr.pre_update_pose(ns_m2)
        m_cnt = mgr.mounting._st_cnt
        p_cnt = mgr.proportions.capBuf.count
        f_cnt = mgr.first_time_setup._cap_buf.count if mgr.first_time_setup._cap_buf is not None else 0
        assert m_cnt >= 1 and p_cnt >= 1 and f_cnt >= 1

        # Stale HMD through pre_update_pose triggers pause/outage on all 3 without ingesting
        ns_m3 = ns_m2 + 25_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 150.0, ns_m3)
        mgr.pre_update_pose(ns_m3)
        assert mgr.mounting._st_cnt == m_cnt
        assert mgr.proportions.capBuf.count == p_cnt
        assert mgr.first_time_setup._cap_buf is not None and mgr.first_time_setup._cap_buf.count == f_cnt
        assert mgr.proportions.hasLivePrev is False
        assert mgr.proportions.captureHelper._has_last_sample is False
        assert int(mgr.first_time_setup._st_i[0]) == 0
        assert mgr.mounting._helper._has_last_sample is False

        # Pause through set_paused_for_tracking + skeleton.pause_tracking drops ticks cleanly
        rig.skel.pause_tracking = True
        mgr.set_paused_for_tracking(True)
        ns_m4 = ns_m3 + 25_000_000
        _set_tracker_pose(rig.head, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, True, 0.0, ns_m4)
        mgr.pre_update_pose(ns_m4)
        assert mgr.mounting._st_cnt == m_cnt
        assert mgr.proportions.capBuf.count == p_cnt
        assert mgr.first_time_setup._cap_buf.count == f_cnt
        rig.skel.pause_tracking = False
        mgr.set_paused_for_tracking(False)
        mgr.on_unpause_tracking()
    finally:
        mgr.shutdown()
        rig.mgr.shutdown()


def test_c5_merge_outcome_hands_off_verified_mask_and_gates_unconfident_endpoints() -> None:
    """C5: Shared merge helper sets I_AUTOCAL_VERIFIED_MASK, gates unconfident endpoints,
    and handles preserve_cold_warm_start=True safely on both cold and trusted EB_GREEN OTPEs."""
    rig = create_calib_rig(raw_default_offsets(), False, False, True, with_otpe=True)
    try:
        otpe: OnlineTrackerPositionEstimator = rig.otpe
        otpe.set_active_topology(True, True, True)
        otpe.set_nominal_priors_from_skeleton(rig.skel)

        def _mk_outcome(
            conf_arr: np.ndarray,
            st_arr: np.ndarray,
            gam_arr: np.ndarray,
            u_res_map: dict[str, np.ndarray],
            vmask_in: int = 0,
        ) -> SolveOutcome:
            rep = StrapPriorFitReport(
                status_code=st_arr,
                strap_gamma=gam_arr,
                min_comp_gamma=np.full(9, 0.60, dtype=np.float64),
                d_eff=np.full(9, 5.0, dtype=np.float64),
                rel_rms_prior=np.zeros(9, dtype=np.float64),
                rel_rms_map=np.zeros(9, dtype=np.float64),
                du_max_m=np.zeros(9, dtype=np.float64),
                t2_score=np.zeros(9, dtype=np.float64),
                t2_crit=np.full(9, 10.0, dtype=np.float64),
                verified_mask=vmask_in,
                shifted_mask=0,
                u_resolved=u_res_map,
            )
            return SolveOutcome(
                valid=True,
                standLocked=True,
                qRawStand=[Quaternion.IDENTITY] * 9,
                hmdYawStandRad=0.0,
                phiRad=np.zeros(9, dtype=np.float64),
                peakTiltDeg=np.full(9, 40.0, dtype=np.float64),
                planarity=np.ones(9, dtype=np.float64),
                confident=conf_arr,
                connected=np.ones(9, dtype=np.bool_),
                mermaidRefined=False,
                mermaidDeltaDeg=np.zeros(9, dtype=np.float64),
                walkFwdSamples=0,
                result=MountingResult(8, 9, ["RIGHT_LOWER_LEG"], False, "test"),
                solvedStrapWarmStart=u_res_map,
                solvedStrapGamma=gam_arr,
                rawSlotForCanonical=np.arange(11, dtype=np.int32),
                strapFitStatus=st_arr,
                strapVerifiedMask=vmask_in,
                strapShiftedMask=0,
                strapFitReport=rep,
            )

        # 1) E0..E4 confident & CONVERGED_SOLVE, slot 6 (R_SH) unconfident -> E5 blocked
        conf = np.ones(9, dtype=np.bool_)
        conf[6] = False
        st = np.full(9, int(StrapFitCode.COLD_UNOBSERVED), dtype=np.int32)
        u_res = {}
        gam = np.zeros(9, dtype=np.float64)
        for e in range(6):
            st[e] = int(StrapFitCode.CONVERGED_SOLVE)
            gam[e] = 0.85
            u_res[ALL_EDGES[e].name] = np.array(otpe.state.u_nominal[e], dtype=np.float64, copy=True)
        out = _mk_outcome(conf, st, gam, u_res, vmask_in=0x3F)
        ContinuousMountingCalibrator.merge_otpe_warm_start_from_outcome(
            otpe, rig.skel, out, u_res, roles_swapped=False,
        )
        vmask = int(otpe.state.i64[I_AUTOCAL_VERIFIED_MASK])
        assert (vmask & 0x1F) == 0x1F, f"Expected E0..E4 verified in I_AUTOCAL_VERIFIED_MASK, got {bin(vmask)}"
        assert (vmask & (1 << 5)) == 0, "Unconfident endpoint R_SH must block E5 from I_AUTOCAL_VERIFIED_MASK!"

        # 2a) preserve_cold_warm_start=True on COLD_UNOBSERVED with cold OTPE preserves warm-start load
        otpe_cold = OnlineTrackerPositionEstimator()
        otpe_cold.set_active_topology(True, True, True)
        otpe_cold.set_nominal_priors_from_skeleton(rig.skel)
        u_cold_e0 = np.array(otpe_cold.state.u_nominal[0], dtype=np.float64, copy=True)
        u_cold_e0[0] += 0.015
        u_cold_e0[2] += 0.010
        st_cold = np.full(9, int(StrapFitCode.COLD_UNOBSERVED), dtype=np.int32)
        gam_cold = np.full(9, 0.30, dtype=np.float64)
        ws_cold = {ALL_EDGES[0].name: u_cold_e0.copy()}
        out_cold = _mk_outcome(np.ones(9, dtype=np.bool_), st_cold, gam_cold, ws_cold, vmask_in=0)
        ContinuousMountingCalibrator.merge_otpe_warm_start_from_outcome(
            otpe_cold, rig.skel, out_cold, ws_cold, roles_swapped=False, preserve_cold_warm_start=True,
        )
        assert otpe_cold.is_edge_warm_trusted(0), "Cold OTPE must still load warm-start under preserve_cold_warm_start=True"
        assert np.allclose(otpe_cold.state.u_hat[0], u_cold_e0, atol=1e-9)
        assert int(otpe_cold.state.i64[I_AUTOCAL_VERIFIED_MASK]) == 0

        # 2b) preserve_cold_warm_start=True on COLD_UNOBSERVED with trusted EB_GREEN OTPE (prior_valid_mask=0)
        # must protect the existing EB_GREEN strap from overwrite by an under-observed vector
        otpe_green = OnlineTrackerPositionEstimator()
        otpe_green.set_active_topology(True, True, True)
        otpe_green.set_nominal_priors_from_skeleton(rig.skel)
        otpe_green.capture_current_mount_rot_fix(rig.skel)
        u_trusted_e0 = np.array(otpe_green.state.u_nominal[0], dtype=np.float64, copy=True)
        u_trusted_e0[0] += 0.012
        u_trusted_e0[2] -= 0.011
        otpe_green.state.u_prior[0, :] = u_trusted_e0
        otpe_green.state.u_online_hat[0, :] = u_trusted_e0
        otpe_green.state.u_hat[0, :] = u_trusted_e0
        otpe_green.state.edge_b[EB_GREEN, 0] = True
        otpe_green.state.edge_b[EB_WARM, 0] = True

        u_noisy_e0 = np.array(otpe_green.state.u_nominal[0], dtype=np.float64, copy=True)
        u_noisy_e0[0] -= 0.020
        u_noisy_e0[2] += 0.022
        st_unobs = np.full(9, int(StrapFitCode.COLD_UNOBSERVED), dtype=np.int32)
        gam_high = np.full(9, 0.85, dtype=np.float64)
        ws_noisy = {ALL_EDGES[0].name: u_noisy_e0.copy()}
        out_unobs = _mk_outcome(np.ones(9, dtype=np.bool_), st_unobs, gam_high, ws_noisy, vmask_in=0)
        ContinuousMountingCalibrator.merge_otpe_warm_start_from_outcome(
            otpe_green, rig.skel, out_unobs, ws_noisy, roles_swapped=False, preserve_cold_warm_start=True,
        )
        assert otpe_green.is_edge_green(0), "Existing EB_GREEN edge must stay GREEN on COLD_UNOBSERVED"
        assert np.allclose(otpe_green.state.u_hat[0], u_trusted_e0, atol=1e-9), (
            "COLD_UNOBSERVED vector must not overwrite an existing trusted EB_GREEN strap!"
        )
    finally:
        rig.mgr.shutdown()


def test_8t_no_waist_with_arms_calib() -> None:
    """8T (!has_waist) with active upper arms & controllers runs Stage-1C + Stage-3B + Stage-4 cleanly."""
    slots_8t_arms = (0, 2, 3, 4, 5, 6, 7, 8)
    syn = fx.generate_ucst_synthetic_capture(
        seed=808,
        dur_sec=36.0,
        fs_hz=80.0,
        active_slots=slots_8t_arms,
        include_controllers=True,
        mount_mode="haar",
    )
    cfg = SolveConfig(
        fixed_bone_lengths=False,
        initial_bone_lengths_m=fx.UCST_DEFAULT_INIT_BONES_13.copy(),
    )
    res = solve_unified_calibration(syn.capture.to_capture_input(CaptureInput), cfg)
    assert res.solved, f"8T !has_waist with arms solve failed: {res.summary}"
    assert not bool(res.connected[SLOT_WAIST])
    assert bool(res.connected[SLOT_L_UA]) and bool(res.connected[SLOT_R_UA])
    assert res.arms_solved and res.arm_frames > 0
    assert 0.40 <= float(res.w6t) <= 0.92, f"Unexpected 8T !has_waist w6t={res.w6t}"
    for b_idx in (BONE_SHOULDERS_WIDTH, BONE_SHOULDERS_DISTANCE, BONE_UPPER_ARM, BONE_LOWER_ARM):
        val = float(res.bone_lengths_m[b_idx])
        assert math.isfinite(val) and val > 0.05, f"Non-finite/invalid arm bone[{b_idx}]={val}"
    assert abs(float(res.bone_lengths_m[BONE_UPPER_ARM]) - float(syn.true_bones_13[BONE_UPPER_ARM])) < 0.045
    assert abs(float(res.bone_lengths_m[BONE_LOWER_ARM]) - float(syn.true_bones_13[BONE_LOWER_ARM])) < 0.045


def test_ksta_bounds_preserved_when_drift_active() -> None:
    """_build_box_bounds keeps idx_arm_ksta in [0.91, 1.04] when drift_start is active."""
    active_slots = np.arange(9, dtype=np.int32)
    slot_pos = np.full(MAX_BODY_SLOTS, -1, dtype=np.int32)
    slot_pos[active_slots] = np.arange(9, dtype=np.int32)
    k = 9
    svf_edges = ((0, 1), (1, 2), (0, 3), (0, 4), (3, 5), (4, 6))
    n_u_vecs = 2 * len(svf_edges)
    knot_t = np.array((0.0, 20.0, 40.0, 60.0), dtype=np.float64)
    n_knots = int(knot_t.size)
    n_free_knots = n_knots - 1
    drift_slot_index = np.arange(k, dtype=np.int32)
    u_edges_start = 16 + 4 * k
    drift_start = u_edges_start + 3 * n_u_vecs
    drift_end = drift_start + k * n_free_knots
    idx_arm_ksta = drift_end
    n_params = drift_end + 1
    empty_i32 = np.zeros(0, dtype=np.int32)
    layout = StateLayout(
        active_slots=active_slots,
        slot_pos=slot_pos,
        svf_edges=svf_edges,
        has_waist=True,
        n_knots=n_knots,
        knot_t=knot_t,
        fixed_knot_idx=0,
        enable_drift=True,
        solve_bones=True,
        drift_slot_index=drift_slot_index,
        n_drift_slots=k,
        k=k,
        bones_start=0,
        bones_end=13,
        idx_floor=13,
        idx_psi0=14,
        idx_w6t=15,
        idx_arm_ksta=idx_arm_ksta,
        phi_start=16,
        dy_start=16 + k,
        dxz_start=16 + 2 * k,
        u_edges_start=u_edges_start,
        n_u_vecs=n_u_vecs,
        drift_start=drift_start,
        n_free_knots=n_free_knots,
        n_params=n_params,
        param_mask=np.zeros(n_params, dtype=np.int32),
        svf_edge_p=np.array([e[0] for e in svf_edges], dtype=np.int32),
        svf_edge_c=np.array([e[1] for e in svf_edges], dtype=np.int32),
        svf_edge_is_arm=np.zeros(len(svf_edges), dtype=np.bool_),
        arm_svf_slot_mask=0,
        has_hmd_arm_svf_edge=False,
        is_arm_param=np.zeros(n_params, dtype=np.bool_),
        body_idx=empty_i32,
        arm_idx=empty_i32,
        p_b=0,
        p_a=0,
        param_to_sub_idx=np.zeros(n_params, dtype=np.int32),
    )
    quarantined = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    for fixed_bones in (False, True):
        for splice_breaks in (False, True):
            lb, ub = _build_box_bounds(
                layout=layout,
                quarantined=quarantined,
                fault_detected_mask=0,
                y_floor_hint=0.0,
                y_ref_kin=0.0,
                has_splice_breaks=splice_breaks,
                fixed_bone_lengths=fixed_bones,
            )
            assert lb[idx_arm_ksta] == ARM_KSTA_LB == 0.91, (
                f"k_sta lb clobbered (fixed={fixed_bones}, splice={splice_breaks}): {lb[idx_arm_ksta]}"
            )
            assert ub[idx_arm_ksta] == ARM_KSTA_UB == 1.04, (
                f"k_sta ub clobbered (fixed={fixed_bones}, splice={splice_breaks}): {ub[idx_arm_ksta]}"
            )
            assert np.all(lb[drift_start:drift_end] < 0.0)
            assert np.all(ub[drift_start:drift_end] > 0.0)
