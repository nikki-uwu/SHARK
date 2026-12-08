"""Regression tests for Event C: resetYaw() <-> OnlineMountingEstimator seam.

Verifies:
1. cal_mode=False: latching OM_SF_YAW_COMP on yaw reset eliminates standing bone
   yaw jumps (0.00 deg) while preserving 3D knee hinge axes across 1 and 2
   consecutive yaw resets, in both 9T and 6T topologies and across AHR, K9,
   extended models, and AnalyticalSmoothSpine.
2. cal_mode=True: extra_yaw_offset_rad preserves 0.00 deg standing pose and 3D
   knee hinge without mutating tracker.yaw_reset_offset_rad and without
   latching OM_SF_YAW_COMP across 1 and 2 consecutive yaw resets.
3. Pause / recenter / unpause / needs_reset leave OM_SF_YAW_COMP intact.
4. Mounting reset, full reset, and load_saved_offsets_deg clear OM_SF_YAW_COMP.
5. Disabling OnlineMountingEstimator removes both m_hat and yaw_comp downstream.
6. Zone 1B walking torso observation includes OM_SF_YAW_COMP so post-reset
   walking does not falsely drive torso m_hat back to 0.

Pure ASCII (0 bytes > 127).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import numpy as np
import pytest

from shark_py.shark.ik_heading_manager import IkHeadingManager
from shark_py.shark.replay_loop_kernel import (
    _apply_heading_mount_njit,
    _fill_tick_fresh_njit,
    _recompute_pose_njit,
    _step_k9_pose_njit,
    _step_spine_pose_njit,
    _write_pose_njit,
)
from shark_py.shark.ik_math import vertical_yaw_rad_from_mat3
from shark_py.shark.online_mounting import (
    OM_CF_AH_ON,
    OM_CF_CAL_LOCK,
    OM_CF_SVF_OK,
    OM_SF_M_HAT,
    OM_SF_YAW_COMP,
    OnlineMountingEstimator,
    om_copy_yaw_comp_rad7_njit,
)
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigToggles
from shark_py.slimevr.math_quat import (
    DEG_TO_RAD,
    RAD_TO_DEG,
    qinv_s,
    qmul_s,
    qnorm_s,
    qrot_y_s,
    qto_mat3_s,
    wrap_deg,
)
from shark_py.slimevr.tracker import Tracker, TrackerPosition, TrackerStatus


_SLOTS_9T = (
    TrackerPosition.HIP,
    TrackerPosition.WAIST,
    TrackerPosition.CHEST,
    TrackerPosition.LEFT_UPPER_LEG,
    TrackerPosition.RIGHT_UPPER_LEG,
    TrackerPosition.LEFT_LOWER_LEG,
    TrackerPosition.RIGHT_LOWER_LEG,
)

_SLOTS_6T = (
    TrackerPosition.HIP,
    TrackerPosition.CHEST,
    TrackerPosition.LEFT_UPPER_LEG,
    TrackerPosition.RIGHT_UPPER_LEG,
    TrackerPosition.LEFT_LOWER_LEG,
    TrackerPosition.RIGHT_LOWER_LEG,
)

# Bone indices matching the 7 slots: HIP=7, WAIST=6, CHEST=5, L_TH=11, R_TH=12, L_SH=15, R_SH=16
_SLOT_BONE_IDX = (7, 6, 5, 11, 12, 15, 16)


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = abs(float(q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]))
    dot = min(1.0, max(0.0, dot))
    return 2.0 * math.acos(dot) * RAD_TO_DEG


def _bone_world_rot(skel: HumanSkeleton, bone_idx: int) -> np.ndarray:
    """Recover tracker-frame bone rotation R = bone_local_rot * inv(bone_rot_offset)."""
    lr = skel.bone_local_rot[bone_idx]
    ro = skel.bone_rot_offset[bone_idx]
    iw, ix, iy, iz = qinv_s(float(ro[0]), float(ro[1]), float(ro[2]), float(ro[3]))
    w, x, y, z = qmul_s(float(lr[0]), float(lr[1]), float(lr[2]), float(lr[3]), iw, ix, iy, iz)
    return np.array(qnorm_s(w, x, y, z), dtype=np.float64)


def _bone_yaw_deg(skel: HumanSkeleton, bone_idx: int) -> float:
    q = _bone_world_rot(skel, bone_idx)
    m9 = np.zeros(9, dtype=np.float64)
    qto_mat3_s(float(q[0]), float(q[1]), float(q[2]), float(q[3]), m9, 0)
    return float(vertical_yaw_rad_from_mat3(m9, 0) * RAD_TO_DEG)


def _build_rig(tmp_path: Path, is_6t: bool = False) -> tuple[HumanSkeleton, IkHeadingManager, Tracker, dict[int, Tracker]]:
    head = Tracker(id=0, name="HMD", position=TrackerPosition.HEAD, status=TrackerStatus.OK, is_hmd=True, has_pos=True, has_rot=True, allow_reset=False)
    head.set_pos(0.0, 1.65, 0.0)
    head.set_raw_rot(1.0, 0.0, 0.0, 0.0)

    positions = _SLOTS_6T if is_6t else _SLOTS_9T
    trackers = [head]
    slot_map: dict[int, Tracker] = {}
    t_num = 1
    for pos in positions:
        tr = Tracker(
            id=t_num,
            name=f"T{t_num}",
            position=pos,
            status=TrackerStatus.OK,
            is_imu=True,
            has_rot=True,
            has_acc=True,
            allow_reset=True,
            allow_mounting=True,
        )
        # Identity mount_ori so raw_rot == sensor world rotation directly in synthetic tests
        tr.mounting_orientation[:] = (1.0, 0.0, 0.0, 0.0)
        tr._sync_left_fix()
        trackers.append(tr)
        if pos == TrackerPosition.HIP:
            slot_map[0] = tr
        elif pos == TrackerPosition.WAIST:
            slot_map[1] = tr
        elif pos == TrackerPosition.CHEST:
            slot_map[2] = tr
        elif pos == TrackerPosition.LEFT_UPPER_LEG:
            slot_map[3] = tr
        elif pos == TrackerPosition.RIGHT_UPPER_LEG:
            slot_map[4] = tr
        elif pos == TrackerPosition.LEFT_LOWER_LEG:
            slot_map[5] = tr
        elif pos == TrackerPosition.RIGHT_LOWER_LEG:
            slot_map[6] = tr
        t_num += 1

    skel = HumanSkeleton(trackers)
    skel.set_toggle(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, True)
    skel.set_toggle(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, True)
    skel.set_toggle(SkeletonConfigToggles.EXTENDED_PELVIS_MODEL, True)
    mgr = IkHeadingManager(skel, configPath=tmp_path / "shark_cfg.json", startBackgroundWorker=False)
    skel.ik_heading_manager = mgr
    # Keep deterministic offline behavior: no leg tweaks modifying bones, disable constraints for exact rot checks
    skel.set_toggle(SkeletonConfigToggles.ENFORCE_CONSTRAINTS, False)
    return skel, mgr, head, slot_map


def _set_physical_pose(
    head: Tracker,
    slot_map: dict[int, Tracker],
    hmd_yaw_deg: float,
    mount_err_deg7: list[float],
    drift_deg7: list[float],
    pitch_deg7: list[float],
    now_ns: int,
) -> dict[int, np.ndarray]:
    """Set raw IMU rotations for true bone pose R_true = Ry(hmd_yaw) * Rx(pitch).

    Physical tracker has world yaw drift `-drift` and local mounting error `+m`:
      R_raw = Ry(-drift) * R_true * Ry(+m)
    so when left-compensated by Ry(+drift) and right-compensated by Ry(-m),
    R_true is recovered exactly.
    """
    qh = qrot_y_s(hmd_yaw_deg * DEG_TO_RAD)
    head.set_raw_rot(*qh)
    head.data_tick(now_ns)
    true_rots: dict[int, np.ndarray] = {}
    for s, tr in slot_map.items():
        qy = qrot_y_s(hmd_yaw_deg * DEG_TO_RAD)
        hx = 0.5 * pitch_deg7[s] * DEG_TO_RAD
        qx = (math.cos(hx), math.sin(hx), 0.0, 0.0)
        rt = qnorm_s(*qmul_s(*qy, *qx))
        true_rots[s] = np.array(rt, dtype=np.float64)
        qd = qrot_y_s(-drift_deg7[s] * DEG_TO_RAD)
        qm = qrot_y_s(mount_err_deg7[s] * DEG_TO_RAD)
        rm = qnorm_s(*qmul_s(*qmul_s(*qd, *rt), *qm))
        tr.set_raw_rot(*rm)
        tr.data_tick(now_ns)
    return true_rots


def _run_pose_tick(skel: HumanSkeleton, mgr: IkHeadingManager, now_ns: int) -> None:
    skel.update_transforms()
    mgr.apply_auto_heading_downstream(now_ns)
    skel.update_bones()


@pytest.mark.parametrize("is_6t", [False, True])
def test_reset_yaw_uncalibrated_zero_jump_and_knee_hinge_preserved(tmp_path: Path, is_6t: bool) -> None:
    skel, mgr, head, slot_map = _build_rig(tmp_path, is_6t=is_6t)
    try:
        mgr._sync_calibrated_mounting_mode(False)
        mount_err = [9.0, -7.0, 11.0, -10.5, 13.0, -8.2, 17.85]
        if is_6t:
            mount_err[1] = 0.0
        zero7 = [0.0] * 7
        now_ns = 1_000_000_000

        # Initial full reset while standing straight at yaw=0 with true mounting error already on straps
        _set_physical_pose(head, slot_map, 0.0, mount_err, zero7, zero7, now_ns)
        skel.reset_trackers_full()
        # Simulate that OM has converged to the exact mounting offsets m_hat = mount_err
        mgr.online_mounting.set_offsets_deg_for_test(mount_err)

        # Consecutive yaw resets #1 (heading=+35 deg, with drift) and #2 (heading=-50 deg, with new drift)
        for idx, (hmd_yaw, drift) in enumerate(
            [
                (35.0, [6.0, -5.0, 8.0, -12.0, 14.0, -9.0, 16.0]),
                (-50.0, [-11.0, 9.0, -7.0, 15.0, -13.0, 10.0, -18.0]),
            ]
        ):
            now_ns += 20_000_000
            # Stand straight facing hmd_yaw and trigger reset_trackers_yaw()
            true_stand = _set_physical_pose(head, slot_map, hmd_yaw, mount_err, drift, zero7, now_ns)
            skel.reset_trackers_yaw()

            # yaw_comp must equal m_hat (not doubled on reset #2!)
            for s in slot_map:
                assert abs(mgr.online_mounting.get_yaw_comp_rad(s) * RAD_TO_DEG - mount_err[s]) < 1e-6
                assert abs(mgr.get_downstream_yaw_rad_for_tracker(slot_map[s]) * RAD_TO_DEG - mount_err[s]) < 1e-6

            _run_pose_tick(skel, mgr, now_ns)
            for s in slot_map:
                b_idx = _SLOT_BONE_IDX[s]
                yaw_err = abs(wrap_deg(_bone_yaw_deg(skel, b_idx) - hmd_yaw))
                assert yaw_err < 1e-3, f"reset #{idx+1} slot {s} standing jump {yaw_err:.4f} deg"
                rot_err = _quat_angle_deg(_bone_world_rot(skel, b_idx), true_stand[s])
                assert rot_err < 1e-3, f"reset #{idx+1} slot {s} standing 3D err {rot_err:.4f} deg"

            # Now bend both knees (+55 deg thigh, -65 deg shin) and verify 3D knee hinge axis is preserved!
            now_ns += 20_000_000
            pitches = [0.0, 0.0, 0.0, 55.0, 50.0, -65.0, -60.0]
            true_bent = _set_physical_pose(head, slot_map, hmd_yaw, mount_err, drift, pitches, now_ns)
            _run_pose_tick(skel, mgr, now_ns)
            for s in (3, 4, 5, 6):
                b_idx = _SLOT_BONE_IDX[s]
                rot_err = _quat_angle_deg(_bone_world_rot(skel, b_idx), true_bent[s])
                assert rot_err < 1e-3, f"reset #{idx+1} slot {s} bent-knee 3D err {rot_err:.4f} deg"
    finally:
        mgr.shutdown()


def test_reset_yaw_calibrated_mode_zero_jump_and_preserves_yaw_reset_offset(tmp_path: Path) -> None:
    skel, mgr, head, slot_map = _build_rig(tmp_path, is_6t=False)
    try:
        mount_err = [8.0, -6.0, 10.0, -11.0, 12.0, -8.5, 17.85]
        zero7 = [0.0] * 7
        now_ns = 1_000_000_000

        # Start calibrated mounting mode with a pre-existing yaw_reset_offset_rad on slot 5 to confirm non-mutation
        _set_physical_pose(head, slot_map, 0.0, mount_err, zero7, zero7, now_ns)
        skel.reset_trackers_full()
        mgr._sync_calibrated_mounting_mode(True)
        mgr.online_mounting.set_offsets_deg_for_test(mount_err)

        # Verify tracker.yaw_reset_offset_rad starts at 0 and stays 0 across consecutive resets
        for hmd_yaw, drift in (
            (25.0, [5.0, -4.0, 7.0, -10.0, 11.0, -8.0, 15.0]),
            (-40.0, [-9.0, 6.0, -5.0, 12.0, -14.0, 9.0, -12.0]),
        ):
            now_ns += 20_000_000
            true_stand = _set_physical_pose(head, slot_map, hmd_yaw, mount_err, drift, zero7, now_ns)
            skel.reset_trackers_yaw()

            # In calibrated mode, OM_SF_YAW_COMP must remain 0 and yaw_reset_offset_rad must stay untouched
            for s in range(7):
                assert mgr.online_mounting.get_yaw_comp_rad(s) == 0.0
                assert float(slot_map[s]._soa.yaw_reset_offset_rad[slot_map[s]._slot]) == 0.0

            _run_pose_tick(skel, mgr, now_ns)
            for s in range(7):
                b_idx = _SLOT_BONE_IDX[s]
                yaw_err = abs(wrap_deg(_bone_yaw_deg(skel, b_idx) - hmd_yaw))
                assert yaw_err < 1e-3, f"cal_mode slot {s} standing jump {yaw_err:.4f} deg"
                rot_err = _quat_angle_deg(_bone_world_rot(skel, b_idx), true_stand[s])
                assert rot_err < 1e-3, f"cal_mode slot {s} standing 3D err {rot_err:.4f} deg"

            # Verify 3D knee hinge axis is preserved under knee bend
            now_ns += 20_000_000
            pitches = [0.0, 0.0, 0.0, 50.0, 45.0, -60.0, -55.0]
            true_bent = _set_physical_pose(head, slot_map, hmd_yaw, mount_err, drift, pitches, now_ns)
            _run_pose_tick(skel, mgr, now_ns)
            for s in (3, 4, 5, 6):
                rot_err = _quat_angle_deg(_bone_world_rot(skel, _SLOT_BONE_IDX[s]), true_bent[s])
                assert rot_err < 1e-3, f"cal_mode slot {s} bent-knee 3D err {rot_err:.4f} deg"
    finally:
        mgr.shutdown()


def test_pause_recenter_preserves_yaw_comp_and_resets_or_disable_clear_it(tmp_path: Path) -> None:
    skel, mgr, head, slot_map = _build_rig(tmp_path, is_6t=False)
    try:
        mount_err = [10.0, -5.0, 12.0, -9.0, 11.0, -8.0, 17.85]
        zero7 = [0.0] * 7
        now_ns = 1_000_000_000

        _set_physical_pose(head, slot_map, 0.0, mount_err, zero7, zero7, now_ns)
        skel.reset_trackers_full()
        mgr.online_mounting.set_offsets_deg_for_test(mount_err)
        skel.reset_trackers_yaw()

        # Confirm latched
        for s in range(7):
            assert abs(mgr.online_mounting.get_yaw_comp_rad(s) * RAD_TO_DEG - mount_err[s]) < 1e-6

        # Pause, recenter, unpause, and ingest while paused/needs_reset must preserve yaw_comp
        mgr.online_mounting.on_yaw_or_recenter_pause()
        mgr.on_recenter_shift()
        mgr.on_unpause_tracking()
        mgr.online_mounting.set_paused_for_tracking(True)
        skel.pause_tracking = True
        mgr.online_mounting.ingest(skel, now_ns + 50_000_000)
        skel.pause_tracking = False
        slot_map[0].needs_reset = True
        mgr.online_mounting.ingest(skel, now_ns + 100_000_000)
        slot_map[0].needs_reset = False

        for s in range(7):
            assert abs(mgr.online_mounting.get_yaw_comp_rad(s) * RAD_TO_DEG - mount_err[s]) < 1e-6

        # Disabling OM must remove BOTH m_hat and yaw_comp downstream
        mgr.online_mounting.enabled = False
        out7 = np.ones(7, dtype=np.float64)
        assert om_copy_yaw_comp_rad7_njit(mgr.online_mounting.state, out7) == 0
        assert np.all(out7 == 0.0)
        for s in range(7):
            assert mgr.online_mounting.get_yaw_comp_rad(s) == 0.0
            assert mgr.online_mounting.get_applied_mount_offset_deg(s) == 0.0
            assert mgr.get_downstream_yaw_rad_for_tracker(slot_map[s]) == 0.0
        _run_pose_tick(skel, mgr, now_ns + 120_000_000)
        # Re-enable and verify mounting reset clears both m_hat and yaw_comp
        mgr.online_mounting.enabled = True
        mgr.on_mounting_reset(yaw_reset_included=False)
        for s in range(7):
            assert mgr.online_mounting.get_yaw_comp_rad(s) == 0.0
            assert mgr.online_mounting.get_applied_mount_offset_deg(s) == 0.0

        # Latch again and verify full reset clears both
        mgr.online_mounting.set_offsets_deg_for_test(mount_err)
        skel.reset_trackers_yaw()
        assert abs(mgr.online_mounting.get_yaw_comp_rad(6) * RAD_TO_DEG - 17.85) < 1e-6
        mgr.on_full_reset()
        for s in range(7):
            assert mgr.online_mounting.get_yaw_comp_rad(s) == 0.0
            assert mgr.online_mounting.get_applied_mount_offset_deg(s) == 0.0

        # Latch again and verify load_saved_offsets_deg clears yaw_comp
        mgr.online_mounting.set_offsets_deg_for_test(mount_err)
        skel.reset_trackers_yaw()
        assert abs(mgr.online_mounting.get_yaw_comp_rad(6) * RAD_TO_DEG - 17.85) < 1e-6
        assert mgr.online_mounting.load_saved_offsets_deg(mount_err)
        for s in range(7):
            assert mgr.online_mounting.get_yaw_comp_rad(s) == 0.0
    finally:
        mgr.shutdown()


@pytest.mark.slow
def test_compiled_njit_pipeline_composes_ahr_and_yaw_comp_once(tmp_path: Path) -> None:
    """Verify _apply_heading_mount_njit, _recompute_pose_njit, _step_k9_pose_njit,
    _step_spine_pose_njit, and _write_pose_njit never double-apply yaw_comp."""
    from shark_py.io.slimebin_feeder import allocate_live_pose_out

    skel, mgr, head, slot_map = _build_rig(tmp_path, is_6t=False)
    try:
        mount_err = [6.0, -4.0, 9.0, -10.0, 12.0, -8.0, 17.85]
        zero7 = [0.0] * 7
        now_ns = 1_000_000_000
        _set_physical_pose(head, slot_map, 20.0, mount_err, zero7, zero7, now_ns)
        skel.reset_trackers_full()
        mgr.online_mounting.set_offsets_deg_for_test(mount_err)
        skel.reset_trackers_yaw()

        # Also add a post-reset AHR correction of +5 deg on every slot to test composition
        ahr_deg = 5.0
        mgr.auto_heading.state.applied_deg[:] = ahr_deg
        mgr.auto_heading.state.applied_rad[:] = ahr_deg * DEG_TO_RAD
        mgr.high_disturbance.enabled = True

        # Set trackers to standing with -5 deg post-reset drift so AHR(+5) + yaw_comp(+m) - m = exact hmd_yaw
        drift_post = [ahr_deg] * 7
        pitches = [0.0, 0.0, 0.0, 45.0, 40.0, -55.0, -50.0]
        true_bent = _set_physical_pose(head, slot_map, 20.0, mount_err, drift_post, pitches, now_ns + 20_000_000)
        skel.update_transforms()

        from shark_py.shark.ik_heading_manager import build_pipeline_bundle, build_seam_runtime

        bundle = build_pipeline_bundle(skel, mgr)
        rt = build_seam_runtime(bundle)
        seam_addrs, seam_ptrs = rt.addrs, rt.ptrs
        om_yc7 = np.array([float(mgr.online_mounting.get_yaw_comp_rad(s)) for s in range(7)], dtype=np.float64)
        eff_yaw9 = mgr.auto_heading.state.applied_rad.copy()
        eff_yaw9[:7] += om_yc7
        eff_rad7 = np.zeros(7, dtype=np.float64)
        tick_age12 = np.zeros(12, dtype=np.float64)
        tick_fm = _fill_tick_fresh_njit(skel.trk_soa, now_ns + 20_000_000, tick_age12)

        ah_ok, om_ok, pres_m, ext_k, l_ctrl, r_ctrl = _apply_heading_mount_njit(
            skel.state, skel.trk_soa, seam_addrs, seam_ptrs
        )
        assert ah_ok and om_ok
        damped = _step_k9_pose_njit(
            skel.state, skel.trk_soa, mgr.high_disturbance.state,
            now_ns + 20_000_000, False, pres_m, ext_k, l_ctrl, r_ctrl,
            True, eff_yaw9, False, tick_fm, seam_addrs, seam_ptrs,
        )
        _recompute_pose_njit(
            skel.state, skel.trk_soa, mgr.auto_heading.state, mgr.high_disturbance.state,
            True, True, ah_ok, om_ok, damped,
            eff_yaw9, om_yc7, True, seam_addrs, seam_ptrs,
        )
        skel.update_bones()
        _step_spine_pose_njit(
            skel.state, skel.trk_soa, mgr.analytical_spine.state, mgr.high_disturbance.state,
            now_ns + 20_000_000, False, False, False, 1.65,
            eff_yaw9, eff_rad7, tick_fm, False, 0.0, False,
        )

        # Verify leg bones match true_bent with zero double-application
        for s in (3, 4, 5, 6):
            rot_err = _quat_angle_deg(_bone_world_rot(skel, _SLOT_BONE_IDX[s]), true_bent[s])
            assert rot_err < 1e-3, f"compiled pipeline slot {s} rot err {rot_err:.4f} deg"

        # Verify _write_pose_njit writes wrap_deg(ahr.applied_deg + yaw_comp_deg)
        out = allocate_live_pose_out(1, enabled=True)
        run_i64 = np.zeros(32, dtype=np.int64)
        _write_pose_njit(
            skel.state, mgr.otpe.state, mgr.auto_heading.state, om_yc7,
            out, 0, 0, 1, 1.0, 0, 0.0, run_i64, seam_addrs, seam_ptrs,
        )
        for k in range(7):
            expected = wrap_deg(ahr_deg + mount_err[k])
            assert abs(float(out.applied_yaw_deg[0, k]) - expected) < 1e-3
    finally:
        mgr.shutdown()


def test_zone1b_torso_observation_keeps_m_hat_after_yaw_reset() -> None:
    """After resetYaw (cal_mode=False), walking straight with oy==hy and ah_yaw==0
    must observe wtw_r == +yaw_comp (== +m_hat), not 0 deg."""
    om = OnlineMountingEstimator()
    m_deg = [12.0, 0.0, 14.0, 0.0, 0.0, 0.0, 0.0]
    om.set_offsets_deg_for_test(m_deg)
    om.on_yaw_reset(latch_yaw_comp=True)
    assert abs(om.get_yaw_comp_rad(0) * RAD_TO_DEG - 12.0) < 1e-6
    assert abs(om.get_yaw_comp_rad(2) * RAD_TO_DEG - 14.0) < 1e-6

    st = om.state
    # Wait past 0.8 s reset cooldown and feed upright walking forward (-Z) at 0.6 m/s
    # with AHR calibrated/locked and ah_yaw == ah_svf == 0
    body_rots = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), 9)
    body_accs = np.zeros(27, dtype=np.float64)
    body_ages = np.zeros(9, dtype=np.float64)
    body_val = np.ones(9, dtype=np.bool_)
    hmd_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    # First establish standing height y_stand while upright past cooldown
    for i in range(60):
        t = i * 0.02
        hmd_pos = np.array([0.0, 1.60, -0.60 * t], dtype=np.float64)
        st.cf[OM_CF_AH_ON] = 1
        st.cf[OM_CF_CAL_LOCK] = 1
        st.cf[OM_CF_SVF_OK] = 1
        st.ah_yaw[:] = 0.0
        st.ah_svf[:] = 0.0
        st.ah_info[:] = 250.0
        om.ingest_pre_heading(t, hmd_pos, hmd_rot, True, body_rots, body_accs, body_ages, body_val, True)
        # Re-apply coupling flags since ingest_pre_heading(autoHeading=None) clears cf
        st.cf[OM_CF_AH_ON] = 1
        st.cf[OM_CF_CAL_LOCK] = 1
        st.cf[OM_CF_SVF_OK] = 1
        st.ah_info[:] = 250.0

    # Continue walking with dummy AHR object so sync_coupling keeps AH flags alive
    class _DummyAH:
        enabled = True
        paused_for_calibration = False
        def is_cal_locked(self) -> bool: return True
        def is_svf_band_ok(self) -> bool: return True
        def is_paused_posture(self) -> bool: return False
        def is_sideways_gaze(self) -> bool: return False
        def is_hmd_off_head_latest(self) -> bool: return False
        def get_online_applied_yaw_deg(self, k: int) -> float: return 0.0
        def get_svf_obs_deg(self, k: int) -> float: return 0.0
        def get_svf_node_info(self, k: int) -> float: return 250.0

    dummy_ah = _DummyAH()
    for i in range(60, 260):
        t = i * 0.02
        hmd_pos = np.array([0.0, 1.60, -0.60 * t], dtype=np.float64)
        om.ingest_pre_heading(t, hmd_pos, hmd_rot, True, body_rots, body_accs, body_ages, body_val, True, autoHeading=dummy_ah)

    # Confirm Zone 1B fired and did NOT decay hip (12 deg) or chest (14 deg) toward 0
    assert np.any(st.wtw_v[:, 0]) and np.any(st.wtw_v[:, 2])
    assert abs(om.get_applied_mount_offset_deg(0) - 12.0) < 0.5
    assert abs(om.get_applied_mount_offset_deg(2) - 14.0) < 0.5


def test_post_reset_bgref_fusion_yc_zero_double_count(tmp_path: Path) -> None:
    """Invariant: After resetYaw latches om_yaw_comp (yc != 0), BgRef publication
    pub_psi[k] = yc_deg[k] + dpsi_true[k] (world frame) fused through
    ahr_step_bg_fusion_yc_njit AND the _AHR_OP_STEP_BG_FUSION @cfunc seam must
    drive AHR bg_delta[k] to dpsi_true[k] (NOT yc + dpsi_true), so downstream
    wrap_deg(ahr.applied_deg[k] + yc_deg[k]) == pub_psi[k] with zero 2x double-count,
    while arm slots (7, 8) remain unshifted and bg_gaze uses psi_ch_eff.

    Tier: Tier 1 (pure logic, parallel-safe, 1 core, < 100 MB RAM).
    """
    import ctypes
    from numba.core import config as _nb_config
    from shark_py.shark.auto_heading_recovery import (
        AHR_F_LAST_CH_RAW_YAW,
        AHR_F_LAST_HMD_YAW,
        AHR_F_LAST_UP_FRAC,
        AHR_I_CURRENT_RC,
        AHR_U_BG_FUSION_ACTIVE,
        AHR_U_COUP_SVF_BAND_OK,
        AHR_U_ENABLED,
        AHR_U_HAS_LEFT_ARM,
        AHR_U_HAS_RIGHT_ARM,
        AHR_U_LAST_SVF_BAND_OK,
        AHR_U_LIVE_UPRIGHT_NOW,
        AHR_U_HAS_NET,
        ahr_step_bg_fusion_yc_njit,
    )
    from shark_py.shark.ik_heading_manager import build_pipeline_bundle, build_seam_runtime
    from shark_py.shark.seam_abi import (
        AHR_OP_STEP_BG_FUSION,
        AHR_PTR_DYN_YAW_FOR_HDG,
        SEAM_AHR,
    )

    skel, mgr, head, slot_map = _build_rig(tmp_path, is_6t=False)
    try:
        # Match real-clip magnitudes: 095834 HIP/WAIST + 102938 CHEST/R_TH + 023041 R_SH
        yc_deg = [7.25, 3.79, 2.60, -10.50, 9.40, -8.20, -17.85]
        dpsi_true = [1.50, -1.20, 2.00, 3.00, -2.50, 1.80, -3.50, 8.0, -7.5]
        yc_rad7 = np.array([v * DEG_TO_RAD for v in yc_deg], dtype=np.float64)

        mgr._sync_calibrated_mounting_mode(False)
        zero7 = [0.0] * 7
        now_ns = 1_000_000_000
        _set_physical_pose(head, slot_map, 0.0, yc_deg, zero7, zero7, now_ns)
        skel.reset_trackers_full()
        mgr.online_mounting.set_offsets_deg_for_test(yc_deg)
        skel.reset_trackers_yaw()

        # Verify IkHeadingManager.on_yaw_reset wired yc into AHR and BgRef
        for k in range(7):
            assert abs(float(mgr.auto_heading._om_yc_rad7[k]) - yc_rad7[k]) < 1e-6
        assert int(mgr.bg_ref._yc_rc[0]) == int(mgr.bg_ref.currentRc)
        assert np.allclose(mgr.bg_ref._yc_rad[0], yc_rad7, atol=1e-6)

        # Build synthetic BgRef publication in world frame: pub_psi = yc + dpsi_true
        pub_psi = np.array(
            [yc_deg[k] + dpsi_true[k] for k in range(7)] + [dpsi_true[7], dpsi_true[8]],
            dtype=np.float64,
        )
        pub_obs = np.full(9, 2, dtype=np.int32)
        pub_sig = np.full(9, 1.5, dtype=np.float64)
        pub_me = np.full(9, 50.0, dtype=np.float64)
        # High-precision BgRef publication (lsp in rad^-2) so prior ridge shrinkage < 0.05 deg
        pub_lsp = np.eye(9, dtype=np.float64).ravel() * 5000.0

        ahr = mgr.auto_heading.state
        rc_now = int(ahr.i64[AHR_I_CURRENT_RC])
        ahr.u8[AHR_U_ENABLED] = np.uint8(1)
        ahr.u8[AHR_U_HAS_NET] = np.uint8(1)
        ahr.u8[AHR_U_LIVE_UPRIGHT_NOW] = np.uint8(1)
        ahr.u8[AHR_U_COUP_SVF_BAND_OK] = np.uint8(1)
        ahr.u8[AHR_U_LAST_SVF_BAND_OK] = np.uint8(1)
        ahr.u8[AHR_U_HAS_LEFT_ARM] = np.uint8(1)
        ahr.u8[AHR_U_HAS_RIGHT_ARM] = np.uint8(1)
        ahr.f64[AHR_F_LAST_UP_FRAC] = 1.0
        ahr.f64[AHR_F_LAST_HMD_YAW] = 0.0
        ahr.f64[AHR_F_LAST_CH_RAW_YAW] = 0.0
        ahr.u8[AHR_U_BG_FUSION_ACTIVE] = np.uint8(1)
        # Step enough ticks (20 s at 50 Hz) with steady 5 s publication lag so BgRef delta slews cleanly
        ot_zero9 = np.zeros(9, dtype=np.float64)
        for step_i in range(1000):
            t_now = 25.0 + step_i * 0.02
            ahr_step_bg_fusion_yc_njit(
                ahr, True, rc_now, 1, 3, t_now - 5.0,
                pub_psi, pub_obs, pub_sig, pub_me, ot_zero9, pub_lsp,
                t_now, 0.02, rc_now, yc_rad7,
            )
        for k in range(7):
            # AHR bg_delta must equal dpsi_true[k] (not yc_deg[k] + dpsi_true[k])
            assert abs(float(ahr.bg_delta[k]) - dpsi_true[k]) < 0.15, (
                f"slot {k} bg_delta={ahr.bg_delta[k]:.3f} expected dpsi_true={dpsi_true[k]:.3f}"
            )
            eff = wrap_deg(float(ahr.bg_delta[k]) + yc_deg[k])
            assert abs(wrap_deg(eff - float(pub_psi[k]))) < 0.15, (
                f"slot {k} downstream eff={eff:.3f} != pub_psi={pub_psi[k]:.3f}"
            )
        # Arms (7, 8) must stay unshifted in raw world frame
        for k in (7, 8):
            assert abs(float(ahr.bg_delta[k]) - dpsi_true[k]) < 0.15, (
                f"arm slot {k} bg_delta={ahr.bg_delta[k]:.3f} expected {dpsi_true[k]:.3f}"
            )

        # Now verify identical behavior through the compiled @cfunc seam (fa[3..11]=ot_me, fa[12..18]=om_yc, ia[6]=1)
        if not _nb_config.DISABLE_JIT:
            mgr.auto_heading.clear_background_delta()
            bundle = build_pipeline_bundle(skel, mgr)
            rt = build_seam_runtime(bundle)
            bundle.bg.pub_psi[:] = pub_psi
            bundle.bg.pub_obs[:] = pub_obs
            bundle.bg.pub_sig[:] = pub_sig
            bundle.bg.pub_me[:] = pub_me
            bundle.bg.pub_lsp[:] = pub_lsp
            rt.ptrs.ahr[AHR_PTR_DYN_YAW_FOR_HDG] = bundle.bg.pub_psi.ctypes.data
            ia = rt.ptrs.iargs
            fa = rt.ptrs.fargs
            seam_fn = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
                int(rt.addrs[SEAM_AHR])
            )
            for step_i in range(1000):
                t_now = 25.0 + step_i * 0.02
                ia[0] = AHR_OP_STEP_BG_FUSION
                ia[1] = 1
                ia[2] = rc_now
                ia[3] = 2
                ia[4] = 3
                ia[5] = rc_now
                ia[6] = 1
                fa[0] = t_now - 5.0
                fa[1] = t_now
                fa[2] = 0.02
                for e_me in range(9):
                    fa[3 + e_me] = 0.0
                for k in range(7):
                    fa[12 + k] = yc_rad7[k]
                seam_fn(rt.ptrs.ahr.ctypes.data, ia.ctypes.data, fa.ctypes.data)
            for k in range(7):
                assert abs(float(ahr.bg_delta[k]) - dpsi_true[k]) < 0.15, (
                    f"seam slot {k} bg_delta={ahr.bg_delta[k]:.3f} expected {dpsi_true[k]:.3f}"
                )
    finally:
        mgr.shutdown()


def test_bgref_cal_edge_yaw_subtracts_dyc_and_equalize_sets_calibrated_mode(tmp_path: Path) -> None:
    """Invariant:
    1. _cal_edge_yaw_njit subtracts dyc_e = yc[child] - yc[parent] before storing
       cal_yaw[e] so latched om_yaw_comp is never absorbed into cal_debias, while
       dyc_e == 0.0 stays bit-identical for cold unmounted clips (105837 rc2->3).
    2. BackgroundReferenceEstimator.set_om_yaw_comp_rad7 stores/updates per-rc
       entries and clears cleanly on full/mounting reset.
    3. seed_online_from_reference(..., bg=mgr.bg_ref) sets calibrated_mounting_mode=True
       on both AHR and BgRef so Equalize does not bake reset stance into cal_debias.

    Tier: Tier 1 (pure logic, parallel-safe, 1 core, < 100 MB RAM).
    """
    from shark_py.io.replay_runner import seed_online_from_reference
    from shark_py.shark.bg_reference_estimator import (
        RING_CAP,
        SFLAG_UPRIGHT_ACT,
        BackgroundReferenceEstimator,
        _cal_edge_yaw_njit,
    )

    # 1. Direct _cal_edge_yaw_njit test with known 15 deg edge offset and dyc_e = 10 deg
    n_c = 150  # 150 samples at 25 Hz (6 s)
    ring_t = np.arange(RING_CAP, dtype=np.float64) * 0.02
    seg_flags = np.full(n_c * 2 + 4, SFLAG_UPRIGHT_ACT, dtype=np.uint8)
    t = np.arange(n_c, dtype=np.float64) * 0.04
    ax = 1.5 * np.sin(2.0 * math.pi * 1.1 * t)
    az = 1.2 * np.cos(2.0 * math.pi * 0.8 * t)
    true_edge_rad = 15.0 * DEG_TO_RAD
    c_e, s_e = math.cos(true_edge_rad), math.sin(true_edge_rad)
    # Rotate source accel by -true_edge_rad so aligning src->tgt yields +true_edge_rad
    sx = c_e * ax - s_e * az
    sz = s_e * ax + c_e * az
    trk_a = np.zeros(n_c * 12, dtype=np.float64)
    trk_b = np.zeros(n_c * 12, dtype=np.float64)
    trk_a[0::12] = ax
    trk_a[2::12] = az
    trk_b[0::12] = sx
    trk_b[2::12] = sz
    u_p1 = np.zeros(54, dtype=np.float64)
    cal_y0 = np.zeros(9, dtype=np.float64)
    cal_l0 = np.zeros(9, dtype=np.bool_)
    _cal_edge_yaw_njit(ring_t, seg_flags, trk_a, trk_b, u_p1, 0, 0, 0, n_c, 30.0, cal_y0, cal_l0, 0.0)
    assert bool(cal_l0[0]) is True
    assert abs(float(cal_y0[0]) * RAD_TO_DEG - 15.0) < 0.05

    dyc_rad = 10.0 * DEG_TO_RAD
    cal_y1 = np.zeros(9, dtype=np.float64)
    cal_l1 = np.zeros(9, dtype=np.bool_)
    _cal_edge_yaw_njit(ring_t, seg_flags, trk_a, trk_b, u_p1, 0, 0, 0, n_c, 30.0, cal_y1, cal_l1, dyc_rad)
    assert bool(cal_l1[0]) is True
    # Only the residual 15 - 10 = 5 deg (unmodeled stance/mount) is absorbed
    assert abs(float(cal_y1[0]) * RAD_TO_DEG - 5.0) < 0.05

    # 2. BgRef per-rc ring storage & hard-reset clearing
    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    yc_a = [0.1, -0.05, 0.04, 0.0, 0.15, 0.0, -0.3]
    bg.set_om_yaw_comp_rad7(3, yc_a)
    assert int(bg._yc_rc[0]) == 3
    assert np.allclose(bg._yc_rad[0], yc_a, atol=1e-12)
    bg.on_full_reset()
    assert bool(np.all(bg._yc_rc == -1))
    assert float(np.max(np.abs(bg._yc_rad))) == 0.0

    # 3. Equalize seed_online_from_reference enables calibrated_mounting_mode on both AHR and BgRef
    skel, mgr, head, slot_map = _build_rig(tmp_path, is_6t=False)
    try:
        assert mgr.auto_heading.is_calibrated_mounting_mode() is False
        assert mgr.bg_ref.is_calibrated_mounting_mode() is False
        seed_online_from_reference(
            skel=skel,
            strap=mgr.otpe,
            online_mounting=mgr.online_mounting,
            ah=mgr.auto_heading,
            spine=mgr.analytical_spine,
            is_six_tracker=False,
            yaw_drift_deg=[0.0] * 9,
            u_hat_ref_9x6=[[0.0] * 6 for _ in range(9)],
            u_min_eig_9=[60.0] * 9,
            u_ch_vec_3=[0.0, 0.25, 0.0],
            m_ref_deg_9=[0.0] * 9,
            stand_hmd_y=1.65,
            is_upright_start=True,
            spine_w_sm=0.0,
            spine_floor_gain=1.0,
            posture_state=mgr.posture_state,
            bg=mgr.bg_ref,
        )
        assert mgr.auto_heading.is_calibrated_mounting_mode() is True
        assert mgr.bg_ref.is_calibrated_mounting_mode() is True
    finally:
        mgr.shutdown()


def test_post_reset_bgref_gaze_uses_psi_ch_eff_zero_yc2_bias(tmp_path: Path) -> None:
    """Invariant: After reset_trackers_yaw() with yc_deg[2] = 28.0 (> BG_GAZE_THRESH_DEG=18.0)
    and hmd_yaw == chest_bone_yaw, ingesting real trk.phys_rot into AHR populates
    AHR_F_LAST_CH_RAW_YAW in post-reset tracker frame, so _ahr_step_bg_fusion_core_njit
    must evaluate bg_gaze using psi_ch_eff (not raw pub_psi[2]): bg_gaze stays False
    and bg_delta[2] converges cleanly to dpsi_true with zero -yc2_deg gaze bias,
    while genuine sideways gaze (|hmd - chest_bone| > 18 deg) still trips bg_gaze.

    Tier: Tier 1 (pure logic, parallel-safe, 1 core, < 100 MB RAM).
    """
    from shark_py.shark.auto_heading_recovery import (
        AHR_F_BG_GAZE_HOLD,
        AHR_F_LAST_CH_RAW_YAW,
        AHR_F_LAST_HMD_YAW,
        AHR_F_LAST_UP_FRAC,
        AHR_I_CURRENT_RC,
        AHR_U_BG_FUSION_ACTIVE,
        AHR_U_BG_GAZE_ACT,
        AHR_U_COUP_SVF_BAND_OK,
        AHR_U_ENABLED,
        AHR_U_HAS_NET,
        AHR_U_LAST_SVF_BAND_OK,
        AHR_U_LIVE_UPRIGHT_NOW,
        ahr_step_bg_fusion_yc_njit,
    )

    skel, mgr, head, slot_map = _build_rig(tmp_path, is_6t=False)
    try:
        yc_deg = [0.0, 0.0, 28.0, 0.0, 0.0, 0.0, 0.0]
        yc_rad7 = np.array([v * DEG_TO_RAD for v in yc_deg], dtype=np.float64)
        zero7 = [0.0] * 7
        now_ns = 1_000_000_000

        mgr._sync_calibrated_mounting_mode(False)
        _set_physical_pose(head, slot_map, 0.0, yc_deg, zero7, zero7, now_ns)
        skel.reset_trackers_full()
        mgr.online_mounting.set_offsets_deg_for_test(yc_deg)
        skel.reset_trackers_yaw()

        # Straight gaze: hmd_yaw == chest_bone_yaw == 15.0 deg, post-reset chest drift = +2.0 deg
        hmd_yaw = 15.0
        dpsi_ch = 2.0
        drift_post = [0.0, 0.0, dpsi_ch, 0.0, 0.0, 0.0, 0.0]
        ahr = mgr.auto_heading.state
        ahr.u8[AHR_U_ENABLED] = np.uint8(1)
        ahr.u8[AHR_U_HAS_NET] = np.uint8(1)

        # Ingest real trk.phys_rot ticks so AHR_F_LAST_HMD_YAW and AHR_F_LAST_CH_RAW_YAW come from trk.phys_rot
        for i in range(5):
            now_ns += 20_000_000
            _set_physical_pose(head, slot_map, hmd_yaw, yc_deg, drift_post, zero7, now_ns)
            mgr.auto_heading.ingest_pre_heading(skel, now_ns)

        assert abs(wrap_deg(float(ahr.f64[AHR_F_LAST_HMD_YAW]) - hmd_yaw)) < 1e-3
        assert abs(wrap_deg(float(ahr.f64[AHR_F_LAST_CH_RAW_YAW]) - (hmd_yaw - dpsi_ch))) < 1e-3

        rc_now = int(ahr.i64[AHR_I_CURRENT_RC])
        ahr.u8[AHR_U_LIVE_UPRIGHT_NOW] = np.uint8(1)
        ahr.u8[AHR_U_COUP_SVF_BAND_OK] = np.uint8(1)
        ahr.u8[AHR_U_LAST_SVF_BAND_OK] = np.uint8(1)
        ahr.f64[AHR_F_LAST_UP_FRAC] = 1.0
        ahr.u8[AHR_U_BG_FUSION_ACTIVE] = np.uint8(1)

        pub_psi = np.zeros(9, dtype=np.float64)
        pub_psi[2] = yc_deg[2] + dpsi_ch  # 30.0 deg world-frame BgRef pub (> 18 deg if uncompensated!)
        pub_obs = np.full(9, 2, dtype=np.int32)
        pub_sig = np.full(9, 1.5, dtype=np.float64)
        pub_me = np.full(9, 50.0, dtype=np.float64)
        pub_lsp = np.eye(9, dtype=np.float64).ravel() * 5000.0

        ot_zero9 = np.zeros(9, dtype=np.float64)
        for step_i in range(1000):
            t_now = 25.0 + step_i * 0.02
            ahr_step_bg_fusion_yc_njit(
                ahr, True, rc_now, 1, 0, t_now - 5.0,
                pub_psi, pub_obs, pub_sig, pub_me, ot_zero9, pub_lsp,
                t_now, 0.02, rc_now, yc_rad7,
            )

        assert int(ahr.u8[AHR_U_BG_GAZE_ACT]) == 0, "straight gaze must not trigger bg_gaze due to yc2_deg=28"
        assert float(ahr.f64[AHR_F_BG_GAZE_HOLD]) == 0.0
        assert abs(float(ahr.bg_delta[2]) - dpsi_ch) < 0.15, (
            f"slot 2 bg_delta={ahr.bg_delta[2]:.3f} expected dpsi_ch={dpsi_ch:.3f}"
        )

        # Genuine sideways gaze (HMD turned +25 deg away from chest bone) must still trip bg_gaze
        now_ns += 20_000_000
        _set_physical_pose(head, slot_map, hmd_yaw, yc_deg, drift_post, zero7, now_ns)
        qh_side = qrot_y_s((hmd_yaw + 25.0) * DEG_TO_RAD)
        head.set_raw_rot(*qh_side)
        head.data_tick(now_ns)
        mgr.auto_heading.ingest_pre_heading(skel, now_ns)
        ahr_step_bg_fusion_yc_njit(
            ahr, True, rc_now, 1, 0, 45.0,
            pub_psi, pub_obs, pub_sig, pub_me, ot_zero9, pub_lsp,
            50.0, 0.02, rc_now, yc_rad7,
        )
        assert int(ahr.u8[AHR_U_BG_GAZE_ACT]) == 1, "genuine 25 deg sideways gaze must trigger bg_gaze"
    finally:
        mgr.shutdown()


def test_disable_online_mounting_clears_ahr_and_bgref_yc_even_when_bgref_disabled(tmp_path: Path) -> None:
    """Invariant: Disabling OnlineMountingEstimator (via direct toggle + pre_update_pose
    OR via apply_config_to_modules) clears BOTH auto_heading._has_om_yc and bg_ref
    yaw-comp (_has_om_yc / _yc_rc / _yc_rad) even when bg_ref.enabled is False.

    Tier: Tier 1 (pure logic, parallel-safe, 1 core, < 100 MB RAM).
    """
    from shark_py.shark.ik_heading_manager import IkHeadingConfig

    skel, mgr, head, slot_map = _build_rig(tmp_path, is_6t=False)
    try:
        mount_err = [7.0, -5.0, 14.0, -9.0, 11.0, -8.0, 16.0]
        zero7 = [0.0] * 7
        now_ns = 1_000_000_000

        # 1. Direct toggle online_mounting.enabled = False with bg_ref.enabled = False
        mgr._sync_calibrated_mounting_mode(False)
        _set_physical_pose(head, slot_map, 0.0, mount_err, zero7, zero7, now_ns)
        skel.reset_trackers_full()
        mgr.online_mounting.set_offsets_deg_for_test(mount_err)
        skel.reset_trackers_yaw()
        assert mgr.auto_heading._has_om_yc is True
        assert mgr.bg_ref._has_om_yc is True
        assert bool(np.any(mgr.bg_ref._yc_rc >= 0))

        mgr.bg_ref.setEnabledState(False)
        assert mgr.bg_ref.enabled is False
        mgr.online_mounting.enabled = False
        mgr.pre_update_pose(now_ns + 20_000_000)

        assert mgr.auto_heading._has_om_yc is False
        assert float(np.max(np.abs(mgr.auto_heading._om_yc_rad7))) == 0.0
        assert mgr.bg_ref._has_om_yc is False
        assert bool(np.all(mgr.bg_ref._yc_rc == -1))
        assert float(np.max(np.abs(mgr.bg_ref._yc_rad))) == 0.0

        # 2. apply_config_to_modules(onlineMountingEnabled=False, backgroundReferenceEstimatorEnabled=False)
        mgr.online_mounting.enabled = True
        mgr.online_mounting.set_offsets_deg_for_test(mount_err)
        skel.reset_trackers_yaw()
        assert mgr.auto_heading._has_om_yc is True
        assert mgr.bg_ref._has_om_yc is True

        cfg = IkHeadingConfig()
        cfg.onlineMountingEnabled = False
        cfg.backgroundReferenceEstimatorEnabled = False
        mgr.apply_config_to_modules(cfg)

        assert mgr.auto_heading._has_om_yc is False
        assert float(np.max(np.abs(mgr.auto_heading._om_yc_rad7))) == 0.0
        assert mgr.bg_ref._has_om_yc is False
        assert bool(np.all(mgr.bg_ref._yc_rc == -1))
        assert float(np.max(np.abs(mgr.bg_ref._yc_rad))) == 0.0
    finally:
        mgr.shutdown()
