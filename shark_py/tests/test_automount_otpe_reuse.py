"""Phase 1A regression tests: Auto-Mount bone-center jump, OTPE strap_gamma merge, and R_right transport.

Covers:
  - [P0 #1] MAP u_edge_prior wired across all active edges 0..8 (falling back to anat_cold, never (0,0,0)),
    removal of double g6 shrinkage and 15 cm nom50 midpoint clamp in _project_strap_edge_warm_start.
  - [P0 #2] Per-edge strap_gamma-gated OTPE merge (threshold 0.65): preserves converged GREEN / warm-trusted
    learned straps (31.4 / 35.7 cm) with 0 cm collapse on ski-pose Auto-Mount slices while updating cleanly
    on full captures with walking (strap_gamma >= 0.65) and arming edgeVerifying.
  - [P1 #3] Full right-side mounting frame R_right = mountingOrientation * attachmentFix * mountRotFix * tposeDownFix:
    eliminates gyroFix room-turn leak, transports u_hat cleanly by R_new^-1 * R_old across >45 deg room turns
    and >45 deg mounting corrections with zero wipe.

Pure ASCII.
"""
from __future__ import annotations

from pathlib import Path
import math

import numpy as np
import pytest

from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
from shark_py.shark.calib_unified import CaptureInput, SolveConfig, UnifiedCalibrationSolver
from shark_py.shark.calib_unified_map import _project_strap_edge_warm_start
from shark_py.shark.calib_unified_types import (
    BONE_LOWER_LEG,
    BONE_UPPER_LEG,
    TOTAL_EDGE_SLOTS,
)
from shark_py.shark.ik_heading_manager import IkHeadingManager
from shark_py.shark.otpe import (
    ALL_EDGES,
    EDGE_HIP_CHEST_DIRECT,
    MOUNT_ROT_INVALIDATE_DEG,
    STRAP_GAMMA_OVERWRITE_THRESH,
    OnlineTrackerPositionEstimator,
    build_anat_cold_priors,
)
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import DEG_TO_RAD, qmul_s, qnorm_s, qrot_y_s
from shark_py.slimevr.tracker import (
    ArmsResetModes,
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerStatus,
)
from shark_py.tests import _wave3_fixtures as fx

_ID_Q4 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)

_REAL_SKI_CASES = (
    ("044516_ski", "rec_2026-11-29_044516.slimebin", 10.9, 52.0),
    ("225832_ski", "autocalib_setup_2026-12-06_225832.slimebin", 0.0, 42.0),
    ("001800_ski", "autocalib_setup_2026-12-07_001800.slimebin", 0.0, 42.0),
)

_REAL_FULL_CASES = (
    ("044516_full", "rec_2026-11-29_044516.slimebin", 10.9, math.inf),
    ("225832_full", "autocalib_setup_2026-12-06_225832.slimebin", 0.0, math.inf),
    ("001800_full", "autocalib_setup_2026-12-07_001800.slimebin", 0.0, math.inf),
)

_BONE_SLOTS_13 = (
    SkeletonConfigOffsets.HEAD,
    SkeletonConfigOffsets.NECK,
    SkeletonConfigOffsets.UPPER_CHEST,
    SkeletonConfigOffsets.CHEST,
    SkeletonConfigOffsets.WAIST,
    SkeletonConfigOffsets.HIP,
    SkeletonConfigOffsets.UPPER_LEG,
    SkeletonConfigOffsets.LOWER_LEG,
    SkeletonConfigOffsets.HIPS_WIDTH,
    SkeletonConfigOffsets.SHOULDERS_WIDTH,
    SkeletonConfigOffsets.SHOULDERS_DISTANCE,
    SkeletonConfigOffsets.UPPER_ARM,
    SkeletonConfigOffsets.LOWER_ARM,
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


def _make_skeleton_9t(
    bones_13: np.ndarray,
    arms_mode: ArmsResetModes = ArmsResetModes.BACK,
) -> tuple[HumanSkeleton, list[Tracker]]:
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
            arms_reset_mode=arms_mode,
        )
        tr.set_raw_rot(1.0, 0.0, 0.0, 0.0)
        imus.append(tr)

    skel = HumanSkeleton(trackers=[head, *imus], offsets=fx.bones_13_to_offsets_dict(bones_13))
    return skel, imus


def _build_learned_straps_314_357(bones_13: np.ndarray) -> np.ndarray:
    """Build 9x6 OTPE strap array seeded with realistic learned 31.4 cm thigh / 35.7 cm shin offsets."""
    anat = build_anat_cold_priors(
        upper_chest_len=float(bones_13[2]),
        chest_len=float(bones_13[3]),
        waist_len=float(bones_13[4]),
        hip_len=float(bones_13[5]),
        upper_leg_len=float(bones_13[6]),
        lower_leg_len=float(bones_13[7]),
        upper_arm_len=float(bones_13[11]),
        hips_width=float(bones_13[8]),
        shoulders_width=float(bones_13[9]),
    )
    learned = anat.copy()
    l_th = float(bones_13[BONE_UPPER_LEG])
    # Thigh straps at 31.4 cm below hip joint (so thigh->knee lever is -(L_th - 0.314))
    learned[2, 4] = 0.314
    learned[3, 4] = 0.314
    learned[4, 1] = -(l_th - 0.314)
    learned[5, 1] = -(l_th - 0.314)
    # Shin straps at 35.7 cm below knee joint
    learned[4, 4] = 0.357
    learned[5, 4] = 0.357
    # Realistic non-zero radial offsets so transport invariance is also exercised
    learned[2, 3] = -0.025
    learned[2, 5] = 0.045
    learned[3, 3] = 0.025
    learned[3, 5] = 0.045
    learned[4, 3] = -0.015
    learned[4, 5] = -0.042
    learned[5, 3] = 0.015
    learned[5, 5] = -0.042
    return learned


def _seed_otpe_green(
    skel: HumanSkeleton,
    u_9x6: np.ndarray,
) -> OnlineTrackerPositionEstimator:
    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel, use_anatomical_cold_priors=True)
    warm = {ALL_EDGES[e].name: u_9x6[e].copy() for e in range(8)}
    loaded = int(otpe.load_warm_start_per_edge_guarded(warm))
    assert loaded == 8
    otpe.capture_current_mount_rot_fix(skel)
    # Mark edges converged GREEN (mirroring a session that has already walked and learned straps)
    otpe.seed_locked_green(
        u_9x6.copy(),
        np.full(TOTAL_EDGE_SLOTS, 60.0, dtype=np.float64),
        otpe.state.u_ch_prior.copy(),
        1.65,
    )
    otpe.capture_current_mount_rot_fix(skel)
    return otpe


def test_p0_1_projection_bounds_no_double_shrinkage_and_no_15cm_midpoint_clamp() -> None:
    """_project_strap_edge_warm_start preserves valid high/low straps in [0.10*L, 0.95*L] without nom50 15 cm pull."""
    bones = fx.NIKKI_CAL_BONES_13.copy()
    l_th = float(bones[BONE_UPPER_LEG])
    l_sh = float(bones[BONE_LOWER_LEG])

    # Shin strap worn low near ankle (0.86 * L_sh = 43.7 cm -> > 15 cm away from 50% midpoint 25.4 cm!)
    # Old nom50_priors clamp pulled this down to ~40.4 cm; clean [0.10*L, 0.95*L] preserves it bit-for-bit.
    raw_sh = np.array((0.0, -0.25 * l_th, 0.04, 0.0, 0.86 * l_sh, -0.04), dtype=np.float64)
    proj_sh = _project_strap_edge_warm_start(4, raw_sh, bones)
    assert abs(float(proj_sh[4]) - 0.86 * l_sh) < 1e-12
    assert abs(float(proj_sh[1]) - (-0.25 * l_th)) < 1e-12

    # Out-of-bounds axial & radial values clamp cleanly into [0.10*L, 0.95*L] and radial cap
    raw_oob = np.array((0.0, -1.20 * l_th, 0.25, 0.0, 1.15 * l_sh, -0.25), dtype=np.float64)
    proj_oob = _project_strap_edge_warm_start(4, raw_oob, bones)
    assert math.hypot(float(proj_oob[0]), float(proj_oob[2])) <= 0.13 + 1e-12
    assert math.hypot(float(proj_oob[3]), float(proj_oob[5])) <= 0.11 + 1e-12
    assert -0.95 * l_th - 1e-12 <= float(proj_oob[1]) <= -0.10 * l_th + 1e-12
    assert 0.10 * l_sh - 1e-12 <= float(proj_oob[4]) <= 0.95 * l_sh + 1e-12
    assert float(np.linalg.norm(proj_oob[:3])) <= 0.44 + 1e-12
    assert float(np.linalg.norm(proj_oob[3:6])) <= 0.44 + 1e-12

    # Direct hip->chest edge (8) sign and bounds stay valid
    raw_e8 = np.array((0.0, 0.12, -0.08, 0.0, -0.22, 0.09), dtype=np.float64)
    proj_e8 = _project_strap_edge_warm_start(EDGE_HIP_CHEST_DIRECT, raw_e8, bones)
    assert abs(float(proj_e8[4]) - (-0.22)) < 1e-12
    assert float(proj_e8[4]) < 0.0


@pytest.mark.slow
@pytest.mark.parametrize("case_id,fname,t0,t1", _REAL_SKI_CASES)
def test_p0_1_cold_start_ski_pose_stays_near_anat_cold_no_midpoint_valley(
    case_id: str,
    fname: str,
    t0: float,
    t1: float,
) -> None:
    """Cold start (u_nom_priors=None) on ski-pose slices stays near anat_cold, never dropping to 48.5% valley."""
    path = fx.resolve_recording(fname, optional=True)
    if path is None:
        pytest.skip(f"Recording not available: {fname}")

    bones = fx.NIKKI_CAL_BONES_13.copy()
    l_th = float(bones[BONE_UPPER_LEG])
    l_sh = float(bones[BONE_LOWER_LEG])

    cap_data = fx.load_real_capture_slice(path, t0, t1, bones_source="nikki_cal")
    cap = cap_data.to_capture_input(CaptureInput)
    cfg = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=bones.copy(),
        prior_status="CALIBRATED",
        u_nom_priors=None,
        using_learned_u=False,
        compute_strap_warm_start=True,
    )
    res = UnifiedCalibrationSolver.solve(cap, cfg)
    assert res.solved, f"{case_id} failed to solve: {res.message}"
    assert res.strap_warm_start is not None

    for e_idx, edge_name in ((2, "HIP->L_TH"), (3, "HIP->R_TH")):
        uy = float(res.strap_warm_start[edge_name][4])
        frac = uy / l_th
        assert frac >= 0.56, (
            f"{case_id} {edge_name} dropped toward 48.5% valley: {uy * 100:.1f} cm ({frac * 100:.1f}% of L_th)"
        )
        assert float(res.strap_gamma[e_idx]) < STRAP_GAMMA_OVERWRITE_THRESH

    for e_idx, edge_name in ((4, "L_TH->L_SH"), (5, "R_TH->R_SH")):
        uy = float(res.strap_warm_start[edge_name][4])
        frac = uy / l_sh
        assert frac >= 0.60, (
            f"{case_id} {edge_name} dropped toward 48.5% valley: {uy * 100:.1f} cm ({frac * 100:.1f}% of L_sh)"
        )
        assert float(res.strap_gamma[e_idx]) < STRAP_GAMMA_OVERWRITE_THRESH


@pytest.mark.slow
@pytest.mark.parametrize("case_id,fname,t0,t1", _REAL_SKI_CASES)
def test_p0_2_ski_pose_preseeded_otpe_zero_collapse_keeps_314_357(
    case_id: str,
    fname: str,
    t0: float,
    t1: float,
) -> None:
    """Pre-seeded 31.4/35.7 cm straps suffer 0 cm collapse on ski-pose Auto-Mount (strap_gamma < 0.65)."""
    path = fx.resolve_recording(fname, optional=True)
    if path is None:
        pytest.skip(f"Recording not available: {fname}")

    bones = fx.NIKKI_CAL_BONES_13.copy()
    skel, _ = _make_skeleton_9t(bones)
    learned = _build_learned_straps_314_357(bones)
    otpe = _seed_otpe_green(skel, learned)

    # Collect u_nom across all 9 edges 0..8
    u_nom = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
    for e in range(TOTAL_EDGE_SLOTS):
        if otpe.is_edge_green(e) or otpe.is_edge_warm_trusted(e):
            otpe.copy_edge_u(e, u_nom[e])
        else:
            otpe.copy_edge_prior(e, u_nom[e])

    cap_data = fx.load_real_capture_slice(path, t0, t1, bones_source="nikki_cal")
    cap = cap_data.to_capture_input(CaptureInput)
    cfg = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=bones.copy(),
        prior_status="CALIBRATED",
        u_nom_priors=u_nom,
        using_learned_u=True,
        compute_strap_warm_start=True,
    )
    res = UnifiedCalibrationSolver.solve(cap, cfg)
    assert res.solved, f"{case_id} failed to solve: {res.message}"
    assert res.strap_warm_start is not None
    assert all(float(res.strap_gamma[e]) < STRAP_GAMMA_OVERWRITE_THRESH for e in (2, 3, 4, 5))

    # Merge Wave 3 result into OTPE using per-edge strap_gamma gate
    otpe.merge_warm_start_per_edge_guarded(
        res.strap_warm_start,
        strap_gamma=res.strap_gamma,
        skeleton=skel,
    )
    # Followed by on_mounting_reset (exact live Auto-Mount handoff sequence)
    otpe.on_mounting_reset(skel, yaw_reset_included=True)

    # Exact 0.00 cm collapse on all 4 leg edges; GREEN preserved and edgeVerifying armed
    for e in (2, 3):
        u_out = np.zeros(6, dtype=np.float64)
        otpe.copy_edge_u(e, u_out)
        assert abs(float(u_out[4]) - 0.314) < 1e-12, f"{case_id} edge {e} thigh collapsed to {u_out[4]*100:.2f} cm"
        assert otpe.is_edge_green(e)
        assert otpe.is_edge_verifying(e)
    for e in (4, 5):
        u_out = np.zeros(6, dtype=np.float64)
        otpe.copy_edge_u(e, u_out)
        assert abs(float(u_out[4]) - 0.357) < 1e-12, f"{case_id} edge {e} shin collapsed to {u_out[4]*100:.2f} cm"
        assert otpe.is_edge_green(e)
        assert otpe.is_edge_verifying(e)


@pytest.mark.slow
@pytest.mark.parametrize("case_id,fname,t0,t1", _REAL_FULL_CASES)
def test_p0_2_full_capture_with_walking_updates_straps_above_gamma_threshold(
    case_id: str,
    fname: str,
    t0: float,
    t1: float,
) -> None:
    """Full captures with walking achieve strap_gamma >= 0.65 and cleanly update OTPE to solved ~31-38 cm straps."""
    path = fx.resolve_recording(fname, optional=True)
    if path is None:
        pytest.skip(f"Recording not available: {fname}")

    bones = fx.NIKKI_CAL_BONES_13.copy()
    skel, _ = _make_skeleton_9t(bones)
    learned = _build_learned_straps_314_357(bones)
    otpe = _seed_otpe_green(skel, learned)

    u_nom = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
    for e in range(TOTAL_EDGE_SLOTS):
        if otpe.is_edge_green(e) or otpe.is_edge_warm_trusted(e):
            otpe.copy_edge_u(e, u_nom[e])
        else:
            otpe.copy_edge_prior(e, u_nom[e])

    cap_data = fx.load_real_capture_slice(path, t0, t1, bones_source="nikki_cal")
    cap = cap_data.to_capture_input(CaptureInput)
    cfg = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=bones.copy(),
        prior_status="CALIBRATED",
        u_nom_priors=u_nom,
        using_learned_u=True,
        compute_strap_warm_start=True,
    )
    res = UnifiedCalibrationSolver.solve(cap, cfg)
    assert res.solved, f"{case_id} failed to solve: {res.message}"
    assert res.strap_warm_start is not None

    for e in (2, 3, 4, 5):
        assert float(res.strap_gamma[e]) >= STRAP_GAMMA_OVERWRITE_THRESH, (
            f"{case_id} edge {e} expected strap_gamma >= 0.65 on full walk, got {res.strap_gamma[e]:.3f}"
        )

    otpe.merge_warm_start_per_edge_guarded(
        res.strap_warm_start,
        strap_gamma=res.strap_gamma,
        skeleton=skel,
    )
    for e, name, lo_cm, hi_cm in (
        (2, "HIP->L_TH", 27.0, 38.0),
        (3, "HIP->R_TH", 27.0, 38.0),
        (4, "L_TH->L_SH", 33.0, 42.0),
        (5, "R_TH->R_SH", 33.0, 42.0),
    ):
        u_out = np.zeros(6, dtype=np.float64)
        otpe.copy_edge_u(e, u_out)
        expected = res.strap_warm_start[name]
        assert float(np.max(np.abs(u_out - expected))) < 1e-12, f"{case_id} {name} did not update cleanly"
        assert lo_cm <= float(u_out[4]) * 100.0 <= hi_cm, (
            f"{case_id} {name} axial={u_out[4]*100:.1f} cm outside [{lo_cm}, {hi_cm}]"
        )


def test_p1_3_tracker_r_right_exact_identity_and_room_turn_gt_45deg_zero_wipe() -> None:
    """R_right = mount_ori * attach_fix * mount_fix * tpose_fix eliminates gyroFix leak across >45 deg room turns."""
    bones = fx.NIKKI_CAL_BONES_13.copy()
    skel, imus = _make_skeleton_9t(bones, arms_mode=ArmsResetModes.TPOSE_DOWN)

    # Set non-identity mounting_orientation and physical sensor tilts (realistic 3D strap mounting)
    rng = np.random.default_rng(20261208)
    q_sensor_on_bone: list[np.ndarray] = []
    for k, tr in enumerate(imus):
        tr.mounting_orientation = np.array(qrot_y_s((30.0 * k - 90.0) * DEG_TO_RAD), dtype=np.float64)
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        ang = float(rng.uniform(0.25, 1.1))
        q_phys_mount = np.array(
            qnorm_s(math.cos(0.5 * ang), ax[0] * math.sin(0.5 * ang), ax[1] * math.sin(0.5 * ang), ax[2] * math.sin(0.5 * ang)),
            dtype=np.float64,
        )
        q_sensor_on_bone.append(q_phys_mount)
        # User standing facing 0 deg in room: raw_rot = q_phys_mount
        tr.set_raw_rot(*q_phys_mount)
        tr.reset_full(_ID_Q4)

    # 1. Verify exact algebraic identity: left_fix * raw_rot * R_right == get_physics_rot() (< 1e-12)
    for k, tr in enumerate(imus):
        q_phys = tr.get_physics_rot().copy()
        q_right = tr.get_right_mount_rot().copy()
        q_left = tr.left_fix.copy()
        q_raw = tr.raw_rot.copy()
        q_check = np.array(qmul_s(*qmul_s(*q_left, *q_raw), *q_right), dtype=np.float64)
        dot = abs(float(np.dot(q_phys, q_check)))
        assert dot > 1.0 - 1e-12, f"Slot {k} R_right algebraic identity failed: |dot|={dot:.15f}"

    learned = _build_learned_straps_314_357(bones)
    otpe = _seed_otpe_green(skel, learned)
    u_before = otpe.u_hat[:8].copy()

    # 2. User turns +65 deg and +125 deg in the room (same physical straps on bones!) and triggers
    #    full reset / continuous mounting reset -> gyroFix shifts by -65/-125 deg, R_right stays invariant -> ZERO wipe!
    for room_turn_deg in (65.0, 125.0):
        q_turn = np.array(qrot_y_s(room_turn_deg * DEG_TO_RAD), dtype=np.float64)
        for k, tr in enumerate(imus):
            q_raw_turned = np.array(qmul_s(*q_turn, *q_sensor_on_bone[k]), dtype=np.float64)
            tr.set_raw_rot(*q_raw_turned)
            tr.reset_full(q_turn)
        otpe.on_mounting_reset(skel, yaw_reset_included=True)
        assert sum(1 for e in range(8) if otpe.is_edge_green(e)) == 8, (
            f"Room turn {room_turn_deg} deg wiped OTPE GREEN edges!"
        )
        err = float(np.max(np.abs(otpe.u_hat[:8] - u_before)))
        assert err < 1e-11, f"Room turn {room_turn_deg} deg perturbed u_hat by {err:.3e} m"

    # 3. Continuous mounting apply after a +80 deg room turn (tracker_continuous_mount_njit sets
    #    mount_rot_fix = gyro_fix * Ry(-mount_phi)): R_right cancels gyro_fix identically -> ZERO wipe!
    q_turn80 = np.array(qrot_y_s(80.0 * DEG_TO_RAD), dtype=np.float64)
    for k, tr in enumerate(imus):
        tr.arms_reset_mode = ArmsResetModes.BACK
        q_raw0 = q_sensor_on_bone[k]
        tr.set_raw_rot(*q_raw0)
        tr.apply_continuous_mounting_from_stand(q_raw0, hmd_yaw_stand_rad=0.0, mount_phi_rad=0.25)
    otpe.capture_current_mount_rot_fix(skel)
    u_cm_before = otpe.u_hat[:8].copy()

    for k, tr in enumerate(imus):
        q_raw_turned = np.array(qmul_s(*q_turn80, *q_sensor_on_bone[k]), dtype=np.float64)
        tr.set_raw_rot(*q_raw_turned)
        # alpha_eff = psi_body0 - phi_world increases by +80 deg => mount_phi = -alpha_eff decreases by 80 deg
        tr.apply_continuous_mounting_from_stand(
            q_raw_turned,
            hmd_yaw_stand_rad=80.0 * DEG_TO_RAD,
            mount_phi_rad=0.25 - 80.0 * DEG_TO_RAD,
        )
    otpe.on_mounting_reset(skel, yaw_reset_included=True)
    assert sum(1 for e in range(8) if otpe.is_edge_green(e)) == 8
    assert float(np.max(np.abs(otpe.u_hat[:8] - u_cm_before))) < 1e-11

    # 4. Direct +55 deg (> 45 deg, <= MOUNT_ROT_INVALIDATE_DEG=75 deg) pure mounting yaw correction
    #    on R_TH (slot 4) and L_SH (slot 5) transports u_hat cleanly by R_new^-1 * R_old with ZERO wipe!
    assert MOUNT_ROT_INVALIDATE_DEG >= 75.0
    rth_tr = imus[4]
    lsh_tr = imus[5]
    r_old_rth = fx.quat_wxyz_to_mat3(rth_tr.get_right_mount_rot())
    r_old_lsh = fx.quat_wxyz_to_mat3(lsh_tr.get_right_mount_rot())
    u_e3_old = otpe.u_hat[3].copy()
    u_e4_old = otpe.u_hat[4].copy()

    q_dy55 = qrot_y_s(55.0 * DEG_TO_RAD)
    rth_tr.mount_rot_fix[:] = qmul_s(*rth_tr.mount_rot_fix, *q_dy55)
    lsh_tr.mount_rot_fix[:] = qmul_s(*lsh_tr.mount_rot_fix, *q_dy55)
    r_new_rth = fx.quat_wxyz_to_mat3(rth_tr.get_right_mount_rot())
    r_new_lsh = fx.quat_wxyz_to_mat3(lsh_tr.get_right_mount_rot())

    otpe.on_mounting_reset(skel, yaw_reset_included=False)
    assert otpe.is_edge_green(3) and otpe.is_edge_verifying(3)
    assert otpe.is_edge_green(4) and otpe.is_edge_verifying(4)
    err_rth = float(np.linalg.norm(r_new_rth @ otpe.u_hat[3, 3:6] - r_old_rth @ u_e3_old[3:6]))
    err_lsh = float(np.linalg.norm(r_new_lsh @ otpe.u_hat[4, 3:6] - r_old_lsh @ u_e4_old[3:6]))
    assert err_rth < 1e-12, f"R_TH 55 deg transport error {err_rth:.3e}"
    assert err_lsh < 1e-12, f"L_SH 55 deg transport error {err_lsh:.3e}"
    # Axial strap positions (31.4 cm thigh / 35.7 cm shin) are preserved to < 1e-12 under yaw transport
    assert abs(float(otpe.u_hat[3, 4]) - 0.314) < 1e-12
    assert abs(float(otpe.u_hat[4, 4]) - 0.357) < 1e-12


@pytest.mark.slow
def test_end_to_end_continuous_automount_stop_and_apply_preserves_otpe_straps() -> None:
    """End-to-end ContinuousMountingCalibrator.stopAndApply preserves learned 31.4/35.7 cm straps on 044516 ski."""
    path = fx.resolve_recording("rec_2026-11-29_044516.slimebin", optional=True)
    if path is None:
        pytest.skip("Recording not available: rec_2026-11-29_044516.slimebin")

    bones = fx.NIKKI_CAL_BONES_13.copy()
    skel, imus = _make_skeleton_9t(bones)
    cap_data = fx.load_real_capture_slice(path, 10.9, 52.0, bones_source="nikki_cal")
    cap = cap_data.to_capture_input(CaptureInput)

    # Prior session had valid mounting (solved on 044516), then user turned +60 deg in the room
    # and OTPE converged GREEN to 31.4 cm thigh / 35.7 cm shin straps.
    prior_res = UnifiedCalibrationSolver.solve(
        cap,
        SolveConfig(
            fixed_bone_lengths=True,
            initial_bone_lengths_m=bones.copy(),
            prior_status="CALIBRATED",
            compute_strap_warm_start=False,
        ),
    )
    assert prior_res.solved
    q_turn60 = np.array(qrot_y_s(60.0 * DEG_TO_RAD), dtype=np.float64)
    for k in range(9):
        q_stand_turned = np.array(qmul_s(*q_turn60, *prior_res.q_raw_stand_eff[k]), dtype=np.float64)
        imus[k].set_raw_rot(float(q_stand_turned[0]), float(q_stand_turned[1]), float(q_stand_turned[2]), float(q_stand_turned[3]))
        imus[k].apply_continuous_mounting_from_stand(
            q_stand_turned,
            hmd_yaw_stand_rad=float(prior_res.world_yaw_stand_rad) + 60.0 * DEG_TO_RAD,
            mount_phi_rad=-float(prior_res.alpha_rad[k]) - 60.0 * DEG_TO_RAD,
        )
    learned = _build_learned_straps_314_357(bones)
    otpe = _seed_otpe_green(skel, learned)

    cal = ContinuousMountingCalibrator()
    base_ns = 1_000_000_000
    cal.start(nowNs=base_ns)
    hmd_pos = cap.hmd_pos
    hmd_rot = cap.hmd_rot
    q_raw = cap.q_raw
    a_raw = cap.a_raw
    t_sec = cap.t_sec
    conn_mask = cap.conn_mask
    n = int(cap.n_frames)
    for i in range(0, n, 2):
        t_ns = int(float(t_sec[i]) * 1e9) + base_ns
        skel.head_tracker.set_pos(float(hmd_pos[i, 0]), float(hmd_pos[i, 1]), float(hmd_pos[i, 2]))
        skel.head_tracker.set_raw_rot(float(hmd_rot[i, 0]), float(hmd_rot[i, 1]), float(hmd_rot[i, 2]), float(hmd_rot[i, 3]))
        skel.head_tracker.last_data_tick_ns = t_ns
        cm = int(conn_mask[i]) if conn_mask is not None else 0x1FF
        for k in range(9):
            imus[k].send_data = bool(cm & (1 << k))
            imus[k].set_raw_rot(float(q_raw[i, k, 0]), float(q_raw[i, k, 1]), float(q_raw[i, k, 2]), float(q_raw[i, k, 3]))
            imus[k].set_acc(float(a_raw[i, k, 0]), float(a_raw[i, k, 1]), float(a_raw[i, k, 2]))
            imus[k].last_data_tick_ns = t_ns
        cal.tick_from_skeleton(skel, nowNs=t_ns)

    out = cal.stop_and_apply(skel, otpe)
    assert out.valid, f"Auto-Mount stop_and_apply failed: {out.result.summary}"
    assert out.solved_strap_gamma is not None
    assert all(float(out.solved_strap_gamma[e]) < STRAP_GAMMA_OVERWRITE_THRESH for e in (2, 3, 4, 5))

    # Live IkHeadingManager calls on_mounting_reset immediately after stop_and_apply
    otpe.on_mounting_reset(skel, yaw_reset_included=True)

    # Verify 0 cm collapse: axial thigh ~31.4 cm and shin ~35.7 cm preserved (within tiny tilt projection tolerance)
    for e in (2, 3):
        assert otpe.is_edge_green(e) and otpe.is_edge_verifying(e)
        assert abs(float(otpe.u_hat[e, 4]) - 0.314) < 0.015, (
            f"End-to-end edge {e} thigh drifted to {otpe.u_hat[e, 4]*100:.1f} cm"
        )
    for e in (4, 5):
        assert otpe.is_edge_green(e) and otpe.is_edge_verifying(e)
        assert abs(float(otpe.u_hat[e, 4]) - 0.357) < 0.015, (
            f"End-to-end edge {e} shin drifted to {otpe.u_hat[e, 4]*100:.1f} cm"
        )


def test_per_edge_visualizer_trust_indicator_uses_is_edge_warm_trusted(tmp_path: Path) -> None:
    """_build_tracker_visuals queries per-edge is_edge_warm_trusted rather than global warm_started."""
    bones = fx.NIKKI_CAL_BONES_13.copy()
    skel, _ = _make_skeleton_9t(bones)
    mgr = IkHeadingManager(
        skel,
        config_path=tmp_path / "ik_heading_config.yml",
        start_background_worker=False,
    )
    try:
        learned = _build_learned_straps_314_357(bones)
        # Warm-load ONLY edges 2 & 3 (thighs), leaving edges 0, 1, 4, 5, 6, 7 cold
        partial_warm = {
            ALL_EDGES[2].name: learned[2].copy(),
            ALL_EDGES[3].name: learned[3].copy(),
        }
        loaded = int(mgr.otpe.load_warm_start_per_edge_guarded(partial_warm))
        assert loaded == 2
        assert bool(mgr.otpe.warm_started)
        assert mgr.otpe.is_edge_warm_trusted(2)
        assert not mgr.otpe.is_edge_warm_trusted(4)

        snap = mgr.force_refresh_snapshot()
        by_part = {v.bodyPart: v for v in snap.trackerVisuals}
        assert by_part["HIP"].learned, "HIP should be learned from warm edges 2/3"
        assert by_part["LEFT_UPPER_LEG"].learned, "L_TH should be learned from warm edge 2"
        assert by_part["RIGHT_UPPER_LEG"].learned, "R_TH should be learned from warm edge 3"
        assert not by_part["WAIST"].learned, "WAIST must NOT appear learned when edge 1 is cold"
        assert not by_part["CHEST"].learned, "CHEST must NOT appear learned when edge 1 is cold"
        assert not by_part["LEFT_LOWER_LEG"].learned, "L_SH must NOT appear learned when edge 4 is cold"
        assert not by_part["RIGHT_LOWER_LEG"].learned, "R_SH must NOT appear learned when edge 5 is cold"
        assert not by_part["LEFT_UPPER_ARM"].learned, "L_UA must NOT appear learned when edge 6 is cold"
        assert not by_part["RIGHT_UPPER_ARM"].learned, "R_UA must NOT appear learned when edge 7 is cold"
    finally:
        mgr.shutdown()
