"""Permanent automated regression tests for the Dec 7 live-event Python bugfixes.

Covers all 6 proven failure classes:
  - Bug 1: BgRef 300 s swap-bin window kill (transient 36 s same-hand swap episode
           must NOT abort arm solves; persistent full-window L/R swap still rejects).
  - Bug 2: Wave 3 re-calibration over CALIBRATED vrconfig with stock 0.35 m
           shouldersWidth solves freely, while custom user-measured 0.41 m stays pinned.
  - Bug 3: Quest Pro upward-tilted ergonomic grip (c_hat refinement prevents downward
           wrist bias and shouldersDistance drop while keeping optical/Vive untouched).
  - Bug 4: Single continuous planted deep squat block (~85 cm drop, g_eff ~ 1..2)
           reports positive lowerLeg gamma (llGamma > 0), while stand-only stays 0.0.
  - Bug 5 + Bug 6: Chained live seam: Wave 3 mounting (per-arm stance_dy) -> chest-tap
           impulse with K9 HDTF ON -> reset_trackers_yaw() -> zero 7-16 deg torso tilt
           latch AND upper arms preserve calibrated stance_dy within < 1 deg (cleared
           back to 0 on reset_full / reset_mounting / clear_mounting).

Pure ASCII (0 bytes > 127), zero SciPy/torch, parallel-safe.
"""
from __future__ import annotations

import math
import os
from contextlib import contextmanager
from typing import Any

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

from shark_py.shark import bg_reference_estimator as bgmod
from shark_py.shark.calib_mounting import ContinuousMountingCalibrator, MountingResult, SolveOutcome
from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator, ProportionsStatus
from shark_py.shark.calib_unified import solve_unified_calibration
from shark_py.shark.calib_unified_types import (
    BONE_LOWER_ARM,
    BONE_LOWER_LEG,
    BONE_SHOULDERS_DISTANCE,
    BONE_SHOULDERS_WIDTH,
    BONE_UPPER_ARM,
    CaptureInput,
    SolveConfig,
    is_custom_calibrated_shoulders_width,
)
from shark_py.shark.high_disturbance_filter import HighDisturbanceTrackerFilter
from shark_py.shark.ik_heading_manager import IkHeadingManager
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import (
    DEG_TO_RAD,
    RAD_TO_DEG,
    Quaternion,
    Vector3,
    mat3_to_q_s,
    qfrom_rotvec_s,
    qmul_s,
    qrot_s,
    qrot_y_s,
    qto_mat3_s,
    wrap_deg,
)
from shark_py.slimevr.tracker import Tracker, TrackerPosition, TrackerStatus
from shark_py.tests import _wave3_fixtures as fx


_IMU_POS9 = (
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


def _wxyz_to_xyzw(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (q[1], q[2], q[3], q[0])


def _quat_yaw_deg(q_wxyz: np.ndarray) -> float:
    m = np.empty(9, dtype=np.float64)
    qto_mat3_s(float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), m, 0)
    # Forward axis is -Z in SlimeVR: col2 = (m[2], m[5], m[8]); yaw = atan2(m[2], m[8])
    return math.degrees(math.atan2(float(m[2]), float(m[8])))


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    d = abs(
        float(q1[0]) * float(q2[0])
        + float(q1[1]) * float(q2[1])
        + float(q1[2]) * float(q2[2])
        + float(q1[3]) * float(q2[3])
    )
    return math.degrees(2.0 * math.acos(min(1.0, max(0.0, d))))


def _make_live_9t_skeleton() -> tuple[HumanSkeleton, Tracker, list[Tracker]]:
    head = Tracker(
        id=0,
        name="head",
        position=TrackerPosition.HEAD,
        status=TrackerStatus.OK,
        has_rot=True,
        has_pos=True,
        allow_velocity=True,
        is_hmd=True,
        send_data=True,
    )
    head.pos[:] = (0.0, 1.65, 0.0)
    head.rot[:] = (1.0, 0.0, 0.0, 0.0)
    head.raw_rot[:] = (1.0, 0.0, 0.0, 0.0)
    body = [
        Tracker(
            id=i + 1,
            name=f"imu{i}",
            position=pos,
            status=TrackerStatus.OK,
            has_rot=True,
            has_acc=True,
            is_imu=True,
            allow_reset=True,
            allow_mounting=True,
            send_data=True,
        )
        for i, pos in enumerate(_IMU_POS9)
    ]
    for tr in body:
        tr.rot[:] = (1.0, 0.0, 0.0, 0.0)
        tr.raw_rot[:] = (1.0, 0.0, 0.0, 0.0)
    skel = HumanSkeleton(trackers=[head, *body])
    skel.update_pose(1_000_000_000)
    return skel, head, body


def _feed_capture_to_proportions(cal: PhysicsProportionsCalibrator, cap: Any, *, include_hands: bool = True) -> HumanSkeleton:
    skel, head, body = _make_live_9t_skeleton()
    lh = Tracker(
        id=20,
        name="lhand",
        position=TrackerPosition.LEFT_HAND,
        status=TrackerStatus.OK,
        has_rot=True,
        has_pos=True,
        send_data=True,
    )
    rh = Tracker(
        id=21,
        name="rhand",
        position=TrackerPosition.RIGHT_HAND,
        status=TrackerStatus.OK,
        has_rot=True,
        has_pos=True,
        send_data=True,
    )
    if include_hands:
        skel.set_trackers([head, *body, lh, rh])
    cal.startCapture()
    n = int(cap.n_frames)
    for i in range(n):
        now_ns = int(1_000_000_000 + round(float(cap.t_sec[i]) * 1e9))
        head.pos[:] = cap.hmd_pos[i]
        head.raw_rot[:] = cap.hmd_rot_wxyz[i]
        head.rot[:] = cap.hmd_rot_wxyz[i]
        for k, tr in enumerate(body):
            tr.raw_rot[:] = cap.q_raw_wxyz[i, k]
            tr.rot[:] = cap.q_raw_wxyz[i, k]
            if cap.has_acceleration[k]:
                tr.acc[:] = cap.a_raw[i, k]
        if include_hands:
            if cap.has_hand_l[i]:
                lh.pos[:] = cap.hand_pos_l[i]
                lh.rot[:] = cap.hand_rot_l_wxyz[i]
                lh.raw_rot[:] = cap.hand_rot_l_wxyz[i]
            if cap.has_hand_r[i]:
                rh.pos[:] = cap.hand_pos_r[i]
                rh.rot[:] = cap.hand_rot_r_wxyz[i]
                rh.raw_rot[:] = cap.hand_rot_r_wxyz[i]
        cal.captureTickFromSkeleton(skel, now_ns)
    return skel


# ---------------------------------------------------------------------------
# Bug 1: BgRef 300 s swap-bin window kill immunity
# ---------------------------------------------------------------------------


@contextmanager
def _bgref_instance(bo: dict[str, float]):
    bg = bgmod.BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        bg.setEnabledState(True)
        bg.nominalLagS = bgmod.BackgroundReferenceEstimator.LAG_NOMINAL_S
        keys = (
            "headShift",
            "neckLength",
            "upperChestLen",
            "chestLen",
            "waistLen",
            "hipLen",
            "hipsWidth",
            "upperLegLen",
            "lowerLegLen",
            "shouldersWidth",
            "shouldersDistance",
            "upperArmLen",
            "lowerArmLen",
        )
        bg.setBoneOffsets(*(bo[k] for k in keys))
        bg.onFullReset()
        yield bg
    finally:
        bg.shutdown()


def _run_synthetic_bgref_arm_swap(swap_start_s: float, swap_end_s: float) -> tuple[Any, Any, int, int]:
    """Stream 110 s @ 50 Hz of active elbow curls with injected L/R drift and a swap window."""
    bo = {
        "headShift": 0.10,
        "neckLength": 0.08,
        "upperChestLen": 0.16,
        "chestLen": 0.16,
        "waistLen": 0.20,
        "hipLen": 0.04,
        "hipsWidth": 0.26,
        "upperLegLen": 0.42,
        "lowerLegLen": 0.50,
        "shouldersWidth": 0.36,
        "shouldersDistance": 0.10,
        "upperArmLen": 0.30,
        "lowerArmLen": 0.27,
    }
    l_ua = bo["upperArmLen"]
    deff = bo["lowerArmLen"] + float(bgmod.ARM_HMM_GRIP_CTRL_M)
    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    psi_l_true_deg = 18.0
    psi_r_true_deg = -16.0
    q_drift_l = qrot_y_s(math.radians(-psi_l_true_deg))
    q_drift_r = qrot_y_s(math.radians(-psi_r_true_deg))

    dur_s = 110.0
    hz = 50.0
    n = int(round(dur_s * hz))
    dt_ns = int(round(1e9 / hz))
    t0_ns = 100_000_000_000

    with _bgref_instance(bo) as bg:
        q_imu = np.zeros(36, dtype=np.float64)
        a_world = np.zeros(27, dtype=np.float64)
        fresh = np.ones(9, dtype=bool)
        q_hmd = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        w_x, w_z = 0.85, 0.55
        amp_x, amp_z = 0.75, 0.65
        for i in range(n):
            t_s = i / hz
            now_ns = t0_ns + i * dt_ns
            # Smooth horizontal figure-8 walking translation with exact analytic body acceleration
            # so BgRef observes CHEST (slot 2) cleanly (sigma < 5 deg) and enables the arm HMM.
            px = amp_x * math.sin(w_x * t_s)
            pz = amp_z * math.sin(w_z * t_s)
            ax = -amp_x * (w_x * w_x) * math.sin(w_x * t_s)
            az = -amp_z * (w_z * w_z) * math.sin(w_z * t_s)
            p_hmd = np.array([px, 1.65 + 0.004 * math.cos(0.9 * t_s), pz], dtype=np.float64)
            p_neck = np.array([p_hmd[0], p_hmd[1] - bo["neckLength"], p_hmd[2] + bo["headShift"]], dtype=np.float64)
            p_sh_l = np.array([p_neck[0] - ws, p_neck[1] - sd, p_neck[2]], dtype=np.float64)
            p_sh_r = np.array([p_neck[0] + ws, p_neck[1] - sd, p_neck[2]], dtype=np.float64)

            a_world[:] = 0.0
            for s in range(7):
                a_world[s * 3 + 0] = ax
                a_world[s * 3 + 2] = az

            # Distinct, smooth 3D arm motions + elbow curls passing BgRef G4/G5 gates (>45 deg tilt, >50 deg bend).
            # Spread left/right arms laterally outward so swapped controllers sit >15 cm closer to opposite shoulder.
            in_swap = swap_start_s <= t_s <= swap_end_s
            ua_l_p = math.radians(48.0 + 28.0 * math.sin(1.4 * t_s))
            ua_l_r = math.radians((-70.0 if in_swap else -52.0) - 18.0 * math.cos(1.1 * t_s))
            ua_l_y = math.radians(22.0 * math.sin(0.8 * t_s))
            el_l = math.radians(82.0 + 28.0 * math.sin(2.1 * t_s + 0.4))

            ua_r_p = math.radians(46.0 + 26.0 * math.cos(1.3 * t_s + 0.7))
            ua_r_r = math.radians((70.0 if in_swap else 54.0) + 18.0 * math.sin(1.0 * t_s + 0.3))
            ua_r_y = math.radians(-20.0 * math.cos(0.75 * t_s))
            el_r = math.radians(84.0 + 26.0 * math.cos(1.9 * t_s + 1.1))

            q_ua_l_true = fx.euler_yzx_deg_to_quat_wxyz(math.degrees(ua_l_y), math.degrees(ua_l_p), math.degrees(ua_l_r))
            q_ua_r_true = fx.euler_yzx_deg_to_quat_wxyz(math.degrees(ua_r_y), math.degrees(ua_r_p), math.degrees(ua_r_r))
            q_la_l_true = fx.euler_yzx_deg_to_quat_wxyz(math.degrees(ua_l_y), math.degrees(ua_l_p + el_l), math.degrees(ua_l_r))
            q_la_r_true = fx.euler_yzx_deg_to_quat_wxyz(math.degrees(ua_r_y), math.degrees(ua_r_p + el_r), math.degrees(ua_r_r))

            # Exact elbow + controller positions from true arm kinematics
            v_el_l = qrot_s(*q_ua_l_true, 0.0, -l_ua, 0.0)
            v_la_l = qrot_s(*q_la_l_true, 0.0, -deff, 0.0)
            p_lh_true = np.array([p_sh_l[0] + v_el_l[0] + v_la_l[0], p_sh_l[1] + v_el_l[1] + v_la_l[1], p_sh_l[2] + v_el_l[2] + v_la_l[2]], dtype=np.float64)

            v_el_r = qrot_s(*q_ua_r_true, 0.0, -l_ua, 0.0)
            v_la_r = qrot_s(*q_la_r_true, 0.0, -deff, 0.0)
            p_rh_true = np.array([p_sh_r[0] + v_el_r[0] + v_la_r[0], p_sh_r[1] + v_el_r[1] + v_la_r[1], p_sh_r[2] + v_el_r[2] + v_la_r[2]], dtype=np.float64)

            if in_swap:
                p_lh, p_rh = p_rh_true, p_lh_true
            else:
                p_lh, p_rh = p_lh_true, p_rh_true

            q_ua_l_meas = qmul_s(*q_drift_l, *q_ua_l_true)
            q_ua_r_meas = qmul_s(*q_drift_r, *q_ua_r_true)

            q_imu[:] = 0.0
            for s in range(7):
                q_imu[s * 4 + 3] = 1.0
            q_imu[7 * 4 : 8 * 4] = _wxyz_to_xyzw(q_ua_l_meas)
            q_imu[8 * 4 : 9 * 4] = _wxyz_to_xyzw(q_ua_r_meas)

            bg.ingestDirect(
                now_ns,
                q_imu,
                a_world,
                p_hmd,
                q_hmd,
                fresh,
                True,
                p_lh,
                True,
                p_rh,
                True,
                False,
                True,
                True,
                False,
            )

        t_end_ns = t0_ns + (n - 1) * dt_ns
        solved = bg.solveWindowSyncForReplay(t_end_ns, 0.0)
        assert solved is True
        bg.advanceReplayPublish(t_end_ns)
        res = bgmod.BackgroundReferenceResult()
        res.copyFrom(bg.getLatestResult())
        diag = bg.getLastDiagSummary()
        # Count swap bins from last arm side in arena_grid_locw (sanity check that swap detector fired)
        glw = bg.state.arena_grid_locw
        sb_last = int(np.sum(glw[bgmod.LOCW_BIN_SWAP : bgmod.LOCW_BIN_SWAP + bgmod.MAX_GRID] > 0.5))
        return res, diag, sb_last, int(res.armCtrlActiveMask)


@pytest.mark.slow
def test_bug1_bgref_transient_swap_bins_unlock_arm_solve_and_majority_swap_blocks() -> None:
    """Bug 1: 36 s transient swap episode must NOT abort arm HMM; full-window swap still blocks."""
    # Case A: 36 s swap episode (3-4 swap bins) followed by clean curls -> arms MUST unlock and recover yaw!
    res_tr, diag_tr, sb_tr, arm_mask_tr = _run_synthetic_bgref_arm_swap(12.0, 48.0)
    assert res_tr.valid is True
    assert sb_tr >= 2, f"Expected >= 2 swap bins flagged to exercise Bug 1 path, got sb={sb_tr}"
    assert int(diag_tr.armFixBActiveMask) != 0, f"Transient 36 s swap wrongly killed arm solves (sb={sb_tr})"
    assert arm_mask_tr != 0 and int(res_tr.obsState[7]) > 0 and int(res_tr.obsState[8]) > 0, (
        f"Arm slots not observed: armCtrlActiveMask=0x{arm_mask_tr:x}, obsState={res_tr.obsState.tolist()}"
    )
    err_l = abs(wrap_deg(float(res_tr.psiBgDeg[7]) - 18.0))
    err_r = abs(wrap_deg(float(res_tr.psiBgDeg[8]) - (-16.0)))
    assert err_l < 5.0 and err_r < 5.0, (
        f"Arm yaw recovery inaccurate after transient swap: L={float(res_tr.psiBgDeg[7]):.2f} (true 18), "
        f"R={float(res_tr.psiBgDeg[8]):.2f} (true -16)"
    )

    # Case B: Persistent full-window swap (majority swap sb >= ab) -> arms MUST remain blocked!
    res_maj, diag_maj, sb_maj, arm_mask_maj = _run_synthetic_bgref_arm_swap(0.0, 110.0)
    assert sb_maj >= 2, f"Expected swap bins flagged in full-swap case, got sb={sb_maj}"
    assert int(diag_maj.armFixBActiveMask) == 0, f"Majority swap must still block arm solves, got mask={diag_maj.armFixBActiveMask}"
    assert arm_mask_maj == 0 and int(res_maj.obsState[7]) == 0 and int(res_maj.obsState[8]) == 0, (
        f"Majority swap leaked arm solve: armCtrlActiveMask=0x{arm_mask_maj:x}, obsState={res_maj.obsState.tolist()}"
    )


# ---------------------------------------------------------------------------
# Bug 2: Wave 3 recalibration over CALIBRATED vrconfig with stock 0.35 m
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_bug2_wave3_recalibration_unpins_stock_035_and_preserves_custom() -> None:
    """Bug 2: Stock 0.35 m / 0.36 m shouldersWidth under CALIBRATED must solve freely; 0.41 m stays pinned."""
    assert is_custom_calibrated_shoulders_width(ProportionsStatus.CALIBRATED, 0.35) is False
    assert is_custom_calibrated_shoulders_width(ProportionsStatus.CALIBRATED, 0.3515) is False
    assert is_custom_calibrated_shoulders_width(ProportionsStatus.CALIBRATED, 0.36) is False
    assert is_custom_calibrated_shoulders_width(ProportionsStatus.CALIBRATED, 0.3585) is False
    assert is_custom_calibrated_shoulders_width(ProportionsStatus.CALIBRATED, 0.41) is True
    assert is_custom_calibrated_shoulders_width(ProportionsStatus.CALIBRATED, 0.32) is True
    assert is_custom_calibrated_shoulders_width(ProportionsStatus.CALIBRATED, 0.10) is False
    assert is_custom_calibrated_shoulders_width(ProportionsStatus.CALIBRATED, float("nan")) is False
    assert is_custom_calibrated_shoulders_width(ProportionsStatus.CALIBRATED, None) is False
    assert is_custom_calibrated_shoulders_width(ProportionsStatus.RAW_DEFAULT, 0.41) is False

    # Subject with narrower true shoulders (31.5 cm) recalibrating over a CALIBRATED vrconfig
    bundle = fx.generate_ppct_proportional_9t_capture(
        eye_m=1.60,
        sh_width_override_m=0.315,
        sh_dist_override_m=0.105,
        ua_len_override_m=0.30,
        la_len_override_m=0.27,
        include_hands=True,
    )

    # Case A: CALIBRATED skeleton with untouched stock shouldersWidth = 0.35 m -> must unpin and update!
    cal_stock = PhysicsProportionsCalibrator()
    skel_stock = _feed_capture_to_proportions(cal_stock, bundle.capture, include_hands=True)
    skel_stock.offsets[int(SkeletonConfigOffsets.SHOULDERS_WIDTH)] = 0.35
    skel_stock.offsets[int(SkeletonConfigOffsets.UPPER_LEG)] = 0.44  # marks skeleton CALIBRATED
    prop_stock = cal_stock.stop_and_solve(skel_stock, 0.0, None, False)
    assert prop_stock.ok and prop_stock.arms_solved
    assert SkeletonConfigOffsets.SHOULDERS_WIDTH in prop_stock.proposed_meters, (
        "Stock 0.35 m shouldersWidth must be updated on CALIBRATED re-calibration"
    )
    solved_shw_cm = float(prop_stock.proposed_meters[SkeletonConfigOffsets.SHOULDERS_WIDTH]) * 100.0
    assert abs(solved_shw_cm - 31.5) <= 2.0 and solved_shw_cm < 34.0, (
        f"Stock 0.35 m shouldersWidth stayed pinned: got {solved_shw_cm:.2f} cm (true 31.5 cm)"
    )

    # Case B: CALIBRATED skeleton with custom user-measured 0.41 m -> must stay pinned!
    cal_custom = PhysicsProportionsCalibrator()
    skel_custom = _feed_capture_to_proportions(cal_custom, bundle.capture, include_hands=True)
    skel_custom.offsets[int(SkeletonConfigOffsets.SHOULDERS_WIDTH)] = 0.41
    skel_custom.offsets[int(SkeletonConfigOffsets.UPPER_LEG)] = 0.44
    prop_custom = cal_custom.stop_and_solve(skel_custom, 0.0, None, False)
    assert prop_custom.ok and prop_custom.arms_solved
    if SkeletonConfigOffsets.SHOULDERS_WIDTH in prop_custom.proposed_meters:
        assert abs(float(prop_custom.proposed_meters[SkeletonConfigOffsets.SHOULDERS_WIDTH]) - 0.41) <= 1e-6


# ---------------------------------------------------------------------------
# Bug 3: Quest Pro upward-tilted T-pose grip c_hat refinement
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_bug3_quest_pro_angled_grip_recovers_wrist_and_shoulders_distance() -> None:
    """Bug 3: Mirror-symmetric Quest Pro grip (~28 deg off Vive wand) must not bias shouldersDistance."""
    bundle = fx.generate_ppct_proportional_9t_capture(
        eye_m=1.70,
        sh_width_override_m=0.33,
        sh_dist_override_m=0.105,
        ua_len_override_m=0.31,
        la_len_override_m=0.29,
        include_hands=True,
    )
    cap = bundle.capture

    # Construct realistic Quest Pro controller poses where the palm sits d_hand beyond the
    # anatomical wrist along the forearm extension (-Y_la) and the controller local frame has
    # forearm-inward unit vector c_qpro = (+/-0.24, +0.52, -0.80) (~28 deg off Vive wand).
    def _make_q_la_to_ctrl(c_ctrl: np.ndarray) -> tuple[float, float, float, float]:
        r1 = c_ctrl / float(np.linalg.norm(c_ctrl))
        x0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        r0 = x0 - float(np.dot(x0, r1)) * r1
        r0 /= float(np.linalg.norm(r0))
        r2 = np.cross(r0, r1)
        r_loc = np.vstack([r0, r1, r2])
        return mat3_to_q_s(r_loc.ravel(), 0)

    c_qpro_l = np.array([+0.24, +0.52, -0.80], dtype=np.float64)
    c_qpro_r = np.array([-0.24, +0.52, -0.80], dtype=np.float64)
    q_l2c_l = _make_q_la_to_ctrl(c_qpro_l)
    q_l2c_r = _make_q_la_to_ctrl(c_qpro_r)
    half_h = fx.euler_yzx_deg_to_quat_wxyz(180.0, 0.0, 0.0)
    d_hand = math.hypot(fx.R_RAD_CTRL, fx.R_AX_CTRL)

    for i in range(int(cap.n_frames)):
        for q_h_arr, p_h_arr, q_l2c in (
            (cap.hand_rot_l_wxyz, cap.hand_pos_l, q_l2c_l),
            (cap.hand_rot_r_wxyz, cap.hand_pos_r, q_l2c_r),
        ):
            qc = q_h_arr[i]
            ow = qrot_s(float(qc[0]), float(qc[1]), float(qc[2]), float(qc[3]), 0.0, fx.R_RAD_CTRL, -fx.R_AX_CTRL)
            p_w = p_h_arr[i] + np.array(ow, dtype=np.float64)
            q_la = qmul_s(float(qc[0]), float(qc[1]), float(qc[2]), float(qc[3]), *half_h)
            u_in = np.array(qrot_s(*q_la, 0.0, 1.0, 0.0), dtype=np.float64)
            p_h_arr[i] = p_w - d_hand * u_in
            q_h_arr[i] = qmul_s(*q_la, *q_l2c)

    ci = cap.to_capture_input(CaptureInput)
    res = solve_unified_calibration(ci, SolveConfig(initial_bone_lengths_m=fx.RAW_DEFAULT_BONES_13, fixed_bone_lengths=False))
    assert res.solved and res.arms_solved
    shd_cm = float(res.bone_lengths_m[BONE_SHOULDERS_DISTANCE]) * 100.0
    ua_cm = float(res.bone_lengths_m[BONE_UPPER_ARM]) * 100.0
    la_cm = float(res.bone_lengths_m[BONE_LOWER_ARM]) * 100.0
    assert abs(shd_cm - 10.5) <= 2.5, f"Quest Pro grip biased shouldersDistance={shd_cm:.2f} cm (true 10.5 cm)"
    assert abs(ua_cm - 31.0) <= 2.0, f"Quest Pro grip biased upperArm={ua_cm:.2f} cm (true 31.0 cm)"
    assert abs(la_cm - 29.0) <= 2.0, f"Quest Pro grip biased lowerArm={la_cm:.2f} cm (true 29.0 cm)"
    assert float(res.arm_rms_cm) <= 2.5, f"Quest Pro grip arm_rms too high: {res.arm_rms_cm:.2f} cm"

    # Negative guard: standard SteamVR Vive wand (-Z_ctrl aligned along forearm, c_vive = (0, h_y, -h_z) / d_hand)
    # must NOT be shifted or degraded by c_hat grip refinement.
    bundle_v = fx.generate_ppct_proportional_9t_capture(
        eye_m=1.70,
        sh_width_override_m=0.33,
        sh_dist_override_m=0.105,
        ua_len_override_m=0.31,
        la_len_override_m=0.29,
        include_hands=True,
    )
    cap_v = bundle_v.capture
    c_vive = np.array([0.0, fx.R_RAD_CTRL, -fx.R_AX_CTRL], dtype=np.float64)
    q_l2c_v = _make_q_la_to_ctrl(c_vive)
    for i in range(int(cap_v.n_frames)):
        for q_h_arr, p_h_arr in (
            (cap_v.hand_rot_l_wxyz, cap_v.hand_pos_l),
            (cap_v.hand_rot_r_wxyz, cap_v.hand_pos_r),
        ):
            qc = q_h_arr[i]
            ow = qrot_s(float(qc[0]), float(qc[1]), float(qc[2]), float(qc[3]), 0.0, fx.R_RAD_CTRL, -fx.R_AX_CTRL)
            p_w = p_h_arr[i] + np.array(ow, dtype=np.float64)
            q_la = qmul_s(float(qc[0]), float(qc[1]), float(qc[2]), float(qc[3]), *half_h)
            u_in = np.array(qrot_s(*q_la, 0.0, 1.0, 0.0), dtype=np.float64)
            p_h_arr[i] = p_w - d_hand * u_in
            q_h_arr[i] = qmul_s(*q_la, *q_l2c_v)
    res_v = solve_unified_calibration(
        cap_v.to_capture_input(CaptureInput),
        SolveConfig(initial_bone_lengths_m=fx.RAW_DEFAULT_BONES_13, fixed_bone_lengths=False),
    )
    assert res_v.solved and res_v.arms_solved
    assert abs(float(res_v.bone_lengths_m[BONE_SHOULDERS_DISTANCE]) * 100.0 - 10.5) <= 1.0
    assert abs(float(res_v.bone_lengths_m[BONE_UPPER_ARM]) * 100.0 - 31.0) <= 1.0
    assert abs(float(res_v.bone_lengths_m[BONE_LOWER_ARM]) * 100.0 - 29.0) <= 1.0
    assert float(res_v.arm_rms_cm) <= 1.0


# ---------------------------------------------------------------------------
# Bug 4: Single continuous deep squat block reports positive llGamma
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_bug4_single_continuous_deep_squat_block_unlocks_ll_gamma() -> None:
    """Bug 4: Single planted ~80 cm deep squat block must yield llGamma > 0; stand-only stays 0.0."""
    # generate_ppct_proportional_9t_capture keeps both feet planted in one continuous stance spot
    # (zero walking steps, g_eff ~ 1.0..1.5) while executing deep knee/hip squats.
    bundle = fx.generate_ppct_proportional_9t_capture(
        eye_m=1.70,
        y_floor_m=0.0,
        hz=50.0,
        include_hands=False,
    )
    ci = bundle.capture.to_capture_input(CaptureInput)
    res = solve_unified_calibration(ci, SolveConfig(initial_bone_lengths_m=fx.RAW_DEFAULT_BONES_13, fixed_bone_lengths=False))
    assert res.solved
    ll_gamma = float(res.bone_gamma[BONE_LOWER_LEG])
    ll_err_cm = abs(float(res.bone_lengths_m[BONE_LOWER_LEG]) - float(bundle.true_bones_13[BONE_LOWER_LEG])) * 100.0
    assert ll_gamma > 0.15, f"Single-block planted deep squat falsely clamped llGamma={ll_gamma:.3f}"
    assert ll_err_cm < 3.0, f"Single-block deep squat lowerLeg error too large: {ll_err_cm:.2f} cm"

    # Negative guard: stand-only capture MUST still report llGamma == 0.0
    stand_bundle = fx.generate_static_stand_only_capture(eye_m=1.70)
    res_stand = solve_unified_calibration(
        stand_bundle.capture.to_capture_input(CaptureInput),
        SolveConfig(initial_bone_lengths_m=fx.RAW_DEFAULT_BONES_13, fixed_bone_lengths=False),
    )
    assert res_stand.solved
    assert float(res_stand.bone_gamma[BONE_LOWER_LEG]) < 0.01, (
        f"Stand-only capture leaked llGamma={float(res_stand.bone_gamma[BONE_LOWER_LEG]):.4f}"
    )


# ---------------------------------------------------------------------------
# Bug 5 + Bug 6: Chained live seam (Wave 3 mounting -> chest-tap HDTF -> yaw reset)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_bug5_bug6_wave3_mounting_chest_tap_hdtf_and_yaw_reset_seam() -> None:
    """Bugs 5 & 6: Chest tap with HDTF ON causes zero torso latch; yaw reset preserves arm stance_dy."""
    skel, head, body = _make_live_9t_skeleton()
    ikm = IkHeadingManager(skel)
    ikm.high_disturbance.enabled = True
    hdf = ikm.high_disturbance

    # 1. Apply a Wave 3 mounting SolveOutcome carrying realistic anatomical arm stance_dy
    l_stance_deg = -27.0
    r_stance_deg = 17.0
    stance_dy = np.zeros(9, dtype=np.float64)
    stance_dy[7] = math.radians(l_stance_deg)
    stance_dy[8] = math.radians(r_stance_deg)
    # Also verify non-arm slots with non-zero stance_dy are NOT given yaw_reset_offset_rad
    stance_dy[2] = math.radians(12.0)

    q_stand = np.zeros((9, 4), dtype=np.float64)
    q_stand[:, 0] = 1.0
    # Suppose in neutral standing pose L_UA and R_UA sit at their natural stance_dy yaw
    q_stand[7] = np.array(qrot_y_s(math.radians(l_stance_deg)), dtype=np.float64)
    q_stand[8] = np.array(qrot_y_s(math.radians(r_stance_deg)), dtype=np.float64)

    outcome = SolveOutcome(
        valid=True,
        standLocked=True,
        qRawStand=[Quaternion(*q_stand[k]) for k in range(9)],
        hmdYawStandRad=0.0,
        phiRad=np.zeros(9, dtype=np.float64),
        peakTiltDeg=np.full(9, 45.0, dtype=np.float64),
        planarity=np.full(9, 0.9, dtype=np.float64),
        confident=np.ones(9, dtype=bool),
        connected=np.ones(9, dtype=bool),
        mermaidRefined=False,
        mermaidDeltaDeg=np.zeros(9, dtype=np.float64),
        walkFwdSamples=0,
        result=MountingResult(appliedCount=9, totalCount=9, skippedParts=[], mermaidRefined=False, summary="ok"),
        endDriftRad=np.zeros(9, dtype=np.float64),
        stanceDyRad=stance_dy,
    )
    applied = ContinuousMountingCalibrator.applyOutcomeToSkeleton(outcome, skel)
    assert applied == 9
    assert abs(math.degrees(float(body[7]._soa.yaw_reset_offset_rad[body[7]._slot])) - l_stance_deg) < 1e-6
    assert abs(math.degrees(float(body[8]._soa.yaw_reset_offset_rad[body[8]._slot])) - r_stance_deg) < 1e-6
    assert abs(float(body[2]._soa.yaw_reset_offset_rad[body[2]._slot])) < 1e-9

    # 2. Control verification: an un-suppressed chest-tap knock triggers K9 disturbance/damping
    hdf_ctrl = HighDisturbanceTrackerFilter(enabled=True)
    q_id = Quaternion.IDENTITY
    p_hmd = Vector3(0.0, 1.65, 0.0)
    a0 = np.zeros((9, 3), dtype=np.float64)
    fr9 = [True] * 9
    ag9 = [2.0] * 9
    for _ in range(60):
        hdf_ctrl.stepDirect(0.01, p_hmd, q_id, [q_id] * 9, a0, fr9, True, True, True, True, None, None, ag9, 0)
    q_knock = [q_id] * 9
    a_knock = a0.copy()
    q_knock[2] = Quaternion(*qfrom_rotvec_s(math.radians(22.0), 0.0, math.radians(-12.0)))
    a_knock[2] = (15.0, -45.0, 30.0)
    ctrl_max_dist = 0.0
    for _ in range(12):
        hdf_ctrl.stepDirect(0.01, p_hmd, q_id, q_knock, a_knock, fr9, True, True, True, True, None, None, ag9, 0)
        ctrl_max_dist = max(ctrl_max_dist, float(hdf_ctrl.get_slot_disturbance_score(2)))
    assert ctrl_max_dist > 0.25, f"Control knock failed to excite K9 detector (score={ctrl_max_dist:.3f})"

    # 3. Bug 5: Fire ikm.on_tap_impulse(SLOT_CHEST, hold_s=1.5) before/during chest taps -> ZERO tilt latch!
    for _ in range(60):
        hdf.stepDirect(0.01, p_hmd, q_id, [q_id] * 9, a0, fr9, True, True, True, True, None, None, ag9, 0)
    ikm.on_tap_impulse(2, hold_s=1.5)
    out4 = np.zeros(4, dtype=np.float64)
    q_meas_arr = np.array([q_knock[2].w, q_knock[2].x, q_knock[2].y, q_knock[2].z], dtype=np.float64)
    for _ in range(12):
        hdf.stepDirect(0.01, p_hmd, q_id, q_knock, a_knock, fr9, True, True, True, True, None, None, ag9, 0)
        assert not hdf.is_slot_damped(2), "Tap-suppressed CHEST slot must NOT be damped"
        hdf.copyEffectiveSlotQuatWxyz(2, out4)
        assert _quat_angle_deg(out4, q_meas_arr) < 0.5, "Tap-suppressed CHEST leaked phiHold tilt offset"
    # Return chest to upright, fire a yaw reset (rc: 0 -> 1) while inside the 1.5 s tap-suppression window,
    # then apply a follow-through chest knock: N_TAP_SUPPRESS must survive is_rc (on_yaw_reset)!
    q_id_arr = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # Also guard non-finite hold_s (must not poison N_TAP_SUPPRESS with NaN or +inf)
    ikm.on_tap_impulse(2, hold_s=float("nan"))
    ikm.on_tap_impulse(2, hold_s=float("inf"))
    assert math.isfinite(float(hdf.state.ns[10, 2])) and float(hdf.state.ns[10, 2]) <= float(hdf.state.f64[0]) + 10.1
    hdf.stepDirect(0.01, p_hmd, q_id, [q_id] * 9, a0, fr9, True, True, True, True, None, None, ag9, 1)
    for _ in range(10):
        hdf.stepDirect(0.01, p_hmd, q_id, q_knock, a_knock, fr9, True, True, True, True, None, None, ag9, 1)
        assert not hdf.is_slot_damped(2), "Tap suppression was wiped by is_rc yaw reset"
        hdf.copyEffectiveSlotQuatWxyz(2, out4)
        assert _quat_angle_deg(out4, q_meas_arr) < 0.5, "Post-rc follow-through knock leaked phiHold tilt"
    for _ in range(20):
        hdf.stepDirect(0.01, p_hmd, q_id, [q_id] * 9, a0, fr9, True, True, True, True, None, None, ag9, 1)
    hdf.copyEffectiveSlotQuatWxyz(2, out4)
    assert not hdf.is_slot_damped(2)
    assert _quat_angle_deg(out4, q_id_arr) < 0.5, f"Residual torso tilt latched after chest tap: {_quat_angle_deg(out4, q_id_arr):.2f} deg"

    # 4. Bug 6: Inject gyro yaw drift on upper arms + chest, then run live Yaw Reset ->
    #    drift zeroed while L_UA/R_UA preserve calibrated stance_dy (-27 / +17 deg)!
    head.rot[:] = (1.0, 0.0, 0.0, 0.0)
    head.raw_rot[:] = (1.0, 0.0, 0.0, 0.0)
    for k, tr in enumerate(body):
        tr.raw_rot[:] = q_stand[k]
    # Simulate +12 deg gyro drift on L_UA, -9 deg on R_UA, +14 deg on CHEST
    body[7].raw_rot[:] = qmul_s(*qrot_y_s(math.radians(12.0)), *q_stand[7])
    body[8].raw_rot[:] = qmul_s(*qrot_y_s(math.radians(-9.0)), *q_stand[8])
    body[2].raw_rot[:] = qmul_s(*qrot_y_s(math.radians(14.0)), *q_stand[2])

    skel.reset_trackers_yaw()
    ikm.on_yaw_reset()

    l_yaw_post = _quat_yaw_deg(body[7].get_adjusted_rot())
    r_yaw_post = _quat_yaw_deg(body[8].get_adjusted_rot())
    ch_yaw_post = _quat_yaw_deg(body[2].get_adjusted_rot())
    assert abs(wrap_deg(l_yaw_post - l_stance_deg)) < 1.0, (
        f"L_UA yaw reset wiped stance_dy: got {l_yaw_post:.2f} deg, expected {l_stance_deg:.2f} deg"
    )
    assert abs(wrap_deg(r_yaw_post - r_stance_deg)) < 1.0, (
        f"R_UA yaw reset wiped stance_dy: got {r_yaw_post:.2f} deg, expected {r_stance_deg:.2f} deg"
    )
    assert abs(wrap_deg(ch_yaw_post)) < 0.5, f"CHEST yaw reset expected ~0 deg, got {ch_yaw_post:.2f} deg"

    # 5. Full reset / clear mounting / reset mounting MUST all clear yaw_reset_offset_rad back to 0.0!
    body[7].reset_full(head.rot)
    body[8].clear_mounting()
    assert abs(float(body[7]._soa.yaw_reset_offset_rad[body[7]._slot])) < 1e-9
    assert abs(float(body[8]._soa.yaw_reset_offset_rad[body[8]._slot])) < 1e-9
    body[7].reset_yaw(head.rot)
    body[8].reset_yaw(head.rot)
    assert abs(wrap_deg(_quat_yaw_deg(body[7].get_adjusted_rot()))) < 0.5
    assert abs(wrap_deg(_quat_yaw_deg(body[8].get_adjusted_rot()))) < 0.5

    # Re-apply outcome and verify reset_mounting() also clears yaw_reset_offset_rad
    assert ContinuousMountingCalibrator.applyOutcomeToSkeleton(outcome, skel) == 9
    assert abs(math.degrees(float(body[7]._soa.yaw_reset_offset_rad[body[7]._slot])) - l_stance_deg) < 1e-6
    body[7].reset_mounting(head.rot)
    assert abs(float(body[7]._soa.yaw_reset_offset_rad[body[7]._slot])) < 1e-9
    body[7].reset_yaw(head.rot)
    assert abs(wrap_deg(_quat_yaw_deg(body[7].get_adjusted_rot()))) < 0.5
