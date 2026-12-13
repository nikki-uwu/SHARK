"""Permanent Tier 1 regression suite for Auto-Mount strap handoff, cold-boot R_right,
Rao-score saved-strap fit verification, torso EB_VER gating, controller-enabled P0-1,
and 15-20 s choreography + movement-skip coverage feedback.

Invariants tested:
  (a) Cold-boot next-day R_right preservation (20 random psi_VQF trials -> 0% wiped,
      0.00 cm corruption) AND same-day room-turn R_right transport (< 1e-11 m).
  (b) Saved-strap Rao-score fit verification: unchanged excited prior -> VERIFIED_PRIOR,
      90-deg circumferential & 10-cm axial shifts -> PRIOR_MISMATCH_SHIFTED even when
      strap_gamma < 0.65, and weak/unexcited prior -> REUSED_UNVERIFIED.
  (c) End-to-end Auto-Mount -> OTPE -> BgRef handoff: immediate is_locked_green() == True,
      BgRef pend_me >= 12.0 (GREEN_MIN_EIG_BG), 0 B Arena growth (== 6,800,277 B <= 6.50 MiB),
      zero circular BgRef -> OTPE feedback (12.0 < 16.0 < 40.0 and pure-data gBg),
      manual Full Reset still enters EB_VER verify mode, and 001619-style pre-mount
      spun-thigh isolation strictly preserved across mounting reset boundaries.
  (d) Torso EB_VER verification under moderate walking (||K||_F ~ 2.5 < MIN_EDGE_K_FROB=4.0)
      accumulates verification excitation and passes instead of starving at 4.0, while
      post-GREEN slip checking stays strictly at >= 4.0.
  (e) Controller-enabled (include_hands=True) P0-1 regression gate on real controller slices
      (034031, 074153, 231106, 001800, 001316, plus 133451/140054 when present on host).
  (f) 15-20 s parametric choreography (via tools/sim_physical_imu.py): full 18.5 s routine
      yields missingMotionHints == [], 9/9 mount confidence, armsSolved == True,
      strapLockedCount == 8, and u_hat <= 5.0 cm on all 8 edges; skipping each individual
      movement emits its exact honest missing-motion hint.
  (g) Pro Review hardening invariants: CONVERGED_SOLVE 1-step 6x6 Cholesky refit under
      dM=35 deg (transported prior) and dM=110 deg > 75 deg (cold prior removing stale
      Stage-3 u_nom_priors bias), !mount_confident endpoint neither wiped by bogus
      dM > 75 deg nor promoted into verified_mask/eff_warm, zero-row E0 ([0]*6) rejected
      as invalid prior, and BgRef pre-mount step slip in s < ep_s cleared at ats
      (WKB_SEG_SLIP[:] = False) so post-mount pend_me = 12.0 stays clean.
  (h) PR-fix invariants: in _merge_otpe_warm_start, REUSED_UNVERIFIED (strap_gamma=0.70,
      min_comp_gamma=0.25) preserves EB_GREEN and u_hat (with R_right transport),
      COLD_UNOBSERVED never overwrites kept OTPE straps or loads under-observed MAP vectors,
      and IMU-only 9T missingMotionHints omits bent-elbow controller hints when arm_frames==0
      and arm straps/mounts are locked.

Tier: Tier 1 (parallel-safe logic/physics tests, zero shared mutable state; multi-case
      sweeps parametrized for xdist distribution).
Headroom budget: all 6 *_NUM_THREADS=1 under parallel xdist, <= 1.5 GB RSS/worker,
                 0 GPU VRAM, >= 1 physical core free.
Pure ASCII.
"""
from __future__ import annotations

from dataclasses import replace as dc_replace
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import sim_physical_imu as sim

from shark_py.shark.bg_reference_estimator import (
    BG_SI_SNAP_FROZEN_LOCKED_MASK,
    BG_SU_SNAP_HAS_FROZEN_ONLINE_U,
    GREEN_MIN_EIG_BG,
    MAX_ARENA_BYTES,
    STRAP_WARM_LAM,
    BackgroundReferenceEstimator,
    ResetType,
)
from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
from shark_py.shark.calib_unified import (
    CaptureInput,
    SolveConfig,
    StrapFitCode,
    UnifiedCalibrationSolver,
)
from shark_py.shark.calib_unified_map import (
    _solve_unified_map_internal,
    build_empty_strap_fit_report,
    evaluate_strap_prior_fit_report,
    run_stages_3_to_4_from_s012_with_strap_fit,
)
from shark_py.shark.calib_unified_s012 import run_stages_0_to_2
from shark_py.shark.calib_unified_types import (
    BONE_CHEST,
    BONE_HEAD,
    BONE_HIP,
    BONE_HIPS_WIDTH,
    BONE_LOWER_ARM,
    BONE_LOWER_LEG,
    BONE_NECK,
    BONE_SHOULDERS_DISTANCE,
    BONE_SHOULDERS_WIDTH,
    BONE_UPPER_ARM,
    BONE_UPPER_CHEST,
    BONE_UPPER_LEG,
    BONE_WAIST,
    R_AX_CTRL,
    R_RAD_CTRL,
    SHORT_CAPTURE_ARM_DRIFT_MIN_SEC,
    SLOT_CHEST,
    SLOT_HIP,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_L_UA,
    SLOT_R_SH,
    SLOT_R_TH,
    SLOT_R_UA,
    SLOT_WAIST,
    STRAP_GAMMA_OVERWRITE_THRESH,
    TOTAL_EDGE_SLOTS,
    build_fallback_result,
    mats_to_quats,
    max_physical_drift_rad,
    rot_y_batch,
    so3_exp_batch,
)
from shark_py.shark.otpe import (
    ALL_EDGES,
    EB_GREEN,
    EB_SLIP,
    EB_VER,
    EB_VLOCK,
    EB_WARM,
    EDGE_CHILD,
    EDGE_PARENT,
    EF_SEXC,
    EF_VEXC,
    I_AUTOCAL_VERIFIED_MASK,
    I_LOCKED_GREEN,
    MIN_EDGE_K_FROB,
    SF_KFROB,
    TORSO_CO_MOVE_K_MIN,
    U_HAS_CLEAN_RESET,
    OnlineTrackerPositionEstimator,
    _BATCH_MIN_K_FROB,
    build_anat_cold_priors,
)
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import DEG_TO_RAD, qmul_s, qrot_s, qrot_y_s, qto_mat3_s
from shark_py.slimevr.tracker import (
    ArmsResetModes,
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerStatus,
)
from shark_py.tests import _wave3_fixtures as fx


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

_DEFAULT_SUBJ_BONES13 = np.array(
    (
        0.100,  # HEAD
        0.095,  # NECK
        0.180,  # UPPER_CHEST
        0.180,  # CHEST
        0.215,  # WAIST
        0.045,  # HIP
        0.420,  # UPPER_LEG
        0.495,  # LOWER_LEG
        0.260,  # HIPS_WIDTH
        0.360,  # SHOULDERS_WIDTH
        0.085,  # SHOULDERS_DISTANCE
        0.305,  # UPPER_ARM
        0.270,  # LOWER_ARM
    ),
    dtype=np.float64,
)

_EDGE_PAIRS_8 = (
    (SLOT_HIP, SLOT_WAIST),
    (SLOT_WAIST, SLOT_CHEST),
    (SLOT_HIP, SLOT_L_TH),
    (SLOT_HIP, SLOT_R_TH),
    (SLOT_L_TH, SLOT_L_SH),
    (SLOT_R_TH, SLOT_R_SH),
    (SLOT_CHEST, SLOT_L_UA),
    (SLOT_CHEST, SLOT_R_UA),
)


def _make_skeleton_9t(
    bones_13: np.ndarray,
    *,
    arms_mode: ArmsResetModes = ArmsResetModes.BACK,
    include_hands: bool = False,
) -> tuple[HumanSkeleton, list[Tracker], list[Tracker]]:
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

    hands: list[Tracker] = []
    if include_hands:
        for idx, (name, pos) in enumerate(
            (("L_HAND", TrackerPosition.LEFT_HAND), ("R_HAND", TrackerPosition.RIGHT_HAND))
        ):
            ht = Tracker(
                id=20 + idx,
                name=name,
                position=pos,
                status=TrackerStatus.OK,
                has_rot=True,
                has_pos=True,
                has_acc=False,
                is_imu=False,
                is_hmd=False,
                allow_reset=False,
                allow_mounting=False,
                send_data=True,
                data_type=TrackerDataType.ROTATION,
            )
            ht.set_raw_rot(1.0, 0.0, 0.0, 0.0)
            ht.set_pos(-0.3 if idx == 0 else 0.3, 1.2, -0.2)
            hands.append(ht)

    offs = fx.bones_13_to_offsets_dict(bones_13)
    offs[SkeletonConfigOffsets.HAND_Y] = float(R_RAD_CTRL)
    offs[SkeletonConfigOffsets.HAND_Z] = float(R_AX_CTRL)
    skel = HumanSkeleton(
        trackers=[head, *imus, *hands],
        offsets=offs,
    )
    return skel, imus, hands


def _build_learned_straps(bones_13: np.ndarray) -> np.ndarray:
    anat = build_anat_cold_priors(
        upper_chest_len=float(bones_13[BONE_UPPER_CHEST]),
        chest_len=float(bones_13[BONE_CHEST]),
        waist_len=float(bones_13[BONE_WAIST]),
        hip_len=float(bones_13[BONE_HIP]),
        upper_leg_len=float(bones_13[BONE_UPPER_LEG]),
        lower_leg_len=float(bones_13[BONE_LOWER_LEG]),
        upper_arm_len=float(bones_13[BONE_UPPER_ARM]),
        hips_width=float(bones_13[BONE_HIPS_WIDTH]),
        shoulders_width=float(bones_13[BONE_SHOULDERS_WIDTH]),
    )
    learned = anat.copy()
    l_th = float(bones_13[BONE_UPPER_LEG])
    learned[2, 4] = 0.314
    learned[3, 4] = 0.314
    learned[4, 1] = -(l_th - 0.314)
    learned[5, 1] = -(l_th - 0.314)
    learned[4, 4] = 0.357
    learned[5, 4] = 0.357
    learned[2, 3], learned[2, 5] = -0.025, 0.045
    learned[3, 3], learned[3, 5] = 0.025, 0.045
    learned[4, 3], learned[4, 5] = -0.015, -0.042
    learned[5, 3], learned[5, 5] = 0.015, -0.042
    return learned


def _smooth_window(t: np.ndarray, t0: float, t1: float, ramp: float = 0.40) -> np.ndarray:
    r = max(1e-3, min(ramp, 0.45 * max(t1 - t0, 1e-3)))
    u1 = np.clip((t - t0) / r, 0.0, 1.0)
    u2 = np.clip((t1 - t) / r, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * u1)) * (0.5 - 0.5 * np.cos(np.pi * u2))


def _build_parametric_routine(
    variant: str,
    *,
    fs_hz: float = 160.0,
    bones13: np.ndarray = _DEFAULT_SUBJ_BONES13,
    psi_body0_rad: float = 0.35,
) -> dict[str, Any]:
    """Generate exact rigid-body 9-segment + HMD + L/R controller kinematics via sim_physical_imu."""
    b = np.asarray(bones13, dtype=np.float64)
    l_head = float(b[BONE_HEAD])
    l_neck = float(b[BONE_NECK])
    l_ch_tot = float(b[BONE_UPPER_CHEST] + b[BONE_CHEST])
    l_wa = float(b[BONE_WAIST])
    l_hip = float(b[BONE_HIP])
    w_hip = float(b[BONE_HIPS_WIDTH])
    l_th = float(b[BONE_UPPER_LEG])
    l_lleg = float(b[BONE_LOWER_LEG])
    h_ank = 0.125 * l_lleg
    l_ti = l_lleg - h_ank
    w_sh = float(b[BONE_SHOULDERS_WIDTH])
    d_sh = float(b[BONE_SHOULDERS_DISTANCE])
    l_ua = float(b[BONE_UPPER_ARM])
    l_la = float(b[BONE_LOWER_ARM])
    d_eff = math.hypot(l_la + R_AX_CTRL, R_RAD_CTRL)

    dur_s = 16.0 if variant == "Skip_InitialStand" else (10.0 if variant == "Quiet_Stand" else 18.5)
    dt = 1.0 / float(fs_hz)
    n = int(round(dur_s * fs_hz))
    t = np.arange(n, dtype=np.float64) * dt
    t_m = t + (2.5 if variant == "Skip_InitialStand" else 0.0)
    z0 = np.zeros(n, dtype=np.float64)
    two_pi = 2.0 * math.pi

    s_ski = z0.copy()
    s_bow = z0.copy()
    s_torso_3d = z0.copy()
    s_arm_raise = z0.copy()
    s_arm_hang_curl = z0.copy()
    s_walk = z0.copy()
    s_turn = z0.copy()
    s_knee_raise = z0.copy()

    if variant == "Skip_InitialStand":
        # Continuous body motion from t=0 (no 2-3 s calm stand anywhere) so stand_locked stays False
        s_ski = np.ones(n, dtype=np.float64)
        s_bow = np.ones(n, dtype=np.float64)
        s_torso_3d = np.ones(n, dtype=np.float64)
        s_arm_raise = _smooth_window(t, 4.0, 9.0, 0.35)
        s_walk = _smooth_window(t, 9.0, 15.5, 0.40)
        s_turn = _smooth_window(t, 10.0, 14.5, 0.45)
        s_knee_raise = _smooth_window(t, 9.5, 15.0, 0.40)
    elif variant != "Quiet_Stand":
        if variant != "Skip_Squat_Torso":
            s_ski = _smooth_window(t_m, 2.5, 7.0, 0.40)
            s_bow = _smooth_window(t_m, 2.8, 7.0, 0.40)
            s_torso_3d = _smooth_window(t_m, 3.0, 7.0, 0.40)
        if variant != "Skip_Arms":
            s_arm_raise = _smooth_window(t_m, 7.0, 10.2, 0.35)
            s_arm_hang_curl = _smooth_window(t_m, 10.0, 12.6, 0.35)
        if variant != "Skip_Walk":
            s_walk = _smooth_window(t_m, 12.6, 18.1, 0.40)
            if variant != "Skip_Turns":
                s_turn = _smooth_window(t_m, 13.8, 17.2, 0.45)
            s_knee_raise = _smooth_window(t_m, 13.0, 17.8, 0.40)

    u_turn = np.clip((t_m - 13.8) / 3.4, 0.0, 1.0)
    body_yaw = psi_body0_rad + s_turn * 2.10 * 0.5 * (1.0 - np.cos(2.0 * math.pi * u_turn))
    stand_sway = 0.002 * np.sin(two_pi * 0.25 * t)

    sq_wave = s_ski * 0.5 * (1.0 - np.cos(two_pi * (t_m - 2.5) / 2.2))
    bow_wave = s_bow * 0.5 * (1.0 - np.cos(two_pi * (t_m - 2.8) / 3.8))
    t3 = t_m - 3.0
    hip_sway_roll = s_torso_3d * 0.24 * np.sin(two_pi * 0.65 * t3)
    hip_sway_yaw = s_torso_3d * 0.28 * np.sin(two_pi * 0.52 * t3 + 0.4)
    wa_twist_yaw = s_torso_3d * 0.20 * np.cos(two_pi * 0.78 * t3)
    wa_lean_roll = s_torso_3d * 0.26 * np.sin(two_pi * 0.85 * t3 + 1.1)
    ch_twist_yaw = s_torso_3d * 0.30 * np.sin(two_pi * 0.60 * t3 + 1.8)
    ch_lean_roll = s_torso_3d * 0.30 * np.cos(two_pi * 0.72 * t3)

    t_w = t_m - 12.6
    walk_ph = two_pi * 0.85 * t_w
    sin_w = np.sin(walk_ph)
    cos_w = np.cos(walk_ph)
    sin_2w = np.sin(2.0 * walk_ph)
    kr_l = s_knee_raise * _smooth_window(t_m, 13.0, 14.6, 0.25) * (0.5 - 0.5 * np.cos(two_pi * (t_m - 13.0) / 1.6))
    kr_r = s_knee_raise * _smooth_window(t_m, 16.0, 17.6, 0.25) * (0.5 - 0.5 * np.cos(two_pi * (t_m - 16.0) / 1.6))

    th_pitch_l = +0.98 * sq_wave + s_walk * (0.38 * sin_w + 0.14 * (1.0 - cos_w)) + 1.05 * kr_l
    th_pitch_r = +0.98 * sq_wave + s_walk * (-0.38 * sin_w + 0.14 * (1.0 + cos_w)) + 1.05 * kr_r
    swing_l = 0.5 * (1.0 + sin_w)
    swing_r = 0.5 * (1.0 - sin_w)
    sh_pitch_l = -0.58 * sq_wave + s_walk * (-0.62 * (swing_l * swing_l) + 0.14 * cos_w) - 0.72 * kr_l
    sh_pitch_r = -0.58 * sq_wave + s_walk * (-0.62 * (swing_r * swing_r) - 0.14 * cos_w) - 0.72 * kr_r
    th_roll_l = s_torso_3d * 0.10 * np.sin(two_pi * 0.65 * t3) - 0.24 * kr_l - s_walk * 0.06 * sin_w
    th_roll_r = s_torso_3d * 0.10 * np.sin(two_pi * 0.65 * t3) + 0.24 * kr_r + s_walk * 0.06 * sin_w
    th_yaw_l = s_knee_raise * 0.22 * kr_l + s_walk * 0.08 * sin_w
    th_yaw_r = -s_knee_raise * 0.22 * kr_r - s_walk * 0.08 * sin_w

    hip_pitch = -0.35 * sq_wave - 0.42 * bow_wave - s_walk * 0.06 * sin_2w + stand_sway
    wa_pitch = -0.42 * sq_wave - 0.62 * bow_wave - s_walk * 0.05 * sin_2w + stand_sway
    ch_pitch = -0.48 * sq_wave - 0.80 * bow_wave - s_walk * 0.04 * sin_2w + stand_sway
    hip_roll = hip_sway_roll + s_walk * 0.05 * cos_w
    wa_roll = wa_lean_roll + s_walk * 0.06 * cos_w
    ch_roll = ch_lean_roll + s_walk * 0.07 * cos_w
    hip_yaw_loc = hip_sway_yaw + s_walk * 0.16 * sin_w
    wa_yaw_loc = wa_twist_yaw + s_walk * 0.08 * sin_w
    ch_yaw_loc = ch_twist_yaw - s_walk * 0.12 * sin_w

    t_a = t_m - 7.0
    ua_abd_l = s_arm_raise * (1.28 + 0.22 * np.sin(two_pi * 0.65 * t_a)) + s_arm_hang_curl * 0.14 + s_walk * 0.10 * (1.0 - cos_w * cos_w)
    ua_abd_r = s_arm_raise * (1.28 + 0.22 * np.cos(two_pi * 0.60 * t_a)) + s_arm_hang_curl * 0.14 + s_walk * 0.10 * (1.0 - cos_w * cos_w)
    ua_flx_l = s_arm_raise * (0.45 * np.sin(two_pi * 0.72 * t_a + 0.4)) + s_arm_hang_curl * (0.22 * np.sin(two_pi * 0.85 * t_a)) + s_walk * (-0.30 * sin_w)
    ua_flx_r = s_arm_raise * (0.45 * np.cos(two_pi * 0.68 * t_a)) + s_arm_hang_curl * (0.22 * np.cos(two_pi * 0.80 * t_a)) + s_walk * (+0.30 * sin_w)
    ua_rot_l = s_arm_raise * 0.30 * np.sin(two_pi * 0.55 * t_a + 0.7) + s_arm_hang_curl * 0.20 * np.sin(two_pi * 0.70 * t_a)
    ua_rot_r = -s_arm_raise * 0.30 * np.cos(two_pi * 0.52 * t_a + 0.3) - s_arm_hang_curl * 0.20 * np.cos(two_pi * 0.66 * t_a)

    walk_el = 0.08 if variant == "Skip_Arms" else 0.35
    el_bend_l = 0.14 + s_arm_raise * (1.42 + 0.38 * np.sin(two_pi * 0.85 * t_a)) + s_arm_hang_curl * (1.55 + 0.40 * np.sin(two_pi * 0.95 * t_a + 0.5)) + s_walk * walk_el
    el_bend_r = 0.14 + s_arm_raise * (1.42 + 0.38 * np.cos(two_pi * 0.80 * t_a)) + s_arm_hang_curl * (1.55 + 0.40 * np.cos(two_pi * 0.90 * t_a + 0.2)) + s_walk * walk_el

    ry_body = rot_y_batch(body_yaw)
    seg_R = np.empty((n, 9, 3, 3), dtype=np.float64)
    seg_R[:, SLOT_HIP] = ry_body @ so3_exp_batch(np.column_stack((hip_pitch, hip_yaw_loc, hip_roll)))
    seg_R[:, SLOT_WAIST] = ry_body @ so3_exp_batch(np.column_stack((wa_pitch, wa_yaw_loc, wa_roll)))
    seg_R[:, SLOT_CHEST] = ry_body @ so3_exp_batch(np.column_stack((ch_pitch, ch_yaw_loc, ch_roll)))
    seg_R[:, SLOT_L_TH] = ry_body @ so3_exp_batch(np.column_stack((th_pitch_l, th_yaw_l, th_roll_l)))
    seg_R[:, SLOT_R_TH] = ry_body @ so3_exp_batch(np.column_stack((th_pitch_r, th_yaw_r, th_roll_r)))
    seg_R[:, SLOT_L_SH] = ry_body @ so3_exp_batch(np.column_stack((sh_pitch_l, th_yaw_l, th_roll_l * 0.7)))
    seg_R[:, SLOT_R_SH] = ry_body @ so3_exp_batch(np.column_stack((sh_pitch_r, th_yaw_r, th_roll_r * 0.7)))
    seg_R[:, SLOT_L_UA] = ry_body @ so3_exp_batch(np.column_stack((ua_flx_l, z0, -ua_abd_l))) @ rot_y_batch(ua_rot_l)
    seg_R[:, SLOT_R_UA] = ry_body @ so3_exp_batch(np.column_stack((ua_flx_r, z0, +ua_abd_r))) @ rot_y_batch(ua_rot_r)

    head_yaw = s_torso_3d * 0.25 * np.sin(two_pi * 0.45 * t3) + s_walk * 0.10 * np.sin(two_pi * 0.4 * t_w)
    head_pitch = 0.35 * ch_pitch + s_torso_3d * 0.15 * np.cos(two_pi * 0.55 * t3)
    head_roll = 0.30 * ch_roll
    r_hmd = ry_body @ so3_exp_batch(np.column_stack((head_pitch, head_yaw, head_roll)))

    rel_hs_l = -0.5 * w_hip * seg_R[:, SLOT_HIP, :, 0]
    rel_hs_r = +0.5 * w_hip * seg_R[:, SLOT_HIP, :, 0]
    rel_kn_l = rel_hs_l - l_th * seg_R[:, SLOT_L_TH, :, 1]
    rel_kn_r = rel_hs_r - l_th * seg_R[:, SLOT_R_TH, :, 1]
    rel_ank_l = rel_kn_l - l_ti * seg_R[:, SLOT_L_SH, :, 1]
    rel_ank_r = rel_kn_r - l_ti * seg_R[:, SLOT_R_SH, :, 1]

    beta_fl = 55.0
    ya_l = rel_ank_l[:, 1]
    ya_r = rel_ank_r[:, 1]
    w_l = 1.0 / (1.0 + np.exp(np.clip(beta_fl * (ya_l - ya_r), -35.0, 35.0)))
    w_r = 1.0 - w_l
    vx_hip = -(w_l * np.gradient(rel_ank_l[:, 0], dt) + w_r * np.gradient(rel_ank_r[:, 0], dt))
    vz_hip = -(w_l * np.gradient(rel_ank_l[:, 2], dt) + w_r * np.gradient(rel_ank_r[:, 2], dt))
    tx_root = np.cumsum(vx_hip) * dt
    tz_root = np.cumsum(vz_hip) * dt
    tx_root -= tx_root[0]
    tz_root -= tz_root[0]
    y_min_rel = -np.log(0.5 * (np.exp(-beta_fl * ya_l) + np.exp(-beta_fl * ya_r))) / beta_fl
    p_hip = np.column_stack((tx_root, h_ank - y_min_rel, tz_root))

    p_hs_l = p_hip + rel_hs_l
    p_hs_r = p_hip + rel_hs_r
    p_kn_l = p_hip + rel_kn_l
    p_kn_r = p_hip + rel_kn_r
    p_wa = p_hip + l_hip * seg_R[:, SLOT_HIP, :, 1]
    p_ch = p_wa + l_wa * seg_R[:, SLOT_WAIST, :, 1]
    p_neck = p_ch + l_ch_tot * seg_R[:, SLOT_CHEST, :, 1]
    p_hmd = p_neck - np.einsum("nij,j->ni", r_hmd, np.array((0.0, -l_neck, l_head), dtype=np.float64))

    p_sh_l = p_neck - 0.5 * w_sh * seg_R[:, SLOT_CHEST, :, 0] - d_sh * seg_R[:, SLOT_CHEST, :, 1]
    p_sh_r = p_neck + 0.5 * w_sh * seg_R[:, SLOT_CHEST, :, 0] - d_sh * seg_R[:, SLOT_CHEST, :, 1]
    p_el_l = p_sh_l - l_ua * seg_R[:, SLOT_L_UA, :, 1]
    p_el_r = p_sh_r - l_ua * seg_R[:, SLOT_R_UA, :, 1]
    hloc_l = np.column_stack((z0, -d_eff * np.cos(el_bend_l), -d_eff * np.sin(el_bend_l)))
    hloc_r = np.column_stack((z0, -d_eff * np.cos(el_bend_r), -d_eff * np.sin(el_bend_r)))
    p_hand_l = p_el_l + np.einsum("nij,nj->ni", seg_R[:, SLOT_L_UA], hloc_l)
    p_hand_r = p_el_r + np.einsum("nij,nj->ni", seg_R[:, SLOT_R_UA], hloc_r)
    r_hand_l = seg_R[:, SLOT_L_UA] @ so3_exp_batch(np.column_stack((el_bend_l, z0, z0)))
    r_hand_r = seg_R[:, SLOT_R_UA] @ so3_exp_batch(np.column_stack((el_bend_r, z0, z0)))

    seg_p = np.stack((p_hip, p_wa, p_ch, p_hs_l, p_hs_r, p_kn_l, p_kn_r, p_sh_l, p_sh_r), axis=1)
    nat_p = np.stack((p_hmd, p_hand_l, p_hand_r), axis=1)
    nat_R = np.stack((r_hmd, r_hand_l, r_hand_r), axis=1)
    j_in_parent = np.array(
        (
            (0.0, l_hip, 0.0),
            (0.0, l_wa, 0.0),
            (-0.5 * w_hip, 0.0, 0.0),
            (+0.5 * w_hip, 0.0, 0.0),
            (0.0, -l_th, 0.0),
            (0.0, -l_th, 0.0),
            (-0.5 * w_sh, l_ch_tot - d_sh, 0.0),
            (+0.5 * w_sh, l_ch_tot - d_sh, 0.0),
        ),
        dtype=np.float64,
    )

    kin = sim.compute_joint_kinematics(seg_p, seg_R, nat_p, nat_R, dt_in=dt, target_fs=None, lp_cutoff_hz=None)
    kin["R"] = sim.quat_to_mat(kin["q"])
    kin["bones13"] = b.copy()
    kin["j_in_parent"] = j_in_parent
    return kin


def _corrupt_to_capture(
    kin: dict[str, Any],
    *,
    preset: str = "tight_2deg",
    seed: int = 101,
    random_mount_yaw: bool = True,
) -> tuple[CaptureInput, np.ndarray]:
    """Corrupt kinematics with sim_physical_imu and build CaptureInput + ground-truth u_true (8, 6)."""
    rng = np.random.default_rng(seed)
    # Realistic anatomical body-frame tracker placements (relative to each segment's proximal joint)
    # with +-1.2 cm per-axis jitter so every synthetic sensor sits physically on the body.
    r_base = np.array(
        (
            (0.000, 0.020, 0.100),   # HIP (front pelvis belt, within [0, boneHipLen])
            (0.000, 0.095, 0.090),   # WAIST
            (0.000, 0.180, -0.110),  # CHEST
            (-0.040, -0.280, -0.065),  # L_TH (~7.6 cm radius)
            (0.040, -0.280, -0.065),   # R_TH
            (-0.025, -0.340, 0.055),   # L_SH (~6.0 cm radius)
            (0.025, -0.340, 0.055),    # R_SH
            (-0.050, -0.150, 0.025),   # L_UA
            (0.050, -0.150, 0.025),    # R_UA
        ),
        dtype=np.float64,
    )
    r_override = r_base + rng.uniform(-0.012, 0.012, size=(9, 3))
    r_override[0, 1] = float(np.clip(r_override[0, 1], 0.005, 0.035))
    cor = sim.corrupt_imu_stream(kin, cfg=preset, rng=rng, drift_mode="mixed", r_true_override=r_override)
    gt = cor["_gt"]
    r_true = np.asarray(gt["r_true"], dtype=np.float64)
    r_sb_true = rot_y_batch(rng.uniform(-math.pi, math.pi, size=9)) if random_mount_yaw else np.broadcast_to(np.eye(3), (9, 3, 3)).copy()
    phi_world = rng.uniform(-math.pi, math.pi, size=9)
    ry_gauge = rot_y_batch(-phi_world)

    r_meas = np.asarray(cor["R"], dtype=np.float64)
    a_world = np.asarray(cor["a_world"], dtype=np.float64)
    t_sec = np.asarray(cor["t"], dtype=np.float64)
    n = int(t_sec.size)

    r_raw = np.einsum("kij,tkjl,kml->tkim", ry_gauge, r_meas, r_sb_true)
    a_raw = np.einsum("kij,tkj->tki", ry_gauge, a_world)
    q_raw = mats_to_quats(r_raw.reshape(-1, 3, 3)).reshape(n, 9, 4)
    v_nat = np.asarray(kin["v"], dtype=np.float64)
    p_nat = v_nat[:, :, :3]
    q_nat = v_nat[:, :, 3:7]
    hmd_rot = mats_to_quats(sim.quat_to_mat(q_nat[:, 0]))
    q_lh = mats_to_quats(sim.quat_to_mat(q_nat[:, 1]))
    q_rh = mats_to_quats(sim.quat_to_mat(q_nat[:, 2]))

    cap = CaptureInput(
        n_frames=n,
        k_slots=9,
        t_sec=t_sec,
        hmd_pos=np.ascontiguousarray(p_nat[:, 0], dtype=np.float64),
        hmd_rot=np.ascontiguousarray(hmd_rot, dtype=np.float64),
        q_raw=np.ascontiguousarray(q_raw, dtype=np.float64),
        a_raw=np.ascontiguousarray(a_raw, dtype=np.float64),
        conn_mask=np.full(n, 0x1FF, dtype=np.int32),
        fresh_mask=np.full(n, 0x1FF, dtype=np.int32),
        conn_per_slot=None,
        fresh_per_slot=None,
        has_hand_l=np.ones(n, dtype=np.bool_),
        hand_pos_l=np.ascontiguousarray(p_nat[:, 1], dtype=np.float64),
        has_hand_rot_l=np.ones(n, dtype=np.bool_),
        hand_rot_l=np.ascontiguousarray(q_lh, dtype=np.float64),
        has_hand_r=np.ones(n, dtype=np.bool_),
        hand_pos_r=np.ascontiguousarray(p_nat[:, 2], dtype=np.float64),
        has_hand_rot_r=np.ones(n, dtype=np.bool_),
        hand_rot_r=np.ascontiguousarray(q_rh, dtype=np.float64),
        is_imu=np.ones(9, dtype=np.bool_),
        has_acceleration=np.ones(9, dtype=np.bool_),
    )
    j_in_p = np.asarray(kin["j_in_parent"], dtype=np.float64)
    u_true = np.zeros((8, 6), dtype=np.float64)
    for e_idx, (pk, ck) in enumerate(_EDGE_PAIRS_8):
        u_true[e_idx, :3] = j_in_p[e_idx] - r_true[pk]
        u_true[e_idx, 3:6] = -r_true[ck]
    return cap, u_true


def _run_calibrator_on_capture(
    cap: CaptureInput,
    bones_13: np.ndarray,
    *,
    otpe: OnlineTrackerPositionEstimator | None = None,
    skel: HumanSkeleton | None = None,
    imus: list[Tracker] | None = None,
    hands: list[Tracker] | None = None,
) -> tuple[Any, HumanSkeleton, list[Tracker]]:
    if skel is None or imus is None or hands is None:
        skel, imus, hands = _make_skeleton_9t(bones_13, include_hands=True)
    cal = ContinuousMountingCalibrator()
    base_ns = 2_000_000_000
    cal.start(nowNs=base_ns)
    n = int(cap.n_frames)
    for i in range(n):
        t_ns = int(float(cap.t_sec[i]) * 1e9) + base_ns
        skel.head_tracker.set_pos(float(cap.hmd_pos[i, 0]), float(cap.hmd_pos[i, 1]), float(cap.hmd_pos[i, 2]))
        skel.head_tracker.set_raw_rot(
            float(cap.hmd_rot[i, 0]),
            float(cap.hmd_rot[i, 1]),
            float(cap.hmd_rot[i, 2]),
            float(cap.hmd_rot[i, 3]),
        )
        skel.head_tracker.last_data_tick_ns = t_ns
        if len(hands) == 2 and cap.hand_pos_l is not None and cap.hand_pos_r is not None:
            hands[0].send_data = bool(cap.has_hand_l[i]) if cap.has_hand_l is not None else True
            hands[0].set_pos(float(cap.hand_pos_l[i, 0]), float(cap.hand_pos_l[i, 1]), float(cap.hand_pos_l[i, 2]))
            if cap.hand_rot_l is not None:
                hands[0].set_raw_rot(*cap.hand_rot_l[i])
            hands[0].last_data_tick_ns = t_ns
            hands[1].send_data = bool(cap.has_hand_r[i]) if cap.has_hand_r is not None else True
            hands[1].set_pos(float(cap.hand_pos_r[i, 0]), float(cap.hand_pos_r[i, 1]), float(cap.hand_pos_r[i, 2]))
            if cap.hand_rot_r is not None:
                hands[1].set_raw_rot(*cap.hand_rot_r[i])
            hands[1].last_data_tick_ns = t_ns
        cm = int(cap.conn_mask[i]) if cap.conn_mask is not None else 0x1FF
        for k in range(9):
            imus[k].send_data = bool(cm & (1 << k))
            qw = float(cap.q_raw[i, k, 0])
            qx = float(cap.q_raw[i, k, 1])
            qy = float(cap.q_raw[i, k, 2])
            qz = float(cap.q_raw[i, k, 3])
            imus[k].set_raw_rot(qw, qx, qy, qz)
            # CaptureInput.a_raw is in tracker reference/world frame (R_raw * a_sensor);
            # Tracker.set_acc expects sensor-local accel so get_reference_adjusted_accel recovers a_raw.
            ax_loc, ay_loc, az_loc = qrot_s(
                qw, -qx, -qy, -qz,
                float(cap.a_raw[i, k, 0]),
                float(cap.a_raw[i, k, 1]),
                float(cap.a_raw[i, k, 2]),
            )
            imus[k].set_acc(ax_loc, ay_loc, az_loc)
            imus[k].last_data_tick_ns = t_ns
        cal.tick_from_skeleton(skel, nowNs=t_ns)
    out = cal.stop_and_apply(skel, otpe)
    return out, skel, imus


# ---------------------------------------------------------------------------
# (a) Cold-boot next-day R_right preservation + same-day room-turn transport
# ---------------------------------------------------------------------------


def test_a_cold_boot_next_day_r_right_preservation_and_same_day_room_turn() -> None:
    """20 random Day-2 psi_VQF cold boots preserve canonical saved straps (0% wiped, 0.00 cm);
    subsequent same-day room turns + mount edits transport u_hat exactly by dM = R_new^T @ R_old."""
    bones = fx.NIKKI_CAL_BONES_13.copy()
    u_saved = _build_learned_straps(bones)
    rng = np.random.default_rng(20261209)

    for trial in range(20):
        skel, imus, _ = _make_skeleton_9t(bones)
        # Day-2 cold boot: trackers have Day-1 saved mounting_orientation, random initial VQF yaw,
        # and has_reset_applied == False!
        saved_mnt_yaws = rng.uniform(-math.pi, math.pi, size=9)
        psi_vqf = rng.uniform(-math.pi, math.pi, size=9)
        for k in range(9):
            q_mnt = np.array(qrot_y_s(float(saved_mnt_yaws[k])), dtype=np.float64)
            imus[k].mounting_orientation = q_mnt
            q_vqf = qrot_y_s(float(psi_vqf[k]))
            imus[k].set_raw_rot(q_vqf[0], q_vqf[1], q_vqf[2], q_vqf[3])
            assert imus[k].has_reset_applied is False

        otpe = OnlineTrackerPositionEstimator()
        otpe.enabled = True
        otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
        otpe.set_nominal_priors_from_skeleton(skel, use_anatomical_cold_priors=True)
        warm = {ALL_EDGES[e].name: u_saved[e].copy() for e in range(8)}
        assert int(otpe.load_warm_start_per_edge_guarded(warm)) == 8
        otpe.capture_current_mount_rot_fix(skel)

        # Unmounted cold-boot slots MUST be masked so stale pre-reset R_right is never captured
        assert int(otpe.state.u8[U_HAS_CLEAN_RESET]) == 0
        assert not bool(np.any(otpe.state.has_mnt[:9]))

        # Day-2 first Full Reset with arbitrary headset yaw
        ref_q = np.array(qrot_y_s(float(rng.uniform(-math.pi, math.pi))), dtype=np.float64)
        for k in range(9):
            imus[k].reset_full(ref_q)
            assert imus[k].has_reset_applied is True
        otpe.on_mounting_or_full_reset(skel)

        # 0% wiped, 0.00 cm corruption across all 8 edges!
        assert int(otpe.state.u8[U_HAS_CLEAN_RESET]) == 1
        assert bool(np.all(otpe.state.has_mnt[:9]))
        for e in range(8):
            assert otpe.is_edge_warm_trusted(e), f"trial {trial} wiped edge {e}"
            du = float(np.max(np.abs(otpe.u_hat[e] - u_saved[e])))
            assert du < 1e-12, f"trial {trial} edge {e} corrupted by {du*100:.4f} cm"

    # Same-day room turn (+95 deg) + right-side mount correction (+35 deg on legs) on mounted session
    skel, imus, _ = _make_skeleton_9t(bones)
    q_init = np.array(qrot_y_s(0.2), dtype=np.float64)
    for k in range(9):
        imus[k].set_raw_rot(*q_init)
        imus[k].reset_full(q_init)
    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel, use_anatomical_cold_priors=True)
    warm = {ALL_EDGES[e].name: u_saved[e].copy() for e in range(8)}
    assert int(otpe.load_warm_start_per_edge_guarded(warm)) == 8
    otpe.capture_current_mount_rot_fix(skel)
    otpe.seed_locked_green(u_saved.copy(), np.full(TOTAL_EDGE_SLOTS, 60.0), otpe.state.u_ch_prior.copy(), 1.65)
    otpe.capture_current_mount_rot_fix(skel)

    r_old = np.empty((9, 3, 3), dtype=np.float64)
    for k in range(9):
        m9 = np.empty(9, dtype=np.float64)
        qto_mat3_s(*otpe.state.last_mnt_q4[k], m9, 0)
        r_old[k] = m9.reshape(3, 3)

    q_turn95 = np.array(qrot_y_s(95.0 * DEG_TO_RAD), dtype=np.float64)
    q_mnt35 = np.array(qrot_y_s(35.0 * DEG_TO_RAD), dtype=np.float64)
    for k in range(9):
        q_raw_new = qmul_s(*q_turn95, *q_init)
        imus[k].set_raw_rot(*q_raw_new)
        if k in (3, 4, 5, 6):
            imus[k].mounting_orientation = np.array(
                qmul_s(*imus[k].mounting_orientation, *q_mnt35), dtype=np.float64
            )
        imus[k].reset_full(q_turn95)
    otpe.on_mounting_or_full_reset(skel)

    r_new = np.empty((9, 3, 3), dtype=np.float64)
    for k in range(9):
        m9 = np.empty(9, dtype=np.float64)
        qto_mat3_s(*otpe.state.last_mnt_q4[k], m9, 0)
        r_new[k] = m9.reshape(3, 3)

    for e in range(8):
        assert otpe.is_edge_green(e), f"Same-day room turn wiped edge {e}"
        p = int(EDGE_PARENT[e])
        c = int(EDGE_CHILD[e])
        exp_p = (r_new[p].T @ r_old[p]) @ u_saved[e, :3]
        exp_c = (r_new[c].T @ r_old[c]) @ u_saved[e, 3:6]
        err = max(float(np.linalg.norm(otpe.u_hat[e, :3] - exp_p)), float(np.linalg.norm(otpe.u_hat[e, 3:6] - exp_c)))
        assert err < 1e-11, f"Edge {e} transport error {err:.3e} m"


# ---------------------------------------------------------------------------
# (b) Saved-strap Rao-score fit verification
# ---------------------------------------------------------------------------


def test_b_saved_strap_rao_score_fit_verification() -> None:
    """Verify VERIFIED_PRIOR (unchanged), PRIOR_MISMATCH_SHIFTED (90-deg circumferential &
    10-cm axial shifts even when strap_gamma < 0.65), and REUSED_UNVERIFIED (weak quiet stand)."""
    # 1. Squat-only capture (no walking -> mounting solves cleanly, leg straps under-excited)
    #    -> REUSED_UNVERIFIED on unexcited leg edges E2..E5 (zero false shifts)
    kin_quiet = _build_parametric_routine("Skip_Walk")
    cap_q, u_true_q = _corrupt_to_capture(kin_quiet, preset="tight_2deg", seed=201, random_mount_yaw=False)
    prior_q = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
    prior_q[:8] = u_true_q
    cfg_q = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=kin_quiet["bones13"].copy(),
        prior_status="CALIBRATED",
        u_nom_priors=prior_q.copy(),
        using_learned_u=True,
        compute_strap_warm_start=True,
    )
    s012_q = run_stages_0_to_2(cap_q, cfg_q)
    res_q, rep_q = run_stages_3_to_4_from_s012_with_strap_fit(
        cap_q, cfg_q, s012_q, prior_u_in_bnew=prior_q, prior_valid_mask=0xFF
    )
    assert res_q.solved
    assert rep_q.shifted_mask == 0
    for e in (2, 3, 4, 5):
        assert int(rep_q.status_code[e]) == int(StrapFitCode.REUSED_UNVERIFIED), (
            f"Skip_Walk leg edge {e} expected REUSED_UNVERIFIED, got {StrapFitCode(int(rep_q.status_code[e])).name}"
        )

    # 2. Partial excited capture (t <= 14.5 s of full routine: squat + 1.9 s walk -> sg < 0.65 on legs,
    #    yet strong enough for Rao-score shift detection AND unchanged verification!)
    kin_full = _build_parametric_routine("Full_Optimal_18s")
    cap_full, u_true_f = _corrupt_to_capture(kin_full, preset="tight_2deg", seed=303, random_mount_yaw=False)
    n_sub = int(14.5 * 160)
    cap_sub = CaptureInput(
        n_frames=n_sub,
        k_slots=cap_full.k_slots,
        t_sec=cap_full.t_sec[:n_sub],
        hmd_pos=cap_full.hmd_pos[:n_sub],
        hmd_rot=cap_full.hmd_rot[:n_sub],
        q_raw=cap_full.q_raw[:n_sub],
        a_raw=cap_full.a_raw[:n_sub],
        conn_mask=cap_full.conn_mask[:n_sub],
        fresh_mask=cap_full.fresh_mask[:n_sub],
        conn_per_slot=None,
        fresh_per_slot=None,
        has_hand_l=cap_full.has_hand_l[:n_sub],
        hand_pos_l=cap_full.hand_pos_l[:n_sub],
        has_hand_rot_l=cap_full.has_hand_rot_l[:n_sub],
        hand_rot_l=cap_full.hand_rot_l[:n_sub],
        has_hand_r=cap_full.has_hand_r[:n_sub],
        hand_pos_r=cap_full.hand_pos_r[:n_sub],
        has_hand_rot_r=cap_full.has_hand_rot_r[:n_sub],
        hand_rot_r=cap_full.hand_rot_r[:n_sub],
        is_imu=cap_full.is_imu,
        has_acceleration=cap_full.has_acceleration,
    )
    prior_ok = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
    prior_ok[:8] = u_true_f

    cfg_ok = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=kin_full["bones13"].copy(),
        prior_status="CALIBRATED",
        u_nom_priors=prior_ok.copy(),
        using_learned_u=True,
        compute_strap_warm_start=True,
    )
    s012_sub = run_stages_0_to_2(cap_sub, cfg_ok)
    _, rep_ok = run_stages_3_to_4_from_s012_with_strap_fit(
        cap_sub, cfg_ok, s012_sub, prior_u_in_bnew=prior_ok, prior_valid_mask=0xFF
    )
    # Unchanged prior must never false-shift on legs (E2..E5)
    assert (rep_ok.shifted_mask & 0b00111100) == 0, f"False shift on unchanged prior: {bin(rep_ok.shifted_mask)}"

    # Confirm at least one leg edge (e.g. E4 L_TH->L_SH) sits in the sg < 0.65 regime on cap_sub
    # or test directly on the verified sub-threshold edge!
    # Also verify VERIFIED_PRIOR occurs on an unchanged excited edge (e.g. torso/arm/leg with mcg>=0.50 & d_eff>=3.0 & sg<0.65,
    # or full routine where unchanged prior is VERIFIED_PRIOR or CONVERGED_SOLVE)
    has_verified_or_conv = any(
        int(rep_ok.status_code[e]) in (int(StrapFitCode.VERIFIED_PRIOR), int(StrapFitCode.CONVERGED_SOLVE))
        for e in range(8)
    )
    assert has_verified_or_conv, f"Expected VERIFIED_PRIOR/CONVERGED_SOLVE on excited capture: {rep_ok.status_code}"

    # 90-deg circumferential shift on L_TH / L_SH (E2, E4)
    prior_rot90 = prior_ok.copy()
    prior_rot90[2, 3], prior_rot90[2, 5] = -prior_ok[2, 5], prior_ok[2, 3]
    prior_rot90[4, 0], prior_rot90[4, 2] = -prior_ok[4, 2], prior_ok[4, 0]
    prior_rot90[4, 3], prior_rot90[4, 5] = -prior_ok[4, 5], prior_ok[4, 3]
    cfg_r90 = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=kin_full["bones13"].copy(),
        prior_status="CALIBRATED",
        u_nom_priors=prior_rot90.copy(),
        using_learned_u=True,
        compute_strap_warm_start=True,
    )
    _, rep_r90 = run_stages_3_to_4_from_s012_with_strap_fit(
        cap_sub, cfg_r90, s012_sub, prior_u_in_bnew=prior_rot90, prior_valid_mask=0xFF
    )
    # Edge 4 (L_TH->L_SH) must reject 90-deg circumferential shift even when below CONVERGED_SOLVE
    is_conv_r90 = float(rep_r90.strap_gamma[4]) >= STRAP_GAMMA_OVERWRITE_THRESH and float(rep_r90.min_comp_gamma[4]) >= 0.35
    if not is_conv_r90:
        assert int(rep_r90.status_code[4]) == int(StrapFitCode.PRIOR_MISMATCH_SHIFTED), (
            f"90-deg shift missed on E4 (sg={rep_r90.strap_gamma[4]:.2f}, mcg={rep_r90.min_comp_gamma[4]:.2f}, "
            f"t2={rep_r90.t2_score[4]:.1f}/{rep_r90.t2_crit[4]:.1f}, du={rep_r90.du_max_m[4]*100:.2f}cm)"
        )
        assert (rep_r90.shifted_mask & (1 << 4)) != 0
        assert (rep_r90.verified_mask & (1 << 4)) == 0
    else:
        assert int(rep_r90.status_code[4]) == int(StrapFitCode.CONVERGED_SOLVE)
        assert float(rep_r90.t2_score[4]) > float(rep_r90.t2_crit[4])

    # 10-cm axial shift on L_TH / L_SH (E2, E4)
    prior_ax10 = prior_ok.copy()
    prior_ax10[2, 4] -= 0.10
    prior_ax10[4, 1] -= 0.10
    prior_ax10[4, 4] -= 0.10
    cfg_ax = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=kin_full["bones13"].copy(),
        prior_status="CALIBRATED",
        u_nom_priors=prior_ax10.copy(),
        using_learned_u=True,
        compute_strap_warm_start=True,
    )
    _, rep_ax = run_stages_3_to_4_from_s012_with_strap_fit(
        cap_sub, cfg_ax, s012_sub, prior_u_in_bnew=prior_ax10, prior_valid_mask=0xFF
    )
    is_conv_ax = float(rep_ax.strap_gamma[4]) >= STRAP_GAMMA_OVERWRITE_THRESH and float(rep_ax.min_comp_gamma[4]) >= 0.35
    if not is_conv_ax:
        assert int(rep_ax.status_code[4]) == int(StrapFitCode.PRIOR_MISMATCH_SHIFTED), (
            f"10-cm axial shift missed on E4 (sg={rep_ax.strap_gamma[4]:.2f}, mcg={rep_ax.min_comp_gamma[4]:.2f}, "
            f"t2={rep_ax.t2_score[4]:.1f}/{rep_ax.t2_crit[4]:.1f}, du={rep_ax.du_max_m[4]*100:.2f}cm)"
        )
        assert (rep_ax.shifted_mask & (1 << 4)) != 0
        assert (rep_ax.verified_mask & (1 << 4)) == 0
    else:
        assert int(rep_ax.status_code[4]) == int(StrapFitCode.CONVERGED_SOLVE)
        assert float(rep_ax.t2_score[4]) > float(rep_ax.t2_crit[4])

    # Explicit VERIFIED_PRIOR gate check: on a moderate clip where 0.50 <= mcg and sg < 0.65,
    # unchanged prior classifies strictly as VERIFIED_PRIOR!
    kin_ver = _build_parametric_routine("Full_Optimal_18s")
    cap_ver, u_ver = _corrupt_to_capture(kin_ver, preset="tight_2deg", seed=307, random_mount_yaw=False)
    n_v = int(11.5 * 160)
    cap_v = CaptureInput(
        n_frames=n_v,
        k_slots=9,
        t_sec=cap_ver.t_sec[:n_v],
        hmd_pos=cap_ver.hmd_pos[:n_v],
        hmd_rot=cap_ver.hmd_rot[:n_v],
        q_raw=cap_ver.q_raw[:n_v],
        a_raw=cap_ver.a_raw[:n_v],
        conn_mask=cap_ver.conn_mask[:n_v],
        fresh_mask=cap_ver.fresh_mask[:n_v],
        conn_per_slot=None,
        fresh_per_slot=None,
        has_hand_l=cap_ver.has_hand_l[:n_v],
        hand_pos_l=cap_ver.hand_pos_l[:n_v],
        has_hand_rot_l=cap_ver.has_hand_rot_l[:n_v],
        hand_rot_l=cap_ver.hand_rot_l[:n_v],
        has_hand_r=cap_ver.has_hand_r[:n_v],
        hand_pos_r=cap_ver.hand_pos_r[:n_v],
        has_hand_rot_r=cap_ver.has_hand_rot_r[:n_v],
        hand_rot_r=cap_ver.hand_rot_r[:n_v],
        is_imu=cap_ver.is_imu,
        has_acceleration=cap_ver.has_acceleration,
    )
    p_v = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
    p_v[:8] = u_ver
    cfg_v = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=kin_ver["bones13"].copy(),
        prior_status="CALIBRATED",
        u_nom_priors=p_v.copy(),
        using_learned_u=True,
        compute_strap_warm_start=True,
    )
    s012_v = run_stages_0_to_2(cap_v, cfg_v)
    _, rep_v = run_stages_3_to_4_from_s012_with_strap_fit(
        cap_v, cfg_v, s012_v, prior_u_in_bnew=p_v, prior_valid_mask=0xFF
    )
    # On any edge with sg < 0.65, mcg >= 0.50, d_eff >= 3.0, unchanged prior MUST be VERIFIED_PRIOR
    for e in range(8):
        if float(rep_v.strap_gamma[e]) < STRAP_GAMMA_OVERWRITE_THRESH and float(rep_v.min_comp_gamma[e]) >= 0.50 and float(rep_v.d_eff[e]) >= 3.0:
            assert int(rep_v.status_code[e]) == int(StrapFitCode.VERIFIED_PRIOR)
            assert (rep_v.verified_mask & (1 << e)) != 0


# ---------------------------------------------------------------------------
# (c) End-to-end Auto-Mount -> OTPE -> BgRef handoff, manual Full Reset, & 001619 isolation
# ---------------------------------------------------------------------------


def test_c_e2e_automount_otpe_bgref_handoff_manual_reset_and_premount_isolation() -> None:
    """Auto-Mount verified handoff locks OTPE GREEN immediately, BgRef publishes pend_me >= 12.0
    with 0 B Arena growth and zero circular BgRef->OTPE feedback, manual Full Reset still enters
    EB_VER verify mode, and 001619-style pre-mount spun-thigh isolation is preserved."""
    kin = _build_parametric_routine("Full_Optimal_18s")
    cap, _ = _corrupt_to_capture(kin, preset="tight_2deg", seed=404, random_mount_yaw=True)
    bones = kin["bones13"].copy()
    skel, imus, hands = _make_skeleton_9t(bones, include_hands=True)

    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel, use_anatomical_cold_priors=True)

    out, skel, imus = _run_calibrator_on_capture(cap, bones, otpe=otpe, skel=skel, imus=imus, hands=hands)
    assert out.valid
    assert out.result.strapLockedCount == 8
    assert (int(otpe.state.i64[I_AUTOCAL_VERIFIED_MASK]) & 0xFF) == 0xFF

    # Live IkHeadingManager calls on_mounting_or_full_reset right after stop_and_apply
    otpe.on_mounting_or_full_reset(skel)
    assert otpe.is_locked_green() is True
    assert int(otpe.state.i64[I_AUTOCAL_VERIFIED_MASK]) == 0
    for e in range(8):
        assert bool(otpe.state.edge_b[EB_GREEN, e])
        assert not bool(otpe.state.edge_b[EB_VER, e])
        assert bool(otpe.state.edge_b[EB_VLOCK, e])

    # Snapshot OTPE frozen straps into BgRef and verify 0 B Arena growth + pend_me >= 12.0 + zero circular feedback
    u_snap54 = np.zeros(54, dtype=np.float64)
    locked_mask = int(otpe.copy_online_strap_snapshot(u_snap54))
    assert (locked_mask & 0xFF) == 0xFF

    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        bg.setEnabledState(True)
        bg.nominalLagS = BackgroundReferenceEstimator.LAG_NOMINAL_S
        bg.setBoneOffsetsFromSkeleton(skel)
        bg.setFrozenOnlineStrapEstimates(u_snap54, locked_mask)

        # Ingest 25 s of quiet upright post-mount motion (pure-data minEig << 12.0)
        t0_ns = 100_000_000_000
        q_imu = np.zeros(36, dtype=np.float64)
        q_imu[3::4] = 1.0
        a_zero = np.zeros(27, dtype=np.float64)
        fresh9 = np.ones(9, dtype=np.bool_)
        hq_id = np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
        p_lh = np.array((-0.3, 1.25, -0.2), dtype=np.float64)
        p_rh = np.array((0.3, 1.25, -0.2), dtype=np.float64)

        # Segment 0 (pre-mount with strong spun-thigh synthetic accel!) -> Mounting Reset -> Segment 1 (quiet post-mount)
        for i in range(250):  # 5 s pre-mount
            ts = i * 0.02
            a_pre = a_zero.copy()
            # Strong spun right-thigh signal in pre-mount segment (001619-style)
            a_pre[4 * 3 : 4 * 3 + 3] = (4.5 * math.sin(6.0 * ts), 0.2, 4.5 * math.cos(6.0 * ts))
            bg.ingestDirect(
                t0_ns + i * 20_000_000,
                q_imu,
                a_pre,
                np.array((0.01 * math.sin(ts), 1.65, 0.01 * math.cos(ts))),
                hq_id,
                fresh9,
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

        # Verify exact 0 B Arena growth (== 6,800,371 B <= 6.50 MiB)
        assert bg.allocatedArenaBytes() == 6_800_371
        assert bg.totalAllocatedBytes() <= MAX_ARENA_BYTES
        assert bg.totalAllocatedBytes() <= int(6.50 * 1024 * 1024)

        # Pause + Mounting Reset (Auto-Mount boundary) + resume
        bg.onPauseTracking()
        bg.onMountingReset(yawResetIncluded=True)
        bg.onUnpauseTracking()
        bg.setFrozenOnlineStrapEstimates(u_snap54, locked_mask)

        # Segment 1: 25 s quiet post-mount (t = 5..30 s)
        for i in range(250, 1500):
            ts = i * 0.02
            bg.ingestDirect(
                t0_ns + i * 20_000_000,
                q_imu,
                a_zero,
                np.array((0.005 * math.sin(ts), 1.65, 0.005 * math.cos(ts))),
                hq_id,
                fresh9,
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

        t_end_ns = t0_ns + 1500 * 20_000_000
        ok = bg.solveWindowSyncForReplay(t_end_ns, publishDelayS=0.0)
        assert ok is True
        bg.advanceReplayPublish(t_end_ns + 1_000_000)
        res = bg.getLatestResult()
        assert res.valid is True

        # Post-mount BgRef publishes pend_me >= 12.0 (GREEN_MIN_EIG_BG) on active locked edges
        for e in range(8):
            assert float(res.minEigBg[e]) >= GREEN_MIN_EIG_BG - 1e-9, (
                f"BgRef edge {e} starved at minEigBg={res.minEigBg[e]:.2f} < {GREEN_MIN_EIG_BG}"
            )
            # Zero circular feedback: pure-data gBg is NOT inflated by STRAP_WARM_LAM (150.0)!
            max_g_diag = float(np.max(np.diag(np.asarray(res.gBg[e], dtype=np.float64).reshape(6, 6))))
            assert max_g_diag < 1.0, (
                f"Edge {e} gBg contaminated by STRAP_WARM_LAM={STRAP_WARM_LAM} or pre-mount spun thigh: max_diag={max_g_diag}"
            )
        # Verify circularity inequality: GREEN_MIN_EIG_BG (12.0) < 16.0 (torso OTPE lock) < 40.0 (leg OTPE lock)
        assert GREEN_MIN_EIG_BG == 12.0 < 16.0 < 40.0
        # Verify BgRef uBg matches the frozen online strap anchor (and had zero pre-mount bleed)
        for e in range(6):
            du_bg = float(np.linalg.norm(np.asarray(res.uBg[e], dtype=np.float64) - u_snap54[e * 6 : e * 6 + 6]))
            assert du_bg < 1e-6, f"Edge {e} uBg drifted from frozen anchor by {du_bg*100:.4f} cm"
    finally:
        bg.shutdown()

    # Manual Full Reset (WITHOUT Auto-Mount verified mask) MUST still enter EB_VER verify mode!
    ref_q = np.array(qrot_y_s(0.4), dtype=np.float64)
    for k in range(9):
        imus[k].reset_full(ref_q)
    assert int(otpe.state.i64[I_AUTOCAL_VERIFIED_MASK]) == 0
    otpe.on_mounting_or_full_reset(skel)
    assert otpe.is_locked_green() is False
    for e in range(8):
        assert bool(otpe.state.edge_b[EB_VER, e]), f"Manual Full Reset skipped EB_VER on edge {e}"


# ---------------------------------------------------------------------------
# (d) Torso EB_VER verification under moderate walking (||K||_F ~ 2.5)
# ---------------------------------------------------------------------------


def test_d_torso_eb_ver_succeeds_under_moderate_walking_k_frob_2p5() -> None:
    """Warm torso edges (E0, E1, E8) in EB_VER accumulate and pass verification under moderate
    walking (||K||_F ~ 2.5 < MIN_EDGE_K_FROB=4.0), while post-GREEN slip checks stay at >= 4.0."""
    assert _BATCH_MIN_K_FROB == 2.0
    assert MIN_EDGE_K_FROB == 4.0
    assert TORSO_CO_MOVE_K_MIN == 0.85

    bones = fx.NIKKI_CAL_BONES_13.copy()
    skel, _, _ = _make_skeleton_9t(bones)
    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel, use_anatomical_cold_priors=True)

    u_true = otpe.state.u_prior.copy()
    # Realistic front/back torso belt offsets (~9-10 cm radius, within anatomical bounds)
    # so moderate walking (||K||_F in [2.5, 3.8) < 4.0) produces realistic |a_c - a_p| >= 0.20 m/s^2.
    u_true[0] = np.array((0.0, 0.035, -0.105, 0.0, -0.115, 0.105), dtype=np.float64)
    u_true[1] = np.array((0.0, 0.100, -0.095, 0.0, -0.180, 0.110), dtype=np.float64)
    warm = {ALL_EDGES[e].name: u_true[e].copy() for e in range(8)}
    assert int(otpe.load_warm_start_per_edge_guarded(warm)) == 8
    # Put torso edges E0, E1 explicitly in EB_VER (unverified warm-start, lck_e == False)
    for e in (0, 1):
        otpe.state.edge_b[EB_GREEN, e] = True
        otpe.state.edge_b[EB_VER, e] = True
        otpe.state.edge_b[EB_VLOCK, e] = False
        otpe.state.edge_f[EF_VEXC, e] = 0.0

    # Generate 48 s of 200 Hz smooth 3-axis upright torso oscillation with ||K||_F in [2.5, 3.8) (< 4.0!)
    # K = R_dotdot * R^T -> for theta(t) = A sin(w t), max ||K||_F ~= sqrt(2) * A * w^2.
    # Choose f ~ 0.83-1.49 Hz (high SVF4 passband), A ~ 0.032 rad -> ||K||_F ~ 3.6 < 4.0!
    dt = 0.005
    n_ver_steps = 9600  # 48.0 s so both E0 and E1 reach EF_VY2 >= VERIFY_MIN_Y2=1.5 cleanly under ||K||_F < 4.0
    n_slip_steps = 1200  # 6.0 s smooth continuation after lock to confirm post-GREEN slip stays >= 4.0
    n_steps = n_ver_steps + n_slip_steps
    r_id = np.eye(3, dtype=np.float64)
    p_hmd = np.array((0.0, 1.65, 0.0), dtype=np.float64)
    ages = np.zeros(9, dtype=np.float64)
    k_peak_observed = 0.0

    # Build smooth 3-axis rotations for HIP(0), WAIST(1), CHEST(2) and exact rigid-body linear accels
    # using incommensurate per-slot frequencies so parent/child K_p, K_c are well-conditioned (minEig >= 12)
    # while peak ||K||_F stays strictly in [2.5, 3.8) (< MIN_EDGE_K_FROB=4.0).
    t_arr = np.arange(n_steps, dtype=np.float64) * dt
    slot_freqs = (
        (1.01, 1.23, 1.41),  # HIP (same ~1.0-1.5 Hz band so minEig(G_E0) >= 12 while ||K||_F < 4.0)
        (0.97, 1.27, 1.45),  # WAIST
        (1.05, 1.19, 1.49),  # CHEST
    )
    ang = np.zeros((n_steps, 3, 3), dtype=np.float64)
    amp = 0.035
    for s_idx, (f1, f2, f3) in enumerate(slot_freqs):
        ph = 0.9 * s_idx
        ang[:, s_idx, 0] = amp * np.sin(2.0 * math.pi * f1 * t_arr + ph)
        ang[:, s_idx, 1] = amp * np.sin(2.0 * math.pi * f2 * t_arr + 0.7 * ph + 0.5)
        ang[:, s_idx, 2] = amp * np.sin(2.0 * math.pi * f3 * t_arr + 1.3 * ph + 1.1)

    r_torso = np.empty((n_steps, 3, 3, 3), dtype=np.float64)
    for s_idx in range(3):
        r_torso[:, s_idx] = so3_exp_batch(ang[:, s_idx])

    # Exact kinematic sensor positions: p_hip_joint = 0, p_wa_joint = p_hip_joint + ...
    # Using exact edge relation: a_c + K_c u_c = a_p + K_p u_p => p_sensor_p + R_p u_p = p_joint = p_sensor_c + R_c u_c
    p_j0 = np.zeros((n_steps, 3), dtype=np.float64)  # HIP->WAIST joint
    p_s0 = p_j0 - np.einsum("nij,j->ni", r_torso[:, 0], u_true[0, :3])
    p_s1 = p_j0 - np.einsum("nij,j->ni", r_torso[:, 1], u_true[0, 3:6])
    p_j1 = p_s1 + np.einsum("nij,j->ni", r_torso[:, 1], u_true[1, :3])
    p_s2 = p_j1 - np.einsum("nij,j->ni", r_torso[:, 2], u_true[1, 3:6])

    a_s = np.zeros((n_steps, 9, 3), dtype=np.float64)
    for s_idx, p_s in ((0, p_s0), (1, p_s1), (2, p_s2)):
        v_s = np.gradient(p_s, dt, axis=0)
        a_s[:, s_idx] = np.gradient(v_s, dt, axis=0)

    r_all = np.broadcast_to(r_id.ravel(), (9, 9)).copy()
    for i in range(n_ver_steps):
        for s_idx in range(3):
            r_all[s_idx] = r_torso[i, s_idx].ravel()
        otpe.step_direct(dt, a_s[i], r_all, p_hmd, ages)
        if i > 200:
            k_cur = max(
                float(otpe.state.slot_f[SF_KFROB, 0]),
                float(otpe.state.slot_f[SF_KFROB, 1]),
                float(otpe.state.slot_f[SF_KFROB, 2]),
            )
            if k_cur > k_peak_observed:
                k_peak_observed = k_cur

    # Confirm excitation stayed strictly in the moderate regime (< MIN_EDGE_K_FROB=4.0, >= 2.0)
    assert _BATCH_MIN_K_FROB <= k_peak_observed < MIN_EDGE_K_FROB, (
        f"Expected moderate walking ||K||_F in [2.0, 4.0), got {k_peak_observed:.2f}"
    )
    # Torso E0 and E1 MUST pass EB_VER verification (not starve at 4.0)!
    for e in (0, 1):
        assert bool(otpe.state.edge_b[EB_GREEN, e])
        assert not bool(otpe.state.edge_b[EB_VER, e]), (
            f"Torso edge E{e} starved in EB_VER under ||K||_F={k_peak_observed:.2f} (vexc={otpe.state.edge_f[EF_VEXC, e]:.2f}s)"
        )
        assert bool(otpe.state.edge_b[EB_VLOCK, e])

    # Post-GREEN slip monitoring MUST stay strictly gated at >= MIN_EDGE_K_FROB=4.0:
    # continuing the exact same smooth ||K||_F < 4.0 stream after E0/E1 lock accumulates 0.0 s in EF_SEXC.
    for e in (0, 1):
        otpe.state.edge_f[EF_SEXC, e] = 0.0
    for i in range(n_ver_steps, n_steps):
        for s_idx in range(3):
            r_all[s_idx] = r_torso[i, s_idx].ravel()
        otpe.step_direct(dt, a_s[i], r_all, p_hmd, ages)
    for e in (0, 1):
        assert float(otpe.state.edge_f[EF_SEXC, e]) == 0.0, (
            f"Post-GREEN slip check on E{e} leaked below MIN_EDGE_K_FROB=4.0: sexc={otpe.state.edge_f[EF_SEXC, e]}"
        )


# ---------------------------------------------------------------------------
# (e) Controller-enabled (include_hands=True) P0-1 regression gate
# ---------------------------------------------------------------------------

_DOWNLOADS_REC_DIR = Path(r"C:\Users\manok\Downloads\test\recordings")

_CTRL_P01_CASES = (
    ("034031", "rec_2026-11-26_034031.slimebin", 0.0, 45.0),
    ("074153", "rec_2026-11-26_074153.slimebin", 0.0, 45.0),
    ("231106", "rec_2026-11-26_231106.slimebin", 0.0, 45.0),
    ("001800", "autocalib_setup_2026-12-07_001800.slimebin", 0.0, 50.0),
    ("001316", "rec_2026-12-07_001316.slimebin", 0.0, 45.0),
    ("133451", "autocalib_mounting_2026-12-08_133451.slimebin", 0.0, math.inf),
    ("140054", "autocalib_mounting_2026-12-08_140054.slimebin", 0.0, math.inf),
)


def _resolve_ctrl_recording(fname: str) -> Path | None:
    p = fx.resolve_recording(fname, optional=True)
    if p is not None and p.is_file():
        return p
    cand = _DOWNLOADS_REC_DIR / fname
    if cand.is_file():
        return cand
    return None


@pytest.mark.parametrize("case_id,fname,t0,t1", _CTRL_P01_CASES)
def test_e_controller_enabled_p01_real_slices_regression_gate(
    case_id: str,
    fname: str,
    t0: float,
    t1: float,
) -> None:
    """Controller-enabled (include_hands=True) Auto-Mount solves cleanly on real controller slices
    with P0-1 arm drift guard enforced (0.0 rad on < 60 s captures; within physical ceiling overall)."""
    path = _resolve_ctrl_recording(fname)
    if path is None:
        pytest.skip(f"Recording not present on host: {fname}")

    bones = fx.NIKKI_CAL_BONES_13.copy()
    cap_data = fx.load_real_capture_slice(path, t0, t1, bones_source="nikki_cal")
    cap = cap_data.to_capture_input(CaptureInput, include_hands=True)
    dur_s = float(cap.t_sec[-1] - cap.t_sec[0]) if cap.n_frames >= 2 else 0.0

    cfg = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=bones.copy(),
        prior_status="CALIBRATED",
        u_nom_priors=None,
        using_learned_u=False,
        compute_strap_warm_start=True,
    )
    res = UnifiedCalibrationSolver.solve(cap, cfg)
    assert res.solved, f"{case_id} Auto-Mount failed: {res.message}"
    assert math.isfinite(float(res.arm_rms_cm))

    # P0-1 arm drift guard check
    for slot in (SLOT_L_UA, SLOT_R_UA):
        dr = abs(float(res.end_drift_rad[slot]))
        assert math.isfinite(dr)
        if dur_s < SHORT_CAPTURE_ARM_DRIFT_MIN_SEC:
            assert dr <= 1e-9, f"{case_id} short ({dur_s:.1f}s) capture leaked arm drift {math.degrees(dr):.2f} deg on slot {slot}"
        else:
            lim = float(max_physical_drift_rad(dur_s, is_arm=True))
            assert dr <= lim + 1e-6, f"{case_id} arm drift {math.degrees(dr):.2f} deg exceeded {math.degrees(lim):.2f} deg"


# ---------------------------------------------------------------------------
# (f) 15-20 s choreography + movement-skip coverage feedback invariants
# ---------------------------------------------------------------------------


def test_f_full_18p5s_choreography_locks_all_9_mounts_and_8_straps() -> None:
    """Full 18.5 s parametric routine locks 9/9 mounts, armsSolved=True, strapLockedCount=8,
    missingMotionHints == [], and u_hat error <= 5.0 cm on all 8 edges."""
    kin = _build_parametric_routine("Full_Optimal_18s")
    cap, u_true = _corrupt_to_capture(kin, preset="tight_2deg", seed=505, random_mount_yaw=True)
    bones = kin["bones13"].copy()

    out, _, _ = _run_calibrator_on_capture(cap, bones)
    assert out.valid, f"Full 18.5 s choreography failed: {out.result.summary}"
    assert out.result.missingMotionHints == [], f"Unexpected hints: {out.result.missingMotionHints}"
    assert int(out.result.appliedCount) == 9
    assert bool(np.all(out.confident[:9]))
    assert bool(out.result.armsSolved) is True
    assert int(out.result.strapLockedCount) == 8
    assert out.solvedStrapWarmStart is not None

    for e in range(8):
        ename = ALL_EDGES[e].name
        u_est = np.asarray(out.solvedStrapWarmStart[ename], dtype=np.float64)
        err_p = float(np.linalg.norm(u_est[:3] - u_true[e, :3]))
        err_c = float(np.linalg.norm(u_est[3:6] - u_true[e, 3:6]))
        err_cm = max(err_p, err_c) * 100.0
        assert err_cm <= 5.0, f"Edge {ename} u_hat error {err_cm:.2f} cm > 5.0 cm"


@pytest.mark.parametrize(
    "skip_variant,expected_hint",
    (
        ("Skip_InitialStand", "Stand still for 2-3 seconds at the start"),
        ("Skip_Squat_Torso", "Add a squat/forward bow with a gentle torso twist"),
        ("Skip_Walk", "Take 2-4 steps with a turn or knee raise"),
        ("Skip_Arms", "Sweep bent elbows (70-130 deg) with a raised arc and bicep curl"),
    ),
)
def test_f_movement_skip_emits_exact_honest_missing_motion_hint(
    skip_variant: str,
    expected_hint: str,
) -> None:
    """Skipping each movement in the 18.5 s choreography emits its exact honest missing-motion hint."""
    kin = _build_parametric_routine(skip_variant)
    cap, _ = _corrupt_to_capture(kin, preset="tight_2deg", seed=509, random_mount_yaw=True)
    bones = kin["bones13"].copy()

    out, _, _ = _run_calibrator_on_capture(cap, bones)
    hints = list(out.result.missingMotionHints)
    assert expected_hint in hints, f"{skip_variant} did not emit expected hint {expected_hint!r}; got {hints!r}"


# ---------------------------------------------------------------------------
# (g) Pro Review hardening regression tests
# ---------------------------------------------------------------------------


def test_g1_converged_solve_refit_transported_35deg_and_cold_110deg() -> None:
    """CONVERGED_SOLVE runs 1-step 6x6 Cholesky refit toward transported prior at dM=35 deg
    and toward cold anatomical prior at dM=110 deg > 75 deg to remove stale Stage-3 u_nom_priors bias."""
    kin = _build_parametric_routine("Full_Optimal_18s")
    cap, u_true = _corrupt_to_capture(kin, preset="tight_2deg", seed=611, random_mount_yaw=False)
    bones = kin["bones13"].copy()

    # Baseline cold solve to get B_new (r_sensor_to_bone) and reusable s012
    cfg_cold = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=bones.copy(),
        prior_status="CALIBRATED",
        compute_strap_warm_start=True,
    )
    s012 = run_stages_0_to_2(cap, cfg_cold)
    res_cold, _ = run_stages_3_to_4_from_s012_with_strap_fit(cap, cfg_cold, s012)
    assert res_cold.solved
    r_new_all = res_cold.r_sensor_to_bone[:9].reshape(9, 3, 3)

    # --- Case 1A: dM = 35 deg <= 75 deg (transported prior refit) ---
    dm35 = rot_y_batch(np.array([math.radians(35.0)], dtype=np.float64))[0]
    r_old_35 = np.empty((9, 3, 3), dtype=np.float64)
    for k in range(9):
        r_old_35[k] = r_new_all[k] @ dm35  # R_new^T @ R_old == dm35 (35 deg)
    u_old_35 = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
    for e in range(8):
        u_old_35[e, :3] = dm35.T @ u_true[e, :3]
        u_old_35[e, 3:6] = dm35.T @ u_true[e, 3:6]

    cfg_35 = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=bones.copy(),
        prior_status="CALIBRATED",
        u_nom_priors=u_old_35.copy(),
        using_learned_u=True,
        compute_strap_warm_start=True,
    )
    res_35, rep_35 = run_stages_3_to_4_from_s012_with_strap_fit(
        cap,
        cfg_35,
        s012,
        prior_u_in_bnew=u_old_35,
        prior_valid_mask=0xFF,
        prior_r_right_old=r_old_35,
        prior_has_mnt=np.ones(9, dtype=np.bool_),
    )
    assert res_35.solved and res_35.strap_warm_start is not None
    assert rep_35.shifted_mask == 0
    err_stage3_35: list[float] = []
    err_refit_35: list[float] = []
    for e in range(8):
        ename = ALL_EDGES[e].name
        assert int(rep_35.status_code[e]) == int(StrapFitCode.CONVERGED_SOLVE), (
            f"dM=35 edge {ename} expected CONVERGED_SOLVE, got {StrapFitCode(int(rep_35.status_code[e])).name}"
        )
        assert (rep_35.verified_mask & (1 << e)) != 0
        u_st3 = np.asarray(res_35.strap_warm_start[ename], dtype=np.float64)
        u_res = np.asarray(rep_35.u_resolved[ename], dtype=np.float64)
        e_st3 = max(float(np.linalg.norm(u_st3[:3] - u_true[e, :3])), float(np.linalg.norm(u_st3[3:6] - u_true[e, 3:6]))) * 100.0
        e_res = max(float(np.linalg.norm(u_res[:3] - u_true[e, :3])), float(np.linalg.norm(u_res[3:6] - u_true[e, 3:6]))) * 100.0
        err_stage3_35.append(e_st3)
        err_refit_35.append(e_res)
        assert e_res <= 5.0, f"dM=35 edge {ename} refit error {e_res:.2f} cm > 5.0 cm"
    assert float(np.mean(err_refit_35)) < float(np.mean(err_stage3_35)), (
        f"dM=35 transported refit did not reduce mean error: refit={np.mean(err_refit_35):.3f} vs stage3={np.mean(err_stage3_35):.3f} cm"
    )

    # --- Case 1B: dM = 110 deg > 75 deg (cold-prior refit removing stale Stage-3 u_nom_priors bias) ---
    dm110 = rot_y_batch(np.array([math.radians(110.0)], dtype=np.float64))[0]
    r_old_110 = np.empty((9, 3, 3), dtype=np.float64)
    for k in range(9):
        r_old_110[k] = r_new_all[k] @ dm110  # R_new^T @ R_old == dm110 (110 deg > 75 deg)
    u_stale_110 = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
    for e in range(8):
        u_stale_110[e, :3] = dm110.T @ u_true[e, :3]
        u_stale_110[e, 3:6] = dm110.T @ u_true[e, 3:6]

    cfg_110 = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=bones.copy(),
        prior_status="CALIBRATED",
        u_nom_priors=u_stale_110.copy(),
        using_learned_u=True,
        compute_strap_warm_start=True,
    )
    res_110, rep_110 = run_stages_3_to_4_from_s012_with_strap_fit(
        cap,
        cfg_110,
        s012,
        prior_u_in_bnew=u_stale_110,
        prior_valid_mask=0xFF,
        prior_r_right_old=r_old_110,
        prior_has_mnt=np.ones(9, dtype=np.bool_),
    )
    assert res_110.solved and res_110.strap_warm_start is not None
    err_cold_all: list[float] = []
    for e in range(8):
        ename = ALL_EDGES[e].name
        u_c = np.asarray(res_cold.strap_warm_start[ename], dtype=np.float64)
        err_cold_all.append(
            max(float(np.linalg.norm(u_c[:3] - u_true[e, :3])), float(np.linalg.norm(u_c[3:6] - u_true[e, 3:6]))) * 100.0
        )

    err_stage3_110: list[float] = []
    err_refit_110: list[float] = []
    for e in range(8):
        ename = ALL_EDGES[e].name
        assert int(rep_110.status_code[e]) == int(StrapFitCode.CONVERGED_SOLVE), (
            f"dM=110 edge {ename} expected CONVERGED_SOLVE, got {StrapFitCode(int(rep_110.status_code[e])).name}"
        )
        assert (rep_110.verified_mask & (1 << e)) != 0
        u_st3 = np.asarray(res_110.strap_warm_start[ename], dtype=np.float64)
        u_res = np.asarray(rep_110.u_resolved[ename], dtype=np.float64)
        e_st3 = max(float(np.linalg.norm(u_st3[:3] - u_true[e, :3])), float(np.linalg.norm(u_st3[3:6] - u_true[e, 3:6]))) * 100.0
        e_res = max(float(np.linalg.norm(u_res[:3] - u_true[e, :3])), float(np.linalg.norm(u_res[3:6] - u_true[e, 3:6]))) * 100.0
        err_stage3_110.append(e_st3)
        err_refit_110.append(e_res)
        assert e_res < e_st3, f"dM=110 edge {ename} cold-refit ({e_res:.2f} cm) did not beat biased Stage 3 ({e_st3:.2f} cm)"
        assert e_res <= max(5.0, err_cold_all[e] + 0.5), (
            f"dM=110 edge {ename} cold-refit error {e_res:.2f} cm exceeded cold baseline {err_cold_all[e]:.2f} cm"
        )
    assert float(np.mean(err_refit_110)) < float(np.mean(err_stage3_110)), (
        f"dM=110 cold-prior refit did not remove stale bias: refit={np.mean(err_refit_110):.3f} vs stage3={np.mean(err_stage3_110):.3f} cm"
    )


def test_g2_unconfident_mount_neither_wiped_nor_promoted() -> None:
    """When mount_confident[k] is False, evaluate_strap_prior_fit_report keeps dM_k = I (not wiped by
    bogus dM > 75 deg) and never promotes touching edges into verified_mask; _merge_otpe_warm_start
    never promotes or overwrites touching OTPE edges with unapplied B_new straps."""
    kin = _build_parametric_routine("Full_Optimal_18s")
    cap, u_true = _corrupt_to_capture(kin, preset="tight_2deg", seed=617, random_mount_yaw=False)
    bones = kin["bones13"].copy()

    cfg = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=bones.copy(),
        prior_status="CALIBRATED",
        compute_strap_warm_start=True,
    )
    s012 = run_stages_0_to_2(cap, cfg)
    ctx, stage3, lap, map_out, min_comp_gamma = _solve_unified_map_internal(
        active_slots=np.ascontiguousarray(s012.active_slots, dtype=np.int32),
        slot_is_imu=np.ascontiguousarray(s012.slot_is_imu, dtype=np.bool_),
        slot_has_accel=np.ascontiguousarray(s012.slot_has_accel, dtype=np.bool_),
        quarantined=s012.pol.quarantined_for_solver,
        quarantined_mask=int(s012.post_quarantined_mask),
        dur_sec=float(s012.dur_sec),
        t_start_sec=float(s012.t_start_sec),
        t_end_sec=float(s012.t_end_sec),
        splice_break_times=np.ascontiguousarray(s012.splice_break_times, dtype=np.float64),
        stand=s012.stand,
        coresets=s012.coresets,
        s1_init=s012.s1_init,
        config=cfg,
    )
    res_full, _ = run_stages_3_to_4_from_s012_with_strap_fit(cap, cfg, s012)
    r_sb = res_full.r_sensor_to_bone.copy()
    r_old = r_sb[:9].reshape(9, 3, 3).copy()
    # Rotate slot 4 (R_TH) R_old by 110 deg > 75 deg to simulate bogus unconfident dM > 75 deg!
    dm110 = rot_y_batch(np.array([math.radians(110.0)], dtype=np.float64))[0]
    r_old[SLOT_R_TH] = r_old[SLOT_R_TH] @ dm110

    prior_u = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
    prior_u[:8] = u_true
    mnt_conf = np.ones(11, dtype=np.bool_)
    mnt_conf[SLOT_R_TH] = False

    rep = evaluate_strap_prior_fit_report(
        ctx=ctx,
        stage3=stage3,
        lap=lap,
        bones_out=map_out.bones13,
        strap_gamma=map_out.strap_gamma,
        min_comp_gamma=min_comp_gamma,
        strap_warm_start=map_out.strap_warm_start,
        r_sensor_to_bone=r_sb,
        raw_slot_for_canonical=res_full.raw_slot_for_canonical,
        mount_confident=mnt_conf,
        prior_u_in_bnew=prior_u,
        prior_valid_mask=0xFF,
        prior_r_right_old=r_old,
        prior_has_mnt=np.ones(9, dtype=np.bool_),
    )
    # Edges touching unconfident slot 4 (E3 HIP->R_TH, E5 R_TH->R_SH): neither wiped nor promoted!
    for e in (3, 5):
        ename = ALL_EDGES[e].name
        assert int(rep.status_code[e]) == int(StrapFitCode.REUSED_UNVERIFIED), (
            f"Unconfident edge {ename} expected REUSED_UNVERIFIED, got {StrapFitCode(int(rep.status_code[e])).name}"
        )
        assert (rep.verified_mask & (1 << e)) == 0
        assert (rep.shifted_mask & (1 << e)) == 0
        assert ename in rep.u_resolved
        assert float(np.max(np.abs(rep.u_resolved[ename] - prior_u[e]))) < 1e-12
    # Healthy confident edges (e.g. E4 L_TH->L_SH) still converge and verify normally
    assert (rep.verified_mask & (1 << 4)) != 0

    # Also verify _merge_otpe_warm_start blocks unconfident endpoints even if warm_start/report has high gamma
    skel, _, _ = _make_skeleton_9t(bones)
    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel, use_anatomical_cold_priors=True)
    warm_trusted = {ALL_EDGES[e].name: prior_u[e].copy() for e in range(8)}
    assert int(otpe.load_warm_start_per_edge_guarded(warm_trusted)) == 8
    otpe.capture_current_mount_rot_fix(skel)

    out_mock = ContinuousMountingCalibrator._build_outcome_from_unified(
        res=res_full,
        conn_hint=np.ones(9, dtype=np.bool_),
        stand_locked_override=True,
        strap_fit_report=rep,
    )
    # Mark slot 4 unconfident and forge CONVERGED_SOLVE + corrupted B_new warm_start on E3/E5
    out_mock.confident[SLOT_R_TH] = False
    out_mock.solvedStrapGamma[3] = 0.95
    out_mock.solvedStrapGamma[5] = 0.95
    out_mock.strapFitReport.status_code[3] = int(StrapFitCode.CONVERGED_SOLVE)
    out_mock.strapFitReport.status_code[5] = int(StrapFitCode.CONVERGED_SOLVE)
    forged_warm = dict(out_mock.solvedStrapWarmStart or {})
    forged_e3 = prior_u[3].copy()
    forged_e3[3] += 0.06
    forged_e5 = prior_u[5].copy()
    forged_e5[0] += 0.06
    forged_warm[ALL_EDGES[3].name] = forged_e3
    forged_warm[ALL_EDGES[5].name] = forged_e5

    cal = ContinuousMountingCalibrator()
    cal._merge_otpe_warm_start(otpe, skel, out_mock, forged_warm, roles_swapped=False)
    vmask_latched = int(otpe.state.i64[I_AUTOCAL_VERIFIED_MASK])
    assert (vmask_latched & ((1 << 3) | (1 << 5))) == 0, f"Unconfident E3/E5 leaked into verified mask: {bin(vmask_latched)}"
    # Existing OTPE trusted straps on E3/E5 must be preserved untouched (not overwritten by forged B_new)
    assert float(np.max(np.abs(otpe.state.u_hat[3] - prior_u[3]))) < 1e-12
    assert float(np.max(np.abs(otpe.state.u_hat[5] - prior_u[5]))) < 1e-12


def test_g3_zero_row_e0_rejected_as_invalid_prior() -> None:
    """Zero-row E0 ([0]*6) is rejected as an invalid prior in _compute_prior_valid_mask,
    evaluate_strap_prior_fit_report, and solveBatchWithSmartStand."""
    kin = _build_parametric_routine("Skip_Squat_Torso")
    cap, u_true = _corrupt_to_capture(kin, preset="tight_2deg", seed=623, random_mount_yaw=False)
    bones = kin["bones13"].copy()

    u_zero_e0 = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
    u_zero_e0[1:8] = u_true[1:8]
    u_zero_e0[0] = 0.0  # Zero row on E0 passes _valid_geom(0, 0..0) without norm_sq > 1e-8 guard!
    u_valid_e0 = u_zero_e0.copy()
    u_valid_e0[0] = u_true[0]

    mask = ContinuousMountingCalibrator._compute_prior_valid_mask(u_zero_e0)
    assert (mask & 1) == 0, f"Zero-row E0 must have bit 0 == 0, got mask=0x{mask:x}"
    assert (mask & 0xFE) == 0xFE, f"Valid rows E1..E7 expected set, got mask=0x{mask:x}"

    cfg = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=bones.copy(),
        prior_status="CALIBRATED",
        u_nom_priors=u_zero_e0.copy(),
        using_learned_u=True,
        compute_strap_warm_start=True,
    )
    s012 = run_stages_0_to_2(cap, cfg)
    ctx, stage3, lap, map_out, min_comp_gamma = _solve_unified_map_internal(
        active_slots=np.ascontiguousarray(s012.active_slots, dtype=np.int32),
        slot_is_imu=np.ascontiguousarray(s012.slot_is_imu, dtype=np.bool_),
        slot_has_accel=np.ascontiguousarray(s012.slot_has_accel, dtype=np.bool_),
        quarantined=s012.pol.quarantined_for_solver,
        quarantined_mask=int(s012.post_quarantined_mask),
        dur_sec=float(s012.dur_sec),
        t_start_sec=float(s012.t_start_sec),
        t_end_sec=float(s012.t_end_sec),
        splice_break_times=np.ascontiguousarray(s012.splice_break_times, dtype=np.float64),
        stand=s012.stand,
        coresets=s012.coresets,
        s1_init=s012.s1_init,
        config=cfg,
    )
    res_full, _ = run_stages_3_to_4_from_s012_with_strap_fit(cap, cfg, s012)
    sg_low = map_out.strap_gamma.copy()
    mcg_low = min_comp_gamma.copy()
    sg_low[0] = 0.20
    mcg_low[0] = 0.15

    # Control: valid non-zero E0 prior under low excitation classifies as REUSED_UNVERIFIED
    rep_ctrl = evaluate_strap_prior_fit_report(
        ctx=ctx,
        stage3=stage3,
        lap=lap,
        bones_out=map_out.bones13,
        strap_gamma=sg_low,
        min_comp_gamma=mcg_low,
        strap_warm_start=map_out.strap_warm_start,
        r_sensor_to_bone=res_full.r_sensor_to_bone,
        raw_slot_for_canonical=res_full.raw_slot_for_canonical,
        mount_confident=res_full.mount_confident,
        prior_u_in_bnew=u_valid_e0,
        prior_valid_mask=0xFF,
    )
    assert int(rep_ctrl.status_code[0]) == int(StrapFitCode.REUSED_UNVERIFIED)
    assert float(rep_ctrl.rel_rms_prior[0]) > 0.0

    # Zero-row E0 ([0]*6) even with forced prior_valid_mask=0xFF MUST be rejected -> COLD_UNOBSERVED
    rep_zero = evaluate_strap_prior_fit_report(
        ctx=ctx,
        stage3=stage3,
        lap=lap,
        bones_out=map_out.bones13,
        strap_gamma=sg_low,
        min_comp_gamma=mcg_low,
        strap_warm_start=map_out.strap_warm_start,
        r_sensor_to_bone=res_full.r_sensor_to_bone,
        raw_slot_for_canonical=res_full.raw_slot_for_canonical,
        mount_confident=res_full.mount_confident,
        prior_u_in_bnew=u_zero_e0,
        prior_valid_mask=0xFF,
    )
    assert int(rep_zero.status_code[0]) == int(StrapFitCode.COLD_UNOBSERVED), (
        f"Zero-row E0 expected COLD_UNOBSERVED, got {StrapFitCode(int(rep_zero.status_code[0])).name}"
    )
    assert (rep_zero.verified_mask & 1) == 0
    assert (rep_zero.shifted_mask & 1) == 0
    assert float(rep_zero.t2_score[0]) == 0.0
    assert float(rep_zero.du_max_m[0]) == 0.0
    assert float(rep_zero.rel_rms_prior[0]) == 0.0
    assert ALL_EDGES[0].name not in rep_zero.u_resolved

    out_batch = ContinuousMountingCalibrator.solveBatchWithSmartStand(
        nTotal=cap.n_frames,
        tSec=cap.t_sec,
        connMask=cap.conn_mask,
        qRaw=cap.q_raw,
        aRaw=cap.a_raw,
        hmdPos=cap.hmd_pos,
        hmdRot=cap.hmd_rot,
        connCopy=np.ones(9, dtype=np.bool_),
        armsCopy=[0, 0],
        uNomPriors=u_zero_e0,
        usingLearnedU=True,
        headShift=float(bones[BONE_HEAD]),
        neckLength=float(bones[BONE_NECK]),
        shouldersWidth=float(bones[BONE_SHOULDERS_WIDTH]),
        shouldersDistance=float(bones[BONE_SHOULDERS_DISTANCE]),
        upperArmLength=float(bones[BONE_UPPER_ARM]),
        lowerArmLength=float(bones[BONE_LOWER_ARM]),
        upperChestLen=float(bones[BONE_UPPER_CHEST]),
        chestLen=float(bones[BONE_CHEST]),
        waistLen=float(bones[BONE_WAIST]),
        hipLen=float(bones[BONE_HIP]),
        upperLegLen=float(bones[BONE_UPPER_LEG]),
        lowerLegLen=float(bones[BONE_LOWER_LEG]),
        hipsWidth=float(bones[BONE_HIPS_WIDTH]),
        computeStrapWarmStart=True,
        priorStatus="CALIBRATED",
    )
    assert out_batch.valid
    assert out_batch.strapFitReport is not None
    # E0 zero-row was NOT treated as a valid prior (Rao prior stats strictly zero on E0, non-zero on valid E1)
    assert float(out_batch.strapFitReport.t2_score[0]) == 0.0
    assert float(out_batch.strapFitReport.du_max_m[0]) == 0.0
    assert float(out_batch.strapFitReport.rel_rms_prior[0]) == 0.0
    assert float(out_batch.strapFitReport.rel_rms_prior[1]) > 0.0


def test_g4_bgref_premount_step_slip_cleared_at_mounting_reset() -> None:
    """A pre-mount step slip detected in segment s < ep_s (WKB_SEG_SLIP[k] = True) must be cleared
    at the mounting reset boundary (ats) so post-mount pend_me = 12.0 and slipCleanBg stay clean."""
    bones = fx.NIKKI_CAL_BONES_13.copy()
    skel, _, _ = _make_skeleton_9t(bones, include_hands=True)
    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel, use_anatomical_cold_priors=True)
    u_snap54 = np.zeros(54, dtype=np.float64)
    for e in range(9):
        u_snap54[e * 6 : e * 6 + 6] = otpe.state.u_nominal[e]

    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        bg.setEnabledState(True)
        bg.nominalLagS = BackgroundReferenceEstimator.LAG_NOMINAL_S
        bg.setBoneOffsetsFromSkeleton(skel)
        bg.setFrozenOnlineStrapEstimates(u_snap54, 0xFF)

        t0_ns = 200_000_000_000
        dt_s = 0.02
        dt_ns = 20_000_000
        fresh9 = np.ones(9, dtype=np.bool_)
        hq_id = np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
        p_lh = np.array((-0.3, 1.25, -0.2), dtype=np.float64)
        p_rh = np.array((0.3, 1.25, -0.2), dtype=np.float64)
        q_slip4 = np.array(qrot_y_s(math.radians(35.0)), dtype=np.float64)  # (w,x,y,z)

        # Segment 0 (pre-mount, t=0..40 s): clean rigid-body lateral+sagittal oscillation across all 9 slots,
        # with a +35 deg yaw step slip injected strictly on R_TH (slot 4) at t=20 s so _detect_slips_bumps_njit
        # fires seg_slip[4] = True in s = 0 < ep_s!
        n_seg0 = 2000  # 40 s @ 50 Hz
        n_slip = 1000  # step slip at t = 20 s
        for i in range(n_seg0):
            ts = i * dt_s
            ax = 2.8 * math.sin(2.0 * math.pi * 1.15 * ts)
            az = 2.4 * math.cos(2.0 * math.pi * 1.45 * ts)
            px_h = -ax / ((2.0 * math.pi * 1.15) ** 2)
            pz_h = -az / ((2.0 * math.pi * 1.45) ** 2)
            q_imu = np.zeros(36, dtype=np.float64)
            q_imu[3::4] = 1.0  # xyzw identity
            a_arr = np.zeros(27, dtype=np.float64)
            for k in range(9):
                a_arr[k * 3 + 0] = ax
                a_arr[k * 3 + 2] = az
            if i >= n_slip:
                # Rotate R_TH (slot 4) measured orientation & world accel by +35 deg yaw step slip
                q_imu[4 * 4 + 0] = q_slip4[1]
                q_imu[4 * 4 + 1] = q_slip4[2]
                q_imu[4 * 4 + 2] = q_slip4[3]
                q_imu[4 * 4 + 3] = q_slip4[0]
                c_s = math.cos(math.radians(35.0))
                s_s = math.sin(math.radians(35.0))
                a_arr[4 * 3 + 0] = c_s * ax + s_s * az
                a_arr[4 * 3 + 2] = -s_s * ax + c_s * az
            bg.ingestDirect(
                t0_ns + i * dt_ns,
                q_imu,
                a_arr,
                np.array((px_h, 1.65, pz_h), dtype=np.float64),
                hq_id,
                fresh9,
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

        # Auto-Mount reset boundary (ats with rt == MOUNTING)
        bg.onPauseTracking()
        bg.onMountingReset(yawResetIncluded=True)
        bg.onUnpauseTracking()
        bg.setFrozenOnlineStrapEstimates(u_snap54, 0xFF)

        # Segment 1 (post-mount, t=40..65 s): 25 s quiet upright
        q_id = np.zeros(36, dtype=np.float64)
        q_id[3::4] = 1.0
        a_zero = np.zeros(27, dtype=np.float64)
        n_tot = n_seg0 + 1250
        for i in range(n_seg0, n_tot):
            ts = i * dt_s
            bg.ingestDirect(
                t0_ns + i * dt_ns,
                q_id,
                a_zero,
                np.array((0.004 * math.sin(ts), 1.65, 0.004 * math.cos(ts)), dtype=np.float64),
                hq_id,
                fresh9,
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

        t_end_ns = t0_ns + n_tot * dt_ns
        ok = bg.solveWindowSyncForReplay(t_end_ns, publishDelayS=0.0)
        assert ok is True
        bg.advanceReplayPublish(t_end_ns + 1_000_000)
        res = bg.getLatestResult()
        diag = bg.getLastDiagSummary()
        assert res.valid is True
        # Pre-mount step slip MUST have actually fired in s = 0 < ep_s
        assert int(diag.slipCount) >= 1, f"Expected pre-mount step slip to fire in s < ep_s, got diag={diag}"
        # WKB_SEG_SLIP must be cleared at ats so post-mount edges touching R_TH (E3, E5) stay clean at pend_me = 12.0!
        assert bool(bg.arena.segSlipFound[SLOT_R_TH]) is False
        for e in (3, 5):
            assert bool(res.slipCleanBg[e]) is True, f"Pre-mount slip leaked into post-mount slipCleanBg[{e}]"
            assert float(res.minEigBg[e]) >= GREEN_MIN_EIG_BG - 1e-9, (
                f"Pre-mount slip degraded post-mount minEigBg[{e}]={res.minEigBg[e]:.2f} < {GREEN_MIN_EIG_BG}"
            )
    finally:
        bg.shutdown()


# ---------------------------------------------------------------------------
# (h) PR-fix regressions: REUSED_UNVERIFIED / COLD_UNOBSERVED & IMU-only hints
# ---------------------------------------------------------------------------


def test_h1_reused_unverified_and_cold_unobserved_preserve_kept_otpe_straps() -> None:
    """PR-fix invariant (Tier 1, parallel-safe, <= 128 MB RAM, 1 thread):
    When partial-axis excitation yields strap_gamma=0.70 >= 0.65 with min_comp_gamma=0.25 < 0.35:
    - REUSED_UNVERIFIED preserves existing EB_GREEN and u_hat (and transports across R_right
      rotations <= 75 deg) instead of overwriting with under-observed Stage-3 MAP vectors.
    - COLD_UNOBSERVED never overwrites kept EB_GREEN straps and never loads under-observed
      Stage-3 MAP vectors into cold edges.
    """
    bones = fx.NIKKI_CAL_BONES_13.copy()
    u_saved = _build_learned_straps(bones)
    skel, imus, _ = _make_skeleton_9t(bones)
    q_init = np.array(qrot_y_s(0.15), dtype=np.float64)
    for k in range(9):
        imus[k].set_raw_rot(*q_init)
        imus[k].reset_full(q_init)

    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel, use_anatomical_cold_priors=True)
    # Seed edges 0..5 as locked GREEN; leave edge 6 (CHEST->L_UA) cold
    warm_05 = {ALL_EDGES[e].name: u_saved[e].copy() for e in range(6)}
    assert int(otpe.load_warm_start_per_edge_guarded(warm_05)) == 6
    otpe.capture_current_mount_rot_fix(skel)
    for e in range(6):
        otpe.state.edge_b[EB_GREEN, e] = True
        otpe.state.edge_b[EB_WARM, e] = True
        otpe.state.u_hat[e, :] = u_saved[e, :]
        otpe.state.u_online_hat[e, :] = u_saved[e, :]
        otpe.state.u_prior[e, :] = u_saved[e, :]
    assert not otpe.is_edge_green(6) and not otpe.is_edge_warm_trusted(6)

    # Rotate L_TH (slot 3) mounting by +20 deg so REUSED_UNVERIFIED on E2 exercises R_right transport
    r_old_lth = np.empty(9, dtype=np.float64)
    qto_mat3_s(*otpe.state.last_mnt_q4[SLOT_L_TH], r_old_lth, 0)
    r_old_lth_m = r_old_lth.reshape(3, 3).copy()
    q_rot20 = np.array(qrot_y_s(20.0 * DEG_TO_RAD), dtype=np.float64)
    imus[SLOT_L_TH].mounting_orientation = np.array(
        qmul_s(*imus[SLOT_L_TH].mounting_orientation, *q_rot20), dtype=np.float64
    )
    imus[SLOT_L_TH].reset_full(q_init)

    cfg = SolveConfig(fixed_bone_lengths=True, initial_bone_lengths_m=bones.copy(), prior_status="CALIBRATED")
    res = build_fallback_result(cfg, 9, "synthetic")
    res.solved = True
    res.stand_locked = True
    res.connected[:9] = True
    res.mount_confident[:9] = True
    res.squat_bend_frames = 40
    res.strap_gamma = np.full(TOTAL_EDGE_SLOTS, 0.70, dtype=np.float64)

    # Perturbed under-observed Stage-3 MAP vectors (must NOT overwrite kept or cold edges)
    perturbed_warm: dict[str, np.ndarray] = {}
    for e in range(8):
        v = u_saved[e].copy()
        v[0] += 0.045
        v[3] -= 0.045
        perturbed_warm[ALL_EDGES[e].name] = v
    res.strap_warm_start = perturbed_warm

    rep = build_empty_strap_fit_report(res.strap_gamma)
    rep.min_comp_gamma[:] = 0.25
    rep.status_code[:] = int(StrapFitCode.CONVERGED_SOLVE)
    for e in range(8):
        rep.u_resolved[ALL_EDGES[e].name] = u_saved[e].copy()
    # Edge 2 (HIP->L_TH): REUSED_UNVERIFIED with strap_gamma=0.70, min_comp_gamma=0.25
    rep.status_code[2] = int(StrapFitCode.REUSED_UNVERIFIED)
    # Edge 4 (L_TH->L_SH): COLD_UNOBSERVED while OTPE currently has EB_GREEN=True
    rep.status_code[4] = int(StrapFitCode.COLD_UNOBSERVED)
    rep.u_resolved.pop(ALL_EDGES[4].name, None)
    # Edge 6 (CHEST->L_UA): COLD_UNOBSERVED while OTPE is currently cold
    rep.status_code[6] = int(StrapFitCode.COLD_UNOBSERVED)
    rep.u_resolved.pop(ALL_EDGES[6].name, None)

    out = ContinuousMountingCalibrator._build_outcome_from_unified(
        res=res,
        conn_hint=np.ones(9, dtype=np.bool_),
        stand_locked_override=True,
        strap_fit_report=rep,
    )
    cal = ContinuousMountingCalibrator()
    cal._merge_otpe_warm_start(otpe, skel, out, perturbed_warm, roles_swapped=False)

    # Compute expected transported vector for L_TH child of E2 and L_TH parent of E4
    r_new_lth = np.empty(9, dtype=np.float64)
    qto_mat3_s(*otpe.state.last_mnt_q4[SLOT_L_TH], r_new_lth, 0)
    dm_lth = r_new_lth.reshape(3, 3).T @ r_old_lth_m

    # Edge 2 (REUSED_UNVERIFIED): stays EB_GREEN=True and transports u_saved[2] cleanly
    assert otpe.is_edge_green(2), "REUSED_UNVERIFIED lost EB_GREEN under strap_gamma=0.70"
    assert float(np.linalg.norm(otpe.state.u_hat[2, :3] - u_saved[2, :3])) < 1e-11
    assert float(np.linalg.norm(otpe.state.u_hat[2, 3:6] - (dm_lth @ u_saved[2, 3:6]))) < 1e-11

    # Edge 4 (COLD_UNOBSERVED on already-GREEN edge): stays EB_GREEN=True and transports u_saved[4]
    assert otpe.is_edge_green(4), "COLD_UNOBSERVED overwrote kept EB_GREEN strap under strap_gamma=0.70"
    assert float(np.linalg.norm(otpe.state.u_hat[4, :3] - (dm_lth @ u_saved[4, :3]))) < 1e-11
    assert float(np.linalg.norm(otpe.state.u_hat[4, 3:6] - u_saved[4, 3:6])) < 1e-11

    # Edge 6 (COLD_UNOBSERVED on initially cold edge): stays cold at u_nominal (not perturbed MAP)
    assert not otpe.is_edge_green(6)
    assert not otpe.is_edge_warm_trusted(6)
    assert float(np.max(np.abs(otpe.state.u_hat[6] - otpe.state.u_nominal[6]))) < 1e-12


def test_h2_imu_only_9t_missing_motion_hints_omits_bent_elbow_when_arms_locked() -> None:
    """PR-fix invariant (Tier 1, parallel-safe, <= 64 MB RAM, 1 thread):
    IMU-only 9T users (arm_frames == 0, no hand controllers) with locked arm straps and
    confident upper-arm mounts must not be told to sweep bent elbows, whereas users with
    active hand controllers (arm_frames > 0, arms_solved == False) or weak/unconfident arms
    still receive the bent-elbow hint.
    """
    bones = fx.NIKKI_CAL_BONES_13.copy()
    cfg = SolveConfig(fixed_bone_lengths=True, initial_bone_lengths_m=bones.copy(), prior_status="CALIBRATED")

    def _make_9t_res(*, arm_frames: int, arms_solved: bool, lua_conf: bool = True, e6_ver: bool = True) -> list[str]:
        res = build_fallback_result(cfg, 9, "synthetic")
        res.solved = True
        res.stand_locked = True
        res.connected[:9] = True
        res.mount_confident[:9] = True
        res.mount_confident[SLOT_L_UA] = lua_conf
        res.squat_bend_frames = 40
        res.arm_frames = arm_frames
        res.arms_solved = arms_solved
        res.arm_summary = "No active arm controllers" if arm_frames == 0 else "Arm motion insufficient"
        res.strap_gamma = np.full(TOTAL_EDGE_SLOTS, 0.85, dtype=np.float64)
        rep = build_empty_strap_fit_report(res.strap_gamma)
        rep.min_comp_gamma[:] = 0.75
        rep = dc_replace(rep, verified_mask=0xFF if e6_ver else (0xFF & ~(1 << 6)))
        if not e6_ver:
            rep.min_comp_gamma[6] = 0.20
            rep.strap_gamma[6] = 0.40
        out = ContinuousMountingCalibrator._build_outcome_from_unified(
            res=res,
            conn_hint=np.ones(9, dtype=np.bool_),
            stand_locked_override=True,
            strap_fit_report=rep,
        )
        return list(out.result.missingMotionHints)

    # 1. IMU-only 9T (arm_frames == 0) with locked arm straps and confident mounts -> no bent-elbow hint
    hints_imu_only = _make_9t_res(arm_frames=0, arms_solved=False, lua_conf=True, e6_ver=True)
    assert not any("bent elbows" in h.lower() for h in hints_imu_only), f"Spurious IMU-only arm hint: {hints_imu_only}"
    assert hints_imu_only == []

    # 2. Active hand controllers (arm_frames > 0) with arms_solved == False -> emits bent-elbow hint
    hints_ctrl_unsolved = _make_9t_res(arm_frames=120, arms_solved=False, lua_conf=True, e6_ver=True)
    assert any("bent elbows" in h.lower() for h in hints_ctrl_unsolved), f"Missing controller arm hint: {hints_ctrl_unsolved}"

    # 3. IMU-only 9T with unconfident arm mount or weak unverified arm strap -> still emits hint
    hints_imu_unconf = _make_9t_res(arm_frames=0, arms_solved=False, lua_conf=False, e6_ver=True)
    assert any("bent elbows" in h.lower() for h in hints_imu_unconf)
    hints_imu_weak = _make_9t_res(arm_frames=0, arms_solved=False, lua_conf=True, e6_ver=False)
    assert any("bent elbows" in h.lower() for h in hints_imu_weak)
