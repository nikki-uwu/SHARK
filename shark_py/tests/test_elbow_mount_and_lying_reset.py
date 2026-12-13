"""Tier 1 unit & regression tests for WP2/WP3 elbow Auto-Mount and lying yaw-reset fixes.

Tested invariants:
  - Fix A (P0): tracker_reset_yaw_njit weights ONLY yaw_reset_offset_rad by signed
    smoothstep(0.50, 0.85, arm_up_y), preserving exact 0.000 deg parity while standing
    (arm_up_y >= 0.85), zeroing world-Y swing when horizontal/supine/UI-reach (arm_up_y <= 0.50)
    or overhead (arm_up_y < 0) without mutating stored yaw_reset_offset_rad, matching exact
    C^1 smoothstep across (0.50, 0.85), leaving Event C extra_yaw_offset_rad 100% unattenuated,
    and guarding non-finite offsets.
  - Fix B (P1): Stratified ArmCoreset + conditioning-first armsSolved gate solves arms cleanly
    on straight-arm fast spinning + brief bent curls while still rejecting straight-arm-only
    and shallow-bend-only motions.
  - Fix C (P2): Torso cumulative world-Y travel gates < 60 s Auto-Mount arm end-drift in both
    build_state_layout and ContinuousMountingCalibrator.clampEndDriftRad (calm < 720 deg stays
    locked at 0.0; high-spin >= 720 deg unlocks regularized arm drift bounded by
    max_physical_drift_rad).
  - Fix D2a (P3): Auto-Mount fixes k_sta = 1.0 (idx_arm_ksta == -1) while Proportions retains
    free k_sta (idx_arm_ksta >= 0), and deep-squat R4 arm weighting follows exact smoothstep
    sqrt_w_arms across chest tilts 0..75 deg.

Tier: Tier 1 (parallel-safe, zero shared mutable state).
Headroom budget: <= 1 CPU core, < 256 MB RAM.
Pure ASCII (0 bytes > 127).
"""
from __future__ import annotations

import math
import os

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

from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
from shark_py.shark.calib_unified import UnifiedCalibrationSolver
from shark_py.shark.calib_unified_map import build_map_problem, build_state_layout, compute_arm_bent_elbow_ok
from shark_py.shark.calib_unified_types import (
    DEFAULT_BONES13_M,
    MAX_BODY_SLOTS,
    SHORT_CAPTURE_ARM_DRIFT_MIN_SEC,
    SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG,
    SLOT_CHEST,
    SLOT_HIP,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_L_UA,
    SLOT_R_SH,
    SLOT_R_TH,
    SLOT_R_UA,
    SLOT_WAIST,
    ArmCoresetData,
    CaptureInput,
    ProportionsStatus,
    SolveConfig,
    Stage1AnchorResult,
    Stage1AzimuthResult,
    Stage2CoresetResult,
    max_physical_drift_rad,
)
from shark_py.shark.ik_math import DEG_TO_RAD, RAD_TO_DEG, vertical_yaw_rad_from_mat3
from shark_py.slimevr.math_quat import qmul_s, qrot_s, qto_mat3_s, wrap_deg
from shark_py.slimevr.tracker import (
    F2_ALLOW_MNT,
    F2_ALLOW_RST,
    F_SEND,
    make_tracker_soa,
    tracker_continuous_mount_njit,
    tracker_get_phys_rot_s_njit,
    tracker_reset_yaw_njit,
)


def _qrot_x(rad: float) -> tuple[float, float, float, float]:
    h = 0.5 * rad
    return (math.cos(h), math.sin(h), 0.0, 0.0)


def _qrot_y(rad: float) -> tuple[float, float, float, float]:
    h = 0.5 * rad
    return (math.cos(h), 0.0, math.sin(h), 0.0)


def _qrot_z(rad: float) -> tuple[float, float, float, float]:
    h = 0.5 * rad
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def _qmul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return qmul_s(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3])


def _quat_yaw_deg(q: tuple[float, float, float, float]) -> float:
    m9 = np.zeros(9, dtype=np.float64)
    qto_mat3_s(q[0], q[1], q[2], q[3], m9, 0)
    return float(vertical_yaw_rad_from_mat3(m9, 0) * RAD_TO_DEG)


def _quat_yzx_yaw_deg(q: tuple[float, float, float, float]) -> float:
    m9 = np.zeros(9, dtype=np.float64)
    qto_mat3_s(q[0], q[1], q[2], q[3], m9, 0)
    # Match TrackerResetsHandler YZX yaw extraction: atan2(-m[2,0], m[0,0]) when away from gimbal lock
    return float(math.atan2(-float(m9[6]), float(m9[0])) * RAD_TO_DEG)


def _make_mounted_arm_soa(stance_dy_deg: float, hmd_yaw_deg: float = 0.0):
    soa = make_tracker_soa(1)
    soa.flags[0] = np.uint8(F_SEND)
    soa.flags2[0] = np.uint8(F2_ALLOW_MNT | F2_ALLOW_RST)
    soa.mount_ori[0] = (1.0, 0.0, 0.0, 0.0)
    q_stand = _qrot_y(hmd_yaw_deg * DEG_TO_RAD)
    tracker_continuous_mount_njit(
        soa,
        0,
        q_stand[0],
        q_stand[1],
        q_stand[2],
        q_stand[3],
        hmd_yaw_deg * DEG_TO_RAD,
        0.0,
        stance_dy_deg * DEG_TO_RAD,
    )
    return soa


def _reset_and_measure_yaw_shift_deg(
    stance_dy_deg: float,
    tilt_deg: float,
    *,
    extra_off_deg: float = 0.0,
    drift_deg: float = 0.0,
    ref_yaw_deg: float = 25.0,
) -> tuple[float, tuple[float, float, float, float], float]:
    """Reset yaw at given arm tilt from vertical (around world X) and compare against zero-offset reset."""
    soa_off = _make_mounted_arm_soa(stance_dy_deg, hmd_yaw_deg=0.0)
    soa_zero = _make_mounted_arm_soa(0.0, hmd_yaw_deg=0.0)
    q_pose = _qmul(_qrot_y(drift_deg * DEG_TO_RAD), _qrot_x(tilt_deg * DEG_TO_RAD))
    ref_q = _qrot_y(ref_yaw_deg * DEG_TO_RAD)
    for soa in (soa_off, soa_zero):
        soa.raw_rot[0] = q_pose
    tracker_reset_yaw_njit(soa_off, 0, ref_q[0], ref_q[1], ref_q[2], ref_q[3], extra_off_deg * DEG_TO_RAD)
    tracker_reset_yaw_njit(soa_zero, 0, ref_q[0], ref_q[1], ref_q[2], ref_q[3], extra_off_deg * DEG_TO_RAD)
    # Extract exact world-Y difference between yaw_fix of soa_off and soa_zero
    q_a = tracker_get_phys_rot_s_njit(soa_off, 0)
    q_b = tracker_get_phys_rot_s_njit(soa_zero, 0)
    # Since both share identical pre-yaw rotation, q_a = Ry(delta) * q_b -> yf_a * inv(yf_b) = Ry(delta)
    yfa = tuple(float(v) for v in soa_off.yaw_fix[0])
    yfb = tuple(float(v) for v in soa_zero.yaw_fix[0])
    dy_q = _qmul(yfa, (yfb[0], -yfb[1], -yfb[2], -yfb[3]))
    dy_deg = wrap_deg(2.0 * math.atan2(dy_q[2], dy_q[0]) * RAD_TO_DEG)
    return float(dy_deg), q_a, float(soa_off.yaw_reset_offset_rad[0])


# ---------------------------------------------------------------------------
# Fix A (P0): Uprightness-weighted yaw_reset_offset_rad tests
# ---------------------------------------------------------------------------


def test_fix_a_standing_exact_parity_preserved() -> None:
    """Standing I-pose (arm_up_y >= 0.85, tilt <= 30 deg) applies 100% of yaw_reset_offset_rad bit-tight."""
    for stance_dy in (-28.75, +23.27):
        for tilt_deg in (0.0, 12.0, 25.0, 30.0):
            dy_deg, _, stored_rad = _reset_and_measure_yaw_shift_deg(stance_dy, tilt_deg, drift_deg=35.0)
            assert abs(dy_deg - stance_dy) < 1e-6, (
                f"Standing parity broken at tilt={tilt_deg}, stance_dy={stance_dy}: got {dy_deg}"
            )
            assert abs(stored_rad - stance_dy * DEG_TO_RAD) < 1e-12


def test_fix_a_horizontal_lying_and_ui_reach_zero_swing_without_mutating_offset() -> None:
    """Horizontal supine lying (arm_up_y <= 0.50) and raised UI-reach apply 0.00 deg world-Y swing
    and preserve stored yaw_reset_offset_rad for subsequent standing resets."""
    for stance_dy in (-28.75, +23.27):
        for tilt_deg in (60.01, 75.0, 82.0, 90.0):
            dy_deg, _, stored_rad = _reset_and_measure_yaw_shift_deg(stance_dy, tilt_deg, drift_deg=40.0)
            assert abs(dy_deg) < 1e-9, f"Non-zero horizontal swing at tilt={tilt_deg}: {dy_deg} deg"
            assert abs(stored_rad - stance_dy * DEG_TO_RAD) < 1e-12

    # Verify stored offset survives a lying reset and re-applies cleanly on a later standing reset
    soa = _make_mounted_arm_soa(-28.75)
    ref_q = _qrot_y(15.0 * DEG_TO_RAD)
    soa.raw_rot[0] = _qrot_x(85.0 * DEG_TO_RAD)
    tracker_reset_yaw_njit(soa, 0, ref_q[0], ref_q[1], ref_q[2], ref_q[3], 0.0)
    assert abs(float(soa.yaw_reset_offset_rad[0]) - (-28.75 * DEG_TO_RAD)) < 1e-12

    soa.raw_rot[0] = (1.0, 0.0, 0.0, 0.0)
    tracker_reset_yaw_njit(soa, 0, ref_q[0], ref_q[1], ref_q[2], ref_q[3], 0.0)
    q_stand_after = tracker_get_phys_rot_s_njit(soa, 0)
    yaw_after = wrap_deg(_quat_yaw_deg(q_stand_after) - 15.0)
    assert abs(yaw_after - (-28.75)) < 1e-5


def test_fix_a_overhead_arm_zero_inverted_offset() -> None:
    """Overhead arms (arm_up_y < 0, tilt in 120..180 deg) must stay at w_up = 0.0 (no sign-inverted pull)."""
    for stance_dy in (-28.75, +23.27):
        for tilt_deg in (120.0, 150.0, 175.0, 180.0):
            dy_deg, _, _ = _reset_and_measure_yaw_shift_deg(stance_dy, tilt_deg, drift_deg=-20.0)
            assert abs(dy_deg) < 1e-9, f"Overhead inverted swing at tilt={tilt_deg}: {dy_deg} deg"


def test_fix_a_smoothstep_intermediate_monotonic() -> None:
    """Intermediate arm_up_y in (0.50, 0.85) follows exact C^1 cubic smoothstep monotonically."""
    stance_dy = -30.0
    arm_up_samples = (0.50, 0.575, 0.65, 0.675, 0.75, 0.825, 0.85)
    prev_mag = -1.0
    for ay in arm_up_samples:
        tilt_deg = math.degrees(math.acos(ay))
        dy_deg, _, _ = _reset_and_measure_yaw_shift_deg(stance_dy, tilt_deg, drift_deg=10.0)
        u = max(0.0, min(1.0, (ay - 0.50) / 0.35))
        w_exp = u * u * (3.0 - 2.0 * u)
        exp_deg = stance_dy * w_exp
        assert abs(dy_deg - exp_deg) < 1e-3, f"Smoothstep mismatch at arm_up_y={ay}: got {dy_deg}, exp {exp_deg}"
        assert abs(dy_deg) >= prev_mag - 1e-9
        prev_mag = abs(dy_deg)


def test_fix_a_extra_yaw_offset_event_c_unaffected_while_lying() -> None:
    """Event C extra_yaw_offset_rad MUST remain 100% unattenuated even when slot is horizontal/supine."""
    soa = _make_mounted_arm_soa(0.0)
    soa.raw_rot[0] = _qrot_x(90.0 * DEG_TO_RAD)  # arm_up_y == 0.0
    ref_q = _qrot_y(0.0)
    extra_deg = 18.0
    tracker_reset_yaw_njit(soa, 0, ref_q[0], ref_q[1], ref_q[2], ref_q[3], extra_deg * DEG_TO_RAD)

    soa_zero = _make_mounted_arm_soa(0.0)
    soa_zero.raw_rot[0] = _qrot_x(90.0 * DEG_TO_RAD)
    tracker_reset_yaw_njit(soa_zero, 0, ref_q[0], ref_q[1], ref_q[2], ref_q[3], 0.0)

    yfa = tuple(float(v) for v in soa.yaw_fix[0])
    yfb = tuple(float(v) for v in soa_zero.yaw_fix[0])
    dy_q = _qmul(yfa, (yfb[0], -yfb[1], -yfb[2], -yfb[3]))
    dy_deg = wrap_deg(2.0 * math.atan2(dy_q[2], dy_q[0]) * RAD_TO_DEG)
    assert abs(dy_deg - extra_deg) < 1e-6

    # Non-finite yaw_reset_offset_rad guard
    for bad in (float("nan"), float("inf"), float("-inf")):
        soa_bad = _make_mounted_arm_soa(0.0)
        soa_bad.yaw_reset_offset_rad[0] = bad
        soa_bad.raw_rot[0] = (1.0, 0.0, 0.0, 0.0)
        tracker_reset_yaw_njit(soa_bad, 0, ref_q[0], ref_q[1], ref_q[2], ref_q[3], 0.0)
        assert np.all(np.isfinite(soa_bad.yaw_fix[0]))


# ---------------------------------------------------------------------------
# Fix B (P1): Stratified ArmCoreset + conditioning-first armsSolved gate
# ---------------------------------------------------------------------------


def _build_synth_arm_spin_capture(
    *,
    spin_turns: float = 3.5,
    max_elbow_deg: float = 110.0,
    dur_s: float = 38.0,
) -> CaptureInput:
    """Build synthetic 9T capture with stand, squat, fast multi-turn straight-arm spin, and brief curls."""
    fs = 40.0
    n = int(round(dur_s * fs))
    t_arr = np.arange(n, dtype=np.float64) / fs
    b = DEFAULT_BONES13_M.copy()
    l_hd, l_nk = float(b[0]), float(b[1])
    l_uc, l_ch, l_wa, l_hi = float(b[2]), float(b[3]), float(b[4]), float(b[5])
    l_th, l_sn, w_hi = float(b[6]), float(b[7]), float(b[8])
    sh_w, sh_d, l_ua, l_la = float(b[9]), float(b[10]), float(b[11]), float(b[12])
    h_ank = 0.04
    l_sh_r = l_sn - h_ank

    hmd_pos = np.zeros((n, 3), dtype=np.float64)
    hmd_rot = np.zeros((n, 4), dtype=np.float64)
    q_raw = np.zeros((n, 9, 4), dtype=np.float64)
    a_raw = np.zeros((n, 9, 3), dtype=np.float64)
    hl_pos = np.zeros((n, 3), dtype=np.float64)
    hl_rot = np.zeros((n, 4), dtype=np.float64)
    hr_pos = np.zeros((n, 3), dtype=np.float64)
    hr_rot = np.zeros((n, 4), dtype=np.float64)
    imu_p = np.zeros((n, 9, 3), dtype=np.float64)

    rm = [_qrot_y(deg * DEG_TO_RAD) for deg in (20.0, -45.0, 75.0, -30.0, 120.0, -100.0, 50.0, -70.0, 110.0)]

    for i in range(n):
        t = float(t_arr[i])
        body_yaw = 0.0
        cp = wp = hp = tp = sp = 0.0
        lp = rp = lra = rra = el = er = 0.0
        if 3.0 <= t <= 11.0:
            ph = abs(math.sin(math.pi * (t - 3.0) / 4.0))
            cp, wp, hp, tp, sp = -38.0 * ph, -30.0 * ph, -20.0 * ph, 50.0 * ph, -24.0 * ph
        elif 11.0 < t <= 31.0:
            # 20 s of continuous straight-arm multi-turn spinning (saturates naive world-XYZ FPS)
            u = (t - 11.0) / 20.0
            body_yaw = 360.0 * spin_turns * u
            lp = rp = 35.0 * math.sin(2.0 * math.pi * 2.0 * u)
            lra = -35.0 * abs(math.sin(math.pi * 3.0 * u))
            rra = -lra
            if max_elbow_deg <= 55.0:
                el = er = max_elbow_deg * (0.5 - 0.5 * math.cos(4.0 * math.pi * u))
        elif 31.0 < t <= 36.5:
            # Brief 5.5 s upright curls (with raised humerus) at the end
            body_yaw = 360.0 * spin_turns
            u = (t - 31.0) / 5.5
            lp = rp = 35.0 + 30.0 * math.sin(2.0 * math.pi * u)
            lra, rra = -30.0, 30.0
            el = max_elbow_deg * (0.5 - 0.5 * math.cos(2.0 * math.pi * u))
            er = max_elbow_deg * (0.5 - 0.5 * math.cos(2.0 * math.pi * u + 0.8))
        else:
            body_yaw = 360.0 * spin_turns if t > 36.5 else 0.0

        qy = _qrot_y(body_yaw * DEG_TO_RAD)
        q_hi = _qmul(qy, _qrot_x(hp * DEG_TO_RAD))
        q_wa = _qmul(qy, _qrot_x(wp * DEG_TO_RAD))
        q_ch = _qmul(qy, _qrot_x(cp * DEG_TO_RAD))
        q_th = _qmul(qy, _qrot_x(tp * DEG_TO_RAD))
        q_sh = _qmul(qy, _qrot_x(sp * DEG_TO_RAD))
        q_hd = q_ch

        s0 = qrot_s(*q_sh, 0.0, l_sh_r, 0.0)
        s1 = qrot_s(*q_th, 0.0, l_th, 0.0)
        xh = qrot_s(*q_hi, w_hi, 0.0, 0.0)
        s2 = qrot_s(*q_hi, 0.0, l_hi, 0.0)
        s3 = qrot_s(*q_wa, 0.0, l_wa, 0.0)
        s4 = qrot_s(*q_ch, 0.0, l_uc + l_ch, 0.0)
        s5 = qrot_s(*q_hd, 0.0, l_nk, 0.0)
        s6 = qrot_s(*q_hd, 0.0, 0.0, -l_hd)

        p_ra = (0.5 * xh[0], h_ank, 0.5 * xh[2])
        p_rk = (p_ra[0] + s0[0], p_ra[1] + s0[1], p_ra[2] + s0[2])
        p_rh = (p_rk[0] + s1[0], p_rk[1] + s1[1], p_rk[2] + s1[2])
        p_pel = (p_rh[0] - 0.5 * xh[0], p_rh[1] - 0.5 * xh[1], p_rh[2] - 0.5 * xh[2])
        p_lh = (p_pel[0] - 0.5 * xh[0], p_pel[1] - 0.5 * xh[1], p_pel[2] - 0.5 * xh[2])
        p_lk = (p_lh[0] - s1[0], p_lh[1] - s1[1], p_lh[2] - s1[2])
        p_wb = (p_pel[0] + s2[0], p_pel[1] + s2[1], p_pel[2] + s2[2])
        p_cb = (p_wb[0] + s3[0], p_wb[1] + s3[1], p_wb[2] + s3[2])
        pnx, pny, pnz = p_cb[0] + s4[0], p_cb[1] + s4[1], p_cb[2] + s4[2]
        hmd_pos[i] = (pnx + s5[0] + s6[0], pny + s5[1] + s6[1], pnz + s5[2] + s6[2])
        hmd_rot[i] = q_hd

        qual = _qmul(_qmul(qy, _qrot_z(lra * DEG_TO_RAD)), _qrot_x(lp * DEG_TO_RAD))
        quar = _qmul(_qmul(qy, _qrot_z(rra * DEG_TO_RAD)), _qrot_x(rp * DEG_TO_RAD))
        qlal = _qmul(qual, _qrot_x(el * DEG_TO_RAD))
        qlar = _qmul(quar, _qrot_x(er * DEG_TO_RAD))

        sol = qrot_s(*q_ch, -0.5 * sh_w, -sh_d, 0.0)
        sor = qrot_s(*q_ch, +0.5 * sh_w, -sh_d, 0.0)
        uvl = qrot_s(*qual, 0.0, -l_ua, 0.0)
        uvr = qrot_s(*quar, 0.0, -l_ua, 0.0)
        lvl = qrot_s(*qlal, 0.0, -l_la, 0.0)
        lvr = qrot_s(*qlar, 0.0, -l_la, 0.0)

        hl_pos[i] = (pnx + sol[0] + uvl[0] + lvl[0], pny + sol[1] + uvl[1] + lvl[1], pnz + sol[2] + uvl[2] + lvl[2])
        hr_pos[i] = (pnx + sor[0] + uvr[0] + lvr[0], pny + sor[1] + uvr[1] + lvr[1], pnz + sor[2] + uvr[2] + lvr[2])
        hl_rot[i] = qlal
        hr_rot[i] = qlar

        imu_p[i, 0] = (p_pel[0] + 0.5 * s2[0], p_pel[1] + 0.5 * s2[1], p_pel[2] + 0.5 * s2[2])
        imu_p[i, 1] = (p_wb[0] + 0.5 * s3[0], p_wb[1] + 0.5 * s3[1], p_wb[2] + 0.5 * s3[2])
        imu_p[i, 2] = (p_cb[0] + 0.5 * s4[0], p_cb[1] + 0.5 * s4[1], p_cb[2] + 0.5 * s4[2])
        imu_p[i, 3] = (p_lh[0] - 0.5 * s1[0], p_lh[1] - 0.5 * s1[1], p_lh[2] - 0.5 * s1[2])
        imu_p[i, 4] = (p_rk[0] + 0.5 * s1[0], p_rk[1] + 0.5 * s1[1], p_rk[2] + 0.5 * s1[2])
        imu_p[i, 5] = (p_lk[0] - 0.5 * s0[0], p_lk[1] - 0.5 * s0[1], p_lk[2] - 0.5 * s0[2])
        imu_p[i, 6] = (p_ra[0] + 0.5 * s0[0], p_ra[1] + 0.5 * s0[1], p_ra[2] + 0.5 * s0[2])
        imu_p[i, 7] = (pnx + sol[0] + 0.5 * uvl[0], pny + sol[1] + 0.5 * uvl[1], pnz + sol[2] + 0.5 * uvl[2])
        imu_p[i, 8] = (pnx + sor[0] + 0.5 * uvr[0], pny + sor[1] + 0.5 * uvr[1], pnz + sor[2] + 0.5 * uvr[2])

        for k, bq in enumerate((q_hi, q_wa, q_ch, q_th, q_th, q_sh, q_sh, qual, quar)):
            q_raw[i, k] = _qmul(bq, rm[k])

    # Second-derivative world linear acceleration
    dt = 1.0 / fs
    a_raw[1:-1] = (imu_p[2:] - 2.0 * imu_p[1:-1] + imu_p[:-2]) / (dt * dt)
    cm = np.full(n, 0x1FF, dtype=np.int32)
    return CaptureInput(
        n_frames=n,
        k_slots=9,
        t_sec=t_arr,
        hmd_pos=hmd_pos,
        hmd_rot=hmd_rot,
        conn_mask=cm,
        fresh_mask=cm,
        conn_per_slot=None,
        fresh_per_slot=None,
        q_raw=q_raw,
        a_raw=a_raw,
        has_hand_l=np.ones(n, dtype=np.bool_),
        hand_pos_l=hl_pos,
        has_hand_rot_l=np.zeros(n, dtype=np.bool_),
        hand_rot_l=hl_rot,
        hand_need_reset_l=np.zeros(n, dtype=np.bool_),
        has_hand_r=np.ones(n, dtype=np.bool_),
        hand_pos_r=hr_pos,
        has_hand_rot_r=np.zeros(n, dtype=np.bool_),
        hand_rot_r=hr_rot,
        hand_need_reset_r=np.zeros(n, dtype=np.bool_),
        slot_mapping=np.arange(9, dtype=np.int32),
        is_imu=np.ones(9, dtype=np.bool_),
        has_acceleration=np.ones(9, dtype=np.bool_),
        quat_order="wxyz",
    )


def test_fix_b_high_spin_plus_curls_passes_while_straight_and_shallow_reject() -> None:
    """Stratified ArmCoreset + conditioning-first gate passes multi-turn spin + curls,
    while straight-arm-only and shallow-bend-only (50 deg) remain cleanly rejected."""
    cfg = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=DEFAULT_BONES13_M.copy(),
        prior_status=ProportionsStatus.CALIBRATED,
        enable_o24_polarity_check=False,
        enable_role_verification=False,
        enable_drift_splines=True,
        hand_offset_y=0.0,
        hand_offset_z=0.0,
    )

    cap_good = _build_synth_arm_spin_capture(spin_turns=3.5, max_elbow_deg=110.0)
    res_good = UnifiedCalibrationSolver.solve(cap_good, cfg)
    assert res_good.solved
    assert res_good.arms_solved is True, f"High-spin + curls should pass armsSolved (rms={res_good.arm_rms_cm:.2f} cm)"

    cap_straight = _build_synth_arm_spin_capture(spin_turns=2.5, max_elbow_deg=0.0)
    res_straight = UnifiedCalibrationSolver.solve(cap_straight, cfg)
    assert res_straight.solved
    assert res_straight.arms_solved is False, "Straight-arm-only must reject armsSolved"

    cap_shallow = _build_synth_arm_spin_capture(spin_turns=1.0, max_elbow_deg=50.0)
    res_shallow = UnifiedCalibrationSolver.solve(cap_shallow, cfg)
    assert res_shallow.solved
    assert res_shallow.arms_solved is False, "Shallow-bend-only (<=50 deg) must reject armsSolved"


def _make_arm_bent_ctx(n_left: int, n_right: int, bent_left: int, bent_right: int):
    """Build a minimal MapContext with exact arm ball counts and bent-elbow (110 deg) counts."""
    active, is_imu, has_acc, quar, stand, coresets, cfg = _make_minimal_layout_inputs()
    b = DEFAULT_BONES13_M
    l_head, l_neck = float(b[0]), float(b[1])
    w_sh, d_sh, l_ua, l_la = float(b[9]), float(b[10]), float(b[11]), float(b[12])
    p_hmd0 = np.array((0.0, 1.60, 0.0), dtype=np.float64)
    p_neck = p_hmd0 + np.array((0.0, -l_neck, l_head), dtype=np.float64)

    arms: list[ArmCoresetData] = []
    specs = ((0, -1.0, SLOT_L_UA, n_left, bent_left), (1, 1.0, SLOT_R_UA, n_right, bent_right))
    for side, sign, slot, ma, nb in specs:
        if ma <= 0:
            continue
        p_sh = p_neck + np.array((0.5 * sign * w_sh, -d_sh, 0.0), dtype=np.float64)
        rt_ua = np.zeros((ma, 9), dtype=np.float64)
        p_hand = np.zeros((ma, 3), dtype=np.float64)
        pitches = np.linspace(-35.0, 35.0, ma, dtype=np.float64) * DEG_TO_RAD
        for i in range(ma):
            cp, sp = math.cos(float(pitches[i])), math.sin(float(pitches[i]))
            # Rotation about X: col0=(1,0,0), col1=(0,cp,sp), col2=(0,-sp,cp)
            rt_ua[i] = (1.0, 0.0, 0.0, 0.0, cp, -sp, 0.0, sp, cp)
            ry = np.array((0.0, cp, sp), dtype=np.float64)
            rz = np.array((0.0, -sp, cp), dtype=np.float64)
            flex = (110.0 * DEG_TO_RAD) if i < nb else 0.0
            vf = l_la * (-math.cos(flex) * ry + math.sin(flex) * rz)
            p_hand[i] = p_sh - l_ua * ry + vf
        arms.append(
            ArmCoresetData(
                side=side,
                sign=sign,
                slot=slot,
                m=ma,
                t_sec=np.linspace(0.0, 20.0, ma),
                w=np.ones(ma),
                p_hmd=np.tile(p_hmd0, (ma, 1)),
                r_hmd=np.tile(np.eye(3).ravel(), (ma, 1)),
                p_hand=p_hand,
                rt_ch=np.tile(np.eye(3).ravel(), (ma, 1)),
                rt_ua=rt_ua,
                has_rt_hip=False,
                rt_hip=None,
                has_rt_wa=False,
                rt_wa=None,
                damper_gain=np.ones(ma),
                uses_wrist_pos=False,
            )
        )
    coresets.arms = arms
    coresets.total_arm_frames = n_left + n_right
    s1_init = Stage1AzimuthResult(
        psi_body0=0.0,
        phi_init=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        dy_init=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        lower_damper_gain=np.empty(0, dtype=np.float64),
    )
    ctx = build_map_problem(
        active_slots=active,
        slot_is_imu=is_imu,
        slot_has_accel=has_acc,
        quarantined=quar,
        quarantined_mask=0,
        dur_sec=20.0,
        t_start_sec=0.0,
        t_end_sec=20.0,
        splice_break_times=np.empty(0, dtype=np.float64),
        stand=stand,
        coresets=coresets,
        s1_init=s1_init,
        config=cfg,
    )
    x_opt = np.zeros(ctx.layout.n_params, dtype=np.float64)
    x_opt[:13] = ctx.problem.priors.fixed_bones_ref
    return ctx, x_opt


def test_fix_b_req_bent_unsaturated_and_saturated_cap_parity() -> None:
    """Fix B req_bent = min(cap_bent, max(8, ceil(0.10 * total))) passes unsaturated
    total=93, bent=11 (req=10) and saturated total=320, bent=12 (cap=12) while rejecting
    bent=0 and bent=7 cleanly."""
    # Unsaturated 2-arm capture: total=93 (47 + 46) -> req_bent = min(12, max(8, 10)) = 10
    ctx_pass, x_pass = _make_arm_bent_ctx(47, 46, 6, 5)  # total=93, bent=11
    assert compute_arm_bent_elbow_ok(ctx_pass, x_pass) is True

    ctx_edge_pass, x_edge_pass = _make_arm_bent_ctx(47, 46, 5, 5)  # total=93, bent=10
    assert compute_arm_bent_elbow_ok(ctx_edge_pass, x_edge_pass) is True

    ctx_edge_fail, x_edge_fail = _make_arm_bent_ctx(47, 46, 5, 4)  # total=93, bent=9
    assert compute_arm_bent_elbow_ok(ctx_edge_fail, x_edge_fail) is False

    ctx_zero, x_zero = _make_arm_bent_ctx(47, 46, 0, 0)  # total=93, bent=0
    assert compute_arm_bent_elbow_ok(ctx_zero, x_zero) is False

    ctx_low, x_low = _make_arm_bent_ctx(47, 46, 4, 3)  # total=93, bent=7
    assert compute_arm_bent_elbow_ok(ctx_low, x_low) is False

    # Saturated 2-arm capture: total=320 (160 + 160) -> req_bent = min(12, max(8, 32)) = 12
    ctx_sat, x_sat = _make_arm_bent_ctx(160, 160, 6, 6)  # total=320, bent=12
    assert compute_arm_bent_elbow_ok(ctx_sat, x_sat) is True

    ctx_sat_low, x_sat_low = _make_arm_bent_ctx(160, 160, 6, 5)  # total=320, bent=11
    assert compute_arm_bent_elbow_ok(ctx_sat_low, x_sat_low) is False

    # Saturated 1-arm capture: total=160 (160 + 0) -> cap_bent = 8 -> req_bent = min(8, max(8, 16)) = 8
    ctx_one_pass, x_one_pass = _make_arm_bent_ctx(160, 0, 8, 0)  # total=160, bent=8
    assert compute_arm_bent_elbow_ok(ctx_one_pass, x_one_pass) is True

    ctx_one_fail, x_one_fail = _make_arm_bent_ctx(160, 0, 7, 0)  # total=160, bent=7
    assert compute_arm_bent_elbow_ok(ctx_one_fail, x_one_fail) is False


# ---------------------------------------------------------------------------
# Fix C (P2): Torso cumulative world-Y travel gated < 60 s arm end-drift
# ---------------------------------------------------------------------------


def _make_minimal_layout_inputs(ch_tilt_deg_per_ball: tuple[float, ...] | None = None):
    active = np.array(
        [SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_UA, SLOT_R_UA],
        dtype=np.int32,
    )
    slot_is_imu = np.ones(MAX_BODY_SLOTS, dtype=np.bool_)
    slot_has_accel = np.ones(MAX_BODY_SLOTS, dtype=np.bool_)
    quarantined = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    stand = Stage1AnchorResult(
        i0=0,
        t0_sec=0.0,
        y_stand_hmd=1.62,
        y_high_p95=1.62,
        r_hmd0=np.eye(3, dtype=np.float64).ravel(),
        psi_hmd0=0.0,
        r_raw0=np.tile(np.eye(3, dtype=np.float64).ravel(), (MAX_BODY_SLOTS, 1)),
    )
    m = len(ch_tilt_deg_per_ball) if ch_tilt_deg_per_ball is not None else 20
    rt_ch = np.zeros((m, 9), dtype=np.float64)
    for i in range(m):
        tilt_rad = (float(ch_tilt_deg_per_ball[i]) if ch_tilt_deg_per_ball is not None else 0.0) * DEG_TO_RAD
        c, s = math.cos(tilt_rad), math.sin(tilt_rad)
        rt_ch[i] = (1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
    arm_l = ArmCoresetData(
        side=0,
        sign=-1.0,
        slot=SLOT_L_UA,
        m=m,
        t_sec=np.linspace(0.0, 40.0, m),
        w=np.ones(m),
        p_hmd=np.zeros((m, 3)),
        r_hmd=np.tile(np.eye(3).ravel(), (m, 1)),
        p_hand=np.zeros((m, 3)),
        rt_ch=rt_ch,
        rt_ua=np.tile(np.eye(3).ravel(), (m, 1)),
        has_rt_hip=False,
        rt_hip=None,
        has_rt_wa=False,
        rt_wa=None,
        damper_gain=np.ones(m),
        uses_wrist_pos=False,
    )
    coresets = Stage2CoresetResult(
        m_head=0,
        head_t=np.empty(0),
        head_w=np.empty(0),
        p_hmd_head=np.zeros((0, 3)),
        r_hmd_head=np.zeros((0, 9)),
        head_ep=np.empty(0, dtype=np.int32),
        m_lower=0,
        lower_idx=np.empty(0, dtype=np.int32),
        lower_t=np.empty(0),
        lower_w=np.empty(0),
        lower_sp_l=np.empty(0),
        lower_sp_r=np.empty(0),
        foot_q_l=np.empty(0),
        foot_q_r=np.empty(0),
        p_hmd_lower=np.zeros((0, 3)),
        r_hmd_lower=np.zeros((0, 9)),
        v_hmd_lower_xz=np.empty(0),
        v_hmd_lower_y=np.empty(0),
        rt_lower=np.zeros((MAX_BODY_SLOTS, 0, 9)),
        w_lower=np.zeros((MAX_BODY_SLOTS, 0, 3)),
        has_rt_lower=np.zeros(MAX_BODY_SLOTS, dtype=np.bool_),
        has_w_lower=np.zeros(MAX_BODY_SLOTS, dtype=np.bool_),
        has_opt_pos_lower=np.zeros(MAX_BODY_SLOTS, dtype=np.bool_),
        opt_pos_lower=np.zeros((MAX_BODY_SLOTS, 0, 3)),
        m_svf=0,
        svf_t=np.empty(0),
        svf_w=np.empty(0),
        svf_is_walk=np.empty(0, dtype=np.bool_),
        a_hmd_svf=np.zeros((0, 3)),
        k_hmd_svf=np.zeros((0, 9)),
        a_svf=np.zeros((MAX_BODY_SLOTS, 0, 3)),
        kt_svf=np.zeros((MAX_BODY_SLOTS, 0, 9)),
        has_a_svf=np.zeros(MAX_BODY_SLOTS, dtype=np.bool_),
        has_kt_svf=np.zeros(MAX_BODY_SLOTS, dtype=np.bool_),
        arms=[arm_l],
        peak_tilt_deg=np.zeros(MAX_BODY_SLOTS),
        planarity=np.zeros(MAX_BODY_SLOTS),
        walk_fwd_samples=0,
        squat_bend_frames=0,
        head_turn_frames=0,
        total_arm_frames=m,
        tilt_sign_cancelled=False,
    )
    cfg = SolveConfig(fixed_bone_lengths=True, initial_bone_lengths_m=DEFAULT_BONES13_M.copy())
    return active, slot_is_imu, slot_has_accel, quarantined, stand, coresets, cfg


def test_fix_c_short_capture_calm_locked_vs_high_spin_unlocked() -> None:
    """< 60 s Auto-Mount stays drift-locked below SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG and
    unlocks regularized arm drift at/above it in both build_state_layout and clampEndDriftRad."""
    assert SHORT_CAPTURE_ARM_DRIFT_MIN_SEC == 60.0
    assert SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG == 720.0
    active, is_imu, has_acc, quar, stand, coresets, cfg = _make_minimal_layout_inputs()
    empty_breaks = np.empty(0, dtype=np.float64)

    # Calm < 60 s (e.g. 42 s, 350 deg and 540 deg travel): arms suppressed
    for trav in (0.0, 350.0, 540.0, 719.9, float("nan")):
        lay = build_state_layout(
            active, is_imu, has_acc, quar, 42.0, 0.0, 42.0, empty_breaks, stand, coresets, cfg,
            torso_yaw_travel_deg=trav,
        )
        i_l = int(lay.slot_pos[SLOT_L_UA])
        i_r = int(lay.slot_pos[SLOT_R_UA])
        assert int(lay.drift_slot_index[i_l]) == -1
        assert int(lay.drift_slot_index[i_r]) == -1
        assert ContinuousMountingCalibrator.clampEndDriftRad(10.0 * DEG_TO_RAD, SLOT_L_UA, 42.0, False, trav) == 0.0
        assert ContinuousMountingCalibrator.clampEndDriftRad(-10.0 * DEG_TO_RAD, SLOT_R_UA, 42.0, False, trav) == 0.0

    # High-spin < 60 s (e.g. 42 s, 850 deg and 1268 deg travel): arms unlocked & bounded by max_physical_drift_rad
    lim_42 = max_physical_drift_rad(42.0, is_arm=True)
    for trav in (720.0, 850.0, 1268.0):
        lay = build_state_layout(
            active, is_imu, has_acc, quar, 42.0, 0.0, 42.0, empty_breaks, stand, coresets, cfg,
            torso_yaw_travel_deg=trav,
        )
        i_l = int(lay.slot_pos[SLOT_L_UA])
        i_r = int(lay.slot_pos[SLOT_R_UA])
        assert int(lay.drift_slot_index[i_l]) >= 0
        assert int(lay.drift_slot_index[i_r]) >= 0
        d8 = 8.0 * DEG_TO_RAD
        assert abs(ContinuousMountingCalibrator.clampEndDriftRad(d8, SLOT_L_UA, 42.0, False, trav) - d8) < 1e-12
        assert abs(ContinuousMountingCalibrator.clampEndDriftRad(40.0 * DEG_TO_RAD, SLOT_R_UA, 42.0, False, trav) - lim_42) < 1e-12


def test_fix_d2a_auto_mount_ksta_parity_and_deep_squat_r4_weighting() -> None:
    """Fix D2a: Auto-Mount fixes k_sta=1.0 (idx_arm_ksta==-1), Proportions retains free k_sta (>=0),
    and deep-squat R4 weighting follows exact smoothstep across chest tilts 0/20/30/45/60/75 deg."""
    tilts = (0.0, 20.0, 30.0, 45.0, 60.0, 75.0)
    _, is_imu, has_acc, quar, stand, coresets, _ = _make_minimal_layout_inputs(tilts)
    active = np.array([SLOT_HIP, SLOT_CHEST, SLOT_L_UA], dtype=np.int32)
    empty_breaks = np.empty(0, dtype=np.float64)

    cfg_mount = SolveConfig(fixed_bone_lengths=True, initial_bone_lengths_m=DEFAULT_BONES13_M.copy())
    cfg_prop = SolveConfig(fixed_bone_lengths=False, initial_bone_lengths_m=DEFAULT_BONES13_M.copy())

    lay_mount = build_state_layout(
        active, is_imu, has_acc, quar, 40.0, 0.0, 40.0, empty_breaks, stand, coresets, cfg_mount,
    )
    lay_prop = build_state_layout(
        active, is_imu, has_acc, quar, 40.0, 0.0, 40.0, empty_breaks, stand, coresets, cfg_prop,
    )
    assert lay_mount.idx_arm_ksta == -1, "Auto-Mount must fix k_sta = 1.0 (idx_arm_ksta = -1)"
    assert lay_prop.idx_arm_ksta >= 0, "Proportions must retain free k_sta parameter"

    s1_init = Stage1AzimuthResult(
        psi_body0=0.0,
        phi_init=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        dy_init=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        lower_damper_gain=np.empty(0, dtype=np.float64),
    )
    ctx = build_map_problem(
        active_slots=active,
        slot_is_imu=is_imu,
        slot_has_accel=has_acc,
        quarantined=quar,
        quarantined_mask=0,
        dur_sec=40.0,
        t_start_sec=0.0,
        t_end_sec=40.0,
        splice_break_times=empty_breaks,
        stand=stand,
        coresets=coresets,
        s1_init=s1_init,
        config=cfg_mount,
    )
    sw = ctx.sqrt_w_arms[0]
    assert abs(float(sw[0]) - 1.0) < 1e-12  # 0 deg
    assert abs(float(sw[1]) - 1.0) < 1e-12  # 20 deg
    assert abs(float(sw[2]) - 1.0) < 1e-12  # 30 deg
    assert abs(float(sw[3]) - math.sqrt(0.60)) < 1e-9  # 45 deg -> u=0.5 -> s=0.5 -> w_sq=0.60
    assert abs(float(sw[4]) - math.sqrt(0.20)) < 1e-12  # 60 deg -> w_sq=0.20
    assert abs(float(sw[5]) - math.sqrt(0.20)) < 1e-12  # 75 deg -> w_sq=0.20
