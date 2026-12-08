"""Tier 1 regression tests for Track 2 continuous chest observability and Cat-A pause/lifecycle invariants.

Invariants tested:
  1. Cat-A Pause & Lifecycle:
     - BgRef >30 s RFLAG_PAUSE splits segments and decays both g_run and g_exit
       by exp(-gap / STRAP_PRIOR_TAU_S), while <=30 s pauses do not split.
     - ahr_on_unpause_tracking_njit preserves AHR_U_LAST_HMD_OFF_HEAD=1 across
       unpause until >=25 fresh 5 Hz frames confirm the HMD is back on head.
     - LiveSwapMonitor pause/unpause hooks, live_swap_flush_ring_njit, and the
       >5.0 s ingest gap guard flush ring history without wiping dismiss/alert state.
     - ahr_ingest_pre_seated_njit preserves has_waist during PAUSED_POSTURE when
       HIP drops out while WAIST remains online with distinct applied yaw.
  2. Pillar 1 (BgRef continuous O(rho^3) rotational-leverage + translational-SNR + CoM):
     - _extract_chest_obs_njit + _solve_spatial_fg_seg have zero binary cliff in
       wch across rho, preserve walking (ich_equiv >> 5.0, GB_OBSLOC[2]=1),
       attenuate stationary glances / rotational sway (ich_equiv < 5.0,
       GB_OBSLOC[2]=0, >30x weight drop), maintain drift-aware gaze invariance,
       block CoM solo-drive for rho >= 0.18 with 1/(1+(rho/0.15)^2) attenuation,
       and keep BackgroundReferenceEstimator.allocatedArenaBytes() == 6_800_277
       <= MAX_ARENA_BYTES (0 B Arena growth).
  3. Pillar 2 (Unified max(bg_me, ot_me) strap precision + warmup decoupling + TinyOri CHEST hold):
     - _step_bg_solve_njit admits body/leg nodes when ot_me >= 12.0 even if
       bg_me == 0.0, rejects when ot_me == 0.0 (e.g. EB_SLIP), and preserves
       synchronized shin parent-child gating (E2&E4, E3&E5).
     - ahr_step_bg_fusion_njit activates bok when LAST_SVF_BAND_OK == 0 while
       still blocking on LAST_HMD_OFF_HEAD, PAUSED_POSTURE, or sideways gaze.
     - _compute_ori_fallback_safe(k=2, room_uncorr=True, base_room=0.0) returns
       hold_yaw while keeping corroborated and non-chest relative behavior intact.
  4. Pillar 3 (Symmetric tau=1.5 s uprightness EMA replacing 30 s boxcar):
     - _upright_ema_ring25_njit crosses 0.45 in <=1.2 s (sit->stand) and <=1.3 s
       (stand->sit), rejects <0.4 s chair fidgets (<0.45), and _push_25hz_frame_njit
       clears RECENT_POSTURE_HOLD and COUP_PAUSED_POSTURE promptly on stand-up.
  5. Pillar 4 (Single continuous confidence-and-innovation-scaled slew rate):
     - BgRef slew stays <=0.50 deg/s for small error, wide sigma, obs != 2, or
       sideways gaze, and ramps monotonically up to 1.75 deg/s for confident
       large innovations without any event-calendar timer.
     - MHE slew stays 0.50 deg/s on small/low-info steps and ramps smoothly up
       to 1.50 deg/s only on high-ni/tni, large, non-gaze corroborated errors.

Tier: Tier 1 (pure data/logic, parallel-safe, zero shared mutable state).
Headroom budget: 1 core (`OMP/OPENBLAS/MKL/NUMBA/TORCH_NUM_THREADS=1`), < 0.5 GB RAM.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from shark_py.io import slimebin_feeder as sf_m
from shark_py.shark import auto_heading_recovery as ahr_m
from shark_py.shark import bg_reference_estimator as bg_m
from shark_py.shark import ik_heading_manager as ikm_m
from shark_py.shark import live_swap_monitor as lsm_m
from shark_py.shark import otpe as otpe_m
from shark_py.shark import posture_and_standing as ps_m
from shark_py.shark import replay_loop_kernel as rlk_m
from shark_py.shark import seam_abi as abi_m
from shark_py.shark import seated_lying_drift as sd_m
from shark_py.slimevr.math_quat import DEG_TO_RAD, RAD_TO_DEG


# ---------------------------------------------------------------------------
# Shared pure helpers (local per test, zero shared mutable state)
# ---------------------------------------------------------------------------

def _quat_y_wxyz(angle_rad: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * angle_rad), 0.0, math.sin(0.5 * angle_rad), 0.0)


def _fill_ring25_motion(
    ahr: ahr_m.AhrState,
    n_frames: int,
    acc_x: float,
    *,
    acc_z: float = 0.0,
    upright: bool = True,
) -> None:
    """Populate n_frames recent entries in ahr.ring_af / ahr.ring_up."""
    cap = ahr_m.RING_25HZ_CAP
    w = int(ahr.i64[ahr_m.AHR_I_RING25_W])
    n = int(ahr.i64[ahr_m.AHR_I_RING25_N])
    for _ in range(n_frames):
        slot = w % cap
        ahr.ring_af[slot, :] = 0.0
        ahr.ring_af[slot, 6] = acc_x
        ahr.ring_af[slot, 8] = acc_z
        ahr.ring_up[slot] = upright
        w += 1
        n = min(cap, n + 1)
    ahr.i64[ahr_m.AHR_I_RING25_W] = w
    ahr.i64[ahr_m.AHR_I_RING25_N] = n


def _make_ready_ahr_state() -> ahr_m.AhrState:
    ahr = ahr_m.make_ahr_state()
    ahr.u8[ahr_m.AHR_U_ENABLED] = 1
    ahr.u8[ahr_m.AHR_U_HAS_NET] = 1
    ahr.u8[ahr_m.AHR_U_HAS_WAIST] = 1
    ahr.u8[ahr_m.AHR_U_HAS_LEFT_ARM] = 1
    ahr.u8[ahr_m.AHR_U_HAS_RIGHT_ARM] = 1
    ahr.u8[ahr_m.AHR_U_LIVE_UPRIGHT_NOW] = 1
    ahr.u8[ahr_m.AHR_U_LAST_HMD_OFF_HEAD] = 0
    ahr.u8[ahr_m.AHR_U_PAUSED_TRACK] = 0
    ahr.u8[ahr_m.AHR_U_PAUSED_CALIB] = 0
    ahr.u8[ahr_m.AHR_U_WAS_SEATED] = 0
    ahr.u8[ahr_m.AHR_U_HMD_STABILIZING] = 0
    ahr.u8[ahr_m.AHR_U_RECENT_POSTURE_HOLD] = 0
    ahr.u8[ahr_m.AHR_U_COUP_PAUSED_POSTURE] = 0
    ahr.f64[ahr_m.AHR_F_BODY_NON_UP_S] = 0.0
    ahr.f64[ahr_m.AHR_F_LAST_UP_FRAC] = 1.0
    ahr.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 0.0
    ahr.f64[ahr_m.AHR_F_LAST_CH_RAW_YAW] = 0.0
    ahr.i64[ahr_m.AHR_I_CURRENT_RC] = 1
    return ahr


def _make_bgref_pause_window(gap_s: float, stride_s: float, stamp_pause: bool, seed_prior_diag: float = 0.0) -> bg_m.BgRefState:
    """Build a synthetic 2-part 50 Hz BgRef snapshot (excited seg0 + gap + quiet seg1)."""
    bg = bg_m.make_bgref_state()
    bg.solve_u8[bg_m.BG_SU_WARM_START] = 1
    bg.solve_u8[bg_m.BG_SU_USE_CAL_DEBIAS] = 0
    bg.solve_u8[bg_m.BG_SU_RUN_MOUNTING] = 0
    bg.solve_f64[bg_m.BG_SF_LAG_S] = 15.0
    bg.solve_f64[bg_m.BG_SF_SOLVE_STRIDE_S] = float(stride_s)
    bg.solve_f64[bg_m.BG_SF_LAST_EXITED_T_SEC] = -1e9
    bg.solve_f64[bg_m.BG_SF_CAUSAL_STAND_Y] = 1.60
    bg.solve_i64[bg_m.BG_SI_CAUSAL_STAND_COUNT] = 10

    if seed_prior_diag > 0.0:
        bg.arena_strap_f64[3, :] = 0.0
        for e in range(bg_m.NUM_EDGES_TOTAL):
            if e in (6, 7):
                continue
            go = e * 36
            for d in range(6):
                bg.arena_strap_f64[3, go + d * 7] = seed_prior_diag
            ro = 324 + e * 6
            bg.arena_strap_f64[3, ro : ro + 6] = 0.0
        bg.solve_u8[bg_m.BG_SU_STRAP_PRIOR_HAS_DATA] = 1

    # Segment 0: 8 s at 50 Hz (400 samples) starting at t = 500.0 s with rich 3D motion
    # Segment 1: 6 s at 50 Hz (300 samples) starting at t = 507.98 + gap_s, completely quiet
    n0 = 400
    n1 = 300
    n_win = n0 + n1
    dt = 0.02
    t_seg0_start = 500.0
    t_seg0_end = t_seg0_start + (n0 - 1) * dt
    t_seg1_start = t_seg0_end + gap_s

    base_flags = 0x7F | bg_m.RFLAG_NAT_OK | bg_m.RFLAG_HAS_L_ARM | bg_m.RFLAG_HAS_R_ARM
    # Small upright 3D oscillations in seg0 so body/leg K_frob & SVF4 are non-trivial
    for i in range(n_win):
        if i < n0:
            t_i = t_seg0_start + i * dt
            fl = base_flags
            # Multi-axis gentle tilt + linear accel so every body/leg edge accumulates Gram
            ax = 1.4 * math.sin(2.0 * math.pi * 1.1 * (t_i - t_seg0_start))
            az = 1.2 * math.cos(2.0 * math.pi * 1.4 * (t_i - t_seg0_start))
            ay = 0.25 * math.sin(2.0 * math.pi * 1.8 * (t_i - t_seg0_start))
            bg.snap_hp[i * 3 + 0] = np.float32(0.08 * math.sin(2.0 * math.pi * 1.1 * (t_i - t_seg0_start)))
            bg.snap_hp[i * 3 + 1] = np.float32(1.60)
            bg.snap_hp[i * 3 + 2] = np.float32(0.07 * math.cos(2.0 * math.pi * 1.4 * (t_i - t_seg0_start)))
            bg.snap_hq[i * 3 + 0] = np.float32(0.0)
            bg.snap_hq[i * 3 + 1] = np.float32(0.0)
            bg.snap_hq[i * 3 + 2] = np.float32(0.0)
            for k in range(9):
                phase = 0.35 * k
                ang_x = 0.14 * math.sin(2.0 * math.pi * (0.9 + 0.13 * k) * (t_i - t_seg0_start) + phase)
                ang_z = 0.12 * math.cos(2.0 * math.pi * (1.2 + 0.11 * k) * (t_i - t_seg0_start) + phase)
                ang_y = 0.18 * math.sin(2.0 * math.pi * (0.7 + 0.09 * k) * (t_i - t_seg0_start) + phase)
                # Store small-angle unit-vector q3 = (qx, qy, qz) with qw >= 0
                qx = 0.5 * ang_x
                qy = 0.5 * ang_y
                qz = 0.5 * ang_z
                bg.snap_q3[i * 27 + k * 3 + 0] = np.float32(qx)
                bg.snap_q3[i * 27 + k * 3 + 1] = np.float32(qy)
                bg.snap_q3[i * 27 + k * 3 + 2] = np.float32(qz)
                bg.snap_acc[i * 27 + k * 3 + 0] = np.float32(ax)
                bg.snap_acc[i * 27 + k * 3 + 1] = np.float32(ay)
                bg.snap_acc[i * 27 + k * 3 + 2] = np.float32(az)
        else:
            t_i = t_seg1_start + (i - n0) * dt
            fl = base_flags | (bg_m.RFLAG_PAUSE if (i == n0 and stamp_pause) else 0)
            bg.snap_hp[i * 3 + 0] = np.float32(0.0)
            bg.snap_hp[i * 3 + 1] = np.float32(1.60)
            bg.snap_hp[i * 3 + 2] = np.float32(0.0)
            bg.snap_hq[i * 3 + 0] = np.float32(0.0)
            bg.snap_hq[i * 3 + 1] = np.float32(0.0)
            bg.snap_hq[i * 3 + 2] = np.float32(0.0)
            bg.snap_q3[i * 27 : (i + 1) * 27] = np.float32(0.0)
            bg.snap_acc[i * 27 : (i + 1) * 27] = np.float32(0.0)
        bg.snap_t[i] = t_i
        bg.snap_rc[i] = np.int32(1)
        bg.snap_flags[i] = np.int32(fl)

    bg.solve_i64[bg_m.BG_SI_START_SEQ] = 0
    bg.solve_i64[bg_m.BG_SI_END_SEQ] = n_win
    bg.solve_i64[bg_m.BG_SI_VALID_FLOOR_SEQ] = 0
    bg.solve_i64[bg_m.BG_SI_N_WIN] = n_win
    bg.solve_u8[bg_m.BG_SU_SNAP_READY] = 1
    return bg


def _eval_chest_window_direct(
    *,
    v_neck: float,
    w_hmd_deg_s: float,
    w_ch_deg_s: float,
    true_drift_deg: float = 0.0,
    raw_gaze_deg: float = 0.0,
    svf_amp: float = 1.2,
    com_amp: float = 0.0,
    com_drift_deg: float = 0.0,
) -> tuple[float, float, float, int]:
    """Run real _extract_chest_obs_njit + _solve_spatial_fg_seg on synthetic 25 Hz signals."""
    n_seg = 400  # 8.0 s at 50 Hz
    n_c = n_seg >> 1  # 200 samples at 25 Hz
    ring_t = np.zeros(bg_m.RING_CAP, dtype=np.float64)
    for i in range(n_seg):
        ring_t[i] = i * 0.02
    seg_flags = np.full(n_seg, bg_m.SFLAG_UPRIGHT_ACT, dtype=np.uint8)

    trk_a = np.zeros(n_c * 12, dtype=np.float32)
    trk_b = np.zeros(90_000, dtype=np.float32)
    hmd_ahf = np.zeros(n_c * 3, dtype=np.float32)

    th = true_drift_deg * DEG_TO_RAD
    ct, st = math.cos(th), math.sin(th)
    th_c = com_drift_deg * DEG_TO_RAD
    ctc, stc = math.cos(th_c), math.sin(th_c)
    gaze_rad = bg_m.wrap_rad(raw_gaze_deg * DEG_TO_RAD)

    for j in range(n_c):
        t = j * 0.04
        # SVF4 horizontal accel: hmd_ahf = R_y(th) * a_chest
        ax = svf_amp * math.cos(2.0 * math.pi * 1.15 * t)
        az = svf_amp * math.sin(2.0 * math.pi * 1.65 * t)
        hmd_ahf[j * 3 + 0] = np.float32(ax)
        hmd_ahf[j * 3 + 2] = np.float32(az)
        # Rotate by -th so Huber alignment recovers +th
        trk_a[j * 12 + 0] = np.float32(ct * ax - st * az)
        trk_a[j * 12 + 2] = np.float32(st * ax + ct * az)

        # CoM band accel
        cx = com_amp * math.cos(2.0 * math.pi * 0.55 * t)
        cz = com_amp * math.sin(2.0 * math.pi * 0.72 * t)
        trk_b[j * 3 + 0] = np.float32(cx)
        trk_b[j * 3 + 2] = np.float32(cz)
        trk_b[bg_m.COM_ACH_OFF + j * 3 + 0] = np.float32(ctc * cx - stc * cz)
        trk_b[bg_m.COM_ACH_OFF + j * 3 + 2] = np.float32(stc * cx + ctc * cz)

        trk_b[bg_m.COM_VNECK_OFF + j] = np.float32(v_neck)
        trk_b[bg_m.COM_WHMD_OFF + j] = np.float32(w_hmd_deg_s)
        trk_b[bg_m.COM_WCH_OFF + j] = np.float32(w_ch_deg_s)
        trk_b[bg_m.COM_GAZE_OFF + j] = np.float32(gaze_rad)

    grid_tg = np.array([4.0], dtype=np.float64)
    grid_obs = np.zeros(bg_m.GRID_OBS_STRIDE, dtype=np.float64)
    grid_locw = np.zeros(bg_m.GRID_LOCW_STRIDE, dtype=np.float64)
    grid_v64 = np.zeros(bg_m.GRID_VEC64_STRIDE, dtype=np.float64)
    grid_b = np.zeros(bg_m.GRID_BYTE_STRIDE, dtype=np.uint8)
    grid_b[bg_m.GB_HIP_OK] = 1
    u_ch3 = np.zeros(3, dtype=np.float64)

    bg_m._extract_chest_obs_njit(
        ring_t, seg_flags, trk_a, trk_b, hmd_ahf,
        grid_tg, grid_obs, grid_b, u_ch3,
        0, 0, n_c, 0, 1, True,
    )
    bg_m._solve_spatial_fg_seg(
        grid_obs, grid_locw, grid_v64, grid_b,
        0, 1, False, False, True, False, False,
    )
    ich_equiv = float(grid_obs[bg_m.GOBS_INFCH])
    dch_rad = float(grid_obs[bg_m.GOBS_DCH])
    wch = float(grid_locw[0])
    obs_ch = int(grid_b[bg_m.GB_OBSLOC + 2])
    return ich_equiv, wch, dch_rad, obs_ch


# ---------------------------------------------------------------------------
# Cat-A: Pause & Lifecycle
# ---------------------------------------------------------------------------

def test_bgref_long_pause_splits_segment_and_decays_grams() -> None:
    """A >30 s RFLAG_PAUSE splits segments, decays g_run, avoids g_exit double-decay when seg_t0 >= t_next, and decays g_exit when seg_t0 < t_next."""
    # Regime 1 (seg_t0[1] >= t_next):
    # Case 1: gap = 274 s (>30 s) with RFLAG_PAUSE, stride = 15 s -> t_next = 502.96 s < seg_t0[1] = 781.98 s
    # Case 2: gap = 100 s (>30 s) with RFLAG_PAUSE, stride = 189 s -> identical t_next = 502.96 s < seg_t0[1] = 607.98 s
    # Because seg0 is identical and seg1 is completely quiet (0 new Gram):
    # - g_run (row 1) differs by exact exp(-(274 - 100) / STRAP_PRIOR_TAU_S)
    # - g_exit (row 2) is strictly BEFORE t_next and must NOT be decayed by the post-t_next pause (no double-decay!),
    #   and its exit quality stats must be preserved so clean pre-pause g_exit commits to g_prior (row 3).
    bg_long = _make_bgref_pause_window(gap_s=274.0, stride_s=15.0, stamp_pause=True, seed_prior_diag=50.0)
    bg_mid = _make_bgref_pause_window(gap_s=100.0, stride_s=189.0, stamp_pause=True, seed_prior_diag=50.0)
    bg_short = _make_bgref_pause_window(gap_s=20.0, stride_s=15.0, stamp_pause=True, seed_prior_diag=50.0)
    bg_nopause = _make_bgref_pause_window(gap_s=274.0, stride_s=15.0, stamp_pause=False, seed_prior_diag=50.0)

    assert bg_m.bgref_solve_window_njit(bg_long) is True
    assert bg_m.bgref_solve_window_njit(bg_mid) is True
    assert bg_m.bgref_solve_window_njit(bg_short) is True
    assert bg_m.bgref_solve_window_njit(bg_nopause) is True

    # Segment split assertions
    assert int(bg_long.solve_i64[bg_m.BG_SI_DIAG_SEGS]) == 2
    assert int(bg_mid.solve_i64[bg_m.BG_SI_DIAG_SEGS]) == 2
    assert int(bg_short.solve_i64[bg_m.BG_SI_DIAG_SEGS]) == 1
    assert int(bg_nopause.solve_i64[bg_m.BG_SI_DIAG_SEGS]) == 1

    expected_ratio = math.exp(-(274.0 - 100.0) / bg_m.STRAP_PRIOR_TAU_S)

    # Verify g_run (row 1) decay on all active body/leg edges (0..5, 8)
    checked_run = 0
    for e in (0, 1, 2, 3, 4, 5, 8):
        g_long = bg_long.arena_strap_f64[1, e * 36 : e * 36 + 36]
        g_mid = bg_mid.arena_strap_f64[1, e * 36 : e * 36 + 36]
        diag_mid = float(g_mid[0])
        assert diag_mid > 10.0, f"edge {e} g_run should be non-trivial"
        np.testing.assert_allclose(g_long, g_mid * expected_ratio, rtol=1e-10, atol=1e-10)
        checked_run += 1
    assert checked_run == 7

    # Verify g_exit (row 2) is IDENTICAL (zero double-decay when seg_t0[1] >= t_next)
    # and clean pre-pause g_exit commits into g_prior (row 3) via preserved exit quality stats
    checked_exit = 0
    committed_prior = 0
    for e in (0, 1, 2, 3, 4, 5, 8):
        ex_long = bg_long.arena_strap_f64[2, e * 36 : e * 36 + 36]
        ex_mid = bg_mid.arena_strap_f64[2, e * 36 : e * 36 + 36]
        if float(np.max(np.abs(ex_mid))) > 1e-6:
            np.testing.assert_allclose(ex_long, ex_mid, rtol=1e-10, atol=1e-10)
            checked_exit += 1
            if bool(bg_long.arena_work_bool[bg_m.WKB_WIN_EDGE_EXIT_OK + e]):
                pr_diag = float(bg_long.arena_strap_f64[3, e * 36])
                assert pr_diag >= 50.0 + float(ex_long[0]) - 1e-6
                committed_prior += 1
    assert checked_exit >= 1, "At least one body/leg edge must populate g_exit from seg0 exit slice"
    assert committed_prior >= 1, "Pre-pause exit quality stats must be preserved so clean g_exit commits to g_prior"

    # Regime 2 (seg_t0[1] < t_next): pause inside the exiting slice MUST decay g_exit by exp(-gap / TAU)
    bg_in_ex_40 = _make_bgref_pause_window(gap_s=40.0, stride_s=300.0, stamp_pause=True, seed_prior_diag=50.0)
    bg_in_ex_80 = _make_bgref_pause_window(gap_s=80.0, stride_s=300.0, stamp_pause=True, seed_prior_diag=50.0)
    assert bg_m.bgref_solve_window_njit(bg_in_ex_40) is True
    assert bg_m.bgref_solve_window_njit(bg_in_ex_80) is True
    assert int(bg_in_ex_40.solve_i64[bg_m.BG_SI_DIAG_SEGS]) == 2
    assert int(bg_in_ex_80.solve_i64[bg_m.BG_SI_DIAG_SEGS]) == 2
    in_ex_ratio = math.exp(-(80.0 - 40.0) / bg_m.STRAP_PRIOR_TAU_S)
    checked_in_ex = 0
    for e in (0, 1, 2, 3, 4, 5, 8):
        ex_40 = bg_in_ex_40.arena_strap_f64[2, e * 36 : e * 36 + 36]
        ex_80 = bg_in_ex_80.arena_strap_f64[2, e * 36 : e * 36 + 36]
        if float(np.max(np.abs(ex_40))) > 1e-6:
            np.testing.assert_allclose(ex_80, ex_40 * in_ex_ratio, rtol=1e-10, atol=1e-10)
            checked_in_ex += 1
    assert checked_in_ex >= 1

    # Also verify exact single-run decay vs unsplit prior when seg0 is pure quiet (zero new Gram)
    bg_quiet_split = _make_bgref_pause_window(gap_s=180.0, stride_s=15.0, stamp_pause=True, seed_prior_diag=80.0)
    bg_quiet_split.snap_acc[:] = np.float32(0.0)
    bg_quiet_split.snap_q3[:] = np.float32(0.0)
    bg_quiet_split.snap_hp[0::3] = np.float32(0.0)
    bg_quiet_split.snap_hp[1::3] = np.float32(1.60)
    bg_quiet_split.snap_hp[2::3] = np.float32(0.0)
    assert bg_m.bgref_solve_window_njit(bg_quiet_split) is True
    assert int(bg_quiet_split.solve_i64[bg_m.BG_SI_DIAG_SEGS]) == 2
    expected_diag = 80.0 * math.exp(-180.0 / bg_m.STRAP_PRIOR_TAU_S)
    for e in (0, 1, 2, 3, 4, 5, 8):
        assert bg_quiet_split.arena_strap_f64[1, e * 36] == pytest.approx(expected_diag, rel=1e-10)


def test_ahr_unpause_preserves_last_hmd_off_head() -> None:
    """ahr_on_unpause_tracking_njit keeps LAST_HMD_OFF_HEAD=1 until fresh 5 Hz frames confirm on-head."""
    ahr = _make_ready_ahr_state()
    ahr.u8[ahr_m.AHR_U_PAUSED_TRACK] = 1
    ahr.u8[ahr_m.AHR_U_LAST_HMD_OFF_HEAD] = 1

    ahr_m.ahr_on_unpause_tracking_njit(ahr)
    assert int(ahr.u8[ahr_m.AHR_U_PAUSED_TRACK]) == 0
    assert int(ahr.u8[ahr_m.AHR_U_LAST_HMD_OFF_HEAD]) == 1

    # Feed 24 fresh on-head 5 Hz frames -> still < 25, so LAST_HMD_OFF_HEAD stays preserved at 1
    for i in range(24):
        yaw = 0.04 * i
        q_hmd = _quat_y_wxyz(yaw)
        ahr.nat_pq[0, 0] = 0.02 * i
        ahr.nat_pq[0, 1] = 1.60
        ahr.nat_pq[0, 2] = 0.0
        ahr.nat_pq[0, 3], ahr.nat_pq[0, 4], ahr.nat_pq[0, 5], ahr.nat_pq[0, 6] = q_hmd
        ahr.phys_q9[:, 0] = 1.0
        ahr.phys_q9[:, 1:] = 0.0
        ahr_m._push_5hz_commit_njit(ahr, i)
        assert int(ahr.u8[ahr_m.AHR_U_LAST_HMD_OFF_HEAD]) == 1

    # 25th fresh on-head 5 Hz frame (hd > 0.03 m, hr > 2 deg) confirms HMD on head -> clears to 0
    yaw = 0.04 * 24
    q_hmd = _quat_y_wxyz(yaw)
    ahr.nat_pq[0, 0] = 0.02 * 24
    ahr.nat_pq[0, 1] = 1.60
    ahr.nat_pq[0, 2] = 0.0
    ahr.nat_pq[0, 3], ahr.nat_pq[0, 4], ahr.nat_pq[0, 5], ahr.nat_pq[0, 6] = q_hmd
    ahr_m._push_5hz_commit_njit(ahr, 24)
    assert int(ahr.u8[ahr_m.AHR_U_LAST_HMD_OFF_HEAD]) == 0

    # Conversely, if HMD stays desk-stationary while body rotates >12 deg across 25 frames, stays 1
    ahr2 = _make_ready_ahr_state()
    ahr2.u8[ahr_m.AHR_U_PAUSED_TRACK] = 1
    ahr2.u8[ahr_m.AHR_U_LAST_HMD_OFF_HEAD] = 1
    ahr_m.ahr_on_unpause_tracking_njit(ahr2)
    for i in range(25):
        ahr2.nat_pq[0, 0:3] = (0.0, 0.80, 0.0)
        ahr2.nat_pq[0, 3:7] = (1.0, 0.0, 0.0, 0.0)
        ahr2.phys_q9[:, 0] = 1.0
        ahr2.phys_q9[:, 1:] = 0.0
        qb = _quat_y_wxyz(0.02 * i)  # reaches ~27.5 deg > 12 deg on chest
        ahr2.phys_q9[2, :] = qb
        ahr_m._push_5hz_commit_njit(ahr2, i)
    assert int(ahr2.u8[ahr_m.AHR_U_LAST_HMD_OFF_HEAD]) == 1


def test_live_swap_pause_flush_and_gap_guard() -> None:
    """LiveSwapMonitor flush, pause/unpause hooks, and >5.0 s gap guard flush ring without wiping dismiss/alert."""
    q36 = np.zeros(36, dtype=np.float64)
    q36[0::4] = 1.0
    a27 = np.zeros(27, dtype=np.float64)
    conn = 0x1FF

    def _feed_samples(sw_state: lsm_m.LiveSwapState, t0: float, n: int) -> None:
        for i in range(n):
            t_s = t0 + i * 0.05
            ok = lsm_m.live_swap_ingest_sample_njit(
                sw_state, t_s, 0.05 * i, 1.60, 0.0,
                1.0, 0.0, 0.0, 0.0, conn, conn, q36, a27,
                False, 0.0, 0.0, 0.0, False, 0.0, 0.0, 0.0,
            )
            assert ok is True

    # 1. Direct live_swap_flush_ring_njit preserves dismiss and active_alert flags
    sw = lsm_m.make_live_swap_state()
    _feed_samples(sw, 10.0, 10)
    assert int(sw.i64[lsm_m.SW_I64_COUNT]) == 10
    sw.u8[lsm_m.SW_U8_IS_DISMISSED] = np.uint8(1)
    sw.u8[lsm_m.SW_U8_ACTIVE_ALERT] = np.uint8(1)
    gen_before = int(sw.i64[lsm_m.SW_I64_STATE_GEN])
    seq_before = int(sw.i64[lsm_m.SW_I64_RING_SEQ])

    lsm_m.live_swap_flush_ring_njit(sw)
    assert int(sw.i64[lsm_m.SW_I64_COUNT]) == 0
    assert int(sw.i64[lsm_m.SW_I64_HEAD]) == 0
    assert int(sw.i64[lsm_m.SW_I64_MOT_COUNT]) == 0
    assert int(sw.u8[lsm_m.SW_U8_HAS_PREV]) == 0
    assert int(sw.i64[lsm_m.SW_I64_STATE_GEN]) == gen_before + 1
    assert int(sw.i64[lsm_m.SW_I64_RING_SEQ]) == seq_before + 1
    assert int(sw.u8[lsm_m.SW_U8_IS_DISMISSED]) == 1
    assert int(sw.u8[lsm_m.SW_U8_ACTIVE_ALERT]) == 1

    # 2. >5.0 s gap guard flushes ring automatically on next sample while preserving dismiss/alert
    _feed_samples(sw, 20.0, 6)
    assert int(sw.i64[lsm_m.SW_I64_COUNT]) == 6
    ok_gap = lsm_m.live_swap_ingest_sample_njit(
        sw, 26.0, 0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0, conn, conn, q36, a27,
        False, 0.0, 0.0, 0.0, False, 0.0, 0.0, 0.0,
    )
    assert ok_gap is True
    assert int(sw.i64[lsm_m.SW_I64_COUNT]) == 1
    assert int(sw.u8[lsm_m.SW_U8_IS_DISMISSED]) == 1
    assert int(sw.u8[lsm_m.SW_U8_ACTIVE_ALERT]) == 1

    # 3. LiveSwapMonitor wrapper set_paused_for_tracking & on_unpause_tracking flush ring cleanly
    mon = lsm_m.LiveSwapMonitor()
    _feed_samples(mon.state, 30.0, 8)
    mon.state.u8[lsm_m.SW_U8_IS_DISMISSED] = np.uint8(1)
    mon.state.u8[lsm_m.SW_U8_ACTIVE_ALERT] = np.uint8(1)
    mon.set_paused_for_tracking(True)
    assert int(mon.state.i64[lsm_m.SW_I64_COUNT]) == 0
    assert int(mon.state.u8[lsm_m.SW_U8_IS_DISMISSED]) == 1
    assert int(mon.state.u8[lsm_m.SW_U8_ACTIVE_ALERT]) == 1

    _feed_samples(mon.state, 40.0, 5)
    assert int(mon.state.i64[lsm_m.SW_I64_COUNT]) == 5
    mon.on_unpause_tracking()
    assert int(mon.state.i64[lsm_m.SW_I64_COUNT]) == 0
    assert int(mon.state.u8[lsm_m.SW_U8_IS_DISMISSED]) == 1
    assert int(mon.state.u8[lsm_m.SW_U8_ACTIVE_ALERT]) == 1


def test_live_swap_ingest_njit_monotonic_start_ns_across_gap_parity() -> None:
    """live_swap_ingest_njit keeps SW_I64_START_NS monotonic across >5.0 s gaps with exact 1T==3T parity."""
    hmd_p = np.array([0.0, 1.60, 0.0], dtype=np.float64)
    hmd_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    imu_v = np.ones(9, dtype=np.uint8)
    imu_p = np.ones(9, dtype=np.uint8)
    imu_age = np.full(9, 100.0, dtype=np.float64)
    imu_q = np.zeros((9, 4), dtype=np.float64)
    imu_q[:, 0] = 1.0
    imu_a = np.zeros((9, 3), dtype=np.float64)
    zero3 = np.zeros(3, dtype=np.float64)

    t0_ns = 10_000_000_000
    results = []
    for allow_back in (False, True):
        sw = lsm_m.make_live_swap_state()
        for i in range(5):
            now_ns = t0_ns + i * 100_000_000
            imu_ns = np.full(9, now_ns, dtype=np.int64)
            ok = lsm_m.live_swap_ingest_njit(
                sw, now_ns, True, now_ns, hmd_p, hmd_q,
                imu_v, imu_p, imu_ns, imu_age, imu_q, imu_a,
                False, zero3, False, zero3, allow_backstep_reset=allow_back,
            )
            assert ok is True
        assert int(sw.i64[lsm_m.SW_I64_START_NS]) == t0_ns
        sw.u8[lsm_m.SW_U8_IS_DISMISSED] = np.uint8(1)
        sw.u8[lsm_m.SW_U8_ACTIVE_ALERT] = np.uint8(1)

        # Jump across >5.0 s gap (8.0 s) and continue with 5 subsequent ticks
        t_gap_ns = t0_ns + 8_500_000_000
        for i in range(6):
            now_ns = t_gap_ns + i * 100_000_000
            imu_ns = np.full(9, now_ns, dtype=np.int64)
            ok = lsm_m.live_swap_ingest_njit(
                sw, now_ns, True, now_ns, hmd_p, hmd_q,
                imu_v, imu_p, imu_ns, imu_age, imu_q, imu_a,
                False, zero3, False, zero3, allow_backstep_reset=allow_back,
            )
            assert ok is True, f"allow_back={allow_back} dropped tick {i} after >5s gap"

        assert int(sw.i64[lsm_m.SW_I64_START_NS]) == t0_ns
        assert int(sw.i64[lsm_m.SW_I64_COUNT]) == 6
        assert int(sw.u8[lsm_m.SW_U8_IS_DISMISSED]) == 1
        assert int(sw.u8[lsm_m.SW_U8_ACTIVE_ALERT]) == 1
        ts_ring = sw.r_t[:6].copy()
        assert np.all(np.diff(ts_ring) > 0.05)
        results.append(ts_ring)

    np.testing.assert_allclose(results[0], results[1], rtol=0.0, atol=0.0)


def test_bed_hip_dropout_preserves_has_waist() -> None:
    """ahr_ingest_pre_seated_njit preserves has_waist while non-upright (bup==False) and releases cleanly on stand-up (zero deadlock)."""
    ahr = _make_ready_ahr_state()
    ahr.u8[ahr_m.AHR_U_HAS_WAIST] = 1
    ahr.u8[ahr_m.AHR_U_COUP_PAUSED_POSTURE] = 1
    ahr.u8[ahr_m.AHR_U_RECENT_POSTURE_HOLD] = 1
    ahr.u8[ahr_m.AHR_U_WAS_SEATED] = 1
    ahr.u8[ahr_m.AHR_U_LIVE_UPRIGHT_NOW] = 0
    ahr.applied_deg[0] = 2.0
    ahr.applied_deg[1] = 14.0
    ahr.online_deg[0] = 2.0
    ahr.online_deg[1] = 14.0

    # Seated/lying pose (thighs horizontal -> uy[3]=uy[4]=0.0 -> bup==False) with HIP dropped (hw=False)
    ahr.nat_pq[0, :] = (0.0, 0.70, 0.0, 1.0, 0.0, 0.0, 0.0)
    ahr.raw_q9[:, 0] = 1.0
    ahr.phys_q9[:, 0] = 1.0
    ahr.b9[ahr_m.AHR_B_FRESH_IN9, :] = True
    ahr.b9[ahr_m.AHR_B_PRES9, :] = True
    ahr.b9[ahr_m.AHR_B_FRESH_IN9, 0] = False
    ahr.b9[ahr_m.AHR_B_PRES9, 0] = False
    r_adj_seated = np.zeros(81, dtype=np.float64)
    for k in range(9):
        r_adj_seated[k * 9 + 0] = 1.0
        r_adj_seated[k * 9 + 4] = 1.0
        r_adj_seated[k * 9 + 8] = 1.0
    # Pitch thighs 90 deg forward so uy[3] == uy[4] == 0.0 (seated/lying -> bup == False)
    for k in (3, 4):
        r_adj_seated[k * 9 + 4] = 0.0
        r_adj_seated[k * 9 + 5] = -1.0
        r_adj_seated[k * 9 + 7] = 1.0
        r_adj_seated[k * 9 + 8] = 0.0

    flags = ahr_m.ahr_ingest_pre_seated_njit(
        ahr, False, True, False, True, True, 0,
        True, False, True, True, r_adj_seated, 1_000_000_000,
    )
    assert flags != 0
    assert int(ahr.u8[ahr_m.AHR_U_HAS_WAIST]) == 1
    assert float(ahr.applied_deg[1]) == pytest.approx(14.0, abs=1e-6)

    # Now user stands up (bup == True) while HIP is STILL dropped (hw=False) and WAIST is mirrored into slot 0.
    # Even though COUP_PAUSED_POSTURE, RECENT_POSTURE_HOLD, WAS_SEATED are still 1 and LIVE_UPRIGHT_NOW is 0,
    # live bup == True MUST release eff_hw -> False (zero deadlock!) so AHR_INGEST_HMD_OK_ALL_F activates!
    r_adj_up = np.zeros(81, dtype=np.float64)
    for k in range(9):
        r_adj_up[k * 9 + 0] = 1.0
        r_adj_up[k * 9 + 4] = 1.0
        r_adj_up[k * 9 + 8] = 1.0
    ahr.nat_pq[0, :] = (0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0)
    ahr.b9[ahr_m.AHR_B_FRESH_IN9, 0] = True
    ahr.b9[ahr_m.AHR_B_PRES9, 0] = True
    flags_up = ahr_m.ahr_ingest_pre_seated_njit(
        ahr, False, True, False, True, True, 0,
        True, False, True, True, r_adj_up, 1_020_000_000,
    )
    assert int(ahr.u8[ahr_m.AHR_U_HAS_WAIST]) == 0
    assert (flags_up & ahr_m.AHR_INGEST_HMD_OK_ALL_F) != 0

    # Push upright 25 Hz frames after stand-up -> RECENT_POSTURE_HOLD and COUP_PAUSED_POSTURE clear cleanly
    af27 = np.zeros(27, dtype=np.float64)
    kf81 = np.zeros(81, dtype=np.float64)
    ahf3 = np.zeros(3, dtype=np.float64)
    a_com3 = np.zeros(3, dtype=np.float64)
    k_com9 = np.zeros(9, dtype=np.float64)
    ah_com3 = np.zeros(3, dtype=np.float64)
    for _ in range(60):
        ahr_m._push_25hz_frame_njit(ahr, af27, kf81, ahf3, r_adj_up, a_com3, k_com9, ah_com3, False, True, 0.0, 0x3FF)
    assert int(ahr.u8[ahr_m.AHR_U_RECENT_POSTURE_HOLD]) == 0
    assert int(ahr.u8[ahr_m.AHR_U_COUP_PAUSED_POSTURE]) == 0

    # When NOT in paused/seated posture and upright, hw=False drops has_waist cleanly to 0
    ahr2 = _make_ready_ahr_state()
    ahr2.u8[ahr_m.AHR_U_HAS_WAIST] = 1
    ahr2.u8[ahr_m.AHR_U_COUP_PAUSED_POSTURE] = 0
    ahr2.u8[ahr_m.AHR_U_RECENT_POSTURE_HOLD] = 0
    ahr2.u8[ahr_m.AHR_U_WAS_SEATED] = 0
    ahr2.u8[ahr_m.AHR_U_LIVE_UPRIGHT_NOW] = 1
    ahr2.applied_deg[0] = 2.0
    ahr2.applied_deg[1] = 14.0
    ahr2.nat_pq[0, :] = (0.0, 1.60, 0.0, 1.0, 0.0, 0.0, 0.0)
    ahr2.raw_q9[:, 0] = 1.0
    ahr2.phys_q9[:, 0] = 1.0
    ahr2.b9[ahr_m.AHR_B_FRESH_IN9, :] = True
    ahr2.b9[ahr_m.AHR_B_PRES9, :] = True
    ahr_m.ahr_ingest_pre_seated_njit(
        ahr2, False, True, False, True, True, 0,
        True, False, True, True, r_adj_up, 1_000_000_000,
    )
    assert int(ahr2.u8[ahr_m.AHR_U_HAS_WAIST]) == 0


# ---------------------------------------------------------------------------
# Pillar 1: BgRef Continuous O(rho^3) Chest Variance + CoM Attenuation + Arena
# ---------------------------------------------------------------------------

def test_bgref_chest_variance_continuous_and_separates_walk_from_glances() -> None:
    """Verify continuous rho decay, walk vs glance separation, gaze invariance, CoM attenuation, and 0 B Arena growth."""
    # (i) Continuity sweep: zero binary cliff in wch across rho in [0.05, 0.41]
    v_fix = 0.20
    rhos = [0.05 + 0.015 * i for i in range(25)]
    wch_vals = []
    ich_vals = []
    for rho in rhos:
        # rho = (0.03 * wh_rad + 0.03 * 0) / v_fix => wh_deg = rho * v_fix / 0.03 * RAD_TO_DEG
        wh_deg = rho * v_fix / bg_m.CH_LEV_ERR_HMD_M * RAD_TO_DEG
        assert wh_deg < 180.0
        ich_e, wch, _, _ = _eval_chest_window_direct(
            v_neck=v_fix, w_hmd_deg_s=wh_deg, w_ch_deg_s=0.0,
        )
        ich_vals.append(ich_e)
        wch_vals.append(wch)

    for i in range(len(wch_vals) - 1):
        assert wch_vals[i] > 0.0 and wch_vals[i + 1] > 0.0
        assert wch_vals[i + 1] < wch_vals[i], f"wch must decay monotonically at step {i}"
        step_ratio = wch_vals[i + 1] / wch_vals[i]
        assert step_ratio > 0.55, f"binary cliff detected in wch at rho={rhos[i]:.3f} -> {rhos[i+1]:.3f}: ratio={step_ratio:.3f}"

    # (ii) Walking (v=0.35, rho<=0.12) stays ich_equiv >> 5.0 and GB_OBSLOC[2] == 1
    ich_walk, wch_walk, _, obs_walk = _eval_chest_window_direct(
        v_neck=0.35, w_hmd_deg_s=45.0, w_ch_deg_s=25.0,
    )
    rho_walk = (bg_m.CH_LEV_ERR_HMD_M * 45.0 + bg_m.CH_LEV_ERR_CHEST_M * 25.0) * DEG_TO_RAD / 0.35
    assert rho_walk <= 0.12
    assert ich_walk > 40.0
    assert obs_walk == 1

    # (iii) Stationary glance / Solve #35-class rotational sway (v=0.12..0.19, rho>=0.29)
    # yields ich_equiv < 5.0, GB_OBSLOC[2] == 0, and >30x weight drop vs walking
    for v_sway, wh_sway, wc_sway in ((0.12, 85.0, 25.0), (0.15, 110.0, 30.0), (0.19, 130.0, 40.0)):
        rho_sway = (bg_m.CH_LEV_ERR_HMD_M * wh_sway + bg_m.CH_LEV_ERR_CHEST_M * wc_sway) * DEG_TO_RAD / v_sway
        assert rho_sway >= 0.29
        ich_sway, wch_sway, _, obs_sway = _eval_chest_window_direct(
            v_neck=v_sway, w_hmd_deg_s=wh_sway, w_ch_deg_s=wc_sway,
        )
        assert ich_sway < bg_m.CH_OBS_MIN_EQUIV
        assert obs_sway == 0
        assert wch_walk / max(wch_sway, 1e-12) > 30.0

    # (iv) Drift-aware gaze invariance: +35 deg chest drift looking straight ahead gives sin2_gaze == 0.0
    ich_zero_straight, _, dch0, _ = _eval_chest_window_direct(
        v_neck=0.18, w_hmd_deg_s=20.0, w_ch_deg_s=10.0,
        true_drift_deg=0.0, raw_gaze_deg=0.0,
    )
    ich_drift_straight, _, dch35, _ = _eval_chest_window_direct(
        v_neck=0.18, w_hmd_deg_s=20.0, w_ch_deg_s=10.0,
        true_drift_deg=35.0, raw_gaze_deg=35.0,
    )
    ich_real_sideways, _, _, _ = _eval_chest_window_direct(
        v_neck=0.18, w_hmd_deg_s=20.0, w_ch_deg_s=10.0,
        true_drift_deg=0.0, raw_gaze_deg=35.0,
    )
    assert abs(dch0) < 1e-3
    assert abs(dch35 * RAD_TO_DEG - 35.0) < 0.05
    assert ich_drift_straight == pytest.approx(ich_zero_straight, rel=1e-6)
    assert ich_real_sideways < ich_zero_straight * 0.85

    # (v) CoM solo-drive blocked for rho >= 0.18 and smoothly attenuated by 1/(1+(rho/0.15)^2)
    # Solo CoM (svf_amp=0.0, com_amp=0.70):
    ich_com_low, _, _, obs_com_low = _eval_chest_window_direct(
        v_neck=0.35, w_hmd_deg_s=30.0, w_ch_deg_s=0.0, svf_amp=0.0, com_amp=0.70,
    )
    rho_com_low = bg_m.CH_LEV_ERR_HMD_M * 30.0 * DEG_TO_RAD / 0.35
    assert rho_com_low < bg_m.CH_COM_SOLO_MAX_RHO
    assert ich_com_low > bg_m.CH_OBS_MIN_EQUIV
    assert obs_com_low == 1

    # At rho = 0.18 (exact boundary) and rho = 0.22: solo CoM must be blocked
    for rho_blk in (0.18, 0.22):
        wh_blk = rho_blk * 0.35 / bg_m.CH_LEV_ERR_HMD_M * RAD_TO_DEG
        ich_blk, wch_blk, _, obs_blk = _eval_chest_window_direct(
            v_neck=0.35, w_hmd_deg_s=wh_blk, w_ch_deg_s=0.0, svf_amp=0.0, com_amp=0.70,
        )
        assert ich_blk == 0.0
        assert wch_blk == 0.0
        assert obs_blk == 0

    # Smooth CoM attenuation by 1/(1+(rho/0.15)^2): keep wh_r15 <= 180 deg/s via v_com=0.40
    # and recover raw ei before sig_sys_sq penalty to verify exact 0.5x attenuation at rho=0.15.
    v_com = 0.40
    wh_0 = 0.0
    wh_r15 = 0.15 * v_com / bg_m.CH_LEV_ERR_HMD_M * RAD_TO_DEG
    ich_r0, _, _, _ = _eval_chest_window_direct(
        v_neck=v_com, w_hmd_deg_s=wh_0, w_ch_deg_s=0.0, svf_amp=0.0, com_amp=0.70,
    )
    ich_r15, _, _, _ = _eval_chest_window_direct(
        v_neck=v_com, w_hmd_deg_s=wh_r15, w_ch_deg_s=0.0, svf_amp=0.0, com_amp=0.70,
    )
    # Recover raw ei before sig_sys_sq penalty using exact formula (er ~ 1.0 => rf = 0.998)
    rf = (0.999 - 0.50) / 0.50
    sig_trans_sq = (bg_m.CH_SIG_TRANS_REF_DEG * (bg_m.CH_TRANS_ETA_V_MS / v_com) ** 2) ** 2
    sig_rot15_sq = (bg_m.CH_SIG_ROT_REF_DEG * (0.15 / bg_m.CH_RHO_REF) ** 3) ** 2
    ei_r0 = 1.0 / (1.0 / ich_r0 - (rf * rf * sig_trans_sq) / 871.2)
    ei_r15 = 1.0 / (1.0 / ich_r15 - (rf * rf * (sig_trans_sq + sig_rot15_sq)) / 871.2)
    assert ei_r15 / ei_r0 == pytest.approx(0.5, rel=1e-2)

    # (vi) Arena bytes invariant: 0 B Arena growth
    est = bg_m.BackgroundReferenceEstimator()
    est.ensureBuffersAllocated()
    assert est.allocatedArenaBytes() == 6_800_277
    assert est.allocatedArenaBytes() <= bg_m.MAX_ARENA_BYTES


# ---------------------------------------------------------------------------
# Pillar 2: Unified Strap Precision, Warmup Decoupling, TinyOri CHEST Hold
# ---------------------------------------------------------------------------

def test_bgref_unifies_otpe_strap_precision_and_preserves_parent_child_gating() -> None:
    """_step_bg_solve_njit uses max(bg_me, ot_me), rejects ot_me==0 (slip), and preserves E2&E4 / E3&E5 gating."""
    def _run_solve(bg_me_vals: np.ndarray, ot_me_vals: np.ndarray) -> np.ndarray:
        ahr = _make_ready_ahr_state()
        psi = np.full(9, 10.0, dtype=np.float64)
        obs = np.full(9, ahr_m.OBS_OBSERVED, dtype=np.int32)
        sig = np.full(9, 2.0, dtype=np.float64)
        lsp = np.eye(9, dtype=np.float64).ravel() * 50.0
        sni = np.zeros(9, dtype=np.float64)
        rc = ahr_m._step_bg_solve_njit(
            psi, obs, sig, bg_me_vals, ot_me_vals, lsp, sni,
            100.0, 100.0, True, False, False, True, 0,
            ahr.online_deg, ahr.last_step, ahr.bg_delta, ahr.bg_delta_tgt,
            ahr.b9[ahr_m.AHR_B_BG_ANCHORED], ahr.arm_ctrl_anchored, ahr.applied_deg,
            ahr.bg_vectors, ahr.bg_matrices, False, np.zeros(7, dtype=np.float64),
        )
        assert rc == 1
        return ahr.b9[ahr_m.AHR_B_BG_ANCHORED].copy()

    # Case A: bg_me == 0 everywhere, ot_me >= 12.0 on all body/leg edges -> all slots 0..6 admitted
    bg_zero = np.zeros(9, dtype=np.float64)
    ot_all_green = np.array([20.0, 20.0, 25.0, 25.0, 25.0, 25.0, 0.0, 0.0, 20.0], dtype=np.float64)
    bga_all = _run_solve(bg_zero, ot_all_green)
    for k in range(7):
        assert bool(bga_all[k]) is True

    # Case B: EB_SLIP zeroes ot_me[2] (L_TH edge E2) while L_SH edge E4 is green -> L_TH(3) AND L_SH(5) both gated out
    # Meanwhile R_TH(4) and R_SH(6) (E3 & E5 green) remain admitted
    ot_left_slip = ot_all_green.copy()
    ot_left_slip[2] = 0.0  # E2 slipped (HIP->L_TH)
    bga_lslip = _run_solve(bg_zero, ot_left_slip)
    assert bool(bga_lslip[0]) is True
    assert bool(bga_lslip[1]) is True
    assert bool(bga_lslip[2]) is True
    assert bool(bga_lslip[3]) is False  # L_TH rejected (E2 == 0)
    assert bool(bga_lslip[5]) is False  # L_SH rejected (parent E2 == 0 despite E4 >= 12)
    assert bool(bga_lslip[4]) is True   # R_TH still admitted
    assert bool(bga_lslip[6]) is True   # R_SH still admitted

    # Case C: E3 (R_TH) green via ot_me, E5 (R_SH) slipped (0.0) -> R_TH(4) admitted, R_SH(6) rejected
    ot_rshin_slip = ot_all_green.copy()
    ot_rshin_slip[5] = 0.0
    bga_rshin = _run_solve(bg_zero, ot_rshin_slip)
    assert bool(bga_rshin[4]) is True
    assert bool(bga_rshin[6]) is False

    # Case D: Hybrid max(bg_me, ot_me): E2 green only in bg_me, E4 green only in ot_me -> L_SH(5) admitted
    bg_e2_only = np.array([15.0, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ot_e4_only = np.array([0.0, 0.0, 0.0, 0.0, 18.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    bga_hyb = _run_solve(bg_e2_only, ot_e4_only)
    assert bool(bga_hyb[3]) is True
    assert bool(bga_hyb[5]) is True
    assert bool(bga_hyb[4]) is False
    assert bool(bga_hyb[6]) is False


def test_bgref_decoupled_from_tinyori_warmup_yet_respects_safety_gates() -> None:
    """Pre-20 s active walking activates bok via ring25 motion, while warm quiet standing (RING5_N>=100 && LAST_SVF_BAND_OK==0) holds cleanly."""
    psi = np.full(9, 12.0, dtype=np.float64)
    obs = np.full(9, ahr_m.OBS_OBSERVED, dtype=np.int32)
    sig = np.full(9, 2.0, dtype=np.float64)
    bg_me = np.full(9, 20.0, dtype=np.float64)
    ot_me = np.full(9, 20.0, dtype=np.float64)
    lsp = np.eye(9, dtype=np.float64).ravel() * 40.0

    # 1. Pre-20 s TinyOri warmup + active walking (RING5_N < 100, LAST_SVF_BAND_OK == 0, rms_acc=0.60 in [0.20, 1.50]) -> bok MUST activate
    ahr = _make_ready_ahr_state()
    ahr.i64[ahr_m.AHR_I_RING5_N] = 10
    ahr.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 0
    ahr.u8[ahr_m.AHR_U_COUP_SVF_BAND_OK] = 0
    ahr.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 12.0  # matches chRaw(0) + psi_ch(12) -> straight gaze
    _fill_ring25_motion(ahr, 20, acc_x=0.60, upright=True)
    ok = ahr_m.ahr_step_bg_fusion_njit(
        ahr, True, 1, 1, 0, 10.0, psi, obs, sig, bg_me, ot_me, lsp, 10.5, 0.02, 1,
    )
    assert ok is True
    assert int(ahr.u8[ahr_m.AHR_U_LAST_BG_BODY_OK]) == 1
    assert int(ahr.u8[ahr_m.AHR_U_BG_FUSION_ACTIVE]) == 1

    # 2. Pre-20 s quiet standing (RING5_N < 100, rms_acc=0.05 < 0.20) -> bok MUST hold False
    ahr_pq = _make_ready_ahr_state()
    ahr_pq.i64[ahr_m.AHR_I_RING5_N] = 10
    ahr_pq.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 0
    ahr_pq.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 12.0
    _fill_ring25_motion(ahr_pq, 20, acc_x=0.05, upright=True)
    assert ahr_m.ahr_step_bg_fusion_njit(
        ahr_pq, True, 1, 1, 0, 10.0, psi, obs, sig, bg_me, ot_me, lsp, 10.5, 0.02, 1,
    ) is False

    # 3. Pre-20 s too few upright frames (< 12) or violent accel (> 1.50 m/s^2) -> bok MUST hold False
    ahr_few = _make_ready_ahr_state()
    ahr_few.i64[ahr_m.AHR_I_RING5_N] = 10
    ahr_few.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 0
    ahr_few.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 12.0
    _fill_ring25_motion(ahr_few, 11, acc_x=0.60, upright=True)
    assert ahr_m.ahr_step_bg_fusion_njit(
        ahr_few, True, 1, 1, 0, 10.0, psi, obs, sig, bg_me, ot_me, lsp, 10.5, 0.02, 1,
    ) is False

    ahr_hi = _make_ready_ahr_state()
    ahr_hi.i64[ahr_m.AHR_I_RING5_N] = 10
    ahr_hi.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 0
    ahr_hi.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 12.0
    _fill_ring25_motion(ahr_hi, 20, acc_x=1.80, upright=True)
    assert ahr_m.ahr_step_bg_fusion_njit(
        ahr_hi, True, 1, 1, 0, 10.0, psi, obs, sig, bg_me, ot_me, lsp, 10.5, 0.02, 1,
    ) is False

    # 4. Warm quiet standing (F_pull(qstand): RING5_N >= MIN_5HZ_FRAMES && LAST_SVF_BAND_OK == 0) -> strict HOLD (bok == False)
    ahr_qstand = _make_ready_ahr_state()
    ahr_qstand.i64[ahr_m.AHR_I_RING5_N] = ahr_m.MIN_5HZ_FRAMES
    ahr_qstand.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 0
    ahr_qstand.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 12.0
    _fill_ring25_motion(ahr_qstand, 20, acc_x=0.60, upright=True)
    assert ahr_m.ahr_step_bg_fusion_njit(
        ahr_qstand, True, 1, 1, 0, 10.0, psi, obs, sig, bg_me, ot_me, lsp, 10.5, 0.02, 1,
    ) is False
    assert float(ahr_qstand.bg_delta[2]) == 0.0

    # 5. Warm active walking (RING5_N >= MIN_5HZ_FRAMES && LAST_SVF_BAND_OK == 1) -> bok == True
    ahr_warm = _make_ready_ahr_state()
    ahr_warm.i64[ahr_m.AHR_I_RING5_N] = ahr_m.MIN_5HZ_FRAMES
    ahr_warm.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 1
    ahr_warm.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 12.0
    assert ahr_m.ahr_step_bg_fusion_njit(
        ahr_warm, True, 1, 1, 0, 10.0, psi, obs, sig, bg_me, ot_me, lsp, 10.5, 0.02, 1,
    ) is True

    # 6. Safety gate: LAST_HMD_OFF_HEAD == 1 blocks bok even during pre-20 s active walking
    ahr_off = _make_ready_ahr_state()
    ahr_off.i64[ahr_m.AHR_I_RING5_N] = 10
    ahr_off.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 0
    ahr_off.u8[ahr_m.AHR_U_LAST_HMD_OFF_HEAD] = 1
    ahr_off.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 12.0
    _fill_ring25_motion(ahr_off, 20, acc_x=0.60, upright=True)
    assert ahr_m.ahr_step_bg_fusion_njit(
        ahr_off, True, 1, 1, 0, 10.0, psi, obs, sig, bg_me, ot_me, lsp, 10.5, 0.02, 1,
    ) is False

    # 7. Safety gate: PAUSED_POSTURE (COUP_PAUSED_POSTURE == 1) blocks bok
    ahr_pp = _make_ready_ahr_state()
    ahr_pp.i64[ahr_m.AHR_I_RING5_N] = 10
    ahr_pp.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 0
    ahr_pp.u8[ahr_m.AHR_U_COUP_PAUSED_POSTURE] = 1
    ahr_pp.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 12.0
    _fill_ring25_motion(ahr_pp, 20, acc_x=0.60, upright=True)
    assert ahr_m.ahr_step_bg_fusion_njit(
        ahr_pp, True, 1, 1, 0, 10.0, psi, obs, sig, bg_me, ot_me, lsp, 10.5, 0.02, 1,
    ) is False

    # 8. Safety gate: bgSidewaysGazeActive (|hmd - (chRaw + psi_ch)| > 18 deg) blocks bok
    ahr_gaze = _make_ready_ahr_state()
    ahr_gaze.i64[ahr_m.AHR_I_RING5_N] = 10
    ahr_gaze.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 0
    ahr_gaze.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 45.0  # |45 - 12| = 33 deg > 18 deg
    _fill_ring25_motion(ahr_gaze, 20, acc_x=0.60, upright=True)
    assert ahr_m.ahr_step_bg_fusion_njit(
        ahr_gaze, True, 1, 1, 0, 10.0, psi, obs, sig, bg_me, ot_me, lsp, 10.5, 0.02, 1,
    ) is False
    assert int(ahr_gaze.u8[ahr_m.AHR_U_BG_GAZE_ACT]) == 1


def test_tinyori_uncorroborated_chest_holds_yaw() -> None:
    """Uncorroborated CHEST (k=2, room_uncorr=True, base_room=0.0) returns hold_yaw while corroborated/non-chest stay intact."""
    hold_yaw = -5.0

    # Uncorroborated CHEST (k=2, svf_strong_corroborated=False -> base_room == 0.0) MUST hold
    # Note: ori_zero_firm_k=-14.0 has same sign and larger magnitude than hold_yaw=-5.0 so
    # anti_unwind is False; only the Pillar-2 k==2 guard holds it at hold_yaw.
    res_ch_uncorr = ahr_m._compute_ori_fallback_safe(
        2, hold_yaw, True, False, False, False, False, False,
        False, 0.0, -14.0, -14.0, True, 0.0, True, False, True, 0.0, 0.0,
    )
    assert res_ch_uncorr == pytest.approx(hold_yaw, abs=1e-12)

    # Corroborated CHEST (k=2, svf_strong_corroborated=True, svf_room_med=-10.0 -> base_room != 0.0) stays active
    res_ch_corr = ahr_m._compute_ori_fallback_safe(
        2, hold_yaw, True, False, False, False, False, False,
        True, -10.0, -12.0, -12.0, True, -10.0, True, True, True, 100.0, -11.0,
    )
    assert res_ch_corr == pytest.approx(-12.0, abs=1e-9)

    # Non-chest torso slot (k=1, WAIST) with identical uncorroborated inputs still computes relative candidate
    # (Leg slots 3..6 hold under Track 5 leg TinyOri guard; arms 7..8 hold under Track 3 arm TinyOri guard.)
    res_waist_rel = ahr_m._compute_ori_fallback_safe(
        1, hold_yaw, True, False, False, False, False, False,
        False, 0.0, -14.0, -14.0, True, 0.0, True, False, True, 0.0, 0.0,
    )
    assert res_waist_rel == pytest.approx(-14.0, abs=1e-9)
    res_lth_hold = ahr_m._compute_ori_fallback_safe(
        3, hold_yaw, True, False, False, False, False, False,
        False, 0.0, -14.0, -14.0, True, 0.0, True, False, True, 0.0, 0.0,
    )
    assert res_lth_hold == pytest.approx(hold_yaw, abs=1e-12)


# ---------------------------------------------------------------------------
# Pillar 3: Symmetric tau=1.5 s Uprightness EMA
# ---------------------------------------------------------------------------

def test_upright_ema_symmetric_release_and_fidget_rejection() -> None:
    """tau=1.5 s upright EMA crosses 0.45 in <=1.2 s sit->stand & <=1.3 s stand->sit, rejects <0.4 s fidgets, and clears holds."""
    cap = ahr_m.RING_25HZ_CAP

    # 1. Sit->stand: after 6 s seated (150 False frames), count frames to cross >= 0.45
    ring = np.zeros(cap, dtype=np.bool_)
    head = 150
    n = 150
    assert ahr_m._upright_ema_ring25_njit(ring, head, n) == pytest.approx(0.0, abs=1e-12)
    sit_to_stand_k = None
    for k in range(1, 75):
        ring[head % cap] = True
        head += 1
        n = min(cap, n + 1)
        if ahr_m._upright_ema_ring25_njit(ring, head, n) >= ahr_m.UPRIGHT_FRAC_MIN:
            sit_to_stand_k = k
            break
    assert sit_to_stand_k is not None
    assert sit_to_stand_k * 0.04 <= 1.2

    # 2. Stand->sit: after 6 s standing (150 True frames), count frames to drop < 0.45
    ring2 = np.zeros(cap, dtype=np.bool_)
    ring2[:150] = True
    head2 = 150
    n2 = 150
    assert ahr_m._upright_ema_ring25_njit(ring2, head2, n2) == pytest.approx(1.0, abs=1e-12)
    stand_to_sit_k = None
    for k in range(1, 75):
        ring2[head2 % cap] = False
        head2 += 1
        n2 = min(cap, n2 + 1)
        if ahr_m._upright_ema_ring25_njit(ring2, head2, n2) < ahr_m.UPRIGHT_FRAC_MIN:
            stand_to_sit_k = k
            break
    assert stand_to_sit_k is not None
    assert stand_to_sit_k * 0.04 <= 1.3

    # 3. Chair-fidget rejection: < 0.4 s (9 frames = 0.36 s) brief upright bounce stays < 0.45
    ring3 = np.zeros(cap, dtype=np.bool_)
    head3 = 150
    n3 = 150
    for _ in range(9):
        ring3[head3 % cap] = True
        head3 += 1
        n3 = min(cap, n3 + 1)
    ema_fidget = ahr_m._upright_ema_ring25_njit(ring3, head3, n3)
    assert ema_fidget < ahr_m.UPRIGHT_FRAC_MIN

    # 4. _push_25hz_frame_njit clears RECENT_POSTURE_HOLD and COUP_PAUSED_POSTURE promptly on stand-up
    ahr = _make_ready_ahr_state()
    af27 = np.zeros(27, dtype=np.float64)
    kf81 = np.zeros(81, dtype=np.float64)
    ahf3 = np.zeros(3, dtype=np.float64)
    r_adj81 = np.zeros(81, dtype=np.float64)
    for s in range(9):
        r_adj81[s * 9 + 0] = 1.0
        r_adj81[s * 9 + 4] = 1.0
        r_adj81[s * 9 + 8] = 1.0
    a_com3 = np.zeros(3, dtype=np.float64)
    k_com9 = np.zeros(9, dtype=np.float64)
    ah_com3 = np.zeros(3, dtype=np.float64)

    # Push 156 seated frames (6.24 s) -> must latch RECENT_POSTURE_HOLD and COUP_PAUSED_POSTURE
    for _ in range(156):
        ahr_m._push_25hz_frame_njit(ahr, af27, kf81, ahf3, r_adj81, a_com3, k_com9, ah_com3, False, False, 0.0, 0x3FF)
    assert int(ahr.u8[ahr_m.AHR_U_RECENT_POSTURE_HOLD]) == 1
    assert int(ahr.u8[ahr_m.AHR_U_COUP_PAUSED_POSTURE]) == 1

    # Stand up for 36 frames (1.44 s, aligned to w_next % 12 == 0 check) -> both flags must clear
    for _ in range(36):
        ahr_m._push_25hz_frame_njit(ahr, af27, kf81, ahf3, r_adj81, a_com3, k_com9, ah_com3, False, True, 0.0, 0x3FF)
    assert int(ahr.u8[ahr_m.AHR_U_RECENT_POSTURE_HOLD]) == 0
    assert int(ahr.u8[ahr_m.AHR_U_COUP_PAUSED_POSTURE]) == 0
    assert float(ahr.f64[ahr_m.AHR_F_LAST_UP_FRAC]) >= ahr_m.UPRIGHT_FRAC_MIN


# ---------------------------------------------------------------------------
# Pillar 4: Continuous Confidence-and-Innovation-Scaled Slew Rates
# ---------------------------------------------------------------------------

def test_continuous_bgref_and_mhe_slew_rates_and_gaze_muting() -> None:
    """BgRef (0.50->1.75 deg/s) and MHE (0.50->1.50 deg/s) slews scale smoothly with confidence/innovation and mute on gaze."""
    dt = 0.05

    # --- Part A: BgRef slew (_step_bg_slew_njit) ---
    def _bg_step_rate(err_deg: float, obs_val: int, sig_val: float, gaze_act: bool) -> float:
        ahr = _make_ready_ahr_state()
        ahr.bg_delta[2] = 0.0
        ahr.bg_delta_tgt[2] = err_deg
        ahr.b9[ahr_m.AHR_B_BG_ANCHORED, 2] = True
        bg_obs = np.full(9, obs_val, dtype=np.int32)
        bg_sig = np.full(9, sig_val, dtype=np.float64)
        ahr_m._step_bg_slew_njit(
            dt, ahr.online_deg, ahr.last_step, ahr.bg_delta, ahr.bg_delta_tgt,
            ahr.b9[ahr_m.AHR_B_BG_ANCHORED], ahr.arm_ctrl_anchored,
            ahr.applied_deg, ahr.applied_rad, ahr.comb_tgt_deg,
            ahr.ctrl_target_deg, ahr.b9[ahr_m.AHR_B_CTRL_BURST],
            bg_obs, bg_sig, gaze_act, 0, True, True, True,
            math.nan, math.nan, 1.0, 1.0,
        )
        return abs(float(ahr.bg_delta[2])) / dt

    # Base 0.50 deg/s ceiling under: small error (<=4 deg), wide sigma (>=5 deg), obs != 2, or sideways gaze
    assert _bg_step_rate(3.5, ahr_m.OBS_OBSERVED, 1.5, False) <= 0.50 + 1e-9
    assert _bg_step_rate(15.0, ahr_m.OBS_OBSERVED, 5.0, False) == pytest.approx(0.50, abs=1e-9)
    assert _bg_step_rate(15.0, ahr_m.OBS_BRIDGED, 1.5, False) == pytest.approx(0.50, abs=1e-9)
    assert _bg_step_rate(15.0, ahr_m.OBS_OBSERVED, 1.5, True) == pytest.approx(0.50, abs=1e-9)

    # Monotonic smooth ramp up to 1.75 deg/s as error increases from 4 to 12 deg at sig=2.0, obs=2, no gaze
    # Note: alpha * err_deg / dt must exceed rate_k to measure the rate clamp; at err=10 deg, alpha*10/0.05 = 4.94 > 1.75
    errs = [4.0, 5.5, 7.0, 8.5, 10.0, 14.0]
    bg_rates = [_bg_step_rate(e, ahr_m.OBS_OBSERVED, 2.0, False) for e in errs]
    assert bg_rates[0] == pytest.approx(0.50, abs=1e-9)
    for i in range(len(bg_rates) - 1):
        assert bg_rates[i + 1] >= bg_rates[i] - 1e-12
    assert bg_rates[2] > 0.50 and bg_rates[2] < 1.75
    assert bg_rates[-2] == pytest.approx(1.75, abs=1e-9)
    assert bg_rates[-1] == pytest.approx(1.75, abs=1e-9)

    # Smooth ramp across sigma from 5.0 down to 2.5 at large error=14.0 deg
    sig_rates = [_bg_step_rate(14.0, ahr_m.OBS_OBSERVED, s, False) for s in (5.0, 4.0, 3.25, 2.5)]
    assert sig_rates[0] == pytest.approx(0.50, abs=1e-9)
    assert sig_rates[0] < sig_rates[1] < sig_rates[2] < sig_rates[3]
    assert sig_rates[3] == pytest.approx(1.75, abs=1e-9)

    # --- Part B: MHE slew (_step_mhe_dt_njit) ---
    def _mhe_step_rate(tgt_deg: float, ni_val: float, tni_val: float, bst_flag: bool, gaze_act: bool) -> float:
        ahr = _make_ready_ahr_state()
        ahr.online_deg[2] = 0.0
        ahr.ctrl_target_deg[2] = tgt_deg
        ahr.b9[ahr_m.AHR_B_CTRL_BURST, 2] = bst_flag
        ahr.svf_ni[2] = ni_val
        ahr.svf_tni[2] = tni_val
        ahr_m._step_mhe_dt_njit(
            dt, ahr.ctrl_target_deg, ahr.b9[ahr_m.AHR_B_CTRL_BURST],
            ahr.online_deg, ahr.last_step, ahr.bg_delta, ahr.bg_delta_tgt,
            ahr.b9[ahr_m.AHR_B_BG_ANCHORED], ahr.arm_ctrl_anchored,
            ahr.applied_deg, ahr.applied_rad, ahr.comb_tgt_deg,
            ahr.svf_ni, ahr.svf_tni, 0.0, True,
            gaze_act, 0, True, True, False, False,
        )
        return abs(float(ahr.online_deg[2])) / dt

    # At target=20 deg, mhe_dt * 20 / dt = 0.12 * 20 = 2.4 deg/s > 1.50 deg/s, so rate clamp governs step size
    # Low-info, small target, burst=False, or sideways gaze stays at 0.50 deg/s
    assert _mhe_step_rate(20.0, 280.0, 260.0, True, False) == pytest.approx(0.50, abs=1e-9)
    assert _mhe_step_rate(7.5, 500.0, 500.0, True, False) == pytest.approx(0.50, abs=1e-9)
    assert _mhe_step_rate(20.0, 500.0, 500.0, False, False) == pytest.approx(0.50, abs=1e-9)
    assert _mhe_step_rate(20.0, 500.0, 500.0, True, True) == pytest.approx(0.50, abs=1e-9)

    # High-ni/tni, large non-gaze corroborated error ramps smoothly from 0.50 up to 1.50 deg/s
    mhe_rates = [_mhe_step_rate(t, 450.0, 450.0, True, False) for t in (8.0, 11.5, 13.0, 15.0, 20.0)]
    assert mhe_rates[0] == pytest.approx(0.50, abs=1e-9)
    for i in range(len(mhe_rates) - 1):
        assert mhe_rates[i + 1] >= mhe_rates[i] - 1e-12
    assert 0.50 < mhe_rates[1] < mhe_rates[2] < 1.50
    assert mhe_rates[3] == pytest.approx(1.50, abs=1e-9)
    assert mhe_rates[4] == pytest.approx(1.50, abs=1e-9)


# ---------------------------------------------------------------------------
# Seam Wiring, Pause Event, om_yc7 Parity, Prealloc & Hand Fallback Helper
# ---------------------------------------------------------------------------

def test_ws2_evt_pause_om_yc7_ot_me_seam_and_hand_fallback() -> None:
    """Verify EVT_PAUSE_CHANGE constant, om_yc7 target_yaw_deg parity, fa[3..11] ot_me wiring, facade prealloc, and resolve_meta_hand_conn."""
    # 1. EVT_PAUSE_CHANGE exported consistently in both replay_loop_kernel and ik_heading_manager
    assert rlk_m.EVT_PAUSE_CHANGE == 9
    assert ikm_m.EVT_PAUSE_CHANGE == 9
    assert rlk_m._AHR_U_HAS_WAIST == ahr_m.AHR_U_HAS_WAIST

    # 2. resolve_meta_hand_conn handles missing meta, connected HMD, and SteamVR-disconnect fallback identically
    assert sf_m.resolve_meta_hand_conn(None, True, False) == (True, False)
    assert sf_m.resolve_meta_hand_conn({}, False, True) == (False, True)
    meta_hmd_ok = {
        "nativeDevices": [
            {"role": "HEAD", "slot": 0, "connected": True},
            {"role": "LEFT_HAND", "slot": 1, "connected": True},
            {"role": "RIGHT_HAND", "slot": 2, "connected": False},
        ],
    }
    assert sf_m.resolve_meta_hand_conn(meta_hmd_ok, True, True) == (True, False)
    meta_steamvr_disc = {
        "nativeDevices": [
            {"role": "HEAD", "slot": 0, "connected": False},
            {"role": "LEFT_HAND", "slot": 1, "connected": False},
            {"role": "RIGHT_HAND", "slot": 2, "connected": False},
        ],
    }
    assert sf_m.resolve_meta_hand_conn(meta_steamvr_disc, True, False) == (True, False)
    assert sf_m.resolve_meta_hand_conn(meta_steamvr_disc, True, True) == (True, True)
    assert sf_m.resolve_meta_hand_conn(meta_steamvr_disc, False, False) == (False, False)

    # 3. AutoHeadingRecovery facade preallocates _ws_ot_me9 and feeds ot_me cleanly into bg fusion
    tpe = otpe_m.OnlineTrackerPositionEstimator()
    tpe.state.edge_b[otpe_m.EB_GREEN, :] = True
    tpe.state.edge_b[otpe_m.EB_SLIP, :] = False
    tpe.state.edge_f[otpe_m.EF_SNAP_MEIG, :] = 22.0
    tpe.state.edge_b[otpe_m.EB_SLIP, 2] = True  # slip E2 (HIP->L_TH) -> ot_me[2] must be 0.0

    ah_obj = ahr_m.AutoHeadingRecovery(tpe, net=None)
    st = ah_obj.state
    st.u8[ahr_m.AHR_U_ENABLED] = 1
    st.u8[ahr_m.AHR_U_HAS_NET] = 1
    st.u8[ahr_m.AHR_U_HAS_WAIST] = 1
    st.u8[ahr_m.AHR_U_LIVE_UPRIGHT_NOW] = 1
    st.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 1
    st.f64[ahr_m.AHR_F_LAST_UP_FRAC] = 1.0
    st.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 10.0
    st.i64[ahr_m.AHR_I_CURRENT_RC] = 1

    class _FakeBgRes:
        valid = True
        rc = 1
        solve_seq = 1
        arm_ctrl_active_mask = 0
        t_pub_sec = 10.0
        psi_bg_deg = np.full(9, 10.0, dtype=np.float64)
        obs_state = np.full(9, ahr_m.OBS_OBSERVED, dtype=np.int32)
        sigma_bg_deg = np.full(9, 2.0, dtype=np.float64)
        min_eig_bg = np.zeros(9, dtype=np.float64)  # zero bg_me -> relies solely on ot_me!
        ls_pub_9x9 = np.eye(9, dtype=np.float64).ravel() * 40.0

    buf_id_before = id(ah_obj._ws_ot_me9)
    assert ah_obj.step_background_heading_fusion(_FakeBgRes(), 10.5, 0.02, 1) is True
    assert id(ah_obj._ws_ot_me9) == buf_id_before
    assert float(ah_obj._ws_ot_me9[0]) == pytest.approx(22.0)
    assert float(ah_obj._ws_ot_me9[2]) == pytest.approx(0.0)
    assert bool(st.b9[ahr_m.AHR_B_BG_ANCHORED, 2]) is True   # CHEST admitted via ot_me
    assert bool(st.b9[ahr_m.AHR_B_BG_ANCHORED, 3]) is False  # L_TH blocked by E2 slip
    assert bool(st.b9[ahr_m.AHR_B_BG_ANCHORED, 5]) is False  # L_SH blocked by parent E2 slip
    assert bool(st.b9[ahr_m.AHR_B_BG_ANCHORED, 4]) is True   # R_TH admitted via ot_me
    assert bool(st.b9[ahr_m.AHR_B_BG_ANCHORED, 6]) is True   # R_SH admitted via ot_me

    # 4. fa[3..11] ot_me seam wiring through real compiled AHR @cfunc (same C-ABI op as replay_loop_kernel)
    ahr_seam = _make_ready_ahr_state()
    ahr_seam.u8[ahr_m.AHR_U_LAST_SVF_BAND_OK] = 1
    ahr_seam.f64[ahr_m.AHR_F_LAST_HMD_YAW] = 10.0
    otpe_st = otpe_m.make_otpe_state()
    bg_st = bg_m.make_bgref_state()
    bg_st.pub_psi[:] = 10.0
    bg_st.pub_obs[:] = ahr_m.OBS_OBSERVED
    bg_st.pub_sig[:] = 2.0
    bg_st.pub_me[:] = 0.0
    bg_st.pub_lsp[:] = np.eye(9, dtype=np.float64).ravel() * 40.0
    ps_st = ps_m.make_posture_state()
    dummy_lrot = np.zeros((abi_m.SEAM_N_BONES, 4), dtype=np.float64)
    ahr_ptrs, _ahr_refs = abi_m.pack_namedtuple_ptrs(
        ahr_seam,
        abi_m.AHR_STATE_SPEC,
        extra_arrays=(
            ("otpe.r_adj", otpe_st.r_adj, (81,), "float64", 0),
            ("otpe.a_f", otpe_st.a_f, (27,), "float64", 0),
            ("otpe.k_f", otpe_st.k_f, (81,), "float64", 0),
            ("otpe.ah_f", otpe_st.ah_f, (3,), "float64", 0),
            ("otpe.a_com_ch", otpe_st.a_com_ch, (3,), "float64", 0),
            ("otpe.k_com_ch", otpe_st.k_com_ch, (9,), "float64", 0),
            ("otpe.ah_com", otpe_st.ah_com, (3,), "float64", 0),
            ("bg.pub_obs", bg_st.pub_obs, (9,), "int32", 0),
            ("bg.pub_sig", bg_st.pub_sig, (9,), "float64", 0),
            ("bg.pub_me", bg_st.pub_me, (9,), "float64", 0),
            ("bg.pub_lsp", bg_st.pub_lsp, (81,), "float64", 0),
            ("skel.bone_local_rot", dummy_lrot, (abi_m.SEAM_N_BONES, 4), "float64", 0),
            ("ps.f64", ps_st.f64, (16,), "float64", 0),
            ("ps.i64", ps_st.i64, (8,), "int64", 0),
            ("ps.u8", ps_st.u8, (12,), "uint8", 0),
        ),
        n_dynamic_tail=1,
    )
    assert ahr_ptrs.size == abi_m.AHR_PTRS_LEN
    ahr_ptrs[abi_m.AHR_PTR_DYN_YAW_FOR_HDG] = bg_st.pub_psi.ctypes.data

    iargs = np.zeros(abi_m.SEAM_IARGS_LEN, dtype=np.int64)
    fargs = np.zeros(abi_m.SEAM_FARGS_LEN, dtype=np.float64)
    cfunc_addr = int(ahr_m.get_ahr_cfunc_addr())
    if cfunc_addr != 0:
        import ctypes
        seam_fn = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(cfunc_addr)
        iargs[0] = abi_m.AHR_OP_STEP_BG_FUSION
        iargs[1] = 1
        iargs[2] = 1
        iargs[3] = 1
        iargs[4] = 0
        iargs[5] = 1
        fargs[0] = 10.0
        fargs[1] = 10.5
        fargs[2] = 0.02
        fargs[3:12] = np.array([20.0, 20.0, 0.0, 20.0, 20.0, 20.0, 0.0, 0.0, 20.0], dtype=np.float64)
        assert int(seam_fn(ahr_ptrs.ctypes.data, iargs.ctypes.data, fargs.ctypes.data)) == 0
        assert bool(ahr_seam.b9[ahr_m.AHR_B_BG_ANCHORED, 2]) is True
        assert bool(ahr_seam.b9[ahr_m.AHR_B_BG_ANCHORED, 3]) is False
        assert bool(ahr_seam.b9[ahr_m.AHR_B_BG_ANCHORED, 5]) is False
        assert bool(ahr_seam.b9[ahr_m.AHR_B_BG_ANCHORED, 4]) is True
        assert bool(ahr_seam.b9[ahr_m.AHR_B_BG_ANCHORED, 6]) is True

        # 5. om_yc7 applied_yaw_deg / target_yaw_deg parity through real _write_pose_njit + AHR @cfunc
        from shark_py.slimevr.human_skeleton import make_skeleton_state
        skel_st = make_skeleton_state()
        out_arr = sf_m.allocate_live_pose_out(2, enabled=True)
        run_i64 = np.zeros(rlk_m.RUN_I_LEN, dtype=np.int64)
        seam_addrs = np.zeros(6, dtype=np.int64)
        seam_addrs[abi_m.SEAM_AHR] = cfunc_addr
        empty_p = np.zeros(1, dtype=np.int64)
        seam_ptrs = abi_m.SeamPtrs(empty_p, empty_p, ahr_ptrs, empty_p, empty_p, empty_p, iargs, fargs)
        ahr_seam.applied_deg[:] = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0], dtype=np.float64)
        ahr_seam.comb_tgt_deg[:] = np.array([13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0], dtype=np.float64)
        om_yc7 = np.array([2.5, -3.5, 4.0, -1.0, 1.5, -2.0, 3.0], dtype=np.float64) * DEG_TO_RAD
        rlk_m._write_pose_njit(
            skel_st, otpe_st, ahr_seam, om_yc7, out_arr, 0, 100, 1, 10.5, 8, 1.0,
            run_i64, seam_addrs, seam_ptrs,
        )
        for k in range(9):
            yc_deg = float(om_yc7[k] * RAD_TO_DEG) if k < 7 else 0.0
            exp_app = ahr_m._wd(float(ahr_seam.applied_deg[k]) + yc_deg)
            exp_tgt = ahr_m._wd(float(ahr_m.ahr_comb_tgt_slot_njit(ahr_seam, k)) + yc_deg)
            assert float(out_arr.applied_yaw_deg[0, k]) == pytest.approx(exp_app, abs=1e-4)
            assert float(out_arr.target_yaw_deg[0, k]) == pytest.approx(exp_tgt, abs=1e-4)
