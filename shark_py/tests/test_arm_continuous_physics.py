"""Permanent Tier 1 regression tests for clean continuous arm physics & guards.

Invariants tested:
    1. NEW P0-A (AutoHeadingRecovery): Cold uncorroborated TinyOri does not drive
       arm slots k >= 7 when sev[k] == False (both graph-solved and non-graph
       fallback paths), while corroborated sev[k] == True arm fusion still works.
    2. Subsystem 1 Live Slew & Boost (AutoHeadingRecovery): Live al/ar == True
       stores now_sec in TPUB, keeps w_pers == 1.0 (exact 0.500 deg/s floor at
       sig >= 10.0 deg or z <= 2.0), refreshes TPUB on inter-solve ticks, and
       smoothly scales slew up to 1.75 deg/s via c_sig (4.5..10.0 deg) and
       c_z (2.0..5.0).
    3. Subsystem 1 State-Space Target Persistence (AutoHeadingRecovery): Anchored
       arm targets persist past 120 s and 600 s across BgRef gaps (o7/o8 == 0,
       even when bok == False) with continuous gyro-diffusion deceleration
       w_pers = sh2 / (sh2 + q^2 * dt) (zero 90 s TTL, zero 0.25 deg stop cliff).
    4. Subsystem 1 Cancellation & Quiet-Torso Survival (AutoHeadingRecovery):
       Persistence survives transient quiet-torso bg_obs9[2] == 0 while
       bg_sig9[2] <= 15.0 (rejecting new arm observations while aok == False),
       and cancels cleanly on reset, pause, sitting, HMD stabilizing/off-head,
       arm disconnect, optical arm, and truly lost/diverged chest (sig_ch > 15.0
       or |dch| > 35.0).
    5. Fix A Pure-Ch1 Exiting Prior & Arena/ABI Parity (BackgroundReferenceEstimator):
       Dedicated pure-Ch1 exiting prior persists across m_val == 1 with ab_ch1 == 1
       and zero Ch2 self-feedback, clears cleanly on bgref_reset_njit (FULL and
       MOUNTING_ONLY) and hp_in hot-plug even when ab_ch1 < 2, cancels on
       majority-swap sb >= ab, diffuses continuously with ab_ch1 == 0 when
       use_ep_ch1 is active (advancing WK_ARM_PRIOR_T_CH1 and widening sigma
       without triggering empty Ch2 calibration), commits cleanly through
       bgref_solve_window_njit, keeps _Arena().exactBytes() == 6,800,277 B
       (<= 6.50 MiB, 0 B net growth), and matches seam_abi specs for both
       BgRefState and AhrState.
    6. P2-C SteamVR-Disconnect Hand Fallback (slimebin_feeder): When nativeDevices
       reports HEAD disconnected at recording start while hand poses appear in
       .slimebin frames, create_trackers() promotes hands onto skel_trackers;
       when HEAD is connected in metadata, unassigned hands stay in unassigned_hands.
    7. Shard B Lifecycle, Pause, LiveSwap Flush & CLI Guard Propagation:
       (a) ahr_on_recenter_shift_njit, ahr_on_hmd_stabilizing_njit(True),
           ahr_step_bg_fusion_njit (pmask == 0, rc_s <= 0), and invalid/None
           bg_res in AutoHeadingRecovery.step_background_heading_fusion cancel
           arm persistence;
       (b) EVT_PAUSE_CHANGE freezes bone poses with 0.000000 delta during pause
           and calls leg_tweaks.reset_buffer() on unpause;
       (c) live_swap_flush_ring_njit on pause and > 5.0 s gap flush clears ring
           samples while preserving IS_DISMISSED and ACTIVE_ALERT;
       (d) --pose-disagreement-guard propagates cleanly through cli.py and
           replay_runner.py into HighDisturbanceTrackerFilter.

Tier: Tier 1 (pure logic/physics, parallel-safe, zero shared mutable state).
Headroom budget: 1 thread, < 128 MB RAM, < 8 s runtime (OMP/OPENBLAS/MKL/NUMBA/TORCH=1).
"""
from __future__ import annotations

import math
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from shark_py import cli as cli_mod
from shark_py.io import replay_runner as rr_mod
from shark_py.io import slimebin_feeder as sf_mod
from shark_py.io.slimebin_feeder import SLIMELV2_HEADER_BYTES, SLIMELV2_REC_DTYPE
from shark_py.shark import auto_heading_recovery as ahr_mod
from shark_py.shark import bg_reference_estimator as bgref
from shark_py.shark import live_swap_monitor as lsm_mod
from shark_py.shark import otpe as otpe_mod
from shark_py.shark import seam_abi
from shark_py.slimevr.leg_tweaks import LegTweaks
from shark_py.slimevr.math_quat import DEG_TO_RAD, wrap_deg


def _make_live_ahr() -> ahr_mod.AhrState:
    ahr = ahr_mod.make_ahr_state(has_net=True)
    ahr.u8[ahr_mod.AHR_U_ENABLED] = 1
    ahr.u8[ahr_mod.AHR_U_HAS_EVAL] = 1
    ahr.u8[ahr_mod.AHR_U_LIVE_UPRIGHT_NOW] = 1
    ahr.u8[ahr_mod.AHR_U_LAST_SVF_BAND_OK] = 1
    ahr.u8[ahr_mod.AHR_U_COUP_SVF_BAND_OK] = 1
    ahr.f64[ahr_mod.AHR_F_LAST_UP_FRAC] = 1.0
    ahr.f64[ahr_mod.AHR_F_BODY_NON_UP_S] = 0.0
    ahr.i64[ahr_mod.AHR_I_CURRENT_RC] = 1
    return ahr


def _make_bg_inputs(
    psi_r: float,
    sig_r: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    psi9 = np.zeros(9, dtype=np.float64)
    obs9 = np.zeros(9, dtype=np.int32)
    sig9 = np.full(9, 90.0, dtype=np.float64)
    me9 = np.full(9, 50.0, dtype=np.float64)
    lsp81 = np.zeros(81, dtype=np.float64)
    # Credible chest
    obs9[2] = ahr_mod.OBS_OBSERVED
    sig9[2] = 3.0
    lsp81[2 * 9 + 2] = 1.0 / ((3.0 * DEG_TO_RAD) ** 2)
    # Right arm observation
    psi9[8] = psi_r
    obs9[8] = ahr_mod.OBS_OBSERVED
    sig9[8] = sig_r
    lsp81[8 * 9 + 8] = 1.0 / ((max(sig_r, 3.5) * DEG_TO_RAD) ** 2)
    return psi9, obs9, sig9, me9, lsp81


def test_new_p0_a_cold_uncorroborated_tiny_ori_arm_guard() -> None:
    """Verify NEW P0-A: cold uncorroborated TinyOri never drives k >= 7, while corroborated sev==True still works."""
    svf_cor = np.zeros(9, dtype=np.float64)
    svf_mask = np.zeros(9, dtype=np.bool_)
    svf_ni = np.zeros(9, dtype=np.float64)
    svf_tni = np.zeros(9, dtype=np.float64)
    svf_eok = np.zeros(9, dtype=np.bool_)
    svf_dnet = np.zeros(9, dtype=np.float64)
    svf_ecal = np.full(9, 400.0, dtype=np.float64)
    svf_etst = np.full(9, 400.0, dtype=np.float64)
    svf_er = np.full(9, 0.96, dtype=np.float64)

    # Strong TinyOri arm predictions (+24 deg L_UA, -28 deg R_UA), zero SVF4 on arms (sev[7]=sev[8]=False)
    ori_obs = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 24.0, -28.0], dtype=np.float64)
    ori_zf = ori_obs.copy()
    ori_mzf = np.array([True] * 9, dtype=np.bool_)
    ori_rsig = np.full(8, 3.0, dtype=np.float64)
    ori_act = np.array([True] * 9, dtype=np.bool_)
    rec_veto = np.zeros(9, dtype=np.bool_)
    eopp = np.zeros(9, dtype=np.bool_)
    app_yaw = np.zeros(9, dtype=np.float64)

    # 1. Graph-solved path with active body SVF4 (band=True) but cold arms (sev[7]=sev[8]=False)
    svf_mask[2] = True
    svf_ni[2] = 400.0
    svf_tni[2] = 400.0
    _, fs_g, ms_g, _ = ahr_mod.fuse_unified_factor_graph_njit(
        svf_cor, svf_mask, svf_ni, svf_tni,
        400.0, 400.0, 0.96, True,
        svf_eok, svf_dnet, svf_ecal, svf_etst, svf_er, False, 0.0,
        ori_obs, ori_zf, ori_mzf, ori_rsig, 3.0, ori_act,
        1.0, 0.60, 0.60, True, rec_veto,
        10.0, eopp, False, False, False, app_yaw, False, True,
    )
    assert abs(float(fs_g[7])) < 1e-9 and not bool(ms_g[7])
    assert abs(float(fs_g[8])) < 1e-9 and not bool(ms_g[8])

    # 2. Graph-solved high-accel out-of-band path (tst_ac > 1.25): relative TinyOri edge must also skip cold k >= 7
    _, fs_hi, ms_hi, _ = ahr_mod.fuse_unified_factor_graph_njit(
        svf_cor, svf_mask, svf_ni, svf_tni,
        400.0, 400.0, 0.96, True,
        svf_eok, svf_dnet, svf_ecal, svf_etst, svf_er, False, 0.0,
        ori_obs, ori_zf, ori_mzf, ori_rsig, 3.0, ori_act,
        1.0, 0.60, 1.80, True, rec_veto,
        10.0, eopp, False, False, False, app_yaw, False, True,
    )
    assert abs(float(fs_hi[7])) < 1e-9 and not bool(ms_hi[7])
    assert abs(float(fs_hi[8])) < 1e-9 and not bool(ms_hi[8])

    # 3. Non-graph fallback path (svf_graph_solved=False): _compute_ori_fallback_safe holds arm yaw unchanged
    app_hold = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.5, -4.2], dtype=np.float64)
    _, fs_ng, _, _ = ahr_mod.fuse_unified_factor_graph_njit(
        svf_cor, svf_mask, svf_ni, svf_tni,
        400.0, 400.0, 0.96, False,
        svf_eok, svf_dnet, svf_ecal, svf_etst, svf_er, False, 0.0,
        ori_obs, ori_zf, ori_mzf, ori_rsig, 3.0, ori_act,
        1.0, 0.60, 0.60, True, rec_veto,
        10.0, eopp, False, False, False, app_hold, False, True,
    )
    assert abs(float(fs_ng[7]) - 6.5) < 1e-9
    assert abs(float(fs_ng[8]) - (-4.2)) < 1e-9

    # 4. Corroborated arm (sev[7]=True, sev[8]=True with matching SVF4 + TinyOri): still fuses cleanly!
    svf_cor_c = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 22.0, -24.0], dtype=np.float64)
    svf_mask_c = np.array([False, False, True, False, False, False, False, True, True], dtype=np.bool_)
    svf_ni_c = np.array([0.0, 0.0, 400.0, 0.0, 0.0, 0.0, 0.0, 420.0, 420.0], dtype=np.float64)
    svf_tni_c = svf_ni_c.copy()
    svf_eok_c = np.zeros(9, dtype=np.bool_)
    svf_eok_c[6] = True
    svf_eok_c[7] = True
    svf_dnet_c = np.zeros(9, dtype=np.float64)
    svf_dnet_c[6] = 22.0 * DEG_TO_RAD
    svf_dnet_c[7] = -24.0 * DEG_TO_RAD
    _, fs_cor, ms_cor, _ = ahr_mod.fuse_unified_factor_graph_njit(
        svf_cor_c, svf_mask_c, svf_ni_c, svf_tni_c,
        400.0, 400.0, 0.96, True,
        svf_eok_c, svf_dnet_c, svf_ecal, svf_etst, svf_er, False, 0.0,
        ori_obs, ori_zf, ori_mzf, ori_rsig, 3.0, ori_act,
        1.0, 0.60, 0.60, True, rec_veto,
        10.0, eopp, False, False, False, app_yaw, False, True,
    )
    assert bool(ms_cor[7]) and float(fs_cor[7]) > 15.0
    assert bool(ms_cor[8]) and float(fs_cor[8]) < -15.0


def test_subsystem1_live_unthrottled_slew_and_confidence_boost() -> None:
    """Verify live unthrottled 0.500 deg/s floor and smooth c_sig (4.5..10.0) x c_z (2.0..5.0) boost."""
    # Documented production physical constants
    assert abs(ahr_mod.ARM_PERSIST_Q_DEG_SQRT_S - 0.70) < 1e-12
    assert abs(ahr_mod.ARM_PERSIST_SIG_HALF_DEG - 12.0) < 1e-12
    assert abs(ahr_mod.ARM_SLEW_BOOST_MAX - 2.5) < 1e-12
    assert abs(ahr_mod.ARM_SLEW_SIG_LO_DEG - 4.5) < 1e-12
    assert abs(ahr_mod.ARM_SLEW_SIG_HI_DEG - 10.0) < 1e-12
    assert abs(ahr_mod.ARM_SLEW_Z_LO - 2.0) < 1e-12
    assert abs(ahr_mod.ARM_SLEW_Z_HI - 5.0) < 1e-12

    # 1. Live lagged bg_tpub_sec=80 at now_sec=100, sig=10.0 deg (c_sig == 0.0): exact 0.500 deg/s!
    ot_zero9 = np.zeros(9, dtype=np.float64)
    ahr10 = _make_live_ahr()
    psi9_10, obs9_10, sig9_10, me9_10, lsp81_10 = _make_bg_inputs(psi_r=25.0, sig_r=10.0)
    ok10 = ahr_mod.ahr_step_bg_fusion_njit(
        ahr10, True, 1, 10, 2, 80.0, psi9_10, obs9_10, sig9_10, me9_10, ot_zero9, lsp81_10, 100.0, 0.1, 1,
    )
    assert ok10 is True
    assert abs(float(ahr10.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]) - 100.0) < 1e-12
    assert abs(float(ahr10.f64[ahr_mod.AHR_F_ARM_TGT_VAR0_R]) - 100.0) < 1e-12
    assert abs(abs(float(ahr10.bg_delta[8])) - 0.05) < 1e-9

    # Inter-solve 200 Hz tick (dt=0.005 s < 0.019 s) refreshes TPUB to now_sec and keeps exact 0.500 deg/s
    prev10 = float(ahr10.bg_delta[8])
    ok_mid = ahr_mod.ahr_step_bg_fusion_njit(
        ahr10, True, 1, 10, 2, 80.0, psi9_10, obs9_10, sig9_10, me9_10, ot_zero9, lsp81_10, 100.005, 0.005, 1,
    )
    assert ok_mid is True
    assert abs(float(ahr10.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]) - 100.005) < 1e-12
    assert abs((float(ahr10.bg_delta[8]) - prev10) - 0.0025) < 1e-9

    # 2. Low-z tight error (psi=5.0 deg, sig=4.0 deg -> z=1.25 <= 2.0 -> c_z == 0.0): exact unboosted slew (<= 0.5 deg/s)
    ahr_loz = _make_live_ahr()
    psi9_lz, obs9_lz, sig9_lz, me9_lz, lsp81_lz = _make_bg_inputs(psi_r=5.0, sig_r=4.0)
    ok_lz = ahr_mod.ahr_step_bg_fusion_njit(
        ahr_loz, True, 1, 10, 2, 80.0, psi9_lz, obs9_lz, sig9_lz, me9_lz, ot_zero9, lsp81_lz, 100.0, 0.1, 1,
    )
    assert ok_lz is True
    assert abs(abs(float(ahr_loz.bg_delta[8])) - 0.05) < 1e-9

    # 3. Moderate confidence high-z (psi=25.0 deg, sig=9.0 deg -> c_sig > 0, z=2.78 > 2.0): mild boost > 0.500 deg/s
    ahr9 = _make_live_ahr()
    psi9_9, obs9_9, sig9_9, me9_9, lsp81_9 = _make_bg_inputs(psi_r=25.0, sig_r=9.0)
    ok9 = ahr_mod.ahr_step_bg_fusion_njit(
        ahr9, True, 1, 10, 2, 80.0, psi9_9, obs9_9, sig9_9, me9_9, ot_zero9, lsp81_9, 100.0, 0.1, 1,
    )
    assert ok9 is True
    step_9 = abs(float(ahr9.bg_delta[8]))
    assert 0.05 + 1e-4 < step_9 < 0.175

    # 4. Tight high-z error (psi=25.0 deg, sig=3.5 deg -> c_sig=1.0, z=7.14 >= 5.0 -> gain=3.5 -> 1.75 deg/s)
    ahr_hi = _make_live_ahr()
    psi9_hi, obs9_hi, sig9_hi, me9_hi, lsp81_hi = _make_bg_inputs(psi_r=25.0, sig_r=3.5)
    ok_hi = ahr_mod.ahr_step_bg_fusion_njit(
        ahr_hi, True, 1, 10, 2, 80.0, psi9_hi, obs9_hi, sig9_hi, me9_hi, ot_zero9, lsp81_hi, 100.0, 0.1, 1,
    )
    assert ok_hi is True
    assert abs(float(ahr_hi.f64[ahr_mod.AHR_F_ARM_TGT_VAR0_R]) - 12.25) < 1e-6
    step_hi = abs(float(ahr_hi.bg_delta[8]))
    assert step_hi > 0.14
    assert step_hi <= 0.175 + 1e-6
    assert step_hi > step_9


def test_subsystem1_state_space_persistence_long_gap_deceleration() -> None:
    """Verify >120 s & >600 s persistence with smooth diffusion deceleration (no 90 s TTL, no 0.25 deg stop)."""
    ot_zero9 = np.zeros(9, dtype=np.float64)
    ahr = _make_live_ahr()
    psi9, obs9, sig9, me9, lsp81 = _make_bg_inputs(psi_r=25.0, sig_r=3.5)
    assert ahr_mod.ahr_step_bg_fusion_njit(
        ahr, True, 1, 10, 2, 100.0, psi9, obs9, sig9, me9, ot_zero9, lsp81, 100.0, 0.1, 1,
    ) is True
    assert ahr.arm_ctrl_anchored[1]

    # Drop bg_arm_mask=0 and force bok=False (body inactive); coast past 120 s (> 90 s!)
    ahr.u8[ahr_mod.AHR_U_LAST_SVF_BAND_OK] = 0
    prev_120 = float(ahr.bg_delta[8])
    ok_120 = ahr_mod.ahr_step_bg_fusion_njit(
        ahr, True, 1, 11, 0, 100.0, psi9, obs9, sig9, me9, ot_zero9, lsp81, 220.0, 0.2, 1,
    )
    assert ok_120 is True
    step_120 = float(ahr.bg_delta[8]) - prev_120
    assert step_120 > 0.01
    assert not bool(ahr.b9[ahr_mod.AHR_B_BG_ANCHORED, 2])

    # Coast past 600 s: still strictly positive, smoothly decelerated by w_pers = sh2 / (sh2 + q^2 * dt)
    prev_600 = float(ahr.bg_delta[8])
    ok_600 = ahr_mod.ahr_step_bg_fusion_njit(
        ahr, True, 1, 11, 0, 100.0, psi9, obs9, sig9, me9, ot_zero9, lsp81, 700.0, 0.2, 1,
    )
    assert ok_600 is True
    step_600 = float(ahr.bg_delta[8]) - prev_600
    assert 0.0 < step_600 < step_120

    # Zero 0.25 deg stop cliff: small 0.15 deg residual still converges smoothly during coasting
    ahr.bg_delta[8] = float(ahr.bg_delta_tgt[8]) - 0.15
    prev_small = float(ahr.bg_delta[8])
    ok_small = ahr_mod.ahr_step_bg_fusion_njit(
        ahr, True, 1, 11, 0, 100.0, psi9, obs9, sig9, me9, ot_zero9, lsp81, 700.2, 0.2, 1,
    )
    assert ok_small is True
    assert float(ahr.bg_delta[8]) > prev_small + 1e-4


def test_subsystem1_cancellation_and_quiet_torso_survival() -> None:
    """Verify quiet-torso obs[2]==0 survival (sig<=15) and clean cancellation on all invalidation events."""
    ot_zero9 = np.zeros(9, dtype=np.float64)
    psi9, obs9, sig9, me9, lsp81 = _make_bg_inputs(psi_r=20.0, sig_r=4.0)

    def _seed_persisted_ahr() -> ahr_mod.AhrState:
        a = _make_live_ahr()
        assert ahr_mod.ahr_step_bg_fusion_njit(
            a, True, 1, 10, 2, 90.0, psi9, obs9, sig9, me9, ot_zero9, lsp81, 100.0, 0.1, 1,
        ) is True
        a.u8[ahr_mod.AHR_U_LAST_SVF_BAND_OK] = 0  # isolate arm persistence from body fusion
        return a

    # 1. Transient quiet-torso obs[2] == OBS_UNOBSERVABLE with sig[2] = 6.0 <= 15.0:
    #    survives, rejects brand-new arm target (aok=False), and continues slewing toward 20.0 deg
    ahr_q = _seed_persisted_ahr()
    obs9_q = obs9.copy()
    obs9_q[2] = ahr_mod.OBS_UNOBSERVABLE
    sig9_q = sig9.copy()
    sig9_q[2] = 6.0
    psi9_new = psi9.copy()
    psi9_new[8] = 5.0
    prev_q = float(ahr_q.bg_delta[8])
    for step_i in range(5):
        assert ahr_mod.ahr_step_bg_fusion_njit(
            ahr_q, True, 1, 11, 2, 95.0, psi9_new, obs9_q, sig9_q, me9, ot_zero9, lsp81, 100.2 + step_i * 0.2, 0.2, 1,
        ) is True
    assert math.isfinite(float(ahr_q.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))
    assert abs(float(ahr_q.bg_delta_tgt[8]) - 20.0) < 1e-6
    assert float(ahr_q.bg_delta[8]) > prev_q + 0.4

    # 2. Truly lost chest (sig[2] = 18.0 > 15.0) cancels cleanly
    sig9_lost = sig9_q.copy()
    sig9_lost[2] = 18.0
    assert ahr_mod.ahr_step_bg_fusion_njit(
        ahr_q, True, 1, 12, 0, 95.0, psi9, obs9_q, sig9_lost, me9, ot_zero9, lsp81, 102.0, 0.1, 1,
    ) is False
    assert math.isnan(float(ahr_q.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))
    assert math.isnan(float(ahr_q.f64[ahr_mod.AHR_F_ARM_TGT_VAR0_R]))

    # 3. Diverged observed chest (|psi_ch - applied_deg[2]| > 35.0) cancels cleanly
    ahr_div = _seed_persisted_ahr()
    psi9_div = psi9.copy()
    psi9_div[2] = 45.0
    prev_div = float(ahr_div.bg_delta[8])
    assert ahr_mod.ahr_step_bg_fusion_njit(
        ahr_div, True, 1, 11, 0, 95.0, psi9_div, obs9, sig9, me9, ot_zero9, lsp81, 101.0, 0.1, 1,
    ) is False
    assert float(ahr_div.bg_delta[8]) == prev_div
    assert math.isnan(float(ahr_div.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))

    # 4. Sitting cancels cleanly
    ahr_sit = _seed_persisted_ahr()
    ahr_sit.u8[ahr_mod.AHR_U_WAS_SEATED] = 1
    assert ahr_mod.ahr_step_bg_fusion_njit(
        ahr_sit, True, 1, 11, 0, 95.0, psi9, obs9, sig9, me9, ot_zero9, lsp81, 101.0, 0.1, 1,
    ) is False
    assert math.isnan(float(ahr_sit.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))

    # 5. Pause cancels cleanly
    ahr_p = _seed_persisted_ahr()
    ahr_mod.ahr_set_paused_for_tracking_njit(ahr_p, True)
    assert math.isnan(float(ahr_p.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))
    assert math.isnan(float(ahr_p.f64[ahr_mod.AHR_F_ARM_TGT_VAR0_R]))

    # 6. Full reset cancels cleanly
    ahr_r = _seed_persisted_ahr()
    ahr_mod.ahr_reset_full_njit(ahr_r)
    assert math.isnan(float(ahr_r.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))
    assert math.isnan(float(ahr_r.f64[ahr_mod.AHR_F_ARM_TGT_VAR0_R]))

    # 7. Arm disconnect & optical arm cancel cleanly
    ahr_dc = _seed_persisted_ahr()
    ahr_dc.u8[ahr_mod.AHR_U_HAS_RIGHT_ARM] = 0
    assert ahr_mod.ahr_step_bg_fusion_njit(
        ahr_dc, True, 1, 11, 0, 95.0, psi9, obs9, sig9, me9, ot_zero9, lsp81, 101.0, 0.1, 1,
    ) is False
    assert math.isnan(float(ahr_dc.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))

    ahr_opt = _seed_persisted_ahr()
    ahr_opt.i64[ahr_mod.AHR_I_OPTICAL_6DOF_MASK] = 1 << 8
    assert ahr_mod.ahr_step_bg_fusion_njit(
        ahr_opt, True, 1, 11, 0, 95.0, psi9, obs9, sig9, me9, ot_zero9, lsp81, 101.0, 0.1, 1,
    ) is False
    assert math.isnan(float(ahr_opt.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))

    # 8. HMD stabilizing / off-head cancel cleanly
    ahr_hmd = _seed_persisted_ahr()
    ahr_hmd.u8[ahr_mod.AHR_U_HMD_STABILIZING] = 1
    assert ahr_mod.ahr_step_bg_fusion_njit(
        ahr_hmd, True, 1, 11, 0, 95.0, psi9, obs9, sig9, me9, ot_zero9, lsp81, 101.0, 0.1, 1,
    ) is False
    assert math.isnan(float(ahr_hmd.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))


def test_fix_a_pure_ch1_exiting_prior_isolation_clear_and_arena_abi() -> None:
    """Verify Fix A pure-Ch1 exiting prior across m_val=1 with zero Ch2 feedback, clean clear, and 0 B Arena growth."""
    from shark_py.tests.test_arm_ch1_schur_guard import _quat_from_y_axis

    # 1. Arena exactBytes() == 6,800,277 B (<= 6.50 MiB, 0 B net growth) & Seam ABI match
    arena = bgref._Arena()
    assert arena.exactBytes() == 6_800_277
    assert arena.exactBytes() <= bgref.MAX_ARENA_BYTES
    assert arena.exactBytes() <= int(6.50 * 1024 * 1024)

    bg_abi = bgref.make_bgref_state()
    assert bg_abi.solve_f64.shape == (16,)
    assert bg_abi.arena_work_f64.shape == (1465,)
    assert bg_abi.arena_work_i32.shape == (16,)
    assert bg_abi.arena_work_bool.shape == (116,)
    bg_ptrs, _ = seam_abi.pack_namedtuple_ptrs(bg_abi, seam_abi.BG_STATE_SPEC, n_dynamic_tail=2)
    assert len(bg_ptrs) == seam_abi.BG_PTRS_LEN

    ahr_abi = ahr_mod.make_ahr_state(has_net=True)
    assert ahr_abi.f64.shape == (25,)
    ahr_tail = seam_abi.AHR_PTRS_LEN - len(seam_abi.AHR_STATE_SPEC)
    ahr_ptrs, _ = seam_abi.pack_namedtuple_ptrs(ahr_abi, seam_abi.AHR_STATE_SPEC, n_dynamic_tail=ahr_tail)
    assert len(ahr_ptrs) == seam_abi.AHR_PTRS_LEN

    # 2. With m_val=1.0 and only 1 active Ch1 bin: pure-Ch1 exiting prior at +15 deg enables Pass 1
    #    and stays completely isolated from a deliberately shifted -35 deg joint Ch1+Ch2 prior!
    bg = bgref.make_bgref_state()
    side = 1
    asl = 7 + side
    l_ua, l_la, d_true = 0.28, 0.265, 0.36
    dt = 0.02
    n_fr = int(round(32.0 / dt))  # 4 bins; only bin 0 raised (Ch1), bins 1..3 hanging (Ch2-only)
    bones = bg.priors_f64[bgref.PR_BONES_SNAP : bgref.PR_BONES_SNAP + 13]
    bones[:] = 0.0
    bones[bgref.BONE_UARM_LEN] = l_ua
    bones[bgref.BONE_LARM_LEN] = l_la
    bg.solve_u8[bgref.BG_SU_RUN_ARM_FIX_B] = 1
    bg.solve_u8[bgref.BG_SU_WARM_START] = 1
    bg.solve_f64[bgref.BG_SF_SOLVE_STRIDE_S] = 15.0
    bg.solve_f64[bgref.BG_SF_SNAP_LAST_EXITED_T_SEC] = -1e9
    bg.arena_work_f64[bgref.WK_ARM_CH2_EN] = 1.0
    bg.arena_work_f64[bgref.WK_ARM_CH2_M_RAD + side] = 0.0
    bg.arena_work_f64[bgref.WK_ARM_CH2_M_VALID + side] = 1.0
    bg.arena_work_f64[bgref.WK_ARM_CH2_M_N + side] = 2.0
    bg.arena_work_f64[bgref.WK_ARM_CH2_M_T + side] = 0.0

    bg.arena_seg_bool[1, 0] = True
    bg.arena_seg_bool[0, 0] = False
    bg.arena_seg_i32[0, 0] = 0
    bg.arena_seg_i32[1, 0] = n_fr
    bg.arena_seg_i32[2, 0] = 1
    bg.arena_seg_i32[3, 0] = 0
    bg.arena_seg_i32[6, 0] = 0
    bg.arena_seg_f64[0, 0] = 0.0
    bg.arena_seg_f64[1, 0] = (n_fr - 1) * dt
    bg.arena_seg_f64[2, 0] = dt

    ml = int(math.floor(((n_fr - 1) * dt) / 0.5)) + 1
    bg.arena_seg_i32[4, 0] = 0
    bg.arena_seg_i32[5, 0] = ml
    for lm in range(ml):
        bg.arena_grid_tg[lm] = lm * 0.5
        bg.arena_grid_byte[lm * bgref.GRID_BYTE_STRIDE + bgref.GB_OBSST + 2] = np.uint8(bgref.OBS_OBSERVED)
        bg.arena_grid_diag32[lm * bgref.GRID_DIAG32_STRIDE + bgref.GD_SIGSM + 2] = np.float32(2.0)
        bg.arena_grid_vec64[lm * bgref.GRID_VEC64_STRIDE + bgref.GV_THSM + 2] = 0.0

    req_flags = np.uint32(bgref.RFLAG_HAS_R_ARM | bgref.RFLAG_RHAND_OK | (1 << asl) | (1 << 2))
    sh_y = 1.70
    psi_rad = math.radians(15.0)
    for i in range(n_fr):
        t_s = i * dt
        bg.snap_t[i] = t_s
        bg.snap_rc[i] = 1
        bg.snap_flags[i] = req_flags
        bg.arena_seg_flags[i] = np.uint8(0)
        bg.snap_hp[i * 3 + 1] = np.float32(sh_y)
        tilt_deg = 38.0 if t_s < 8.0 else 8.0
        s_th = math.sin(math.radians(tilt_deg))
        c_th = math.cos(math.radians(tilt_deg))
        alpha = 0.45 * math.sin(2.0 * math.pi * 0.35 * t_s)
        u_i = 0.12 + 0.06 * math.cos(2.0 * math.pi * 0.21 * t_s)
        ti = 0.04 + 0.10 * math.sqrt(2.0) * math.sin(2.0 * math.pi * 0.29 * t_s)
        ca, sa = math.cos(alpha), math.sin(alpha)
        am = alpha + psi_rad
        qx, qy, qz = _quat_from_y_axis(s_th * math.cos(am), c_th, s_th * math.sin(am))
        bg.snap_q3[i * 27 + asl * 3 + 0] = np.float32(qx)
        bg.snap_q3[i * 27 + asl * 3 + 1] = np.float32(qy)
        bg.snap_q3[i * 27 + asl * 3 + 2] = np.float32(qz)
        if tilt_deg > 25.0:
            hr_r = -u_i / s_th
            hr_t = -ti / s_th
            rem2 = max(1e-6, d_true * d_true - (hr_r + l_ua * s_th) ** 2 - hr_t * hr_t)
            hr_y = -l_ua * c_th + math.sqrt(rem2)
            bg.snap_hand[i * 6 + 3 + 0] = np.float32(hr_r * ca - hr_t * sa)
            bg.snap_hand[i * 6 + 3 + 1] = np.float32(sh_y + hr_y)
            bg.snap_hand[i * 6 + 3 + 2] = np.float32(hr_r * sa + hr_t * ca)
        else:
            ex = -l_ua * s_th * math.cos(am)
            ey = -l_ua * c_th
            ez = -l_ua * s_th * math.sin(am)
            bg.snap_hand[i * 6 + 3 + 0] = np.float32(ex + 0.05 * math.sin(2.0 * t_s))
            bg.snap_hand[i * 6 + 3 + 1] = np.float32(sh_y + ey + 0.05)
            bg.snap_hand[i * 6 + 3 + 2] = np.float32(ez + d_true * 0.95)

    s0_k = side * bgref.ARM_HMM_K
    sig_r = math.radians(4.0)
    lp_ch1 = -0.5 * ((np.array([float(wrap_deg(math.degrees(p) - 15.0)) * DEG_TO_RAD for p in bgref.ARM_HMM_PHI])) / sig_r) ** 2
    lp_ch1 -= float(np.max(lp_ch1)) + math.log(float(np.sum(np.exp(lp_ch1 - float(np.max(lp_ch1))))))
    lp_joint = -0.5 * ((np.array([float(wrap_deg(math.degrees(p) + 35.0)) * DEG_TO_RAD for p in bgref.ARM_HMM_PHI])) / sig_r) ** 2
    lp_joint -= float(np.max(lp_joint)) + math.log(float(np.sum(np.exp(lp_joint - float(np.max(lp_joint))))))

    bg.arena_work_f64[bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k : bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k + bgref.ARM_HMM_K] = lp_ch1
    bg.arena_work_bool[bgref.WKB_ARM_PRIOR_V_CH1 + side] = True
    bg.arena_work_i32[bgref.WKI_ARM_PRIOR_RC_CH1 + side] = 1
    bg.arena_work_f64[bgref.WK_ARM_PRIOR_T_CH1 + side] = 0.0

    bg.arena_work_f64[bgref.WK_LOG_P_EXIT_ARM + s0_k : bgref.WK_LOG_P_EXIT_ARM + s0_k + bgref.ARM_HMM_K] = lp_joint
    bg.arena_work_bool[bgref.WKB_ARM_PRIOR_V + side] = True
    bg.arena_work_i32[bgref.WKI_ARM_PRIOR_RC + side] = 1
    bg.arena_work_f64[bgref.WK_ARM_PRIOR_T + side] = 0.0

    t_end = (n_fr - 1) * dt
    bgref._bgref_run_arm_hmm_njit(
        bg, 0, 1, 0, t_end, 10.0, 15.0, True, False, True, np.zeros(9), np.zeros(9),
    )
    assert bool(bg.arena_work_bool[bgref.WKB_ARM_CAND_V_CH1 + side]) is True
    assert int(bg.arena_work_i32[bgref.WKI_ARM_CAND_RC_CH1 + side]) == 1
    assert float(bg.arena_work_f64[bgref.WK_ARM_CAND_T_CH1 + side]) > 0.0
    cand_ch1 = bg.arena_grid_locw[bgref.LOCW_ARM_CAND_LOGP_CH1 + s0_k : bgref.LOCW_ARM_CAND_LOGP_CH1 + s0_k + bgref.ARM_HMM_K]
    peak_ch1_deg = math.degrees(float(bgref.ARM_HMM_PHI[int(np.argmax(cand_ch1))]))
    assert abs(float(wrap_deg(peak_ch1_deg - 15.0))) < 4.5, f"Ch1 prior contaminated: peak={peak_ch1_deg:.2f} deg"

    # 3. Clearing via both njit and Python Arena helpers wipes pure-Ch1 PRIOR state cleanly
    #    while preserving CAND_*_CH1 so m_clr_e commit can promote freshly solved post-reset candidates
    bgref._bgref_clear_arm_priors_njit(bg)
    assert not bool(np.any(bg.arena_work_bool[bgref.WKB_ARM_PRIOR_V_CH1 : bgref.WKB_ARM_PRIOR_V_CH1 + 2]))
    assert bool(bg.arena_work_bool[bgref.WKB_ARM_CAND_V_CH1 + side]) is True
    assert int(bg.arena_work_i32[bgref.WKI_ARM_CAND_RC_CH1 + side]) == 1
    assert float(bg.arena_work_f64[bgref.WK_ARM_CAND_T_CH1 + side]) > 0.0
    assert np.all(bg.arena_work_i32[bgref.WKI_ARM_PRIOR_RC_CH1 : bgref.WKI_ARM_PRIOR_RC_CH1 + 2] == -1)
    assert np.all(bg.arena_work_f64[bgref.WK_ARM_PRIOR_T_CH1 : bgref.WK_ARM_PRIOR_T_CH1 + 2] == 0.0)
    assert float(np.max(np.abs(bg.arena_work_f64[bgref.WK_LOG_P_EXIT_ARM_CH1 : bgref.WK_LOG_P_EXIT_ARM_CH1 + 2 * bgref.ARM_HMM_K]))) == 0.0

    arena.logPExitArmCh1[:] = -1.5
    arena.armPriorValidCh1[:] = True
    arena.armPriorRcCh1[:] = 7
    arena.armPriorTSecCh1[:] = 123.0
    arena.armCandValidCh1[side] = True
    arena.armCandRcCh1[side] = 9
    arena.armCandTSecCh1[side] = 456.0
    bgref.BackgroundReferenceEstimator._clear_arm_priors(arena)
    assert not bool(np.any(arena.armPriorValidCh1))
    assert np.all(arena.armPriorRcCh1 == -1)
    assert np.all(arena.armPriorTSecCh1 == 0.0)
    assert float(np.max(np.abs(arena.logPExitArmCh1))) == 0.0
    assert bool(arena.armCandValidCh1[side]) is True
    assert int(arena.armCandRcCh1[side]) == 9
    assert float(arena.armCandTSecCh1[side]) == 456.0


def test_p2_c_slimebin_feeder_steamvr_disconnect_hand_fallback() -> None:
    """Verify P2-C: when meta reports HEAD disconnected, frame-active hands promote onto skel_trackers."""
    hdr = sf_mod.SlimeHr1Header("SLIMEHR1", 1, sf_mod.SLIMEHR1_RECORD_BYTES, 3, 9, 7, 0)
    recs = np.zeros(4, dtype=sf_mod.SLIMEHR1_REC_DTYPE)
    prescan = sf_mod.SlimebinPrescan(
        n_total=4,
        t0_ns=0,
        t_last_ns=15_000_000,
        duration_s=0.015,
        any_l_hand_conn=True,
        any_r_hand_conn=True,
        meta_l_hand_conn=False,
        meta_r_hand_conn=False,
        seg_psi={},
        transitions=[],
    )

    # Case A: SteamVR disconnected at capture start (HEAD connected=False in nativeDevices) -> hands join skel_trackers
    meta_disc = {
        "nativeDevices": [
            {"role": "HEAD", "slot": 0, "connected": False},
            {"role": "LEFT_HAND", "slot": 1, "connected": False},
            {"role": "RIGHT_HAND", "slot": 2, "connected": False},
        ],
    }
    rec_disc = sf_mod.SlimebinRecording(Path("synthetic_disc.slimebin"), hdr, recs, meta_disc, [], {}, prescan)
    feeder_disc = sf_mod.SlimebinFeeder(rec_disc, layout=9)
    skel_d, unass_d, _ = feeder_disc.create_trackers()
    skel_names_d = {t.name for t in skel_d}
    assert "LEFT_HAND" in skel_names_d and "RIGHT_HAND" in skel_names_d
    assert len(unass_d) == 0

    # Case B: Normal SteamVR connected at capture start (HEAD connected=True) -> meta-unassigned hands stay unassigned
    meta_conn = {
        "nativeDevices": [
            {"role": "HEAD", "slot": 0, "connected": True},
            {"role": "LEFT_HAND", "slot": 1, "connected": False},
            {"role": "RIGHT_HAND", "slot": 2, "connected": False},
        ],
    }
    rec_conn = sf_mod.SlimebinRecording(Path("synthetic_conn.slimebin"), hdr, recs, meta_conn, [], {}, prescan)
    feeder_conn = sf_mod.SlimebinFeeder(rec_conn, layout=9)
    skel_c, unass_c, _ = feeder_conn.create_trackers()
    skel_names_c = {t.name for t in skel_c}
    unass_names_c = {t.name for t in unass_c}
    assert "LEFT_HAND" not in skel_names_c and "RIGHT_HAND" not in skel_names_c
    assert unass_names_c == {"LEFT_HAND", "RIGHT_HAND"}


def _circular_std_deg_from_logp(logp: np.ndarray) -> float:
    lp = np.asarray(logp, dtype=np.float64)
    p = np.exp(lp - float(np.max(lp)))
    p /= float(np.sum(p))
    r = math.hypot(float(np.sum(p * bgref.ARM_HMM_COS)), float(np.sum(p * bgref.ARM_HMM_SIN)))
    r = min(max(r, 1e-12), 1.0 - 1e-15)
    return math.degrees(math.sqrt(-2.0 * math.log(r)))


def _make_gaussian_logp(center_deg: float, sigma_deg: float) -> np.ndarray:
    sig_r = math.radians(sigma_deg)
    diff = np.array(
        [float(wrap_deg(math.degrees(p) - center_deg)) * DEG_TO_RAD for p in bgref.ARM_HMM_PHI],
        dtype=np.float64,
    )
    lp = -0.5 * (diff / sig_r) ** 2
    mx = float(np.max(lp))
    return lp - (mx + math.log(float(np.sum(np.exp(lp - mx)))))


def _setup_synthetic_arm_window(
    *,
    n_fr: int = 1600,
    dt: float = 0.02,
    side: int = 1,
    raised_until_s: float = 8.0,
    swap_after_s: float = 1e9,
    hotplug_at_s: float = -1.0,
    m_val: float = 1.0,
    psi_deg: float = 15.0,
) -> bgref.BgRefState:
    """Build a synthetic single-segment BgRefState snapshot for Fix A HMM/commit tests."""
    from shark_py.tests.test_arm_ch1_schur_guard import _quat_from_y_axis

    bg = bgref.make_bgref_state()
    asl = 7 + side
    l_ua, l_la, d_true = 0.28, 0.265, 0.36
    bones = bg.priors_f64[bgref.PR_BONES_SNAP : bgref.PR_BONES_SNAP + 13]
    bones[:] = 0.0
    bones[bgref.BONE_HEAD_SHIFT] = 0.06
    bones[bgref.BONE_NECK_LEN] = 0.10
    bones[bgref.BONE_HIP_LEN] = 0.05
    bones[bgref.BONE_WAIST_LEN] = 0.18
    bones[bgref.BONE_L_CH] = 0.40
    bones[bgref.BONE_ULEG_LEN] = 0.42
    bones[bgref.BONE_LLEG_LEN] = 0.48
    bones[bgref.BONE_HIPS_W] = 0.26
    bones[bgref.BONE_SH_W] = 0.35
    bones[bgref.BONE_SH_DIST] = 0.08
    bones[bgref.BONE_UARM_LEN] = l_ua
    bones[bgref.BONE_LARM_LEN] = l_la
    bones[bgref.BONE_EXP_H] = 1.70
    bg.ing_f64[bgref.ING_BONES : bgref.ING_BONES + 13] = bones
    bg.priors_f64[bgref.PR_U_CH_NOM_SNAP : bgref.PR_U_CH_NOM_SNAP + 3] = (0.0, 0.30, 0.0)

    bg.solve_u8[bgref.BG_SU_RUN_ARM_FIX_B] = 1
    bg.solve_u8[bgref.BG_SU_WARM_START] = 1
    bg.solve_u8[bgref.BG_SU_RUN_MOUNTING] = 0
    bg.solve_f64[bgref.BG_SF_SOLVE_STRIDE_S] = 15.0
    bg.solve_f64[bgref.BG_SF_LAG_S] = 10.0
    bg.solve_f64[bgref.BG_SF_SNAP_LAST_EXITED_T_SEC] = -1e9
    bg.solve_f64[bgref.BG_SF_CAUSAL_STAND_Y] = 1.70
    bg.solve_f64[bgref.BG_SF_SNAP_CAUSAL_Y] = 1.70
    bg.arena_work_f64[bgref.WK_ARM_CH2_EN] = 1.0
    bg.arena_work_f64[bgref.WK_ARM_CH2_M_RAD + side] = 0.0
    bg.arena_work_f64[bgref.WK_ARM_CH2_M_VALID + side] = m_val
    bg.arena_work_f64[bgref.WK_ARM_CH2_M_N + side] = 2.0 if m_val > 0.5 else 0.0
    bg.arena_work_f64[bgref.WK_ARM_CH2_M_T + side] = 0.0 if m_val > 0.5 else -1e9

    bg.arena_seg_bool[1, 0] = True
    bg.arena_seg_bool[0, 0] = False
    bg.arena_seg_i32[0, 0] = 0
    bg.arena_seg_i32[1, 0] = n_fr
    bg.arena_seg_i32[2, 0] = 1
    bg.arena_seg_i32[3, 0] = 0
    bg.arena_seg_i32[6, 0] = 0
    bg.arena_seg_f64[0, 0] = 0.0
    bg.arena_seg_f64[1, 0] = (n_fr - 1) * dt
    bg.arena_seg_f64[2, 0] = dt

    ml = int(math.floor(((n_fr - 1) * dt) / 0.5)) + 1
    bg.arena_seg_i32[4, 0] = 0
    bg.arena_seg_i32[5, 0] = ml
    for lm in range(ml):
        bg.arena_grid_tg[lm] = lm * 0.5
        bg.arena_grid_byte[lm * bgref.GRID_BYTE_STRIDE + bgref.GB_OBSST + 2] = np.uint8(bgref.OBS_OBSERVED)
        bg.arena_grid_diag32[lm * bgref.GRID_DIAG32_STRIDE + bgref.GD_SIGSM + 2] = np.float32(2.0)
        bg.arena_grid_vec64[lm * bgref.GRID_VEC64_STRIDE + bgref.GV_THSM + 2] = 0.0

    base_flags = (
        bgref.RFLAG_NAT_OK
        | bgref.RFLAG_LHAND_OK
        | bgref.RFLAG_RHAND_OK
        | 0x7F
        | (1 << 7)
    )
    arm_bit = (bgref.RFLAG_HAS_R_ARM | (1 << 8)) if side == 1 else (bgref.RFLAG_HAS_L_ARM | (1 << 7))
    other_arm_bit = bgref.RFLAG_HAS_L_ARM if side == 1 else bgref.RFLAG_HAS_R_ARM
    sh_y = 1.70
    psi_rad = math.radians(psi_deg)
    wx = 2.0 * math.pi * 0.85
    wz = 2.0 * math.pi * 0.65
    for i in range(n_fr):
        t_s = i * dt
        bg.snap_t[i] = t_s
        bg.snap_rc[i] = 1
        fl = base_flags | other_arm_bit
        if hotplug_at_s < 0.0 or t_s >= hotplug_at_s:
            fl |= arm_bit
        bg.snap_flags[i] = np.int32(fl)
        bg.arena_seg_flags[i] = np.uint8(0)
        hx = 0.10 * math.sin(wx * t_s)
        hz = 0.10 * math.cos(wz * t_s)
        ax = -0.10 * wx * wx * math.sin(wx * t_s)
        az = -0.10 * wz * wz * math.cos(wz * t_s)
        bg.snap_hp[i * 3 + 0] = np.float32(hx)
        bg.snap_hp[i * 3 + 1] = np.float32(sh_y)
        bg.snap_hp[i * 3 + 2] = np.float32(hz)
        for k in range(7):
            bg.snap_acc[i * 27 + k * 3 + 0] = np.float32(ax)
            bg.snap_acc[i * 27 + k * 3 + 2] = np.float32(az)
        if t_s < raised_until_s:
            tilt_deg = 38.0
        elif t_s >= swap_after_s:
            tilt_deg = 16.0
        else:
            tilt_deg = 8.0
        s_th = math.sin(math.radians(tilt_deg))
        c_th = math.cos(math.radians(tilt_deg))
        alpha = 0.45 * math.sin(2.0 * math.pi * 0.35 * t_s)
        u_i = 0.12 + 0.06 * math.cos(2.0 * math.pi * 0.21 * t_s)
        ti = 0.04 + 0.10 * math.sqrt(2.0) * math.sin(2.0 * math.pi * 0.29 * t_s)
        ca, sa = math.cos(alpha), math.sin(alpha)
        am = alpha + psi_rad
        qx, qy, qz = _quat_from_y_axis(s_th * math.cos(am), c_th, s_th * math.sin(am))
        bg.snap_q3[i * 27 + asl * 3 + 0] = np.float32(qx)
        bg.snap_q3[i * 27 + asl * 3 + 1] = np.float32(qy)
        bg.snap_q3[i * 27 + asl * 3 + 2] = np.float32(qz)
        h_off = side * 3
        oh_off = (1 - side) * 3
        sgn = 1.0 if side == 1 else -1.0
        sh_x = hx + sgn * 0.175
        osh_x = hx - sgn * 0.175
        sh_y_pos = sh_y - 0.18
        sh_z_pos = hz + 0.06
        if tilt_deg > 25.0:
            hr_r = -u_i / s_th
            hr_t = -ti / s_th
            rem2 = max(1e-6, d_true * d_true - (hr_r + l_ua * s_th) ** 2 - hr_t * hr_t)
            hr_y = -l_ua * c_th + math.sqrt(rem2)
            bg.snap_hand[i * 6 + h_off + 0] = np.float32(sh_x + hr_r * ca - hr_t * sa)
            bg.snap_hand[i * 6 + h_off + 1] = np.float32(sh_y_pos + hr_y)
            bg.snap_hand[i * 6 + h_off + 2] = np.float32(sh_z_pos + hr_r * sa + hr_t * ca)
        elif t_s >= swap_after_s:
            # Place right-hand position across on the LEFT shoulder side (>0.15 m closer to opposite shoulder)
            # while keeping d_sh and elbow distance inside Ch2 reach bounds and varying >0.04 m for G4.
            bg.snap_hand[i * 6 + h_off + 0] = np.float32(osh_x + 0.06 * math.sin(2.3 * t_s))
            bg.snap_hand[i * 6 + h_off + 1] = np.float32(sh_y_pos - 0.12 + 0.06 * math.cos(1.9 * t_s))
            bg.snap_hand[i * 6 + h_off + 2] = np.float32(sh_z_pos + 0.12 + 0.06 * math.sin(1.7 * t_s))
        else:
            ex = -l_ua * s_th * math.cos(am)
            ey = -l_ua * c_th
            ez = -l_ua * s_th * math.sin(am)
            bg.snap_hand[i * 6 + h_off + 0] = np.float32(sh_x + ex + 0.06 * math.sin(2.0 * t_s))
            bg.snap_hand[i * 6 + h_off + 1] = np.float32(sh_y_pos + ey + 0.05)
            bg.snap_hand[i * 6 + h_off + 2] = np.float32(sh_z_pos + ez + d_true * 0.95)
        bg.snap_hand[i * 6 + oh_off + 0] = np.float32(osh_x)
        bg.snap_hand[i * 6 + oh_off + 1] = np.float32(sh_y - 0.45)
        bg.snap_hand[i * 6 + oh_off + 2] = np.float32(hz + 0.20)
    return bg


def test_fix_a_reset_hotplug_swap_diffusion_and_commit() -> None:
    """Verify Fix A reset clears, hp_in clear, majority-swap cancel, ab_ch1==0 diffusion, and full commit."""
    side = 1
    s0_k = side * bgref.ARM_HMM_K
    lp15 = _make_gaussian_logp(15.0, 4.0)

    def _seed_ch1_prior(bg_st: bgref.BgRefState, rc: int = 1, t_sec: float = 0.0) -> None:
        bg_st.arena_work_f64[bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k : bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k + bgref.ARM_HMM_K] = lp15
        bg_st.arena_work_bool[bgref.WKB_ARM_PRIOR_V_CH1 + side] = True
        bg_st.arena_work_i32[bgref.WKI_ARM_PRIOR_RC_CH1 + side] = rc
        bg_st.arena_work_f64[bgref.WK_ARM_PRIOR_T_CH1 + side] = t_sec
        bg_st.arena_work_bool[bgref.WKB_ARM_CAND_V_CH1 + side] = True
        bg_st.arena_work_i32[bgref.WKI_ARM_CAND_RC_CH1 + side] = rc
        bg_st.arena_work_f64[bgref.WK_ARM_CAND_T_CH1 + side] = t_sec + 5.0

    # (a) bgref_reset_njit(..., ResetType.FULL.code) and MOUNTING_ONLY.code clear all *_CH1 prior fields
    #     while preserving CAND_*_CH1 (which is reset at entry to _bgref_run_arm_hmm_njit)
    bg_rst = bgref.make_bgref_state()
    for rst_code in (bgref.ResetType.FULL.code, bgref.ResetType.MOUNTING_ONLY.code):
        _seed_ch1_prior(bg_rst, rc=3, t_sec=42.0)
        bgref.bgref_reset_njit(bg_rst, rst_code)
        assert not bool(np.any(bg_rst.arena_work_bool[bgref.WKB_ARM_PRIOR_V_CH1 : bgref.WKB_ARM_PRIOR_V_CH1 + 2]))
        assert np.all(bg_rst.arena_work_i32[bgref.WKI_ARM_PRIOR_RC_CH1 : bgref.WKI_ARM_PRIOR_RC_CH1 + 2] == -1)
        assert np.all(bg_rst.arena_work_f64[bgref.WK_ARM_PRIOR_T_CH1 : bgref.WK_ARM_PRIOR_T_CH1 + 2] == 0.0)
        assert float(np.max(np.abs(bg_rst.arena_work_f64[bgref.WK_LOG_P_EXIT_ARM_CH1 : bgref.WK_LOG_P_EXIT_ARM_CH1 + 2 * bgref.ARM_HMM_K]))) == 0.0
        assert bool(bg_rst.arena_work_bool[bgref.WKB_ARM_CAND_V_CH1 + side]) is True
        assert int(bg_rst.arena_work_i32[bgref.WKI_ARM_CAND_RC_CH1 + side]) == 3
        assert float(bg_rst.arena_work_f64[bgref.WK_ARM_CAND_T_CH1 + side]) == 47.0

    # (b) hp_in hot-plug clears WK_LOG_P_EXIT_ARM_CH1 via bgref_solve_window_njit commit even when ab_ch1 < 2
    n_fr = 1600
    bg_hp = _setup_synthetic_arm_window(n_fr=n_fr, raised_until_s=0.0, hotplug_at_s=12.0, m_val=1.0)
    _seed_ch1_prior(bg_hp, rc=1, t_sec=0.0)
    bg_hp.solve_u8[bgref.BG_SU_SNAP_READY] = 1
    bg_hp.solve_i64[bgref.BG_SI_START_SEQ] = 0
    bg_hp.solve_i64[bgref.BG_SI_END_SEQ] = n_fr
    bg_hp.solve_i64[bgref.BG_SI_VALID_FLOOR_SEQ] = 0
    bg_hp.solve_i64[bgref.BG_SI_N_WIN] = n_fr
    bg_hp.solve_i64[bgref.BG_SI_RC] = 1
    bg_hp.solve_i64[bgref.BG_SI_EXT_RC] = 1
    bg_hp.solve_f64[bgref.BG_SF_T_NOW_SEC] = (n_fr - 1) * 0.02
    assert bgref.bgref_solve_window_njit(bg_hp) is True
    assert float(bg_hp.arena_grid_locw[bgref.LOCW_ARM_DEFF_META + side * bgref.ARM_DEFF_META_STRIDE + bgref.ADM_HOTPLUG]) > 0.5
    assert not bool(bg_hp.arena_work_bool[bgref.WKB_ARM_CAND_V_CH1 + side])
    assert not bool(bg_hp.arena_work_bool[bgref.WKB_ARM_PRIOR_V_CH1 + side])
    assert int(bg_hp.arena_work_i32[bgref.WKI_ARM_PRIOR_RC_CH1 + side]) == -1
    assert float(bg_hp.arena_work_f64[bgref.WK_ARM_PRIOR_T_CH1 + side]) == 0.0
    assert float(np.max(np.abs(bg_hp.arena_work_f64[bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k : bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k + bgref.ARM_HMM_K]))) == 0.0

    # (c) Majority-swap sb >= ab cancels WKB_ARM_CAND_V_CH1
    bg_sw = _setup_synthetic_arm_window(n_fr=n_fr, raised_until_s=8.0, swap_after_s=8.0, m_val=1.0)
    _seed_ch1_prior(bg_sw, rc=1, t_sec=0.0)
    t_end = (n_fr - 1) * 0.02
    bgref._bgref_run_arm_hmm_njit(
        bg_sw, 0, 1, 0, t_end, 10.0, 16.0, True, False, True, np.zeros(9), np.zeros(9),
    )
    swap_bins = int(np.sum(bg_sw.arena_grid_locw[bgref.LOCW_BIN_SWAP : bgref.LOCW_BIN_SWAP + 4] > 0.5))
    assert swap_bins >= 2, f"Expected majority swapped Ch2 bins, got swap_bins={swap_bins}"
    assert not bool(bg_sw.arena_work_bool[bgref.WKB_ARM_CAND_V_CH1 + side])
    assert int(bg_sw.arena_work_i32[bgref.WKI_ARM_CAND_RC_CH1 + side]) == -1
    assert float(bg_sw.arena_work_f64[bgref.WK_ARM_CAND_T_CH1 + side]) == 0.0

    # (d) ab_ch1 == 0 with use_ep_ch1 continuously advances WK_ARM_PRIOR_T_CH1 and widens sigma (without empty Ch2 cal)
    bg_d = _setup_synthetic_arm_window(n_fr=n_fr, raised_until_s=0.0, m_val=0.0)
    _seed_ch1_prior(bg_d, rc=1, t_sec=0.0)
    sig_init = _circular_std_deg_from_logp(lp15)
    bgref._bgref_run_arm_hmm_njit(
        bg_d, 0, 1, 0, t_end, 10.0, 20.0, True, False, True, np.zeros(9), np.zeros(9),
    )
    assert bool(bg_d.arena_work_bool[bgref.WKB_ARM_CAND_V_CH1 + side]) is True
    assert float(bg_d.arena_work_f64[bgref.WK_ARM_CAND_T_CH1 + side]) > 10.0
    assert float(bg_d.arena_work_f64[bgref.WK_ARM_CH2_CAND_M_VALID + side]) == 0.0
    cand_d = bg_d.arena_grid_locw[bgref.LOCW_ARM_CAND_LOGP_CH1 + s0_k : bgref.LOCW_ARM_CAND_LOGP_CH1 + s0_k + bgref.ARM_HMM_K]
    sig_post = _circular_std_deg_from_logp(cand_d)
    assert sig_post > sig_init + 0.05, f"Expected diffused sigma > {sig_init:.3f}, got {sig_post:.3f}"
    peak_d = math.degrees(float(bgref.ARM_HMM_PHI[int(np.argmax(cand_d))]))
    assert abs(float(wrap_deg(peak_d - 15.0))) < 3.0

    # (e) bgref_solve_window_njit end-to-end commit updates WK_LOG_P_EXIT_ARM_CH1 cleanly
    bg_c = _setup_synthetic_arm_window(n_fr=n_fr, raised_until_s=32.0, m_val=0.0)
    bg_c.solve_f64[bgref.BG_SF_SOLVE_STRIDE_S] = 290.0
    bg_c.solve_u8[bgref.BG_SU_SNAP_READY] = 1
    bg_c.solve_i64[bgref.BG_SI_START_SEQ] = 0
    bg_c.solve_i64[bgref.BG_SI_END_SEQ] = n_fr
    bg_c.solve_i64[bgref.BG_SI_VALID_FLOOR_SEQ] = 0
    bg_c.solve_i64[bgref.BG_SI_N_WIN] = n_fr
    bg_c.solve_i64[bgref.BG_SI_RC] = 1
    bg_c.solve_i64[bgref.BG_SI_EXT_RC] = 1
    bg_c.solve_f64[bgref.BG_SF_T_NOW_SEC] = t_end
    assert bgref.bgref_solve_window_njit(bg_c) is True
    assert bool(bg_c.arena_work_bool[bgref.WKB_ARM_PRIOR_V_CH1 + side]) is True
    assert int(bg_c.arena_work_i32[bgref.WKI_ARM_PRIOR_RC_CH1 + side]) == 1
    assert float(bg_c.arena_work_f64[bgref.WK_ARM_PRIOR_T_CH1 + side]) > 0.0
    lp_comm = bg_c.arena_work_f64[bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k : bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k + bgref.ARM_HMM_K]
    assert abs(float(np.sum(np.exp(lp_comm))) - 1.0) < 1e-6
    peak_comm = math.degrees(float(bgref.ARM_HMM_PHI[int(np.argmax(lp_comm))]))
    assert abs(float(wrap_deg(peak_comm - 15.0))) < 5.0


def test_shard_b_ahr_recenter_stabilizing_and_invalid_bgres_cancel_arm_persist() -> None:
    """Verify recenter, HMD stabilizing, invalid/None bg_res, and rc_s<=0 cancel arm persistence."""
    ot_zero9 = np.zeros(9, dtype=np.float64)
    psi9, obs9, sig9, me9, lsp81 = _make_bg_inputs(psi_r=22.0, sig_r=4.0)

    def _seed_both(ahr_st: ahr_mod.AhrState) -> None:
        assert ahr_mod.ahr_step_bg_fusion_njit(
            ahr_st, True, 1, 10, 2, 90.0, psi9, obs9, sig9, me9, ot_zero9, lsp81, 100.0, 0.1, 1,
        ) is True
        ahr_st.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_L] = 100.0
        ahr_st.f64[ahr_mod.AHR_F_ARM_TGT_VAR0_L] = 16.0
        assert math.isfinite(float(ahr_st.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_L]))
        assert math.isfinite(float(ahr_st.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))

    # 1. ahr_on_recenter_shift_njit cancels both L and R arm persistence
    ahr_rc = _make_live_ahr()
    _seed_both(ahr_rc)
    ahr_mod.ahr_on_recenter_shift_njit(ahr_rc)
    for idx in (ahr_mod.AHR_F_ARM_TGT_TPUB_L, ahr_mod.AHR_F_ARM_TGT_VAR0_L, ahr_mod.AHR_F_ARM_TGT_TPUB_R, ahr_mod.AHR_F_ARM_TGT_VAR0_R):
        assert math.isnan(float(ahr_rc.f64[idx]))

    # 2. ahr_on_hmd_stabilizing_njit(True) cancels both L and R arm persistence
    ahr_st = _make_live_ahr()
    _seed_both(ahr_st)
    ahr_mod.ahr_on_hmd_stabilizing_njit(ahr_st, False)
    assert math.isfinite(float(ahr_st.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))
    ahr_mod.ahr_on_hmd_stabilizing_njit(ahr_st, True)
    for idx in (ahr_mod.AHR_F_ARM_TGT_TPUB_L, ahr_mod.AHR_F_ARM_TGT_VAR0_L, ahr_mod.AHR_F_ARM_TGT_TPUB_R, ahr_mod.AHR_F_ARM_TGT_VAR0_R):
        assert math.isnan(float(ahr_st.f64[idx]))

    # 3. AutoHeadingRecovery.step_background_heading_fusion with None / valid=False cancels arm persistence
    ahr_wrap = ahr_mod.AutoHeadingRecovery(otpe_mod.OnlineTrackerPositionEstimator())
    ahr_wrap.state.u8[ahr_mod.AHR_U_ENABLED] = 1
    ahr_wrap.state.u8[ahr_mod.AHR_U_HAS_EVAL] = 1
    ahr_wrap.state.u8[ahr_mod.AHR_U_LIVE_UPRIGHT_NOW] = 1
    ahr_wrap.state.u8[ahr_mod.AHR_U_LAST_SVF_BAND_OK] = 1
    ahr_wrap.state.u8[ahr_mod.AHR_U_COUP_SVF_BAND_OK] = 1
    ahr_wrap.state.f64[ahr_mod.AHR_F_LAST_UP_FRAC] = 1.0
    ahr_wrap.state.i64[ahr_mod.AHR_I_CURRENT_RC] = 1
    _seed_both(ahr_wrap.state)
    assert ahr_wrap.step_background_heading_fusion(None, 101.0, 0.1, expected_rc=1) is False
    assert math.isnan(float(ahr_wrap.state.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))
    assert math.isnan(float(ahr_wrap.state.f64[ahr_mod.AHR_F_ARM_TGT_VAR0_R]))

    _seed_both(ahr_wrap.state)
    assert ahr_wrap.step_background_heading_fusion(SimpleNamespace(valid=False), 101.0, 0.1, expected_rc=1) is False
    assert math.isnan(float(ahr_wrap.state.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_L]))
    assert math.isnan(float(ahr_wrap.state.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))

    # 4. ahr_step_bg_fusion_njit when pmask == 0 and rc_s <= 0 clears any residual persistence fields
    ahr_rc0 = _make_live_ahr()
    ahr_rc0.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R] = 95.0
    ahr_rc0.f64[ahr_mod.AHR_F_ARM_TGT_VAR0_R] = 16.0
    ahr_rc0.arm_ctrl_anchored[:] = False
    me9_low = np.full(9, 1.0, dtype=np.float64)
    assert ahr_mod.ahr_step_bg_fusion_njit(
        ahr_rc0, True, 1, 12, 0, 95.0, psi9, obs9, sig9, me9_low, ot_zero9, lsp81, 100.0, 0.1, 1,
    ) is False
    assert math.isnan(float(ahr_rc0.f64[ahr_mod.AHR_F_ARM_TGT_TPUB_R]))
    assert math.isnan(float(ahr_rc0.f64[ahr_mod.AHR_F_ARM_TGT_VAR0_R]))


def _write_pause_synthetic_slimebin(path: Path, *, n_frames: int = 60, pause_range: tuple[int, int] = (20, 40)) -> Path:
    hdr = struct.pack("<8sIIIIII", b"SLIMEHR1", 1, 776, 3, 9, 7, 0)
    buf = bytearray(776 * n_frames)
    t0_ns = 1_000_000_000_000
    dt_s = 0.00625
    base_flags = sf_mod.HR_FLAG_HMD_CONN | sum(1 << (sf_mod.HR_FLAG_IMU_CONN_BASE + j) for j in range(9))
    p0, p1 = pause_range
    for i in range(n_frames):
        base = i * 776
        now_ns = t0_ns + int(round(i * dt_s * 1e9))
        is_paused = p0 <= i < p1
        fl = base_flags | (sf_mod.HR_FLAG_PAUSE_TRACKING if is_paused else 0)
        struct.pack_into("<qqii", buf, base, now_ns, int(i * dt_s * 1000.0), fl, 0)
        # Swing HMD and all trackers strongly during pause to verify exact freeze!
        ang = (0.65 if is_paused else 0.12) * math.sin(0.18 * i + (1.2 if is_paused else 0.0))
        hx = 0.30 if is_paused else 0.02 * math.sin(0.08 * i)
        hy = 1.40 if is_paused else 1.65
        struct.pack_into(
            "<ffffffff", buf, base + 24,
            hx, hy, 0.0, 0.0, math.sin(0.5 * ang), 0.0, math.cos(0.5 * ang), 2.0,
        )
        for j in range(9):
            ja = ang + (0.40 if is_paused else 0.03) * math.cos(0.15 * i + j)
            sy, cy = math.sin(0.5 * ja), math.cos(0.5 * ja)
            struct.pack_into(
                "<ffffffffffff", buf, base + 120 + j * 48,
                0.0, sy, 0.0, cy, 0.0, sy, 0.0, cy, 0.0, 0.0, 0.0, 2.0,
            )
    path.write_bytes(hdr + bytes(buf))
    return path


def test_shard_b_evt_pause_change_freeze_and_leg_tweaks_unpause_reset(tmp_path: Path, monkeypatch) -> None:
    """Verify EVT_PAUSE_CHANGE freezes bone poses to 0.000000 delta and calls leg_tweaks.reset_buffer() on unpause."""
    sb_path = _write_pause_synthetic_slimebin(tmp_path / "pause_test.slimebin", n_frames=60, pause_range=(20, 40))
    out_bin = tmp_path / "pause_live.bin"

    reset_calls: list[int] = []
    orig_reset_buffer = LegTweaks.reset_buffer

    def _spy_reset_buffer(self: LegTweaks) -> None:
        reset_calls.append(1)
        orig_reset_buffer(self)

    monkeypatch.setattr(LegTweaks, "reset_buffer", _spy_reset_buffer)
    res = rr_mod.run_etalon_replay(
        rr_mod.EtalonReplayConfig(
            slimebin_path=sb_path,
            dump_live_pose_path=out_bin,
            bg_ref_enabled=False,
            num_threads=1,
            profile_stages=False,
        )
    )
    assert int(res["n_frames_replayed"]) == 60
    # 1 initial reset at start + 1 reset_buffer() call on EVT_PAUSE_CHANGE unpause
    assert len(reset_calls) >= 2, f"Expected leg_tweaks.reset_buffer() on unpause, got {len(reset_calls)} calls"

    raw = out_bin.read_bytes()
    recs = np.frombuffer(raw, dtype=SLIMELV2_REC_DTYPE, offset=SLIMELV2_HEADER_BYTES)
    assert len(recs) == 60
    bones = recs["bones"].astype(np.float64)
    # Paused frames 20..39 must freeze bone poses with exact 0.000000 delta vs pre-pause frame 19
    max_pause_delta = float(np.max(np.abs(bones[20:40] - bones[19:20])))
    assert max_pause_delta == 0.0, f"Expected exact 0.000000 bone delta during pause, got {max_pause_delta}"
    # Post-unpause frames must resume tracking (non-zero delta vs frozen frame)
    post_delta = float(np.max(np.abs(bones[41:60] - bones[19:20])))
    assert post_delta > 1e-4


def test_shard_b_live_swap_flush_ring_on_pause_and_gap_preserves_flags() -> None:
    """Verify live_swap_flush_ring_njit on pause and > 5.0 s gap flushes ring while preserving dismiss/alert."""
    mon = lsm_mod.LiveSwapMonitor()
    st = mon.state
    q36 = np.zeros(36, dtype=np.float64)
    q36[0::4] = 1.0
    a27 = np.zeros(27, dtype=np.float64)
    conn = 0x1FF

    for i in range(5):
        assert lsm_mod.live_swap_ingest_sample_njit(
            st, 0.1 * i, 0.0, 1.65, 0.0, 1.0, 0.0, 0.0, 0.0, conn, conn, q36, a27,
            False, 0.0, 0.0, 0.0, False, 0.0, 0.0, 0.0,
        ) is True
    assert int(st.i64[lsm_mod.SW_I64_COUNT]) == 5

    st.u8[lsm_mod.SW_U8_IS_DISMISSED] = np.uint8(1)
    st.u8[lsm_mod.SW_U8_ACTIVE_ALERT] = np.uint8(1)
    gen0 = int(st.i64[lsm_mod.SW_I64_STATE_GEN])

    # Pause flush clears ring without clearing IS_DISMISSED or ACTIVE_ALERT
    mon.set_paused_for_tracking(True)
    assert int(st.i64[lsm_mod.SW_I64_COUNT]) == 0
    assert int(st.u8[lsm_mod.SW_U8_HAS_PREV]) == 0
    assert int(st.i64[lsm_mod.SW_I64_STATE_GEN]) == gen0 + 1
    assert int(st.u8[lsm_mod.SW_U8_IS_DISMISSED]) == 1
    assert int(st.u8[lsm_mod.SW_U8_ACTIVE_ALERT]) == 1

    # Ingest 3 samples then trigger > 5.0 s gap flush: preserves IS_DISMISSED & ACTIVE_ALERT
    for t_s in (1.0, 1.1, 1.2):
        assert lsm_mod.live_swap_ingest_sample_njit(
            st, t_s, 0.0, 1.65, 0.0, 1.0, 0.0, 0.0, 0.0, conn, conn, q36, a27,
            False, 0.0, 0.0, 0.0, False, 0.0, 0.0, 0.0,
        ) is True
    assert int(st.i64[lsm_mod.SW_I64_COUNT]) == 3
    gen1 = int(st.i64[lsm_mod.SW_I64_STATE_GEN])
    assert lsm_mod.live_swap_ingest_sample_njit(
        st, 6.5, 0.0, 1.65, 0.0, 1.0, 0.0, 0.0, 0.0, conn, conn, q36, a27,
        False, 0.0, 0.0, 0.0, False, 0.0, 0.0, 0.0,
    ) is True
    assert int(st.i64[lsm_mod.SW_I64_COUNT]) == 1
    assert int(st.i64[lsm_mod.SW_I64_STATE_GEN]) == gen1 + 1
    assert int(st.u8[lsm_mod.SW_U8_IS_DISMISSED]) == 1
    assert int(st.u8[lsm_mod.SW_U8_ACTIVE_ALERT]) == 1


def test_shard_b_pose_disagreement_guard_cli_and_replay_propagation(tmp_path: Path, monkeypatch) -> None:
    """Verify --pose-disagreement-guard CLI/config propagation in cli.py and replay_runner.py."""
    cli_parser = cli_mod.build_cli_parser()
    ns_off = cli_parser.parse_args(["replay", "--slimebin", "x.slimebin"])
    ns_on = cli_parser.parse_args(["replay", "--slimebin", "x.slimebin", "--pose-disagreement-guard"])
    assert ns_off.pose_disagreement_guard is False
    assert ns_on.pose_disagreement_guard is True

    rr_parser = rr_mod.build_arg_parser()
    rns_off = rr_parser.parse_args(["--slimebin", "x.slimebin"])
    rns_on = rr_parser.parse_args(["--slimebin", "x.slimebin", "--pose-disagreement-guard"])
    assert rns_off.pose_disagreement_guard is False
    assert rns_on.pose_disagreement_guard is True

    assert rr_mod.EtalonReplayConfig("x.slimebin").pose_disagreement_guard is False
    assert rr_mod.EtalonReplayConfig("x.slimebin", pose_disagreement_guard=True).pose_disagreement_guard is True

    # Verify cli._cmd_replay forwards --pose-disagreement-guard into EtalonReplayConfig
    captured: list[rr_mod.EtalonReplayConfig] = []

    def _fake_run(cfg: rr_mod.EtalonReplayConfig, profile=None):
        captured.append(cfg)
        return {
            "recording": "x", "n_frames_replayed": 1, "layout": 9, "stride": 1,
            "summary": {"final_n_green": 0, "final_active_edges": 8, "nan_count": 0, "max_bone_stretch_mm": 0.0},
            "background_reference": {"solves_completed": 0}, "fps": 100.0, "elapsed_s": 0.01,
        }

    monkeypatch.setattr(rr_mod, "run_etalon_replay", _fake_run)
    assert cli_mod._cmd_replay(ns_on) == 0
    assert len(captured) == 1 and captured[0].pose_disagreement_guard is True

    # End-to-end replay propagation into HighDisturbanceTrackerFilter
    monkeypatch.undo()
    sb_path = _write_pause_synthetic_slimebin(tmp_path / "k9_flag.slimebin", n_frames=20, pause_range=(99, 100))
    res_off = rr_mod.run_etalon_replay(
        rr_mod.EtalonReplayConfig(sb_path, bg_ref_enabled=False, num_threads=1, profile_stages=False, pose_disagreement_guard=False)
    )
    res_on = rr_mod.run_etalon_replay(
        rr_mod.EtalonReplayConfig(sb_path, bg_ref_enabled=False, num_threads=1, profile_stages=False, pose_disagreement_guard=True)
    )
    assert res_off["high_disturbance"]["enabled"] is False
    assert res_on["high_disturbance"]["enabled"] is True


def test_pr_fix_clear_arm_priors_preserves_ch1_cand_and_liveswap_gap_last_skel_ns() -> None:
    """PR-fix invariants (Tier 1, parallel-safe, <= 128 MB RAM, 1 thread):
    (1) _bgref_clear_arm_priors_njit preserves WKB_ARM_CAND_V_CH1 / WKI_ARM_CAND_RC_CH1 /
        WK_ARM_CAND_T_CH1 so an m_clr_e commit after a mounting/full reset promotes the
        freshly solved post-reset Ch1 candidate into PRIOR_CH1.
    (2) live_swap_ingest_njit writes SW_I64_LAST_SKEL_NS only after live_swap_ingest_sample_njit
        returns True, so a > 5.0 s gap auto-flush does not clobber SW_I64_LAST_SKEL_NS to 0.
    """
    side = 1
    s0_k = side * bgref.ARM_HMM_K
    # Part 1: Simulate m_clr_e commit flow (freshly solved post-reset Ch1 candidate -> clear priors -> promote)
    n_fr = 1600
    bg = _setup_synthetic_arm_window(n_fr=n_fr, raised_until_s=32.0, m_val=0.0, psi_deg=15.0)
    # Place a MOUNTING reset at frame 100 (t = 2.0 s < t_next) so m_clr_e == True while post-reset rc=2 solves Ch1!
    bg.snap_rc[:100] = 1
    bg.snap_rc[100:] = 2
    bg.solve_i64[bgref.BG_SI_RST_WRITE_IDX] = 1
    bg.solve_i64[bgref.BG_SI_RST_COUNT] = 1
    bg.snap_rst_i32[0, 0] = 1
    bg.snap_rst_i32[1, 0] = 2
    bg.snap_rst_i32[2, 0] = bgref.ResetType.MOUNTING.code
    bg.snap_rst_t[0] = 2.0
    bg.solve_f64[bgref.BG_SF_SOLVE_STRIDE_S] = 290.0
    bg.solve_u8[bgref.BG_SU_SNAP_READY] = 1
    bg.solve_i64[bgref.BG_SI_START_SEQ] = 0
    bg.solve_i64[bgref.BG_SI_END_SEQ] = n_fr
    bg.solve_i64[bgref.BG_SI_VALID_FLOOR_SEQ] = 0
    bg.solve_i64[bgref.BG_SI_N_WIN] = n_fr
    bg.solve_i64[bgref.BG_SI_RC] = 2
    bg.solve_i64[bgref.BG_SI_EXT_RC] = 2
    bg.solve_f64[bgref.BG_SF_T_NOW_SEC] = (n_fr - 1) * 0.02

    # Seed a stale pre-reset prior at -40 deg on rc=1 that m_clr_e must clear without losing rc=2 CAND_CH1
    bg.arena_work_f64[bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k : bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k + bgref.ARM_HMM_K] = _make_gaussian_logp(-40.0, 4.0)
    bg.arena_work_bool[bgref.WKB_ARM_PRIOR_V_CH1 + side] = True
    bg.arena_work_i32[bgref.WKI_ARM_PRIOR_RC_CH1 + side] = 1
    bg.arena_work_f64[bgref.WK_ARM_PRIOR_T_CH1 + side] = 1.0

    assert bgref.bgref_solve_window_njit(bg) is True
    assert bool(bg.arena_work_bool[bgref.WKB_ARM_PRIOR_V_CH1 + side]) is True, "m_clr_e wiped post-reset Ch1 candidate before promotion"
    assert int(bg.arena_work_i32[bgref.WKI_ARM_PRIOR_RC_CH1 + side]) == 2
    assert float(bg.arena_work_f64[bgref.WK_ARM_PRIOR_T_CH1 + side]) > 2.0
    lp_post = bg.arena_work_f64[bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k : bgref.WK_LOG_P_EXIT_ARM_CH1 + s0_k + bgref.ARM_HMM_K]
    peak_post = math.degrees(float(bgref.ARM_HMM_PHI[int(np.argmax(lp_post))]))
    assert abs(float(wrap_deg(peak_post - 15.0))) < 5.0

    # Part 2: live_swap_ingest_njit preserves SW_I64_LAST_SKEL_NS across > 5.0 s gap auto-flush
    mon = lsm_mod.LiveSwapMonitor()
    st = mon.state
    hmd_pos = np.array((0.0, 1.65, 0.0), dtype=np.float64)
    hmd_rot = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
    imu_valid = np.ones(9, dtype=np.uint8)
    imu_pol_ok = np.ones(9, dtype=np.uint8)
    imu_last_ns = np.zeros(9, dtype=np.int64)
    imu_hard_ms = np.full(9, 50.0, dtype=np.float64)
    imu_q = np.zeros((9, 4), dtype=np.float64)
    imu_q[:, 0] = 1.0
    imu_a = np.zeros((9, 3), dtype=np.float64)
    zero3 = np.zeros(3, dtype=np.float64)

    t0_ns = 10_000_000_000
    assert lsm_mod.live_swap_ingest_njit(
        st, t0_ns, True, t0_ns, hmd_pos, hmd_rot, imu_valid, imu_pol_ok,
        imu_last_ns, imu_hard_ms, imu_q, imu_a, False, zero3, False, zero3,
    ) is True
    assert int(st.i64[lsm_mod.SW_I64_LAST_SKEL_NS]) == t0_ns

    # Jump > 5.0 s to trigger live_swap_flush_ring_njit inside live_swap_ingest_sample_njit
    t_gap_ns = t0_ns + 6_000_000_000
    assert lsm_mod.live_swap_ingest_njit(
        st, t_gap_ns, True, t_gap_ns, hmd_pos, hmd_rot, imu_valid, imu_pol_ok,
        imu_last_ns, imu_hard_ms, imu_q, imu_a, False, zero3, False, zero3,
    ) is True
    assert int(st.i64[lsm_mod.SW_I64_LAST_SKEL_NS]) == t_gap_ns
    assert int(st.i64[lsm_mod.SW_I64_COUNT]) == 1

    # Immediate sub-min_dt_ns follow-up tick MUST be rate-limited (returns False)
    assert lsm_mod.live_swap_ingest_njit(
        st, t_gap_ns + 1_000_000, True, t_gap_ns + 1_000_000, hmd_pos, hmd_rot, imu_valid, imu_pol_ok,
        imu_last_ns, imu_hard_ms, imu_q, imu_a, False, zero3, False, zero3,
    ) is False
    assert int(st.i64[lsm_mod.SW_I64_LAST_SKEL_NS]) == t_gap_ns
