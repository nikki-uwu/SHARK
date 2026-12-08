"""Permanent Tier 1 regression tests for Bug #1: uncorroborated TinyOri leg fallback.

Invariant:
- When a leg slot (3=L_TH, 4=R_TH, 5=L_SH, 6=R_SH) lacks SVF4 observability
  (!sev[k], e.g. sni[k] == 0 < MIN_EDGE_INFO or !band), _compute_ori_fallback_safe
  and fuse_unified_factor_graph_njit MUST return hold_yaw identically (0.00 deg
  false pull/unwind) across both room_uncorr=False and room_uncorr=True.
- When SVF4 IS observable (sev[k] == True, band == True, sni[k] >= MIN_EDGE_INFO),
  leg slots still recover cleanly toward SVF4 while TinyOri remains active as a
  corroborating prior.
- Non-leg slots (CHEST=2, HIP=0, WAIST=1) retain their existing fallback behavior.

Tier: Tier 1 (pure data/logic, parallel-safe, zero shared mutable state).
Headroom budget: 1 core, < 100 MB RAM, < 2 s runtime.
Pure ASCII (0 bytes > 127).
"""
from __future__ import annotations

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

from shark_py.shark.auto_heading_recovery import (
    MIN_EDGE_INFO,
    _compute_ori_fallback_safe,
    fuse_unified_factor_graph_njit,
)


@pytest.mark.parametrize("slot", [3, 4, 5, 6])
@pytest.mark.parametrize("room_uncorr", [False, True])
@pytest.mark.parametrize("hold_yaw", [0.0, 12.5, -18.0])
def test_compute_ori_fallback_safe_legs_always_hold(
    slot: int, room_uncorr: bool, hold_yaw: float
) -> None:
    """Leg slots 3..6 must return hold_yaw identically regardless of TinyOri pull."""
    # Adversarial crouch / leg-crossing TinyOri cues (+25 deg or opposing -20 deg)
    for ori_yaw, ori_zf in ((25.0, 22.0), (-20.0, -18.0), (0.0, 0.0)):
        out = float(
            _compute_ori_fallback_safe(
                slot,
                hold_yaw,
                room_uncorr,
                False,          # quiet_standing
                False,          # vetoed_k
                False,          # direct_svf_oppose
                False,          # chest_zf_oppose
                False,          # sideways_gaze_active
                True,           # svf_strong_corroborated
                14.0,           # svf_room_med
                ori_yaw,
                ori_zf,
                True,           # ori_zero_firm_mask_k
                0.0,            # ori_median_zero_firm_deg
                True,           # ori_finite_k
                False,          # svf_valid_k
                True,           # svf_band_ok
                0.0,            # node_edge_info_k
                0.0,            # svf_yaw_k
            )
        )
        assert out == hold_yaw, (
            f"slot={slot} room_uncorr={room_uncorr} hold={hold_yaw} "
            f"ori=({ori_yaw},{ori_zf}) pulled to {out}"
        )


def test_compute_ori_fallback_safe_chest_preserved() -> None:
    """CHEST (k=2) must retain its existing TinyOri zero-firm fallback behavior."""
    out = float(
        _compute_ori_fallback_safe(
            2,
            0.0,
            False,          # room_uncorr=False
            False,          # quiet_standing
            False,          # vetoed_k
            False,          # direct_svf_oppose
            False,          # chest_zf_oppose
            False,          # sideways_gaze_active
            False,          # svf_strong_corroborated
            0.0,            # svf_room_med
            14.0,           # ori_yaw_k
            12.0,           # ori_zero_firm_k
            True,           # ori_zero_firm_mask_k
            0.0,            # ori_median_zero_firm_deg
            True,           # ori_finite_k
            False,          # svf_valid_k
            False,          # svf_band_ok
            0.0,            # node_edge_info_k
            0.0,            # svf_yaw_k
        )
    )
    assert abs(out - 12.0) < 1e-9, f"CHEST fallback regressed: expected 12.0, got {out}"


@pytest.mark.parametrize("band_ok", [False, True])
def test_fuse_unified_factor_graph_legs_hold_when_unobservable_and_recover_when_observable(
    band_ok: bool,
) -> None:
    """In full 9x9 factor graph fusion:
    1. Legs 3..6 with sni == 0 hold app_yaw identically (0.00 deg pull) even under
       strong TinyOri mzf=True pulls (simulating 023041 R_TH crouch & L_SH leg cross).
    2. When band_ok=True and leg 4 (R_TH) has strong SVF4 observability (sni >= 400),
       R_TH recovers toward SVF4 while unobservable legs 3, 5, 6 still hold exact app_yaw.
    """
    app_yaw = np.array([1.0, 1.0, 2.0, -5.0, 8.0, 11.5, -14.0, 0.0, 0.0], dtype=np.float64)
    svf_cor = np.zeros(9, dtype=np.float64)
    svf_mask = np.zeros(9, dtype=np.bool_)
    svf_ni = np.zeros(9, dtype=np.float64)
    svf_tni = np.zeros(9, dtype=np.float64)
    svf_eok = np.zeros(9, dtype=np.bool_)
    svf_dnet = np.zeros(9, dtype=np.float64)
    svf_ecal = np.zeros(9, dtype=np.float64)
    svf_etst = np.zeros(9, dtype=np.float64)
    svf_er = np.zeros(9, dtype=np.float64)

    # Strong adversarial TinyOri zero-firm pull on all 4 legs
    ori_obs = np.array([1.0, 1.0, 2.0, 22.0, -24.0, -25.0, 26.0, 0.0, 0.0], dtype=np.float64)
    ori_zf = np.array([1.0, 1.0, 2.0, 20.0, -21.0, -22.0, 23.0, 0.0, 0.0], dtype=np.float64)
    ori_mzf = np.ones(9, dtype=np.bool_)
    ori_rsig = np.full(8, 5.0, dtype=np.float64)
    ori_act = np.ones(9, dtype=np.bool_)
    rec_veto = np.zeros(9, dtype=np.bool_)
    eopp = np.zeros(9, dtype=np.bool_)

    # Case 1: All 4 legs unobservable (sni == 0)
    cal_ac = 0.50 if band_ok else 0.10
    tst_ac = 0.50 if band_ok else 0.10
    mean_r = 0.95 if band_ok else 0.40
    if band_ok:
        # Torso is active so svf_graph_solved=True and band=True, but legs have sni=0
        svf_cor[0] = 1.0; svf_cor[1] = 1.0; svf_cor[2] = 2.0
        svf_mask[0] = True; svf_mask[1] = True; svf_mask[2] = True
        svf_ni[0] = 350.0; svf_ni[1] = 350.0; svf_ni[2] = 400.0
        svf_tni[0] = 350.0; svf_tni[1] = 350.0; svf_tni[2] = 400.0
        svf_eok[0] = True; svf_eok[1] = True
        svf_ecal[0] = 350.0; svf_ecal[1] = 350.0
        svf_etst[0] = 350.0; svf_etst[1] = 350.0
        svf_er[0] = 0.96; svf_er[1] = 0.96

    _, fs, _, band_out = fuse_unified_factor_graph_njit(
        svf_cor, svf_mask, svf_ni, svf_tni,
        400.0 if band_ok else 0.0, 400.0, mean_r, band_ok,
        svf_eok, svf_dnet, svf_ecal, svf_etst, svf_er, False, 0.0,
        ori_obs, ori_zf, ori_mzf, ori_rsig, 6.0, ori_act,
        1.0, cal_ac, tst_ac, True, rec_veto,
        120.0, eopp, False, False, False, app_yaw, False, True,
    )
    assert band_out is band_ok
    for k in (3, 4, 5, 6):
        assert float(fs[k]) == float(app_yaw[k]), (
            f"band_ok={band_ok} unobservable leg slot {k} moved from {app_yaw[k]} to {fs[k]}"
        )

    # Case 2 (when band_ok=True): make R_TH (slot 4, edge 3 HIP->R_TH) strongly SVF4-observable
    if band_ok:
        svf_cor[4] = -18.0
        svf_mask[4] = True
        svf_ni[4] = MIN_EDGE_INFO + 300.0
        svf_tni[4] = MIN_EDGE_INFO + 300.0
        svf_eok[3] = True
        svf_dnet[3] = -19.0 * (np.pi / 180.0)  # radians: HIP=1.0 -> R_TH=-18.0 deg
        svf_ecal[3] = MIN_EDGE_INFO + 300.0
        svf_etst[3] = MIN_EDGE_INFO + 300.0
        svf_er[3] = 0.97

        _, fs2, _, band_out2 = fuse_unified_factor_graph_njit(
            svf_cor, svf_mask, svf_ni, svf_tni,
            400.0, 400.0, 0.95, True,
            svf_eok, svf_dnet, svf_ecal, svf_etst, svf_er, False, 0.0,
            ori_obs, ori_zf, ori_mzf, ori_rsig, 6.0, ori_act,
            1.0, 0.50, 0.50, True, rec_veto,
            120.0, eopp, False, False, False, app_yaw, False, True,
        )
        assert band_out2 is True
        # R_TH (4) is observable and corroborated by TinyOri (-24 deg) -> must recover toward -18 deg
        assert float(fs2[4]) < -10.0, f"observable R_TH failed to recover: got {fs2[4]}"
        # Still-unobservable legs 3, 5, 6 must remain at exact app_yaw
        for k in (3, 5, 6):
            assert float(fs2[k]) == float(app_yaw[k]), (
                f"unobservable leg slot {k} leaked during R_TH recovery: {app_yaw[k]} -> {fs2[k]}"
            )
