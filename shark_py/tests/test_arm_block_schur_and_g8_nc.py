"""Unit tests for V2_MIRAGE block-Schur mirage guard, G8_NC, and arm carry_attachment.

Invariant:
    1. `_arm_ch1_fisher_schur_pair_njit` computes the exact global 2x2 Schur fraction
       `sch_g = 1 - I_pd^2 / (I_pp * I_dd)` and exact (M+1)x(M+1) block-Schur fraction
       `sch_blk = sum_m(I_pp,m - I_pd,m^2 / I_dd,m) / sum_m(I_pp,m)` over active
       non-swapped Ch1 bins, separating opposite-sign I_pd cancellation mirages
       (`sch_g >= 0.45` while `sch_blk < 0.095`) from genuinely non-collinear multi-pose
       bins (`sch_blk >= 0.15`), and returning `(1.0, 1.0)` cleanly on degenerate inputs
       (`ab = 0`, `I_pp = 0`, `I_dd = 0`, or non-finite samples).
    2. Cold Ch1 Block-Schur Mirage Guard in `_bgref_run_arm_hmm_njit` fires strictly when
       `!is_anch and ch2_bins_used == 0 and ab_ch1 >= 1 and sch_g >= 0.45 and
       sch_blk < 0.095`, scaling Ch1 log-likelihoods by `sch_blk` and re-running the 1D
       circular HMM to suppress false pulls (even for `|dpsi| >= 10 deg`), while bypassing
       anchored arms, Ch2-assisted windows, and non-collinear windows (`sch_blk >= 0.095`),
       and preserving `V_SCH25_SCL` (`sch_g < 0.25, |dpsi| < 10 deg`).
    3. Non-collinear `G8_NC` accepts Ch1-only publication for `sig <= 13.0 deg` when
       `sch_g >= 0.45`, `sch_blk >= 0.095`, `sloc >= 0.92`, `mfar >= 3.5`, `ab >= 4`,
       `sb * 4 < ab`, and `med_res <= 0.025 m` (both cold and anchored), rejects every
       individual failed sub-condition through production `_arm_g8_gate_passes_njit`
       and end-to-end `_bgref_run_arm_hmm_njit` (including `ch2_bins_used > 0` and
       swap-contaminated windows), and leaves `ARM_CH2_SIG_CAL_MAX_DEG == 8.0` untouched.
    4. `carry_attachment()` in `shark_py.io.replay_runner` transports seeded local mount
       corrections for chest and upper arms (`j in (2, 7, 8)`) across confirmed `["yaw"]`
       taps, halts cleanly on `"full"`, `"mounting"`, or non-yaw resets, and skips
       zero-norm, NaN, or disconnected arm slots without raising `ValueError`.
    5. Zero `_Arena` byte growth (`_Arena().exactBytes() == 6_800_371 <= MAX_ARENA_BYTES`).

Tier: Tier 1 (pure logic/physics, parallel-safe, zero shared mutable state).
Headroom budget: 1 thread, < 64 MB RAM, < 3 s runtime (OMP/OPENBLAS/MKL/NUMBA/TORCH=1).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from shark_py.io import replay_runner as rr
from shark_py.io.slimebin_feeder import HR_FLAG_IMU_CONN_BASE
from shark_py.shark import bg_reference_estimator as bgref
from shark_py.slimevr.math_quat import RAD_TO_DEG, wrap_deg


def _quat_from_y_axis(ux: float, uy: float, uz: float) -> tuple[float, float, float]:
    """Return packed q3 (qx, qy, qz with qw >= 0) whose column-1 equals (ux, uy, uz)."""
    n = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / n, uy / n, uz / n
    c = max(-1.0, min(1.0, uy))
    if c > 1.0 - 1e-12:
        return 0.0, 0.0, 0.0
    if c < -1.0 + 1e-12:
        return 1.0, 0.0, 0.0
    ax, az = uz, -ux
    an = math.hypot(ax, az)
    ang = math.acos(c)
    s = math.sin(0.5 * ang) / an
    return ax * s, 0.0, az * s


def _build_per_bin_packed(
    psi_deg: float,
    bin_specs: list[tuple[float, float]],
    *,
    l_ua: float = 0.28,
    d_m: float = 0.36,
    u: float = 0.14,
    tilt_deg: float = 45.0,
    d_sh: float = 0.40,
    samples_per_bin: int = 20,
    wb: float = 1.0,
) -> tuple[bgref.BgRefState, np.ndarray, np.ndarray]:
    """Build exact closed-form packed Ch1 buffers with per-bin `(t_mean_m, t_half_m)`."""
    bg = bgref.make_bgref_state()
    ta = bg.arena_trk_a
    gobs = bg.arena_grid_obs
    glw = bg.arena_grid_locw
    ta[:] = 0.0
    gobs[:] = 0.0
    glw[:] = 0.0

    n_bins = len(bin_specs)
    psi_rad = math.radians(psi_deg)
    cp = math.cos(psi_rad)
    sp = math.sin(psi_rad)
    cv = d_m * d_m + 2.0 * l_ua * u
    t2u = 2.0 * l_ua

    q_idx = 0
    ch1_weff = np.zeros(max(n_bins, 1), dtype=np.float64)
    deff_bins = np.full(max(n_bins, 1), d_m, dtype=np.float64)
    half_n = samples_per_bin // 2

    for m, (t_mean_m, t_half_m) in enumerate(bin_specs):
        q0 = q_idx
        for i in range(samples_per_bin):
            ti = (t_mean_m + t_half_m) if i < half_n else (t_mean_m - t_half_m)
            av = u * cp + ti * sp
            bv = u * sp - ti * cp
            ra = math.hypot(av, bv)
            dm_ = math.sqrt(max(1e-12, cv - t2u * ra))
            dx_ = math.sqrt(max(1e-12, cv + t2u * ra))
            bo = q_idx * bgref.ARM_PACK_STRIDE
            ta[bo + 0] = np.float32(m * bgref.ARM_HMM_DT_BIN_S + i * 0.2)
            ta[bo + 1] = np.float32(av)
            ta[bo + 2] = np.float32(bv)
            ta[bo + 3] = np.float32(cv)
            ta[bo + 4] = np.float32(tilt_deg)
            ta[bo + 5] = np.float32(d_sh)
            ta[bo + 10] = np.float32(dm_)
            ta[bo + 11] = np.float32(dx_)
            q_idx += 1
        q1 = q_idx

        bmo = bgref.HMM_BIN_META_OFF + m * bgref.HMM_BIN_META_STRIDE
        t_mid = (m + 0.5) * bgref.ARM_HMM_DT_BIN_S
        gobs[bmo + bgref.BM_TSESS] = t_mid
        gobs[bmo + bgref.BM_TREL] = t_mid
        gobs[bmo + bgref.BM_WEFF] = wb
        gobs[bmo + bgref.BM_SEG] = 0.0
        gobs[bmo + bgref.BM_Q0] = float(q0)
        gobs[bmo + bgref.BM_Q1] = float(q1)
        gobs[bmo + bgref.BM_THSM] = psi_rad
        ch1_weff[m] = wb
        glw[bgref.LOCW_BIN_SWAP + m] = 0.0

    return bg, ch1_weff, deff_bins


def _run_e2e_arm_hmm_profile(
    psi_deg: float,
    bin_profile,
    *,
    psi_prev_deg: float = 0.0,
    anchored: bool = False,
    enable_ch2: bool = False,
    tilt_deg: float = 38.0,
    tilt_deg_other: float | None = None,
    n_bins_target: int = 8,
    alpha_amp: float = 0.45,
    u_base: float = 0.12,
    u_amp: float = 0.07,
    swap_bins: tuple[int, ...] = (),
) -> dict[str, float | int]:
    """Run real `_bgref_run_arm_hmm_njit` end-to-end with a custom `(t_mean, t_amp)` schedule."""
    bg = bgref.make_bgref_state()
    side = 1
    asl = 7 + side
    l_ua = 0.28
    l_la = 0.265
    d_m = 0.36
    dt = 0.02
    dur_s = n_bins_target * bgref.ARM_HMM_DT_BIN_S
    n_fr = int(round(dur_s / dt))

    bones = bg.priors_f64[bgref.PR_BONES_SNAP : bgref.PR_BONES_SNAP + 13]
    bones[:] = 0.0
    bones[bgref.BONE_UARM_LEN] = l_ua
    bones[bgref.BONE_LARM_LEN] = l_la
    ws_test = 0.18 if len(swap_bins) > 0 else 0.0
    if len(swap_bins) > 0:
        bones[bgref.BONE_SH_W] = 2.0 * ws_test

    bg.solve_u8[bgref.BG_SU_RUN_ARM_FIX_B] = 1
    bg.solve_u8[bgref.BG_SU_WARM_START] = 1
    bg.solve_f64[bgref.BG_SF_SOLVE_STRIDE_S] = 15.0
    bg.solve_f64[bgref.BG_SF_SNAP_LAST_EXITED_T_SEC] = -1e9
    bg.arena_work_f64[bgref.WK_ARM_CH2_EN] = 1.0 if enable_ch2 else 0.0
    if enable_ch2:
        bg.arena_work_f64[bgref.WK_ARM_CH2_M_RAD + side] = 0.0
        bg.arena_work_f64[bgref.WK_ARM_CH2_M_VALID + side] = 1.0
        bg.arena_work_f64[bgref.WK_ARM_CH2_M_N + side] = 5.0
        bg.arena_work_f64[bgref.WK_ARM_CH2_M_T + side] = 0.0

    bg.solve_u8[bgref.BG_SU_SNAP_ARM_STATE_VALID] = 1
    bg.solve_f64[bgref.BG_SF_SNAP_ARM_PSI_R] = psi_prev_deg
    bg.solve_u8[bgref.BG_SU_SNAP_ARM_ANCHORED_R] = 1 if anchored else 0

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

    psi_rad = math.radians(psi_deg)
    req_flags = np.uint32(
        bgref.RFLAG_HAS_R_ARM
        | bgref.RFLAG_RHAND_OK
        | (bgref.RFLAG_LHAND_OK if len(swap_bins) > 0 else 0)
        | (1 << asl)
        | (1 << 2)
    )
    sh_y = 1.70

    for i in range(n_fr):
        t_s = i * dt
        bin_idx = int(t_s // bgref.ARM_HMM_DT_BIN_S)
        cur_tilt_deg = tilt_deg if (tilt_deg_other is None or bin_idx == 0) else tilt_deg_other
        s_th = math.sin(math.radians(cur_tilt_deg))
        c_th = math.cos(math.radians(cur_tilt_deg))
        bg.snap_t[i] = t_s
        bg.snap_rc[i] = 1
        bg.snap_flags[i] = req_flags
        bg.arena_seg_flags[i] = np.uint8(0)
        bg.snap_hp[i * 3 + 0] = np.float32(0.0)
        bg.snap_hp[i * 3 + 1] = np.float32(sh_y)
        bg.snap_hp[i * 3 + 2] = np.float32(0.0)
        bg.snap_hq[i * 3 : i * 3 + 3] = np.float32(0.0)
        bg.snap_q3[i * 27 + 2 * 3 : i * 27 + 2 * 3 + 3] = np.float32(0.0)

        t_mean_i, t_half_i = bin_profile(t_s, dur_s)
        t_amp_i = t_half_i * math.sqrt(2.0)
        alpha = alpha_amp * math.sin(2.0 * math.pi * 0.35 * t_s)
        u_i = u_base + u_amp * math.cos(2.0 * math.pi * 0.21 * t_s)
        ti = t_mean_i + t_amp_i * math.sin(2.0 * math.pi * 0.29 * t_s)

        ca, sa = math.cos(alpha), math.sin(alpha)
        am = alpha + psi_rad
        ux_m, uy_m, uz_m = s_th * math.cos(am), c_th, s_th * math.sin(am)
        qx, qy, qz = _quat_from_y_axis(ux_m, uy_m, uz_m)
        bg.snap_q3[i * 27 + asl * 3 + 0] = np.float32(qx)
        bg.snap_q3[i * 27 + asl * 3 + 1] = np.float32(qy)
        bg.snap_q3[i * 27 + asl * 3 + 2] = np.float32(qz)

        hr_r = -u_i / s_th
        hr_t = -ti / s_th
        rem2 = max(1e-6, d_m * d_m - (hr_r + l_ua * s_th) ** 2 - hr_t * hr_t)
        hr_y = -l_ua * c_th + math.sqrt(rem2)
        hrx = hr_r * ca - hr_t * sa
        hrz = hr_r * sa + hr_t * ca

        if bin_idx in swap_bins:
            # Swap bin: place right controller near left shoulder (d_own - d_other > 0.15 m, reachable)
            # with smooth motion so G4 passes and swap detector flags LOCW_BIN_SWAP[bin_idx] = 1
            bg.snap_hand[i * 6 + 0] = np.float32(ws_test + hrx)
            bg.snap_hand[i * 6 + 1] = np.float32(sh_y + hr_y)
            bg.snap_hand[i * 6 + 2] = np.float32(hrz)
            bg.snap_hand[i * 6 + 3 + 0] = np.float32(-ws_test - 0.12)
            bg.snap_hand[i * 6 + 3 + 1] = np.float32(sh_y - 0.10 + 0.08 * math.sin(2.0 * math.pi * 0.4 * t_s))
            bg.snap_hand[i * 6 + 3 + 2] = np.float32(0.15 + 0.08 * math.cos(2.0 * math.pi * 0.3 * t_s))
        else:
            if len(swap_bins) > 0:
                bg.snap_hand[i * 6 + 0] = np.float32(-ws_test - 0.10)
                bg.snap_hand[i * 6 + 1] = np.float32(sh_y - 0.25)
                bg.snap_hand[i * 6 + 2] = np.float32(0.15)
            bg.snap_hand[i * 6 + 3 + 0] = np.float32(ws_test + hrx)
            bg.snap_hand[i * 6 + 3 + 1] = np.float32(sh_y + hr_y)
            bg.snap_hand[i * 6 + 3 + 2] = np.float32(hrz)

    m_deg = np.zeros(9, dtype=np.float64)
    m_f = np.zeros(9, dtype=np.float64)
    t_end = (n_fr - 1) * dt
    lag_s = min(15.0, 0.35 * t_end)
    t_next = min(20.0, 0.45 * t_end)
    mask = int(bgref._bgref_run_arm_hmm_njit(
        bg, 0, 1, 0, t_end, lag_s, t_next, True, False, True, m_deg, m_f,
    ))
    gm_p = int(bgref._nearest_grid_local(bg.arena_grid_tg, 0, ml, max(0.0, t_end - lag_s)))
    psi_out = float(wrap_deg(float(bg.arena_grid_vec64[gm_p * bgref.GRID_VEC64_STRIDE + bgref.GV_THSM + asl]) * RAD_TO_DEG))
    sig_out = float(bg.arena_grid_diag32[gm_p * bgref.GRID_DIAG32_STRIDE + bgref.GD_SIGSM + asl])
    obs_out = int(bg.arena_grid_byte[gm_p * bgref.GRID_BYTE_STRIDE + bgref.GB_OBSST + asl])
    prior_cand = bg.arena_grid_locw[
        bgref.LOCW_ARM_PRIOR_CAND + side * bgref.ARM_HMM_K :
        bgref.LOCW_ARM_PRIOR_CAND + (side + 1) * bgref.ARM_HMM_K
    ].copy()

    # Inspect nearest HMM bin stats and recomputed (sch_g, sch_blk)
    n_bins = int(math.ceil(max(t_end, bgref.ARM_HMM_DT_BIN_S) / bgref.ARM_HMM_DT_BIN_S))
    ab = 0
    sb = 0
    ch1_weff = np.zeros(max(n_bins, 1), dtype=np.float64)
    deff_bins = np.full(max(n_bins, 1), float(bg.arena_arm_out_f32[side]) if bg.arena_arm_out_f32[side] > 0.0 else d_m, dtype=np.float64)
    nm_p = 0
    best_dt = 1e9
    t_rel_p = max(0.0, t_end - lag_s)
    for m in range(min(n_bins, bgref.ARM_HMM_MAX_BINS)):
        bmo = bgref.HMM_BIN_META_OFF + m * bgref.HMM_BIN_META_STRIDE
        w_m = float(bg.arena_grid_obs[bmo + bgref.BM_WEFF])
        if m < len(ch1_weff):
            ch1_weff[m] = w_m
        if w_m > 0.0:
            ab += 1
        if float(bg.arena_grid_locw[bgref.LOCW_BIN_SWAP + m]) > 0.5:
            sb += 1
        dd = abs(float(bg.arena_grid_obs[bmo + bgref.BM_TREL]) - t_rel_p)
        if dd < best_dt:
            best_dt = dd
            nm_p = m
    nmo_p = bgref.HMM_BIN_META_OFF + nm_p * bgref.HMM_BIN_META_STRIDE
    sch_g, sch_blk = bgref._arm_ch1_fisher_schur_pair_njit(
        bg.arena_trk_a, bg.arena_grid_obs, bg.arena_grid_locw,
        ch1_weff, deff_bins, min(n_bins, len(ch1_weff)), l_ua,
    )
    return {
        "mask": mask,
        "psi_out": psi_out,
        "sig_out": sig_out,
        "obs_out": obs_out,
        "bin_sig": float(bg.arena_grid_obs[nmo_p + bgref.BM_SIGLOC]),
        "bin_sloc": float(bg.arena_grid_obs[nmo_p + bgref.BM_SLOC]),
        "bin_mfar": float(bg.arena_grid_obs[nmo_p + bgref.BM_MFAR]),
        "ab": ab,
        "sb": sb,
        "sch_g": float(sch_g),
        "sch_blk": float(sch_blk),
        "prior_peak": float(np.max(np.exp(prior_cand))),
        "ch2_bins_stat": float(bg.arena_work_f64[bgref.WK_ARM_CH2_STATS + 3 + side]),
    }


def test_block_schur_mirage_vs_non_collinear_and_degenerates():
    """Exact (M+1)x(M+1) block-Schur separates opposite-sign I_pd mirage from real diversity."""
    # 1. Opposite-sign I_pd cancellation mirage: 4 bins at +0.14 +/- 0.015, 4 bins at -0.14 +/- 0.015
    mirage_specs = [(+0.14, 0.015)] * 4 + [(-0.14, 0.015)] * 4
    bg_m, w_m, d_m = _build_per_bin_packed(-18.0, mirage_specs)
    sch_g_m, sch_blk_m = bgref._arm_ch1_fisher_schur_pair_njit(
        bg_m.arena_trk_a, bg_m.arena_grid_obs, bg_m.arena_grid_locw, w_m, d_m, len(mirage_specs), 0.28,
    )
    exp_blk_m = (0.015 ** 2) / (0.14 ** 2 + 0.015 ** 2)
    assert sch_g_m > 0.99, f"Expected global cancellation sch_g ~ 1.0, got {sch_g_m}"
    assert abs(sch_blk_m - exp_blk_m) < 1e-4, f"Expected sch_blk={exp_blk_m}, got {sch_blk_m}"
    assert sch_g_m >= bgref.ARM_CH1_MIRAGE_SCH_G_MIN
    assert sch_blk_m < bgref.ARM_CH1_MIRAGE_SCH_BLK_MAX

    # Backward-compatible scalar wrapper matches sch_g exactly
    sch_g_scalar = float(bgref._arm_ch1_fisher_schur_njit(
        bg_m.arena_trk_a, bg_m.arena_grid_obs, bg_m.arena_grid_locw, w_m, d_m, len(mirage_specs), 0.28,
    ))
    assert abs(sch_g_scalar - sch_g_m) < 1e-12

    # 2. Genuinely non-collinear multi-pose bins (within-bin diversity t_half = 0.09, t_mean = 0.08)
    diverse_specs = [(0.08, 0.09)] * 6
    bg_d, w_d, d_d = _build_per_bin_packed(15.0, diverse_specs)
    sch_g_d, sch_blk_d = bgref._arm_ch1_fisher_schur_pair_njit(
        bg_d.arena_trk_a, bg_d.arena_grid_obs, bg_d.arena_grid_locw, w_d, d_d, len(diverse_specs), 0.28,
    )
    exp_d = (0.09 ** 2) / (0.08 ** 2 + 0.09 ** 2)
    assert abs(sch_g_d - exp_d) < 1e-4
    assert abs(sch_blk_d - exp_d) < 1e-4
    assert sch_blk_d >= 0.15

    # 3. Degenerate cases: ab=0, I_pp=0 (t_mean=t_half=0), I_dd=0 (ch1_weff=0), and NaN inputs
    sg0, sb0 = bgref._arm_ch1_fisher_schur_pair_njit(
        bg_d.arena_trk_a, bg_d.arena_grid_obs, bg_d.arena_grid_locw, w_d, d_d, 0, 0.28,
    )
    assert (sg0, sb0) == (1.0, 1.0)

    bg_z, w_z, d_z = _build_per_bin_packed(0.0, [(0.0, 0.0)] * 4)
    sg_z, sb_z = bgref._arm_ch1_fisher_schur_pair_njit(
        bg_z.arena_trk_a, bg_z.arena_grid_obs, bg_z.arena_grid_locw, w_z, d_z, 4, 0.28,
    )
    assert (sg_z, sb_z) == (1.0, 1.0)

    w_zero = np.zeros_like(w_d)
    sg_id, sb_id = bgref._arm_ch1_fisher_schur_pair_njit(
        bg_d.arena_trk_a, bg_d.arena_grid_obs, bg_d.arena_grid_locw, w_zero, d_d, len(diverse_specs), 0.28,
    )
    assert (sg_id, sb_id) == (1.0, 1.0)

    bg_nan, w_nan, d_nan = _build_per_bin_packed(10.0, [(0.08, 0.09)] * 4)
    bg_nan.arena_trk_a[1::bgref.ARM_PACK_STRIDE] = np.float32(np.nan)
    sg_n, sb_n = bgref._arm_ch1_fisher_schur_pair_njit(
        bg_nan.arena_trk_a, bg_nan.arena_grid_obs, bg_nan.arena_grid_locw, w_nan, d_nan, 4, 0.28,
    )
    assert math.isfinite(sg_n) and math.isfinite(sb_n)
    assert (sg_n, sb_n) == (1.0, 1.0)


def test_cold_ch1_mirage_guard_and_vsch25_preservation():
    """Cold Ch1 mirage guard blocks opposite-sign I_pd mirage while sparing anchored, Ch2, and diverse."""
    def mirage_profile(t_s: float, dur_s: float) -> tuple[float, float]:
        # First 5 bins at +0.15, last 5 bins at -0.15 with tiny within-bin modulation
        return (+0.15 if t_s < 0.5 * dur_s else -0.15), 0.005

    # 1. Cold Ch1-only mirage (even at |dpsi|=18 deg >= 10 deg where V_SCH25_SCL would NOT fire) -> BLOCKED
    cold_mirage = _run_e2e_arm_hmm_profile(
        psi_deg=-18.0, bin_profile=mirage_profile, psi_prev_deg=0.0, anchored=False, enable_ch2=False, n_bins_target=10,
    )
    assert cold_mirage["sch_g"] >= bgref.ARM_CH1_MIRAGE_SCH_G_MIN
    assert cold_mirage["sch_blk"] < bgref.ARM_CH1_MIRAGE_SCH_BLK_MAX
    assert (int(cold_mirage["mask"]) & 2) == 0, f"Cold mirage should be blocked: {cold_mirage}"
    assert int(cold_mirage["obs_out"]) == bgref.OBS_UNOBSERVABLE
    assert float(cold_mirage["bin_sig"]) > bgref.ARM_HMM_G8_SIG_MAX_DEG

    # 2. Anchored arm on identical mirage geometry -> NOT blocked by cold mirage guard
    anch_mirage = _run_e2e_arm_hmm_profile(
        psi_deg=-18.0, bin_profile=mirage_profile, psi_prev_deg=0.0, anchored=True, enable_ch2=False, n_bins_target=10,
    )
    assert (int(anch_mirage["mask"]) & 2) != 0, f"Anchored arm must bypass cold mirage guard: {anch_mirage}"
    assert float(cold_mirage["prior_peak"]) < float(anch_mirage["prior_peak"])

    # 3. Ch2-assisted window on identical mirage geometry -> NOT blocked by cold mirage guard
    ch2_mirage = _run_e2e_arm_hmm_profile(
        psi_deg=-18.0, bin_profile=mirage_profile, psi_prev_deg=0.0, anchored=False, enable_ch2=True, n_bins_target=10,
    )
    assert float(ch2_mirage["ch2_bins_stat"]) >= 1.0
    assert (int(ch2_mirage["mask"]) & 2) != 0, f"Ch2-assisted window must bypass cold mirage guard: {ch2_mirage}"

    # 4. Non-collinear multi-pose bins (sch_blk >= 0.095) -> NOT blocked
    diverse = _run_e2e_arm_hmm_profile(
        psi_deg=-18.0, bin_profile=lambda _t, _d: (0.04, 0.09), psi_prev_deg=0.0, anchored=False, enable_ch2=False, n_bins_target=10,
    )
    assert diverse["sch_blk"] >= bgref.ARM_CH1_MIRAGE_SCH_BLK_MAX
    assert (int(diverse["mask"]) & 2) != 0
    assert abs(float(wrap_deg(float(diverse["psi_out"]) - (-18.0)))) < 2.0

    # 5. V_SCH25_SCL preserved: sch_g < 0.25 and |dpsi| < 10 deg -> blocked; |dpsi| = 15 deg -> allowed
    vsch_small = _run_e2e_arm_hmm_profile(
        psi_deg=5.5, bin_profile=lambda _t, _d: (0.12, 0.05), psi_prev_deg=0.0, anchored=False, enable_ch2=False, n_bins_target=10,
    )
    assert vsch_small["sch_g"] < bgref.ARM_CH1_SCHUR_GUARD_MAX
    assert (int(vsch_small["mask"]) & 2) == 0

    vsch_large = _run_e2e_arm_hmm_profile(
        psi_deg=15.0, bin_profile=lambda _t, _d: (0.12, 0.05), psi_prev_deg=0.0, anchored=False, enable_ch2=False, n_bins_target=10,
    )
    assert vsch_large["sch_g"] < bgref.ARM_CH1_SCHUR_GUARD_MAX
    assert (int(vsch_large["mask"]) & 2) != 0


def test_g8_nc_acceptance_and_every_subcondition_rejection():
    """Verify G8_NC publishes non-collinear 10..13 deg solves and rejects every failed sub-condition."""
    # Constants & hard physical Ch2 calibration floor untouched
    assert bgref.ARM_CH2_SIG_CAL_MAX_DEG == 8.0
    assert bgref.ARM_G8_NC_SIG_MAX_DEG == 13.0
    assert bgref.ARM_G8_NC_SCH_G_MIN == 0.45
    assert bgref.ARM_G8_NC_SCH_BLK_MIN == 0.095
    assert bgref.ARM_G8_NC_SLOC_MIN == 0.92
    assert bgref.ARM_G8_NC_MFAR_MIN_NATS == 3.5
    assert bgref.ARM_G8_NC_AB_MIN == 4

    # 1. End-to-end G8_NC acceptance: posterior sig strictly in (10.0, 13.0] deg with high sch_g & sch_blk
    g8nc_cold = _run_e2e_arm_hmm_profile(
        psi_deg=14.0, bin_profile=lambda _t, _d: (0.0, 0.105),
        psi_prev_deg=0.0, anchored=False, enable_ch2=False, tilt_deg=38.0, n_bins_target=6,
    )
    assert bgref.ARM_HMM_G8_SIG_MAX_DEG < g8nc_cold["bin_sig"] <= bgref.ARM_G8_NC_SIG_MAX_DEG, f"Expected sig in (10,13]: {g8nc_cold}"
    assert g8nc_cold["sch_g"] >= bgref.ARM_G8_NC_SCH_G_MIN
    assert g8nc_cold["sch_blk"] >= bgref.ARM_G8_NC_SCH_BLK_MIN
    assert g8nc_cold["bin_sloc"] >= bgref.ARM_G8_NC_SLOC_MIN
    assert g8nc_cold["bin_mfar"] >= bgref.ARM_G8_NC_MFAR_MIN_NATS
    assert g8nc_cold["ab"] >= bgref.ARM_G8_NC_AB_MIN
    assert (int(g8nc_cold["mask"]) & 2) != 0, f"G8_NC should publish cold non-collinear solve: {g8nc_cold}"
    assert abs(float(wrap_deg(float(g8nc_cold["psi_out"]) - 14.0))) < 3.0

    # Anchored arm also computes (sch_g, sch_blk) and accepts G8_NC
    g8nc_anch = _run_e2e_arm_hmm_profile(
        psi_deg=14.0, bin_profile=lambda _t, _d: (0.0, 0.105),
        psi_prev_deg=0.0, anchored=True, enable_ch2=False, tilt_deg=38.0, n_bins_target=6,
    )
    assert bgref.ARM_HMM_G8_SIG_MAX_DEG < g8nc_anch["bin_sig"] <= bgref.ARM_G8_NC_SIG_MAX_DEG
    assert (int(g8nc_anch["mask"]) & 2) != 0

    # 2. Sub-condition rejection (e2e): ab < 4 (3 bins) -> REJECTED even with high sch_g & sch_blk
    fail_ab = _run_e2e_arm_hmm_profile(
        psi_deg=14.0, bin_profile=lambda _t, _d: (0.0, 0.22),
        psi_prev_deg=0.0, anchored=True, enable_ch2=False, tilt_deg=55.0, n_bins_target=3, u_base=0.18, u_amp=0.05,
    )
    assert fail_ab["ab"] == 3 and fail_ab["ab"] < bgref.ARM_G8_NC_AB_MIN
    assert bgref.ARM_HMM_G8_SIG_MAX_DEG < fail_ab["bin_sig"] <= bgref.ARM_G8_NC_SIG_MAX_DEG, f"Need sig in (10,13]: {fail_ab}"
    assert fail_ab["bin_sloc"] >= bgref.ARM_G8_NC_SLOC_MIN
    assert fail_ab["bin_mfar"] >= bgref.ARM_G8_NC_MFAR_MIN_NATS
    assert (int(fail_ab["mask"]) & 2) == 0, f"ab < 4 must reject G8_NC: {fail_ab}"

    # 3. Sub-condition rejection (e2e): sig > 13.0 deg -> REJECTED
    fail_sig = _run_e2e_arm_hmm_profile(
        psi_deg=14.0, bin_profile=lambda _t, _d: (0.0, 0.050),
        psi_prev_deg=0.0, anchored=True, enable_ch2=False, tilt_deg=38.0, n_bins_target=6,
    )
    assert fail_sig["bin_sig"] > bgref.ARM_G8_NC_SIG_MAX_DEG
    assert (int(fail_sig["mask"]) & 2) == 0, f"sig > 13.0 must reject G8_NC: {fail_sig}"

    # 4. Sub-condition rejection (e2e): sch_g < 0.45 (with sig in (10, 13], sloc >= 0.92, mfar >= 3.5) -> REJECTED
    fail_sch_g = _run_e2e_arm_hmm_profile(
        psi_deg=14.0, bin_profile=lambda _t, _d: (0.108, 0.068),
        psi_prev_deg=0.0, anchored=True, enable_ch2=False, tilt_deg=38.0, n_bins_target=7,
    )
    assert bgref.ARM_HMM_G8_SIG_MAX_DEG < fail_sch_g["bin_sig"] <= bgref.ARM_G8_NC_SIG_MAX_DEG, f"Need sig in (10,13]: {fail_sch_g}"
    assert fail_sch_g["bin_sloc"] >= bgref.ARM_G8_NC_SLOC_MIN
    assert fail_sch_g["bin_mfar"] >= bgref.ARM_G8_NC_MFAR_MIN_NATS
    assert fail_sch_g["sch_g"] < bgref.ARM_G8_NC_SCH_G_MIN
    assert (int(fail_sch_g["mask"]) & 2) == 0, f"sch_g < 0.45 must reject G8_NC: {fail_sch_g}"

    # 5. Sub-condition rejection (e2e): mirage sch_blk < 0.095 (with sch_g >= 0.45, sig in (10, 13], anchored=True) -> REJECTED
    def mirage_11deg(t_s: float, dur_s: float) -> tuple[float, float]:
        return (+0.105 if t_s < 0.5 * dur_s else -0.105), 0.005

    fail_sch_blk = _run_e2e_arm_hmm_profile(
        psi_deg=14.0, bin_profile=mirage_11deg,
        psi_prev_deg=0.0, anchored=True, enable_ch2=False, tilt_deg=38.0, n_bins_target=6,
    )
    assert bgref.ARM_HMM_G8_SIG_MAX_DEG < fail_sch_blk["bin_sig"] <= bgref.ARM_G8_NC_SIG_MAX_DEG, f"Need sig in (10,13]: {fail_sch_blk}"
    assert fail_sch_blk["bin_sloc"] >= bgref.ARM_G8_NC_SLOC_MIN
    assert fail_sch_blk["bin_mfar"] >= bgref.ARM_G8_NC_MFAR_MIN_NATS
    assert fail_sch_blk["sch_g"] >= bgref.ARM_G8_NC_SCH_G_MIN
    assert fail_sch_blk["sch_blk"] < bgref.ARM_G8_NC_SCH_BLK_MIN
    assert (int(fail_sch_blk["mask"]) & 2) == 0, f"sch_blk < 0.095 must reject G8_NC: {fail_sch_blk}"

    # 6. Sub-condition rejection (e2e): ch2_bins_used > 0 with 10 < sig <= 13 -> REJECTED
    fail_ch2 = _run_e2e_arm_hmm_profile(
        psi_deg=14.0, bin_profile=lambda _t, _d: (0.0, 0.105),
        psi_prev_deg=0.0, anchored=True, enable_ch2=True,
        tilt_deg=41.0, tilt_deg_other=46.0, n_bins_target=6,
    )
    assert fail_ch2["ch2_bins_stat"] >= 1.0, f"Need ch2_bins_used > 0: {fail_ch2}"
    assert bgref.ARM_HMM_G8_SIG_MAX_DEG < fail_ch2["bin_sig"] <= bgref.ARM_G8_NC_SIG_MAX_DEG, f"Need sig in (10,13]: {fail_ch2}"
    assert fail_ch2["bin_sloc"] >= bgref.ARM_G8_NC_SLOC_MIN
    assert fail_ch2["bin_mfar"] >= bgref.ARM_G8_NC_MFAR_MIN_NATS
    assert fail_ch2["ab"] >= bgref.ARM_G8_NC_AB_MIN
    assert fail_ch2["sch_g"] >= bgref.ARM_G8_NC_SCH_G_MIN
    assert fail_ch2["sch_blk"] >= bgref.ARM_G8_NC_SCH_BLK_MIN
    assert (int(fail_ch2["mask"]) & 2) == 0, f"ch2_bins_used > 0 must reject G8_NC: {fail_ch2}"

    # 7. Sub-condition rejection (e2e): swap-contaminated window (sb * 4 >= ab) with 10 < sig <= 13 -> REJECTED
    fail_swap = _run_e2e_arm_hmm_profile(
        psi_deg=14.0, bin_profile=lambda _t, _d: (0.0, 0.105),
        psi_prev_deg=0.0, anchored=True, enable_ch2=False,
        tilt_deg=38.0, n_bins_target=8, swap_bins=(0, 1),
    )
    assert fail_swap["sb"] >= 2 and fail_swap["sb"] * 4 >= fail_swap["ab"], f"Need sb*4 >= ab: {fail_swap}"
    assert fail_swap["ab"] >= bgref.ARM_G8_NC_AB_MIN
    assert bgref.ARM_HMM_G8_SIG_MAX_DEG < fail_swap["bin_sig"] <= bgref.ARM_G8_NC_SIG_MAX_DEG, f"Need sig in (10,13]: {fail_swap}"
    assert fail_swap["bin_sloc"] >= bgref.ARM_G8_NC_SLOC_MIN
    assert fail_swap["bin_mfar"] >= bgref.ARM_G8_NC_MFAR_MIN_NATS
    assert fail_swap["sch_g"] >= bgref.ARM_G8_NC_SCH_G_MIN
    assert fail_swap["sch_blk"] >= bgref.ARM_G8_NC_SCH_BLK_MIN
    assert (int(fail_swap["mask"]) & 2) == 0, f"sb*4 >= ab must reject G8_NC: {fail_swap}"

    # 8. Direct production `_arm_g8_gate_passes_njit` exhaustive boundary verification
    gate = bgref._arm_g8_gate_passes_njit
    assert bgref.ARM_G8_NC_MED_RES_MAX_M == 0.025
    # G8_NC passing baseline, exact boundary, and isolated single-bin cross-arm dance (sb=1, ab=14 -> 4 < 14)
    assert bool(gate(4, False, 0, 0, 0.93, 12.5, 3.6, 0.50, 0.12, 0.010)) is True
    assert bool(gate(4, False, 0, 0, 0.92, 13.0, 3.5, 0.45, 0.095, 0.025)) is True
    assert bool(gate(14, False, 0, 1, 0.93, 12.5, 3.6, 0.50, 0.12, 0.014)) is True
    # Every single G8_NC sub-condition rejection
    assert bool(gate(4, False, 0, 0, 0.93, 13.01, 3.6, 0.50, 0.12, 0.010)) is False  # sig > 13.0
    assert bool(gate(4, False, 0, 0, 0.919, 12.5, 3.6, 0.50, 0.12, 0.010)) is False  # sloc < 0.92
    assert bool(gate(4, False, 0, 0, 0.93, 12.5, 3.49, 0.50, 0.12, 0.010)) is False  # mfar < 3.5
    assert bool(gate(4, False, 0, 0, 0.93, 12.5, 3.6, 0.449, 0.12, 0.010)) is False  # sch_g < 0.45
    assert bool(gate(4, False, 0, 0, 0.93, 12.5, 3.6, 0.50, 0.094, 0.010)) is False  # sch_blk < 0.095
    assert bool(gate(3, False, 0, 0, 0.93, 12.5, 3.6, 0.50, 0.12, 0.010)) is False   # ab < 4
    assert bool(gate(4, False, 1, 0, 0.93, 12.5, 3.6, 0.50, 0.12, 0.010)) is False   # ch2_bins_used > 0
    assert bool(gate(4, False, 0, 1, 0.93, 12.5, 3.6, 0.50, 0.12, 0.010)) is False   # sb * 4 >= ab (4 >= 4)
    assert bool(gate(10, False, 0, 3, 0.93, 12.5, 3.6, 0.50, 0.12, 0.010)) is False  # sb * 4 >= ab (12 >= 10)
    assert bool(gate(11, False, 0, 0, 0.99, 10.18, 6.1, 0.65, 0.60, 0.026)) is False  # med_res > 0.025 (Case B swap)
    # NaN inputs fail closed
    assert bool(gate(4, False, 0, 0, 0.93, math.nan, 3.6, 0.50, 0.12, 0.010)) is False
    assert bool(gate(4, False, 0, 0, math.nan, 12.5, 3.6, 0.50, 0.12, 0.010)) is False
    assert bool(gate(4, False, 0, 0, 0.93, 12.5, math.nan, 0.50, 0.12, 0.010)) is False
    assert bool(gate(4, False, 0, 0, 0.93, 12.5, 3.6, math.nan, 0.12, 0.010)) is False
    assert bool(gate(4, False, 0, 0, 0.93, 12.5, 3.6, 0.50, math.nan, 0.010)) is False
    assert bool(gate(4, False, 0, 0, 0.93, 12.5, 3.6, 0.50, 0.12, math.nan)) is False
    # Standard G8 (sig <= 10.0) still passes regardless of ch2_bins_used, sb, med_res, or low sch_g/sch_blk
    assert bool(gate(2, False, 1, 1, 0.86, 9.5, 3.1, 0.10, 0.02, 0.045)) is True
    assert bool(gate(0, True, 0, 0, 0.86, 9.5, 3.1, 0.10, 0.02, 1.0)) is True
    assert bool(gate(1, False, 0, 0, 0.86, 9.5, 3.1, 0.10, 0.02, 0.010)) is False


def test_carry_attachment_slots_2_7_8_and_reset_stops(tmp_path: Path):
    """`carry_attachment()` carries seeded mount across yaw taps for (2, 7, 8) and halts on full/mounting."""
    def _run_case(
        reset_events: list[dict],
        *,
        use_rmo: bool = True,
        rmo_l_overrides: dict[int, list[float]] | None = None,
        rmo_r_overrides: dict[int, list[float]] | None = None,
        disconnect_slots: tuple[int, ...] = (),
        case_tag: str = "",
    ) -> tuple[np.ndarray, np.ndarray]:
        rec_path = tmp_path / f"rec_{abs(hash((json.dumps(reset_events), case_tag)))}_{int(use_rmo)}.slimebin"
        sidecar = rec_path.with_name(rec_path.stem + "_resets.jsonl")
        sidecar.write_text("\n".join(json.dumps(e) for e in reset_events) + "\n", encoding="utf-8")

        n_fr = 12
        rc = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=np.int32)
        flags = np.full(n_fr, sum(1 << (HR_FLAG_IMU_CONN_BASE + j) for j in range(9)), dtype=np.uint32)
        for dj in disconnect_slots:
            flags[0] &= ~np.uint32(1 << (HR_FLAG_IMU_CONN_BASE + dj))

        raw_q = np.zeros((n_fr, 9, 4), dtype=np.float64)
        adj_q = np.zeros((n_fr, 9, 4), dtype=np.float64)
        rmo_l = np.zeros((9, 4), dtype=np.float64)
        rmo_r = np.zeros((9, 4), dtype=np.float64)

        raw_rot = Rotation.from_euler("xyz", [12.0, -25.0, 8.0], degrees=True)
        world_rot = Rotation.from_euler("y", 30.0, degrees=True)
        rec_mount = Rotation.from_euler("z", 15.0, degrees=True)
        seed_mount = Rotation.from_euler("z", -20.0, degrees=True)
        yaw_tap = Rotation.from_euler("y", 40.0, degrees=True)

        for j in range(9):
            raw_q[:, j] = raw_rot.as_quat(scalar_first=True)
            rmo_l[j] = world_rot.as_quat(scalar_first=True)
            rmo_r[j] = seed_mount.as_quat(scalar_first=True)
            # Epoch 1..4 recorded adjusted quaternions
            adj_q[0:3, j] = (world_rot * raw_rot * rec_mount).as_quat(scalar_first=True)
            adj_q[3:6, j] = (yaw_tap * world_rot * raw_rot * rec_mount).as_quat(scalar_first=True)
            adj_q[6:9, j] = (yaw_tap * yaw_tap * world_rot * raw_rot * rec_mount).as_quat(scalar_first=True)
            adj_q[9:12, j] = (yaw_tap * yaw_tap * yaw_tap * world_rot * raw_rot * rec_mount).as_quat(scalar_first=True)

        if rmo_l_overrides:
            for j, qv in rmo_l_overrides.items():
                rmo_l[j] = np.asarray(qv, dtype=np.float64)
        if rmo_r_overrides:
            for j, qv in rmo_r_overrides.items():
                rmo_r[j] = np.asarray(qv, dtype=np.float64)

        adj_orig = adj_q.copy()
        arrays = SimpleNamespace(
            rc=rc,
            flags=flags,
            imu_raw_q=raw_q,
            imu_adj_q=adj_q,
            rmo_rc=np.array([1], dtype=np.int32),
            rmo_l_wxyz=rmo_l,
            rmo_r_wxyz=rmo_r,
        )
        recording = SimpleNamespace(path=rec_path)
        seed = {"use_raw_mount_override": use_rmo}
        rr.carry_attachment(arrays, recording, seed, 0)
        return adj_orig, arrays.imu_adj_q

    def _ang_deg(q1: np.ndarray, q2: np.ndarray) -> float:
        d = min(1.0, abs(float(np.dot(q1, q2))))
        return math.degrees(2.0 * math.acos(d))

    # Case 1: rc=2 is ["yaw"], rc=3 is ["full"], rc=4 is ["yaw"]
    orig, out = _run_case([
        {"resetCounter": 2, "type": "yaw"},
        {"resetCounter": 3, "type": "full"},
        {"resetCounter": 4, "type": "yaw"},
    ])
    for j in (2, 7, 8):
        # Seed epoch rc=1 untouched
        assert _ang_deg(orig[0, j], out[0, j]) < 1e-6
        # Confirmed yaw tap rc=2 receives 35 deg mount correction (-20 - 15)
        assert abs(_ang_deg(orig[3, j], out[3, j]) - 35.0) < 1e-4
        # Full reset rc=3 stops carry cleanly (rc=3 and rc=4 untouched)
        assert _ang_deg(orig[6, j], out[6, j]) < 1e-6
        assert _ang_deg(orig[9, j], out[9, j]) < 1e-6
    for j in (0, 1, 3, 4, 5, 6):
        assert _ang_deg(orig[3, j], out[3, j]) < 1e-6

    # Case 2: rc=2 is ["yaw"], rc=3 is ["mounting"] -> rc=2 carried, rc=3 halted
    orig2, out2 = _run_case([
        {"resetCounter": 2, "type": "yaw"},
        {"resetCounter": 3, "type": "mounting"},
    ])
    for j in (2, 7, 8):
        assert abs(_ang_deg(orig2[3, j], out2[3, j]) - 35.0) < 1e-4
        assert _ang_deg(orig2[6, j], out2[6, j]) < 1e-6

    # Case 3: use_raw_mount_override=False -> strict no-op
    orig3, out3 = _run_case([{"resetCounter": 2, "type": "yaw"}], use_rmo=False)
    for j in (2, 7, 8):
        assert _ang_deg(orig3[3, j], out3[3, j]) < 1e-6

    # Case 4a: Zero-norm rmo_l_wxyz[7] and NaN rmo_r_wxyz[8] (both connected) -> no ValueError, 7..8 unchanged, j=2 carries 35 deg
    orig4a, out4a = _run_case(
        [{"resetCounter": 2, "type": "yaw"}],
        rmo_l_overrides={7: [0.0, 0.0, 0.0, 0.0]},
        rmo_r_overrides={8: [math.nan, 0.0, 0.0, 0.0]},
        case_tag="zero_nan_conn",
    )
    assert np.array_equal(orig4a[:, 7:9], out4a[:, 7:9])
    assert abs(_ang_deg(orig4a[3, 2], out4a[3, 2]) - 35.0) < 1e-4

    # Case 4b: Disconnected slot 7 in flags[0] (plus zero-norm rmo_l_wxyz[7] and NaN rmo_r_wxyz[8]) -> no ValueError, 7..8 unchanged, j=2 carries 35 deg
    orig4b, out4b = _run_case(
        [{"resetCounter": 2, "type": "yaw"}],
        rmo_l_overrides={7: [0.0, 0.0, 0.0, 0.0]},
        rmo_r_overrides={8: [math.nan, 0.0, 0.0, 0.0]},
        disconnect_slots=(7,),
        case_tag="disc7_zero_nan",
    )
    assert np.array_equal(orig4b[:, 7:9], out4b[:, 7:9])
    assert abs(_ang_deg(orig4b[3, 2], out4b[3, 2]) - 35.0) < 1e-4

    # Case 4c: Disconnected slot 7 alone (with valid unit rmo_l/rmo_r) -> flags[0] guard skips slot 7 while j=2,8 carry 35 deg
    orig4c, out4c = _run_case(
        [{"resetCounter": 2, "type": "yaw"}],
        disconnect_slots=(7,),
        case_tag="disc7_only",
    )
    assert np.array_equal(orig4c[:, 7], out4c[:, 7])
    assert abs(_ang_deg(orig4c[3, 2], out4c[3, 2]) - 35.0) < 1e-4
    assert abs(_ang_deg(orig4c[3, 8], out4c[3, 8]) - 35.0) < 1e-4


def test_zero_arena_byte_growth():
    """Verify exact 0 B `_Arena` growth relative to `e4634c5` baseline (`6,800,371 B`)."""
    arena = bgref._Arena()
    exact_bytes = int(arena.exactBytes())
    assert exact_bytes <= bgref.MAX_ARENA_BYTES
    assert exact_bytes == 6_800_371
