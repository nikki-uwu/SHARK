"""Unit tests for Event B Ch1 2D collinearity + magnitude Schur arm guard (V_SCH25_SCL).

Invariant:
    1. `_arm_ch1_fisher_schur_njit` computes the exact Cauchy-weighted Schur complement
       fraction `1 - I_pd^2 / (I_pp * I_dd)` over active non-swapped Ch1 bins, matching
       the closed-form `t_half^2 / (t_mean^2 + t_half^2)` on synthetic packed arm data.
    2. In `_bgref_run_arm_hmm_njit`, when `ch2_bins_used == 0`, `ab_ch1 >= 1`, the arm
       is cold/unanchored, G8 would otherwise publish, `|wrap_deg(psi_cand - psi_prev)|
       < 10.0 deg`, and `sch_g < 0.25`, Ch1 bin log-likelihoods are scaled by `sch_g`
       and the circular HMM is re-run, blocking collinear false pulls (G8 sig_loc > 10
       deg) and widening the exiting prior.
    3. Non-collinear geometry (`sch_g >= 0.25`), large cold rescues (`|dpsi| >= 10 deg`,
       including +/-180 deg wrap-around), anchored arms, Ch2-assisted windows
       (`ch2_bins_used >= 1`), and `BG_SU_SNAP_ARM_STATE_VALID == 0` fallback semantics
       all behave deterministically without blocking valid publications.

Tier: Tier 1 (pure logic/physics, parallel-safe, zero shared mutable state).
Headroom budget: 1 thread, < 64 MB RAM, < 2 s runtime (OMP/OPENBLAS/MKL/NUMBA/TORCH=1).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from shark_py.shark import bg_reference_estimator as bgref
from shark_py.slimevr.math_quat import DEG_TO_RAD, RAD_TO_DEG, wrap_deg


def _build_closed_form_packed(
    psi_deg: float,
    t_mean: float,
    t_half: float,
    *,
    l_ua: float = 0.28,
    d_m: float = 0.36,
    u: float = 0.14,
    tilt_deg: float = 45.0,
    d_sh: float = 0.40,
    n_bins: int = 9,
    samples_per_bin: int = 20,
    wb: float = 1.0,
) -> tuple[bgref.BgRefState, np.ndarray, np.ndarray]:
    """Build exact closed-form packed Ch1 arm buffers where res == 0 and wc == 1.

    With av = u*cos(psi) + t_i*sin(psi), bv = u*sin(psi) - t_i*cos(psi),
    cv = d_m^2 + 2*l_ua*u, linearizing at psi gives:
      r = d_m, res = 0, wc = 1.0, g = l_ua * t_i / d_m,
    and splitting each bin 50/50 at t_mean +/- t_half gives:
      sch_g = t_half^2 / (t_mean^2 + t_half^2) exactly.
    """
    bg = bgref.make_bgref_state()
    ta = bg.arena_trk_a
    gobs = bg.arena_grid_obs
    glw = bg.arena_grid_locw
    ta[:] = 0.0
    gobs[:] = 0.0
    glw[:] = 0.0

    psi_rad = math.radians(psi_deg)
    cp = math.cos(psi_rad)
    sp = math.sin(psi_rad)
    cv = d_m * d_m + 2.0 * l_ua * u

    q_idx = 0
    ch1_weff = np.zeros(n_bins, dtype=np.float64)
    deff_bins = np.full(n_bins, d_m, dtype=np.float64)
    d2 = bgref.ARM_HMM_CAUCHY_DELTA_M ** 2
    id2 = 1.0 / d2
    i2s2 = 0.5 / (bgref.ARM_HMM_SIGMA_GEOM_M ** 2)
    t2u = 2.0 * l_ua

    half_n = samples_per_bin // 2
    for m in range(n_bins):
        q0 = q_idx
        for i in range(samples_per_bin):
            ti = (t_mean + t_half) if i < half_n else (t_mean - t_half)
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

        # Populate exact Ch1 log-likelihood curve across ARM_HMM_K grid
        llo = bgref.HMM_LL_OFF + m * bgref.ARM_HMM_K
        mxll = -1e30
        inv_nu = 1.0 / float(samples_per_bin)
        for k in range(bgref.ARM_HMM_K):
            cg = bgref.ARM_HMM_COS[k]
            sg = bgref.ARM_HMM_SIN[k]
            sr = 0.0
            for q in range(q0, q1):
                bo = q * bgref.ARM_PACK_STRIDE
                av_ = float(ta[bo + 1])
                bv_ = float(ta[bo + 2])
                cv_ = float(ta[bo + 3])
                r = math.sqrt(max(1e-12, cv_ - t2u * (av_ * cg + bv_ * sg)))
                res = r - d_m
                sr += d2 * math.log1p(res * res * id2)
            llv = -wb * i2s2 * (sr * inv_nu)
            gobs[llo + k] = llv
            if llv > mxll:
                mxll = llv
        gobs[llo : llo + bgref.ARM_HMM_K] -= mxll

    return bg, ch1_weff, deff_bins


def _run_closed_form_hmm_with_guard(
    psi_deg: float,
    t_mean: float,
    t_half: float,
    *,
    psi_prev_deg: float = 0.0,
    anchored: bool = False,
    ch2_bins_used: int = 0,
    snap_state_valid: bool = True,
    pub_valid: bool = False,
    pub_rc: int = 1,
    pub_arm_mask: int = 0,
    pub_psi_deg: float = 0.0,
    wb: float = 1.0,
) -> dict[str, float | bool]:
    """Run exact closed-form Ch1 HMM + Schur guard decision mirroring bg_reference_estimator."""
    side = 1
    asl = 7 + side
    n_bins = 9
    l_ua = 0.28
    bg, ch1_weff, deff_bins = _build_closed_form_packed(
        psi_deg, t_mean, t_half, l_ua=l_ua, n_bins=n_bins, wb=wb,
    )
    gobs = bg.arena_grid_obs
    glw = bg.arena_grid_locw
    cdhw = bg.arena_chain_f64[bgref.CHN_DHW : bgref.CHN_DHW + 72]
    cld = bg.arena_chain_f64[bgref.CHN_LDIFF : bgref.CHN_LDIFF + 72]
    seg_t0 = bg.arena_seg_f64[0]
    seg_rc = bg.arena_seg_i32[2]
    seg_t0[0] = 0.0
    seg_rc[0] = 1
    acv = bg.arena_work_bool[bgref.WKB_ARM_CAND_V : bgref.WKB_ARM_CAND_V + 2]
    acrc = bg.arena_work_i32[bgref.WKI_ARM_CAND_RC : bgref.WKI_ARM_CAND_RC + 2]
    act = bg.arena_work_f64[bgref.WK_ARM_CAND_T : bgref.WK_ARM_CAND_T + 2]

    bg.solve_u8[bgref.BG_SU_SNAP_ARM_STATE_VALID] = 1 if snap_state_valid else 0
    bg.solve_f64[bgref.BG_SF_SNAP_ARM_PSI_R] = psi_prev_deg
    bg.solve_u8[bgref.BG_SU_SNAP_ARM_ANCHORED_R] = 1 if anchored else 0
    bg.pub_u8[bgref.BG_PU_VALID] = 1 if pub_valid else 0
    bg.pub_i64[bgref.BG_PI_RC] = pub_rc
    bg.pub_i64[bgref.BG_PI_ARM_MASK] = pub_arm_mask
    bg.pub_psi[asl] = pub_psi_deg

    t_next = 20.0
    bgref._arm_circular_hmm_1d_njit(
        gobs, glw, cdhw, cld, seg_t0, seg_rc, acv, acrc, act,
        side, asl, n_bins, False, False, 0.0, t_next, True,
    )
    prior_before = glw[
        bgref.LOCW_ARM_PRIOR_CAND + side * bgref.ARM_HMM_K :
        bgref.LOCW_ARM_PRIOR_CAND + (side + 1) * bgref.ARM_HMM_K
    ].copy()
    nm_p = n_bins - 2
    nmo_p = bgref.HMM_BIN_META_OFF + nm_p * bgref.HMM_BIN_META_STRIDE
    sig_before = float(gobs[nmo_p + bgref.BM_SIGLOC])

    fired = False
    sch_g = 1.0
    if ch2_bins_used == 0 and n_bins >= 1:
        if bg.solve_u8[bgref.BG_SU_SNAP_ARM_STATE_VALID] != 0:
            prev_p = float(bg.solve_f64[bgref.BG_SF_SNAP_ARM_PSI_R])
            is_anch = bool(bg.solve_u8[bgref.BG_SU_SNAP_ARM_ANCHORED_R] != 0)
        else:
            pub_has = (
                (bg.pub_u8[bgref.BG_PU_VALID] != 0)
                and (int(bg.pub_i64[bgref.BG_PI_RC]) == int(seg_rc[0]))
                and ((int(bg.pub_i64[bgref.BG_PI_ARM_MASK]) & (1 << side)) != 0)
            )
            prev_p = float(bg.pub_psi[asl]) if pub_has else 0.0
            is_anch = pub_has
        if not is_anch:
            g8_pass = (
                float(gobs[nmo_p + bgref.BM_SLOC]) >= bgref.ARM_HMM_G8_SLOC_MIN
                and float(gobs[nmo_p + bgref.BM_SIGLOC]) <= bgref.ARM_HMM_G8_SIG_MAX_DEG
                and float(gobs[nmo_p + bgref.BM_MFAR]) >= bgref.ARM_HMM_G8_MFAR_MIN_NATS
            )
            if g8_pass:
                psi_cand = float(wrap_deg(float(gobs[nmo_p + bgref.BM_THSM]) * RAD_TO_DEG))
                if abs(float(wrap_deg(psi_cand - prev_p))) < bgref.ARM_CH1_SCHUR_GUARD_DPSI_DEG:
                    sch_g = float(bgref._arm_ch1_fisher_schur_njit(
                        bg.arena_trk_a, gobs, glw, ch1_weff, deff_bins, n_bins, l_ua,
                    ))
                    if sch_g < bgref.ARM_CH1_SCHUR_GUARD_MAX:
                        fired = True
                        for mm in range(n_bins):
                            if ch1_weff[mm] > 0.0 and glw[bgref.LOCW_BIN_SWAP + mm] < 0.5:
                                llo_m = bgref.HMM_LL_OFF + mm * bgref.ARM_HMM_K
                                gobs[llo_m : llo_m + bgref.ARM_HMM_K] *= sch_g
                        bgref._arm_circular_hmm_1d_njit(
                            gobs, glw, cdhw, cld, seg_t0, seg_rc, acv, acrc, act,
                            side, asl, n_bins, False, False, 0.0, t_next, True,
                        )

    prior_after = glw[
        bgref.LOCW_ARM_PRIOR_CAND + side * bgref.ARM_HMM_K :
        bgref.LOCW_ARM_PRIOR_CAND + (side + 1) * bgref.ARM_HMM_K
    ].copy()
    sig_after = float(gobs[nmo_p + bgref.BM_SIGLOC])
    sloc_after = float(gobs[nmo_p + bgref.BM_SLOC])
    mfar_after = float(gobs[nmo_p + bgref.BM_MFAR])
    psi_out = float(wrap_deg(float(gobs[nmo_p + bgref.BM_THSM]) * RAD_TO_DEG))
    pub_ok = (
        sloc_after >= bgref.ARM_HMM_G8_SLOC_MIN
        and sig_after <= bgref.ARM_HMM_G8_SIG_MAX_DEG
        and mfar_after >= bgref.ARM_HMM_G8_MFAR_MIN_NATS
    )
    # Peak probability of exiting prior drops when prior is widened
    peak_before = float(np.max(np.exp(prior_before)))
    peak_after = float(np.max(np.exp(prior_after)))
    return {
        "fired": fired,
        "sch_g": sch_g,
        "sig_before": sig_before,
        "sig_after": sig_after,
        "psi_out": psi_out,
        "pub_ok": pub_ok,
        "peak_before": peak_before,
        "peak_after": peak_after,
    }


def _quat_from_y_axis(ux: float, uy: float, uz: float) -> tuple[float, float, float]:
    """Return packed q3 (qx, qy, qz with qw >= 0) whose column-1 equals (ux, uy, uz)."""
    n = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / n, uy / n, uz / n
    # Minimal-arc rotation from (0, 1, 0) to (ux, uy, uz)
    c = max(-1.0, min(1.0, uy))
    if c > 1.0 - 1e-12:
        return 0.0, 0.0, 0.0
    if c < -1.0 + 1e-12:
        return 1.0, 0.0, 0.0
    # Cross (0, 1, 0) x (ux, uy, uz) = (uz, 0, -ux)
    ax, az = uz, -ux
    an = math.hypot(ax, az)
    ang = math.acos(c)
    s = math.sin(0.5 * ang) / an
    return ax * s, 0.0, az * s


def _run_e2e_arm_hmm(
    psi_deg: float,
    t_mean: float,
    t_half: float,
    *,
    psi_prev_deg: float = 0.0,
    anchored: bool = False,
    enable_ch2: bool = False,
    snap_state_valid: bool = True,
    pub_valid: bool = False,
    pub_rc: int = 1,
    pub_arm_mask: int = 0,
    pub_psi_deg: float = 0.0,
    tilt_deg: float = 38.0,
    n_bins_target: int = 10,
) -> dict[str, float | int]:
    """Run the real `_bgref_run_arm_hmm_njit` end-to-end on a synthetic 50 Hz snapshot."""
    bg = bgref.make_bgref_state()
    side = 1
    asl = 7 + side
    l_ua = 0.28
    l_la = 0.265
    d_m = 0.36  # l_la + 0.095 controller grip default
    u_val = 0.14
    dt = 0.02
    dur_s = n_bins_target * bgref.ARM_HMM_DT_BIN_S + 2.0
    n_fr = int(round(dur_s / dt))

    # Bones: zero head/neck/shoulder offsets so shoulder sits cleanly at HMD = (0, 1.70, 0)
    bones = bg.priors_f64[bgref.PR_BONES_SNAP : bgref.PR_BONES_SNAP + 13]
    bones[:] = 0.0
    bones[bgref.BONE_UARM_LEN] = l_ua
    bones[bgref.BONE_LARM_LEN] = l_la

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

    bg.solve_u8[bgref.BG_SU_SNAP_ARM_STATE_VALID] = 1 if snap_state_valid else 0
    bg.solve_f64[bgref.BG_SF_SNAP_ARM_PSI_R] = psi_prev_deg
    bg.solve_u8[bgref.BG_SU_SNAP_ARM_ANCHORED_R] = 1 if anchored else 0
    bg.pub_u8[bgref.BG_PU_VALID] = 1 if pub_valid else 0
    bg.pub_i64[bgref.BG_PI_RC] = pub_rc
    bg.pub_i64[bgref.BG_PI_ARM_MASK] = pub_arm_mask
    bg.pub_psi[asl] = pub_psi_deg

    # Single valid segment covering [0, n_fr)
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

    # Grid points every 0.5 s with credible chest observation
    ml = int(math.floor(((n_fr - 1) * dt) / 0.5)) + 1
    bg.arena_seg_i32[4, 0] = 0
    bg.arena_seg_i32[5, 0] = ml
    for lm in range(ml):
        bg.arena_grid_tg[lm] = lm * 0.5
        bg.arena_grid_byte[lm * bgref.GRID_BYTE_STRIDE + bgref.GB_OBSST + 2] = np.uint8(bgref.OBS_OBSERVED)
        bg.arena_grid_diag32[lm * bgref.GRID_DIAG32_STRIDE + bgref.GD_SIGSM + 2] = np.float32(2.0)
        bg.arena_grid_vec64[lm * bgref.GRID_VEC64_STRIDE + bgref.GV_THSM + 2] = 0.0

    # Fill 50 Hz snapshot ring: arm at constant tilt_deg with slow azimuth sweep + t(time) wave
    psi_rad = math.radians(psi_deg)
    s_th = math.sin(math.radians(tilt_deg))
    c_th = math.cos(math.radians(tilt_deg))
    # Amplitude scaled by sqrt(2) so sinusoidal RMS matches binary +/-t_half variance
    t_amp = t_half * math.sqrt(2.0)
    req_flags = np.uint32(
        bgref.RFLAG_HAS_R_ARM | bgref.RFLAG_RHAND_OK | (1 << asl) | (1 << 2)
    )

    sh_y = 1.70
    for i in range(n_fr):
        t_s = i * dt
        bg.snap_t[i] = t_s
        bg.snap_rc[i] = 1
        bg.snap_flags[i] = req_flags
        bg.arena_seg_flags[i] = np.uint8(0)
        bg.snap_hp[i * 3 + 0] = np.float32(0.0)
        bg.snap_hp[i * 3 + 1] = np.float32(sh_y)
        bg.snap_hp[i * 3 + 2] = np.float32(0.0)
        bg.snap_hq[i * 3 : i * 3 + 3] = np.float32(0.0)
        # Chest identity
        bg.snap_q3[i * 27 + 2 * 3 : i * 27 + 2 * 3 + 3] = np.float32(0.0)

        # Smooth azimuth, radial reach, and tangent modulation (<< 4 Hz filtfilt, > 8 deg/s for G4/G5)
        alpha = 0.45 * math.sin(2.0 * math.pi * 0.35 * t_s)
        u_i = 0.12 + 0.07 * math.cos(2.0 * math.pi * 0.21 * t_s)
        ti = t_mean + t_amp * math.sin(2.0 * math.pi * 0.29 * t_s)

        # True upper-arm +Y axis (elbow -> shoulder): u_true = (s_th cos a, c_th, s_th sin a)
        ca, sa = math.cos(alpha), math.sin(alpha)
        # Measured upper-arm +Y axis is rotated by R_y(-psi) so R_y(+psi) * u_meas = u_true
        am = alpha + psi_rad
        ux_m, uy_m, uz_m = s_th * math.cos(am), c_th, s_th * math.sin(am)
        qx, qy, qz = _quat_from_y_axis(ux_m, uy_m, uz_m)
        bg.snap_q3[i * 27 + asl * 3 + 0] = np.float32(qx)
        bg.snap_q3[i * 27 + asl * 3 + 1] = np.float32(qy)
        bg.snap_q3[i * 27 + asl * 3 + 2] = np.float32(qz)

        # Hand relative to shoulder in world frame:
        # e_r = (ca, 0, sa), e_t = (-sa, 0, ca); hr = hr_r * e_r + hr_t * e_t + hr_y * e_y
        hr_r = -u_i / s_th
        hr_t = -ti / s_th
        # Exact sphere closure with bent elbow: ||hr + l_ua * u_true|| == d_m
        rem2 = max(1e-6, d_m * d_m - (hr_r + l_ua * s_th) ** 2 - hr_t * hr_t)
        hr_y = -l_ua * c_th + math.sqrt(rem2)
        hrx = hr_r * ca - hr_t * sa
        hrz = hr_r * sa + hr_t * ca

        bg.snap_hand[i * 6 + 3 + 0] = np.float32(hrx)
        bg.snap_hand[i * 6 + 3 + 1] = np.float32(sh_y + hr_y)
        bg.snap_hand[i * 6 + 3 + 2] = np.float32(hrz)

    m_deg = np.zeros(9, dtype=np.float64)
    m_f = np.zeros(9, dtype=np.float64)
    t_end = (n_fr - 1) * dt
    lag_s = 15.0
    t_next = 20.0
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
    ch2_bins_stat = float(bg.arena_work_f64[bgref.WK_ARM_CH2_STATS + 3 + side])
    return {
        "mask": mask,
        "psi_out": psi_out,
        "sig_out": sig_out,
        "obs_out": obs_out,
        "prior_peak": float(np.max(np.exp(prior_cand))),
        "ch2_bins_stat": ch2_bins_stat,
    }


def test_schur_fisher_closed_form_exact():
    """Verify `_arm_ch1_fisher_schur_njit` matches `t_half^2 / (t_mean^2 + t_half^2)` exactly."""
    cases = [
        (5.5, 0.12, 0.06),      # 001316-like: 0.200
        (4.8, 0.114, 0.071),    # 031059-like: ~0.2795
        (-172.0, 0.12, 0.06),   # wrap-around angle invariance: 0.200
        (25.0, 0.05, 0.10),     # high diversity: 0.800
    ]
    for psi_deg, t_mean, t_half in cases:
        bg, ch1_weff, deff_bins = _build_closed_form_packed(psi_deg, t_mean, t_half)
        sch_g = float(bgref._arm_ch1_fisher_schur_njit(
            bg.arena_trk_a, bg.arena_grid_obs, bg.arena_grid_locw,
            ch1_weff, deff_bins, 9, 0.28,
        ))
        expected = (t_half * t_half) / (t_mean * t_mean + t_half * t_half)
        assert abs(sch_g - expected) < 1e-4, f"psi={psi_deg}: got {sch_g}, expected {expected}"


def test_case1_collinear_curl_blocks_and_widens_prior():
    """Case 1 (001316-like): collinear curl (sch_g=0.200 < 0.25), cold small step -> blocked."""
    res = _run_closed_form_hmm_with_guard(
        psi_deg=5.5, t_mean=0.12, t_half=0.06, psi_prev_deg=0.0, anchored=False, ch2_bins_used=0,
    )
    assert res["fired"] is True
    assert float(res["sch_g"]) < bgref.ARM_CH1_SCHUR_GUARD_MAX
    assert float(res["sig_before"]) <= bgref.ARM_HMM_G8_SIG_MAX_DEG
    assert float(res["sig_after"]) > bgref.ARM_HMM_G8_SIG_MAX_DEG
    assert res["pub_ok"] is False
    assert float(res["peak_after"]) < float(res["peak_before"])

    # End-to-end `_bgref_run_arm_hmm_njit` verification (collinear vs anchored reference)
    e2e_blocked = _run_e2e_arm_hmm(
        psi_deg=5.5, t_mean=0.12, t_half=0.05, psi_prev_deg=0.0, anchored=False, enable_ch2=False,
    )
    e2e_unblocked = _run_e2e_arm_hmm(
        psi_deg=5.5, t_mean=0.12, t_half=0.05, psi_prev_deg=0.0, anchored=True, enable_ch2=False,
    )
    assert (int(e2e_blocked["mask"]) & 2) == 0
    assert float(e2e_blocked["sig_out"]) > bgref.ARM_HMM_G8_SIG_MAX_DEG
    assert int(e2e_blocked["obs_out"]) == bgref.OBS_UNOBSERVABLE
    assert float(e2e_blocked["prior_peak"]) < float(e2e_unblocked["prior_peak"])


def test_case2_non_collinear_small_rescue_preserved():
    """Case 2 (031059-like): non-collinear (sch_g~0.280 >= 0.25), cold small step -> preserved."""
    res = _run_closed_form_hmm_with_guard(
        psi_deg=4.8, t_mean=0.114, t_half=0.071, psi_prev_deg=0.0, anchored=False, ch2_bins_used=0,
    )
    assert res["fired"] is False
    assert float(res["sch_g"]) >= bgref.ARM_CH1_SCHUR_GUARD_MAX
    assert res["pub_ok"] is True
    assert abs(float(wrap_deg(float(res["psi_out"]) - 4.8))) < 1.5

    # End-to-end `_bgref_run_arm_hmm_njit` verification
    e2e = _run_e2e_arm_hmm(
        psi_deg=4.8, t_mean=0.10, t_half=0.075, psi_prev_deg=0.0, anchored=False, enable_ch2=False,
    )
    assert (int(e2e["mask"]) & 2) != 0
    assert abs(float(wrap_deg(float(e2e["psi_out"]) - 4.8))) < 1.5


def test_case3_large_cold_rescue_and_wraparound():
    """Case 3: collinear geometry with |dpsi| >= 10 deg (incl. wrap-around) is NOT blocked."""
    # Direct 15 deg cold step -> NOT blocked
    res_15 = _run_closed_form_hmm_with_guard(
        psi_deg=15.0, t_mean=0.12, t_half=0.06, psi_prev_deg=0.0, anchored=False, ch2_bins_used=0,
    )
    assert res_15["fired"] is False
    assert res_15["pub_ok"] is True
    assert abs(float(wrap_deg(float(res_15["psi_out"]) - 15.0))) < 1.5

    # Wrap-around 15 deg step (-172 vs +173 -> dpsi = +15 deg) -> NOT blocked
    res_wrap_15 = _run_closed_form_hmm_with_guard(
        psi_deg=-172.0, t_mean=0.12, t_half=0.06, psi_prev_deg=173.0, anchored=False, ch2_bins_used=0,
    )
    assert res_wrap_15["fired"] is False
    assert res_wrap_15["pub_ok"] is True
    assert abs(float(wrap_deg(float(res_wrap_15["psi_out"]) - (-172.0)))) < 1.5

    # Wrap-around 5 deg step (-177 vs +178 -> dpsi = +5 deg < 10 deg) -> BLOCKED
    res_wrap_5 = _run_closed_form_hmm_with_guard(
        psi_deg=-177.0, t_mean=0.12, t_half=0.06, psi_prev_deg=178.0, anchored=False, ch2_bins_used=0,
    )
    assert res_wrap_5["fired"] is True
    assert res_wrap_5["pub_ok"] is False

    # End-to-end `_bgref_run_arm_hmm_njit` checks for 15 deg & wrap-around +/-180
    e2e_15 = _run_e2e_arm_hmm(
        psi_deg=15.0, t_mean=0.12, t_half=0.05, psi_prev_deg=0.0, anchored=False, enable_ch2=False,
    )
    assert (int(e2e_15["mask"]) & 2) != 0
    assert abs(float(wrap_deg(float(e2e_15["psi_out"]) - 15.0))) < 1.5

    e2e_w15 = _run_e2e_arm_hmm(
        psi_deg=-172.0, t_mean=0.12, t_half=0.05, psi_prev_deg=173.0, anchored=False, enable_ch2=False,
    )
    assert (int(e2e_w15["mask"]) & 2) != 0
    assert abs(float(wrap_deg(float(e2e_w15["psi_out"]) - (-172.0)))) < 1.5

    e2e_w5 = _run_e2e_arm_hmm(
        psi_deg=-177.0, t_mean=0.12, t_half=0.05, psi_prev_deg=178.0, anchored=False, enable_ch2=False,
    )
    assert (int(e2e_w5["mask"]) & 2) == 0


def test_case4_bypass_and_fallback():
    """Case 4: (4a) anchored bypass, (4b) Ch2 bypass, (4c) SNAP_ARM_STATE_VALID=0 fallback."""
    # 4a: anchored=True NOT blocked (closed-form + e2e)
    res_4a = _run_closed_form_hmm_with_guard(
        psi_deg=5.5, t_mean=0.12, t_half=0.06, psi_prev_deg=0.0, anchored=True, ch2_bins_used=0,
    )
    assert res_4a["fired"] is False
    assert res_4a["pub_ok"] is True

    e2e_4a = _run_e2e_arm_hmm(
        psi_deg=5.5, t_mean=0.12, t_half=0.05, psi_prev_deg=0.0, anchored=True, enable_ch2=False,
    )
    assert (int(e2e_4a["mask"]) & 2) != 0

    # 4b: ch2_bins_used=1 NOT blocked (closed-form + e2e with real Ch2 enabled)
    res_4b = _run_closed_form_hmm_with_guard(
        psi_deg=5.5, t_mean=0.12, t_half=0.06, psi_prev_deg=0.0, anchored=False, ch2_bins_used=1,
    )
    assert res_4b["fired"] is False
    assert res_4b["pub_ok"] is True

    e2e_4b = _run_e2e_arm_hmm(
        psi_deg=5.5, t_mean=0.12, t_half=0.05, psi_prev_deg=0.0, anchored=False, enable_ch2=True,
    )
    assert float(e2e_4b["ch2_bins_stat"]) >= 1.0
    assert (int(e2e_4b["mask"]) & 2) != 0

    # 4c: BG_SU_SNAP_ARM_STATE_VALID=0 fallback:
    # pub_valid=0 -> cold fallback -> BLOCKED
    res_4c_cold = _run_closed_form_hmm_with_guard(
        psi_deg=5.5, t_mean=0.12, t_half=0.06, snap_state_valid=False, pub_valid=False, pub_arm_mask=0,
    )
    assert res_4c_cold["fired"] is True
    assert res_4c_cold["pub_ok"] is False

    e2e_4c_cold = _run_e2e_arm_hmm(
        psi_deg=5.5, t_mean=0.12, t_half=0.05, snap_state_valid=False, pub_valid=False, pub_arm_mask=0,
    )
    assert (int(e2e_4c_cold["mask"]) & 2) == 0

    # pub_valid=1, matching rc=1, & arm masked (bit 1 for right arm) -> anchored fallback -> NOT blocked
    res_4c_pub = _run_closed_form_hmm_with_guard(
        psi_deg=5.5, t_mean=0.12, t_half=0.06, snap_state_valid=False, pub_valid=True, pub_rc=1, pub_arm_mask=2, pub_psi_deg=0.0,
    )
    assert res_4c_pub["fired"] is False
    assert res_4c_pub["pub_ok"] is True

    e2e_4c_pub = _run_e2e_arm_hmm(
        psi_deg=5.5, t_mean=0.12, t_half=0.05, snap_state_valid=False, pub_valid=True, pub_rc=1, pub_arm_mask=2, pub_psi_deg=0.0,
    )
    assert (int(e2e_4c_pub["mask"]) & 2) != 0

    # pub_valid=1 & arm masked, but stale rc (BG_PI_RC=0 != seg_rc[0]=1) -> treated as cold -> BLOCKED
    res_4c_stale = _run_closed_form_hmm_with_guard(
        psi_deg=5.5, t_mean=0.12, t_half=0.06, snap_state_valid=False, pub_valid=True, pub_rc=0, pub_arm_mask=2, pub_psi_deg=0.0,
    )
    assert res_4c_stale["fired"] is True
    assert res_4c_stale["pub_ok"] is False

    e2e_4c_stale = _run_e2e_arm_hmm(
        psi_deg=5.5, t_mean=0.12, t_half=0.05, snap_state_valid=False, pub_valid=True, pub_rc=0, pub_arm_mask=2, pub_psi_deg=0.0,
    )
    assert (int(e2e_4c_stale["mask"]) & 2) == 0
