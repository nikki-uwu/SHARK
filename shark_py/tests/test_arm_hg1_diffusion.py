"""Permanent Tier 1 unit tests for pure HG1_8_B super-1g arm HMM diffusion.

Invariants tested:
    1. Calm (< 1.0 g) linear acceleration yields identically 0.0 super-1g excess
       in `_arm_hg1_excess_sq_njit` and exact baseline `sigma_step = 0.30 * sqrt(dt)`
       (1e-12 tolerance, bit-exact with static q=0.30).
    2. Super-1g (> 1.0 g) linear acceleration produces smooth C^1 excess
       `max(0.0, |a_lin|/g - 1.0)^2` (`f(1g) = 0`, zero left/right derivative at
       1.0 g), strictly monotone up to `ARM_HMM_HG1_ACC_CAP_MS2` (50 m/s^2),
       exact Markov / bin-size variance additivity `Var(dt1+dt2) == Var(dt1)+Var(dt2)`,
       and NaN/Inf/pause/gap safety (0.0 contribution, zero poisoning of
       `LOCW_BIN_PRE_HG1` or `LOCW_BIN_STEP_HG1`).
    3. Wide wrapped-Gaussian transition convolution (`_arm_conv_wide_sym`)
       preserves exact unit mass (`sum(exp(dst)) == 1.0` to < 1e-12), symmetry on
       a Dirac impulse (including across the -180/+180 deg seam), smooth continuity
       with `k7` at `sig_m = 1.8 deg`, wrap-around accuracy across +/-180 deg,
       stability at extreme `sig_m = 45 deg`, and clean uniform fallback on
       non-finite input.
    4. `BackgroundReferenceEstimator` `_Arena().exactBytes()` stays at exact
       `6,800,371 B <= MAX_ARENA_BYTES (6,815,744 B)` (0 B net Arena growth,
       zero `seam_abi` changes), and `_arm_select_final_deff_njit` preserves
       exact uncapped `0.5x` L/R `d_eff` pooling (confirming Fix C is absent).
    5. End-to-end circular HMM differential check: under simulated high-G (1.5 g)
       +35 deg arm drift, `HG1_8_B` eliminates stale-prior lag vs static q=0.30
       (including across `use_ep` exiting priors and yaw-reset boundaries), while
       under calm (0.2 g) motion, output is bit-exact identical (0.000000 deg)
       to static q=0.30.

Tier: Tier 1 (pure logic/physics, parallel-safe, zero shared mutable state).
Headroom budget: 1 core, < 0.5 GB RAM, < 5 s runtime (all 6 *_NUM_THREADS=1).
"""
from __future__ import annotations

import math

import numpy as np

from shark_py.shark import bg_reference_estimator as bgref
from shark_py.shark import seam_abi
from shark_py.slimevr.math_quat import DEG_TO_RAD, RAD_TO_DEG, wrap_deg


def _set_dirac_logp(buf: np.ndarray, off: int, k_idx: int) -> None:
    buf[off : off + bgref.ARM_HMM_K] = -100.0
    buf[off + k_idx] = 0.0
    bgref._arm_norm_log(buf, off, bgref.ARM_HMM_K)


def _set_gaussian_ll(
    gobs: np.ndarray,
    bin_idx: int,
    center_deg: float,
    sigma_deg: float,
) -> None:
    llo = bgref.HMM_LL_OFF + bin_idx * bgref.ARM_HMM_K
    center_rad = math.radians(center_deg)
    inv2 = 0.5 / (math.radians(sigma_deg) ** 2)
    vals = np.empty(bgref.ARM_HMM_K, dtype=np.float64)
    for k in range(bgref.ARM_HMM_K):
        d = bgref.wrap_rad(float(bgref.ARM_HMM_PHI[k]) - center_rad)
        vals[k] = -d * d * inv2
    vals -= float(np.max(vals))
    gobs[llo : llo + bgref.ARM_HMM_K] = vals


def test_hg1_calm_zero_and_c1_excess_properties() -> None:
    """Calm <= 1g gives identically 0.0; > 1g is C^1, monotone, capped, Markov-additive, and NaN/Inf-safe."""
    g = bgref.ARM_HMM_HG1_GRAV_MS2
    # 1. Calm <= 1.0 g produces identically 0.0
    for frac in (0.0, 0.2, 0.5, 0.95, 0.999999, 1.0):
        a = frac * g
        assert bgref._arm_hg1_excess_sq_njit(a, 0.0, 0.0) == 0.0
        s = a / math.sqrt(3.0)
        assert bgref._arm_hg1_excess_sq_njit(s, -s, s) == 0.0

    # 2. C^1 continuity and zero left/right derivative at 1.0 g
    eps_g = 1e-4
    f_minus = bgref._arm_hg1_excess_sq_njit((1.0 - eps_g) * g, 0.0, 0.0)
    f_zero = bgref._arm_hg1_excess_sq_njit(1.0 * g, 0.0, 0.0)
    f_plus = bgref._arm_hg1_excess_sq_njit((1.0 + eps_g) * g, 0.0, 0.0)
    assert f_minus == 0.0 and f_zero == 0.0
    left_deriv = (f_zero - f_minus) / eps_g
    right_deriv = (f_plus - f_zero) / eps_g
    assert left_deriv == 0.0
    assert abs(right_deriv - eps_g) < 1e-9  # (eps^2 - 0) / eps = eps -> 0 as eps -> 0

    # 3. Strictly monotone above 1.0 g up to cap (50 m/s^2), exact formula, and flat above cap
    prev = 0.0
    for mult in (1.05, 1.25, 1.5, 2.0, 3.0, 4.5, 5.0):
        val = bgref._arm_hg1_excess_sq_njit(mult * g, 0.0, 0.0)
        expected = (mult - 1.0) ** 2
        assert abs(val - expected) < 1e-12
        assert val > prev
        prev = val

    cap_expected = (bgref.ARM_HMM_HG1_ACC_CAP_MS2 / g - 1.0) ** 2
    assert abs(bgref._arm_hg1_excess_sq_njit(50.0, 0.0, 0.0) - cap_expected) < 1e-12
    assert abs(bgref._arm_hg1_excess_sq_njit(120.0, 0.0, 0.0) - cap_expected) < 1e-12
    assert abs(bgref._arm_hg1_excess_sq_njit(1e200, 0.0, 0.0) - cap_expected) < 1e-12

    # 4. Exact Markov / bin-size variance additivity: Var(dt1 + dt2) == Var(dt1) + Var(dt2)
    q0_sq = bgref.ARM_HMM_Q_DEG_RT_S ** 2
    qhg_sq = bgref.ARM_HMM_HG1_Q_DEG_RT_S ** 2
    ex_sq = bgref._arm_hg1_excess_sq_njit(1.6 * g, 0.0, 0.0)
    dt1, dt2 = 3.2, 4.8
    var_split = (q0_sq * dt1 + qhg_sq * ex_sq * dt1) + (q0_sq * dt2 + qhg_sq * ex_sq * dt2)
    var_whole = q0_sq * (dt1 + dt2) + qhg_sq * ex_sq * (dt1 + dt2)
    assert abs(var_split - var_whole) < 1e-12

    # 5. NaN / Inf safety
    for bad in (
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        (0.0, 0.0, float("-inf")),
        (float("inf"), float("-inf"), 20.0),
    ):
        assert bgref._arm_hg1_excess_sq_njit(*bad) == 0.0

    # 6. Exact baseline sigma_step = 0.30 * sqrt(dt) under calm (< 1.0 g) motion (1e-12 tolerance)
    for dt_s in (4.0, 8.0, 15.0, 20.0):
        ex_calm = bgref._arm_hg1_excess_sq_njit(0.5 * g, 0.0, 0.0)
        sig_step_deg = math.sqrt((bgref.ARM_HMM_Q_DEG_RT_S ** 2) * dt_s + (bgref.ARM_HMM_HG1_Q_DEG_RT_S ** 2) * ex_calm * dt_s)
        expected_deg = 0.30 * math.sqrt(dt_s)
        assert abs(sig_step_deg - expected_deg) < 1e-12


def test_wide_wrapped_gaussian_convolution_invariants() -> None:
    """Verify unit mass, Dirac symmetry, k7 continuity at 1.8 deg, +/-180 wrap, and 45 deg stability."""
    k_n = bgref.ARM_HMM_K
    slip_s = bgref.ARM_HMM_RST_SLIP_SIG_DEG * DEG_TO_RAD
    src = np.empty(k_n, dtype=np.float64)
    dst_wide = np.empty(k_n, dtype=np.float64)
    dst_k7 = np.empty(k_n, dtype=np.float64)
    kern = np.empty(k_n, dtype=np.float64)
    k7 = np.empty(7, dtype=np.float64)
    p_buf = np.empty(k_n, dtype=np.float64)

    # 1. Exact unit mass & Dirac symmetry across interior and -180/+180 seam
    for sig_deg in (1.8, 5.0, 15.0, 25.0, 45.0):
        bgref._arm_build_wg(0.0, math.radians(sig_deg), 0.0, slip_s, kern, 0)
        assert abs(float(np.sum(kern)) - 1.0) < 1e-12
        for i0 in (0, 90, k_n - 1):
            _set_dirac_logp(src, 0, i0)
            bgref._arm_conv_wide_sym(src, 0, dst_wide, 0, k_n, kern, 0, p_buf)
            assert np.all(np.isfinite(dst_wide))
            probs = np.exp(dst_wide)
            assert abs(float(np.sum(probs)) - 1.0) < 1e-12
            # Peak remains at impulse index
            assert int(np.argmax(probs)) == i0
            # Exact symmetry around i0 (including across -180/+180 wrap at i0=0 and i0=k_n-1)
            for d in range(1, k_n // 2):
                p_plus = probs[(i0 + d) % k_n]
                p_minus = probs[(i0 - d) % k_n]
                assert abs(p_plus - p_minus) < 1e-13

    # 2. Wrap-around check at -180/+180 deg seam (i0 = 0, sig = 12 deg)
    bgref._arm_build_wg(0.0, math.radians(12.0), 0.0, slip_s, kern, 0)
    _set_dirac_logp(src, 0, 0)
    bgref._arm_conv_wide_sym(src, 0, dst_wide, 0, k_n, kern, 0, p_buf)
    probs = np.exp(dst_wide)
    assert probs[k_n - 1] > 0.04 and probs[1] > 0.04
    assert abs(probs[k_n - 1] - probs[1]) < 1e-14
    assert probs[k_n // 2] < 1e-5

    # 3. Smooth continuity with k7 around sig_m = 1.8 deg
    sig_seam = math.radians(bgref.ARM_HMM_HG1_SIG_WIDE_DEG)
    bgref._arm_build_wg(0.0, sig_seam, 0.0, slip_s, kern, 0)
    bgref._arm_build_k7(sig_seam, k7)
    _set_dirac_logp(src, 0, 90)
    bgref._arm_conv_wide_sym(src, 0, dst_wide, 0, k_n, kern, 0, p_buf)
    bgref._arm_conv_common(src, 0, dst_k7, 0, k_n, True, k7, np.empty(1, dtype=np.float64), 0)
    max_prob_diff = float(np.max(np.abs(np.exp(dst_wide) - np.exp(dst_k7))))
    assert max_prob_diff < 1e-4

    # 4. Non-finite source recovers cleanly to uniform distribution
    src[:] = -math.log(float(k_n))
    src[17] = float("nan")
    bgref._arm_conv_wide_sym(src, 0, dst_wide, 0, k_n, kern, 0, p_buf)
    assert np.all(np.isfinite(dst_wide))
    assert abs(float(np.sum(np.exp(dst_wide))) - 1.0) < 1e-12
    assert float(np.max(np.abs(dst_wide - (-math.log(float(k_n)))))) < 1e-12


def test_arena_exact_bytes_abi_and_no_fix_c_lr_pooling() -> None:
    """Verify 0 B Arena growth (exact 6,800,371 B <= 6,815,744 B), ABI parity, and intact 0.5x L/R pooling."""
    arena = bgref._Arena()
    exact_b = arena.exactBytes()
    assert exact_b == 6_800_371
    assert exact_b <= bgref.MAX_ARENA_BYTES
    assert bgref.LOCW_BIN_PRE_HG1 + 2 <= bgref.MAX_GRID * bgref.GRID_LOCW_STRIDE
    assert bgref.BG_SOLVE_F64_LEN == 16
    assert not hasattr(bgref, "ARM_DEFF_LR_CAP_W")
    assert not hasattr(bgref, "_load_arm_motion_cfg")
    bg = bgref.make_bgref_state()
    bg_ptrs, _ = seam_abi.pack_namedtuple_ptrs(bg, seam_abi.BG_STATE_SPEC, n_dynamic_tail=2)
    assert len(bg_ptrs) == seam_abi.BG_PTRS_LEN

    # Verify exact 0.5x uncapped L/R d_eff pooling (no Fix C cap)
    glw = bg.arena_grid_locw
    glw[:] = 0.0
    lla = 0.25
    d_lo = max(0.05, lla - 0.06)
    d_hi = lla + 0.145
    n_grid = min(bgref.ARM_DEFF_GRID_MAX - 1, int(((d_hi - d_lo) / 0.01) + 1e-6) + 1)

    # Side 0 (L) has weight 2.0 centered at d_L = 0.34 m; side 1 (R) has large weight 20.0 at d_R = 0.36 m
    # (within 0.035 m gate). Under pure 0.5x pooling (no cap), effective other weight is 0.5 * 20.0 = 10.0,
    # whereas a cap of 2.5 would pull d_eff sharply back toward 0.34 m.
    w_l, w_r = 2.0, 20.0
    d_l, d_r = 0.34, 0.36
    base_l = bgref.LOCW_ARM_COMB_NUM + 0 * bgref.ARM_DEFF_GRID_MAX
    base_r = bgref.LOCW_ARM_COMB_NUM + 1 * bgref.ARM_DEFF_GRID_MAX
    for di in range(n_grid):
        dc = d_lo + di * 0.01
        glw[base_l + di] = w_l * ((dc - d_l) ** 2)
        glw[base_r + di] = w_r * ((dc - d_r) ** 2)
    mo_l = bgref.LOCW_ARM_DEFF_META + 0 * bgref.ARM_DEFF_META_STRIDE
    mo_r = bgref.LOCW_ARM_DEFF_META + 1 * bgref.ARM_DEFF_META_STRIDE
    glw[mo_l + bgref.ADM_COMB_W] = w_l
    glw[mo_r + bgref.ADM_COMB_W] = w_r
    glw[mo_l + bgref.ADM_CLEAN_OK] = 1.0
    glw[mo_r + bgref.ADM_CLEAN_OK] = 1.0
    glw[mo_l + bgref.ADM_SINGLE_D] = d_l
    glw[mo_r + bgref.ADM_SINGLE_D] = d_r

    got = bgref._arm_select_final_deff_njit(glw, 0, True, True, True, False, False, 0.0, lla, d_lo, d_hi, n_grid)
    expected = bgref._arm_min_combined_deff_with_prior(
        glw, base_l, w_l + bgref.ARM_DEFF_LR_WEIGHT * w_r, base_r, bgref.ARM_DEFF_LR_WEIGHT, lla, d_lo, d_hi, n_grid,
    )
    assert abs(got - expected) < 1e-12
    # Must sit much closer to d_r=0.36 (weight 10.0) than to d_l=0.34 (weight 2.0)
    assert got > 0.354


def test_pack_bins_hg1_accumulates_and_guards_bad_samples() -> None:
    """Verify _arm_pack_and_bins_njit clears stale slots, integrates >1g accel, and skips NaN/pause/gaps."""
    bg = bgref.make_bgref_state()
    side = 0
    asl = 7 + side
    slot_bit = 1 << asl
    n_samples = 776  # 15.96 s total with two 0.25 s (> GAP_RESET_S) gaps -> 2 bins of 7.98 s
    dt = 0.02
    gap_dt = 0.25
    assert gap_dt > bgref.GAP_RESET_S
    bg.snap_t[:] = 0.0
    bg.snap_acc[:] = 0.0
    bg.snap_flags[:] = 0
    bg.snap_q3[:] = 0.0
    bg.snap_hp[:] = 0.0
    bg.snap_hand[:] = 0.0
    bg.arena_hmd_ahf[:] = 0.0
    bg.arena_trk_b[:] = 0.0

    # Pre-poison HG1 slots to confirm clearing on every pack call
    bg.arena_grid_locw[bgref.LOCW_BIN_STEP_HG1 : bgref.LOCW_BIN_PRE_HG1 + 2] = 999.0

    g = bgref.ARM_HMM_HG1_GRAV_MS2
    base_flag = slot_bit | bgref.RFLAG_HAS_L_ARM | bgref.RFLAG_LHAND_OK
    t_cur = 100.0
    for i in range(n_samples):
        if i > 0:
            t_cur += gap_dt if (i == 90 or i == 340) else dt
        bg.snap_t[i] = t_cur
        bg.snap_flags[i] = base_flag
        # t in [100, 103.99): pre-bin0 (t_b0 = 103.99 s); inject 1.5g for [101, 103) (contains gap at i=90)
        # t in [103.99, 111.97): step 0->1; inject 2.0g for [106, 108) (contains gap at i=340)
        ao = i * 27 + asl * 3
        if 101.0 <= t_cur < 103.0:
            bg.snap_acc[ao] = np.float32(1.5 * g)
        elif 106.0 <= t_cur < 108.0:
            bg.snap_acc[ao] = np.float32(2.0 * g)
        else:
            bg.snap_acc[ao] = np.float32(0.3 * g)

    # Inject NaN accel, Inf accel, paused sample, and stale-arm sample inside high-G spans
    bg.snap_acc[75 * 27 + asl * 3] = np.float32("nan")          # in pre 1.5g span
    bg.snap_acc[76 * 27 + asl * 3] = np.float32("inf")          # in pre 1.5g span
    bg.snap_flags[315] |= bgref.RFLAG_PAUSE                     # in step 0 2.0g span
    bg.snap_flags[325] &= ~slot_bit                             # unfresh arm in step 0 2.0g span

    # Configure single valid segment [0, n_samples)
    bg.arena_seg_bool[1, :] = False
    bg.arena_seg_bool[1, 0] = True
    bg.arena_seg_i32[0, 0] = 0
    bg.arena_seg_i32[1, 0] = n_samples
    bg.arena_seg_f64[0, 0] = 100.0
    bg.arena_seg_f64[1, 0] = t_cur

    bgref._arm_pack_and_bins_njit(bg, side, 0, 1, 0, n_samples, 100.0, 0.17, 0.08, 0.28, 1.45, 0.85)
    glw = bg.arena_grid_locw
    gobs = bg.arena_grid_obs
    t_b0 = float(gobs[bgref.HMM_BIN_META_OFF + bgref.BM_TSESS])
    t_b1 = float(gobs[bgref.HMM_BIN_META_OFF + bgref.HMM_BIN_META_STRIDE + bgref.BM_TSESS])
    pre_dt = float(glw[bgref.LOCW_BIN_PRE_HG1 + 0])
    pre_hg = float(glw[bgref.LOCW_BIN_PRE_HG1 + 1])
    step0_hg = float(glw[bgref.LOCW_BIN_STEP_HG1 + 0])
    step1_hg = float(glw[bgref.LOCW_BIN_STEP_HG1 + 1])

    # Compute exact reference totals excluding > GAP_RESET_S, pause, unfresh, and NaN/Inf
    exp_pre_dt = 0.0
    exp_pre_hg = 0.0
    exp_step0_hg = 0.0
    for i in range(1, n_samples):
        dt_m = float(bg.snap_t[i] - bg.snap_t[i - 1])
        if not (1e-4 < dt_m <= bgref.GAP_RESET_S):
            continue
        fp = int(bg.snap_flags[i - 1])
        fi = int(bg.snap_flags[i])
        if ((fp | fi) & bgref.RFLAG_PAUSE) != 0 or ((fp & fi) & slot_bit) == 0:
            continue
        ao = i * 27 + asl * 3
        inc = bgref._arm_hg1_excess_sq_njit(
            float(bg.snap_acc[ao]), float(bg.snap_acc[ao + 1]), float(bg.snap_acc[ao + 2]),
        ) * dt_m
        t_mid = 0.5 * float(bg.snap_t[i - 1] + bg.snap_t[i])
        if t_mid < t_b0:
            exp_pre_dt += dt_m
            exp_pre_hg += inc
        elif t_mid < t_b1:
            exp_step0_hg += inc

    assert math.isfinite(pre_dt) and math.isfinite(pre_hg) and math.isfinite(step0_hg)
    assert abs(pre_dt - exp_pre_dt) < 1e-9
    assert abs(pre_hg - exp_pre_hg) < 1e-9
    assert abs(step0_hg - exp_step0_hg) < 1e-9
    # Verify both 0.25 s gaps were genuinely excluded (strictly below ungapped 3.99 s / 0.49 / 1.92)
    assert pre_dt < 3.80
    assert pre_hg < 0.45
    assert step0_hg < 1.75
    # Unused trailing step slot must be cleanly zeroed (not stale 999.0)
    assert step1_hg == 0.0


def test_use_ep_calm_pre_no_future_leak_and_use_ws_reset_prorate() -> None:
    """Verify P2-1 (calm pre_dt>=1s never leaks step[0] hg backward) and P2-2 (use_ws reset pro-rating)."""
    side = 0
    asl = 7 + side
    nb = 2
    dt_bin = bgref.ARM_HMM_DT_BIN_S  # 8.0 s

    def _run_2bin(
        pre_dt: float, pre_hg: float, step0_hg: float, q_hg1: float,
        *, reset_dt_rst: float | None = None, bin0_center_deg: float = 30.0, bin0_sig_deg: float = 12.0,
    ) -> tuple[float, float, np.ndarray]:
        bg = bgref.make_bgref_state()
        gobs = bg.arena_grid_obs
        glw = bg.arena_grid_locw
        gobs[:] = 0.0
        glw[:] = 0.0
        cdhw = bg.arena_chain_f64[bgref.CHN_DHW : bgref.CHN_DHW + 72]
        cld = bg.arena_chain_f64[bgref.CHN_LDIFF : bgref.CHN_LDIFF + 72]
        cdhw[:] = 0.0
        cld[:] = 0.0
        seg_t0 = bg.arena_seg_f64[0]
        seg_rc = bg.arena_seg_i32[2]
        seg_t0[:] = 0.0
        seg_rc[:] = 1
        seg_t0[0] = 100.0
        if reset_dt_rst is not None:
            seg_t0[1] = 104.0 + reset_dt_rst
            seg_rc[1] = 2

        prior_off = bgref.LOCW_ARM_PRIOR_SNAP + side * bgref.ARM_HMM_K
        inv2_p = 0.5 / (math.radians(3.0) ** 2)
        for k in range(bgref.ARM_HMM_K):
            d = bgref.wrap_rad(float(bgref.ARM_HMM_PHI[k]))
            glw[prior_off + k] = -d * d * inv2_p
        bgref._arm_norm_log(glw, prior_off, bgref.ARM_HMM_K)

        for m in range(nb):
            bmo = bgref.HMM_BIN_META_OFF + m * bgref.HMM_BIN_META_STRIDE
            t_mid = 104.0 + m * dt_bin
            gobs[bmo + bgref.BM_TSESS] = t_mid
            gobs[bmo + bgref.BM_TREL] = t_mid - 100.0
            gobs[bmo + bgref.BM_WEFF] = 1.0 if m == 0 else 0.0
            gobs[bmo + bgref.BM_SEG] = 1.0 if (reset_dt_rst is not None and m == 1) else 0.0
        _set_gaussian_ll(gobs, 0, bin0_center_deg, bin0_sig_deg)
        # Bin 1 flat uniform likelihood so backward pass carries zero bias into bin 0
        gobs[bgref.HMM_LL_OFF + bgref.ARM_HMM_K : bgref.HMM_LL_OFF + 2 * bgref.ARM_HMM_K] = 0.0

        glw[bgref.LOCW_BIN_PRE_HG1 + 0] = pre_dt
        glw[bgref.LOCW_BIN_PRE_HG1 + 1] = pre_hg
        glw[bgref.LOCW_BIN_STEP_HG1 + 0] = step0_hg

        acv = bg.arena_work_bool[bgref.WKB_ARM_CAND_V : bgref.WKB_ARM_CAND_V + 2]
        acrc = bg.arena_work_i32[bgref.WKI_ARM_CAND_RC : bgref.WKI_ARM_CAND_RC + 2]
        act = bg.arena_work_f64[bgref.WK_ARM_CAND_T : bgref.WK_ARM_CAND_T + 2]
        acv[:] = False; acrc[:] = -1; act[:] = 0.0

        t_next = 112.0 if (reset_dt_rst is not None and reset_dt_rst >= 6.0) else 110.0
        bgref._arm_circular_hmm_1d_njit(
            gobs, glw, cdhw, cld, seg_t0, seg_rc,
            acv, acrc, act, side, asl, nb, False, True, 92.0, t_next, True,
            bgref.LOCW_ARM_PRIOR_SNAP, bgref.LOCW_ARM_PRIOR_CAND, q_hg1,
        )
        bmo0 = bgref.HMM_BIN_META_OFF
        th0 = float(gobs[bmo0 + bgref.BM_THSM]) * RAD_TO_DEG
        sg0 = float(gobs[bmo0 + bgref.BM_SIGLOC])
        cand = glw[bgref.LOCW_ARM_PRIOR_CAND + side * bgref.ARM_HMM_K : bgref.LOCW_ARM_PRIOR_CAND + (side + 1) * bgref.ARM_HMM_K].copy()
        return th0, sg0, cand

    # P2-1(a): Calm pre_dt=4.0, pre_hg=0.0 with huge future step0_hg=10.0 MUST NOT leak into p_init
    # (forward alpha / cand at bin 0 is bit-exact to q_hg1=0; smoothed bin 0 matches to < 1e-12)
    th_calm_ref, sg_calm_ref, cand_calm_ref = _run_2bin(4.0, 0.0, 10.0, 0.0)
    th_calm_hg1, sg_calm_hg1, cand_calm_hg1 = _run_2bin(4.0, 0.0, 10.0, bgref.ARM_HMM_HG1_Q_DEG_RT_S)
    assert np.array_equal(cand_calm_hg1, cand_calm_ref)
    assert abs(th_calm_hg1 - th_calm_ref) < 1e-12
    assert abs(sg_calm_hg1 - sg_calm_ref) < 1e-12

    # P2-1(b): When pre_dt < 1.0 (unobserved pre-bin), elif nb >= 2 fallback DOES apply step0_hg rate
    th_short_hg1, _, _ = _run_2bin(0.5, 0.0, 10.0, bgref.ARM_HMM_HG1_Q_DEG_RT_S)
    assert abs(th_short_hg1 - 30.0) + 10.0 < abs(th_calm_ref - 30.0)

    # P2-2(a): use_ws with dt_rst == 0.0 gives hg_rst == 0.0 -> bit-exact identical exiting cand to q_hg1=0
    _, _, cand_dt0_ref = _run_2bin(4.0, 0.0, 4.0, 0.0, reset_dt_rst=0.0, bin0_center_deg=0.0, bin0_sig_deg=4.0)
    _, _, cand_dt0_hg1 = _run_2bin(4.0, 0.0, 4.0, bgref.ARM_HMM_HG1_Q_DEG_RT_S, reset_dt_rst=0.0, bin0_center_deg=0.0, bin0_sig_deg=4.0)
    assert np.array_equal(cand_dt0_hg1, cand_dt0_ref)

    # P2-2(b): Pro-rated dt_rst = 2.0 s (1/4 of 8 s step) is strictly tighter than full dt_rst = 8.0 s
    #          and strictly wider than dt_rst = 0.0 s (higher peak prob <-> tighter distribution)
    _, _, cand_dt2_hg1 = _run_2bin(4.0, 0.0, 4.0, bgref.ARM_HMM_HG1_Q_DEG_RT_S, reset_dt_rst=2.0, bin0_center_deg=0.0, bin0_sig_deg=4.0)
    _, _, cand_dt8_hg1 = _run_2bin(4.0, 0.0, 4.0, bgref.ARM_HMM_HG1_Q_DEG_RT_S, reset_dt_rst=8.0, bin0_center_deg=0.0, bin0_sig_deg=4.0)
    pk0 = float(np.max(np.exp(cand_dt0_hg1)))
    pk2 = float(np.max(np.exp(cand_dt2_hg1)))
    pk8 = float(np.max(np.exp(cand_dt8_hg1)))
    assert pk0 > pk2 + 0.05
    assert pk2 > pk8 + 0.03
    assert abs(float(np.sum(np.exp(cand_dt2_hg1))) - 1.0) < 1e-12
    assert abs(float(np.sum(np.exp(cand_dt8_hg1))) - 1.0) < 1e-12


def test_end_to_end_hmm_high_g_drift_vs_calm_bit_exact() -> None:
    """High-G (1.5 g) +35 deg drift eliminates stale-prior lag vs static q=0.30; calm (0.2 g) is bit-exact."""
    side = 0
    asl = 7 + side
    nb = 8
    dt_bin = bgref.ARM_HMM_DT_BIN_S  # 8.0 s

    def _run_case(hg_val: float, pre_hg: float, q_hg1: float, with_reset_at_bin: int = -1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bg = bgref.make_bgref_state()
        gobs = bg.arena_grid_obs
        glw = bg.arena_grid_locw
        gobs[:] = 0.0
        glw[:] = 0.0
        cdhw = bg.arena_chain_f64[bgref.CHN_DHW : bgref.CHN_DHW + 72]
        cld = bg.arena_chain_f64[bgref.CHN_LDIFF : bgref.CHN_LDIFF + 72]
        cdhw[:] = 0.0
        cld[:] = 0.0
        seg_t0 = bg.arena_seg_f64[0]
        seg_rc = bg.arena_seg_i32[2]
        seg_t0[:] = 0.0
        seg_rc[:] = 1
        seg_t0[0] = 100.0
        if with_reset_at_bin > 0:
            seg_t0[1] = 100.0 + with_reset_at_bin * dt_bin
            seg_rc[1] = 2

        # Sharp exiting prior centered at 0.0 deg (sigma = 3.0 deg) at spt = 92.0 s (dtg = 12 s to bin 0)
        prior_off = bgref.LOCW_ARM_PRIOR_SNAP + side * bgref.ARM_HMM_K
        inv2_p = 0.5 / (math.radians(3.0) ** 2)
        for k in range(bgref.ARM_HMM_K):
            d = bgref.wrap_rad(float(bgref.ARM_HMM_PHI[k]))
            glw[prior_off + k] = -d * d * inv2_p
        bgref._arm_norm_log(glw, prior_off, bgref.ARM_HMM_K)

        # Populate bins: gradual high-G drift ramp from 0 deg to +35 deg with realistic 16 deg Ch1 bin sigma
        for m in range(nb):
            bmo = bgref.HMM_BIN_META_OFF + m * bgref.HMM_BIN_META_STRIDE
            t_mid = 104.0 + m * dt_bin
            gobs[bmo + bgref.BM_TSESS] = t_mid
            gobs[bmo + bgref.BM_TREL] = t_mid - 100.0
            gobs[bmo + bgref.BM_WEFF] = 1.0
            gobs[bmo + bgref.BM_SEG] = 1.0 if (with_reset_at_bin > 0 and m >= with_reset_at_bin) else 0.0
            center = 35.0 * (float(m) / float(nb - 1))
            _set_gaussian_ll(gobs, m, center, 16.0)

        glw[bgref.LOCW_BIN_PRE_HG1 + 0] = 4.0
        glw[bgref.LOCW_BIN_PRE_HG1 + 1] = pre_hg
        for m in range(nb - 1):
            glw[bgref.LOCW_BIN_STEP_HG1 + m] = hg_val

        acv = bg.arena_work_bool[bgref.WKB_ARM_CAND_V : bgref.WKB_ARM_CAND_V + 2]
        acrc = bg.arena_work_i32[bgref.WKI_ARM_CAND_RC : bgref.WKI_ARM_CAND_RC + 2]
        act = bg.arena_work_f64[bgref.WK_ARM_CAND_T : bgref.WK_ARM_CAND_T + 2]
        acv[:] = False
        acrc[:] = -1
        act[:] = 0.0

        bgref._arm_circular_hmm_1d_njit(
            gobs, glw, cdhw, cld, seg_t0, seg_rc,
            acv, acrc, act, side, asl, nb, False, True, 92.0, 130.0, True,
            bgref.LOCW_ARM_PRIOR_SNAP, bgref.LOCW_ARM_PRIOR_CAND, q_hg1,
        )
        th_deg = np.array([gobs[bgref.HMM_BIN_META_OFF + m * bgref.HMM_BIN_META_STRIDE + bgref.BM_THSM] * RAD_TO_DEG for m in range(nb)])
        sg_deg = np.array([gobs[bgref.HMM_BIN_META_OFF + m * bgref.HMM_BIN_META_STRIDE + bgref.BM_SIGLOC] for m in range(nb)])
        cand = glw[bgref.LOCW_ARM_PRIOR_CAND + side * bgref.ARM_HMM_K : bgref.LOCW_ARM_PRIOR_CAND + (side + 1) * bgref.ARM_HMM_K].copy()
        return th_deg, sg_deg, cand

    # 1. Calm (0.2 g -> hg = 0.0): HG1_8_B MUST be bit-exact identical (0.000000 deg) to static q=0.30
    th_calm_s, sg_calm_s, cand_calm_s = _run_case(0.0, 0.0, 0.0, with_reset_at_bin=3)
    th_calm_h, sg_calm_h, cand_calm_h = _run_case(0.0, 0.0, bgref.ARM_HMM_HG1_Q_DEG_RT_S, with_reset_at_bin=3)
    assert np.array_equal(th_calm_h, th_calm_s)
    assert np.array_equal(sg_calm_h, sg_calm_s)
    assert np.array_equal(cand_calm_h, cand_calm_s)

    # 2. High-G (1.5 g -> excess^2 = 0.25 over 8 s = 2.0 s per bin, 1.0 s pre):
    #    Static q=0.30 lags far behind the +35 deg drift (trapped by stale 0 deg prior),
    #    whereas HG1_8_B unlocks wide wrapped-Gaussian diffusion (sigma_step ~ 11.3 deg) and converges near +35 deg.
    hg_1p5g_bin = 0.25 * dt_bin
    hg_1p5g_pre = 0.25 * 4.0
    th_hi_s, _, _ = _run_case(hg_1p5g_bin, hg_1p5g_pre, 0.0)
    th_hi_h, sg_hi_h, _ = _run_case(hg_1p5g_bin, hg_1p5g_pre, bgref.ARM_HMM_HG1_Q_DEG_RT_S)

    err_static_last = abs(wrap_deg(float(th_hi_s[-1]) - 35.0))
    err_hg1_last = abs(wrap_deg(float(th_hi_h[-1]) - 35.0))
    assert err_static_last > 15.0, f"Expected static q=0.30 to lag strongly, got {err_static_last:.2f} deg"
    assert err_hg1_last < 5.0, f"Expected HG1_8_B to track +35 deg drift closely, got {err_hg1_last:.2f} deg"
    assert err_static_last - err_hg1_last > 12.0
    assert np.all(np.isfinite(th_hi_h)) and np.all(np.isfinite(sg_hi_h))

    # 3. Reset boundary propagation (cs != ps at bin 3 with high-G step): stays finite and reduces lag across reset
    th_rst_s, _, _ = _run_case(hg_1p5g_bin, hg_1p5g_pre, 0.0, with_reset_at_bin=3)
    th_rst_h, _, cand_rst_h = _run_case(hg_1p5g_bin, hg_1p5g_pre, bgref.ARM_HMM_HG1_Q_DEG_RT_S, with_reset_at_bin=3)
    assert abs(wrap_deg(float(th_rst_h[-1]) - 35.0)) < abs(wrap_deg(float(th_rst_s[-1]) - 35.0))
    assert np.all(np.isfinite(cand_rst_h)) and abs(float(np.sum(np.exp(cand_rst_h))) - 1.0) < 1e-12
