"""Tier 1 unit & synthetic regression suite for offline arm reference fixes (Fix A + Fix B).

Invariants tested:
  1. Fix A (G1 optical freeze + G2 raw pre-filter jump + +-0.15 s padding + obs_yaw hygiene):
     - Bit-identical (pos, quat) controller freezes >= 60 ms (antipodal-safe q vs -q) and raw
       > 5 cm / > 4.5 m/s optical teleports are dilated by +-0.15 s and 100% excluded BEFORE
       zp_filtfilt_exact (zero filter ringing, < 1.0 deg yaw error vs clean control).
     - Brief < 60 ms ZOH repeats (15 ms) are NOT falsely dropped as freezes.
     - obs_yaw[:, 7:9] is exact 0.0 on frozen, jump-padded, paused, and disconnected frames.
  2. Fix B (branch-consistent sub-grid local-peak Schur leverage + strict g_cap <= 1.0):
     - On static/collinear multi-bin arm geometry with near-tied mirror roots where naive
       bin-independent argmax cancels sum(I_pd) (sch_glob > 0.50), both standalone
       _build_arm_bin_logliks and _solve_arm_controller_yaw_chains keep sch_glob < 0.15.
     - Global scale g_scale is strictly <= 1.0 even on diverse multi-orientation bouts (never 1.5).
     - Full multimodal bin log-likelihoods ll preserve both mirror peaks for the circular HMM.
     - Posterior sigma_yaw stays honestly wide on static collinear bouts.
  3. Continuous SO(2) yaw gauge equivariance:
     - Shifting (A, B) geometry by non-integer offsets (+37.3 deg, -112.7 deg) across diverse
       and collinear chains keeps sch_glob, alpha_loc, and g_scale invariant (< 1e-3) and shifts
       solved th_sm by exact delta_phi (< 0.05 deg on sharp posteriors, < 0.5 deg collinear).
  4. Exact body-slot invariance (slots 0..6):
     - Clean vs freeze/mirror-corrupted controller runs leave yaw_drift_deg, sigma_yaw_deg,
       obs_yaw, R_aligned, and aw_aligned on slots 0..6 bit-identical (np.array_equal, 0 NaN/Inf).

Tier: Tier 1 (pure in-memory NumPy logic, parallel-safe, zero shared mutable state, zero disk/ref_cache writes).
Headroom budget: 1 core, < 0.5 GB RAM, < 5 s wall time.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest import mock

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import offline_pose_reconstructor as opr


def _u_arm_to_so3(u_arm: np.ndarray) -> np.ndarray:
    """Build right-handed SO(3) upper-arm matrices R whose bone down-axis -R[:, :, 1] equals u_arm."""
    n = len(u_arm)
    y_axis = -u_arm / np.maximum(np.linalg.norm(u_arm, axis=-1, keepdims=True), 1e-12)
    ref = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float64), (n, 3)).copy()
    near_z = np.abs(y_axis[:, 2]) > 0.90
    ref[near_z] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = np.cross(y_axis, ref)
    x_axis /= np.maximum(np.linalg.norm(x_axis, axis=-1, keepdims=True), 1e-12)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.maximum(np.linalg.norm(z_axis, axis=-1, keepdims=True), 1e-12)
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, :, 0] = x_axis
    R[:, :, 1] = y_axis
    R[:, :, 2] = z_axis
    return R


def _build_synthetic_arm_session(
    dur_s: float,
    fs: float,
    true_phi_l_deg: float,
    true_phi_r_deg: float,
    mode: str = "diverse",
    d_bias_m: float = 0.0,
    noise_m: float = 0.0,
    seed: int = 7,
    reset_type: str = "start",
) -> tuple[dict, list[dict], dict[str, np.ndarray]]:
    """Build an in-memory 9-slot session dict for _prepare_arm_span_geometry / _solve_arm_controller_yaw_chains."""
    n = int(round(dur_s * fs))
    t_all = np.arange(n, dtype=np.float64) / fs
    dt_all = np.full(n, 1.0 / fs, dtype=np.float64)
    bo = dict(opr.DEFAULT_FULL_OFFSETS)
    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    l_ua = bo["upperArmLength"]
    l_la = bo["lowerArmLength"]
    d_eff = l_la + opr._ARM_HMM_GRIP_CTRL_M

    rng = np.random.default_rng(seed)
    eye3 = np.eye(3, dtype=np.float64)
    ph = np.broadcast_to(np.array([0.0, 1.65, 0.0], dtype=np.float64), (n, 3)).copy()
    rh = np.broadcast_to(eye3, (n, 3, 3)).copy()
    p_nk = ph + bo["headShift"] * rh[:, :, 2] - bo["neckLength"] * rh[:, :, 1]

    R_meas_0 = np.broadcast_to(eye3, (n, 9, 3, 3)).copy()
    a_w_0 = np.zeros((n, 9, 3), dtype=np.float64)
    L_mount = np.broadcast_to(eye3, (n, 9, 3, 3)).copy()
    psi = np.zeros((n, 9), dtype=np.float64)

    nat_conn = np.ones((n, 3), dtype=bool)
    nat_pos = np.zeros((n, 3, 3), dtype=np.float64)
    nat_pos[:, 0] = ph
    # Smoothly rotating unit quaternions so clean frames are never bit-identical
    ang_q = 0.25 * t_all
    nat_rot = np.zeros((n, 3, 4), dtype=np.float64)
    nat_rot[:, 0, 3] = 1.0
    for nc_i, phase in ((1, 0.1), (2, 0.7)):
        half = 0.5 * (ang_q + phase)
        nat_rot[:, nc_i, 1] = np.sin(half)
        nat_rot[:, nc_i, 3] = np.cos(half)

    for arm_k, nc_i, sgn, true_phi_deg in ((7, 1, -1.0, true_phi_l_deg), (8, 2, +1.0, true_phi_r_deg)):
        if mode == "diverse":
            az = np.radians(105.0 * np.sin(2.0 * math.pi * 0.27 * t_all + 0.4 * nc_i))
            tilt = np.radians(52.0 + 18.0 * np.cos(2.0 * math.pi * 0.19 * t_all + 0.2 * nc_i))
            h_az = az + np.radians(85.0 * np.cos(2.0 * math.pi * 0.37 * t_all + 0.3 * nc_i))
            u_true = np.column_stack([np.sin(tilt) * np.sin(az), -np.cos(tilt), np.sin(tilt) * np.cos(az)])
            fa_dir = np.column_stack([np.sin(h_az) * 0.85, np.full(n, 0.35), np.cos(h_az) * 0.85])
            fa_dir /= np.linalg.norm(fa_dir, axis=-1, keepdims=True)
        elif mode == "static_mirror":
            u_true = np.tile(np.array([math.sin(math.radians(45.0)) * (-sgn), -math.cos(math.radians(45.0)), 0.0]), (n, 1))
            fa_dir = np.tile(np.array([0.0, 0.25, math.sqrt(1.0 - 0.25 * 0.25)]), (n, 1))
            if noise_m > 0.0:
                u_true = u_true + rng.normal(0.0, noise_m, size=(n, 3))
                u_true /= np.linalg.norm(u_true, axis=-1, keepdims=True)
        elif mode == "two_bout_diverse":
            # Two long locally-collinear bouts pointing in opposite directions -> low alpha_loc, high sch_glob
            u_true = np.empty((n, 3), dtype=np.float64)
            fa_dir = np.empty((n, 3), dtype=np.float64)
            half_n = n // 2
            # Bout 1: constant positive J_phi
            u_true[:half_n] = np.array([math.sin(math.radians(45.0)), -math.cos(math.radians(45.0)), 0.0])
            fa_dir[:half_n] = np.array([0.0, 0.25, math.sqrt(1.0 - 0.25 * 0.25)])
            # Bout 2: opposite forearm direction -> opposite-sign J_phi so global sch_glob -> 1.0
            u_true[half_n:] = np.array([math.sin(math.radians(45.0)), -math.cos(math.radians(45.0)), 0.0])
            fa_dir[half_n:] = np.array([0.0, 0.25, -math.sqrt(1.0 - 0.25 * 0.25)])
        else:
            raise ValueError(f"Unknown mode: {mode}")

        R_true = _u_arm_to_so3(u_true)
        R_meas = np.einsum("ij,fjk->fik", opr.rot_y_mat(-math.radians(true_phi_deg)), R_true)
        R_meas_0[:, arm_k] = R_meas
        p_sh = p_nk + np.array([sgn * ws, -sd, 0.0], dtype=np.float64)
        p_hand = p_sh + l_ua * u_true + (d_eff + d_bias_m) * fa_dir
        if mode == "static_mirror":
            # Realistic slow ~0.1 Hz 4-5 mm postural micro-sway passes the 4 Hz ZP filter
            # and nudges near-tied mirror peaks across 1-deg grid boundaries.
            p_hand[:, 0] += 0.005 * np.sin(2.0 * math.pi * (0.13 if nc_i == 1 else 0.11) * t_all)
            p_hand[:, 2] += 0.004 * np.cos(2.0 * math.pi * (0.09 if nc_i == 1 else 0.08) * t_all)
        if noise_m > 0.0:
            p_hand = p_hand + rng.normal(0.0, noise_m, size=(n, 3))
        nat_pos[:, nc_i] = p_hand

    sess = {
        "n": n,
        "slot_present": np.ones(9, dtype=bool),
        "raw": {
            "native_connected": nat_conn,
            "native_pos": nat_pos,
            "native_rot": nat_rot,
            "pause_tracking": np.zeros(n, dtype=bool),
        },
        "bo": bo,
        "t": t_all,
        "dt": dt_all,
        "ph": ph,
        "rh": rh,
        "fresh_raw": np.ones((n, 9), dtype=bool),
        "bad_global": np.zeros(n, dtype=bool),
        "psi": psi,
        "L_mount": L_mount,
        "R_meas_0": R_meas_0,
        "a_w_0": a_w_0,
    }
    sub_spans = [{
        "s0": 0,
        "s1": n,
        "reset_type": reset_type,
        "split_kind": "continuous",
        "mount_src": "explicit_stand" if reset_type in ("mounting", "full") else "native_prior_rc0",
    }]
    arrays = {
        "R_al": R_meas_0.copy(),
        "aw_al": a_w_0.copy(),
        "yaw_out": np.zeros((n, 9), dtype=np.float64),
        "sig_out": np.full((n, 9), 45.0, dtype=np.float64),
        "obs_y": np.zeros((n, 9), dtype=np.float64),
        "u_hat": np.zeros((n, 9, 6), dtype=np.float64),
        "post_up": np.ones(n, dtype=bool),
        "post_sit": np.zeros(n, dtype=bool),
        "post_kneel": np.zeros(n, dtype=bool),
        "post_lie": np.zeros(n, dtype=bool),
    }
    return sess, sub_spans, arrays


def _run_arm_chains(
    sess: dict,
    sub_spans: list[dict],
    arrays: dict[str, np.ndarray],
    chains: list[list[int]] | None = None,
) -> np.ndarray:
    return opr._solve_arm_controller_yaw_chains(
        sess,
        sub_spans,
        [[0]] if chains is None else chains,
        arrays["R_al"],
        arrays["aw_al"],
        arrays["yaw_out"],
        arrays["sig_out"],
        arrays["obs_y"],
        arrays["u_hat"],
        arrays["post_up"],
        arrays["post_sit"],
        arrays["post_kneel"],
        arrays["post_lie"],
    )


def _rotate_arm_ab(ad: dict, delta_phi_rad: float) -> dict:
    """Shift arm geometry (A, B) continuously by delta_phi_rad so solution phi shifts by +delta_phi_rad."""
    c, s = math.cos(delta_phi_rad), math.sin(delta_phi_rad)
    A_new = ad["A"] * c - ad["B"] * s
    B_new = ad["A"] * s + ad["B"] * c
    R_amp = np.hypot(A_new, B_new)
    l_ua = opr.DEFAULT_FULL_OFFSETS["upperArmLength"]
    out = dict(ad)
    out["A"] = A_new
    out["B"] = B_new
    out["d_min"] = np.sqrt(np.maximum(1e-12, ad["C"] - 2.0 * l_ua * R_amp))
    out["d_max"] = np.sqrt(np.maximum(1e-12, ad["C"] + 2.0 * l_ua * R_amp))
    return out


def test_bit_identical_optical_freeze_and_jump_excluded_before_zp_filter() -> None:
    """Fix A: G1 freeze (>= 60 ms, antipodal-safe) + G2 teleport + +-0.15 s pad excluded before zp_filtfilt_exact;
    brief 15 ms ZOH repeat preserved; obs_yaw exact 0.0 on frozen, jump-padded, paused, and disconnected frames."""
    fs = 200.0
    dur_s = 56.0
    true_l = 22.0
    true_r = -18.0
    sess_clean, sps_clean, arr_clean = _build_synthetic_arm_session(dur_s, fs, true_l, true_r, mode="diverse")
    _run_arm_chains(sess_clean, sps_clean, arr_clean)
    clean_err_l = np.max(np.abs(opr.wrap_deg(arr_clean["yaw_out"][:, 7] - true_l)))
    assert clean_err_l < 1.0, f"Clean baseline L_UA error too large: {clean_err_l:.3f} deg"

    sess_bad, sps_bad, arr_bad = _build_synthetic_arm_session(dur_s, fs, true_l, true_r, mode="diverse")
    t_all = sess_bad["t"]
    pos_l = sess_bad["raw"]["native_pos"][:, 1]
    rot_l = sess_bad["raw"]["native_rot"][:, 1]
    bo = sess_bad["bo"]
    ws, sd, l_ua, l_la = 0.5 * bo["shouldersWidth"], bo["shouldersDistance"], bo["upperArmLength"], bo["lowerArmLength"]
    max_reach = max(1.45, ws + sd + l_ua + l_la + 0.40)
    d_eff = l_la + opr._ARM_HMM_GRIP_CTRL_M
    p_nk0 = sess_bad["ph"][0] + bo["headShift"] * sess_bad["rh"][0, :, 2] - bo["neckLength"] * sess_bad["rh"][0, :, 1]
    p_sh_l = p_nk0 + np.array([-ws, -sd, 0.0], dtype=np.float64)

    # (a) Realistic Quest Pro optical freeze (32 s = 4 bins): controller freezes bit-identically
    #     in mid-air at a reachable bent-elbow pose while the user's arm turns +45 deg away
    #     (with an antipodal -q sign flip halfway through the freeze). Without Fix A, those 4
    #     frozen bins pull solved yaw strongly toward true_l + 45 deg.
    i_frz0 = int(round(12.0 * fs))
    i_frz1 = int(round(44.0 * fs))
    n_frz = i_frz1 - i_frz0
    # True arm pose during freeze varies around a bent-elbow configuration; frozen hand sits
    # at a fixed reachable offset consistent with a +45 deg wrong yaw (corrupted optical hold).
    u_frz_base = np.array([math.sin(math.radians(50.0)), -math.cos(math.radians(50.0)), 0.0], dtype=np.float64)
    fa_frz = np.array([0.0, 0.25, math.sqrt(1.0 - 0.25 * 0.25)], dtype=np.float64)
    # Build two alternating bent-elbow upper-arm tilts at the SAME frozen hand position (corrupted +45 deg yaw)
    t_frz = t_all[i_frz0:i_frz1] - t_all[i_frz0]
    u_frz_true = np.empty((n_frz, 3), dtype=np.float64)
    u_frz_true[:] = u_frz_base
    # Frozen hand sits at the +45 deg wrong-yaw location for u_frz_base
    corrupt_rel = opr.rot_y_mat(math.radians(45.0)) @ (l_ua * u_frz_base + d_eff * fa_frz)
    corrupt_pos = p_sh_l + corrupt_rel
    # Slight realistic upper-arm roll/pitch motion around u_frz_base (kept identical in clean control)
    R_frz_true = _u_arm_to_so3(u_frz_true)
    R_frz_meas = np.einsum("ij,fjk->fik", opr.rot_y_mat(-math.radians(true_l)), R_frz_true)
    # Put same true arm motion in clean control too (with true un-frozen hand), so clean vs corrupted differ ONLY in controller glitch
    sess_clean["R_meas_0"][i_frz0:i_frz1, 7] = R_frz_meas
    sess_clean["raw"]["native_pos"][i_frz0:i_frz1, 1] = (
        p_sh_l + l_ua * u_frz_true + d_eff * fa_frz
        + np.column_stack([0.003 * np.sin(2.0 * math.pi * 0.5 * t_frz), np.zeros(n_frz), 0.003 * np.cos(2.0 * math.pi * 0.5 * t_frz)])
    )
    arr_clean["yaw_out"][:] = 0.0
    arr_clean["sig_out"][:] = 45.0
    arr_clean["obs_y"][:] = 0.0
    _run_arm_chains(sess_clean, sps_clean, arr_clean)

    sess_bad["R_meas_0"][i_frz0:i_frz1, 7] = R_frz_meas
    corrupt_rot = rot_l[i_frz0].copy()
    pos_l[i_frz0:i_frz1] = corrupt_pos
    rot_l[i_frz0:i_frz1] = corrupt_rot
    rot_l[(i_frz0 + i_frz1) // 2 : i_frz1] = -corrupt_rot

    # Also test a short 80 ms freeze right above the 60 ms threshold
    i_sfrz0 = int(round(46.0 * fs))
    i_sfrz1 = int(round(46.08 * fs)) + 1
    pos_l[i_sfrz0:i_sfrz1] = pos_l[i_sfrz0]
    rot_l[i_sfrz0:i_sfrz1] = rot_l[i_sfrz0]

    # (b) Raw > 5 cm optical teleport (18 cm spike on 2 frames)
    i_jmp = int(round(48.0 * fs))
    pos_l[i_jmp : i_jmp + 2] += np.array([0.18, 0.0, 0.0], dtype=np.float64)

    # (c) Brief 15 ms ZOH repeat (< 60 ms: 4 identical samples = 3 * 5 ms = 15 ms) must NOT be dropped
    i_zoh0 = int(round(5.0 * fs))
    i_zoh1 = i_zoh0 + 4
    pos_l[i_zoh0:i_zoh1] = pos_l[i_zoh0]
    rot_l[i_zoh0:i_zoh1] = rot_l[i_zoh0]

    # (d) Paused, disconnected, NaN hand_pos, and stale CHEST windows
    i_pau0, i_pau1 = int(round(50.0 * fs)), int(round(52.0 * fs))
    sess_bad["raw"]["pause_tracking"][i_pau0:i_pau1] = True
    i_dis0, i_dis1 = int(round(53.0 * fs)), int(round(55.0 * fs))
    sess_bad["raw"]["native_connected"][i_dis0:i_dis1, 1] = False
    # Place NaN hand_pos and stale CHEST inside strongly observed Bin 0 [0..8 s] so non-zero leakage would fail immediately
    i_nan0, i_nan1 = int(round(6.2 * fs)), int(round(6.6 * fs))
    pos_l[i_nan0:i_nan1] = np.nan
    i_ch_stale0, i_ch_stale1 = int(round(7.0 * fs)), int(round(7.4 * fs))
    sess_bad["fresh_raw"][i_ch_stale0:i_ch_stale1, 2] = False

    # Direct unit checks on _detect_ctrl_optical_glitch_mask (including dt == 0.0 inside a 100 ms freeze!)
    # Split a 100 ms freeze into 50 ms + dt==0 dup + 50 ms: if dt == 0.0 broke pair_ok, both halves < 60 ms would miss!
    t_dup = np.arange(80, dtype=np.float64) * 0.005
    t_dup[30:] -= 0.005  # exact dt == 0.0 at edge 29->30 right in the middle of [20..41] (100 ms wall span)
    pos_dup = np.column_stack([0.2 + 0.01 * np.arange(80), np.full(80, 1.1), np.full(80, 0.3)])
    rot_dup = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (80, 1))
    pos_dup[20:42] = pos_dup[20]
    rot_dup[20:42] = rot_dup[20]
    frz_dup, _, pad_dup = opr._detect_ctrl_optical_glitch_mask(t_dup, pos_dup, rot_dup, np.ones(80, dtype=bool))
    assert float(t_dup[41] - t_dup[20]) >= 0.095
    assert np.all(frz_dup[20:42]), "Duplicate timestamp (dt == 0.0) inside 100 ms freeze split freeze detection"
    assert np.all(pad_dup[20:42])

    frz_m, jmp_m, pad_m = opr._detect_ctrl_optical_glitch_mask(
        t_all, pos_l, rot_l, sess_bad["raw"]["native_connected"][:, 1]
    )
    assert np.all(frz_m[i_frz0:i_frz1]), "Long freeze run (including onset and -q flip) must be flagged"
    assert np.all(frz_m[i_sfrz0:i_sfrz1]), "80 ms freeze >= 60 ms must be flagged"
    assert np.all(jmp_m[i_jmp - 1 : i_jmp + 3]), "Teleport jump endpoints must be flagged"
    assert not np.any(frz_m[i_zoh0:i_zoh1]), "Brief 15 ms ZOH repeat must NOT be flagged as freeze"
    assert not np.any(pad_m[i_zoh0:i_zoh1]), "Brief 15 ms ZOH repeat must NOT be glitch-padded"
    # Verify +-0.15 s dilation around freeze and jump
    assert np.all(pad_m[i_frz0 - int(0.14 * fs) : i_frz1 + int(0.14 * fs)])
    assert np.all(pad_m[i_jmp - int(0.14 * fs) : i_jmp + int(0.14 * fs)])

    # Spy on zp_filtfilt_exact inside _prepare_arm_span_geometry to prove zero glitch samples enter filter
    filtered_t_calls: list[np.ndarray] = []
    real_zp = opr.zp_filtfilt_exact

    def _spy_zp(x: np.ndarray, t: np.ndarray, *args, **kwargs) -> np.ndarray:
        if x.ndim == 2 and x.shape[1] == 3 and len(t) < len(t_all):
            filtered_t_calls.append(t.copy())
        return real_zp(x, t, *args, **kwargs)

    with mock.patch.object(opr, "zp_filtfilt_exact", side_effect=_spy_zp):
        geom = opr._prepare_arm_span_geometry(
            sess_bad,
            sps_bad[0],
            arr_bad["R_al"][:, 2],
            sess_bad["raw"]["pause_tracking"],
            np.zeros(len(t_all), dtype=bool),
            bo,
            ws,
            sd,
            l_ua,
            max_reach,
        )

    arm7 = geom["arms"][7]
    assert arm7["valid"] is True
    assert not np.any(arm7["ctrl_glitch_pad"][arm7["idx_h"]]), "Glitch-padded frames leaked into idx_h"
    assert not np.any(arm7["ctrl_frozen"][arm7["idx_h"]]), "Frozen frames leaked into idx_h"
    # Verify brief 15 ms ZOH frames survived into idx_h
    zoh_in_idx = np.isin(np.arange(i_zoh0, i_zoh1), arm7["idx_h"])
    assert np.all(zoh_in_idx), "Brief 15 ms ZOH frames were falsely excluded from idx_h"
    # Verify spy caught the left hand filter call and zero glitch timestamps entered zp_filtfilt_exact
    assert len(filtered_t_calls) >= 1
    bad_times = set(np.round(t_all[pad_m], 6).tolist())
    l_filter_times = set(np.round(filtered_t_calls[0], 6).tolist())
    assert len(bad_times.intersection(l_filter_times)) == 0, "Glitch-padded timestamps entered zp_filtfilt_exact"

    # Full chain solve: yaw must stay within < 1.0 deg of clean control and obs_yaw == 0 on all bad masks
    _run_arm_chains(sess_bad, sps_bad, arr_bad)
    max_diff_vs_clean = float(np.max(np.abs(opr.wrap_deg(arr_bad["yaw_out"][:, 7] - arr_clean["yaw_out"][:, 7]))))
    assert max_diff_vs_clean < 1.0, f"Glitched arm diverged from clean control by {max_diff_vs_clean:.3f} deg"

    # Negative control: prove the same corrupted freeze WOULD corrupt yaw (> 5 deg) if G1/G2 veto were disabled
    arr_unvetoed = {k: v.copy() for k, v in arr_clean.items()}
    arr_unvetoed["yaw_out"][:] = 0.0
    arr_unvetoed["sig_out"][:] = 45.0
    arr_unvetoed["obs_y"][:] = 0.0
    zeros_n = np.zeros(len(t_all), dtype=bool)
    with mock.patch.object(
        opr, "_detect_ctrl_optical_glitch_mask", return_value=(zeros_n, zeros_n, zeros_n)
    ):
        _run_arm_chains(sess_bad, sps_bad, arr_unvetoed)
    unvetoed_err = float(np.max(np.abs(opr.wrap_deg(arr_unvetoed["yaw_out"][:, 7] - arr_clean["yaw_out"][:, 7]))))
    assert unvetoed_err > 5.0, (
        f"Negative control did not corrupt yaw enough without Fix A ({unvetoed_err:.2f} deg <= 5.0 deg)"
    )

    oy7 = arr_bad["obs_y"][:, 7]
    assert np.all(oy7[frz_m] == 0.0), "obs_yaw non-zero on frozen controller frames"
    assert np.all(oy7[pad_m] == 0.0), "obs_yaw non-zero on freeze/jump-padded controller frames"
    assert np.all(oy7[i_pau0:i_pau1] == 0.0), "obs_yaw non-zero on paused frames"
    assert np.all(oy7[i_dis0:i_dis1] == 0.0), "obs_yaw non-zero on disconnected controller frames"
    assert np.all(oy7[i_nan0:i_nan1] == 0.0), "obs_yaw non-zero on NaN hand_pos controller frames"
    assert np.all(oy7[i_ch_stale0:i_ch_stale1] == 0.0), "obs_yaw non-zero on stale CHEST frames"
    # Clean region adjacent to NaN/stale-CHEST in Bin 0 must still have strong positive observability
    clean_probe = np.zeros(len(t_all), dtype=bool)
    clean_probe[int(2.0 * fs) : int(6.0 * fs)] = True
    assert float(np.mean(oy7[clean_probe])) > 0.5, f"Clean frames lost observability: {float(np.mean(oy7[clean_probe])):.3f}"


def test_mirrored_peak_leverage_non_inflation_and_unity_cap() -> None:
    """Fix B: Branch-consistent sub-grid local-peak Schur prevents mirror-root S_pd cancellation
    (sch_glob < 0.15) while enforcing strict g_scale <= 1.0, preserving multimodal ll and wide sigma."""
    phis = np.radians(np.linspace(-180.0, 180.0, opr._ARM_HMM_K_GRID, endpoint=False))
    cos_g, sin_g = np.cos(phis), np.sin(phis)
    l_ua = opr.DEFAULT_FULL_OFFSETS["upperArmLength"]
    d_eff = opr.DEFAULT_FULL_OFFSETS["lowerArmLength"] + opr._ARM_HMM_GRIP_CTRL_M

    # 1. Build static collinear bout with near-tied mirror roots where tiny noise flips ~half bins
    sess_col, sps_col, arr_col = _build_synthetic_arm_session(
        dur_s=160.0, fs=25.0, true_phi_l_deg=20.37, true_phi_r_deg=-19.63,
        mode="static_mirror", d_bias_m=0.0, noise_m=0.008, seed=42, reset_type="start",
    )
    bo = sess_col["bo"]
    ws, sd, l_la = 0.5 * bo["shouldersWidth"], bo["shouldersDistance"], bo["lowerArmLength"]
    max_reach = max(1.45, ws + sd + l_ua + l_la + 0.40)
    geom_col = opr._prepare_arm_span_geometry(
        sess_col, sps_col[0], arr_col["R_al"][:, 2],
        sess_col["raw"]["pause_tracking"], np.zeros(len(sess_col["t"]), dtype=bool),
        bo, ws, sd, l_ua, max_reach,
    )
    ad_col = geom_col["arms"][7]
    assert ad_col["valid"] is True

    # Confirm naive bin-independent argmax (skip_provisional=True, phi_ref_bins=None) cancels S_pd -> sch_glob > 0.50
    _, _, _, _, _, sch_naive = opr._build_arm_bin_logliks(
        ad_col, l_ua, d_eff, cos_g, sin_g, apply_chain_schur=True, return_schur=True, skip_provisional=True
    )
    assert sch_naive["sch_glob"] > 0.50, (
        f"Synthetic mirror test must trigger naive cancellation > 0.50, got {sch_naive['sch_glob']:.4f}"
    )

    # (a1) Standalone _build_arm_bin_logliks (with internal provisional pass) keeps sch_glob < 0.15 and g_scale <= 1.0
    t_b, ll_col, w_col, _, _, sch_fix = opr._build_arm_bin_logliks(
        ad_col, l_ua, d_eff, cos_g, sin_g, apply_chain_schur=True, return_schur=True
    )
    assert sch_fix["sch_glob"] < 0.15, f"Standalone branch-consistent sch_glob inflated: {sch_fix['sch_glob']:.4f}"
    assert sch_fix["g_scale"] <= 1.0 + 1e-12, f"g_scale exceeded 1.0: {sch_fix['g_scale']:.4f}"

    # (c) Multimodal bin log-likelihood ll STILL preserves both mirror peaks (> 30 deg apart, within 1.0 nat of max)
    n_bimodal = 0
    for b in range(len(t_b)):
        if sch_fix["w_raw"][b] <= 0.0:
            continue
        lb = ll_col[b]
        mx = float(np.max(lb))
        is_pk = (lb >= np.roll(lb, 1)) & (lb >= np.roll(lb, -1)) & (lb >= mx - 1.0)
        pks = phis[np.where(is_pk)[0]]
        if len(pks) >= 2:
            # Check max pairwise circular separation > 30 deg
            sep_deg = np.max(np.abs(opr.wrap_deg(np.degrees(pks[:, None] - pks[None, :]))))
            if sep_deg > 30.0:
                n_bimodal += 1
    assert n_bimodal >= len(t_b) // 2, f"Multimodal mirror peaks were destroyed: only {n_bimodal}/{len(t_b)} bimodal"

    # (a2) End-to-end _solve_arm_controller_yaw_chains: spy on Pass B schur calls -> sch_ch < 0.15, g_scale <= 1.0
    recorded_calls: list[tuple[bool, dict]] = []
    real_build = opr._build_arm_bin_logliks

    def _spy_build(*args, **kwargs):
        res = real_build(*args, **kwargs)
        if kwargs.get("return_schur", False):
            recorded_calls.append((kwargs.get("phi_ref_bins") is not None, res[5]))
        return res

    with mock.patch.object(opr, "_build_arm_bin_logliks", side_effect=_spy_build):
        _run_arm_chains(sess_col, sps_col, arr_col)

    pass_b_schurs = [s for has_ref, s in recorded_calls if has_ref]
    assert len(pass_b_schurs) >= 2, f"Expected Pass B calls for L/R arms, got {len(pass_b_schurs)}"
    for sch_b in pass_b_schurs:
        assert sch_b["sch_glob"] < 0.15, f"Chain Pass B sch_glob inflated: {sch_b['sch_glob']:.4f}"
        assert sch_b["g_scale"] <= 1.0 + 1e-12

    # (d) Posterior sigma_yaw stays honestly wide on static collinear bout (both un-reset and post-reset)
    assert float(np.median(arr_col["sig_out"][:, 7])) > 30.0, (
        f"Static un-reset collinear sigma_yaw collapsed: {float(np.median(arr_col['sig_out'][:, 7])):.2f} deg"
    )
    sess_col_rst, sps_col_rst, arr_col_rst = _build_synthetic_arm_session(
        dur_s=160.0, fs=25.0, true_phi_l_deg=20.37, true_phi_r_deg=-19.63,
        mode="static_mirror", d_bias_m=-0.025, noise_m=0.008, seed=42, reset_type="full",
    )
    _run_arm_chains(sess_col_rst, sps_col_rst, arr_col_rst)
    assert float(np.median(arr_col_rst["sig_out"][:, 7])) > 10.0, (
        f"Post-reset static collinear sigma_yaw collapsed: {float(np.median(arr_col_rst['sig_out'][:, 7])):.2f} deg"
    )

    # (b) Strict g_scale <= 1.0 even on two-bout diverse geometry where al_glob / mean_al_loc > 1.5 (old g_cap=1.5!)
    sess_2b, sps_2b, arr_2b = _build_synthetic_arm_session(
        dur_s=320.0, fs=25.0, true_phi_l_deg=15.0, true_phi_r_deg=-15.0,
        mode="two_bout_diverse", d_bias_m=0.0, noise_m=0.0, seed=11,
    )
    geom_2b = opr._prepare_arm_span_geometry(
        sess_2b, sps_2b[0], arr_2b["R_al"][:, 2],
        sess_2b["raw"]["pause_tracking"], np.zeros(len(sess_2b["t"]), dtype=bool),
        bo, ws, sd, l_ua, max_reach,
    )
    _, _, _, _, _, sch_2b = opr._build_arm_bin_logliks(
        geom_2b["arms"][7], l_ua, d_eff, cos_g, sin_g, apply_chain_schur=True, return_schur=True
    )
    assert sch_2b["sch_glob"] > 0.80, f"Two-bout diverse geometry should have high sch_glob, got {sch_2b['sch_glob']:.4f}"
    assert sch_2b["g_scale"] <= 1.0 + 1e-12, f"g_scale exceeded 1.0 on diverse geometry: {sch_2b['g_scale']:.4f}"
    assert float(np.max(sch_2b["alpha"])) <= 1.0 + 1e-12

    # (b2) Run two_bout_diverse through _solve_arm_controller_yaw_chains to prove chain g_cap_ch <= 1.0 strictly
    #      (reverting g_cap_ch to 1.5 would inflate w_eff above w_raw * alpha_loc on every low-alpha_loc bin!)
    chain_2b_sch: list[tuple[bool, dict]] = []
    chain_2b_hmm_weff: list[np.ndarray] = []
    real_hmm = opr._run_arm_hmm_chain_1d

    def _spy_build_2b(*args, **kwargs):
        res = real_build(*args, **kwargs)
        if kwargs.get("return_schur", False):
            chain_2b_sch.append((kwargs.get("phi_ref_bins") is not None, res[5]))
        return res

    def _spy_hmm_2b(seg_bins, *args, **kwargs):
        chain_2b_hmm_weff.append(seg_bins[0]["w_eff"].copy())
        return real_hmm(seg_bins, *args, **kwargs)

    with (
        mock.patch.object(opr, "_build_arm_bin_logliks", side_effect=_spy_build_2b),
        mock.patch.object(opr, "_run_arm_hmm_chain_1d", side_effect=_spy_hmm_2b),
    ):
        _run_arm_chains(sess_2b, sps_2b, arr_2b)

    # For arm 7 (first arm in loop): calls 0,1 are Pass A/B build and HMM calls 0,1 are Pass A/B HMM
    assert len(chain_2b_sch) >= 4 and len(chain_2b_hmm_weff) >= 4
    sch_2b_pass_b = chain_2b_sch[1][1]
    assert chain_2b_sch[1][0] is True, "Expected Pass B build call with phi_ref_bins for two_bout_diverse"
    weff_2b_pass_b = chain_2b_hmm_weff[1]
    w_raw_2b = sch_2b_pass_b["w_raw"]
    al_loc_2b = sch_2b_pass_b["alpha_loc"]
    assert float(np.median(al_loc_2b[w_raw_2b > 0])) < 0.40, (
        "two_bout_diverse must have low median alpha_loc so g_cap_ch=1.5 would inflate"
    )
    assert np.all(weff_2b_pass_b <= w_raw_2b * al_loc_2b + 1e-12), (
        f"Chain g_cap_ch exceeded 1.0: max excess={float(np.max(weff_2b_pass_b - w_raw_2b * al_loc_2b)):.6f}"
    )

    # (b3) Multi-span (S = 2) chain linked by a pure "yaw" reset (+45 deg Delta_hw):
    #      verify Pass A -> Pass B chain-consistent linearization across the yaw-reset boundary.
    delta_hw_deg = 45.0
    delta_hw_rad = math.radians(delta_hw_deg)
    sess_2sp, _, arr_2sp = _build_synthetic_arm_session(
        dur_s=160.0, fs=25.0, true_phi_l_deg=20.37, true_phi_r_deg=-19.63,
        mode="static_mirror", d_bias_m=0.0, noise_m=0.008, seed=42, reset_type="start",
    )
    n_2sp = len(sess_2sp["t"])
    mid = n_2sp // 2
    sess_2sp["psi"][mid:, 7] += delta_hw_rad
    sess_2sp["R_meas_0"][mid:, 7] = np.einsum("ij,fjk->fik", opr.rot_y_mat(delta_hw_rad), sess_2sp["R_meas_0"][mid:, 7])
    sps_2sp = [
        {"s0": 0, "s1": mid, "reset_type": "start", "split_kind": "continuous", "mount_src": "native_prior_rc0"},
        {"s0": mid, "s1": n_2sp, "reset_type": "yaw", "split_kind": "continuous", "mount_src": "native_prior_rc0"},
    ]
    rec_2sp: list[tuple[bool, dict]] = []
    rec_2sp_weff: list[list[np.ndarray]] = []

    def _spy_build_2sp(*args, **kwargs):
        res = real_build(*args, **kwargs)
        if kwargs.get("return_schur", False):
            rec_2sp.append((kwargs.get("phi_ref_bins") is not None, res[5]))
        return res

    def _spy_hmm_2sp(seg_bins, *args, **kwargs):
        rec_2sp_weff.append([sb["w_eff"].copy() for sb in seg_bins])
        return real_hmm(seg_bins, *args, **kwargs)

    with (
        mock.patch.object(opr, "_build_arm_bin_logliks", side_effect=_spy_build_2sp),
        mock.patch.object(opr, "_run_arm_hmm_chain_1d", side_effect=_spy_hmm_2sp),
    ):
        _run_arm_chains(sess_2sp, sps_2sp, arr_2sp, chains=[[0, 1]])

    # Arm 7 (first arm) executes Pass A (2 spans) then Pass B (2 spans) = indices 2, 3
    assert len(rec_2sp) >= 8 and rec_2sp[2][0] is True and rec_2sp[3][0] is True
    S_pp_2, S_pd_2, S_dd_2 = 0.0, 0.0, 0.0
    for s_idx, (_, sch_sp) in enumerate((rec_2sp[2], rec_2sp[3])):
        act_sp = (sch_sp["w_raw"] > 0.0) & (sch_sp["I_pp"] > 1e-12) & (sch_sp["I_dd"] > 1e-12)
        S_pp_2 += float(np.sum(sch_sp["I_pp"][act_sp]))
        S_pd_2 += float(np.sum(sch_sp["I_pd"][act_sp]))
        S_dd_2 += float(np.sum(sch_sp["I_dd"][act_sp]))
        assert np.all(rec_2sp_weff[1][s_idx] <= sch_sp["w_raw"] * sch_sp["alpha_loc"] + 1e-12)
    sch_ch_2sp = 1.0 - (S_pd_2 * S_pd_2) / max(S_pp_2 * S_dd_2, 1e-18)
    assert sch_ch_2sp < 0.15, f"Multi-span yaw-reset Pass B sch_ch inflated: {sch_ch_2sp:.4f}"
    # Exact Delta_hw continuity across the +45 deg pure yaw reset boundary
    cont_err_deg = abs(float(opr.wrap_deg(arr_2sp["yaw_out"][mid, 7] - arr_2sp["yaw_out"][mid - 1, 7] + delta_hw_deg)))
    assert cont_err_deg < 1.0, f"Multi-span yaw-reset continuity broken: {cont_err_deg:.3f} deg"

    # Also check continuously swinging maximally diverse geometry
    sess_div, sps_div, arr_div = _build_synthetic_arm_session(
        dur_s=320.0, fs=25.0, true_phi_l_deg=15.0, true_phi_r_deg=-15.0,
        mode="diverse", d_bias_m=0.0, noise_m=0.0, seed=13,
    )
    geom_div = opr._prepare_arm_span_geometry(
        sess_div, sps_div[0], arr_div["R_al"][:, 2],
        sess_div["raw"]["pause_tracking"], np.zeros(len(sess_div["t"]), dtype=bool),
        bo, ws, sd, l_ua, max_reach,
    )
    _, _, _, _, _, sch_div = opr._build_arm_bin_logliks(
        geom_div["arms"][7], l_ua, d_eff, cos_g, sin_g, apply_chain_schur=True, return_schur=True
    )
    assert sch_div["sch_glob"] > 0.70
    assert sch_div["g_scale"] <= 1.0 + 1e-12, f"g_scale exceeded 1.0 on diverse swing: {sch_div['g_scale']:.4f}"


def test_arm_leverage_continuous_yaw_gauge_equivariance() -> None:
    """Continuous SO(2) yaw gauge equivariance under non-integer offsets (+37.3 deg, -112.7 deg)."""
    phis = np.radians(np.linspace(-180.0, 180.0, opr._ARM_HMM_K_GRID, endpoint=False))
    cos_g, sin_g = np.cos(phis), np.sin(phis)
    l_ua = opr.DEFAULT_FULL_OFFSETS["upperArmLength"]
    d_eff = opr.DEFAULT_FULL_OFFSETS["lowerArmLength"] + opr._ARM_HMM_GRIP_CTRL_M
    bo = dict(opr.DEFAULT_FULL_OFFSETS)
    ws, sd, l_la = 0.5 * bo["shouldersWidth"], bo["shouldersDistance"], bo["lowerArmLength"]
    max_reach = max(1.45, ws + sd + l_ua + l_la + 0.40)

    # Build diverse and collinear (slightly asymmetric so single branch is unambiguous) geometries
    sess_div, sps_div, arr_div = _build_synthetic_arm_session(
        dur_s=120.0, fs=25.0, true_phi_l_deg=14.2, true_phi_r_deg=-11.6, mode="diverse", seed=21
    )
    geom_div = opr._prepare_arm_span_geometry(
        sess_div, sps_div[0], arr_div["R_al"][:, 2],
        sess_div["raw"]["pause_tracking"], np.zeros(len(sess_div["t"]), dtype=bool),
        bo, ws, sd, l_ua, max_reach,
    )
    ad_div = geom_div["arms"][7]

    # Narrow-cone collinear geometry (3 deg oscillation breaks exact 50/50 mirror tie while staying sch_glob < 0.05)
    fs = 25.0
    n_col = int(round(120.0 * fs))
    t_col = np.arange(n_col, dtype=np.float64) / fs
    az = np.radians(-35.0 + 3.0 * np.sin(2.0 * math.pi * 0.30 * t_col))
    tilt = np.radians(32.0 + 2.0 * np.cos(2.0 * math.pi * 0.25 * t_col))
    h_az = np.radians(45.0 + 3.0 * np.sin(2.0 * math.pi * 0.22 * t_col))
    u_true = np.column_stack([np.sin(tilt) * np.sin(az), -np.cos(tilt), np.sin(tilt) * np.cos(az)])
    fa_dir = np.column_stack([np.sin(h_az) * 0.85, np.full(n_col, 0.35), np.cos(h_az) * 0.85])
    fa_dir /= np.linalg.norm(fa_dir, axis=-1, keepdims=True)
    h_rel = l_ua * u_true + (d_eff - 0.015) * fa_dir
    u_meas = (opr.rot_y_mat(-math.radians(14.2)) @ u_true[:, :, None])[..., 0]
    A_c = h_rel[:, 0] * u_meas[:, 0] + h_rel[:, 2] * u_meas[:, 2]
    B_c = h_rel[:, 0] * u_meas[:, 2] - h_rel[:, 2] * u_meas[:, 0]
    C_c = np.sum(h_rel * h_rel, axis=-1) + l_ua * l_ua - 2.0 * l_ua * (h_rel[:, 1] * u_meas[:, 1])
    R_c = np.hypot(A_c, B_c)
    ad_col = {
        "valid": True,
        "t_sub": t_col,
        "idx_h": np.arange(n_col, dtype=np.int64),
        "t_h": t_col,
        "tilt": np.degrees(tilt),
        "d_shH": np.linalg.norm(h_rel, axis=-1),
        "ok_spd": np.ones(n_col, dtype=bool),
        "A": A_c,
        "B": B_c,
        "C": C_c,
        "d_min": np.sqrt(np.maximum(1e-12, C_c - 2.0 * l_ua * R_c)),
        "d_max": np.sqrt(np.maximum(1e-12, C_c + 2.0 * l_ua * R_c)),
    }

    for label, ad_base, th_tol_deg in (("diverse", ad_div, 0.05), ("collinear", ad_col, 0.50)):
        tb_0, ll_0, w_0, _, _, sch_0 = opr._build_arm_bin_logliks(
            ad_base, l_ua, d_eff, cos_g, sin_g, apply_chain_schur=True, return_schur=True
        )
        sm_0 = opr._run_arm_hmm_chain_1d(
            [{"t_b": tb_0, "t_glob_b": tb_0, "ll": ll_0, "w_eff": w_0, "calibration": False}],
            [], [], False, phis,
        )[0]
        for shift_deg in (37.3, -112.7):
            ad_sh = _rotate_arm_ab(ad_base, math.radians(shift_deg))
            tb_1, ll_1, w_1, _, _, sch_1 = opr._build_arm_bin_logliks(
                ad_sh, l_ua, d_eff, cos_g, sin_g, apply_chain_schur=True, return_schur=True
            )
            sm_1 = opr._run_arm_hmm_chain_1d(
                [{"t_b": tb_1, "t_glob_b": tb_1, "ll": ll_1, "w_eff": w_1, "calibration": False}],
                [], [], False, phis,
            )[0]

            d_sch = abs(sch_1["sch_glob"] - sch_0["sch_glob"])
            d_al = float(np.max(np.abs(sch_1["alpha_loc"] - sch_0["alpha_loc"])))
            d_gs = abs(sch_1["g_scale"] - sch_0["g_scale"])
            assert d_sch < 1e-3, f"{label} ({shift_deg:+.1f} deg): sch_glob drift {d_sch:.6f}"
            assert d_al < 1e-3, f"{label} ({shift_deg:+.1f} deg): alpha_loc drift {d_al:.6f}"
            assert d_gs < 1e-3, f"{label} ({shift_deg:+.1f} deg): g_scale drift {d_gs:.6f}"

            th_err_deg = np.abs(opr.wrap_deg(np.degrees(sm_1["th_sm"] - sm_0["th_sm"]) - shift_deg))
            max_th_err = float(np.max(th_err_deg))
            assert max_th_err < th_tol_deg, (
                f"{label} ({shift_deg:+.1f} deg): th_sm gauge error {max_th_err:.4f} >= {th_tol_deg} deg"
            )


def test_arm_solver_body_slots_0_to_6_exact_invariance() -> None:
    """Body slots 0..6 are bit-identical (0.000000 max abs diff) across clean vs freeze/mirror-corrupted arm runs."""
    fs = 50.0
    dur_s = 48.0
    sess_clean, sps_clean, arr_clean = _build_synthetic_arm_session(
        dur_s, fs, true_phi_l_deg=18.0, true_phi_r_deg=-24.0, mode="diverse", seed=31
    )
    sess_bad, sps_bad, arr_bad = _build_synthetic_arm_session(
        dur_s, fs, true_phi_l_deg=18.0, true_phi_r_deg=-24.0, mode="static_mirror", noise_m=0.002, seed=31
    )

    # Populate non-trivial body values on slots 0..6 identically in both runs
    n = len(sess_clean["t"])
    rng = np.random.default_rng(123)
    body_yaw = rng.uniform(-25.0, 25.0, size=(n, 7))
    body_sig = rng.uniform(2.5, 18.0, size=(n, 7))
    body_obs = rng.uniform(0.0, 1.0, size=(n, 7))
    body_aw = rng.normal(0.0, 1.5, size=(n, 7, 3))
    body_R = np.empty((n, 7, 3, 3), dtype=np.float64)
    for k in range(7):
        body_R[:, k] = opr.rot_y_mat(np.radians(body_yaw[:, k]))

    for arr in (arr_clean, arr_bad):
        arr["yaw_out"][:, :7] = body_yaw
        arr["sig_out"][:, :7] = body_sig
        arr["obs_y"][:, :7] = body_obs
        arr["R_al"][:, :7] = body_R
        arr["aw_al"][:, :7] = body_aw

    # Inject severe freeze + teleport + pause + disconnect on corrupted controller streams
    sess_bad["raw"]["native_pos"][200:700, 1] = sess_bad["raw"]["native_pos"][200, 1] + np.array([0.4, 0.0, 0.0])
    sess_bad["raw"]["native_rot"][200:700, 1] = sess_bad["raw"]["native_rot"][200, 1]
    sess_bad["raw"]["native_pos"][900:905, 2] += np.array([0.35, -0.2, 0.1])
    sess_bad["raw"]["pause_tracking"][1200:1300] = True
    sess_bad["raw"]["native_connected"][1500:1600, 2] = False

    _run_arm_chains(sess_clean, sps_clean, arr_clean)
    _run_arm_chains(sess_bad, sps_bad, arr_bad)

    for key, ref_val in (
        ("yaw_out", body_yaw),
        ("sig_out", body_sig),
        ("obs_y", body_obs),
        ("R_al", body_R),
        ("aw_al", body_aw),
    ):
        assert np.array_equal(arr_clean[key][:, :7], ref_val), f"Clean run mutated body slots 0..6 in {key}"
        assert np.array_equal(arr_bad[key][:, :7], ref_val), f"Corrupted run mutated body slots 0..6 in {key}"
        assert np.array_equal(arr_clean[key][:, :7], arr_bad[key][:, :7]), f"Body slots 0..6 differed in {key}"
        assert np.all(np.isfinite(arr_clean[key])), f"Non-finite values in clean {key}"
        assert np.all(np.isfinite(arr_bad[key])), f"Non-finite values in corrupted {key}"
