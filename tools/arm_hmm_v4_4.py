"""Offline Reference v4.4 (`ref_v4_4`) Arm Circular-HMM Solver (slots 7, 8 ONLY).

Implements 3 pure-physics upgrades strictly on upper arms (slots 7, 8) without
mutating body slots 0..6:
  1. Guarded 1.5 Hz zpSVF4 Controller-as-Forearm-IMU elbow-acceleration circular
     log-likelihood fused into the exact S^1 Forward-Backward Arm HMM, with
     zero-hardcoding 2-pass r_el_ctrl calibration (Pass A pure yaw-invariant
     vertical-Y IRLS -> Pass B 3D X/Y/Z refinement).
  2. High-G motion-aware arm drift diffusion q_arm_bin = hypot(0.30, 5.0 * ex1g_rms)
     preserving exact 0.30 deg/sqrt(s) on calm bins (|a_lin| <= 1.0 g) while
     smoothly tracking high-G VQF tilt-to-yaw ramps (e.g. 062454 Contain dance).
  3. Static desk / parked / motionless-hanging pose gating on Ch1 & obs_yaw so
     dead-still poses never pin arm yaw and stay honestly unobserved (obs_yaw=0).

Pure ASCII. Acyclic dependency (imports forensic_reconstruct only).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from forensic_reconstruct import (
    DEG2RAD,
    NOMINAL_EDGE_U,
    RAD2DEG,
    central_d2_nonuniform,
    project_so3,
    q_to_mat,
    rot_y_mat,
    wrap_deg,
    wrap_rad,
    zp_svf4,
)

# ---------------------------------------------------------------------------
# Physical constants for ref_v4_4 arm circular HMM
# ---------------------------------------------------------------------------
_V44_DT_BIN_S = 4.0               # finer HMM bin width (s) for high-G & pre-sit resolution
_V44_MW_LEN_S = 2.0               # micro-window length (s) for 1.5 Hz elbow-accel features
_V44_MW_STEP_S = 0.5              # micro-window stride (s)
_V44_FC_HZ = 1.5                  # zero-phase zpSVF4 cutoff eliminating 2-4 Hz wrist compliance
_V44_ACC_SIG_DEG = 6.0            # calibrated 1-sigma precision per independent accel obs (deg)
_V44_ACC_CAUCHY_DEG = 12.0        # robust Cauchy tail scale for elbow-accel circular LL (deg)
_V44_ACC_W_CAP_BIN = 1.5          # max effective independent accel obs per 4 s bin
_V44_Q_CALM_DEG_RT_S = 0.30       # exact calm IMU yaw random walk (deg/sqrt(s))
_V44_Q_HIGHG_SCALE = 5.0          # high-G excess-above-1g diffusion scale (deg/sqrt(s) per g)
_V44_DEAD_POST_PAD_S = 2.0        # non-causal margin around sit/kneel/lie (s)
_V44_G1_TAU_EMA_S = 4.2           # VQF-matched centripetal EMA time constant (s)
_V44_G1_TAU_RELAX_S = 6.0         # VQF tilt relaxation decay envelope (s)
_V44_G1_TILT_RATIO_MIN = 0.25
_V44_G1_ACENT_MIN = 0.13
_V44_G1_WY_MIN_DPS = 14.0
_V44_G2_VH1_MAX = 0.12
_V44_G2_VH4_MAX = 0.14
_V44_G2_BEND_MIN_DEG = 75.0


def compute_arm_highg_diffusion_deg_rt_s(ex1g_rms: float) -> float:
    """High-G arm yaw diffusion q_bin = hypot(0.30, 5.0 * ex1g_rms) (deg/sqrt(s))."""
    ex = float(ex1g_rms)
    if not math.isfinite(ex) or ex <= 0.0:
        return _V44_Q_CALM_DEG_RT_S
    return math.hypot(_V44_Q_CALM_DEG_RT_S, _V44_Q_HIGHG_SCALE * ex)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    u = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _hemi_align_q(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).copy()
    nrm = np.linalg.norm(q, axis=-1, keepdims=True)
    bad = (nrm[:, 0] <= 1e-12) | (~np.all(np.isfinite(q), axis=-1))
    if np.any(bad):
        q[bad] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        nrm = np.linalg.norm(q, axis=-1, keepdims=True)
    q /= nrm
    if len(q) >= 2:
        flips = np.cumsum(np.sum(q[1:] * q[:-1], axis=-1) < 0.0) % 2
        q[1:][flips == 1] *= -1.0
    return q


def _pad_bool_mask(t: np.ndarray, mask: np.ndarray, pad_s: float) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    if pad_s <= 0.0 or not np.any(out) or len(t) < 2:
        return out
    padded = np.empty(len(t) + 2, dtype=bool)
    padded[0] = False
    padded[-1] = False
    padded[1:-1] = out
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    n = len(t)
    for r0, r1 in zip(starts, ends):
        p0 = int(np.searchsorted(t, float(t[int(r0)]) - pad_s - 1e-9, side="left"))
        p1 = int(np.searchsorted(t, float(t[int(r1)]) + pad_s + 1e-9, side="right"))
        out[max(0, p0) : min(n, p1)] = True
    return out


def _bridge_linear(x: np.ndarray, bad: np.ndarray, t: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float64).copy()
    if not np.any(bad) or np.all(bad):
        return out
    good = np.where(~bad)[0]
    bidx = np.where(bad)[0]
    flat = out.reshape(len(t), -1)
    for c in range(flat.shape[1]):
        flat[bidx, c] = np.interp(t[bidx], t[good], flat[good, c])
    return out


def _win_sum(arr: np.ndarray, i0: np.ndarray, i1: np.ndarray) -> np.ndarray:
    cs = np.empty((len(arr) + 1,) + arr.shape[1:], dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, axis=0, out=cs[1:])
    return cs[i1] - cs[i0]


def _world_omega_from_R(R: np.ndarray, t: np.ndarray, gap_reset_s: float = 0.15) -> np.ndarray:
    n = len(t)
    dR = np.zeros_like(R, dtype=np.float64)
    if n < 3:
        return np.zeros((n, 3), dtype=np.float64)
    dt = np.diff(t)
    breaks = np.where((dt > gap_reset_s) | (dt <= 0.0))[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))
    for st, en in zip(starts, ends):
        if en - st < 3:
            continue
        ts = t[st:en]
        Rs = R[st:en]
        h = np.maximum(ts[2:] - ts[:-2], 1e-4)[:, None, None]
        dR[st + 1 : en - 1] = (Rs[2:] - Rs[:-2]) / h
        dR[st] = dR[st + 1]
        dR[en - 1] = dR[en - 2]
    W = np.einsum("nij,nkj->nik", dR, R)
    return np.stack(
        [
            0.5 * (W[:, 2, 1] - W[:, 1, 2]),
            0.5 * (W[:, 0, 2] - W[:, 2, 0]),
            0.5 * (W[:, 1, 0] - W[:, 0, 1]),
        ],
        axis=-1,
    )


def _causal_ema_1d(x: np.ndarray, t: np.ndarray, tau_s: float) -> np.ndarray:
    n = len(t)
    out = np.zeros(n, dtype=np.float64)
    cur = 0.0
    for i in range(1, n):
        dt = float(t[i] - t[i - 1])
        if dt <= 0.0 or dt > 0.5:
            cur = 0.0
        else:
            a = 1.0 - math.exp(-dt / tau_s)
            cur += a * (float(x[i]) - cur)
        out[i] = cur
    return out


def _causal_decay_env(x_abs: np.ndarray, t: np.ndarray, tau_s: float) -> np.ndarray:
    n = len(t)
    out = np.zeros(n, dtype=np.float64)
    cur = 0.0
    for i in range(n):
        xi = float(x_abs[i])
        if i == 0:
            cur = xi
        else:
            dt = float(t[i] - t[i - 1])
            dec = cur * math.exp(-max(dt, 0.0) / tau_s) if dt < 2.0 else 0.0
            cur = xi if xi >= dec else dec
        out[i] = cur
    return out


def _prepare_span_accel_v44(
    sess: dict[str, Any],
    sp: dict[str, Any],
    R_ch_span: np.ndarray,
    u_hat_arr: np.ndarray,
    pause_all: np.ndarray,
    dead_post_all: np.ndarray,
    bo: dict[str, float],
    ws: float,
    sd: float,
    l_ua: float,
    d_eff_init: float,
    detect_glitch_fn: Any,
) -> dict[str, Any]:
    """Prepare 1.5 Hz zpSVF4 elbow-accel streams + physical guard channels for one span."""
    s0, s1 = int(sp["s0"]), int(sp["s1"])
    n_sub = s1 - s0
    t_all = sess["t"]
    t_sub = t_all[s0:s1] - t_all[s0]
    slot_present = sess["slot_present"]
    nat_conn_all = sess["raw"]["native_connected"]
    nat_pos_all = sess["raw"]["native_pos"]
    nat_rot_all = sess["raw"].get("native_rot")
    opt_ovr_all = sess["raw"].get("optical_openvr_active")
    fresh_raw = sess["fresh_raw"]
    bad_global = sess["bad_global"]

    dead_pad = _pad_bool_mask(t_sub, dead_post_all[s0:s1], _V44_DEAD_POST_PAD_S)
    pause_sp = pause_all[s0:s1]
    bg_sp = bad_global[s0:s1]
    ph_sp = sess["ph"][s0:s1].astype(np.float64)
    rh_sp = sess["rh"][s0:s1].astype(np.float64)

    # Shared body kinematics for Guard 1 (centripetal), Guard 2 (HMD speed), Guard 3 (posture)
    dt_s = np.maximum(np.diff(t_sub), 1e-4) if n_sub >= 2 else np.zeros(0, dtype=np.float64)
    ok_step = (dt_s < 0.15) & (~bg_sp[1:]) & (~bg_sp[:-1]) if n_sub >= 2 else np.zeros(0, dtype=bool)
    v_hmd_xz = np.zeros(n_sub, dtype=np.float64)
    if n_sub >= 2:
        dp_h = np.diff(ph_sp, axis=0)
        v_hmd_raw = np.hypot(dp_h[:, 0], dp_h[:, 2]) / dt_s
        v_hmd_xz[1:] = np.where(ok_step & np.isfinite(v_hmd_raw), v_hmd_raw, 0.0)
        v_hmd_xz = np.clip(v_hmd_xz, 0.0, 5.0)
    wy_ch_raw = _world_omega_from_R(R_ch_span, t_sub)[:, 1]
    wy_ch_rad = np.where(np.isfinite(wy_ch_raw), np.clip(wy_ch_raw, -15.0, 15.0), 0.0)
    acent_signed = v_hmd_xz * wy_ch_rad
    wy_ch_ema = _causal_ema_1d(np.degrees(wy_ch_rad), t_sub, _V44_G1_TAU_EMA_S)
    acent_ema = _causal_ema_1d(acent_signed, t_sub, _V44_G1_TAU_EMA_S)
    a_ch_raw_nrm = np.linalg.norm(sess["a_w_0"][s0:s1, 2], axis=-1)
    a_ch_ok = (~bg_sp) & fresh_raw[s0:s1, 2].astype(bool) & np.isfinite(a_ch_raw_nrm)
    a_ch_norm = np.where(a_ch_ok, a_ch_raw_nrm, 0.0)
    p_nk = ph_sp + bo["headShift"] * rh_sp[:, :, 2] - bo["neckLength"] * rh_sp[:, :, 1]

    arms_acc: dict[int, dict[str, Any]] = {7: {"valid": False}, 8: {"valid": False}}
    if n_sub < 50:
        return {
            "s0": s0, "s1": s1, "t_sub": t_sub, "dead_pad": dead_pad,
            "v_hmd_xz": v_hmd_xz, "wy_ch_ema": wy_ch_ema, "acent_ema": acent_ema,
            "a_ch_norm": a_ch_norm, "arms": arms_acc,
        }

    for arm_k, nc_i, e_arm, sgn in ((7, 1, 6, -1.0), (8, 2, 7, +1.0)):
        if not slot_present[arm_k] or not np.any(nat_conn_all[s0:s1, nc_i]):
            continue
        nat_conn = nat_conn_all[s0:s1, nc_i].astype(bool)
        hand_pos = nat_pos_all[s0:s1, nc_i].astype(np.float64)
        hand_rot = (
            nat_rot_all[s0:s1, nc_i].astype(np.float64)
            if (nat_rot_all is not None and nat_rot_all.ndim == 3 and nat_rot_all.shape[1] > nc_i)
            else None
        )
        fin_rot = (
            np.all(np.isfinite(hand_rot), axis=-1) & (np.linalg.norm(hand_rot, axis=-1) > 1e-6)
            if hand_rot is not None
            else None
        )
        has_valid_rot = fin_rot is not None and bool(np.any(fin_rot))
        _, _, ctrl_glitch_pad = detect_glitch_fn(
            t_sub, hand_pos, hand_rot if has_valid_rot else None, nat_conn
        )
        fin_pos = np.all(np.isfinite(hand_pos), axis=-1) & (np.linalg.norm(hand_pos, axis=-1) > 1e-4)
        far_dist = np.linalg.norm(hand_pos - ph_sp, axis=-1)
        far = (~np.isfinite(far_dist)) | (far_dist > 1.50)
        raw_bad_pos = ctrl_glitch_pad | (~nat_conn) | (~fin_pos) | far | bg_sp | pause_sp
        valid_pos = ~_pad_bool_mask(t_sub, raw_bad_pos, 0.15)

        # Position-only hand translational speed (independent of hand_rot so Ch1 static-pose
        # gating still works on position-only / optical-hand / invalid-rot streams).
        v_hand_xz = np.zeros(n_sub, dtype=np.float64)
        if int(np.sum(valid_pos)) >= 2:
            dp_p = np.diff(hand_pos, axis=0)
            ok_p = (dt_s < 0.15) & valid_pos[1:] & valid_pos[:-1] & np.all(np.isfinite(dp_p), axis=-1)
            v_h_raw = np.hypot(dp_p[:, 0], dp_p[:, 2]) / dt_s
            v_hand_xz[1:] = np.where(ok_p & np.isfinite(v_h_raw), v_h_raw, 0.0)
            v_hand_xz = np.clip(v_hand_xz, 0.0, 6.0)

        a_arm_raw = sess["a_w_0"][s0:s1, arm_k].astype(np.float64)
        if not np.all(np.isfinite(a_arm_raw)):
            a_arm_raw = np.where(np.isfinite(a_arm_raw), a_arm_raw, 0.0)
        a_arm_norm_raw = np.linalg.norm(a_arm_raw, axis=-1)
        fresh_arm = fresh_raw[s0:s1, arm_k].astype(bool) & (~bg_sp)

        if hand_rot is None or fin_rot is None:
            arms_acc[arm_k] = {
                "valid": False,
                "valid_pos": valid_pos,
                "v_hand_xz": v_hand_xz,
                "a_arm_norm_raw": a_arm_norm_raw,
                "fresh_arm": fresh_arm,
            }
            continue

        raw_bad_opt = raw_bad_pos | (~fin_rot)
        raw_bad_imu = (~fresh_raw[s0:s1, arm_k].astype(bool)) | bg_sp | pause_sp
        valid_opt = ~_pad_bool_mask(t_sub, raw_bad_opt, 0.15)
        valid_all = ~_pad_bool_mask(t_sub, raw_bad_opt | raw_bad_imu, 0.15)
        if int(np.sum(valid_opt)) < 40:
            arms_acc[arm_k] = {
                "valid": False,
                "valid_pos": valid_pos,
                "v_hand_xz": v_hand_xz,
                "a_arm_norm_raw": a_arm_norm_raw,
                "fresh_arm": fresh_arm,
            }
            continue

        p_ctrl_br = _bridge_linear(hand_pos, ~valid_opt, t_sub)
        q_ctrl_br = _hemi_align_q(_bridge_linear(_hemi_align_q(hand_rot), ~valid_opt, t_sub))
        R_ctrl_raw = q_to_mat(q_ctrl_br)

        # Shoulder position and yaw-invariant triangle elbow bend (for Guard 2)
        p_sh = p_nk + np.einsum("fij,j->fi", R_ch_span, [sgn * ws, -sd, 0.0])
        d_sc = np.linalg.norm(p_ctrl_br - p_sh, axis=-1)
        cos_phi = (d_sc * d_sc - l_ua * l_ua - d_eff_init * d_eff_init) / max(2.0 * l_ua * d_eff_init, 1e-6)
        phi_tri_raw = np.degrees(np.arccos(np.clip(cos_phi, -1.0, 1.0)))
        phi_tri_deg = np.where(np.isfinite(phi_tri_raw), phi_tri_raw, 0.0)

        # Local upper-arm IMU -> elbow lever in R_meas_0 bone frame
        u_c_sp = u_hat_arr[s0:s1, e_arm, 3:]
        fin_u = np.all(np.isfinite(u_c_sp), axis=-1)
        if np.any(fin_u):
            u_c_med = np.median(u_c_sp[fin_u], axis=0).astype(np.float64)
        else:
            u_c_med = np.array(NOMINAL_EDGE_U[e_arm][1], dtype=np.float64)
        u_c_med[0] = float(np.clip(u_c_med[0], -0.08, 0.08))
        u_c_med[1] = float(np.clip(u_c_med[1], 0.04, max(0.05, l_ua - 0.04)))
        u_c_med[2] = float(np.clip(u_c_med[2], -0.08, 0.08))
        u_el_imu = u_c_med + np.array([0.0, -l_ua, 0.0], dtype=np.float64)

        # Identical linear 1.5 Hz zpSVF4 across arm IMU and 6-DoF VR controller
        R_arm_raw = sess["R_meas_0"][s0:s1, arm_k].astype(np.float64)
        if not np.all(np.isfinite(R_arm_raw)):
            bad_r = ~np.all(np.isfinite(R_arm_raw), axis=(1, 2))
            R_arm_raw = R_arm_raw.copy()
            R_arm_raw[bad_r] = np.eye(3, dtype=np.float64)
        X_arm = np.concatenate([a_arm_raw, R_arm_raw.reshape(n_sub, 9)], axis=1)
        X_arm_f = zp_svf4(X_arm, t_sub, fc_hz=_V44_FC_HZ, gap_reset_s=0.15)
        X_arm_d2 = central_d2_nonuniform(X_arm_f, t_sub, gap_reset_s=0.15)
        a_arm_f = X_arm_f[:, 0:3]
        R_arm_so3 = project_so3(X_arm_f[:, 3:12].reshape(n_sub, 3, 3))
        K_arm = X_arm_d2[:, 3:12].reshape(n_sub, 3, 3)
        a_el_arm = a_arm_f + np.einsum("nij,j->ni", K_arm, u_el_imu)
        w_arm = _world_omega_from_R(R_arm_so3, t_sub)

        X_ctrl = np.concatenate([p_ctrl_br, R_ctrl_raw.reshape(n_sub, 9)], axis=1)
        X_ctrl_f = zp_svf4(X_ctrl, t_sub, fc_hz=_V44_FC_HZ, gap_reset_s=0.15)
        X_ctrl_d2 = central_d2_nonuniform(X_ctrl_f, t_sub, gap_reset_s=0.15)
        a_ctrl_lin = X_ctrl_d2[:, 0:3]
        R_ctrl_so3 = project_so3(X_ctrl_f[:, 3:12].reshape(n_sub, 3, 3))
        K_ctrl = X_ctrl_d2[:, 3:12].reshape(n_sub, 3, 3)
        w_ctrl = _world_omega_from_R(R_ctrl_so3, t_sub)

        n_opt_valid = int(np.sum(valid_opt))
        if (
            opt_ovr_all is not None
            and opt_ovr_all.ndim == 2
            and opt_ovr_all.shape[1] > nc_i
            and n_opt_valid > 0
        ):
            n_opt_ovr_true = int(np.sum(opt_ovr_all[s0:s1, nc_i].astype(bool) & valid_opt))
        else:
            n_opt_ovr_true = 0

        arms_acc[arm_k] = {
            "valid": True,
            "valid_pos": valid_pos,
            "valid_opt": valid_opt,
            "valid_all": valid_all,
            "a_el_arm": a_el_arm,
            "a_ctrl_lin": a_ctrl_lin,
            "K_ctrl": K_ctrl,
            "w_arm": w_arm,
            "w_ctrl": w_ctrl,
            "v_hand_xz": v_hand_xz,
            "phi_tri_deg": phi_tri_deg,
            "a_arm_norm_raw": a_arm_norm_raw,
            "fresh_arm": fresh_arm,
            "n_opt_valid": n_opt_valid,
            "n_opt_ovr_true": n_opt_ovr_true,
        }

    return {
        "s0": s0, "s1": s1, "t_sub": t_sub, "dead_pad": dead_pad,
        "v_hmd_xz": v_hmd_xz, "wy_ch_ema": wy_ch_ema, "acent_ema": acent_ema,
        "a_ch_norm": a_ch_norm, "arms": arms_acc,
    }


def _estimate_r_el_ctrl_yaw_invariant(
    acc_spans: list[dict[str, Any]],
    arm_k: int,
    d_eff: float,
    l_la: float,
    ctrl_z_sign: float = -1.0,
) -> np.ndarray:
    """Pass A: 100% yaw-invariant vertical-Y Cauchy IRLS for controller->elbow vector r_el_ctrl."""
    z_sign = 1.0 if ctrl_z_sign > 0.0 else -1.0
    r_prior = d_eff * np.array([0.0, 0.48, z_sign * 0.877268], dtype=np.float64)
    K_list = []
    y_list = []
    for sp_a in acc_spans:
        ad = sp_a["arms"][arm_k]
        if not ad["valid"]:
            continue
        K_y = ad["K_ctrl"][:, 1, :]
        rhs = ad["a_el_arm"][:, 1] - ad["a_ctrl_lin"][:, 1]
        kn = np.linalg.norm(K_y, axis=-1)
        m = (
            ad["valid_all"]
            & (~sp_a["dead_pad"])
            & np.all(np.isfinite(K_y), axis=-1)
            & np.isfinite(rhs)
            & (kn > 1.5)
            & (kn < 80.0)
            & (np.abs(rhs) < 25.0)
        )
        idx = np.where(m)[0]
        if len(idx) == 0:
            continue
        K_list.append(K_y[idx])
        y_list.append(rhs[idx])
    if not K_list:
        return r_prior
    K_all = np.concatenate(K_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    if len(y_all) < 50:
        return r_prior
    if len(y_all) > 30000:
        st = max(1, len(y_all) // 30000)
        K_all = K_all[::st]
        y_all = y_all[::st]
    r_hat = r_prior.copy()
    lam = 40.0
    I3 = lam * np.eye(3, dtype=np.float64)
    for _ in range(6):
        res = y_all - K_all @ r_hat
        w = 1.0 / (1.0 + (res / 0.6) ** 2)
        A = (K_all * w[:, None]).T @ K_all + I3
        b = (K_all * w[:, None]).T @ y_all + lam * r_prior
        r_hat = np.linalg.solve(A, b)
    nrm = float(np.linalg.norm(r_hat))
    if not math.isfinite(nrm) or nrm < 1e-3:
        return r_prior
    d_lo = max(0.15, l_la - 0.02)
    d_hi = l_la + 0.145
    nrm_c = float(np.clip(nrm, d_lo, d_hi))
    return r_hat * (nrm_c / nrm)


def _refine_r_el_ctrl_3d(
    acc_spans: list[dict[str, Any]],
    ch_sps: list[int],
    arm_k: int,
    r_init: np.ndarray,
    th_by_loc: list[np.ndarray],
    tb_by_loc: list[np.ndarray],
    l_la: float,
) -> np.ndarray:
    """Pass B: Full 3D (X, Y, Z) Cauchy IRLS refinement of r_el_ctrl using Pass A provisional yaw."""
    K_list = []
    y_list = []
    for loc_i, idx_sp in enumerate(ch_sps):
        sp_a = acc_spans[idx_sp]
        ad = sp_a["arms"][arm_k]
        if not ad["valid"]:
            continue
        t_sub = sp_a["t_sub"]
        if len(t_sub) == 0 or len(tb_by_loc[loc_i]) == 0:
            continue
        th_f = np.interp(t_sub, tb_by_loc[loc_i], np.unwrap(th_by_loc[loc_i]))
        a_rot = np.einsum("nij,nj->ni", rot_y_mat(th_f), ad["a_el_arm"])
        rhs = a_rot - ad["a_ctrl_lin"]
        K_c = ad["K_ctrl"]
        kn = np.sqrt(np.sum(K_c * K_c, axis=(1, 2)))
        a_xz = np.hypot(ad["a_el_arm"][:, 0], ad["a_el_arm"][:, 2])
        m = (
            ad["valid_all"]
            & (~sp_a["dead_pad"])
            & np.all(np.isfinite(K_c), axis=(1, 2))
            & np.all(np.isfinite(rhs), axis=-1)
            & (a_xz >= 0.25)
            & (kn > 2.0)
            & (kn < 120.0)
            & (np.linalg.norm(rhs, axis=-1) < 30.0)
        )
        idx = np.where(m)[0]
        if len(idx) == 0:
            continue
        K_list.append(K_c[idx])
        y_list.append(rhs[idx])
    if not K_list:
        return r_init
    K_all = np.concatenate(K_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    if len(y_all) < 80:
        return r_init
    if len(y_all) > 20000:
        st = max(1, len(y_all) // 20000)
        K_all = K_all[::st]
        y_all = y_all[::st]
    # Flatten 3 equations per frame
    Kf = K_all.reshape(-1, 3)
    yf = y_all.reshape(-1)
    r_hat = r_init.copy()
    lam = 60.0
    I3 = lam * np.eye(3, dtype=np.float64)
    for _ in range(6):
        res = yf - Kf @ r_hat
        w = 1.0 / (1.0 + (res / 0.6) ** 2)
        A = (Kf * w[:, None]).T @ Kf + I3
        b = (Kf * w[:, None]).T @ yf + lam * r_init
        r_hat = np.linalg.solve(A, b)
    nrm = float(np.linalg.norm(r_hat))
    if not math.isfinite(nrm) or nrm < 1e-3:
        return r_init
    d_lo = max(0.15, l_la - 0.02)
    d_hi = l_la + 0.145
    nrm_c = float(np.clip(nrm, d_lo, d_hi))
    return r_hat * (nrm_c / nrm)


def _build_accel_bin_logliks_v44(
    sp_a: dict[str, Any],
    arm_k: int,
    r_el_ctrl: np.ndarray,
    t_edges: np.ndarray,
    phis_grid: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute guarded 1.5 Hz elbow-accel circular log-likelihoods + per-bin motion & high-G stats."""
    t_sub = sp_a["t_sub"]
    n_sub = len(t_sub)
    n_bins = len(t_edges) - 1
    K = len(phis_grid)
    ll_acc = np.zeros((n_bins, K), dtype=np.float64)
    w_acc = np.zeros(n_bins, dtype=np.float64)
    ex1g_bin = np.zeros(n_bins, dtype=np.float64)
    v_hand_bin = np.zeros(n_bins, dtype=np.float64)
    v_hmd_bin = np.zeros(n_bins, dtype=np.float64)
    a_ch_bin = np.zeros(n_bins, dtype=np.float64)
    dead_frac_bin = np.zeros(n_bins, dtype=np.float64)

    ad = sp_a["arms"][arm_k]
    if n_sub < 5:
        return {
            "ll_acc": ll_acc, "w_acc": w_acc, "ex1g_bin": ex1g_bin,
            "v_hand_bin": v_hand_bin, "v_hmd_bin": v_hmd_bin,
            "a_ch_bin": a_ch_bin, "dead_frac_bin": dead_frac_bin,
        }

    # Per-bin high-G excess-above-1g RMS & static-pose metrics
    b_ids = np.clip(np.searchsorted(t_edges, t_sub, side="right") - 1, 0, n_bins - 1)
    b_starts = np.searchsorted(b_ids, np.arange(n_bins), side="left")
    b_ends = np.searchsorted(b_ids, np.arange(n_bins), side="right")
    v_hmd_sq = sp_a["v_hmd_xz"] ** 2
    a_ch_sq = sp_a["a_ch_norm"] ** 2
    dead_pad = sp_a["dead_pad"]
    for b in range(n_bins):
        i0, i1 = int(b_starts[b]), int(b_ends[b])
        if i1 - i0 < 5:
            continue
        dead_frac_bin[b] = float(np.mean(dead_pad[i0:i1]))
        v_hmd_bin[b] = float(math.sqrt(max(0.0, float(np.mean(v_hmd_sq[i0:i1])))))
        a_ch_bin[b] = float(math.sqrt(max(0.0, float(np.mean(a_ch_sq[i0:i1])))))
        if ad.get("v_hand_xz") is not None:
            v_hand_bin[b] = float(math.sqrt(max(0.0, float(np.mean(ad["v_hand_xz"][i0:i1] ** 2)))))
        if ad.get("fresh_arm") is not None and ad.get("a_arm_norm_raw") is not None:
            fr_m = ad["fresh_arm"][i0:i1]
            if int(np.sum(fr_m)) >= 10:
                a_sl = ad["a_arm_norm_raw"][i0:i1][fr_m]
                fin_a = np.isfinite(a_sl)
                if int(np.sum(fin_a)) >= 10:
                    ex = np.maximum(0.0, a_sl[fin_a] / 9.81 - 1.0)
                    ex1g_bin[b] = float(math.sqrt(float(np.mean(ex * ex))))

    if not ad["valid"]:
        return {
            "ll_acc": ll_acc, "w_acc": w_acc, "ex1g_bin": ex1g_bin,
            "v_hand_bin": v_hand_bin, "v_hmd_bin": v_hmd_bin,
            "a_ch_bin": a_ch_bin, "dead_frac_bin": dead_frac_bin,
        }

    dur = float(t_sub[-1] - t_sub[0])
    if dur < _V44_MW_LEN_S:
        return {
            "ll_acc": ll_acc, "w_acc": w_acc, "ex1g_bin": ex1g_bin,
            "v_hand_bin": v_hand_bin, "v_hmd_bin": v_hmd_bin,
            "a_ch_bin": a_ch_bin, "dead_frac_bin": dead_frac_bin,
        }

    a_el_arm = ad["a_el_arm"]
    a_ctrl_lin = ad["a_ctrl_lin"]
    a_lev_ctrl = np.einsum("nij,j->ni", ad["K_ctrl"], r_el_ctrl)
    a_el_ctrl = a_ctrl_lin + a_lev_ctrl
    w_arm = ad["w_arm"]
    w_ctrl = ad["w_ctrl"]
    valid_all = ad["valid_all"]

    # Micro-window grid (centered every 0.5 s, width 2.0 s)
    t_mw = np.arange(0.5 * _V44_MW_LEN_S, dur - 0.5 * _V44_MW_LEN_S + 1e-6, _V44_MW_STEP_S, dtype=np.float64)
    if len(t_mw) == 0:
        return {
            "ll_acc": ll_acc, "w_acc": w_acc, "ex1g_bin": ex1g_bin,
            "v_hand_bin": v_hand_bin, "v_hmd_bin": v_hmd_bin,
            "a_ch_bin": a_ch_bin, "dead_frac_bin": dead_frac_bin,
        }
    i0 = np.searchsorted(t_sub, t_mw - 0.5 * _V44_MW_LEN_S, side="left")
    i1 = np.searchsorted(t_sub, t_mw + 0.5 * _V44_MW_LEN_S, side="right")
    g_idx = np.clip(np.searchsorted(t_sub, t_mw), 0, n_sub - 1)
    n_tot = np.maximum(i1 - i0, 1).astype(np.float64)

    v = valid_all.astype(np.float64)
    n_v = _win_sum(v, i0, i1)
    v_frac = n_v / n_tot
    nv_safe = np.maximum(n_v, 1.0)
    dead_f = _win_sum(dead_pad.astype(np.float64), i0, i1) / n_tot

    # Active body posture (excluding static desk/sit/lie)
    rms_vh = np.sqrt(np.maximum(_win_sum(v_hmd_sq, i0, i1) / n_tot, 0.0))
    rms_ach = np.sqrt(np.maximum(_win_sum(a_ch_sq, i0, i1) / n_tot, 0.0))
    body_en = np.clip(0.5 * (rms_vh / 0.40) + 0.5 * (rms_ach / 1.50), 0.0, 1.0)
    act_post = np.clip(1.0 - dead_f, 0.0, 1.0) * (0.25 + 0.75 * body_en)

    # 1.5 Hz elbow-accel horizontal alignment & quality features
    aax, aay, aaz = a_el_arm[:, 0] * v, a_el_arm[:, 1] * v, a_el_arm[:, 2] * v
    acx, acy, acz = a_el_ctrl[:, 0] * v, a_el_ctrl[:, 1] * v, a_el_ctrl[:, 2] * v
    s_cos = _win_sum(acx * aax + acz * aaz, i0, i1)
    s_sin = _win_sum(acx * aaz - acz * aax, i0, i1)
    e_arm = _win_sum(aax * aax + aaz * aaz, i0, i1)
    e_ctrl = _win_sum(acx * acx + acz * acz, i0, i1)
    phi_mw = np.arctan2(s_sin, s_cos)

    snr_a = np.sqrt(np.maximum(e_arm / nv_safe, 0.0))
    snr_c = np.sqrt(np.maximum(e_ctrl / nv_safe, 0.0))
    snr_m = np.minimum(snr_a, snr_c)
    r_xz = np.hypot(s_cos, s_sin) / (np.sqrt(e_arm * e_ctrl) + 1e-12)
    s_aay = _win_sum(aay * aay, i0, i1)
    s_acy = _win_sum(acy * acy, i0, i1)
    r_ay = _win_sum(aay * acy, i0, i1) / (np.sqrt(s_aay * s_acy) + 1e-12)
    mag_xz = (2.0 * snr_a * snr_c) / (snr_a * snr_a + snr_c * snr_c + 1e-6)
    rms_a3 = np.sqrt(np.maximum((e_arm + s_aay) / nv_safe, 0.0))
    rms_c3 = np.sqrt(np.maximum((e_ctrl + s_acy) / nv_safe, 0.0))
    mag_3d = (2.0 * rms_a3 * rms_c3) / (rms_a3 * rms_a3 + rms_c3 * rms_c3 + 1e-6)
    a3d_agr = np.clip(r_ay, 0.0, 1.0) * mag_xz * mag_3d
    h_share = np.minimum(snr_a / (rms_a3 + 1e-6), snr_c / (rms_c3 + 1e-6))

    rms_el_c3 = np.sqrt(np.maximum(_win_sum(np.sum(a_el_ctrl * a_el_ctrl, axis=-1) * v, i0, i1) / nv_safe, 0.0))
    rms_pos_c3 = np.sqrt(np.maximum(_win_sum(np.sum(a_ctrl_lin * a_ctrl_lin, axis=-1) * v, i0, i1) / nv_safe, 0.0))
    rms_lev_c3 = np.sqrt(np.maximum(_win_sum(np.sum(a_lev_ctrl * a_lev_ctrl, axis=-1) * v, i0, i1) / nv_safe, 0.0))
    lev_cancel = np.clip(rms_el_c3 / (rms_pos_c3 + rms_lev_c3 + 1e-6), 0.0, 1.0)

    # Angular-velocity agreement
    wax, way, waz = w_arm[:, 0] * v, w_arm[:, 1] * v, w_arm[:, 2] * v
    wcx, wcy, wcz = w_ctrl[:, 0] * v, w_ctrl[:, 1] * v, w_ctrl[:, 2] * v
    sc1 = _win_sum(wcx * wax + wcz * waz, i0, i1)
    ss1 = _win_sum(wcx * waz - wcz * wax, i0, i1)
    ea1 = _win_sum(wax * wax + waz * waz, i0, i1)
    ec1 = _win_sum(wcx * wcx + wcz * wcz, i0, i1)
    swa3 = ea1 + _win_sum(way * way, i0, i1)
    swc3 = ec1 + _win_sum(wcy * wcy, i0, i1)
    res3_sq = np.maximum(swc3 + swa3 - 2.0 * (np.hypot(sc1, ss1) + _win_sum(way * wcy, i0, i1)), 0.0)
    rot_agr = np.clip(
        1.0 - np.sqrt(res3_sq / nv_safe) / (np.sqrt(swc3 / nv_safe) + np.sqrt(swa3 / nv_safe) + 1e-6),
        0.0,
        1.0,
    )

    # Guard 1: Sustained-turn VQF centripetal circling guard
    ac_env = _causal_decay_env(np.abs(sp_a["acent_ema"][g_idx]), t_mw, _V44_G1_TAU_RELAX_S)
    wy_env = _causal_decay_env(np.abs(sp_a["wy_ch_ema"][g_idx]), t_mw, _V44_G1_TAU_RELAX_S)
    g1_flag = (
        (ac_env / np.maximum(snr_m, 0.20) >= _V44_G1_TILT_RATIO_MIN)
        & (ac_env >= _V44_G1_ACENT_MIN)
        & (wy_env >= _V44_G1_WY_MIN_DPS)
    )

    # Guard 2: Deeply bent in-place gesture guard
    i0_1 = np.searchsorted(t_sub, t_mw - 1.0, side="left")
    i1_1 = np.searchsorted(t_sub, t_mw, side="right")
    i0_4 = np.searchsorted(t_sub, t_mw - 4.0, side="left")
    vh1 = np.sqrt(np.maximum(_win_sum(v_hmd_sq, i0_1, i1_1) / np.maximum(i1_1 - i0_1, 1), 0.0))
    vh4 = np.sqrt(np.maximum(_win_sum(v_hmd_sq, i0_4, i1_1) / np.maximum(i1_1 - i0_4, 1), 0.0))
    phi_tri_1 = _win_sum(ad["phi_tri_deg"], i0_1, i1_1) / np.maximum(i1_1 - i0_1, 1)
    g2_flag = (vh1 < _V44_G2_VH1_MAX) & (vh4 < _V44_G2_VH4_MAX) & (phi_tri_1 > _V44_G2_BEND_MIN_DEG)

    pass_mw = (
        (v_frac >= 0.90)
        & (n_v >= 20)
        & (dead_f <= 0.05)
        & (act_post >= 0.30)
        & (snr_m >= 0.22)
        & (r_xz >= 0.88)
        & (a3d_agr >= 0.40)
        & (lev_cancel >= 0.18)
        & (rot_agr >= 0.35)
        & (h_share >= 0.70)
        & (~g1_flag)
        & (~g2_flag)
        & np.isfinite(phi_mw)
    )

    if not np.any(pass_mw):
        return {
            "ll_acc": ll_acc, "w_acc": w_acc, "ex1g_bin": ex1g_bin,
            "v_hand_bin": v_hand_bin, "v_hmd_bin": v_hmd_bin,
            "a_ch_bin": a_ch_bin, "dead_frac_bin": dead_frac_bin,
        }

    q_mw = (
        (0.35 + 0.65 * _smoothstep(0.22, 0.47, snr_m))
        * (0.35 + 0.65 * _smoothstep(0.88, 0.97, r_xz))
        * (0.35 + 0.65 * _smoothstep(0.40, 0.78, a3d_agr))
        * (0.40 + 0.60 * _smoothstep(0.18, 0.31, lev_cancel))
        * (0.35 + 0.65 * _smoothstep(0.35, 0.68, rot_agr))
        * (0.40 + 0.60 * _smoothstep(0.70, 0.95, h_share))
    )
    w_mw = np.where(pass_mw, q_mw * np.log1p((snr_m / 0.45) ** 2) * (_V44_MW_STEP_S / _V44_MW_LEN_S), 0.0)

    sig_r = math.radians(_V44_ACC_SIG_DEG)
    del_r = math.radians(_V44_ACC_CAUCHY_DEG)
    scale_c = 0.5 * (del_r / sig_r) ** 2
    inv_del2 = 1.0 / (del_r * del_r)

    mw_bins = np.clip(np.searchsorted(t_edges, t_mw, side="right") - 1, 0, n_bins - 1)
    idx_p = np.where(pass_mw & (w_mw > 1e-6))[0]
    for j in idx_p:
        b = int(mw_bins[j])
        err = wrap_rad(phis_grid - float(phi_mw[j]))
        ll_acc[b] -= float(w_mw[j]) * scale_c * np.log1p((err * err) * inv_del2)
        w_acc[b] += float(w_mw[j])

    # Cap per-bin effective weight so posterior sigma stays honestly calibrated
    for b in range(n_bins):
        if w_acc[b] > _V44_ACC_W_CAP_BIN:
            sc = _V44_ACC_W_CAP_BIN / w_acc[b]
            ll_acc[b] *= sc
            w_acc[b] = _V44_ACC_W_CAP_BIN
        if w_acc[b] > 0.0:
            ll_acc[b] -= float(np.max(ll_acc[b]))

    return {
        "ll_acc": ll_acc, "w_acc": w_acc, "ex1g_bin": ex1g_bin,
        "v_hand_bin": v_hand_bin, "v_hmd_bin": v_hmd_bin,
        "a_ch_bin": a_ch_bin, "dead_frac_bin": dead_frac_bin,
    }


def _run_arm_hmm_chain_1d_v44(
    seg_bins: list[dict[str, Any]],
    delta_hw_list: list[float],
    l_diff_list: list[float],
    first_is_reset: bool,
    phis: np.ndarray,
    logsumexp_fn: Any,
    circ_conv_fn: Any,
    make_kernel_fn: Any,
    phys_breaks_by_seg: list[list[float]] | None = None,
    rst_cont_sig_deg: float = 0.50,
    rst_p_slip: float = 0.005,
    rst_slip_sig_deg: float = 45.0,
    rst_prior_sig_deg: float = 35.0,
    sig_min_deg: float = 2.5,
) -> list[dict[str, np.ndarray]]:
    """Exact log-space 1D circular Forward-Backward HMM with high-G motion-aware diffusion."""
    S = len(seg_bins)
    K = len(phis)
    q_calm_rad = _V44_Q_CALM_DEG_RT_S * DEG2RAD
    sig_rst = rst_prior_sig_deg * DEG2RAD
    lp_rst = -0.5 * (phis / sig_rst) ** 2
    lp_rst -= logsumexp_fn(lp_rst)
    lp_unif = np.full(K, -math.log(K), dtype=np.float64)

    if (
        not first_is_reset
        and not any(sb.get("calibration", True) for sb in seg_bins)
        and all(np.ptp(sb["ll"], axis=1).max() < 1e-10 for sb in seg_bins)
    ):
        offsets = np.r_[0.0, -np.cumsum(delta_hw_list)]
        return [
            dict(
                t_b=sb["t_b"],
                th_sm=np.full(len(sb["t_b"]), offsets[j]),
                sig_sm=np.full(len(sb["t_b"]), 180.0),
                w_eff=sb["w_eff"],
            )
            for j, sb in enumerate(seg_bins)
        ]

    k_break_unif = np.full(K, 1.0 / K, dtype=np.float64)
    within = []
    for s_idx, sb in enumerate(seg_bins):
        t_b = sb["t_b"]
        dtm = np.diff(t_b)
        ex1g_b = sb.get("ex1g_bin")
        if phys_breaks_by_seg is not None and s_idx < len(phys_breaks_by_seg):
            br_times = [float(tb) for tb in (phys_breaks_by_seg[s_idx] or [])]
        else:
            br_times = [float(tb) for tb in (sb.get("phys_breaks_s") or [])]
        kernels = []
        for b_idx, dtv in enumerate(dtm):
            t_lo = float(t_b[b_idx])
            t_hi = float(t_b[b_idx + 1])
            if br_times and any(t_lo <= t_br <= t_hi for t_br in br_times):
                kernels.append(k_break_unif)
            else:
                # High-G motion-aware arm drift diffusion: exact 0.30 deg/sqrt(s) when calm
                ex_tr = 0.0
                if ex1g_b is not None and b_idx + 1 < len(ex1g_b):
                    ex_tr = 0.5 * (float(ex1g_b[b_idx]) + float(ex1g_b[b_idx + 1]))
                q_deg_rt_s = compute_arm_highg_diffusion_deg_rt_s(ex_tr)
                kernels.append(make_kernel_fn(K, 0.0, (q_deg_rt_s * DEG2RAD) * math.sqrt(max(float(dtv), 0.1))))
        within.append(kernels)

    k_rst_fwd: list[np.ndarray] = []
    k_rst_bwd: list[np.ndarray] = []
    for r in range(S - 1):
        dt_gap = max(0.0, float(seg_bins[r + 1]["t_glob_b"][0] - seg_bins[r]["t_glob_b"][-1]))
        sig_c = math.hypot(rst_cont_sig_deg * DEG2RAD, q_calm_rad * math.sqrt(min(300.0, dt_gap)))
        slip_sig_r = rst_slip_sig_deg * DEG2RAD
        if l_diff_list[r] >= 5.0:
            kf = make_kernel_fn(K, -delta_hw_list[r], slip_sig_r)
            kb = make_kernel_fn(K, +delta_hw_list[r], slip_sig_r)
        else:
            kf = make_kernel_fn(K, -delta_hw_list[r], sig_c, p_slip=rst_p_slip, slip_sig_rad=slip_sig_r)
            kb = make_kernel_fn(K, +delta_hw_list[r], sig_c, p_slip=rst_p_slip, slip_sig_rad=slip_sig_r)
        k_rst_fwd.append(kf)
        k_rst_bwd.append(kb)

    log_alpha_all: list[np.ndarray] = []
    for s in range(S):
        ll = seg_bins[s]["ll"]
        M = len(ll)
        la = np.zeros((M, K), dtype=np.float64)
        for m in range(M):
            if m == 0:
                if s == 0:
                    pred = lp_rst if first_is_reset else lp_unif
                else:
                    pred = circ_conv_fn(log_alpha_all[s - 1][-1], k_rst_fwd[s - 1])
                    if seg_bins[s].get("calibration", True):
                        pred = pred + lp_rst
                    pred -= logsumexp_fn(pred)
            else:
                pred = circ_conv_fn(la[m - 1], within[s][m - 1])
            cur = pred + ll[m]
            la[m] = cur - logsumexp_fn(cur)
        log_alpha_all.append(la)

    log_beta_all: list[np.ndarray] = [np.empty(0)] * S
    for s in range(S - 1, -1, -1):
        ll = seg_bins[s]["ll"]
        M = len(ll)
        lb = np.zeros((M, K), dtype=np.float64)
        if s == S - 1:
            lb[M - 1] = 0.0
        else:
            nxt = (
                log_beta_all[s + 1][0]
                + seg_bins[s + 1]["ll"][0]
                + (lp_rst if seg_bins[s + 1].get("calibration", True) else 0.0)
            )
            nxt -= logsumexp_fn(nxt)
            lb[M - 1] = circ_conv_fn(nxt, k_rst_bwd[s])
        for m in range(M - 2, -1, -1):
            nxt = lb[m + 1] + ll[m + 1]
            nxt -= logsumexp_fn(nxt)
            lb[m] = circ_conv_fn(nxt, within[s][m])
        log_beta_all[s] = lb

    results: list[dict[str, np.ndarray]] = []
    cos_p, sin_p = np.cos(phis), np.sin(phis)
    for s in range(S):
        M = len(seg_bins[s]["t_b"])
        th_sm = np.zeros(M, dtype=np.float64)
        sig_sm = np.zeros(M, dtype=np.float64)
        for m in range(M):
            lp = log_alpha_all[s][m] + log_beta_all[s][m]
            lp -= logsumexp_fn(lp)
            p = np.exp(lp)
            cx = float(np.sum(p * cos_p))
            sx = float(np.sum(p * sin_p))
            R_len = max(1e-12, min(1.0 - 1e-12, math.hypot(cx, sx)))
            sig_circ = math.sqrt(max(0.0, -2.0 * math.log(R_len))) * RAD2DEG

            k_map = int(np.argmax(lp))
            phi_map = float(phis[k_map])
            loc_mask = np.abs(wrap_rad(phis - phi_map)) <= math.radians(30.0)
            p_loc = p[loc_mask]
            s_loc = float(np.sum(p_loc))
            if s_loc > 0.1:
                c_l = float(np.sum(p_loc * cos_p[loc_mask]))
                s_l = float(np.sum(p_loc * sin_p[loc_mask]))
                th_sm[m] = math.atan2(s_l, c_l) if math.hypot(c_l, s_l) > 1e-12 else phi_map
            else:
                th_sm[m] = math.atan2(sx, cx) if math.hypot(cx, sx) > 1e-12 else phi_map
            sig_sm[m] = min(180.0, max(sig_min_deg, sig_circ))
        results.append({
            "t_b": seg_bins[s]["t_b"],
            "th_sm": th_sm,
            "sig_sm": sig_sm,
            "w_eff": seg_bins[s]["w_eff"],
        })
    return results


def solve_arm_controller_yaw_chains_v44(
    sess: dict[str, Any],
    sub_spans: list[dict[str, Any]],
    chains: list[list[int]],
    R_aligned: np.ndarray,
    aw_aligned: np.ndarray,
    yaw_drift_deg: np.ndarray,
    sigma_yaw_deg: np.ndarray,
    obs_yaw: np.ndarray,
    u_hat_arr: np.ndarray,
    post_is_upright: np.ndarray,
    post_is_sit: np.ndarray,
    post_is_kneel: np.ndarray,
    post_is_lie: np.ndarray,
    opr_helpers: dict[str, Any],
    obs_mount_clean: np.ndarray | None = None,
    d_eff_out: np.ndarray | None = None,
) -> np.ndarray:
    """ref_v4_4 Arm Circular-HMM Solver: guarded 1.5 Hz elbow-accel + high-G diffusion + static-pose gate."""
    solved_arm_mask = np.zeros((len(sub_spans), 2), dtype=bool)
    slot_present = sess["slot_present"]
    nat_conn_all = sess["raw"]["native_connected"]
    if obs_mount_clean is not None:
        obs_mount_clean[:, 7:9] = 0.0
    bo = sess["bo"]
    l_la = bo["lowerArmLength"]
    grip_ctrl_m = float(opr_helpers["GRIP_CTRL_M"])
    if d_eff_out is not None:
        d_eff_out[:] = l_la + grip_ctrl_m
    if not sub_spans or not chains:
        return solved_arm_mask
    if not np.any(slot_present[7:9]) or not np.any(nat_conn_all[:, 1:3]):
        return solved_arm_mask

    t_all = sess["t"]
    dt_all = sess["dt"]
    fresh_raw = sess["fresh_raw"]
    bad_global = sess["bad_global"]
    pause_all = sess["raw"]["pause_tracking"].astype(bool)
    dead_post_all = post_is_sit | post_is_kneel | post_is_lie

    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    l_ua = bo["upperArmLength"]
    max_neck_reach = max(1.45, ws + sd + l_ua + l_la + 0.40)

    K_grid = int(opr_helpers["K_GRID"])
    phis = np.radians(np.linspace(-180.0, 180.0, K_grid, endpoint=False))
    cos_g = np.cos(phis)
    sin_g = np.sin(phis)

    prepare_geom_fn = opr_helpers["prepare_arm_span_geometry"]
    estimate_deff_fn = opr_helpers["estimate_arm_chain_d_eff"]
    build_ch1_fn = opr_helpers["build_arm_bin_logliks"]
    detect_glitch_fn = opr_helpers["detect_ctrl_optical_glitch_mask"]
    detect_imu_br_fn = opr_helpers["detect_boundary_imu_breaks"]
    logsumexp_fn = opr_helpers["logsumexp_1d"]
    circ_conv_fn = opr_helpers["circular_convolve_log"]
    make_kernel_fn = opr_helpers["make_wrapped_gaussian_kernel"]
    sigma_d_marg_m = float(opr_helpers["SIGMA_D_MARG_M"])

    # Dilated dead_post_all (+-2.0 s) prevents pre-sit / post-sit Ch1 contamination
    dead_post_pad_all = _pad_bool_mask(t_all, dead_post_all, _V44_DEAD_POST_PAD_S)

    span_geoms = [
        prepare_geom_fn(
            sess, sp, R_aligned[int(sp["s0"]) : int(sp["s1"]), 2],
            pause_all, dead_post_pad_all, bo, ws, sd, l_ua, max_neck_reach,
        )
        for sp in sub_spans
    ]

    grip_by_span: dict[int, float] = {}
    if sub_spans:
        d_glob = float(estimate_deff_fn(span_geoms, l_ua, l_la))
        for i in range(len(sub_spans)):
            grip_by_span[i] = d_glob
    if d_eff_out is not None:
        for i, sp in enumerate(sub_spans):
            d_eff_out[int(sp["s0"]) : int(sp["s1"]), :] = float(grip_by_span[i])

    d_eff_init = float(grip_by_span[0]) if grip_by_span else (l_la + grip_ctrl_m)
    acc_spans = [
        _prepare_span_accel_v44(
            sess, sp, R_aligned[int(sp["s0"]) : int(sp["s1"]), 2], u_hat_arr,
            pause_all, dead_post_all, bo, ws, sd, l_ua, d_eff_init, detect_glitch_fn,
        )
        for sp in sub_spans
    ]

    for ch_sps in chains:
        if not ch_sps:
            continue
        S = len(ch_sps)
        first_is_reset = (
            sub_spans[ch_sps[0]]["reset_type"] in ("mounting", "full")
            and sub_spans[ch_sps[0]]["split_kind"] != "post_strap_shift"
        )

        for arm_i, arm_k, nc_i, e_arm in ((0, 7, 1, 6), (1, 8, 2, 7)):
            if not slot_present[arm_k] or not np.any(nat_conn_all[:, nc_i]):
                continue

            arm_breaks_glob = sorted(float(tb) for tb in (sess.get("phys_imu_breaks_by_k") or {}).get(arm_k, []))

            # Pass A: Pure yaw-invariant controller->elbow lever calibration.
            # SLIMEHR2 records raw OpenVR (+Z) controller quaternions (optical_openvr_active=True),
            # whereas legacy SLIMEHR1 recorded HalfHorizontal (-Z). Match the prior Z sign cleanly.
            ch_acc_spans = [acc_spans[idx_sp] for idx_sp in ch_sps]
            n_ovr_tot = sum(int(sp_a["arms"][arm_k].get("n_opt_ovr_true", 0)) for sp_a in ch_acc_spans)
            n_val_tot = sum(int(sp_a["arms"][arm_k].get("n_opt_valid", 0)) for sp_a in ch_acc_spans)
            ctrl_z_sign = 1.0 if (n_val_tot > 0 and 2 * n_ovr_tot > n_val_tot) else -1.0
            r_el_ctrl_a = _estimate_r_el_ctrl_yaw_invariant(
                ch_acc_spans, arm_k, d_eff_init, l_la, ctrl_z_sign=ctrl_z_sign
            )

            delta_hw_arm: list[float] = []
            l_diff_arm: list[float] = []
            for r in range(S - 1):
                b_pre = int(sub_spans[ch_sps[r]]["s1"]) - 1
                b_post = int(sub_spans[ch_sps[r + 1]]["s0"])
                delta_hw_arm.append(float(wrap_rad(sess["psi"][b_post, arm_k] - sess["psi"][b_pre, arm_k])))
                imu_br = detect_imu_br_fn(sess, b_pre, b_post)
                if bool(imu_br[arm_k]):
                    l_diff_arm.append(90.0)
                else:
                    u_pre = sess["L_mount"][b_pre, arm_k, :, 1]
                    u_post = sess["L_mount"][b_post, arm_k, :, 1]
                    up_diff_deg = math.degrees(math.acos(float(np.clip(np.dot(u_pre, u_post), -1.0, 1.0))))
                    l_diff_arm.append(up_diff_deg)

            def _assemble_chain_bins_v44(
                r_ctrl_vec: np.ndarray,
                phi_ref_by_span: list[np.ndarray] | None,
            ) -> tuple[list[dict[str, Any]], list[list[float]], float]:
                raw_spans = []
                S_pp_ch = 0.0
                S_pd_ch = 0.0
                S_dd_ch = 0.0
                S_pp_loc_ch = 0.0
                W_acc_chain = 0.0
                for loc_i, idx_sp in enumerate(ch_sps):
                    g = span_geoms[idx_sp]
                    sp_a = acc_spans[idx_sp]
                    phi_ref_sp = phi_ref_by_span[loc_i] if phi_ref_by_span is not None else None
                    tb_0, ll_ch1_0, w_ch1_0, nvb_0, idxv_0, sch_0 = build_ch1_fn(
                        g["arms"][arm_k],
                        l_ua,
                        grip_by_span[idx_sp],
                        cos_g,
                        sin_g,
                        apply_chain_schur=False,
                        return_schur=True,
                        phi_ref_bins=phi_ref_sp,
                        skip_provisional=True,
                        dt_bin_s=_V44_DT_BIN_S,
                    )
                    dur_sp = float(sp_a["t_sub"][-1] - sp_a["t_sub"][0]) if len(sp_a["t_sub"]) >= 2 else 0.0
                    t_edges_sp = np.linspace(0.0, max(dur_sp, 1e-6), len(tb_0) + 1)
                    acc_b = _build_accel_bin_logliks_v44(sp_a, arm_k, r_ctrl_vec, t_edges_sp, phis)

                    # Upgrade 3: Gate out static desk / parked / motionless-hanging / collinear Ch1 bins!
                    static_or_parked = (
                        (acc_b["dead_frac_bin"] > 0.05)
                        | (acc_b["v_hand_bin"] < 0.10)
                        | ((acc_b["v_hmd_bin"] < 0.06) & (acc_b["a_ch_bin"] < 0.25))
                        | (sch_0["sch_eff"] < 0.25)
                    )
                    al_loc_sp = np.where(static_or_parked, 0.0, sch_0["alpha_loc"])
                    w_raw_sp = np.where(static_or_parked, 0.0, sch_0["w_raw"])
                    ll_ch1_sp = np.where(static_or_parked[:, None], 0.0, ll_ch1_0)

                    act_0 = (w_raw_sp > 0.0) & (sch_0["I_pp"] > 1e-12) & (sch_0["I_dd"] > 1e-12)
                    if np.any(act_0):
                        S_pp_ch += float(np.sum(sch_0["I_pp"][act_0]))
                        S_pd_ch += float(np.sum(sch_0["I_pd"][act_0]))
                        S_dd_ch += float(np.sum(sch_0["I_dd"][act_0]))
                        S_pp_loc_ch += float(np.sum(al_loc_sp[act_0] * sch_0["I_pp"][act_0]))

                    W_acc_chain += float(np.sum(acc_b["w_acc"]))
                    raw_spans.append((idx_sp, tb_0, ll_ch1_sp, nvb_0, idxv_0, al_loc_sp, w_raw_sp, acc_b))

                g_scale_ch = 1.0
                if S_pp_ch > 1e-12 and S_dd_ch > 1e-12:
                    tau_d_ch = 1.0 / (sigma_d_marg_m ** 2)
                    sch_ch = float(np.clip(1.0 - (S_pd_ch * S_pd_ch) / max(S_pp_ch * S_dd_ch, 1e-18), 0.0, 1.0))
                    al_ch = (sch_ch * S_dd_ch + tau_d_ch) / max(S_dd_ch + tau_d_ch, 1e-12)
                    mean_al_loc = S_pp_loc_ch / max(S_pp_ch, 1e-12)
                    g_scale_ch = float(min(1.0, al_ch / max(mean_al_loc, 1e-6)))

                # Primary authority to chest-free 1.5 Hz elbow accel; Ch1 supplements only
                # active non-static non-collinear bins without elbow accel (reduced weight when
                # chain already has rich unbiased accel coverage so shoulder protraction cannot bias).
                ch1_bg_mult = 0.15 if W_acc_chain >= 4.0 else 1.0

                seg_bins_out: list[dict[str, Any]] = []
                breaks_out: list[list[float]] = []
                tot_w = 0.0
                for idx_sp, t_b, ll_ch1_sp, n_vb, idx_valid, al_loc_sp, w_raw_sp, acc_b in raw_spans:
                    g = span_geoms[idx_sp]
                    s0, s1 = g["s0"], g["s1"]
                    t_sp0 = float(t_all[s0])
                    t_sp1 = float(t_all[s1 - 1])
                    sp_br_rel = [tb - t_sp0 for tb in arm_breaks_glob if t_sp0 <= tb <= t_sp1]
                    breaks_out.append(sp_br_rel)

                    al_final = np.minimum(1.0, al_loc_sp * g_scale_ch)
                    rel_scale = np.where(al_loc_sp > 1e-12, al_final / np.maximum(al_loc_sp, 1e-12), 0.0)
                    w_acc_sp = acc_b["w_acc"]
                    ch1_mult = np.where(w_acc_sp > 0.05, 0.0, ch1_bg_mult)

                    ll_ch1_eff = ll_ch1_sp * (rel_scale * ch1_mult)[:, None]
                    w_ch1_eff = w_raw_sp * al_final * ch1_mult
                    ll_tot = acc_b["ll_acc"] + ll_ch1_eff
                    w_eff = w_acc_sp + w_ch1_eff
                    for b in range(len(t_b)):
                        if w_eff[b] > 0.0:
                            ll_tot[b] -= float(np.max(ll_tot[b]))

                    tot_w += float(np.sum(w_eff))
                    seg_bins_out.append({
                        "t_b": t_b,
                        "t_glob_b": t_sp0 + t_b,
                        "ll": ll_tot,
                        "w_eff": w_eff,
                        "w_acc": w_acc_sp,
                        "ex1g_bin": acc_b["ex1g_bin"],
                        "v_hand_bin": acc_b["v_hand_bin"],
                        "dead_frac_bin": acc_b["dead_frac_bin"],
                        "n_vb": n_vb,
                        "idx_valid": idx_valid,
                        "calibration": sub_spans[idx_sp]["mount_src"].startswith("explicit_"),
                        "phys_breaks_s": sp_br_rel,
                    })
                return seg_bins_out, breaks_out, tot_w

            seg_bins, arm_breaks_by_seg, total_w = _assemble_chain_bins_v44(r_el_ctrl_a, None)
            if total_w <= 0.0:
                continue

            sm_res = _run_arm_hmm_chain_1d_v44(
                seg_bins,
                delta_hw_arm,
                l_diff_arm,
                first_is_reset,
                phis,
                logsumexp_fn,
                circ_conv_fn,
                make_kernel_fn,
                phys_breaks_by_seg=arm_breaks_by_seg,
            )

            # Pass B: Refine 3D r_el_ctrl + branch-consistent Ch1 Schur on provisional trajectory
            phi_prov_by_span = [sm_res[loc_i]["th_sm"] for loc_i in range(S)]
            tb_prov_by_span = [sm_res[loc_i]["t_b"] for loc_i in range(S)]
            r_el_ctrl_b = _refine_r_el_ctrl_3d(
                acc_spans, ch_sps, arm_k, r_el_ctrl_a, phi_prov_by_span, tb_prov_by_span, l_la
            )
            seg_bins_b, arm_breaks_by_seg_b, total_w_b = _assemble_chain_bins_v44(r_el_ctrl_b, phi_prov_by_span)
            if total_w_b <= 0.0:
                continue
            seg_bins = seg_bins_b
            arm_breaks_by_seg = arm_breaks_by_seg_b
            sm_res = _run_arm_hmm_chain_1d_v44(
                seg_bins,
                delta_hw_arm,
                l_diff_arm,
                first_is_reset,
                phis,
                logsumexp_fn,
                circ_conv_fn,
                make_kernel_fn,
                phys_breaks_by_seg=arm_breaks_by_seg,
            )

            # Continuous unwrap + interpolation across software resets (identical to ref_v4_3)
            interp_groups = [[0]]
            for j in range(1, len(ch_sps)):
                change = wrap_rad(sm_res[j]["th_sm"][0] - sm_res[j - 1]["th_sm"][-1] + delta_hw_arm[j - 1])
                if abs(change) > math.radians(6.0) or l_diff_arm[j - 1] >= 5.0:
                    interp_groups.append([])
                interp_groups[-1].append(j)

            interpolants = {}
            for group in interp_groups:
                tg_raw = np.concatenate([seg_bins[j]["t_glob_b"] for j in group])
                tot_wrapped = np.concatenate([
                    sm_res[j]["th_sm"] + sess["psi"][sub_spans[ch_sps[j]]["s0"], arm_k] for j in group
                ])
                sg_raw = np.concatenate([sm_res[j]["sig_sm"] for j in group])
                valid_cuts: list[tuple[float, int]] = []
                prev_b = 0
                for tb in arm_breaks_glob:
                    if len(tg_raw) < 2 or not (tg_raw[0] < tb < tg_raw[-1]):
                        continue
                    b_cut = int(np.searchsorted(tg_raw, tb, side="right"))
                    if prev_b < b_cut < len(tg_raw):
                        valid_cuts.append((tb, b_cut))
                        prev_b = b_cut
                cut_times = [c[0] for c in valid_cuts]
                cut_bins = [0] + [c[1] for c in valid_cuts] + [len(tg_raw)]
                pieces = [
                    (
                        tg_raw[cut_bins[pi] : cut_bins[pi + 1]],
                        np.unwrap(tot_wrapped[cut_bins[pi] : cut_bins[pi + 1]]),
                        sg_raw[cut_bins[pi] : cut_bins[pi + 1]],
                    )
                    for pi in range(len(cut_bins) - 1)
                ]
                for j in group:
                    interpolants[j] = (cut_times, pieces)

            for loc_i, idx_sp in enumerate(ch_sps):
                sp = sub_spans[idx_sp]
                s0, s1 = int(sp["s0"]), int(sp["s1"])
                ts = t_all[s0:s1] - t_all[s0]
                t_b = sm_res[loc_i]["t_b"]
                cut_times, pieces = interpolants[loc_i]
                t_frm = t_all[s0:s1]
                if not cut_times:
                    tg, total, sg = pieces[0]
                    th_full = wrap_rad(np.interp(t_frm, tg, total) - sess["psi"][s0:s1, arm_k])
                    sig_full = np.interp(t_frm, tg, sg)
                else:
                    tot_interp = np.empty(s1 - s0, dtype=np.float64)
                    sig_full = np.empty(s1 - s0, dtype=np.float64)
                    p_idx = np.searchsorted(cut_times, t_frm, side="right")
                    for pi, (tg_p, tot_p, sg_p) in enumerate(pieces):
                        m_p = p_idx == pi
                        if np.any(m_p):
                            tot_interp[m_p] = np.interp(t_frm[m_p], tg_p, tot_p)
                            sig_full[m_p] = np.interp(t_frm[m_p], tg_p, sg_p)
                    th_full = wrap_rad(tot_interp - sess["psi"][s0:s1, arm_k])

                yaw_drift_deg[s0:s1, arm_k] = wrap_deg(th_full * RAD2DEG)
                sigma_yaw_deg[s0:s1, arm_k] = sig_full
                Ra_y = rot_y_mat(th_full)
                R_aligned[s0:s1, arm_k] = np.einsum("fij,fjk->fik", Ra_y, sess["R_meas_0"][s0:s1, arm_k])
                aw_aligned[s0:s1, arm_k] = np.einsum("fij,fj->fi", Ra_y, sess["a_w_0"][s0:s1, arm_k])
                solved_arm_mask[idx_sp, arm_i] = True

                # Honest continuous obs_yaw [0, 1] (0.0 inside parked/static dead zones!)
                w_eff_b = sm_res[loc_i]["w_eff"]
                sig_b = sm_res[loc_i]["sig_sm"]
                v_hand_b = seg_bins[loc_i]["v_hand_bin"]
                dead_f_b = seg_bins[loc_i]["dead_frac_bin"]
                obs_b = (w_eff_b > 0.0) & (sig_b <= 15.0) & (dead_f_b <= 0.05)
                obs_idx = np.where(obs_b)[0]
                if len(obs_idx) > 0:
                    M_b = len(t_b)
                    is_obs_b = obs_b.copy()
                    is_br_b = np.zeros(M_b, dtype=bool)
                    for b in range(M_b):
                        if not is_obs_b[b] and dead_f_b[b] <= 0.05 and v_hand_b[b] >= 0.08:
                            d_sec = float(np.min(np.abs(t_b[obs_idx] - t_b[b])))
                            if d_sec <= 8.0 and sig_b[b] <= 9.0:
                                is_br_b[b] = True
                    b_idx = np.clip(np.searchsorted(t_b, ts, side="left"), 0, M_b - 1)
                    b_prev = np.maximum(0, b_idx - 1)
                    b_near = np.where(np.abs(ts - t_b[b_prev]) < np.abs(ts - t_b[b_idx]), b_prev, b_idx)
                    snr_obs = np.clip(1.0 - (sig_full / 14.0) ** 2, 0.55, 1.0)
                    snr_br = np.clip(0.80 * (1.0 - sig_full / 12.0), 0.30, 0.78)
                    oy = np.where(is_obs_b[b_near], snr_obs, np.where(is_br_b[b_near], snr_br, 0.0))
                    arm_data_sp = span_geoms[idx_sp]["arms"][arm_k]
                    nat_conn_sp = arm_data_sp.get("nat_conn")
                    if nat_conn_sp is None:
                        nat_conn_sp = nat_conn_all[s0:s1, nc_i].astype(bool)
                    ok_obs_f = (
                        fresh_raw[s0:s1, arm_k].astype(bool)
                        & fresh_raw[s0:s1, 2].astype(bool)
                        & (~bad_global[s0:s1])
                        & (~pause_all[s0:s1])
                        & (~dead_post_pad_all[s0:s1])
                        & nat_conn_sp
                    )
                    ctrl_fin_sp = arm_data_sp.get("ctrl_fin")
                    if ctrl_fin_sp is not None:
                        ok_obs_f = ok_obs_f & ctrl_fin_sp
                    ctrl_glitch_sp = arm_data_sp.get("ctrl_glitch_pad")
                    if ctrl_glitch_sp is not None:
                        ok_obs_f = ok_obs_f & (~ctrl_glitch_sp)
                    obs_yaw[s0:s1, arm_k] = np.where(ok_obs_f, oy, 0.0)
                else:
                    obs_yaw[s0:s1, arm_k] = 0.0

                if obs_mount_clean is not None:
                    obs_mount_clean[s0:s1, arm_k] = 0.0

                # Re-solve drift-aligned CH->UA lever arm u_hat (identical to ref_v4_3)
                if s1 - s0 >= 50:
                    m_sp = post_is_upright[s0:s1] & (~bad_global[s0:s1]) & fresh_raw[s0:s1, 2] & fresh_raw[s0:s1, arm_k]
                    if int(np.sum(m_sp)) >= 25:
                        st_sp = np.concatenate([
                            aw_aligned[s0:s1, 2], aw_aligned[s0:s1, arm_k],
                            R_aligned[s0:s1, 2].reshape(-1, 9), R_aligned[s0:s1, arm_k].reshape(-1, 9),
                        ], axis=-1)
                        if not np.all(np.isfinite(st_sp)):
                            st_sp = np.where(np.isfinite(st_sp), st_sp, 0.0)
                        f_sp = zp_svf4(st_sp, ts, fc_hz=4.2, gap_reset_s=0.15)
                        a2_f, aa_f = f_sp[:, 0:3], f_sp[:, 3:6]
                        k2_f = central_d2_nonuniform(f_sp[:, 6:15].reshape(-1, 3, 3), ts, gap_reset_s=0.15)
                        ka_f = central_d2_nonuniform(f_sp[:, 15:24].reshape(-1, 3, 3), ts, gap_reset_s=0.15)
                        A_e = np.concatenate([k2_f[m_sp], -ka_f[m_sp]], axis=-1)
                        y_e = aa_f[m_sp] - a2_f[m_sp]
                        dt_e = dt_all[s0:s1][m_sp]
                        u_pr = np.concatenate(NOMINAL_EDGE_U[e_arm])
                        u_e = u_pr.copy()
                        lam_e = 20.0
                        I6_e = lam_e * np.eye(6, dtype=np.float64)
                        for _ in range(4):
                            res_e = y_e - np.einsum("mij,j->mi", A_e, u_e)
                            d_sc = 0.25 + 0.25 * np.sqrt(np.sum(y_e * y_e, axis=-1))
                            cw_e = dt_e / (1.0 + (np.sum(res_e * res_e, axis=-1) / (d_sc * d_sc)) ** 2)
                            G_e = np.einsum("m,mri,mrj->ij", cw_e, A_e, A_e) + I6_e
                            rhs_e = np.einsum("m,mri,mr->i", cw_e, A_e, y_e) + lam_e * u_pr
                            u_e = np.linalg.solve(G_e, rhs_e)
                        if np.all(np.isfinite(u_e)):
                            u_hat_arr[s0:s1, e_arm] = u_e[None, :]

    return solved_arm_mask
