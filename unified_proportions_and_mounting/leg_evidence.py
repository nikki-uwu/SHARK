"""Static 6-DOF leg mounting evidence and solver with mandatory safety guards.

One constant 3D mounting per leg during a calibration, with NO fixed heading,
NO L/R symmetry forcing, and NO turning-stride downweighting.

Mandatory physical guards enforced identically across static_fit and eval_p8_dynamic_pair:
1. non_seated > 0.50
2. q_up(HIP, TH) = smoothstep((R_hip[:, 1, 1] - 0.55) / 0.20)
                 * smoothstep((R_th[:, 1, 1] - 0.25) / 0.20)
3. Back-hemisphere guard Rc_p[:, 2, 1] < 0.15 on Obs B flexion-plane residuals
4. Monotonic max(0, cos(phi))^p + low-angle 10-16 deg taper
   q_lo = smoothstep((phi_deg - 10.0) / 6.0)

Pure ASCII. Right-handed Y-up RUB (+X right, +Y up, -Z forward; Ry(+theta) = CCW = +LEFT).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

_THIS_DIR = Path(__file__).resolve().parent
_IK_ROOT = next(
    (p for p in (_THIS_DIR, *_THIS_DIR.parents) if (p / "tools" / "offline_leg_mount_3d.py").is_file()),
    _THIS_DIR.parent,
)
_TOOLS_DIR = _IK_ROOT / "tools"
if (_TOOLS_DIR / "offline_leg_mount_3d.py").is_file() and str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import offline_leg_mount_3d as ref  # noqa: E402

# Phase-2B selected operating point: B1_safe_cos2pos (p = 2.0)
COS_POWER: float = 2.0
BACK_HEMISPHERE_MAX_R21: float = 0.15
NON_SEATED_MIN: float = 0.50


def motion(
    t: np.ndarray,
    dt: np.ndarray,
    hip: np.ndarray,
    thigh: np.ndarray,
    shin: np.ndarray,
    rate: np.ndarray,
    valid: np.ndarray,
    non_seated: np.ndarray,
    interval_ok: np.ndarray,
    *,
    cos_power: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pre-mount hinge evidence weights (cos_phi, axis_W, w_vel, w_plane).

    Evaluated strictly in the upright-entered pre-mount frame so candidate leg
    rotations cannot erase the frames that disprove them.
    """
    p_cos = COS_POWER if cos_power is None else float(cos_power)

    t_arr = np.asarray(t, dtype=np.float64)
    dt_raw = np.asarray(dt, dtype=np.float64)
    dt_fin = np.isfinite(dt_raw)
    dt_safe = np.clip(np.where(dt_fin, dt_raw, 0.0), 0.0, 0.10)

    ns_raw = np.asarray(non_seated, dtype=np.float64)
    ns_ok = np.isfinite(ns_raw) & (ns_raw > NON_SEATED_MIN)

    th_y_raw = np.asarray(thigh[:, :, 1], dtype=np.float64)
    sh_y_raw = np.asarray(shin[:, :, 1], dtype=np.float64)
    th_y_fin = np.all(np.isfinite(th_y_raw), axis=1)
    sh_y_fin = np.all(np.isfinite(sh_y_raw), axis=1)
    leg_fin = th_y_fin & sh_y_fin

    hip_11_raw = np.asarray(hip[:, 1, 1], dtype=np.float64)
    th_11_raw = np.asarray(thigh[:, 1, 1], dtype=np.float64)
    hip_11_fin = np.isfinite(hip_11_raw)
    th_11_fin = np.isfinite(th_11_raw)

    rate_raw = np.asarray(rate, dtype=np.float64)
    rate_fin = np.all(np.isfinite(rate_raw), axis=1)

    valid_eff = (
        np.asarray(valid, dtype=bool)
        & ns_ok
        & leg_fin
        & hip_11_fin
        & th_11_fin
        & dt_fin
    )

    # Sanitize leg columns before arithmetic; compute unmasked angle_raw for central dphi
    # so 1-frame HIP dropouts or non_seated <= 0.50 crossings never create fake 0 deg cliffs.
    th_y_safe = np.where(th_y_fin[:, None], th_y_raw, 0.0)
    sh_y_safe = np.where(sh_y_fin[:, None], sh_y_raw, 0.0)
    cosine_raw = np.where(
        leg_fin,
        np.clip(np.einsum("ni,ni->n", th_y_safe, sh_y_safe), -1.0, 1.0),
        1.0,
    )
    angle_raw = np.arccos(cosine_raw)

    cosine = np.where(valid_eff, cosine_raw, 1.0)
    angle = np.where(valid_eff, angle_raw, 0.0)
    phi_deg = np.degrees(angle)

    dphi = np.zeros_like(angle)
    stencil_full = np.zeros(t_arr.size, dtype=bool)
    if t_arr.size >= 3:
        span = t_arr[2:] - t_arr[:-2]
        iv_ok = np.asarray(interval_ok, dtype=bool)
        stencil = (
            iv_ok[:-1]
            & iv_ok[1:]
            & leg_fin[:-2]
            & leg_fin[1:-1]
            & leg_fin[2:]
            & np.isfinite(span)
            & (span > 1e-4)
            & (span < 0.30)
        )
        np.divide(angle_raw[2:] - angle_raw[:-2], span, where=stencil, out=dphi[1:-1])
        stencil_full[1:-1] = stencil

    # Guard 2: upright HIP and TH gate (torso-pitch tolerant, blocks seated horizontal thigh)
    hip_11 = np.where(hip_11_fin, hip_11_raw, 0.0)
    th_11 = np.where(th_11_fin, th_11_raw, 0.0)
    q_up = (
        ref._smoothstep((hip_11 - 0.55) / 0.20)
        * ref._smoothstep((th_11 - 0.25) / 0.20)
    )

    # Guard 4: low-angle 10-16 deg screw-home taper + monotonic max(0, cos(phi))^p
    q_lo = ref._smoothstep((phi_deg - 10.0) / 6.0)
    cos_pos = np.maximum(cosine, 0.0)
    cos_w = cos_pos ** p_cos

    # Flexion-plane normal precision grows with sin^2(phi) relative to sensor scatter
    lever2 = 1.0 - cosine * cosine
    scatter2 = ref.SIGMA_PLANE_TH_RAD ** 2 + ref.SIGMA_PLANE_SH_RAD ** 2
    support = (dt_safe / ref.TAU_EFF_S) * valid_eff.astype(np.float64) * q_up
    plane = support * q_lo * (lever2 / (lever2 + scatter2)) * cos_w

    # Flexion share of relative angular velocity over one independent correlation interval
    rate_eff = np.where((valid_eff & rate_fin)[:, None], rate_raw, 0.0)
    speed2 = np.einsum("ni,ni->n", rate_eff, rate_eff)
    variance = (ref.SIGMA_TW_RAD / ref.TAU_EFF_S) ** 2
    fraction = np.minimum(dphi * dphi, speed2) / (speed2 + variance)
    angular = plane * fraction * stencil_full.astype(np.float64)

    signed = np.where(dphi >= 0.0, -1.0, 1.0) / np.maximum(np.sqrt(speed2), 1e-8)
    axis = rate_eff * signed[:, None]
    return cosine, axis, angular, plane


def strength(angular: np.ndarray, plane: np.ndarray) -> dict[str, float]:
    """Compute smooth dynamic observability amplitude in [0, 1]."""
    v = float(np.sum(angular))
    p = float(np.sum(plane))
    score = float(ref._smoothstep((v - 2.0) / 8.0) * ref._smoothstep((p - 3.0) / 10.0))
    return {"obs_dyn": score, "vel_eff": v, "plane_eff": p}


def bend_vs_walk_axis_diagnostic(
    thigh_solved: np.ndarray,
    shin_solved: np.ndarray,
    axis_W: np.ndarray,
    w_vel: np.ndarray,
    cos_phi: np.ndarray,
    cos_phi_opp: np.ndarray | None,
    valid_opp: np.ndarray | None,
) -> dict[str, float | None]:
    """Read-only diagnostic measuring functional knee-axis shift between loaded bends and walking.

    Compares the weighted signed hinge axis in the solved bone frame over matched 20-50 deg
    knee flexion during bilateral bends (both knees flexed similarly) vs unilateral walking
    swing (opposite knee nearly straight). Purely Ry-invariant and mirror-symmetric.
    """
    out: dict[str, float | None] = {
        "bend_vs_walk_knee_axis_diff_deg": None,
        "bend_vs_walk_signed_sh_deg": None,
        "bend_vs_walk_signed_th_deg": None,
        "bend_vel_eff": 0.0,
        "walk_vel_eff": 0.0,
    }
    if cos_phi_opp is None or valid_opp is None:
        return out

    phi_deg = np.degrees(np.arccos(np.clip(cos_phi, -1.0, 1.0)))
    phi_opp_deg = np.degrees(np.arccos(np.clip(cos_phi_opp, -1.0, 1.0)))
    mid = (w_vel > 0.0) & np.asarray(valid_opp, dtype=bool) & (phi_deg >= 20.0) & (phi_deg <= 50.0)
    if not np.any(mid):
        return out

    m_bend = mid & (phi_opp_deg >= 18.0) & (np.abs(phi_deg - phi_opp_deg) <= 18.0)
    m_walk = mid & (phi_opp_deg < 16.0) & ((phi_deg - phi_opp_deg) >= 12.0)

    w_b = float(np.sum(w_vel[m_bend]))
    w_w = float(np.sum(w_vel[m_walk]))
    out["bend_vel_eff"] = round(w_b, 3)
    out["walk_vel_eff"] = round(w_w, 3)
    if w_b < 0.25 or w_w < 0.25:
        return out

    def _mean_left_yaw_deg(R_seg: np.ndarray, mask: np.ndarray) -> float | None:
        u = np.einsum("nji,nj->ni", R_seg[mask], axis_W[mask])
        w = w_vel[mask]
        vx = float(np.sum(w * u[:, 0]))
        vz = float(np.sum(w * u[:, 2]))
        if math.hypot(vx, vz) < 1e-9:
            return None
        # +X is nominal hinge; Ry(+theta)@[1,0,0] = [cos, 0, -sin] -> left-positive yaw = atan2(-vz, vx)
        return math.degrees(math.atan2(-vz, vx))

    def _wrap_deg(a: float) -> float:
        return (a + 180.0) % 360.0 - 180.0

    sh_b = _mean_left_yaw_deg(shin_solved, m_bend)
    sh_w = _mean_left_yaw_deg(shin_solved, m_walk)
    th_b = _mean_left_yaw_deg(thigh_solved, m_bend)
    th_w = _mean_left_yaw_deg(thigh_solved, m_walk)
    if sh_b is not None and sh_w is not None:
        diff_sh = _wrap_deg(sh_w - sh_b)
        out["bend_vs_walk_signed_sh_deg"] = round(diff_sh, 3)
        out["bend_vs_walk_knee_axis_diff_deg"] = round(abs(diff_sh), 3)
    if th_b is not None and th_w is not None:
        out["bend_vs_walk_signed_th_deg"] = round(_wrap_deg(th_w - th_b), 3)
    return out


def _rot_y(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_y_batch(theta: np.ndarray) -> np.ndarray:
    a = np.asarray(theta, dtype=np.float64)
    c = np.cos(a)
    s = np.sin(a)
    R = np.zeros((a.size, 3, 3), dtype=np.float64)
    R[:, 0, 0] = c
    R[:, 0, 2] = s
    R[:, 1, 1] = 1.0
    R[:, 2, 0] = -s
    R[:, 2, 2] = c
    return R


def _solve_1dof_gn(
    M_init: np.ndarray,
    prior: np.ndarray,
    relative: np.ndarray,
    wp: np.ndarray,
    *,
    max_iters: int,
    u: list[np.ndarray] | None = None,
    wt: np.ndarray | None = None,
    cp: np.ndarray | None = None,
    gravity: list[np.ndarray] | None = None,
    ws_ok: np.ndarray | None = None,
    active_indices: np.ndarray | None = None,
    plane_only_thigh: bool = False,
) -> tuple[np.ndarray, int, float]:
    """Run Cauchy-IRLS Gauss-Newton on SO(3)^2 for the 1-DOF knee mount fit."""
    M = np.array(M_init, dtype=np.float64, copy=True)
    has_vel = (not plane_only_thigh) and (u is not None) and (wt is not None) and (cp is not None)
    has_stand = (gravity is not None) and (ws_ok is not None) and (ws_ok.size > 0)

    def add(
        H: np.ndarray,
        b: np.ndarray,
        err: np.ndarray,
        w: np.ndarray,
        sigma: float,
        robust: float,
        terms: list[tuple[int, np.ndarray]],
    ) -> None:
        precision = w / (sigma * sigma) / (1.0 + (err / robust) ** 2)
        for i, vi in terms:
            z = precision * vi
            b[i] -= float(z @ err)
            for j, vj in terms:
                H[i, j] += float(z @ vj)

    peak = 0.0
    it = -1
    for it in range(max_iters):
        H = np.diag(prior)
        b = -prior * Rotation.from_matrix(M).as_rotvec().ravel()

        if has_vel and u is not None and wt is not None and cp is not None:
            a = u[0] @ M[0]
            c = u[1] @ M[1]
            for j, v in ((1, a), (4, c)):
                reach = np.hypot(v[:, 0], v[:, 2])
                twist = reach * np.arctan2(v[:, 2], v[:, 0])
                add(H, b, twist, wt, ref.SIGMA_TW_RAD, ref.CAUCHY_TW_RAD, [(j, reach)])
            jroll = 0.5 * (a[:, 0] + cp * c[:, 0])
            add(
                H,
                b,
                a[:, 1] - cp * c[:, 1],
                wt,
                ref.SIGMA_DROLL_RAD,
                ref.CAUCHY_DROLL_RAD,
                [(2, -jroll), (5, jroll)],
            )

        # Guard 3: Back-hemisphere guard Rc_p[:, 2, 1] < 0.15 on Obs B flexion plane
        R = M[0].T @ relative @ M[1]
        hem = R[:, 2, 1] < BACK_HEMISPHERE_MAX_R21
        if np.any(hem):
            Rh = R[hem]
            wph = wp[hem]
            jroll_p = 0.5 * (Rh[:, 1, 1] + Rh[:, 0, 0])
            add(
                H,
                b,
                Rh[:, 0, 1],
                wph,
                ref.SIGMA_PLANE_TH_RAD,
                ref.CAUCHY_PLANE_RAD,
                [(1, -Rh[:, 2, 1]), (2, jroll_p), (5, -jroll_p)],
            )
            if not plane_only_thigh:
                add(
                    H,
                    b,
                    Rh[:, 1, 0],
                    wph,
                    ref.SIGMA_PLANE_SH_RAD,
                    ref.CAUCHY_PLANE_RAD,
                    [(4, -Rh[:, 1, 2]), (2, -jroll_p), (5, jroll_p)],
                )

        if has_stand and gravity is not None and ws_ok is not None:
            for k, sr, sp in (
                (0, ref.SIGMA_GRAV_ROLL_TH_RAD, ref.SIGMA_GRAV_PITCH_TH_RAD),
                (1, ref.SIGMA_GRAV_ROLL_SH_RAD, ref.SIGMA_GRAV_PITCH_SH_RAD),
            ):
                g = gravity[k] @ M[k]
                ix = 3 * k
                add(H, b, g[:, 0], ws_ok, sr, np.deg2rad(6.0), [(ix + 1, -g[:, 2]), (ix + 2, g[:, 1])])
                add(H, b, g[:, 2], ws_ok, sp, np.deg2rad(6.0), [(ix, -g[:, 1]), (ix + 1, g[:, 0])])

        if active_indices is not None:
            H_sub = H[np.ix_(active_indices, active_indices)]
            b_sub = b[active_indices]
            if not (np.all(np.isfinite(H_sub)) and np.all(np.isfinite(b_sub))):
                break
            step_sub = np.linalg.solve(H_sub, b_sub)
            if not np.all(np.isfinite(step_sub)):
                break
            step_flat = np.zeros(6, dtype=np.float64)
            step_flat[active_indices] = step_sub
            step = step_flat.reshape(2, 3)
        else:
            if not (np.all(np.isfinite(H)) and np.all(np.isfinite(b))):
                break
            step = np.linalg.solve(H, b).reshape(2, 3)
            if not np.all(np.isfinite(step)):
                break

        peak = float(np.max(np.abs(step)))
        step *= min(1.0, np.deg2rad(25.0) / max(peak, 1e-15))
        M = M @ Rotation.from_rotvec(step).as_matrix()
        if peak < np.deg2rad(0.003):
            break

    return M, it + 1, float(np.degrees(peak))


def static_fit(
    t: np.ndarray,
    dt: np.ndarray,
    hip: np.ndarray,
    thigh: np.ndarray,
    shin: np.ndarray,
    valid: np.ndarray,
    non_seated: np.ndarray,
    interval_ok: np.ndarray,
    stand: np.ndarray,
    *,
    cos_power: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve one static 6-DOF (M_th, M_an) pair in SO(3) via two-pass Untwist + Refit.

    Pass 1 fits the twist-immune thigh-side bend plane plus upright gravity with
    ankle axial yaw frozen, then locks ankle axial yaw from quiet standing (or the
    straightest valid non-seated frames if standing support is insufficient).
    Frame-by-frame ankle axial twist is then unwound around the Pass 1 ankle shaft
    (+Y), and Pass 2 refits the full 1-DOF model starting from Pass 1.
    """
    p_cos = 0.0 if cos_power is None else float(cos_power)
    eye3 = np.eye(3, dtype=np.float64)
    hip_arr = np.asarray(hip, dtype=np.float64)
    th_arr = np.asarray(thigh, dtype=np.float64)
    sh_arr = np.asarray(shin, dtype=np.float64)
    hip_fin = np.all(np.isfinite(hip_arr), axis=(1, 2))
    th_fin = np.all(np.isfinite(th_arr), axis=(1, 2))
    sh_fin = np.all(np.isfinite(sh_arr), axis=(1, 2))
    hip_clean = np.where(hip_fin[:, None, None], hip_arr, eye3)
    th_clean = np.where(th_fin[:, None, None], th_arr, eye3)
    sh_clean = np.where(sh_fin[:, None, None], sh_arr, eye3)
    valid_clean = np.asarray(valid, dtype=bool) & hip_fin & th_fin & sh_fin

    rate = (
        ref._world_ang_vel_50hz(sh_clean, t, fin=sh_fin)
        - ref._world_ang_vel_50hz(th_clean, t, fin=th_fin)
    )
    cosine, axis, angular, plane = motion(
        t,
        dt,
        hip_clean,
        th_clean,
        sh_clean,
        rate,
        valid_clean,
        non_seated,
        interval_ok,
        cos_power=p_cos,
    )
    diag: dict[str, Any] = strength(angular, plane)
    obs = float(diag["obs_dyn"])
    M0 = np.stack((np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64)))
    if (not np.isfinite(obs)) or obs < 1e-3:
        diag["stand_s"] = 0.0
        diag["iters"] = 0
        diag["step_deg"] = 0.0
        diag["pass1_stand_lock_deg"] = 0.0
        diag["untwist_refit"] = True
        return M0, diag

    ns_raw = np.asarray(non_seated, dtype=np.float64)
    ns_ok = np.isfinite(ns_raw) & (ns_raw > NON_SEATED_MIN)
    dt_raw = np.asarray(dt, dtype=np.float64)
    dt_fin = np.isfinite(dt_raw)
    dt_safe = np.clip(np.where(dt_fin, dt_raw, 0.0), 0.0, 0.10)
    stand_raw = np.asarray(stand, dtype=np.float64)
    stand_fin = np.isfinite(stand_raw)
    stand_safe = np.where(stand_fin, np.maximum(stand_raw, 0.0), 0.0)
    valid_eff = valid_clean & ns_ok & dt_fin & stand_fin
    st = stand_safe * dt_safe * valid_eff.astype(np.float64)
    st_sum = float(np.sum(st))
    diag["stand_s"] = st_sum
    ws = st * (obs / st_sum) if st_sum > 0.25 else np.zeros_like(st)
    ok = ws > 0.0
    has_stand = bool(np.any(ok))
    gravity = [-R[ok, 1, :] for R in (th_clean, sh_clean)] if has_stand else None

    sig = np.array(
        [
            ref.SIGMA_ID_PITCH_RAD,
            ref.SIGMA_ID_TW_RAD,
            ref.SIGMA_ID_ROLL_TH_RAD,
            ref.SIGMA_ID_PITCH_RAD,
            ref.SIGMA_ID_TW_RAD,
            ref.SIGMA_ID_ROLL_SH_RAD,
        ],
        dtype=np.float64,
    )
    prior = (1.0 + (0.25 / obs) ** 2) / (sig * sig)

    # Pass 1: twist-immune thigh-side bend plane + upright gravity, ankle axial yaw frozen
    ap1 = plane > 0.0
    wp1 = plane[ap1]
    relative1 = th_clean[ap1].transpose(0, 2, 1) @ sh_clean[ap1]
    active_p1 = np.array([0, 1, 2, 3, 5], dtype=int)
    M1, iters1, step_deg1 = _solve_1dof_gn(
        M0,
        prior,
        relative1,
        wp1,
        max_iters=20,
        gravity=gravity,
        ws_ok=ws[ok] if has_stand else None,
        active_indices=active_p1,
        plane_only_thigh=True,
    )

    # Lock ankle axial yaw on M1[1] from standing (or straightest non-seated frames)
    alpha = 0.0
    if st_sum > 0.25:
        lk_mask = st > 0.0
        w_lk = st[lk_mask]
    else:
        phi_deg = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        lk_base = valid_clean & ns_ok & dt_fin & (phi_deg < 15.0)
        w_lk_full = np.where(lk_base, (1.0 - ref._smoothstep((phi_deg - 10.0) / 5.0)) * dt_safe, 0.0)
        lk_mask = w_lk_full > 0.0
        w_lk = w_lk_full[lk_mask] if float(np.sum(w_lk_full)) > 0.05 else np.zeros(0, dtype=np.float64)

    w_lk_sum = float(np.sum(w_lk))
    if w_lk.size > 0 and w_lk_sum > 0.0:
        T_lk = (th_clean[lk_mask] @ M1[0]).transpose(0, 2, 1) @ (sh_clean[lk_mask] @ M1[1])
        T_mean = np.einsum("n,nij->ij", w_lk, T_lk) / w_lk_sum
        c_lk = float(T_mean[0, 0])
        s_lk = float(T_mean[0, 2])
        if np.isfinite(c_lk) and np.isfinite(s_lk) and math.hypot(c_lk, s_lk) > 1e-9:
            alpha = math.atan2(-s_lk, c_lk)
            M1[1] = M1[1] @ _rot_y(alpha)

    # Unwind ankle axial twist frame-by-frame around M1[1] bone shaft (+Y)
    T1 = (th_clean @ M1[0]).transpose(0, 2, 1) @ (sh_clean @ M1[1])
    twist_y_raw = np.arctan2(T1[:, 0, 2], T1[:, 0, 0])
    twist_y = np.where(np.isfinite(twist_y_raw), twist_y_raw, 0.0)
    sh_untw = sh_clean @ (M1[1] @ _rot_y_batch(-twist_y) @ M1[1].T)
    sh_untw_ok = sh_fin & np.all(np.isfinite(sh_untw), axis=(1, 2))
    sh_untw = np.where(sh_untw_ok[:, None, None], sh_untw, eye3)

    # Pass 2: full 1-DOF refit on (thigh, untwisted ankle) starting from M1
    rate_unw = (
        ref._world_ang_vel_50hz(sh_untw, t, fin=sh_untw_ok)
        - ref._world_ang_vel_50hz(th_clean, t, fin=th_fin)
    )
    cosine, axis, angular, plane = motion(
        t,
        dt,
        hip_clean,
        th_clean,
        sh_untw,
        rate_unw,
        valid_clean,
        non_seated,
        interval_ok,
        cos_power=p_cos,
    )
    diag2 = strength(angular, plane)
    obs2 = float(diag2["obs_dyn"])
    if (not np.isfinite(obs2)) or obs2 < 1e-3:
        diag["iters"] = iters1
        diag["step_deg"] = step_deg1
        diag["pass1_stand_lock_deg"] = float(math.degrees(alpha))
        diag["untwist_refit"] = True
        return M1, diag

    av = angular > 0.0
    ap = plane > 0.0
    wt = angular[av]
    wp = plane[ap]
    u = [np.einsum("nji,nj->ni", R[av], axis[av]) for R in (th_clean, sh_untw)]
    relative = th_clean[ap].transpose(0, 2, 1) @ sh_untw[ap]
    cp = cosine[av]

    ws = st * (obs2 / st_sum) if st_sum > 0.25 else np.zeros_like(st)
    ok = ws > 0.0
    has_stand = bool(np.any(ok))
    gravity = [-R[ok, 1, :] for R in (th_clean, sh_untw)] if has_stand else None
    prior2 = (1.0 + (0.25 / obs2) ** 2) / (sig * sig)

    M2, iters2, step_deg2 = _solve_1dof_gn(
        M1,
        prior2,
        relative,
        wp,
        max_iters=14,
        u=u,
        wt=wt,
        cp=cp,
        gravity=gravity,
        ws_ok=ws[ok] if has_stand else None,
        active_indices=None,
        plane_only_thigh=False,
    )

    diag["iters"] = iters2
    diag["step_deg"] = step_deg2
    diag["pass1_stand_lock_deg"] = float(math.degrees(alpha))
    diag["untwist_refit"] = True
    return M2, diag

