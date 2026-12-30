"""Static 6-DOF Pass 2A leg mounting adapter and matching R11/R12 dynamic scores.

Uses exact Ry-invariant P8 physics (Obs A1 hinge twist, Obs A2 screw-home-canceling
differential roll, Obs B 3D flexion plane with back-hemisphere guard, Obs C bilateral
calm straight-stance gravity) via shared leg_evidence.py on
W_raw_i(t) = Ry(phi_i - dpsi_i(t)) @ (R_raw_i(t) @ R_stand_i^T), with a single static
wear segment and exact Ry(alpha) @ exp([dx, 0, dz]) decomposition.

Pure ASCII. Right-handed Y-up RUB (+X right, +Y up, -Z forward; Ry(+theta) = CCW = +LEFT).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_IK_ROOT = next(
    (p for p in (_THIS_DIR, *_THIS_DIR.parents) if (p / "tools" / "offline_leg_mount_3d.py").is_file()),
    _THIS_DIR.parent,
)
_TOOLS_DIR = _IK_ROOT / "tools"
if not (_TOOLS_DIR / "offline_leg_mount_3d.py").is_file():
    raise FileNotFoundError(f"Could not locate tools/offline_leg_mount_3d.py above {_THIS_DIR}")
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from offline_leg_mount_3d import (  # noqa: E402
    CAUCHY_DROLL_RAD,
    CAUCHY_PLANE_RAD,
    CAUCHY_TW_RAD,
    SIGMA_DROLL_RAD,
    SIGMA_PLANE_SH_RAD,
    SIGMA_PLANE_TH_RAD,
    SIGMA_TW_RAD,
    TAU_EFF_S,
    _smoothstep,
    _world_ang_vel_50hz,
)

import leg_evidence as _le  # noqa: E402

P8_TAU_EFF_S = float(TAU_EFF_S)
_CAUCHY_C = 2.5
_CAUCHY_C2 = _CAUCHY_C * _CAUCHY_C


def _rot_y(psi: float) -> np.ndarray:
    c = math.cos(psi)
    s = math.sin(psi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_y_batch(psi: np.ndarray | float, M: np.ndarray) -> np.ndarray:
    c = np.cos(psi)
    s = np.sin(psi)
    out = np.empty_like(M)
    if np.ndim(psi) == 0:
        out[:, 0, :] = c * M[:, 0, :] + s * M[:, 2, :]
        out[:, 1, :] = M[:, 1, :]
        out[:, 2, :] = -s * M[:, 0, :] + c * M[:, 2, :]
    else:
        c = c[:, None]
        s = s[:, None]
        out[:, 0, :] = c * M[:, 0, :] + s * M[:, 2, :]
        out[:, 1, :] = M[:, 1, :]
        out[:, 2, :] = -s * M[:, 0, :] + c * M[:, 2, :]
    return out


def _so3_exp_dxz(dx: float, dz: float) -> np.ndarray:
    th = math.hypot(dx, dz)
    if th < 1e-10:
        return np.array(
            [[1.0, -dz, 0.0], [dz, 1.0, -dx], [0.0, dx, 1.0]],
            dtype=np.float64,
        )
    kx = dx / th
    kz = dz / th
    c = math.cos(th)
    s = math.sin(th)
    om = 1.0 - c
    return np.array(
        [
            [c + om * kx * kx, -s * kz, om * kx * kz],
            [s * kz, c, -s * kx],
            [om * kx * kz, s * kx, c + om * kz * kz],
        ],
        dtype=np.float64,
    )


def _project_so3(M: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(M)
    R = u @ vt
    if float(np.linalg.det(R)) < 0.0:
        u[:, -1] *= -1.0
        R = u @ vt
    return R


def decompose_ry_exp_dxz(M: np.ndarray) -> tuple[float, float, float]:
    """Exact decomposition M = Ry(alpha) @ exp([dx, 0, dz]) in SO(3).

    Row 1 of M depends strictly on exp([dx, 0, dz]) because Ry(alpha)^T @ e_y == e_y:
      M[1, :] = [sin(th) * kz, cos(th), -sin(th) * kx],  th = hypot(dx, dz).
    """
    R = _project_so3(np.asarray(M, dtype=np.float64))
    m10 = float(R[1, 0])
    m11 = float(np.clip(R[1, 1], -1.0, 1.0))
    m12 = float(R[1, 2])
    s_th = math.hypot(m10, m12)
    th = math.atan2(s_th, m11)
    if th < 1e-10:
        dx = -m12
        dz = m10
    else:
        scale = th / max(s_th, 1e-15)
        dx = -m12 * scale
        dz = m10 * scale
    R_tilt = _so3_exp_dxz(dx, dz)
    R_yaw = R @ R_tilt.T
    alpha = math.atan2(float(R_yaw[0, 2] - R_yaw[2, 0]), float(R_yaw[0, 0] + R_yaw[2, 2]))
    return float(alpha), float(dx), float(dz)


def clip_refit_alpha(M: np.ndarray, dx_c: float, dz_c: float) -> float:
    """Re-align Ry(alpha) against clipped (dx_c, dz_c) via exact closed-form atan2."""
    R = _project_so3(np.asarray(M, dtype=np.float64))
    R_tilt = _so3_exp_dxz(float(dx_c), float(dz_c))
    R_yaw = R @ R_tilt.T
    return float(math.atan2(float(R_yaw[0, 2] - R_yaw[2, 0]), float(R_yaw[0, 0] + R_yaw[2, 2])))


def _rot_y_vec_batch(ang: np.ndarray, v: np.ndarray) -> np.ndarray:
    c = np.cos(ang)
    s = np.sin(ang)
    out = np.empty_like(v)
    out[:, 0] = c * v[:, 0] + s * v[:, 2]
    out[:, 1] = v[:, 1]
    out[:, 2] = -s * v[:, 0] + c * v[:, 2]
    return out


def _get_or_build_p8_cache(
    ctx: dict[str, Any],
    *,
    store_in_ctx: bool = True,
) -> dict[str, Any] | None:
    """Return cached 50 Hz P8 inputs, building cleanly if absent."""
    p8_in = ctx.get("p8_inputs")
    if p8_in is None:
        return None
    t_full = np.asarray(ctx["t_grid_s"], dtype=np.float64)
    n = t_full.size
    if n < 10:
        return None

    cache = ctx.get("_p8_cache")
    if cache is not None:
        return cache

    dt_s = float(ctx["dt_s"])
    fs_hz = 1.0 / max(dt_s, 1e-6)
    stride = max(1, int(round(fs_hz / 50.0)))
    idx50 = np.unique(np.r_[np.arange(0, n, stride), n - 1])
    t50 = t_full[idx50]
    dt_full = np.empty(n, dtype=np.float64)
    if n >= 2:
        dt_full[:-1] = np.diff(t_full)
        dt_full[-1] = float(np.median(dt_full[:-1]))
    else:
        dt_full[0] = dt_s
    dt50 = np.add.reduceat(np.clip(dt_full, 0.0, 0.25), idx50)
    dt50 = np.where(np.isfinite(dt50) & (dt50 > 0.0), dt50, 0.0)

    R_stand = ctx["R_stand"]
    R_g_full = p8_in["R_g_full"]
    obs_ok_full = p8_in["obs_ok_full"]
    seg_ok_full = p8_in["seg_ok_full"]
    non_seated_50 = np.clip(np.asarray(p8_in["non_seated_full"], dtype=np.float64)[idx50], 0.0, 1.0)

    Rt_50_map: dict[str, np.ndarray] = {}
    clean_full: dict[str, np.ndarray] = {}
    clean_50_ns: dict[str, np.ndarray] = {}
    for s in ("HIP", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH"):
        if s not in ctx["slot_idx"] or s not in R_g_full:
            continue
        R_s = np.asarray(R_g_full[s], dtype=np.float64)
        Rt_50_map[s] = np.einsum("tij,kj->tik", R_s[idx50], R_stand[s])
        cl_f = np.asarray(obs_ok_full[s], dtype=bool) & np.asarray(seg_ok_full[s], dtype=bool)
        cl_f = cl_f & np.all(np.isfinite(R_s), axis=(1, 2))
        clean_full[s] = cl_f
        clean_50_ns[s] = cl_f[idx50] & (non_seated_50 > _le.NON_SEATED_MIN)

    dt_full_diff = np.diff(t_full)
    dt_full_ok = (dt_full_diff > 0.0) & (dt_full_diff < 0.15)
    dt50_diff = np.diff(t50)
    dt50_ok = (dt50_diff > 0.0) & (dt50_diff < 0.15)
    interval_ok_map: dict[str, np.ndarray] = {}
    if "HIP" in clean_full:
        for side_key, th, sh in (("left", "L_TH", "L_SH"), ("right", "R_TH", "R_SH")):
            if th in clean_full and sh in clean_full:
                # Knee derivative depends on the two leg sensors only
                clean_pair = clean_full[th] & clean_full[sh]
                step_ok = clean_pair[:-1] & clean_pair[1:] & dt_full_ok
                iv_ok = np.logical_and.reduceat(np.r_[step_ok, False], idx50)[:-1]
                interval_ok_map[side_key] = iv_ok & dt50_ok

    cache = {
        "idx50": idx50,
        "t50": t50,
        "dt50": dt50,
        "non_seated_50": non_seated_50,
        "Rt_50": Rt_50_map,
        "clean_full": clean_full,
        "clean_50_ns": clean_50_ns,
        "zeros_50": np.zeros(t50.size, dtype=np.float64),
        "interval_ok": interval_ok_map,
    }
    if store_in_ctx:
        ctx["_p8_cache"] = cache
    return cache


def _right_tangent_jac_for_r_right(dx: float, dz: float) -> np.ndarray:
    """Exact 3x3 Jacobian d(delta_M)/d(alpha, dx, dz) for M = Ry(alpha) @ exp([dx, 0, dz])."""
    R_tilt = _so3_exp_dxz(dx, dz)
    col_alpha = R_tilt.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    th = math.hypot(dx, dz)
    V = np.array([[0.0, -dz, 0.0], [dz, 0.0, -dx], [0.0, dx, 0.0]], dtype=np.float64)
    if th < 1e-8:
        Jr = np.eye(3, dtype=np.float64) - 0.5 * V
    else:
        c1 = (1.0 - math.cos(th)) / (th * th)
        c2 = (th - math.sin(th)) / (th * th * th)
        Jr = np.eye(3, dtype=np.float64) - c1 * V + c2 * (V @ V)
    return np.column_stack([col_alpha, Jr[:, 0], Jr[:, 2]])


def build_p8_fast_scan_cache(ctx: dict[str, Any]) -> dict[str, Any] | None:
    """Precompute r_right-independent 50 Hz quantities ONCE per R11 scan without mutating ctx."""
    cache = _get_or_build_p8_cache(ctx, store_in_ctx=False)
    if cache is None:
        return None
    t50 = cache["t50"]
    Rt_50 = cache["Rt_50"]
    w_rt_50: dict[str, np.ndarray] = {}
    fin_rt_50: dict[str, np.ndarray] = {}
    eye3 = np.eye(3, dtype=np.float64)
    for s, Rt in Rt_50.items():
        fin = np.all(np.isfinite(Rt), axis=(1, 2))
        fin_rt_50[s] = fin
        Rt_clean = np.where(fin[:, None, None], Rt, eye3)
        w_rt_50[s] = _world_ang_vel_50hz(Rt_clean, t50, fin=fin)
    return {
        "p8_cache": cache,
        "w_rt_50": w_rt_50,
        "fin_rt_50": fin_rt_50,
    }


def _eval_drift_on_t(
    ctx: dict[str, Any],
    i_slot: int,
    x: np.ndarray,
    t_eval: np.ndarray,
) -> np.ndarray:
    n_fk = int(ctx["n_free_k"])
    if n_fk == 0 or t_eval.size == 0:
        return np.zeros(t_eval.size, dtype=np.float64)
    im = ctx["idx_map"]
    base = im["drift_start"] + i_slot * n_fk
    eff_dm = ctx["eff_drift_mode"]
    if eff_dm == "linear" and n_fk == 1:
        rate = float(x[base])
        return rate * (t_eval - float(ctx["t0_s"]))
    knot_t = np.asarray(ctx["knot_t"], dtype=np.float64)
    full_c = np.zeros(knot_t.size, dtype=np.float64)
    full_c[ctx["free_cols"]] = x[base:base + n_fk]
    if eff_dm == "spline_t0":
        full_c = full_c - float(ctx["b_ref_drift"] @ x[base:base + n_fk])
    return np.interp(t_eval, knot_t, full_c)


def eval_p8_dynamic_pair(
    ctx: dict[str, Any],
    x: np.ndarray,
    side_key: str,
    *,
    fast_cache: dict[str, Any] | None = None,
    compute_hessian: bool = False,
) -> dict[str, Any]:
    """Evaluate exact P8 dynamic residuals (Obs A1, A2, B), Cauchy deviance, and optional 6x6/embedded FIM.

    Enforces identical guards to static_fit via shared leg_evidence.motion and
    Rc_p[:, 2, 1] < leg_evidence.BACK_HEMISPHERE_MAX_R21 on Obs B flexion-plane residuals.
    """
    th, sh = ("L_TH", "L_SH") if side_key == "left" else ("R_TH", "R_SH")
    if fast_cache is not None:
        cache = fast_cache["p8_cache"]
        w_rt_50 = fast_cache["w_rt_50"]
        fin_rt_50 = fast_cache["fin_rt_50"]
    else:
        cache = _get_or_build_p8_cache(ctx, store_in_ctx=False)
        w_rt_50 = None
        fin_rt_50 = None
    if cache is None:
        return {"available": False}

    t50 = cache["t50"]
    dt50 = cache["dt50"]
    non_seated_50 = cache["non_seated_50"]
    Rt_50 = cache["Rt_50"]
    iv_ok_map = cache["interval_ok"]
    if not all(s in Rt_50 for s in ("HIP", th, sh)):
        return {"available": False}
    if side_key not in iv_ok_map:
        return {"available": False}

    im = ctx["idx_map"]
    si = ctx["slot_idx"]
    psi0 = float(x[im["psi0"]])
    N = len(t50)

    R_w: dict[str, np.ndarray] = {}
    raw_leg: dict[str, np.ndarray] = {}
    w_W: dict[str, np.ndarray] = {}
    val: dict[str, np.ndarray] = {}
    eye3 = np.eye(3, dtype=np.float64)
    for s in ("HIP", th, sh):
        i_s = int(si[s])
        phi_s = float(x[im["phi_start"] + i_s])
        dy_s = float(x[im["dy_start"] + i_s])
        dx_s = float(x[im["dxz_start"] + 2 * i_s])
        dz_s = float(x[im["dxz_start"] + 2 * i_s + 1])
        r_right_s = _rot_y(psi0 + dy_s - phi_s) @ _so3_exp_dxz(dx_s, dz_s)
        dpsi_50 = _eval_drift_on_t(ctx, i_s, x, t50)
        ang = phi_s - dpsi_50
        f_rt = fin_rt_50[s] if fin_rt_50 is not None else np.all(np.isfinite(Rt_50[s]), axis=(1, 2))
        f_ang = np.isfinite(ang)
        f_s = f_rt & f_ang
        ang_safe = np.where(f_ang, ang, 0.0)
        Rt_clean = np.where(f_rt[:, None, None], Rt_50[s], eye3)
        Rs = _rot_y_batch(ang_safe, np.einsum("tij,jk->tik", Rt_clean, r_right_s))
        f_s = f_s & np.all(np.isfinite(Rs), axis=(1, 2))
        Rs = np.where(f_s[:, None, None], Rs, eye3)
        R_w[s] = Rs
        val[s] = cache["clean_50_ns"][s] & f_s
        if s in (th, sh):
            # Weight evidence strictly in the upright-entered pre-mount frame
            raw_leg[s] = np.where(f_s[:, None, None], _rot_y_batch(ang_safe, Rt_clean), eye3)
            if w_rt_50 is not None:
                w_in = np.where(np.all(np.isfinite(w_rt_50[s]), axis=1)[:, None], w_rt_50[s], 0.0)
                ws = _rot_y_vec_batch(ang_safe, w_in)
                if float(np.max(np.abs(dpsi_50))) > 1e-12 and N >= 3:
                    dt_c = t50[2:] - t50[:-2]
                    ok_c = (dt_c > 1e-4) & (dt_c < 0.30)
                    dd = np.zeros(N, dtype=np.float64)
                    dd[1:-1] = np.where(
                        ok_c,
                        (dpsi_50[2:] - dpsi_50[:-2]) / np.where(ok_c, dt_c, 1.0),
                        0.0,
                    )
                    ws[:, 1] -= dd
                w_W[s] = ws
            else:
                w_W[s] = _world_ang_vel_50hz(Rs, t50, fin=f_s)

    R_th, R_sh = R_w[th], R_w[sh]
    valid_pair = val["HIP"] & val[th] & val[sh]
    cos_phi, u_w_W, w_vel, w_plane = _le.motion(
        t50,
        dt50,
        R_w["HIP"],
        raw_leg[th],
        raw_leg[sh],
        w_W[sh] - w_W[th],
        valid_pair,
        non_seated_50,
        iv_ok_map[side_key],
    )
    info = _le.strength(w_vel, w_plane)
    obs_dyn = float(info["obs_dyn"])
    vel_eff_total = float(info["vel_eff"])
    plane_eff_total = float(info["plane_eff"])

    inv_s_tw2 = 1.0 / (SIGMA_TW_RAD ** 2)
    inv_s_dr2 = 1.0 / (SIGMA_DROLL_RAD ** 2)
    inv_s_pth2 = 1.0 / (SIGMA_PLANE_TH_RAD ** 2)
    inv_s_psh2 = 1.0 / (SIGMA_PLANE_SH_RAD ** 2)

    H_dyn = np.zeros((6, 6), dtype=np.float64) if compute_hessian else None
    dev_r11_c25 = 0.0
    rss_r11 = 0.0
    eff_n = 0.0

    iv = np.flatnonzero(w_vel > 0.0)
    if iv.size > 0:
        wv = w_vel[iv]
        ut_v = np.einsum("nji,nj->ni", R_th[iv], u_w_W[iv])
        us_v = np.einsum("nji,nj->ni", R_sh[iv], u_w_W[iv])
        cphi = cos_phi[iv]

        ut_xz = np.hypot(ut_v[:, 0], ut_v[:, 2])
        r_tw_t = ut_xz * np.arctan2(ut_v[:, 2], ut_v[:, 0])
        z_t = wv * (r_tw_t / SIGMA_TW_RAD) ** 2
        dev_r11_c25 += float(0.5 * _CAUCHY_C2 * np.sum(np.log1p(z_t / _CAUCHY_C2)))
        rss_r11 += float(np.sum(z_t))

        us_xz = np.hypot(us_v[:, 0], us_v[:, 2])
        r_tw_s = us_xz * np.arctan2(us_v[:, 2], us_v[:, 0])
        z_s = wv * (r_tw_s / SIGMA_TW_RAD) ** 2
        dev_r11_c25 += float(0.5 * _CAUCHY_C2 * np.sum(np.log1p(z_s / _CAUCHY_C2)))
        rss_r11 += float(np.sum(z_s))

        r_dr = ut_v[:, 1] - cphi * us_v[:, 1]
        z_dr = wv * (r_dr / SIGMA_DROLL_RAD) ** 2
        dev_r11_c25 += float(0.5 * _CAUCHY_C2 * np.sum(np.log1p(z_dr / _CAUCHY_C2)))
        rss_r11 += float(np.sum(z_dr))
        eff_n += 3.0 * float(np.sum(wv))

        if compute_hessian and H_dyn is not None:
            rw = wv * inv_s_tw2 / (1.0 + (r_tw_t / CAUCHY_TW_RAD) ** 2)
            H_dyn[1, 1] += float(np.sum(rw * ut_xz * ut_xz))

            rw = wv * inv_s_tw2 / (1.0 + (r_tw_s / CAUCHY_TW_RAD) ** 2)
            H_dyn[4, 4] += float(np.sum(rw * us_xz * us_xz))

            rw = wv * inv_s_dr2 / (1.0 + (r_dr / CAUCHY_DROLL_RAD) ** 2)
            j_dr = 0.5 * (ut_v[:, 0] + cphi * us_v[:, 0])
            w_j2 = float(np.sum(rw * j_dr * j_dr))
            H_dyn[2, 2] += w_j2
            H_dyn[5, 5] += w_j2
            H_dyn[2, 5] -= w_j2
            H_dyn[5, 2] -= w_j2

    ip = np.flatnonzero(w_plane > 0.0)
    if ip.size > 0:
        Rc_p = np.einsum("nji,njk->nik", R_th[ip], R_sh[ip])
        wp = w_plane[ip]
        # Guard 3: Back-hemisphere guard identical to static_fit
        hem = Rc_p[:, 2, 1] < _le.BACK_HEMISPHERE_MAX_R21
        if np.any(hem):
            Rc_h = Rc_p[hem]
            wp_h = wp[hem]

            r_bt = Rc_h[:, 0, 1]
            z_bt = wp_h * (r_bt / SIGMA_PLANE_TH_RAD) ** 2
            dev_r11_c25 += float(0.5 * _CAUCHY_C2 * np.sum(np.log1p(z_bt / _CAUCHY_C2)))
            rss_r11 += float(np.sum(z_bt))

            r_bs = Rc_h[:, 1, 0]
            z_bs = wp_h * (r_bs / SIGMA_PLANE_SH_RAD) ** 2
            dev_r11_c25 += float(0.5 * _CAUCHY_C2 * np.sum(np.log1p(z_bs / _CAUCHY_C2)))
            rss_r11 += float(np.sum(z_bs))
            eff_n += 2.0 * float(np.sum(wp_h))

            if compute_hessian and H_dyn is not None:
                a = Rc_h[:, :, 1]
                b = Rc_h[:, 0, :]
                rw = wp_h * inv_s_pth2 / (1.0 + (r_bt / CAUCHY_PLANE_RAD) ** 2)
                j_dr = 0.5 * (a[:, 1] - (-b[:, 0]))
                J = np.zeros((wp_h.size, 6), dtype=np.float64)
                J[:, 1] = -a[:, 2]
                J[:, 2] = j_dr
                J[:, 5] = -j_dr
                H_dyn += (J * rw[:, None]).T @ J

                c = Rc_h[:, :, 0]
                q = Rc_h[:, 1, :]
                rw = wp_h * inv_s_psh2 / (1.0 + (r_bs / CAUCHY_PLANE_RAD) ** 2)
                j_dr = 0.5 * ((-c[:, 0]) - q[:, 1])
                J = np.zeros((wp_h.size, 6), dtype=np.float64)
                J[:, 2] = j_dr
                J[:, 4] = -q[:, 2]
                J[:, 5] = -j_dr
                H_dyn += (J * rw[:, None]).T @ J

    out: dict[str, Any] = {
        "available": True,
        "side": side_key,
        "th": th,
        "sh": sh,
        "obs_dyn": obs_dyn,
        "vel_eff": vel_eff_total,
        "plane_eff": plane_eff_total,
        "dev_r11_c25": dev_r11_c25,
        "rss_r11": rss_r11,
        "eff_n": eff_n,
    }
    if compute_hessian and H_dyn is not None:
        H_dyn = 0.5 * (H_dyn + H_dyn.T)
        n_p = int(ctx["n_params"])
        H_emb = np.zeros((n_p, n_p), dtype=np.float64)
        if obs_dyn > 1e-6:
            J6 = np.zeros((6, n_p), dtype=np.float64)
            psi_idx = int(im["psi0"])
            for row_off, sl in ((0, th), (3, sh)):
                i_s = int(si[sl])
                dx_s = float(x[im["dxz_start"] + 2 * i_s])
                dz_s = float(x[im["dxz_start"] + 2 * i_s + 1])
                J3 = _right_tangent_jac_for_r_right(dx_s, dz_s)
                J6[row_off:row_off + 3, psi_idx] += J3[:, 0]
                J6[row_off:row_off + 3, im["dy_start"] + i_s] += J3[:, 0]
                J6[row_off:row_off + 3, im["phi_start"] + i_s] -= J3[:, 0]
                J6[row_off:row_off + 3, im["dxz_start"] + 2 * i_s] += J3[:, 1]
                J6[row_off:row_off + 3, im["dxz_start"] + 2 * i_s + 1] += J3[:, 2]
            H_emb = J6.T @ H_dyn @ J6
            H_emb = 0.5 * (H_emb + H_emb.T)
        out["H_dyn"] = H_dyn
        out["H_emb"] = H_emb
    return out


def solve_leg_mounts_p8(
    ctx: dict[str, Any],
    x: np.ndarray,
    *,
    torso_r_right: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Solve one constant 3D mounting pair per leg independently via leg_evidence.static_fit.

    torso_r_right may hold right-multiplied torso mounts (HIP/CHEST) and optional leg
    pre-rotations (e.g. Ry(psi0 - phi_s)) so legs enter the local P8 basin upright facing psi0.

    Returns {
        "slots": {slot: {"alpha_rad": float, "dx_rad": float, "dz_rad": float, "M": (3,3)}},
        "diag": {"left": ..., "right": ..., "n_50hz": int, "stand_s_bi": float},
    }.
    """
    if ctx.get("p8_inputs") is None:
        return {"slots": {}, "diag": {"skipped": "no_p8_inputs"}}

    t_full = np.asarray(ctx["t_grid_s"], dtype=np.float64)
    if t_full.size < 10:
        return {"slots": {}, "diag": {"skipped": "too_short"}}

    cache = _get_or_build_p8_cache(ctx, store_in_ctx=True)
    if cache is None:
        return {"slots": {}, "diag": {"skipped": "no_cache"}}

    t50 = cache["t50"]
    dt50 = cache["dt50"]
    non_seated_50 = cache["non_seated_50"]
    Rt_50_map = cache["Rt_50"]
    clean_50_ns = cache["clean_50_ns"]
    zeros_50 = cache["zeros_50"]
    interval_ok_map = cache["interval_ok"]

    im = ctx["idx_map"]

    W_50: dict[str, np.ndarray] = {}
    valid_50: dict[str, np.ndarray] = {}
    fin_50: dict[str, np.ndarray] = {}

    eye3 = np.eye(3, dtype=np.float64)
    dt50_raw = np.asarray(dt50, dtype=np.float64)
    dt50_fin = np.isfinite(dt50_raw)
    dt50_safe = np.clip(np.where(dt50_fin, dt50_raw, 0.0), 0.0, 0.10)

    for s in ("HIP", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH"):
        if s not in Rt_50_map:
            continue
        i_s = int(ctx["slot_idx"][s])
        phi_s = float(x[im["phi_start"] + i_s])
        dpsi_50 = _eval_drift_on_t(ctx, i_s, x, t50)
        ang = phi_s - dpsi_50
        f_rt = np.all(np.isfinite(Rt_50_map[s]), axis=(1, 2))
        f_ang = np.isfinite(ang)
        Rt_clean = np.where(f_rt[:, None, None], Rt_50_map[s], eye3)
        W_s = _rot_y_batch(np.where(f_ang, ang, 0.0), Rt_clean)
        if torso_r_right is not None and s in torso_r_right:
            W_s = np.einsum("tij,jk->tik", W_s, torso_r_right[s])
        f50 = f_rt & f_ang & np.all(np.isfinite(W_s), axis=(1, 2))
        W_50[s] = np.where(f50[:, None, None], W_s, eye3)
        fin_50[s] = f50
        valid_50[s] = clean_50_ns[s] & f50

    if "HIP" not in W_50:
        return {"slots": {}, "diag": {"skipped": "missing_torso"}}

    # Bilateral calm upright standing gate (rejects single-leg contrapposto stance)
    bilateral_stand_gate: np.ndarray | None = None
    stand_s_bi = 0.0
    if all(s in W_50 for s in ("HIP", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH")):
        val4 = (
            valid_50["HIP"]
            & valid_50["CHEST"]
            & valid_50["L_TH"]
            & valid_50["R_TH"]
            & valid_50["L_SH"]
            & valid_50["R_SH"]
            & dt50_fin
        )
        ry_min = np.minimum.reduce([
            np.where(fin_50[s], W_50[s][:, 1, 1], 0.0)
            for s in ("HIP", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH")
        ])
        q_bi_up = _smoothstep((ry_min - 0.955) / 0.030)
        spd4 = np.maximum.reduce([
            np.linalg.norm(_world_ang_vel_50hz(W_50[s], t50, fin=fin_50[s]), axis=1)
            for s in ("L_TH", "R_TH", "L_SH", "R_SH")
        ])
        q_bi_w = 1.0 - _smoothstep((np.degrees(spd4) - 10.0) / 8.0)
        cos_l = np.where(
            fin_50["L_TH"] & fin_50["L_SH"],
            np.clip(np.einsum("ni,ni->n", W_50["L_TH"][:, :, 1], W_50["L_SH"][:, :, 1]), -1.0, 1.0),
            1.0,
        )
        cos_r = np.where(
            fin_50["R_TH"] & fin_50["R_SH"],
            np.clip(np.einsum("ni,ni->n", W_50["R_TH"][:, :, 1], W_50["R_SH"][:, :, 1]), -1.0, 1.0),
            1.0,
        )
        phi_l_deg = np.degrees(np.arccos(cos_l))
        phi_r_deg = np.degrees(np.arccos(cos_r))
        q_bi_phi = (1.0 - _smoothstep((phi_l_deg - 10.0) / 3.0)) * (1.0 - _smoothstep((phi_r_deg - 10.0) / 3.0))
        bilateral_stand_gate = val4.astype(np.float64) * q_bi_up * q_bi_w * q_bi_phi
        stand_s_bi = float(np.sum(bilateral_stand_gate * dt50_safe))

    # Precompute opposite-leg flexion cosine for read-only bend-vs-walk diagnostic
    cos_by_side: dict[str, np.ndarray] = {}
    val_by_side: dict[str, np.ndarray] = {}
    for side_key, th, sh in (("left", "L_TH", "L_SH"), ("right", "R_TH", "R_SH")):
        if th in W_50 and sh in W_50:
            vp = valid_50["HIP"] & valid_50[th] & valid_50[sh]
            val_by_side[side_key] = vp
            c = np.clip(np.einsum("ni,ni->n", W_50[th][:, :, 1], W_50[sh][:, :, 1]), -1.0, 1.0)
            cos_by_side[side_key] = np.where(vp, c, 1.0)

    slots_out: dict[str, dict[str, Any]] = {}
    diag_out: dict[str, Any] = {"n_50hz": int(t50.size), "stand_s_bi": stand_s_bi}

    for side_key, opp_key, th, sh in (("left", "right", "L_TH", "L_SH"), ("right", "left", "R_TH", "R_SH")):
        if not (th in W_50 and sh in W_50) or side_key not in interval_ok_map:
            continue
        good = val_by_side[side_key]
        stand = bilateral_stand_gate if bilateral_stand_gate is not None else zeros_50
        (M_th_mean, M_sh_mean), d_side = _le.static_fit(
            t50,
            dt50,
            W_50["HIP"],
            W_50[th],
            W_50[sh],
            good,
            non_seated_50,
            interval_ok_map[side_key],
            stand,
        )

        # Read-only bend-vs-walk knee-axis disagreement diagnostic (does not affect fit)
        rate = _world_ang_vel_50hz(W_50[sh], t50, fin=fin_50[sh]) - _world_ang_vel_50hz(W_50[th], t50, fin=fin_50[th])
        c_phi, ax_W, w_vel, _ = _le.motion(
            t50,
            dt50,
            W_50["HIP"],
            W_50[th],
            W_50[sh],
            rate,
            good,
            non_seated_50,
            interval_ok_map[side_key],
        )
        bw_diag = _le.bend_vs_walk_axis_diagnostic(
            W_50[th] @ M_th_mean,
            W_50[sh] @ M_sh_mean,
            ax_W,
            w_vel,
            c_phi,
            cos_by_side.get(opp_key),
            val_by_side.get(opp_key),
        )
        d_side.update(bw_diag)
        diag_out[side_key] = d_side

        for sl, M_m in ((th, M_th_mean), (sh, M_sh_mean)):
            alpha, dx, dz = decompose_ry_exp_dxz(M_m)
            slots_out[sl] = {
                "alpha_rad": alpha,
                "dx_rad": dx,
                "dz_rad": dz,
                "M": M_m,
            }

    return {"slots": slots_out, "diag": diag_out}

