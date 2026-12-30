"""Guarded horizontal-only pelvis motion estimation during double-planted head sweeps.

Estimates common horizontal (XZ) pelvis displacement over planted feet from the two
leg chains, with:
  1. Strict horizontal XZ output (y = 0.0, zero vertical squat leakage).
  2. Smooth horizontal norm soft-taper above 0.15 m into a 0.18 m hard cap.
  3. Optional HIP-IMU zero-derivative double-integral corroboration
     (corr(dT_leg, -I_hip) >= 0.50 and bounded relative error when HIP is unmasked
     and contiguous >= 0.4 s with dT_leg > 3 mm) to block coherent dual-leg faults.

Pure ASCII. Pure NumPy.
"""
from __future__ import annotations

import math
import numpy as np

_SOFT_CAP_START_M = 0.15
_HARD_CAP_M = 0.18
_SOFT_CAP_SPAN_M = _HARD_CAP_M - _SOFT_CAP_START_M
_HIP_CORR_MIN_RUN_S = 0.40
_HIP_CORR_MAX_HALF_S = 0.75
_HIP_CORR_MIN_DT_LEG_M = 0.003
_HIP_CORR_LO = 0.50
_HIP_CORR_HI = 0.70
_HIP_REL_ERR_HI = 0.65
_HIP_REL_ERR_LO = 0.45


def _hip_imu_corroboration_gate(
    disp_xz: np.ndarray,
    idx_g: np.ndarray,
    hip_acc_xz_ep: np.ndarray,
    hip_ok_ep: np.ndarray,
    dt_s: float,
) -> float:
    """Compute [0, 1] HIP-IMU double-integral corroboration gate for one episode.

    Checks Delta_T[disp_xz] + I_T[a_hip_xz] == 0 across all contiguous unmasked
    runs >= 0.40 s. Returns 1.0 when there is no qualifying contiguous run or
    dT_leg <= 3 mm, and smoothly attenuates toward 0.0 when corr < 0.50 or
    relative error > 0.65.
    """
    n = idx_g.size
    min_run = max(11, int(round(_HIP_CORR_MIN_RUN_S / max(dt_s, 1e-4))) + 1)
    if n < min_run:
        return 1.0

    valid = hip_ok_ep & np.all(np.isfinite(hip_acc_xz_ep), axis=1) & np.all(np.isfinite(disp_xz), axis=1)
    if int(np.sum(valid)) < min_run:
        return 1.0

    # Split into strictly contiguous (diff(idx_g) == 1) valid runs
    d_x_list: list[np.ndarray] = []
    d_z_list: list[np.ndarray] = []
    i_x_list: list[np.ndarray] = []
    i_z_list: list[np.ndarray] = []

    half_min = max(5, int(round(0.5 * _HIP_CORR_MIN_RUN_S / max(dt_s, 1e-4))))
    half_max = max(half_min, int(round(_HIP_CORR_MAX_HALF_S / max(dt_s, 1e-4))))

    start = 0
    while start < n:
        if not valid[start]:
            start += 1
            continue
        end = start + 1
        while end < n and valid[end] and (idx_g[end] == idx_g[end - 1] + 1):
            end += 1
        run_len = end - start
        if run_len >= 2 * half_min + 1:
            h_s = min(half_max, (run_len - 1) // 2)
            k_m = np.arange(-h_s, h_s + 1, dtype=np.float64)
            ker = 0.5 * (h_s - np.abs(k_m)) * (dt_s * dt_s)
            dr = disp_xz[start:end]
            ar = hip_acc_xz_ep[start:end]
            dx = dr[h_s:-h_s, 0] - 0.5 * (dr[:-2 * h_s, 0] + dr[2 * h_s:, 0])
            dz = dr[h_s:-h_s, 1] - 0.5 * (dr[:-2 * h_s, 1] + dr[2 * h_s:, 1])
            ix = np.convolve(ar[:, 0], ker, mode="valid")
            iz = np.convolve(ar[:, 1], ker, mode="valid")
            d_x_list.append(dx)
            d_z_list.append(dz)
            i_x_list.append(ix)
            i_z_list.append(iz)
        start = end

    if not d_x_list:
        return 1.0

    dx_all = np.concatenate(d_x_list)
    dz_all = np.concatenate(d_z_list)
    ix_all = np.concatenate(i_x_list)
    iz_all = np.concatenate(i_z_list)
    sig_leg = math.sqrt(float(np.mean(dx_all * dx_all + dz_all * dz_all)))
    if not math.isfinite(sig_leg) or sig_leg <= _HIP_CORR_MIN_DT_LEG_M:
        return 1.0

    sig_hip = math.sqrt(float(np.mean(ix_all * ix_all + iz_all * iz_all)))
    err = math.sqrt(float(np.mean((dx_all + ix_all) ** 2 + (dz_all + iz_all) ** 2)))
    v_leg = np.concatenate([dx_all, dz_all])
    v_hip = np.concatenate([-ix_all, -iz_all])
    denom = float(np.linalg.norm(v_leg) * np.linalg.norm(v_hip))
    corr = float(np.dot(v_leg, v_hip) / denom) if denom > 1e-12 else 0.0
    rel_err = err / max(sig_leg, sig_hip, 1e-12)

    g_corr = float(np.clip((corr - _HIP_CORR_LO) / max(_HIP_CORR_HI - _HIP_CORR_LO, 1e-9), 0.0, 1.0))
    g_err = float(np.clip((_HIP_REL_ERR_HI - rel_err) / max(_HIP_REL_ERR_HI - _HIP_REL_ERR_LO, 1e-9), 0.0, 1.0))
    return g_corr * g_err


def moving_pelvis(
    ctx,
    rotation,
    hip,
    thigh_length,
    tibia_length,
    hip_width,
    foot_shift,
    min_support,
    *,
    hip_acc_xz=None,
    hip_ok=None,
    dt_s=None,
):
    """Estimate guarded horizontal-only (XZ) relative pelvis travel per head episode.

    Reuse each leg only within one supported interval. No head positions, heading
    targets, or fixed leg-length defaults enter this prediction. Vertical component
    out[:, 1] is strictly 0.0 so deep squats never leak vertical displacement.
    """
    t_idx = ctx["idx_H"]
    groups = ctx["head_ep"]
    out = np.zeros((len(groups), 3), dtype=np.float64)
    count = int(ctx["n_ep_H"])
    if count == 0 or len(groups) == 0 or len(ctx["idx_L"]) == 0:
        return out

    j = np.searchsorted(ctx["idx_L"], t_idx).clip(max=len(ctx["idx_L"]) - 1)
    w_h = np.asarray(ctx["w_H_bal"], dtype=np.float64)
    valid = (
        (groups >= 0)
        & (ctx["idx_L"][j] == t_idx)
        & np.isfinite(w_h)
        & np.all(np.isfinite(hip[:, :, 0]), axis=1)
    )
    eligible = np.ones(count + 1, dtype=bool)
    for side in ("L", "R"):
        valid &= ctx["leg_" + side + "_mask"][j]
        valid &= np.all(np.isfinite(rotation[side + "_TH"][j, :, 1]), axis=1)
        valid &= np.all(np.isfinite(rotation[side + "_SH"][j, :, 1]), axis=1)
        valid &= np.all(np.isfinite(rotation[side + "_SH"][j, :, 2]), axis=1)
    support = np.minimum(ctx["planted_L_L"], ctx["planted_R_L"])[j]
    valid &= np.isfinite(support)
    samples = np.bincount(groups[valid], minlength=count)
    total = np.bincount(groups[valid], weights=support[valid], minlength=count)
    eligible[:-1] &= (samples > 0) & (total > min_support * samples)
    eligible[-1] = False
    use = valid & eligible[groups]
    if not use.any():
        return out

    gi = groups[use]
    rows = j[use]
    weights = ctx["w_H_bal"][use]
    sw = np.bincount(gi, weights=weights, minlength=count)
    centered_xz = []
    for side, sign in (("L", 0.5), ("R", -0.5)):
        p = (
            thigh_length * rotation[side + "_TH"][rows, :, 1]
            + tibia_length * rotation[side + "_SH"][rows, :, 1]
            + foot_shift * rotation[side + "_SH"][rows, :, 2]
            + sign * hip_width * hip[use, :, 0]
        )
        p_xz = p[:, [0, 2]]
        means_xz = np.column_stack([
            np.bincount(gi, weights=weights * p_xz[:, 0], minlength=count),
            np.bincount(gi, weights=weights * p_xz[:, 1], minlength=count),
        ]) / np.maximum(sw[:, None], 1e-15)
        centered_xz.append(p_xz - means_xz[gi])

    common_xz = 0.5 * (centered_xz[0] + centered_xz[1])
    mismatch_xz = 0.5 * (centered_xz[0] - centered_xz[1])

    def _energy_xz(x_xz: np.ndarray) -> np.ndarray:
        return np.bincount(gi, weights=weights * (x_xz[:, 0] ** 2 + x_xz[:, 1] ** 2), minlength=count)

    common_energy = _energy_xz(common_xz)
    gain = np.clip(1.0 - _energy_xz(mismatch_xz) / np.maximum(common_energy, 1e-15), 0.0, 1.0)

    # A rejected horizontal pivot constraint cannot re-enter the head fit via this estimate.
    for side in ("L", "R"):
        piv_key = "pivot_" + side + "_mask"
        if piv_key in ctx:
            eligible.fill(True)
            np.logical_and.at(eligible, gi, ctx[piv_key][rows])
            common_xz[~eligible[gi]] = 0.0

    # Optional HIP-IMU zero-derivative double-integral corroboration (blocks coherent dual-leg faults)
    if hip_acc_xz is not None:
        acc_arr = np.asarray(hip_acc_xz, dtype=np.float64)
        if acc_arr.shape == (len(groups), 2):
            ok_arr = (
                np.asarray(hip_ok, dtype=bool)
                if hip_ok is not None
                else np.all(np.isfinite(acc_arr), axis=1)
            )
            dt_eff = float(dt_s) if dt_s is not None else float(ctx.get("dt_s", 0.01))
            use_idx = np.flatnonzero(use)
            for ep in range(count):
                if gain[ep] <= 1e-9:
                    continue
                m_ep = gi == ep
                if not np.any(m_ep):
                    continue
                loc_idx = use_idx[m_ep]
                g_hip = _hip_imu_corroboration_gate(
                    common_xz[m_ep],
                    t_idx[loc_idx],
                    acc_arr[loc_idx],
                    ok_arr[loc_idx],
                    dt_eff,
                )
                gain[ep] *= g_hip

    disp_xz = common_xz * gain[gi, None]

    # Smooth horizontal norm soft-taper above 0.15 m, hard cap at 0.18 m
    r_xz = np.hypot(disp_xz[:, 0], disp_xz[:, 1])
    over = r_xz > _SOFT_CAP_START_M
    if np.any(over):
        r_ov = r_xz[over]
        r_eff = _SOFT_CAP_START_M + _SOFT_CAP_SPAN_M * np.tanh((r_ov - _SOFT_CAP_START_M) / _SOFT_CAP_SPAN_M)
        scale = r_eff / np.maximum(r_ov, 1e-12)
        disp_xz[over] *= scale[:, None]

    out[use, 0] = disp_xz[:, 0]
    out[use, 1] = 0.0
    out[use, 2] = disp_xz[:, 1]
    return out
