"""Unbiased 3-part physical floor-uncertainty guard (Pillar 3).

Evaluates conditional floor sensitivity on the converged free-floor Pass-2B
problem without altering the original solved state or samples:
  Part 1: Local posterior/profile uncertainty sigma_floor_cm around raw_y_floor
          -> triggers if |raw_y_floor_cm| + 1.25 * sigma_floor_cm >= limit_cm.
  Part 2: Descent-vs-return floor spread dr_spread_cm
          (omit v_y < -0.10 m/s vs omit v_y > +0.10 m/s at drop >= 0.08)
          -> triggers if dr_spread_cm >= 5.0 cm and
             |raw_y_floor_cm| + 0.5 * dr_spread_cm >= limit_cm.
  Part 3: Leave-one-bout-out (LOO) check_floor_movements on eligible
          drop_frac >= 0.25 bouts (>= 2 eligible, capped at top-6 deepest /
          highest-weight bouts) -> triggers FLOOR_MOVEMENT_DISAGREEMENT if any
          LOO bout crosses limit_cm.

Contract:
  - If |raw_y_floor_cm| >= limit_cm: preserve FLOOR_HEIGHT_SUSPECT and
    suggested_floor_offset_m = raw_y_floor_m.
  - Else if any of Parts 1/2/3 triggers: set floor_height_warning = True,
    tag FLOOR_MOVEMENT_DISAGREEMENT (if Part 3) or FLOOR_UNCERTAIN (Parts 1/2),
    and set suggested_floor_offset_m = None.

Pure ASCII.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

_SIGMA_FLOOR_MULT = 1.25
_DR_SPREAD_MIN_CM = 5.0
_DR_DROP_MIN = 0.08
_DR_VY_THRESH_MPS = 0.10
_DR_SUPP_MIN = 0.15
_MAX_LOO_BOUTS = 6
_CAUCHY_F_SCALE = 2.5


def _select_top_loo_bouts(
    all_cands: list[int],
    observed: np.ndarray,
    group_l: np.ndarray,
    drop: np.ndarray,
    w_l: np.ndarray,
    max_bouts: int = _MAX_LOO_BOUTS,
) -> list[int]:
    """Cap LOO candidates to top-K deepest / highest-weight bouts deterministically."""
    if len(all_cands) <= max_bouts:
        return sorted(int(b) for b in all_cands)

    def _score(b_id: int) -> tuple[float, float, int]:
        mb = observed & (group_l == b_id)
        max_d = float(np.max(drop[mb])) if np.any(mb) else 0.0
        sum_w = float(np.sum(w_l[mb])) if np.any(mb) else 0.0
        return (max_d, sum_w, -int(b_id))

    top_b = sorted((int(b) for b in all_cands), key=_score, reverse=True)[:max_bouts]
    return sorted(top_b)


def _compute_local_sigma_floor_cm(
    cc: dict[str, Any],
    x_free: np.ndarray,
    ifl: int,
) -> float:
    """Compute local IRLS posterior 1-sigma uncertainty (cm) on y_floor at x_free."""
    from r8_body_legs_solve import (
        _eval_residuals_core,
        _irls_weights_and_cost,
        _update_frozen_weights,
    )

    lb = np.asarray(cc["lb"], dtype=np.float64)
    ub = np.asarray(cc["ub"], dtype=np.float64)
    free_cols = np.where((ub - lb) > 1e-12)[0]
    if free_cols.size == 0 or ifl not in free_cols:
        return 0.0

    _update_frozen_weights(cc, x_free)
    r0, det0 = _eval_residuals_core(cc, x_free, return_details=True)
    if r0.size == 0:
        return 0.0

    J = np.zeros((r0.size, free_cols.size), dtype=np.float64)
    eps = 1e-6
    for ji, col in enumerate(free_cols):
        c_i = int(col)
        xp = x_free.copy()
        xm = x_free.copy()
        xp[c_i] = min(float(ub[c_i]), float(x_free[c_i]) + eps)
        xm[c_i] = max(float(lb[c_i]), float(x_free[c_i]) - eps)
        step = float(xp[c_i] - xm[c_i])
        if step <= 1e-12:
            continue
        rp = _eval_residuals_core(cc, xp, return_details=False)
        rm = _eval_residuals_core(cc, xm, return_details=False)
        J[:, ji] = (rp - rm) / step

    w_irls, _ = _irls_weights_and_cost(
        r0,
        "cauchy",
        _CAUCHY_F_SCALE,
        slices=det0["slices"],
        iso_cauchy_svf=bool(cc.get("iso_cauchy_svf", True)),
        ctx=cc,
    )
    H_all = J.T @ (J * w_irls[:, None])
    H_sym = 0.5 * (H_all + H_all.T)
    d = np.sqrt(np.maximum(np.diag(H_sym), 1e-18))
    inv_d = 1.0 / d
    H_pre = (H_sym * inv_d[:, None]) * inv_d[None, :]
    H_pre = 0.5 * (H_pre + H_pre.T)
    vals, vecs = np.linalg.eigh(H_pre)
    tol = max(1e-8, 1e-10 * float(np.max(np.abs(vals)))) if vals.size > 0 else 1e-8
    inv_vals = np.where(vals > tol, 1.0 / np.maximum(vals, tol), 0.0)
    fl_li = int(np.where(free_cols == ifl)[0][0])
    e_fl = vecs[fl_li, :]
    var_fl = float(np.sum((e_fl * e_fl) * inv_vals)) * float(inv_d[fl_li] * inv_d[fl_li])
    if not np.isfinite(var_fl) or var_fl < 0.0:
        return 0.0
    return float(math.sqrt(var_fl) * 100.0)


def check_floor_movements(
    pipe: dict[str, Any],
    result: dict[str, Any],
    rejection: dict[str, Any] | None,
) -> dict[str, Any]:
    """Run the 3-part unbiased physical floor-uncertainty guard on an FTS R8 result.

    Never mutates result or ctx in place. Preserves FLOOR_HEIGHT_SUSPECT and its
    suggested_floor_offset_m when |raw_y_floor| >= limit; only challenges a
    prospective FLOOR_OK latch.
    """
    if result.get("lock_cal_bones") or result.get("mode") != "fts":
        return result
    state_meta = result.get("state_meta") or {}
    ctx = state_meta.get("ctx")
    seed = ctx.get("floor_probe") if isinstance(ctx, dict) else None
    if seed is None:
        return result

    limit_m = float(seed["floor_warn_thresh_m"])
    limit_cm = limit_m * 100.0
    raw_y_floor_m = float(seed.get("raw_y_floor_m", result.get("raw_y_floor_m", 0.0)))
    raw_y_floor_cm = raw_y_floor_m * 100.0

    # Preserve existing non-OK floor status (e.g. FLOOR_HEIGHT_SUSPECT and its suggested_floor_offset_m)
    if result.get("floor_status") != "FLOOR_OK":
        details_skip = {
            "evaluated": False,
            "skipped_reason": str(result.get("floor_status", "non_ok")),
            "raw_y_floor_cm": round(raw_y_floor_cm, 3),
            "limit_cm": round(limit_cm, 3),
            "triggered_parts": [],
        }
        return dict(result, floor_sensitivity=details_skip)

    # Post-R10 pin_init_fl0=True case: R10 masking shifted a borderline clip from
    # < limit pre-R10 to >= limit post-R10 while floor_status remained FLOOR_OK.
    if abs(raw_y_floor_cm) >= limit_cm:
        details_promote = {
            "evaluated": False,
            "skipped_reason": "FLOOR_HEIGHT_SUSPECT_POST_R10",
            "raw_y_floor_cm": round(raw_y_floor_cm, 3),
            "limit_cm": round(limit_cm, 3),
            "floor_status": "FLOOR_HEIGHT_SUSPECT",
            "warning_reasons": ["raw_y_floor_post_r10"],
            "suggested_floor_offset_m": float(raw_y_floor_m),
            "triggered_parts": [],
        }
        checked = dict(result, floor_sensitivity=details_promote)
        checked.update(
            raw_y_floor_m=float(raw_y_floor_m),
            floor_status="FLOOR_HEIGHT_SUSPECT",
            floor_height_warning=True,
            suggested_floor_offset_m=float(raw_y_floor_m),
            floor_warning_message=(
                f"Post-R10 free-floor probe shifted to {raw_y_floor_cm:+.1f} cm "
                f"(exceeding +/-{limit_cm:.1f} cm); re-run headset floor calibration "
                "before trusting standing height."
            ),
        )
        return checked

    from r8_body_legs_solve import _solve_ctx_two_stage
    from r10_bad_segment_reject import _PROTECT_DROP_FRAC

    t0 = time.perf_counter()
    x_free = np.asarray(seed["x_free"], dtype=np.float64).copy()
    lb_free = np.asarray(seed["lb_free"], dtype=np.float64).copy()
    ub_free = np.asarray(seed["ub_free"], dtype=np.float64).copy()
    block_scales = dict(seed["block_scales"])
    coupled = bool(seed["r1_head_coupled"])
    budget = int(min(int(seed["max_nfev"]), 80))
    use_unif = bool(seed.get("use_w_S_unif", True))
    ifl = int(ctx["idx_map"]["y_floor"])

    cc = dict(
        ctx,
        lb=lb_free,
        ub=ub_free,
        block_mode="all",
        block_scales=block_scales,
        r1_head_coupled=coupled,
        eff_ch_rot_scale=False,
        w_L_bal=ctx["w_L_bal_orig"].copy(),
        sqrt_wL=ctx["sqrt_wL_orig"].copy(),
        w_H_bal=ctx["w_H_bal"].copy(),
        sqrt_wH=ctx["sqrt_wH"].copy(),
    )
    if use_unif and "w_S_unif" in ctx and "sqrt_wS_unif" in ctx:
        cc["w_S_bal"] = ctx["w_S_unif"].copy()
        cc["sqrt_wS"] = ctx["sqrt_wS_unif"].copy()
    else:
        cc["w_S_bal"] = ctx["w_S_bal_orig"].copy()
        cc["sqrt_wS"] = ctx["sqrt_wS_orig"].copy()

    # Part 1: Local posterior/profile floor uncertainty sigma_floor_cm
    sigma_floor_cm = _compute_local_sigma_floor_cm(cc, x_free, ifl)
    part1_trigger = bool(abs(raw_y_floor_cm) + _SIGMA_FLOOR_MULT * sigma_floor_cm >= limit_cm)

    # Shared lower-body masks for Parts 2 and 3 (respecting Pillar 4 floor_L/R_mask)
    idx_L = ctx["idx_L"]
    drop_all = np.asarray(pipe["r5"]["diagnostics"]["drop_frac"], dtype=np.float64)
    drop = drop_all[idx_L] if idx_L.size > 0 else np.zeros(0, dtype=np.float64)
    fl_L = np.asarray(ctx.get("floor_L_mask", ctx["leg_L_mask"]), dtype=bool)
    fl_R = np.asarray(ctx.get("floor_R_mask", ctx["leg_R_mask"]), dtype=bool)
    leg_L = np.asarray(ctx["leg_L_mask"], dtype=bool)
    leg_R = np.asarray(ctx["leg_R_mask"], dtype=bool)

    # Part 2: Descent-vs-return floor spread dr_spread_cm
    omit_up_cm: float | None = None
    omit_down_cm: float | None = None
    dr_spread_cm = 0.0
    part2_trigger = False
    t_L = np.asarray(ctx["t_L"], dtype=np.float64)
    if t_L.size >= 5:
        p_hmd_y = np.asarray(ctx["p_hmd_L"][:, 1], dtype=np.float64)
        dt_s = max(float(ctx.get("dt_s", 0.01)), 1e-4)
        sigma = max(1.0, 0.06 / dt_s)
        fin_hmd = np.isfinite(p_hmd_y) & np.isfinite(t_L)
        vy = np.full(t_L.size, np.nan, dtype=np.float64)
        run_s = 0
        n_l = t_L.size
        while run_s < n_l:
            if not fin_hmd[run_s]:
                run_s += 1
                continue
            run_e = run_s + 1
            while (
                run_e < n_l
                and fin_hmd[run_e]
                and (t_L[run_e] - t_L[run_e - 1] > 1e-6)
                and (t_L[run_e] - t_L[run_e - 1] <= 2.5 * dt_s)
            ):
                run_e += 1
            if (run_e - run_s) >= 3:
                y_sm = gaussian_filter1d(p_hmd_y[run_s:run_e], sigma)
                vy[run_s:run_e] = np.gradient(y_sm, t_L[run_s:run_e])
            run_s = run_e
        supp = (
            (np.minimum(ctx["planted_L_L"], ctx["planted_R_L"]) > _DR_SUPP_MIN)
            & (ctx["ep_L"] >= 0)
            & (ctx["ep_R"] >= 0)
            & fl_L
            & fl_R
        )
        m_dn = supp & np.isfinite(drop) & (drop >= _DR_DROP_MIN) & np.isfinite(vy) & (vy < -_DR_VY_THRESH_MPS)
        m_up = supp & np.isfinite(drop) & (drop >= _DR_DROP_MIN) & np.isfinite(vy) & (vy > _DR_VY_THRESH_MPS)
        if np.any(m_dn) and np.any(m_up):
            w_base = cc["w_L_bal"]
            w_keep_up = np.where(m_up, 0.0, w_base)
            w_keep_dn = np.where(m_dn, 0.0, w_base)
            if int(np.sum(w_keep_up > 0.0)) >= 20 and int(np.sum(w_keep_dn > 0.0)) >= 20:
                c_up = dict(cc, lb=lb_free.copy(), ub=ub_free.copy(), w_L_bal=w_keep_up, sqrt_wL=np.sqrt(w_keep_up))
                y_up, _ = _solve_ctx_two_stage(c_up, x_free.copy(), budget)
                fl_up = float(y_up[ifl] * 100.0)
                c_dn = dict(cc, lb=lb_free.copy(), ub=ub_free.copy(), w_L_bal=w_keep_dn, sqrt_wL=np.sqrt(w_keep_dn))
                y_dn, _ = _solve_ctx_two_stage(c_dn, x_free.copy(), budget)
                fl_dn = float(y_dn[ifl] * 100.0)
                if np.isfinite(fl_up) and np.isfinite(fl_dn):
                    omit_up_cm = round(fl_up, 3)
                    omit_down_cm = round(fl_dn, 3)
                    dr_spread_cm = abs(fl_dn - fl_up)
                    part2_trigger = bool(
                        (dr_spread_cm >= _DR_SPREAD_MIN_CM)
                        and (abs(raw_y_floor_cm) + 0.5 * dr_spread_cm >= limit_cm)
                    )

    # Part 3: LOO-bout check_floor_movements (capped at top-6 eligible bouts)
    all_eligible: list[int] = []
    eval_bouts: list[int] = []
    estimates_m: dict[str, float | None] = {}
    part3_trigger = False
    if rejection is not None and "boundaries_s" in rejection and idx_L.size > 0:
        boundaries = np.asarray(rejection["boundaries_s"], dtype=np.float64)
        group_l = np.searchsorted(boundaries, t_L, side="right")
        group_h = np.searchsorted(boundaries, ctx["t_H"], side="right")
        has_ts = "t_S" in ctx and len(ctx["t_S"]) == len(cc["w_S_bal"])
        group_s = np.searchsorted(boundaries, ctx["t_S"], side="right") if has_ts else None
        observed = (
            np.isfinite(drop)
            & (drop >= _PROTECT_DROP_FRAC)
            & (ctx["ep_L"] >= 0)
            & (ctx["ep_R"] >= 0)
            & leg_L
            & leg_R
            & fl_L
            & fl_R
        )
        all_eligible = [int(b) for b in np.unique(group_l[observed]).tolist()]
        if len(all_eligible) >= 2:
            eval_bouts = _select_top_loo_bouts(
                all_eligible, observed, group_l, drop, cc["w_L_bal"], max_bouts=_MAX_LOO_BOUTS
            )
            for omit in eval_bouts:
                w_l_o = np.where(group_l == omit, 0.0, cc["w_L_bal"])
                w_h_o = np.where(group_h == omit, 0.0, cc["w_H_bal"])
                c_loo = dict(
                    cc,
                    lb=lb_free.copy(),
                    ub=ub_free.copy(),
                    w_L_bal=w_l_o,
                    sqrt_wL=np.sqrt(w_l_o),
                    w_H_bal=w_h_o,
                    sqrt_wH=np.sqrt(w_h_o),
                )
                if group_s is not None:
                    w_s_o = np.where(group_s == omit, 0.0, cc["w_S_bal"])
                    c_loo["w_S_bal"] = w_s_o
                    c_loo["sqrt_wS"] = np.sqrt(w_s_o)
                y_loo, _ = _solve_ctx_two_stage(c_loo, x_free.copy(), budget)
                fl_m = float(y_loo[ifl])
                estimates_m[str(omit)] = fl_m if np.isfinite(fl_m) else None
                if (not np.isfinite(fl_m)) or (abs(fl_m) >= limit_m):
                    part3_trigger = True

    triggered_parts: list[str] = []
    if part1_trigger:
        triggered_parts.append("sigma_floor")
    if part2_trigger:
        triggered_parts.append("descent_return_spread")
    if part3_trigger:
        triggered_parts.append("loo_bout_movement")

    details: dict[str, Any] = {
        "evaluated": True,
        "raw_y_floor_cm": round(raw_y_floor_cm, 3),
        "limit_cm": round(limit_cm, 3),
        "sigma_floor_cm": round(sigma_floor_cm, 3),
        "part1_sigma_trigger": part1_trigger,
        "omit_up_cm": omit_up_cm,
        "omit_down_cm": omit_down_cm,
        "dr_spread_cm": round(dr_spread_cm, 3),
        "part2_dr_trigger": part2_trigger,
        "eligible_bouts": list(all_eligible),
        "evaluated_bouts": list(eval_bouts),
        "loo_bouts_capped": bool(len(all_eligible) > _MAX_LOO_BOUTS),
        "estimates_m": estimates_m,
        "part3_loo_trigger": part3_trigger,
        "triggered_parts": triggered_parts,
        "seconds": round(float(time.perf_counter() - t0), 4),
    }
    checked = dict(result, floor_sensitivity=details)

    if part3_trigger or part1_trigger or part2_trigger:
        if part3_trigger:
            checked.update(
                floor_status="FLOOR_MOVEMENT_DISAGREEMENT",
                floor_height_warning=True,
                suggested_floor_offset_m=None,
                floor_warning_message=(
                    "The floor decision changes when one supported bend is left out. "
                    "These lengths assume the reported floor and remain provisional."
                ),
            )
        else:
            checked.update(
                floor_status="FLOOR_UNCERTAIN",
                floor_height_warning=True,
                suggested_floor_offset_m=None,
                floor_warning_message=(
                    f"Free-floor uncertainty ({sigma_floor_cm:.1f} cm sigma, "
                    f"{dr_spread_cm:.1f} cm descent/return spread) leaves the "
                    f"{raw_y_floor_cm:+.1f} cm floor estimate provisional; "
                    "verify headset floor height before trusting standing height."
                ),
            )
    return checked
