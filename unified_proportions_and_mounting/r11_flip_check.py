"""Prototype v3.1 Stage R11: 180-deg Basin Flip Check & Ambiguity Gate.

Verifies that neither individual IMUs, connected subtrees, nor the entire body
settled into a Z_2 (180 deg) mirror basin or a secondary S^1 / dy outlier basin.

Key upgrades over live v2 (CalibMapExport.kt:390-545, 2003-2124):
1. Includes the FULL-BODY cut (bodyMask = all active body slots together),
   fixing live v2's `m != bodyMask` blind spot.
2. Uses ONE consistent unit-variance Cauchy data deviance across BOTH escape
   and ambiguity veto:
     dev = sum(0.5 * c^2 * log1p((r / c)^2))  (c = 2.5)
     s2_eff = max(1.0, rss_data / max(1.0, dof_data))
   fixing live v2's 2x deviance mismatch.
3. Refreshes inner VarPro variables and frozen outer-loop weights on EVERY
   candidate via shallow-cloned contexts (zero mutation of upstream ctx!).
4. Allows iterative sequential escapes (up to max_escapes=2) with full R8/R9
   re-polish confirmation (accepting only if final delta_dev / s2_eff >
   confirm_dev_thresh), recovering simultaneous dual flips.
5. Tests distinct secondary S^1 basins from pipe["r7"]["top2_basins_deg"] and
   detects/tests dy 180-deg traps (|dy_i| > 45 deg).
6. Computes an explicit anatomical flexion-polarity invariant on body FK
   (and arm FK when solved) so mirrored limbs and full-body flips are flagged
   even on nearly symmetric kinematics.
7. Marks unresolved slots honestly in z2_ambiguous[slot] = True (forcing
   local_s2s_obs = False downstream in R12 instead of picking nearest-zero).

Pure NumPy/SciPy (MIT/BSD-3-Clause primitives only; no GPL/AGPL code).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from leg_mount_p8_adapter import build_p8_fast_scan_cache, eval_p8_dynamic_pair
from r8_body_legs_solve import (
    BODY_IMUS,
    TORSO_IMUS,
    build_r8_eval_ctx,
    compute_body_fk,
    evaluate_r8_residuals,
    run_r8_body_legs_solve,
    _curved_spine_deltas_rad,
    _has_active_segment_mask,
    _rot_y_mat,
    _rot_y_mat_batch,
    _so3_exp_dxz,
    _wrap_rad,
)
from r9_arms_solve import (
    build_r9_eval_ctx,
    evaluate_r9_residuals,
    run_r9_arms_solve,
)

_RAD2DEG = 180.0 / math.pi
_DEG2RAD = math.pi / 180.0
_CAUCHY_C = 2.5
_CAUCHY_C2 = _CAUCHY_C * _CAUCHY_C
_DY_OUTLIER_DEG = 45.0
_TOP2_MIN_SEP_DEG = 15.0

_R8_FROZEN_KEYS = (
    "ch_rot_scale_S",
    "ch_sqrt_rot_scale_S",
    "p_c7_H",
    "r3_roll_scale_L",
    "sw_kn_L",
    "sw_kn_R",
    "inv_sig_r6_tw_L",
    "inv_sig_r6_tw_R",
    "inv_sig_r6_z_L",
    "inv_sig_r6_z_R",
)

_R9_FROZEN_KEYS = (
    "w_elev_G",
    "w_sta_G",
    "w_bend_G",
    "w_carry_G",
    "inv_sig_carry_G",
    "g_varpro_fixed",
)

# Canonical connected subtree templates (deduplicated per capture)
_SUBTREE_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("hip+wa", ("HIP", "WAIST")),
    ("wa+ch", ("WAIST", "CHEST")),
    ("hip+wa+ch", ("HIP", "WAIST", "CHEST")),
    ("legL", ("L_TH", "L_SH")),
    ("legR", ("R_TH", "R_SH")),
    ("legs", ("L_TH", "R_TH", "L_SH", "R_SH")),
    ("hip+legs", ("HIP", "L_TH", "R_TH", "L_SH", "R_SH")),
    ("wa+hip+legs", ("WAIST", "HIP", "L_TH", "R_TH", "L_SH", "R_SH")),
)


# ---------------------------------------------------------------------------
# Internal helpers: context cloning, deviance, perturbations
# ---------------------------------------------------------------------------
def _shallow_clone_ctx(ctx: dict[str, Any] | None, frozen_keys: tuple[str, ...]) -> dict[str, Any] | None:
    if ctx is None:
        return None
    cloned = dict(ctx)
    for k in frozen_keys:
        v = cloned.get(k)
        if isinstance(v, np.ndarray):
            cloned[k] = v.copy()
    return cloned


def _wrap_deg(x: float) -> float:
    return ((x + 180.0) % 360.0) - 180.0


def _rot_y_xz(x: float, z: float, ang: float) -> tuple[float, float]:
    c = math.cos(ang)
    s = math.sin(ang)
    return c * x + s * z, -s * x + c * z


def _compute_data_stats(
    res_dict: dict[str, Any],
    n_params: int,
) -> tuple[float, float, float, float]:
    """Return (cauchy_dev, rss_data, dof_data, s2_eff) using ONE unified metric.

    Matches R8/R9 effective DoF (sum(w_bal * ndim) - n_params) across is_data=True channels.
    """
    vec = res_dict["vector"]
    slices = res_dict["slices"]
    channels = res_dict["channels"]

    parts: list[np.ndarray] = []
    eff_n = 0.0
    for name, (rs, re) in slices.items():
        ch = channels.get(name)
        if ch is None or not ch.get("is_data", False):
            continue
        seg = vec[rs:re]
        if seg.size == 0:
            continue
        parts.append(seg)
        rw = ch.get("raw_whitened")
        wb = ch.get("w_bal")
        if rw is not None and wb is not None:
            ndim = 1 if np.ndim(rw) == 1 else int(np.shape(rw)[1])
            eff_n += float(np.sum(wb)) * ndim

    if not parts:
        return 0.0, 0.0, 1.0, 1.0
    r_data = np.concatenate(parts)
    dev = float(0.5 * _CAUCHY_C2 * np.sum(np.log1p((r_data * r_data) / _CAUCHY_C2)))
    rss = float(np.sum(r_data * r_data))
    dof = max(1.0, eff_n - float(n_params))
    s2_eff = max(1.0, rss / dof)
    return dev, rss, dof, s2_eff


def _make_r8_perturbed_vector(
    r8_out: dict[str, Any],
    slots: tuple[str, ...],
    *,
    variant: str,
    phi_override_rad: dict[str, float] | None = None,
    reset_dy: bool = False,
) -> np.ndarray:
    """Create a perturbed R8 state_vector for Z_2 flip, top2 basin, or dy reset."""
    x_base = np.asarray(r8_out["state_vector"], dtype=np.float64)
    x = x_base.copy()
    sm = r8_out["state_meta"]
    im = sm["idx_map"]
    lb = sm["lb"]
    ub = sm["ub"]
    active = sm["active_imus"]
    slot_to_i = {s: i for i, s in enumerate(active)}
    slot_set = set(slots)

    dpsi_by_slot: dict[str, float] = {}
    for s in slots:
        i = slot_to_i.get(s, -1)
        if i < 0:
            continue
        p_idx = im["phi_start"] + i
        dy_idx = im["dy_start"] + i
        dx_idx = im["dxz_start"] + 2 * i

        phi_old = float(x_base[p_idx])
        if phi_override_rad is not None and s in phi_override_rad:
            phi_new = float(_wrap_rad(phi_override_rad[s]))
        elif variant == "dy_keep_phi":
            phi_new = phi_old
        else:
            phi_new = float(_wrap_rad(phi_old + math.pi))

        dphi = float(_wrap_rad(phi_new - phi_old))
        dpsi_by_slot[s] = dphi
        x[p_idx] = phi_new
        if reset_dy:
            x[dy_idx] = 0.0

        # Conjugate rotation matching r_right = R_y(psi0 + dy - phi) @ exp(dx, dz):
        # Shifting phi by +dphi multiplies r_right on the left by R_y(-dphi), so
        # Variant A rotates (dx, dz) and (ux, uz) by R_y(+dphi) to preserve
        # r_right_new @ u_new == r_right_old @ u_old (exact negation for dphi = pi).
        if variant in ("A", "dy_flip_A"):
            nx, nz = _rot_y_xz(float(x_base[dx_idx]), float(x_base[dx_idx + 1]), +dphi)
            x[dx_idx] = nx
            x[dx_idx + 1] = nz
        elif variant in ("B", "dy_flip_B", "dy_keep_phi"):
            pass

    if variant != "dy_keep_phi":
        for (p, c), (us, ue) in im["u_slices"].items():
            if p != "HEAD" and p in slot_set:
                dp = dpsi_by_slot.get(p, 0.0)
                if abs(dp) > 1e-9:
                    ux, uz = _rot_y_xz(float(x_base[us]), float(x_base[us + 2]), +dp)
                    x[us] = ux
                    x[us + 2] = uz
            if c in slot_set:
                off = us if p == "HEAD" else us + 3
                dc = dpsi_by_slot.get(c, 0.0)
                if abs(dc) > 1e-9:
                    ux, uz = _rot_y_xz(float(x_base[off]), float(x_base[off + 2]), +dc)
                    x[off] = ux
                    x[off + 2] = uz

    return np.clip(x, lb + 1e-9, ub - 1e-9)


def _r8_init_state_from_vec(r8_out: dict[str, Any], x_vec: np.ndarray) -> dict[str, Any]:
    sm = r8_out["state_meta"]
    im = sm["idx_map"]
    active = sm["active_imus"]
    phi_rad = {s: float(_wrap_rad(x_vec[im["phi_start"] + i])) for i, s in enumerate(active)}
    dy_rad = {s: float(_wrap_rad(x_vec[im["dy_start"] + i])) for i, s in enumerate(active)}
    dxz_rad = {
        s: np.array([float(x_vec[im["dxz_start"] + 2 * i]), float(x_vec[im["dxz_start"] + 2 * i + 1])], dtype=np.float64)
        for i, s in enumerate(active)
    }
    return {
        "state_vector": x_vec.copy(),
        "y_floor_m": float(x_vec[im["y_floor"]]),
        "psi_body0_rad": float(_wrap_rad(x_vec[im["psi0"]])),
        "phi_rad": phi_rad,
        "dy_rad": dy_rad,
        "dxz_rad": dxz_rad,
    }


def _make_r9_perturbed_vector(
    arm_out: dict[str, Any],
    *,
    variant: str,
    phi_override_rad: float | None = None,
    reset_dy: bool = False,
) -> np.ndarray:
    x_base = np.asarray(arm_out["state_vector"], dtype=np.float64)
    x = x_base.copy()
    sm = arm_out["state_meta"]
    im = sm["idx_map"]
    lb = sm["lb"]
    ub = sm["ub"]

    phi_old = float(x_base[im["phi"]])
    if phi_override_rad is not None:
        phi_new = float(_wrap_rad(phi_override_rad))
    elif variant == "dy_keep_phi":
        phi_new = phi_old
    else:
        phi_new = float(_wrap_rad(phi_old + math.pi))

    dphi = float(_wrap_rad(phi_new - phi_old))
    x[im["phi"]] = phi_new
    if reset_dy:
        x[im["dy"]] = 0.0
    if variant in ("A", "dy_flip_A"):
        nx, nz = _rot_y_xz(float(x_base[im["dx"]]), float(x_base[im["dz"]]), +dphi)
        x[im["dx"]] = nx
        x[im["dz"]] = nz
    return np.clip(x, lb + 1e-9, ub - 1e-9)


def _r9_init_state_from_vec(arm_out: dict[str, Any], x_vec: np.ndarray) -> dict[str, Any]:
    im = arm_out["state_meta"]["idx_map"]
    return {
        "state_vector": x_vec.copy(),
        "phi_rad": float(_wrap_rad(x_vec[im["phi"]])),
        "dy_rad": float(_wrap_rad(x_vec[im["dy"]])),
        "dxz_rad": np.array([float(x_vec[im["dx"]]), float(x_vec[im["dz"]])], dtype=np.float64),
    }


def _r8_uses_v32_p8_parity(r8_out: dict[str, Any]) -> tuple[bool, bool]:
    """Return (use_svf_unif, use_p8_legs) matching the active R8 solve contract."""
    opts = r8_out.get("options", {}) or {}
    decoupled = bool(opts.get("decoupled_r8", True))
    sched = str(opts.get("schedule_mode", "decoupled_v32"))
    use_svf_unif = bool(decoupled and sched == "decoupled_v32")
    use_p8_legs = bool(use_svf_unif and str(opts.get("p2a_leg_mode", "p8_3d")) == "p8_3d")
    return use_svf_unif, use_p8_legs


def _prepare_r8_parity_ctx(
    base_ctx: dict[str, Any],
    *,
    use_svf_unif: bool,
    use_p8_legs: bool,
) -> dict[str, Any]:
    """Shallow-clone ctx and apply R8 v3.2 parity weights/block_scales without mutating upstream."""
    cloned = _shallow_clone_ctx(base_ctx, _R8_FROZEN_KEYS)
    assert cloned is not None
    if use_svf_unif and "w_S_unif" in cloned and "sqrt_wS_unif" in cloned:
        cloned["w_S_bal"] = cloned["w_S_unif"]
        cloned["sqrt_wS"] = cloned["sqrt_wS_unif"]
    if use_p8_legs:
        cloned["block_scales"] = {"*": 1.0, "R6_KNEE_*": 0.0}
    return cloned


def _eval_r8_stats_with_p8(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    x_vec: np.ndarray,
    *,
    calibrated_bones_m: dict[str, float] | None,
    scan_base_ctx: dict[str, Any],
    use_svf_unif: bool,
    use_p8_legs: bool,
    p8_fast_cache: dict[str, Any] | None,
) -> tuple[float, float, float, float]:
    """Evaluate unified Cauchy deviance and s2_eff with optional P8 dynamic leg parity."""
    cloned = _prepare_r8_parity_ctx(
        scan_base_ctx,
        use_svf_unif=use_svf_unif,
        use_p8_legs=use_p8_legs,
    )
    res = evaluate_r8_residuals(
        pipe,
        r8_out,
        calibrated_bones_m=calibrated_bones_m,
        segment_mask=None,
        refresh_frozen_weights=True,
        state_vector=x_vec,
        cached_ctx=cloned,
    )
    n_p = int(r8_out["state_meta"]["n_params"])
    dev, rss, dof, s2_eff = _compute_data_stats(res, n_p)
    if use_p8_legs and p8_fast_cache is not None:
        p8_dev = 0.0
        p8_rss = 0.0
        p8_eff_n = 0.0
        for sk in ("left", "right"):
            pr = eval_p8_dynamic_pair(
                cloned, x_vec, sk, fast_cache=p8_fast_cache, compute_hessian=False
            )
            if pr.get("available", False):
                p8_dev += float(pr["dev_r11_c25"])
                p8_rss += float(pr["rss_r11"])
                p8_eff_n += float(pr["eff_n"])
        dev = dev + p8_dev
        rss = rss + p8_rss
        dof = max(1.0, dof + p8_eff_n)
        s2_eff = max(1.0, rss / dof)
    return dev, rss, dof, s2_eff


def _evaluate_r8_candidate(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    x_cand: np.ndarray,
    *,
    calibrated_bones_m: dict[str, float] | None,
    segment_mask: dict[str, np.ndarray] | None,
    scan_base_ctx: dict[str, Any] | None = None,
    p8_fast_cache: dict[str, Any] | None = None,
) -> float:
    eff_mask = segment_mask if _has_active_segment_mask(segment_mask) else None
    use_svf_unif, use_p8_legs = _r8_uses_v32_p8_parity(r8_out)
    base_ctx = scan_base_ctx
    if base_ctx is None:
        if eff_mask is None:
            base_ctx = r8_out.get("state_meta", {}).get("ctx")
        if base_ctx is None:
            base_ctx = build_r8_eval_ctx(
                pipe,
                r8_out,
                calibrated_bones_m=calibrated_bones_m,
                segment_mask=eff_mask,
            )
    eff_p8_cache = p8_fast_cache
    if use_p8_legs and eff_p8_cache is None:
        eff_p8_cache = build_p8_fast_scan_cache(base_ctx)
    dev, _, _, _ = _eval_r8_stats_with_p8(
        pipe,
        r8_out,
        x_cand,
        calibrated_bones_m=calibrated_bones_m,
        scan_base_ctx=base_ctx,
        use_svf_unif=use_svf_unif,
        use_p8_legs=use_p8_legs,
        p8_fast_cache=eff_p8_cache,
    )
    return dev


def _evaluate_r9_candidate(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    side: str,
    arm_out: dict[str, Any],
    x_cand: np.ndarray,
    *,
    calibrated_bones_m: dict[str, float] | None,
    segment_mask: dict[str, np.ndarray] | None,
    scan_base_ctx: dict[str, Any] | None = None,
) -> float:
    eff_mask = segment_mask if _has_active_segment_mask(segment_mask) else None
    if scan_base_ctx is not None:
        cloned = _shallow_clone_ctx(scan_base_ctx, _R9_FROZEN_KEYS)
        pass_mask = None
    elif eff_mask is None:
        base_ctx = arm_out.get("state_meta", {}).get("ctx")
        cloned = _shallow_clone_ctx(base_ctx, _R9_FROZEN_KEYS)
        pass_mask = None
    else:
        cloned = None
        pass_mask = eff_mask
    res = evaluate_r9_residuals(
        pipe,
        r8_out,
        side,
        arm_out,
        calibrated_bones_m=calibrated_bones_m,
        segment_mask=pass_mask,
        refresh_frozen_weights=True,
        state_vector=x_cand,
        cached_ctx=cloned,
    )
    dev, _, _, _ = _compute_data_stats(res, int(arm_out["state_meta"]["n_params"]))
    return dev


# ---------------------------------------------------------------------------
# Anatomical flexion-polarity invariant (0/42 healthy false positives design)
# ---------------------------------------------------------------------------
def _norm_xz(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) vectors to XZ plane and return (unit_xz (N, 3), horiz_norm (N,))."""
    xz = np.zeros_like(v)
    xz[:, 0] = v[:, 0]
    xz[:, 2] = v[:, 2]
    nrm = np.linalg.norm(xz, axis=1)
    u = np.where((nrm > 1e-6)[:, None], xz / np.maximum(nrm, 1e-6)[:, None], 0.0)
    return u, nrm


def _compute_flexion_polarity(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    r9_out: dict[str, Any] | None = None,
    *,
    segment_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute per-slot anatomical flexion-polarity score and ok flag.

    Right-handed Y-up convention verified in r8_body_legs_solve.py / r9_arms_solve.py:
      +X = right, +Y = up, +Z = posterior, -Z = anterior (forward).
    Checks (requiring excitation >= 15 frames and angle >= 12 deg before flagging):
    - Torso (CHEST, WAIST, HIP): during squats/forward bends, segment +Y leans
      anteriorly toward HMD -Z (dot(R_seg[:, 1], hmd_fwd_xz) > 0), and
      segment anterior (-R_seg[:, 2]) aligns with HMD anterior.
    - Thighs (L_TH, R_TH): knee moves anteriorly relative to hip (hip-to-knee
      vector -R_th[:, 1] points toward -Z, so R_th[:, 1] points toward +Z;
      dot(R_th[:, 1], R_hp[:, 2]) > 0 AND dot(R_th[:, 1], hmd_back_xz) > 0).
    - Shins (L_SH, R_SH): knee bends posteriorly (knee-to-ankle -R_sh[:, 1]
      points toward +Z relative to thigh: dot(-R_sh[:, 1], R_th[:, 2]) > 0).
    - Arms (L_UA, R_UA if solved in r9_out): bent-elbow forearm points anteriorly
      (dot(-R_ua[:, 2], fh) > 0).
    """
    fk = compute_body_fk(pipe, r8_out)
    R_world = fk["R_world"]
    R_hmd = fk["R_hmd"]
    t_grid = fk["t_grid_s"]
    n = len(t_grid)
    active = list(r8_out["active_imus"])
    m_geom = pipe["r6"]["band_masks"]["masks"]["geom"]

    ok_hmd = np.asarray(m_geom["HEAD"]["obs_ok"], dtype=bool)
    y_hmd = np.asarray(pipe["copies"]["geom"]["HEAD"]["pos_xyz_m"], dtype=np.float64)[:, 1].copy()
    tau_h_loc = float(r8_out.get("r8_r1_tau_s", 0.0))
    if (
        abs(tau_h_loc) >= 1e-12
        and not bool(pipe.get("openvr_pipe_shifted", False))
        and n >= 4
    ):
        from scipy.spatial.transform import Rotation, Slerp

        t_q_raw = t_grid + tau_h_loc
        oob_h = (t_q_raw < t_grid[0] - 1e-9) | (t_q_raw > t_grid[-1] + 1e-9)
        t_q = np.clip(t_q_raw, t_grid[0], t_grid[-1])
        fin_y = np.isfinite(y_hmd)
        if int(np.sum(fin_y)) >= 2:
            y_hmd = np.interp(t_q, t_grid[fin_y], y_hmd[fin_y])
        fin_r = np.all(np.isfinite(R_hmd), axis=(1, 2))
        if int(np.sum(fin_r)) >= 2:
            t_fr = t_grid[fin_r]
            slp_h = Slerp(t_fr, Rotation.from_matrix(R_hmd[fin_r]))
            R_hmd = slp_h(np.clip(t_q, t_fr[0], t_fr[-1])).as_matrix()
        ok_hmd = ok_hmd & (~oob_h) & np.isfinite(y_hmd) & np.all(np.isfinite(R_hmd), axis=(1, 2))

    r5 = pipe["r5"]
    non_seated = np.clip(
        np.asarray(r5.get("non_seated_clean_w", r5["non_seated_w"]), dtype=np.float64),
        0.0,
        1.0,
    )
    # Use clean standing-to-squat frames (non-seated) where HMD is valid
    hmd_fwd_xz, hmd_fwd_n = _norm_xz(-R_hmd[:, :, 2])
    hmd_back_xz = -hmd_fwd_xz
    base_ok = ok_hmd & (hmd_fwd_n > 0.25)

    # Squat / forward-bend excitation mask from HMD drop (constant shift-invariant stature scale)
    y_stand = float(r8_out.get("y_stand_hmd_m", float(np.percentile(y_hmd[ok_hmd], 90)) if np.any(ok_hmd) else 1.6))
    _ref_drop_height_m = 1.60
    drop_frac = (y_stand - y_hmd) / _ref_drop_height_m
    bend_mask = base_ok & (non_seated > 0.3) & (drop_frac > 0.12)

    sin_12 = math.sin(12.0 * _DEG2RAD)
    per_slot: dict[str, dict[str, Any]] = {}

    def _slot_obs(s: str) -> np.ndarray:
        if s in m_geom:
            return np.asarray(m_geom[s]["obs_ok"], dtype=bool)
        return np.ones(n, dtype=bool)

    # 1. Torso flexion polarity relative to HMD forward axis
    for s in TORSO_IMUS:
        if s not in R_world:
            continue
        Rs = R_world[s]
        obs = base_ok & _slot_obs(s) & (non_seated > 0.3)
        # Forward bend projection of segment +Y onto HMD forward horizontal (-Z)
        fwd_proj = np.sum(Rs[:, :, 1] * hmd_fwd_xz, axis=1)
        # Anterior alignment of segment -Z with HMD -Z
        seg_fwd_xz, seg_n = _norm_xz(-Rs[:, :, 2])
        ant_align = np.sum(seg_fwd_xz * hmd_fwd_xz, axis=1)

        front = hmd_fwd_xz
        front_n = hmd_fwd_n
        if s == "HIP":
            if all(slot in R_world for slot in ("CHEST", "L_TH", "R_TH")):
                # Alternative front from chest-local right and world vertical
                # so HIP pitch check stays invariant to HMD sideways gaze.
                axis = np.cross(np.array([0.0, 1.0, 0.0]), R_world["CHEST"][:, :, 0])
                front, front_n = _norm_xz(axis)
                fwd_proj = np.sum(Rs[:, :, 1] * front, axis=1)
        exc_b = obs & bend_mask & np.isfinite(front_n) & (front_n > 0.25) & np.isfinite(fwd_proj) & (np.abs(fwd_proj) > sin_12)
        if s == "HIP":
            # A head drop alone can be a pelvic tuck. Test hip pitch only when
            # independent chest and both thigh axes support a forward bend.
            for slot, direction in (("CHEST", 1.0), ("L_TH", -1.0), ("R_TH", -1.0)):
                if slot not in R_world:
                    exc_b[:] = False
                    break
                proj = np.sum(R_world[slot][:, :, 1] * front, axis=1)
                exc_b &= _slot_obs(slot) & np.isfinite(proj) & (direction * proj > sin_12)
        n_exc = int(np.sum(exc_b))
        if n_exc >= 15:
            pitch_score = float(np.median(fwd_proj[exc_b]))
        else:
            pitch_score = float("nan")

        obs_al = obs & (seg_n > 0.25)
        n_al = int(np.sum(obs_al))
        align_score = float(np.median(ant_align[obs_al])) if n_al >= 15 else float("nan")

        # Require genuinely negative pitch OR clear anti-alignment relative to HMD
        pitch_bad = (n_exc >= 15) and (pitch_score < -0.15)
        align_bad = (n_al >= 30) and (align_score < -0.45)
        ok = not (pitch_bad or align_bad)
        score = pitch_score if np.isfinite(pitch_score) else align_score
        per_slot[s] = {
            "score": round(score, 4) if np.isfinite(score) else None,
            "pitch_score": round(pitch_score, 4) if np.isfinite(pitch_score) else None,
            "align_score": round(align_score, 4) if np.isfinite(align_score) else None,
            "n_excited": n_exc,
            "n_align": n_al,
            "excited": bool(n_exc >= 15),
            "ok": bool(ok),
            "reason": ("pitch_reversed" if pitch_bad else ("hmd_anti_aligned" if align_bad else "ok")),
        }

    # 2. Thigh flexion polarity (hip-relative AND HMD-relative)
    R_hp = R_world.get("HIP")
    for s in ("L_TH", "R_TH"):
        if s not in R_world:
            continue
        Rth = R_world[s]
        obs = base_ok & _slot_obs(s) & (non_seated > 0.3)
        if R_hp is not None:
            obs_hp = obs & _slot_obs("HIP")
            th_hp = np.sum(Rth[:, :, 1] * R_hp[:, :, 2], axis=1)
            exc_hp = obs_hp & (np.abs(th_hp) > sin_12)
            # Focus on hip-flexed frames (squat/lift)
            exc_hp_b = exc_hp & (drop_frac > 0.08)
            if int(np.sum(exc_hp_b)) >= 15:
                exc_hp = exc_hp_b
            n_hp = int(np.sum(exc_hp))
            sc_hp = float(np.median(th_hp[exc_hp])) if n_hp >= 15 else float("nan")
        else:
            n_hp = 0
            sc_hp = float("nan")

        th_hmd = np.sum(Rth[:, :, 1] * hmd_back_xz, axis=1)
        exc_hmd = obs & (drop_frac > 0.12) & (np.abs(th_hmd) > sin_12)
        n_hmd = int(np.sum(exc_hmd))
        sc_hmd = float(np.median(th_hmd[exc_hmd])) if n_hmd >= 15 else float("nan")

        # Also check knee posterior flexion consistency using child shin if present
        bad_hp = (n_hp >= 15) and (sc_hp < -0.15)
        bad_hmd = (n_hmd >= 15) and (sc_hmd < -0.15)
        # Note: if user looks sideways during squat, prefer hip-relative when excited;
        # full-body flip triggers BOTH pitch_bad on torso AND bad_hmd on thighs!
        if n_hp >= 15 and n_hmd >= 15:
            ok = not (bad_hp or (bad_hmd and sc_hp < 0.15))
        elif n_hp >= 15:
            ok = not bad_hp
        elif n_hmd >= 15:
            ok = not bad_hmd
        else:
            ok = True

        score = sc_hp if np.isfinite(sc_hp) else sc_hmd
        reason = "ok"
        if not ok:
            reason = "thigh_hip_reversed" if bad_hp else "thigh_hmd_reversed"
        per_slot[s] = {
            "score": round(score, 4) if np.isfinite(score) else None,
            "hip_rel_score": round(sc_hp, 4) if np.isfinite(sc_hp) else None,
            "hmd_rel_score": round(sc_hmd, 4) if np.isfinite(sc_hmd) else None,
            "n_excited": max(n_hp, n_hmd),
            "excited": bool(max(n_hp, n_hmd) >= 15),
            "ok": bool(ok),
            "reason": reason,
        }

    # 3. Shin / knee posterior flexion polarity (thigh-relative)
    for sh, th in (("L_SH", "L_TH"), ("R_SH", "R_TH")):
        if sh not in R_world or th not in R_world:
            continue
        Rsh = R_world[sh]
        Rth = R_world[th]
        obs = _slot_obs(sh) & _slot_obs(th) & (non_seated > 0.3)
        # Knee bends posteriorly: -R_sh[:, 1] (knee-to-ankle) aligns with +R_th[:, 2] (posterior)
        kn_post = np.sum((-Rsh[:, :, 1]) * Rth[:, :, 2], axis=1)
        exc_kn = obs & (np.abs(kn_post) > sin_12)
        # Require meaningful flexion (cos < cos(18 deg) -> sin > 0.31)
        cos_kn = np.clip(np.sum(Rth[:, :, 1] * Rsh[:, :, 1], axis=1), -1.0, 1.0)
        exc_flex = obs & (cos_kn < math.cos(18.0 * _DEG2RAD))
        if int(np.sum(exc_flex)) >= 15:
            exc_kn = exc_flex
        n_kn = int(np.sum(exc_kn))
        sc_kn = float(np.median(kn_post[exc_kn])) if n_kn >= 15 else float("nan")
        bad_kn = (n_kn >= 15) and (sc_kn < -0.15)
        per_slot[sh] = {
            "score": round(sc_kn, 4) if np.isfinite(sc_kn) else None,
            "n_excited": n_kn,
            "excited": bool(n_kn >= 15),
            "ok": not bad_kn,
            "reason": "knee_hyperextends_forward" if bad_kn else "ok",
        }

    # 4. Arm anterior elbow flexion polarity (when solved in r9_out)
    if r9_out is not None:
        for side in ("L", "R"):
            a = r9_out.get(side)
            if not a or not a.get("solved", False):
                continue
            ua_slot = a["ua_slot"]
            sm = a.get("state_meta", {})
            ctx = sm.get("ctx")
            if ctx is None:
                continue
            x = np.asarray(a["state_vector"], dtype=np.float64)
            im = ctx["idx_map"]
            phi = float(x[im["phi"]])
            dy = float(x[im["dy"]])
            dx = float(x[im["dx"]])
            dz = float(x[im["dz"]])
            r_right = _rot_y_mat(ctx["psi0"] + dy - phi) @ _so3_exp_dxz(dx, dz)
            if ctx["n_free_k"] > 0:
                dpsi = ctx["b_G"] @ x[im["drift_start"]:im["drift_start"] + ctx["n_free_k"]]
            else:
                dpsi = np.zeros(ctx["mG"], dtype=np.float64)
            r_ua = _rot_y_mat_batch(phi - dpsi, ctx["rt_ua_G"] @ r_right)
            sign = ctx["sign"]
            if ctx["lock_bones"]:
                l_ua = float(ctx["anc_bones"]["upper_arm"])
                w_sh = float(ctx["anc_bones"]["shoulders_width"])
                d_sh = float(ctx["anc_bones"]["shoulders_distance"])
            else:
                l_ua = float(x[im["l_ua"]])
                w_sh = float(x[im["w_sh"]])
                d_sh = float(x[im["d_sh"]])
            p_sh = ctx["p_neck_G"] + (0.5 * sign * w_sh) * ctx["u_ch_x_G"] - d_sh * ctx["u_ch_y_G"]
            p_el = p_sh - l_ua * r_ua[:, :, 1]
            f_vec = ctx["p_ctrl_G"] - p_el
            f_norm = np.linalg.norm(f_vec, axis=1)
            good_arm = (
                np.all(np.isfinite(r_ua), axis=(1, 2))
                & np.all(np.isfinite(f_vec), axis=1)
                & np.isfinite(f_norm)
                & (f_norm > 1e-6)
            )
            idx_g = ctx.get("idx_G")
            if idx_g is not None:
                if segment_mask is not None and f"ARM_{side}" in segment_mask:
                    sm_a = np.asarray(segment_mask[f"ARM_{side}"], dtype=bool)
                    if sm_a.shape[0] == n:
                        good_arm &= sm_a[idx_g]
                cfm = pipe.get("ctrl_fault_mask")
                cs = f"{side}_CTRL"
                if isinstance(cfm, dict) and cs in cfm:
                    cm = np.asarray(cfm[cs], dtype=bool)
                    if cm.shape[0] == n:
                        good_arm &= cm[idx_g]
            fh = np.where(good_arm[:, None], f_vec / np.maximum(f_norm, 1e-6)[:, None], 0.0)
            cos_el = np.clip(np.sum((-r_ua[:, :, 1]) * fh, axis=1), -1.0, 1.0)
            flex_deg = np.degrees(np.arccos(cos_el))
            fwd_dot = np.sum((-r_ua[:, :, 2]) * fh, axis=1)
            bent = good_arm & np.isfinite(flex_deg) & np.isfinite(fwd_dot) & (flex_deg >= 40.0) & (flex_deg <= 140.0)
            n_b = int(np.sum(bent))
            sc_arm = float(np.median(fwd_dot[bent])) if n_b >= 15 else float("nan")
            bad_arm = (n_b >= 15) and (sc_arm < -0.15)
            per_slot[ua_slot] = {
                "score": round(sc_arm, 4) if np.isfinite(sc_arm) else None,
                "n_excited": n_b,
                "excited": bool(n_b >= 15),
                "ok": not bad_arm,
                "reason": "elbow_flexes_backward" if bad_arm else "ok",
            }

    all_ok = all(v["ok"] for v in per_slot.values()) if per_slot else True
    bad_slots = [s for s, v in per_slot.items() if not v["ok"]]
    return {
        "ok": bool(all_ok),
        "bad_slots": bad_slots,
        "per_slot": per_slot,
    }


# ---------------------------------------------------------------------------
# Candidate enumeration (single, subtree, full bodyMask, top2 S^1, dy trap)
# ---------------------------------------------------------------------------
def _build_body_cuts(active_imus: list[str]) -> list[tuple[str, tuple[str, ...]]]:
    active_set = set(active_imus)
    cuts: list[tuple[str, tuple[str, ...]]] = []
    seen: set[frozenset[str]] = set()

    # (a) Every active single body slot
    for s in active_imus:
        fs = frozenset((s,))
        if fs not in seen:
            seen.add(fs)
            cuts.append((f"single:{s}", (s,)))

    # (b) Connected subtrees present on capture (deduplicated against missing 6T slots)
    for name, members in _SUBTREE_SPECS:
        present = tuple(s for s in members if s in active_set)
        if len(present) < 2:
            continue
        fs = frozenset(present)
        if fs in seen:
            continue
        seen.add(fs)
        cuts.append((f"sub:{name}", present))

    # (c) FULL-BODY CUT (bodyMask = ALL active body slots together!)
    if len(active_imus) >= 2:
        all_body = tuple(active_imus)
        fs_all = frozenset(all_body)
        if fs_all not in seen:
            seen.add(fs_all)
            cuts.append(("bodyMask", all_body))
        else:
            # Rename existing entry so bodyMask is clearly labeled
            for idx_c, (nm, mem) in enumerate(cuts):
                if frozenset(mem) == fs_all:
                    cuts[idx_c] = ("bodyMask", mem)
                    break

    return cuts


def _extract_top2_alt_rad(pipe: dict[str, Any], slot: str, cur_phi_rad: float) -> float | None:
    """Read distinct secondary S^1 basin from pipe['r7']['top2_basins_deg']."""
    top2_map = pipe.get("r7", {}).get("top2_basins_deg", {})
    pair = top2_map.get(slot)
    if not pair or len(pair) < 2:
        return None
    best_deg, sec_deg = pair[0], pair[1]
    if best_deg is None or sec_deg is None:
        return None
    if not (math.isfinite(float(best_deg)) and math.isfinite(float(sec_deg))):
        return None
    if abs(_wrap_deg(float(sec_deg) - float(best_deg))) < _TOP2_MIN_SEP_DEG:
        return None
    alt_rad = float(sec_deg) * _DEG2RAD
    if abs(math.degrees(_wrap_rad(alt_rad - cur_phi_rad))) < _TOP2_MIN_SEP_DEG:
        return None
    return float(_wrap_rad(alt_rad))


def _find_dy_outliers(r8_out: dict[str, Any], r9_out: dict[str, Any] | None) -> list[str]:
    outliers: list[str] = []
    for s in r8_out.get("active_imus", []):
        dy_d = abs(_wrap_deg(float(r8_out.get("dy_deg", {}).get(s, 0.0))))
        if dy_d > _DY_OUTLIER_DEG:
            outliers.append(s)
    if r9_out is not None:
        for side in ("L", "R"):
            a = r9_out.get(side)
            if a and a.get("solved", False):
                dy_d = abs(_wrap_deg(float(a.get("dy_deg", 0.0) or 0.0)))
                if dy_d > _DY_OUTLIER_DEG:
                    outliers.append(a["ua_slot"])
    return outliers


# ---------------------------------------------------------------------------
# Candidate scan (shared for escape loop and final ambiguity audit)
# ---------------------------------------------------------------------------
def _scan_body_candidates(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    *,
    calibrated_bones_m: dict[str, float] | None,
    segment_mask: dict[str, np.ndarray] | None,
) -> tuple[float, float, list[dict[str, Any]], float, int]:
    """Evaluate all body Z_2, bodyMask, top2_basins_deg, and dy-reset candidates."""
    eff_mask = segment_mask if _has_active_segment_mask(segment_mask) else None
    use_svf_unif, use_p8_legs = _r8_uses_v32_p8_parity(r8_out)
    scan_base_ctx = r8_out.get("state_meta", {}).get("ctx") if eff_mask is None else None
    if scan_base_ctx is None:
        scan_base_ctx = build_r8_eval_ctx(
            pipe,
            r8_out,
            calibrated_bones_m=calibrated_bones_m,
            segment_mask=eff_mask,
        )
    p8_fast_cache = build_p8_fast_scan_cache(scan_base_ctx) if use_p8_legs else None
    x_base = np.asarray(r8_out["state_vector"], dtype=np.float64)
    base_dev, _, _, s2_eff = _eval_r8_stats_with_p8(
        pipe,
        r8_out,
        x_base,
        calibrated_bones_m=calibrated_bones_m,
        scan_base_ctx=scan_base_ctx,
        use_svf_unif=use_svf_unif,
        use_p8_legs=use_p8_legs,
        p8_fast_cache=p8_fast_cache,
    )
    active = list(r8_out["active_imus"])
    cuts = _build_body_cuts(active)
    table: list[dict[str, Any]] = []
    body_cut_delta = float("inf")
    top2_tested = 0

    for cut_name, slots in cuts:
        is_body_mask = (cut_name == "bodyMask")
        for var in ("A", "B"):
            x_c = _make_r8_perturbed_vector(r8_out, slots, variant=var)
            dev_c = _evaluate_r8_candidate(
                pipe, r8_out, x_c,
                calibrated_bones_m=calibrated_bones_m,
                segment_mask=eff_mask,
                scan_base_ctx=scan_base_ctx,
                p8_fast_cache=p8_fast_cache,
            )
            delta_norm = (dev_c - base_dev) / s2_eff
            if is_body_mask and delta_norm < body_cut_delta:
                body_cut_delta = delta_norm
            table.append({
                "scope": "body",
                "cut": cut_name,
                "kind": "z2_flip",
                "variant": var,
                "slots": list(slots),
                "cand_dev": dev_c,
                "delta_dev_norm": delta_norm,  # positive = base better; negative = cand better
                "x_cand": x_c,
            })

    # Distinct secondary S^1 basins from pipe["r7"]["top2_basins_deg"]
    for s in active:
        cur_phi = float(r8_out["phi_rad"][s])
        alt_rad = _extract_top2_alt_rad(pipe, s, cur_phi)
        if alt_rad is None:
            continue
        top2_tested += 1
        for var in ("A", "B"):
            x_c = _make_r8_perturbed_vector(
                r8_out, (s,), variant=var, phi_override_rad={s: alt_rad}
            )
            dev_c = _evaluate_r8_candidate(
                pipe, r8_out, x_c,
                calibrated_bones_m=calibrated_bones_m,
                segment_mask=eff_mask,
                scan_base_ctx=scan_base_ctx,
                p8_fast_cache=p8_fast_cache,
            )
            delta_norm = (dev_c - base_dev) / s2_eff
            table.append({
                "scope": "body",
                "cut": f"top2:{s}",
                "kind": "top2_s1",
                "variant": var,
                "slots": [s],
                "alt_deg": round(alt_rad * _RAD2DEG, 2),
                "cand_dev": dev_c,
                "delta_dev_norm": delta_norm,
                "x_cand": x_c,
            })

    # dy 180-deg trap rescue candidates for |dy_i| > 45 deg
    for s in active:
        dy_deg = abs(_wrap_deg(float(r8_out.get("dy_deg", {}).get(s, 0.0))))
        if dy_deg <= _DY_OUTLIER_DEG:
            continue
        for var in ("dy_keep_phi", "dy_flip_A", "dy_flip_B"):
            x_c = _make_r8_perturbed_vector(r8_out, (s,), variant=var, reset_dy=True)
            dev_c = _evaluate_r8_candidate(
                pipe, r8_out, x_c,
                calibrated_bones_m=calibrated_bones_m,
                segment_mask=eff_mask,
                scan_base_ctx=scan_base_ctx,
                p8_fast_cache=p8_fast_cache,
            )
            delta_norm = (dev_c - base_dev) / s2_eff
            table.append({
                "scope": "body",
                "cut": f"dy_reset:{s}",
                "kind": "dy_trap",
                "variant": var,
                "slots": [s],
                "cand_dev": dev_c,
                "delta_dev_norm": delta_norm,
                "x_cand": x_c,
            })

    if not math.isfinite(body_cut_delta):
        body_cut_delta = float("nan")
    return base_dev, s2_eff, table, body_cut_delta, top2_tested


def _scan_arm_candidates(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    r9_out: dict[str, Any] | None,
    *,
    calibrated_bones_m: dict[str, float] | None,
    segment_mask: dict[str, np.ndarray] | None,
) -> tuple[dict[str, float], dict[str, float], list[dict[str, Any]], int]:
    base_devs: dict[str, float] = {}
    s2_effs: dict[str, float] = {}
    table: list[dict[str, Any]] = []
    top2_tested = 0
    if r9_out is None:
        return base_devs, s2_effs, table, top2_tested

    eff_mask = segment_mask if _has_active_segment_mask(segment_mask) else None
    fk_shared = compute_body_fk(pipe, r8_out) if eff_mask is not None else None

    for side in ("L", "R"):
        a = r9_out.get(side)
        if not a or not a.get("solved", False):
            continue
        ua_slot = a["ua_slot"]
        if eff_mask is None:
            scan_arm_ctx = a.get("state_meta", {}).get("ctx")
        else:
            built_ctx = build_r9_eval_ctx(
                pipe, r8_out, side, a,
                calibrated_bones_m=calibrated_bones_m,
                segment_mask=eff_mask,
                fk=fk_shared,
            )
            scan_arm_ctx = None if isinstance(built_ctx, str) else built_ctx
        base_res = evaluate_r9_residuals(
            pipe, r8_out, side, a,
            calibrated_bones_m=calibrated_bones_m,
            segment_mask=None if scan_arm_ctx is not None else eff_mask,
            refresh_frozen_weights=True,
            cached_ctx=_shallow_clone_ctx(scan_arm_ctx, _R9_FROZEN_KEYS),
        )
        n_p = int(a["state_meta"]["n_params"])
        b_dev, _, _, s2_e = _compute_data_stats(base_res, n_p)
        base_devs[side] = b_dev
        s2_effs[side] = s2_e

        for var in ("A", "B"):
            x_c = _make_r9_perturbed_vector(a, variant=var)
            dev_c = _evaluate_r9_candidate(
                pipe, r8_out, side, a, x_c,
                calibrated_bones_m=calibrated_bones_m,
                segment_mask=eff_mask,
                scan_base_ctx=scan_arm_ctx,
            )
            table.append({
                "scope": f"arm_{side}",
                "side": side,
                "cut": f"single:{ua_slot}",
                "kind": "z2_flip",
                "variant": var,
                "slots": [ua_slot],
                "cand_dev": dev_c,
                "delta_dev_norm": (dev_c - b_dev) / s2_e,
                "x_cand": x_c,
            })

        alt_rad = _extract_top2_alt_rad(pipe, ua_slot, float(a["phi_rad"]))
        if alt_rad is not None:
            top2_tested += 1
            for var in ("A", "B"):
                x_c = _make_r9_perturbed_vector(a, variant=var, phi_override_rad=alt_rad)
                dev_c = _evaluate_r9_candidate(
                    pipe, r8_out, side, a, x_c,
                    calibrated_bones_m=calibrated_bones_m,
                    segment_mask=eff_mask,
                    scan_base_ctx=scan_arm_ctx,
                )
                table.append({
                    "scope": f"arm_{side}",
                    "side": side,
                    "cut": f"top2:{ua_slot}",
                    "kind": "top2_s1",
                    "variant": var,
                    "slots": [ua_slot],
                    "alt_deg": round(alt_rad * _RAD2DEG, 2),
                    "cand_dev": dev_c,
                    "delta_dev_norm": (dev_c - b_dev) / s2_e,
                    "x_cand": x_c,
                })

        if abs(_wrap_deg(float(a.get("dy_deg", 0.0) or 0.0))) > _DY_OUTLIER_DEG:
            for var in ("dy_keep_phi", "dy_flip_A", "dy_flip_B"):
                x_c = _make_r9_perturbed_vector(a, variant=var, reset_dy=True)
                dev_c = _evaluate_r9_candidate(
                    pipe, r8_out, side, a, x_c,
                    calibrated_bones_m=calibrated_bones_m,
                    segment_mask=eff_mask,
                    scan_base_ctx=scan_arm_ctx,
                )
                table.append({
                    "scope": f"arm_{side}",
                    "side": side,
                    "cut": f"dy_reset:{ua_slot}",
                    "kind": "dy_trap",
                    "variant": var,
                    "slots": [ua_slot],
                    "cand_dev": dev_c,
                    "delta_dev_norm": (dev_c - b_dev) / s2_e,
                    "x_cand": x_c,
                })

    return base_devs, s2_effs, table, top2_tested


def _strip_x_cand(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in table:
        clean = {k: v for k, v in row.items() if k != "x_cand"}
        for k in ("cand_dev", "delta_dev_norm"):
            if k in clean and isinstance(clean[k], float) and math.isfinite(clean[k]):
                clean[k] = round(clean[k], 4)
        out.append(clean)
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_r11_flip_check(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    r9_out: dict[str, Any] | None = None,
    *,
    calibrated_bones_m: dict[str, float] | None = None,
    segment_mask: dict[str, np.ndarray] | None = None,
    max_escapes: int = 2,
    delta_dev_thresh: float = 4.0,
    confirm_dev_thresh: float = 0.5,
    do_repolish: bool = True,
) -> dict[str, Any]:
    """Run Stage R11 Z_2 / bodyMask / top2-S^1 / dy-trap check & iterative escape."""
    t0 = time.perf_counter()
    cur_r8 = r8_out
    cur_r9 = r9_out
    escapes: list[dict[str, Any]] = []

    # Respect frozen bones if caller passed calibrated_bones_m=None on an AM r8_out
    eff_cal_bones = calibrated_bones_m
    if eff_cal_bones is None and cur_r8.get("lock_cal_bones", False):
        eff_cal_bones = cur_r8.get("bones_m")

    r8_opts = cur_r8.get("options", {})
    r9_opts = cur_r9.get("options", {}) if cur_r9 is not None else {}

    eff_seg_mask = segment_mask if _has_active_segment_mask(segment_mask) else None

    # 1. Iterative sequential escape loop (body first, then arms) up to max_escapes
    n_iter = 0
    last_body_scan: tuple[float, float, list[dict[str, Any]], float, int] | None = None
    last_arm_scan: tuple[dict[str, float], dict[str, float], list[dict[str, Any]], int] | None = None
    while n_iter < max(0, int(max_escapes)):
        last_body_scan = _scan_body_candidates(
            pipe, cur_r8,
            calibrated_bones_m=eff_cal_bones,
            segment_mask=eff_seg_mask,
        )
        base_dev, s2_eff, body_table, _, _ = last_body_scan
        last_arm_scan = None
        # Note: delta_dev_norm = (cand_dev - base_dev) / s2_eff; improvement is -delta_dev_norm > delta_dev_thresh
        best_body = min(body_table, key=lambda d: d["delta_dev_norm"]) if body_table else None
        best_body_gain = (-best_body["delta_dev_norm"]) if best_body is not None else -float("inf")

        if best_body is not None and best_body_gain > delta_dev_thresh:
            seed_vec = best_body["x_cand"]
            if do_repolish:
                init_st = _r8_init_state_from_vec(cur_r8, seed_vec)
                if cur_r8.get("floor_enforced_zero", False):
                    init_st["floor_enforced_zero"] = True
                    init_st["raw_y_floor_m"] = float(cur_r8.get("raw_y_floor_m", 0.0))
                    init_st["free_eye_height_m"] = float(cur_r8.get("free_eye_height_m", cur_r8.get("eye_height_m", 0.0)))
                cand_r8 = run_r8_body_legs_solve(
                    pipe,
                    calibrated_bones_m=eff_cal_bones,
                    segment_mask=eff_seg_mask,
                    init_state=init_st,
                    **dict(r8_opts),
                )
                cand_use_svf_unif, cand_use_p8_legs = _r8_uses_v32_p8_parity(cand_r8)
                cand_base_ctx = cand_r8.get("state_meta", {}).get("ctx") if eff_seg_mask is None else None
                if cand_base_ctx is None:
                    cand_base_ctx = build_r8_eval_ctx(
                        pipe,
                        cand_r8,
                        calibrated_bones_m=eff_cal_bones,
                        segment_mask=eff_seg_mask,
                    )
                cand_p8_cache = build_p8_fast_scan_cache(cand_base_ctx) if cand_use_p8_legs else None
                cand_dev, _, _, _ = _eval_r8_stats_with_p8(
                    pipe,
                    cand_r8,
                    np.asarray(cand_r8["state_vector"], dtype=np.float64),
                    calibrated_bones_m=eff_cal_bones,
                    scan_base_ctx=cand_base_ctx,
                    use_svf_unif=cand_use_svf_unif,
                    use_p8_legs=cand_use_p8_legs,
                    p8_fast_cache=cand_p8_cache,
                )
                final_gain = (base_dev - cand_dev) / s2_eff
                if final_gain > confirm_dev_thresh:
                    cur_r8 = cand_r8
                    if cur_r9 is not None:
                        cur_r9 = run_r9_arms_solve(
                            pipe, cur_r8,
                            calibrated_bones_m=eff_cal_bones,
                            segment_mask=eff_seg_mask,
                            **dict(r9_opts),
                        )
                    escapes.append({
                        "iter": n_iter,
                        "scope": "body",
                        "cut": best_body["cut"],
                        "kind": best_body["kind"],
                        "variant": best_body["variant"],
                        "slots": list(best_body["slots"]),
                        "seed_gain_norm": round(best_body_gain, 4),
                        "final_gain_norm": round(final_gain, 4),
                        "repolished": True,
                        "accepted": True,
                    })
                    last_body_scan = None
                    last_arm_scan = None
                    n_iter += 1
                    continue
                else:
                    # Reject false re-polish and stop body escape loop
                    escapes.append({
                        "iter": n_iter,
                        "scope": "body",
                        "cut": best_body["cut"],
                        "kind": best_body["kind"],
                        "variant": best_body["variant"],
                        "slots": list(best_body["slots"]),
                        "seed_gain_norm": round(best_body_gain, 4),
                        "final_gain_norm": round(final_gain, 4),
                        "repolished": True,
                        "accepted": False,
                    })
                    break
            else:
                # Non-repolish mode: accept seed state directly
                cur_r8 = dict(cur_r8)
                cur_r8.update(_r8_init_state_from_vec(cur_r8, seed_vec))
                escapes.append({
                    "iter": n_iter,
                    "scope": "body",
                    "cut": best_body["cut"],
                    "kind": best_body["kind"],
                    "variant": best_body["variant"],
                    "slots": list(best_body["slots"]),
                    "seed_gain_norm": round(best_body_gain, 4),
                    "final_gain_norm": round(best_body_gain, 4),
                    "repolished": False,
                    "accepted": True,
                })
                last_body_scan = None
                last_arm_scan = None
                n_iter += 1
                continue

        # Check arms if no body escape fired
        arm_accepted = False
        if cur_r9 is not None:
            last_arm_scan = _scan_arm_candidates(
                pipe, cur_r8, cur_r9,
                calibrated_bones_m=eff_cal_bones,
                segment_mask=eff_seg_mask,
            )
            arm_bdevs, arm_s2s, arm_table, _ = last_arm_scan
            best_arm = min(arm_table, key=lambda d: d["delta_dev_norm"]) if arm_table else None
            best_arm_gain = (-best_arm["delta_dev_norm"]) if best_arm is not None else -float("inf")
            if best_arm is not None and best_arm_gain > delta_dev_thresh:
                side = best_arm["side"]
                seed_a = _r9_init_state_from_vec(cur_r9[side], best_arm["x_cand"])
                if do_repolish:
                    cand_r9 = run_r9_arms_solve(
                        pipe, cur_r8,
                        calibrated_bones_m=eff_cal_bones,
                        segment_mask=eff_seg_mask,
                        init_state={side: seed_a},
                        **dict(r9_opts),
                    )
                    ca = cand_r9[side]
                    if ca.get("solved", False):
                        cres = evaluate_r9_residuals(
                            pipe, cur_r8, side, ca,
                            calibrated_bones_m=eff_cal_bones,
                            segment_mask=eff_seg_mask,
                            refresh_frozen_weights=True,
                            cached_ctx=_shallow_clone_ctx(ca.get("state_meta", {}).get("ctx"), _R9_FROZEN_KEYS)
                            if eff_seg_mask is None else None,
                        )
                        c_dev, _, _, _ = _compute_data_stats(cres, int(ca["state_meta"]["n_params"]))
                        f_gain = (arm_bdevs[side] - c_dev) / arm_s2s[side]
                        if f_gain > confirm_dev_thresh:
                            cur_r9 = dict(cur_r9)
                            cur_r9["arms"] = dict(cur_r9["arms"])
                            cur_r9["arms"][side] = ca
                            cur_r9[side] = ca
                            escapes.append({
                                "iter": n_iter,
                                "scope": f"arm_{side}",
                                "cut": best_arm["cut"],
                                "kind": best_arm["kind"],
                                "variant": best_arm["variant"],
                                "slots": list(best_arm["slots"]),
                                "seed_gain_norm": round(best_arm_gain, 4),
                                "final_gain_norm": round(f_gain, 4),
                                "repolished": True,
                                "accepted": True,
                            })
                            last_body_scan = None
                            last_arm_scan = None
                            n_iter += 1
                            arm_accepted = True
                            continue
                if not arm_accepted:
                    escapes.append({
                        "iter": n_iter,
                        "scope": f"arm_{side}",
                        "cut": best_arm["cut"],
                        "kind": best_arm["kind"],
                        "variant": best_arm["variant"],
                        "slots": list(best_arm["slots"]),
                        "seed_gain_norm": round(best_arm_gain, 4),
                        "final_gain_norm": float("nan"),
                        "repolished": bool(do_repolish),
                        "accepted": False,
                    })
        if not arm_accepted:
            break

    # 2. Final post-escape audit using the EXACT SAME unified Cauchy data deviance
    # Reuse Step-1 scan results verbatim when (cur_r8, cur_r9) did not change.
    if last_body_scan is not None:
        base_dev, s2_eff, body_table, body_cut_delta, top2_body = last_body_scan
    else:
        base_dev, s2_eff, body_table, body_cut_delta, top2_body = _scan_body_candidates(
            pipe, cur_r8,
            calibrated_bones_m=eff_cal_bones,
            segment_mask=eff_seg_mask,
        )
    if last_arm_scan is not None:
        arm_bdevs, arm_s2s, arm_table, top2_arm = last_arm_scan
    else:
        arm_bdevs, arm_s2s, arm_table, top2_arm = _scan_arm_candidates(
            pipe, cur_r8, cur_r9,
            calibrated_bones_m=eff_cal_bones,
            segment_mask=eff_seg_mask,
        )
    all_table = body_table + arm_table
    top2_tested = top2_body + top2_arm

    # 3. Minimum flip delta per slot across every cut containing that slot
    all_slots: list[str] = list(cur_r8.get("active_imus", []))
    if cur_r9 is not None:
        for side in ("L", "R"):
            a = cur_r9.get(side)
            if a and a.get("solved", False) and a["ua_slot"] not in all_slots:
                all_slots.append(a["ua_slot"])

    min_flip_delta_by_slot: dict[str, float] = {s: float("inf") for s in all_slots}
    for row in all_table:
        # Ambiguity margin tests Z_2 flips (and bodyMask) & distinct S^1 basins;
        # dy_trap candidates are reported in candidates_table / dy_outlier_slots.
        if row["kind"] not in ("z2_flip", "top2_s1"):
            continue
        dn = float(row["delta_dev_norm"])
        for s in row["slots"]:
            if s in min_flip_delta_by_slot and dn < min_flip_delta_by_slot[s]:
                min_flip_delta_by_slot[s] = dn

    # 4. Anatomical flexion-polarity check on settled FK
    flex_pol = _compute_flexion_polarity(pipe, cur_r8, cur_r9, segment_mask=eff_seg_mask)

    # 5. Honest z2_ambiguous flags (forces local_s2s_obs = False in R12)
    z2_ambiguous: dict[str, bool] = {}
    for s in all_slots:
        md = min_flip_delta_by_slot[s]
        pol_ok = bool(flex_pol["per_slot"].get(s, {}).get("ok", True))
        amb = (not math.isfinite(md)) or (md < delta_dev_thresh) or (not pol_ok)
        z2_ambiguous[s] = bool(amb)
    z2_ambiguous_slots = [s for s in all_slots if z2_ambiguous[s]]

    # 6. dy 180-deg trap sanity flag
    dy_outlier_slots = _find_dy_outliers(cur_r8, cur_r9)

    n_accepted = sum(1 for e in escapes if e.get("accepted", False))
    min_flip_clean = {
        s: (round(v, 4) if math.isfinite(v) else None)
        for s, v in min_flip_delta_by_slot.items()
    }
    wall_s = time.perf_counter() - t0

    return {
        "r8_out": cur_r8,
        "r9_out": cur_r9,
        "escapes": escapes,
        "n_escapes": int(n_accepted),
        "candidates_table": _strip_x_cand(all_table),
        "base_dev_norm": round(base_dev / s2_eff, 4),
        "base_dev_raw": round(base_dev, 4),
        "s2_eff": round(s2_eff, 4),
        "arm_base_dev_norm": {k: round(arm_bdevs[k] / arm_s2s[k], 4) for k in arm_bdevs},
        "arm_s2_eff": {k: round(v, 4) for k, v in arm_s2s.items()},
        "min_flip_delta_by_slot": min_flip_clean,
        "flexion_polarity": flex_pol,
        "z2_ambiguous": z2_ambiguous,
        "z2_ambiguous_slots": z2_ambiguous_slots,
        "dy_outlier_slots": dy_outlier_slots,
        "body_cut_delta": round(body_cut_delta, 4) if math.isfinite(body_cut_delta) else None,
        "top2_tested": int(top2_tested),
        "wall_s": round(wall_s, 3),
    }
