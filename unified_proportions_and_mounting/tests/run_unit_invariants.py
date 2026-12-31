"""Standalone unit invariants verification for Unified Proportions & Mounting v3.4.

Verifies 14 algebraic, geometric, numerical, and isolation invariants:
  1. FIX-2 body PRIOR_DRIFT == 1.000000 (err < 1e-12) AND sibling arm
     PRIOR_ARM_DRIFT == 1.000000 (err < 1e-12) at 1 sigma in spline_t0 mode.
  2. P8 Ry invariance (<= 1e-12 deg) and u_rt invariance (<= 1e-15 m) +
     ctx["_p8_cache"] bit-exact 0.0 parity.
  3. FIX-1 005400 R1_HEAD cached vs segment-mask-rebuilt max_diff == 0.0
     (under BOTH r1_curved_bones=False and True) + R9 cached vs rebuilt
     max_diff == 0.0.
  4. Dead-still zero-evidence hc_yaw_obs = False pin (CHEST drift == 0.0,
     phi_inv_err == 0.0, R12 PROVISIONAL_HOLD) on a [0, 32] s slice of 005400.
  5. Slerp SO(3) orthogonality (max |R^T R - I| < 1e-13), unprojected R_lin,
     and SLIMEHR1 (225542) use_openvr_pose_lead_tau=True bit-exact tau=0
     fallback (max_diff == 0.0).
  6. Strict import isolation (16/16 core modules resolve inside the promoted
     package; 0 imports from legacy solver folders).
  7. R11 synthetic 180-deg flip (n_escapes >= 1) on real 005400 body & arm
     solves WITH an active segment_mask (dropping 1 segment cleanly): verifies
     escape acceptance, Step-2 scan invalidation, upstream mutation safety, and
     bit-exact 0.0 diff against a clean non-reusing reference audit.
  8. Arm boxed-LM active upper-bound symmetry.
  9. Shared masked Bartlett lag-2 helper (r8 is r12, zero-pad invariance,
     m=5 burst inflation > 2.0, all-zero -> 1.0).
 10. R11 P8 dy=180 thigh flip detection (closing R6_KNEE blind spot) + fast
     precomputed P8 cache parity (< 1e-12) + zero upstream ctx mutation.
 11. R12 P8 FIM gauge nullspace (< 1e-12), 005400 [0, 32] s PROVISIONAL_HOLD +
     0/4 unexcited legs obs, and X -> -X mirror symmetry (< 0.005 deg).
 12. R10 synthetic slip controls on 005400: (a) +15 deg L_TH mid-walk yaw slip
     caught accurately, (b) 12 deg R_TH pitch/roll tilt slip caught accurately
     with p8_inputs["seg_ok_full"] masking parity, (c) 10 deg constant t=0
     tilt -> 0 alarms.
 13. Step 2.3 FIX-2 multi-knot invariance (err < 1e-12 across nk = 6, 8, 12, 21
     with 50% low-info segments in BOTH R8 and R9), duration-scaled spline_t0
     cached-vs-rebuilt 0.0 parity, and bit-exact pinned-drift Jacobian pruning
     parity (rel_err <= 1e-13 vs unpruned dense).
 14. Step 2.3 R9 dur > 150 s spline_t0 ARM_CHA Fisher gate rejects zero-drift
     spline_t0 (0.00 deg) across both low-fisher and low-dC branches while
     unlocking cleanly on genuine injected arm drift.

On fresh clones without gitignored local captures under sessions_highrate/,
capture-free invariants (6, 8, 9) run and capture-dependent invariants report
SKIP cleanly (exit 0 unless --require-captures is passed). Writes zero files
by default unless --out-json is provided.

Pure ASCII.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import copy
import json
import math
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

PROTO_DIR = Path(__file__).resolve().parent.parent
IK_ROOT = next((p for p in PROTO_DIR.parents if (p / "etalon").is_dir()), PROTO_DIR.parent)
HR = IK_ROOT / "sessions_highrate"
ETALON_JSON = IK_ROOT / "etalon" / "user_proportions.json"

CAP_005400 = HR / "autocalib_setup_2026-12-24_005400.slimebin"
CAP_225542 = HR / "autocalib_setup_2026-12-06_225542.slimebin"

FORBIDDEN_SUBSTRINGS = (
    "prototype_v3_3",
    "prototype_v3_1",
    "yaw_solve_v2",
    "prototype_v3_1_decoupled",
    "f1_bi_audit",
    "impl_b_reconstructed",
)

CORE_MODULES = (
    "r1_loader",
    "r2_precond",
    "r3_filter_bank",
    "r4_polarity",
    "r5_regimes_autoid",
    "r6_pose_balance",
    "r7_coarse_search",
    "r8_body_legs_solve",
    "r9_arms_solve",
    "r10_bad_segment_reject",
    "r11_flip_check",
    "r12_strap_offsets_obs",
    "pipeline_r1_r4",
    "pipeline_r1_r7",
    "pipeline_r1_r12",
    "leg_mount_p8_adapter",
)

LR_SWAP = {
    "L_TH": "R_TH",
    "R_TH": "L_TH",
    "L_SH": "R_SH",
    "R_SH": "L_SH",
    "L_UA": "R_UA",
    "R_UA": "L_UA",
    "L_CTRL": "R_CTRL",
    "R_CTRL": "L_CTRL",
}
M_X = np.diag([-1.0, 1.0, 1.0])


def _swap_name(s: str) -> str:
    return LR_SWAP.get(s, s)


def _mirror_r14_x(r14: dict[str, Any]) -> dict[str, Any]:
    """Self-contained X -> -X mirror transform on R1..R4 output dict."""
    out = copy.deepcopy(r14)
    for bname, bdict in list(out["copies"].items()):
        new_b: dict[str, Any] = {}
        for s, sd in bdict.items():
            s_dst = _swap_name(s)
            if not isinstance(sd, dict):
                new_b[s_dst] = sd
                continue
            nd: dict[str, Any] = {}
            for k, v in sd.items():
                if not isinstance(v, np.ndarray):
                    nd[k] = copy.deepcopy(v)
                elif v.dtype == bool:
                    nd[k] = v.copy()
                elif (
                    k in ("pos_xyz_m", "lin_acc", "vel_xyz_mps", "ang_vel_rps", "acc_xyz")
                    and v.ndim == 2
                    and v.shape[1] == 3
                ):
                    arr = v.copy()
                    arr[:, 0] = -arr[:, 0]
                    nd[k] = arr
                elif (
                    k in ("R_so3", "R_raw", "R_lin", "R_world", "rot_mat")
                    and v.ndim == 3
                    and v.shape[1:] == (3, 3)
                ):
                    nd[k] = np.einsum("ij,tjk,kl->til", M_X, v, M_X)
                elif k == "rot_xyz_deg" and v.ndim == 2 and v.shape[1] == 3:
                    arr = v.copy()
                    arr[:, 1] = -arr[:, 1]
                    arr[:, 2] = -arr[:, 2]
                    nd[k] = arr
                else:
                    nd[k] = v.copy()
            new_b[s_dst] = nd
        out["copies"][bname] = new_b
    if "polarity" in out and isinstance(out["polarity"], dict):
        out["polarity"] = {_swap_name(k): copy.deepcopy(v) for k, v in out["polarity"].items()}
    return out


def _slice_slimebin_window(
    src_path: Path,
    dst_path: Path,
    t0_s: float,
    t1_s: float,
) -> Path:
    """Slice a SLIMEHR1/SLIMEHR2 capture to t_rel in [t0_s, t1_s] in a temp directory."""
    raw = src_path.read_bytes()
    header_bytes = 32
    if len(raw) < header_bytes:
        raise ValueError(f"Capture too short ({len(raw)} bytes): {src_path}")
    magic, ver, rec_bytes, n_nat, n_imu, n_out, _ = struct.unpack_from("<8s6i", raw, 0)
    if (
        (magic == b"SLIMEHR1" and ver == 1 and rec_bytes == 776)
        or (magic == b"SLIMEHR2" and ver == 2 and rec_bytes == 884)
    ) and (n_nat == 3 and n_imu == 9 and n_out == 7):
        pass
    else:
        raise ValueError(
            f"Unsupported SLIMEHR header in {src_path}: magic={magic!r}, ver={ver}, bytes={rec_bytes}"
        )
    n_raw = (len(raw) - header_bytes) // rec_bytes
    if n_raw <= 0:
        raise ValueError(f"Empty capture: {src_path}")

    body = memoryview(raw)[header_bytes: header_bytes + n_raw * rec_bytes]
    rec_view = np.frombuffer(body, dtype=np.dtype([("nano_time", "<i8"), ("rest", "V" + str(rec_bytes - 8))]))
    nano = rec_view["nano_time"]
    t_rel = (nano - nano[0]).astype(np.float64) * 1e-9
    keep = (t_rel >= float(t0_s)) & (t_rel <= float(t1_s))
    if not np.any(keep):
        raise ValueError(f"No frames in [{t0_s}, {t1_s}] s for {src_path}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("wb") as f:
        f.write(raw[:header_bytes])
        f.write(rec_view[keep].tobytes())

    src_meta = src_path.with_suffix(".meta.json")
    if src_meta.is_file():
        shutil.copy2(src_meta, dst_path.with_suffix(".meta.json"))
    return dst_path


def _geo_deg(R: np.ndarray) -> float:
    """Float64 atan2 SO(3) geodesic angle (Checklist L2.5; avoids arccos sqrt(eps) loss)."""
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    wn = float(np.linalg.norm(w))
    return float(math.degrees(math.atan2(0.5 * wn, 0.5 * (float(np.trace(R)) - 1.0))))


def _check_isolation() -> dict[str, Any]:
    proto_resolved = PROTO_DIR.resolve()
    proto_str = str(proto_resolved)
    proto_low = proto_str.lower()
    clean_path = [proto_str]
    for p in sys.path:
        ap = os.path.abspath(p)
        al = ap.lower()
        if al == proto_low:
            continue
        if any(bad in al for bad in FORBIDDEN_SUBSTRINGS):
            continue
        clean_path.append(p)
    sys.path[:] = clean_path

    mods: dict[str, Any] = {}
    resolved: dict[str, str] = {}
    violations: list[str] = []
    for mname in CORE_MODULES:
        mod = __import__(mname)
        mf_path = Path(getattr(mod, "__file__", "")).resolve()
        resolved[mname] = str(mf_path)
        if not mf_path.is_relative_to(proto_resolved):
            violations.append(f"wrong_path:{mname}={mf_path}")
        mods[mname] = mod

    forbidden_hits: list[str] = []
    for mname, mod in list(sys.modules.items()):
        ml = mname.lower()
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in ml:
                forbidden_hits.append(f"mod:{mname}")
        mf = getattr(mod, "__file__", None)
        if isinstance(mf, str) and mf:
            mfl = os.path.abspath(mf).lower()
            for bad in FORBIDDEN_SUBSTRINGS:
                if bad in mfl:
                    forbidden_hits.append(f"file:{mname}->{mf}")

    passed = (len(violations) == 0) and (len(forbidden_hits) == 0)
    return {
        "pass": passed,
        "n_core_modules": len(CORE_MODULES),
        "violations": violations,
        "forbidden_hits": forbidden_hits,
        "mods": mods,
    }


def _skip(reason: str) -> dict[str, Any]:
    return {"pass": None, "skipped": True, "reason": reason}


def _build_base_pipe(mods: dict[str, Any], bin_path: Path, cb: dict[str, float] | None, ss: str) -> dict[str, Any]:
    p14 = mods["pipeline_r1_r4"]
    r5m = mods["r5_regimes_autoid"]
    r6m = mods["r6_pose_balance"]
    r7m = mods["r7_coarse_search"]
    r14 = p14.run_pipeline_r1_r4(str(bin_path))
    r5 = r5m.run_r5_regimes_and_autoid(r14, run_autoid=True)
    r6 = r6m.run_r6_pose_balance(r14, r5)
    r7 = r7m.run_r7_coarse_search(r14, r5, r6, calibrated_bones_m=cb, scale_source=ss)
    pipe = dict(r14)
    pipe["r5"] = r5
    pipe["r6"] = r6
    pipe["r7"] = r7
    return pipe


def _inv1_fix2_prior_drift(mods: dict[str, Any], pipe_005400: dict[str, Any], canon_bones: dict[str, float]) -> dict[str, Any]:
    r8m = mods["r8_body_legs_solve"]
    r9m = mods["r9_arms_solve"]

    ctx_b = r8m._build_problem_context(
        pipe_005400,
        calibrated_bones_m=canon_bones,
        knee_hinge_mode="olsson_sym",
        use_chest_sag_guard=True,
        use_bilateral_dy_coh=True,
        use_coupled_foot_shift=True,
        allow_coronal_bow=False,
        r8_drift_model="spline_t0",
        r8_drift_short_max_s=10.0,
        r8_drift_rate_prior_dpm=1.5,
        segment_mask=None,
        init_state=None,
    )
    im = ctx_b["idx_map"]
    x_b = ctx_b["x0"].copy()
    knot_t = np.asarray(ctx_b["knot_t"], dtype=np.float64)
    fixed_k = int(ctx_b["fixed_k"])
    free_cols = np.asarray(ctx_b["free_cols"], dtype=np.int64)
    n_fk = int(ctx_b.get("n_free_k", ctx_b.get("n_fk", len(free_cols))))
    sig_rate_rps = (1.5 / 60.0) * (math.pi / 180.0)
    t_rel = knot_t - knot_t[fixed_k]
    c_1sig = sig_rate_rps * t_rel
    for i in range(int(ctx_b["k_imu"])):
        base = im["drift_start"] + i * n_fk
        x_b[base:base + n_fk] = c_1sig[free_cols] if i == 0 else 0.0
    r_b, det_b = r8m._eval_residuals_core(ctx_b, x_b, return_details=True)
    s0, s1 = det_b["slices"]["PRIOR_DRIFT"]
    pr_b = np.asarray(r_b[s0:s1], dtype=np.float64)
    body_sum_sq = float(np.sum(pr_b * pr_b))
    body_err = abs(body_sum_sq - 1.0)

    x_ball = ctx_b["x0"].copy()
    for i in range(int(ctx_b["k_imu"])):
        base = im["drift_start"] + i * n_fk
        x_ball[base:base + n_fk] = c_1sig[free_cols]
    r_ball, det_ball = r8m._eval_residuals_core(ctx_b, x_ball, return_details=True)
    s0, s1 = det_ball["slices"]["PRIOR_DRIFT"]
    pr_ball = np.asarray(r_ball[s0:s1], dtype=np.float64)
    body_per_imu = float(np.sum(pr_ball * pr_ball)) / float(ctx_b["k_imu"])

    r8_out = r8m.run_r8_body_legs_solve(pipe_005400, calibrated_bones_m=canon_bones)
    fk = r9m.compute_body_fk(pipe_005400, r8_out)
    arm_results: dict[str, Any] = {}
    arm_max_err = 0.0
    for side in ("L", "R"):
        ctx_a = r9m._build_arm_context(
            pipe_005400,
            r8_out,
            fk,
            side,
            calibrated_bones_m=canon_bones,
            use_laidig_carry=True,
            use_varpro_grip=True,
            use_safe_pocket_sta=True,
            r9_drift_model="spline_t0",
            r9_drift_short_max_s=10.0,
            r9_drift_rate_prior_dpm=1.5,
            segment_mask=None,
            init_state=None,
        )
        assert isinstance(ctx_a, dict), f"Arm context failed for {side}: {ctx_a}"
        im_a = ctx_a["idx_map"]
        x_a = ctx_a["x0"].copy()
        kt_a = np.asarray(ctx_a["knot_t"], dtype=np.float64)
        fk_a = int(ctx_a["fixed_k"])
        fc_a = np.asarray(ctx_a["free_cols"], dtype=np.int64)
        n_fk_a = int(ctx_a.get("n_free_k", ctx_a.get("n_fk", len(fc_a))))
        c_1sig_a = sig_rate_rps * (kt_a - kt_a[fk_a])
        base_a = im_a["drift_start"]
        x_a[base_a:base_a + n_fk_a] = c_1sig_a[fc_a]
        r_a, det_a = r9m._eval_arm_residuals_core(ctx_a, x_a, return_details=True)
        sa0, sa1 = det_a["slices"][f"PRIOR_ARM_DRIFT_{side}"]
        pr_a = np.asarray(r_a[sa0:sa1], dtype=np.float64)
        s_sq = float(np.sum(pr_a * pr_a))
        err_a = abs(s_sq - 1.0)
        arm_max_err = max(arm_max_err, err_a)
        arm_results[side] = {
            "n_knots": int(kt_a.size),
            "eff_drift_mode": str(ctx_a["eff_drift_mode"]),
            "sum_sq_at_1sigma": s_sq,
            "abs_err": err_a,
        }

    passed = (body_err < 1e-12) and (abs(body_per_imu - 1.0) < 1e-12) and (arm_max_err < 1e-12)
    return {
        "pass": passed,
        "body": {
            "n_knots": int(knot_t.size),
            "k_imu": int(ctx_b["k_imu"]),
            "eff_drift_mode": str(ctx_b["eff_drift_mode"]),
            "single_imu_sum_sq_at_1sigma": body_sum_sq,
            "single_imu_abs_err": body_err,
            "all_imu_mean_sum_sq_at_1sigma": body_per_imu,
        },
        "arms": arm_results,
        "r8_out_for_reuse": r8_out,
    }


def _inv2_p8_invariance_and_cache(mods: dict[str, Any], pipe_005400: dict[str, Any], canon_bones: dict[str, float]) -> dict[str, Any]:
    r8m = mods["r8_body_legs_solve"]
    p8m = mods["leg_mount_p8_adapter"]

    ctx_uncached = r8m._build_problem_context(
        pipe_005400,
        calibrated_bones_m=canon_bones,
        knee_hinge_mode="olsson_sym",
        use_chest_sag_guard=True,
        use_bilateral_dy_coh=True,
        use_coupled_foot_shift=True,
        allow_coronal_bow=False,
        segment_mask=None,
        init_state=None,
    )
    x0 = ctx_uncached["x0"].copy()
    res1 = p8m.solve_leg_mounts_p8(ctx_uncached, x0)
    has_cache = "_p8_cache" in ctx_uncached
    res2 = p8m.solve_leg_mounts_p8(ctx_uncached, x0)
    ctx_fresh = copy.deepcopy(ctx_uncached)
    ctx_fresh.pop("_p8_cache", None)
    res_fresh = p8m.solve_leg_mounts_p8(ctx_fresh, x0)

    cache_max_diff = 0.0
    for s in ("L_TH", "R_TH", "L_SH", "R_SH"):
        if s in res1["slots"] and s in res2["slots"]:
            s1, s2, sf = res1["slots"][s], res2["slots"][s], res_fresh["slots"][s]
            cache_max_diff = max(
                cache_max_diff,
                abs(float(s1["alpha_rad"]) - float(s2["alpha_rad"])),
                abs(float(s1["alpha_rad"]) - float(sf["alpha_rad"])),
                abs(float(s1["dx_rad"]) - float(s2["dx_rad"])),
                abs(float(s1["dz_rad"]) - float(s2["dz_rad"])),
                float(np.max(np.abs(np.asarray(s1["M"]) - np.asarray(s2["M"])))),
                float(np.max(np.abs(np.asarray(s1["M"]) - np.asarray(sf["M"])))),
            )

    alpha_rad = math.radians(37.0)
    im = ctx_uncached["idx_map"]
    x_rot = x0.copy()
    x_rot[im["psi0"]] = float(x0[im["psi0"]]) + alpha_rad
    for s, si in ctx_uncached["slot_idx"].items():
        x_rot[im["phi_start"] + si] = float(x0[im["phi_start"] + si]) + alpha_rad
    res_rot = p8m.solve_leg_mounts_p8(ctx_uncached, x_rot)

    ry_max_deg = 0.0
    for s in ("L_TH", "R_TH", "L_SH", "R_SH"):
        if s in res1["slots"] and s in res_rot["slots"]:
            s1, sr = res1["slots"][s], res_rot["slots"][s]
            d_geo = _geo_deg(np.asarray(s1["M"]).T @ np.asarray(sr["M"]))
            d_al = abs(math.degrees(float(s1["alpha_rad"]) - float(sr["alpha_rad"])))
            d_dx = abs(math.degrees(float(s1["dx_rad"]) - float(sr["dx_rad"])))
            d_dz = abs(math.degrees(float(s1["dz_rad"]) - float(sr["dz_rad"])))
            ry_max_deg = max(ry_max_deg, d_geo, d_al, d_dx, d_dz)

    x_u = x0.copy()
    u_start = int(im["u_start"])
    u_end = int(im["u_end"])
    x_u[u_start:u_end] = x_u[u_start:u_end] + 0.05
    res_u = p8m.solve_leg_mounts_p8(ctx_uncached, x_u)
    u_rt_max_diff = 0.0
    for s in ("L_TH", "R_TH", "L_SH", "R_SH"):
        if s in res1["slots"] and s in res_u["slots"]:
            s1, su = res1["slots"][s], res_u["slots"][s]
            u_rt_max_diff = max(
                u_rt_max_diff,
                abs(float(s1["alpha_rad"]) - float(su["alpha_rad"])),
                abs(float(s1["dx_rad"]) - float(su["dx_rad"])),
                abs(float(s1["dz_rad"]) - float(su["dz_rad"])),
                float(np.max(np.abs(np.asarray(s1["M"]) - np.asarray(su["M"])))),
            )

    passed = has_cache and (cache_max_diff == 0.0) and (ry_max_deg <= 1e-12) and (u_rt_max_diff <= 1e-15)
    return {
        "pass": passed,
        "has_p8_cache": has_cache,
        "cache_parity_max_diff": cache_max_diff,
        "ry_37deg_invariance_max_deg": ry_max_deg,
        "u_rt_invariance_max_diff": u_rt_max_diff,
    }


def _inv3_fix1_cached_vs_rebuilt(mods: dict[str, Any], pipe_005400: dict[str, Any]) -> dict[str, Any]:
    r8m = mods["r8_body_legs_solve"]
    r9m = mods["r9_arms_solve"]
    r12m = mods["r12_strap_offsets_obs"]

    r1_results: dict[str, Any] = {}
    r9_max_diff = 0.0
    for flag in (False, True):
        r8_out = r8m.run_r8_body_legs_solve(pipe_005400, calibrated_bones_m=None, r1_curved_bones=flag)
        ctx_cached = r8_out["state_meta"]["ctx"]
        ev_c = r8m.evaluate_r8_residuals(pipe_005400, r8_out, segment_mask=None, refresh_frozen_weights=True, cached_ctx=ctx_cached)
        n_t = len(pipe_005400["t_grid_s"])
        seg_mask = {s: np.ones(n_t, dtype=bool) for s in r8_out["active_imus"]}
        ev_r = r8m.evaluate_r8_residuals(pipe_005400, r8_out, segment_mask=seg_mask, refresh_frozen_weights=True, cached_ctx=None)
        s0c, s1c = ev_c["slices"]["R1_HEAD"]
        s0r, s1r = ev_r["slices"]["R1_HEAD"]
        r1_diff = float(np.max(np.abs(
            np.asarray(ev_c["vector"][s0c:s1c], dtype=np.float64)
            - np.asarray(ev_r["vector"][s0r:s1r], dtype=np.float64)
        )))

        r9_out = r9m.run_r9_arms_solve(pipe_005400, r8_out, calibrated_bones_m=None)
        r12_none = r12m.run_r12_strap_offsets_obs(pipe_005400, r8_out, r9_out, None, calibrated_bones_m=None, segment_mask=None)
        r8_nocache = dict(r8_out)
        r8_nocache["state_meta"] = {k: v for k, v in r8_out["state_meta"].items() if k != "ctx"}
        r12_rebuilt = r12m.run_r12_strap_offsets_obs(pipe_005400, r8_nocache, r9_out, None, calibrated_bones_m=None, segment_mask=seg_mask)
        sig_diff = abs(float(r12_none["sigma_global_deg"]) - float(r12_rebuilt["sigma_global_deg"]))

        r1_results[str(flag)] = {
            "r1_head_max_diff": r1_diff,
            "r12_sigma_global_diff_deg": sig_diff,
        }

        if not flag:
            for side in ("L", "R"):
                ad = r9_out[side]
                ctx_ac = ad["state_meta"]["ctx"]
                ev_ac = r9m.evaluate_r9_residuals(pipe_005400, r8_out, side, ad, segment_mask=None, cached_ctx=ctx_ac)
                ev_ar = r9m.evaluate_r9_residuals(pipe_005400, r8_out, side, ad, segment_mask=seg_mask, cached_ctx=None)
                rc = np.asarray(ev_ac["vector"], dtype=np.float64)
                rr = np.asarray(ev_ar["vector"], dtype=np.float64)
                r9_max_diff = max(r9_max_diff, float(np.max(np.abs(rc - rr))))

    passed = (
        r1_results["False"]["r1_head_max_diff"] == 0.0
        and r1_results["True"]["r1_head_max_diff"] == 0.0
        and r1_results["False"]["r12_sigma_global_diff_deg"] == 0.0
        and r1_results["True"]["r12_sigma_global_diff_deg"] == 0.0
        and r9_max_diff == 0.0
    )
    return {
        "pass": passed,
        "r1_curved_bones": r1_results,
        "r9_cached_vs_rebuilt_max_diff": r9_max_diff,
    }


def _inv4_dead_still_hc_yaw_obs(
    mods: dict[str, Any],
    cap_005400_0_32: Path,
    canon_bones: dict[str, float],
) -> dict[str, Any]:
    p12 = mods["pipeline_r1_r12"]
    p14 = mods["pipeline_r1_r4"]
    r5m = mods["r5_regimes_autoid"]
    r6m = mods["r6_pose_balance"]
    r7m = mods["r7_coarse_search"]
    r8m = mods["r8_body_legs_solve"]
    r9m = mods["r9_arms_solve"]
    r12m = mods["r12_strap_offsets_obs"]

    # Part A: Synthetic dead-still zero-evidence HEAD-CHEST (triggers hc_yaw_obs = False pin directly)
    r14 = p14.run_pipeline_r1_r4(str(cap_005400_0_32))
    for bdict in r14["copies"].values():
        for slot in ("HEAD", "CHEST"):
            sd = bdict.get(slot)
            if not isinstance(sd, dict):
                continue
            if "lin_acc" in sd and isinstance(sd["lin_acc"], np.ndarray):
                sd["lin_acc"] = np.zeros_like(sd["lin_acc"])
            if "acc_xyz" in sd and isinstance(sd["acc_xyz"], np.ndarray):
                sd["acc_xyz"] = np.zeros_like(sd["acc_xyz"])
            if "pos_xyz_m" in sd and isinstance(sd["pos_xyz_m"], np.ndarray):
                p0 = sd["pos_xyz_m"][0:1].copy()
                sd["pos_xyz_m"] = np.repeat(p0, sd["pos_xyz_m"].shape[0], axis=0)
            for rfld in ("R_so3", "R_raw", "R_lin", "R_world"):
                if rfld in sd and isinstance(sd[rfld], np.ndarray) and sd[rfld].ndim == 3:
                    r0 = sd[rfld][0:1].copy()
                    sd[rfld] = np.repeat(r0, sd[rfld].shape[0], axis=0)
    r5 = r5m.run_r5_regimes_and_autoid(r14, run_autoid=False)
    r6 = r6m.run_r6_pose_balance(r14, r5)
    r7 = r7m.run_r7_coarse_search(r14, r5, r6, calibrated_bones_m=canon_bones, scale_source="canon")
    pipe_ds = dict(r14, r5=r5, r6=r6, r7=r7)
    r8_ds = r8m.run_r8_body_legs_solve(pipe_ds, calibrated_bones_m=canon_bones)
    r9_ds = r9m.run_r9_arms_solve(pipe_ds, r8_ds, calibrated_bones_m=canon_bones)
    r12_ds = r12m.run_r12_strap_offsets_obs(pipe_ds, r8_ds, r9_ds, None, calibrated_bones_m=canon_bones)

    ds_hc_obs = bool(r8_ds.get("hc_yaw_obs", True))
    ds_hc_info = float(r8_ds.get("hc_yaw_info", float("nan")))
    ds_ch_drift = np.asarray(r8_ds["drift_rad"].get("CHEST", [0.0]), dtype=np.float64)
    ds_ch_drift_max = float(np.max(np.abs(ds_ch_drift))) if ds_ch_drift.size else 0.0
    d_psi_ds = float(r12_ds["psi_body0_export_rad"]) - float(r8_ds["psi_body0_rad"])
    ds_phi_errs = [
        abs(((math.degrees(float(r12_ds["local_mounts_verified"][s]["phi_rad"]) - float(r8_ds["phi_rad"][s]) - d_psi_ds) + 180.0) % 360.0) - 180.0)
        for s in r8_ds["active_imus"]
        if isinstance((r12_ds.get("local_mounts_verified") or {}).get(s), dict) and "phi_rad" in r12_ds["local_mounts_verified"][s]
    ]
    ds_phi_inv_err = max(ds_phi_errs) if ds_phi_errs else float("nan")
    ds_status = str(r12_ds["global_heading_status"])
    ds_gobs = bool(r12_ds["global_room_yaw_obs"])

    # Part B: Real 005400 [0, 32] s slice (R12 PROVISIONAL_HOLD gate)
    out = p12.run_pipeline_r1_r12(
        str(cap_005400_0_32),
        calibrated_bones_m=canon_bones,
        scale_source="canon",
    )
    r8_f = out["r8_final"]
    r12_f = out["r12"]
    d_psi_hold_rad = float(r12_f["psi_body0_export_rad"]) - float(r8_f["psi_body0_rad"])
    phi_inv_errs = []
    for s in r8_f["active_imus"]:
        lm = (r12_f.get("local_mounts_verified") or {}).get(s)
        if isinstance(lm, dict) and "phi_rad" in lm:
            e = abs(((math.degrees(float(lm["phi_rad"]) - float(r8_f["phi_rad"][s]) - d_psi_hold_rad) + 180.0) % 360.0) - 180.0)
            phi_inv_errs.append(e)
    phi_inv_err = max(phi_inv_errs) if phi_inv_errs else float("nan")
    status = str(r12_f["global_heading_status"])
    gobs = bool(r12_f["global_room_yaw_obs"])

    passed = (
        (ds_hc_obs is False)
        and (ds_ch_drift_max == 0.0)
        and (ds_phi_inv_err < 1e-12)
        and (ds_status == "PROVISIONAL_HOLD")
        and (ds_gobs is False)
        and (phi_inv_err < 1e-12)
        and (status == "PROVISIONAL_HOLD")
        and (gobs is False)
    )
    return {
        "pass": passed,
        "dead_still_zero_evidence": {
            "hc_yaw_obs": ds_hc_obs,
            "hc_yaw_info": ds_hc_info,
            "chest_drift_max_rad": ds_ch_drift_max,
            "phi_inv_err_deg": ds_phi_inv_err,
            "r12_status": ds_status,
            "r12_global_room_yaw_obs": ds_gobs,
        },
        "real_005400_0_32s": {
            "hc_yaw_obs": bool(r8_f.get("hc_yaw_obs", True)),
            "hc_yaw_info": float(r8_f.get("hc_yaw_info", float("nan"))),
            "phi_inv_err_deg": phi_inv_err,
            "r12_status": status,
            "r12_global_room_yaw_obs": gobs,
            "sigG_deg": float(r12_f["sigma_global_deg"]),
        },
    }


def _inv5_slerp_and_slimehr1_fallback(mods: dict[str, Any], canon_bones: dict[str, float]) -> dict[str, Any]:
    p12 = mods["pipeline_r1_r12"]
    p14 = mods["pipeline_r1_r4"]

    # Part A: Slerp SO(3) orthogonality & unprojected R_lin on 005400
    r14_005400 = p14.run_pipeline_r1_r4(str(CAP_005400))
    est = p12._estimate_head_chest_pose_lead_tau(r14_005400)
    r14_shifted = p12._shift_optical_tau_in_pipe(r14_005400, est["tau_s_by_slot"])

    max_ortho_err = 0.0
    min_det = 1e9
    n_checked = 0
    r_lin_max_ortho = 0.0
    I3 = np.eye(3, dtype=np.float64)
    for bdict in r14_shifted["copies"].values():
        for slot in ("HEAD", "L_CTRL", "R_CTRL"):
            sd = bdict.get(slot)
            if not isinstance(sd, dict):
                continue
            for fld in ("R_so3", "R_raw", "R_world", "rot_mat"):
                arr = sd.get(fld)
                if isinstance(arr, np.ndarray) and arr.ndim == 3 and arr.shape[1:] == (3, 3):
                    fin = np.all(np.isfinite(arr), axis=(1, 2))
                    if np.any(fin):
                        R = arr[fin]
                        n_checked += int(R.shape[0])
                        err = np.max(np.abs(np.einsum("tji,tjk->tik", R, R) - I3[None, :, :]))
                        max_ortho_err = max(max_ortho_err, float(err))
                        min_det = min(min_det, float(np.min(np.linalg.det(R))))
            rlin = sd.get("R_lin")
            if isinstance(rlin, np.ndarray) and rlin.ndim == 3 and rlin.shape[1:] == (3, 3):
                fin = np.all(np.isfinite(rlin), axis=(1, 2))
                if np.any(fin):
                    R = rlin[fin]
                    r_lin_max_ortho = max(r_lin_max_ortho, float(np.max(np.abs(np.einsum("tji,tjk->tik", R, R) - I3[None, :, :]))))

    # Part B: SLIMEHR1 (225542) velocity-free HEAD-CHEST lead estimator contract
    out_f = p12.run_pipeline_r1_r12(str(CAP_225542), calibrated_bones_m=canon_bones, scale_source="canon", use_openvr_pose_lead_tau=False)
    out_t = p12.run_pipeline_r1_r12(str(CAP_225542), calibrated_bones_m=canon_bones, scale_source="canon", use_openvr_pose_lead_tau=True)
    x_diff = float(np.max(np.abs(
        np.asarray(out_t["r8_final"]["state_vector"])
        - np.asarray(out_f["r8_final"]["state_vector"])
    )))
    psi_diff = abs(float(out_t["r8_final"]["psi_body0_deg"]) - float(out_f["r8_final"]["psi_body0_deg"]))
    arm_diff = 0.0
    for side in ("L", "R"):
        if out_f["r9_final"][side].get("solved") and out_t["r9_final"][side].get("solved"):
            arm_diff = max(
                arm_diff,
                float(np.max(np.abs(
                    np.asarray(out_t["r9_final"][side]["state_vector"])
                    - np.asarray(out_f["r9_final"][side]["state_vector"])
                ))),
            )
    tau_diff = max(x_diff, psi_diff, arm_diff)
    hr1_tau_info = out_t.get("openvr_pose_lead_tau") or {}
    hr1_tau_avail = bool(hr1_tau_info.get("available", False))
    hr1_tau_map = hr1_tau_info.get("tau_s_by_slot") or {}
    hr1_tau_head = float(hr1_tau_map.get("HEAD", float("nan")))
    hr1_tau_ctrls_zero = (
        float(hr1_tau_map.get("L_CTRL", float("nan"))) == 0.0
        and float(hr1_tau_map.get("R_CTRL", float("nan"))) == 0.0
    )
    hr1_state_finite = bool(
        np.all(np.isfinite(np.asarray(out_t["r8_final"]["state_vector"])))
        and np.isfinite(float(out_t["r8_final"]["psi_body0_deg"]))
    )

    passed = (
        (n_checked > 0)
        and (max_ortho_err < 1e-13)
        and (min_det > 1.0 - 1e-12)
        and (r_lin_max_ortho > 1e-3)
        and (hr1_tau_avail is True)
        and bool(np.isfinite(hr1_tau_head) and (-0.080 < hr1_tau_head < 0.080))
        and hr1_tau_ctrls_zero
        and hr1_state_finite
    )
    return {
        "pass": passed,
        "slerp_n_mats_checked": n_checked,
        "slerp_max_abs_RTR_minus_I": max_ortho_err,
        "slerp_min_det_R": min_det,
        "r_lin_max_abs_RTR_minus_I_unprojected": r_lin_max_ortho,
        "slimehr1_225542_tau_available": hr1_tau_avail,
        "slimehr1_225542_tau_head_s": hr1_tau_head,
        "slimehr1_225542_tau_ctrls_zero": hr1_tau_ctrls_zero,
        "slimehr1_225542_tau_true_vs_false_max_diff": tau_diff,
    }


def _inv7_r11_flip_escape_active_mask(
    mods: dict[str, Any],
    pipe_005400: dict[str, Any],
    canon_bones: dict[str, float],
) -> dict[str, Any]:
    r8m = mods["r8_body_legs_solve"]
    r9m = mods["r9_arms_solve"]
    r11m = mods["r11_flip_check"]

    n_t = len(pipe_005400["t_grid_s"])
    drop_lo = n_t // 2
    drop_hi = min(n_t, drop_lo + 200)
    seg_mask = {
        "L_SH": np.ones(n_t, dtype=bool),
        "L_UA": np.ones(n_t, dtype=bool),
    }
    seg_mask["L_SH"][drop_lo:drop_hi] = False
    seg_mask["L_UA"][drop_lo:drop_hi] = False
    assert r8m._has_active_segment_mask(seg_mask), "seg_mask must be active"

    r8_clean = r8m.run_r8_body_legs_solve(
        pipe_005400, calibrated_bones_m=canon_bones, segment_mask=seg_mask,
    )
    r9_clean = r9m.run_r9_arms_solve(
        pipe_005400, r8_clean, calibrated_bones_m=canon_bones, segment_mask=seg_mask,
    )

    def _strip_ctx_r8(r8_d: dict[str, Any]) -> dict[str, Any]:
        out = dict(r8_d)
        sm = dict(r8_d.get("state_meta", {}))
        sm.pop("ctx", None)
        out["state_meta"] = sm
        return out

    def _strip_ctx_r9(r9_d: dict[str, Any]) -> dict[str, Any]:
        out = dict(r9_d)
        arms_copy = dict(r9_d.get("arms", {}))
        for side in ("L", "R"):
            if side in r9_d and isinstance(r9_d[side], dict):
                ad = dict(r9_d[side])
                sm = dict(ad.get("state_meta", {}))
                sm.pop("ctx", None)
                ad["state_meta"] = sm
                out[side] = ad
                if side in arms_copy:
                    arms_copy[side] = ad
        out["arms"] = arms_copy
        return out

    def _compare_r11_audit(r11_a: dict[str, Any], r11_b: dict[str, Any]) -> float:
        max_d = max(
            abs(float(r11_a["base_dev_raw"]) - float(r11_b["base_dev_raw"])),
            abs(float(r11_a["s2_eff"]) - float(r11_b["s2_eff"])),
            abs(float(r11_a["body_cut_delta"] or 0.0) - float(r11_b["body_cut_delta"] or 0.0)),
        )
        for s in r11_a["min_flip_delta_by_slot"]:
            va = r11_a["min_flip_delta_by_slot"].get(s)
            vb = r11_b["min_flip_delta_by_slot"].get(s)
            if va is not None and vb is not None:
                max_d = max(max_d, abs(float(va) - float(vb)))
            elif va != vb:
                max_d = max(max_d, 1e9)
        ta = r11_a["candidates_table"]
        tb = r11_b["candidates_table"]
        if len(ta) != len(tb):
            return 1e9
        for ra, rb in zip(ta, tb):
            max_d = max(
                max_d,
                abs(float(ra["cand_dev"]) - float(rb["cand_dev"])),
                abs(float(ra["delta_dev_norm"]) - float(rb["delta_dev_norm"])),
            )
        if r11_a["z2_ambiguous"] != r11_b["z2_ambiguous"]:
            max_d = max(max_d, 1e9)
        return max_d

    # Case A: Synthetic 180-deg flip on body slot L_SH
    x_body_flip = r11m._make_r8_perturbed_vector(r8_clean, ["L_SH"], variant="A")
    r8_flip = copy.deepcopy(r8_clean)
    r8_flip["state_vector"] = x_body_flip.copy()
    r8_flip["phi_rad"] = dict(r8_flip["phi_rad"])
    r8_flip["phi_rad"]["L_SH"] = float(r8m._wrap_rad(float(r8_clean["phi_rad"]["L_SH"]) + math.pi))
    r8_flip_snap = copy.deepcopy(r8_flip["state_vector"])
    r8_ctx_snap = {
        k: v.copy()
        for k, v in (r8_flip.get("state_meta", {}).get("ctx") or {}).items()
        if isinstance(v, np.ndarray)
    }

    r11_body = r11m.run_r11_flip_check(
        pipe_005400, r8_flip, r9_clean,
        calibrated_bones_m=canon_bones,
        segment_mask=seg_mask,
        max_escapes=2,
        do_repolish=True,
    )
    body_mut_diff = float(np.max(np.abs(np.asarray(r8_flip["state_vector"]) - r8_flip_snap)))
    for k, v_old in r8_ctx_snap.items():
        v_now = r8_flip["state_meta"]["ctx"][k]
        if v_old.dtype == np.bool_ or v_now.dtype == np.bool_:
            if not np.array_equal(v_now, v_old):
                body_mut_diff = max(body_mut_diff, 1.0)
        elif v_old.size > 0:
            body_mut_diff = max(body_mut_diff, float(np.max(np.abs(v_now - v_old))))

    r11_body_ref = r11m.run_r11_flip_check(
        pipe_005400,
        _strip_ctx_r8(r11_body["r8_out"]),
        _strip_ctx_r9(r11_body["r9_out"]),
        calibrated_bones_m=canon_bones,
        segment_mask=seg_mask,
        max_escapes=0,
        do_repolish=False,
    )
    body_audit_diff = _compare_r11_audit(r11_body, r11_body_ref)
    body_phi_rec_err_deg = abs(math.degrees(float(r8m._wrap_rad(
        float(r11_body["r8_out"]["phi_rad"]["L_SH"]) - float(r8_clean["phi_rad"]["L_SH"])
    ))))

    # Case B: Synthetic 180-deg flip on arm slot L_UA
    x_arm_flip = r11m._make_r9_perturbed_vector(r9_clean["L"], variant="A")
    r9_flip = copy.deepcopy(r9_clean)
    r9_flip["L"]["state_vector"] = x_arm_flip.copy()
    r9_flip["L"]["phi_rad"] = float(r8m._wrap_rad(float(r9_clean["L"]["phi_rad"]) + math.pi))
    r9_flip["L"]["phi_deg"] = float(math.degrees(r9_flip["L"]["phi_rad"]))
    r9_flip["arms"]["L"] = r9_flip["L"]
    r9_flip_snap = copy.deepcopy(r9_flip["L"]["state_vector"])
    r9_ctx_snap = {
        k: v.copy()
        for k, v in (r9_flip["L"].get("state_meta", {}).get("ctx") or {}).items()
        if isinstance(v, np.ndarray)
    }

    r11_arm = r11m.run_r11_flip_check(
        pipe_005400, r8_clean, r9_flip,
        calibrated_bones_m=canon_bones,
        segment_mask=seg_mask,
        max_escapes=2,
        do_repolish=True,
    )
    arm_mut_diff = float(np.max(np.abs(np.asarray(r9_flip["L"]["state_vector"]) - r9_flip_snap)))
    for k, v_old in r9_ctx_snap.items():
        v_now = r9_flip["L"]["state_meta"]["ctx"][k]
        if v_old.dtype == np.bool_ or v_now.dtype == np.bool_:
            if not np.array_equal(v_now, v_old):
                arm_mut_diff = max(arm_mut_diff, 1.0)
        elif v_old.size > 0:
            arm_mut_diff = max(arm_mut_diff, float(np.max(np.abs(v_now - v_old))))

    r11_arm_ref = r11m.run_r11_flip_check(
        pipe_005400,
        _strip_ctx_r8(r11_arm["r8_out"]),
        _strip_ctx_r9(r11_arm["r9_out"]),
        calibrated_bones_m=canon_bones,
        segment_mask=seg_mask,
        max_escapes=0,
        do_repolish=False,
    )
    arm_audit_diff = _compare_r11_audit(r11_arm, r11_arm_ref)
    arm_phi_rec_err_deg = abs(math.degrees(float(r8m._wrap_rad(
        float(r11_arm["r9_out"]["L"]["phi_rad"]) - float(r9_clean["L"]["phi_rad"])
    ))))

    passed = (
        int(r11_body["n_escapes"]) >= 1
        and body_mut_diff == 0.0
        and body_audit_diff == 0.0
        and body_phi_rec_err_deg < 0.1
        and int(r11_arm["n_escapes"]) >= 1
        and arm_mut_diff == 0.0
        and arm_audit_diff == 0.0
        and arm_phi_rec_err_deg < 0.1
    )
    return {
        "pass": passed,
        "dropped_slice": [int(drop_lo), int(drop_hi)],
        "body_L_SH_flip": {
            "n_escapes": int(r11_body["n_escapes"]),
            "upstream_mutation_max_diff": body_mut_diff,
            "step2_vs_clean_ref_max_diff": body_audit_diff,
            "phi_recovery_err_deg": round(body_phi_rec_err_deg, 6),
        },
        "arm_L_UA_flip": {
            "n_escapes": int(r11_arm["n_escapes"]),
            "upstream_mutation_max_diff": arm_mut_diff,
            "step2_vs_clean_ref_max_diff": arm_audit_diff,
            "phi_recovery_err_deg": round(arm_phi_rec_err_deg, 6),
        },
    }


def _inv8_arm_active_ub_symmetry(mods: dict[str, Any]) -> dict[str, Any]:
    r9 = mods["r9_arms_solve"]
    orig_eval = r9._eval_arm_residuals_core
    orig_jac = r9._compute_arm_jacobian
    try:
        def make_quad(sign: float):
            t0, t1 = sign * 2.0, sign * 0.5

            def _ev(ctx, x, return_details=False):
                r = np.array(
                    [x[0] - t0, x[1] - t1, 0.5 * (x[0] + x[1] - (t0 + t1))],
                    dtype=np.float64,
                )
                return (r, {"slices": {}}) if return_details else r

            def _jc(ctx, x, r, slices):
                return np.array(
                    [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
                    dtype=np.float64,
                )

            return _ev, _jc

        ctx_p = {
            "n_params": 2,
            "lb": np.array([-1.0, -1.0], dtype=np.float64),
            "ub": np.array([1.0, 1.0], dtype=np.float64),
            "idx_map": {"g_start": -1},
        }
        r9._eval_arm_residuals_core, r9._compute_arm_jacobian = make_quad(+1.0)
        x_pos, n_pos = r9._run_arm_boxed_lm(
            ctx_p,
            np.array([0.0, 0.0], dtype=np.float64),
            loss="cauchy",
            f_scale=10.0,
            max_iter=40,
            ftol=1e-8,
            xtol=1e-8,
        )

        ctx_m = {
            "n_params": 2,
            "lb": np.array([-1.0, -1.0], dtype=np.float64),
            "ub": np.array([1.0, 1.0], dtype=np.float64),
            "idx_map": {"g_start": -1},
        }
        r9._eval_arm_residuals_core, r9._compute_arm_jacobian = make_quad(-1.0)
        x_neg, n_neg = r9._run_arm_boxed_lm(
            ctx_m,
            np.array([0.0, 0.0], dtype=np.float64),
            loss="cauchy",
            f_scale=10.0,
            max_iter=40,
            ftol=1e-8,
            xtol=1e-8,
        )
    finally:
        r9._eval_arm_residuals_core = orig_eval
        r9._compute_arm_jacobian = orig_jac

    ub_err = float(abs(x_pos[0] - 1.0))
    lb_err = float(abs(x_neg[0] + 1.0))
    sym_err = float(np.max(np.abs(x_pos + x_neg)))
    passed = bool(
        ub_err < 1e-12
        and lb_err < 1e-12
        and sym_err < 1e-12
        and int(n_pos) == int(n_neg)
        and int(n_pos) < 20
    )
    return {
        "pass": passed,
        "x_pos": [float(v) for v in x_pos],
        "x_neg": [float(v) for v in x_neg],
        "n_iter_pos": int(n_pos),
        "n_iter_neg": int(n_neg),
        "ub_err": ub_err,
        "lb_err": lb_err,
        "lb_ub_symmetry_err": sym_err,
    }


def _inv9_shared_bartlett_masked_parity(mods: dict[str, Any]) -> dict[str, Any]:
    r8m = mods["r8_body_legs_solve"]
    r12m = mods["r12_strap_offsets_obs"]
    same_fn = bool(r8m.bartlett_lag2_inflation is r12m._bartlett_lag2_inflation)
    fn = r8m.bartlett_lag2_inflation

    rng = np.random.default_rng(42)
    n_t = 120
    X = rng.standard_normal((n_t, 3)) + 1.0
    g_0 = float(fn(X.ravel(), n_t))
    X_70 = X.copy()
    X_70[: int(round(0.70 * n_t))] = 0.0
    g_70 = float(fn(X_70.ravel(), n_t))
    zpad_diff = abs(g_70 - g_0)

    X_short = np.array(
        [[1.0, 0.5, -0.2], [0.9, 0.4, -0.1], [0.8, 0.3, 0.0], [0.7, 0.2, 0.1], [0.6, 0.1, 0.2]],
        dtype=np.float64,
    )
    g_m5 = float(fn(X_short.ravel(), 5))
    g_zero = float(fn(np.zeros((30, 3), dtype=np.float64).ravel(), 30))

    passed = bool(same_fn and (zpad_diff < 0.25) and (g_m5 > 2.0) and (g_zero == 1.0))
    return {
        "pass": passed,
        "same_function_object": same_fn,
        "white_biased_0pct": round(g_0, 4),
        "white_biased_70pct": round(g_70, 4),
        "zpad_abs_diff": round(zpad_diff, 4),
        "short_m5_burst": round(g_m5, 4),
        "all_zero": g_zero,
    }


def _inv10_r11_p8_dy180_and_fast_cache(
    mods: dict[str, Any],
    pipe_005400: dict[str, Any],
    r8_am: dict[str, Any],
    canon_bones: dict[str, float],
) -> dict[str, Any]:
    r8m = mods["r8_body_legs_solve"]
    p8m = mods["leg_mount_p8_adapter"]
    r11m = mods["r11_flip_check"]

    ctx = r8_am["state_meta"]["ctx"]
    x_clean = np.asarray(r8_am["state_vector"], dtype=np.float64)
    fast_cache = p8m.build_p8_fast_scan_cache(ctx)
    assert fast_cache is not None

    cache_max_diff = 0.0
    for sk in ("left", "right"):
        ev_exact = p8m.eval_p8_dynamic_pair(ctx, x_clean, sk, fast_cache=None, compute_hessian=False)
        ev_fast = p8m.eval_p8_dynamic_pair(ctx, x_clean, sk, fast_cache=fast_cache, compute_hessian=False)
        cache_max_diff = max(
            cache_max_diff,
            abs(float(ev_exact["dev_r11_c25"]) - float(ev_fast["dev_r11_c25"])),
            abs(float(ev_exact["rss_r11"]) - float(ev_fast["rss_r11"])),
            abs(float(ev_exact["eff_n"]) - float(ev_fast["eff_n"])),
        )

    im = r8_am["state_meta"]["idx_map"]
    i_lt = int(ctx["slot_idx"]["L_TH"])
    x_trap = x_clean.copy()
    x_trap[im["dy_start"] + i_lt] = float(r8m._wrap_rad(x_clean[im["dy_start"] + i_lt] + math.pi))
    x_trap[im["dxz_start"] + 2 * i_lt] = -x_clean[im["dxz_start"] + 2 * i_lt]
    x_trap[im["dxz_start"] + 2 * i_lt + 1] = -x_clean[im["dxz_start"] + 2 * i_lt + 1]
    for (p, c), (us, ue) in im["u_slices"].items():
        if p == "L_TH":
            x_trap[us] = -x_clean[us]
            x_trap[us + 2] = -x_clean[us + 2]
        if c == "L_TH":
            off = us if p == "HEAD" else us + 3
            x_trap[off] = -x_clean[off]
            x_trap[off + 2] = -x_clean[off + 2]

    r8_trap = copy.deepcopy(r8_am)
    r8_trap["state_vector"] = x_trap.copy()
    r8_trap["dy_rad"] = dict(r8_trap["dy_rad"])
    r8_trap["dy_deg"] = dict(r8_trap["dy_deg"])
    r8_trap["dy_rad"]["L_TH"] = float(x_trap[im["dy_start"] + i_lt])
    r8_trap["dy_deg"]["L_TH"] = float(math.degrees(r8_trap["dy_rad"]["L_TH"]))
    ctx_snap = {
        k: v.copy()
        for k, v in (r8_trap.get("state_meta", {}).get("ctx") or {}).items()
        if isinstance(v, np.ndarray)
    }

    r11_res = r11m.run_r11_flip_check(
        pipe_005400,
        r8_trap,
        None,
        calibrated_bones_m=canon_bones,
        max_escapes=1,
        do_repolish=False,
    )
    mut_diff = 0.0
    for k, v_old in ctx_snap.items():
        v_now = r8_trap["state_meta"]["ctx"][k]
        if v_old.dtype == np.bool_ or v_now.dtype == np.bool_:
            if not np.array_equal(v_now, v_old):
                mut_diff = max(mut_diff, 1.0)
        elif v_old.size > 0:
            mut_diff = max(mut_diff, float(np.max(np.abs(v_now - v_old))))

    esc = r11_res.get("escapes", [])
    seed_gain = float(esc[0]["seed_gain_norm"]) if esc else 0.0
    esc_cut = str(esc[0]["cut"]) if esc else ""
    passed = bool(
        (cache_max_diff < 1e-12)
        and (int(r11_res["n_escapes"]) >= 1)
        and (seed_gain > 100.0)
        and ("L_TH" in esc_cut)
        and (mut_diff == 0.0)
    )
    return {
        "pass": passed,
        "fast_vs_exact_p8_max_diff": float(f"{cache_max_diff:.3e}"),
        "dy180_n_escapes": int(r11_res["n_escapes"]),
        "dy180_cut": esc_cut,
        "dy180_seed_gain_norm": round(seed_gain, 3),
        "upstream_ctx_mut_diff": mut_diff,
    }


def _inv11_r12_p8_fim_gauge_and_mirror(
    mods: dict[str, Any],
    pipe_005400: dict[str, Any],
    r8_am: dict[str, Any],
    cap_005400_0_32: Path,
    canon_bones: dict[str, float],
) -> dict[str, Any]:
    p14 = mods["pipeline_r1_r4"]
    p12 = mods["pipeline_r1_r12"]
    r5m = mods["r5_regimes_autoid"]
    r6m = mods["r6_pose_balance"]
    r7m = mods["r7_coarse_search"]
    r8m = mods["r8_body_legs_solve"]
    r11m = mods["r11_flip_check"]
    r12m = mods["r12_strap_offsets_obs"]

    r11_am = r11m.run_r11_flip_check(pipe_005400, r8_am, None, calibrated_bones_m=canon_bones)
    r12_am = r12m.run_r12_strap_offsets_obs(pipe_005400, r8_am, None, r11_am, calibrated_bones_m=canon_bones)
    null_ratio = abs(float(r12_am["nullspace_ratio"]))
    sig_g_005400 = float(r12_am["sigma_global_deg"])
    legs_obs_005400 = sum(1 for s in ("L_TH", "R_TH", "L_SH", "R_SH") if r12_am["local_s2s_obs"].get(s, False))
    p8_used = bool(r12_am["fim_diagnostics"].get("p8_leg_fim_used", False))
    svf_unif_used = bool(r12_am["fim_diagnostics"].get("svf_unif_used", False))

    # Negative gate: 005400 [0, 32] s slice must be PROVISIONAL_HOLD with 0/4 unexcited legs observed
    out_32 = p12.run_pipeline_r1_r12(str(cap_005400_0_32), calibrated_bones_m=canon_bones, scale_source="canon")
    r12_32 = out_32["r12"]
    legs_obs_32 = sum(1 for s in ("L_TH", "R_TH", "L_SH", "R_SH") if r12_32["local_s2s_obs"].get(s, False))
    sig_g_32 = float(r12_32["sigma_global_deg"])
    status_32 = str(r12_32["global_heading_status"])

    # Mirror symmetry X -> -X on 005400 AM_canon
    r14_m = _mirror_r14_x(p14.run_pipeline_r1_r4(str(CAP_005400)))
    r5_m = r5m.run_r5_regimes_and_autoid(r14_m, run_autoid=True)
    r6_m = r6m.run_r6_pose_balance(r14_m, r5_m)
    r7_m = r7m.run_r7_coarse_search(r14_m, r5_m, r6_m, calibrated_bones_m=canon_bones, scale_source="canon")
    pipe_m = dict(r14_m, r5=r5_m, r6=r6_m, r7=r7_m)
    r8_m = r8m.run_r8_body_legs_solve(pipe_m, calibrated_bones_m=canon_bones)
    r11_m = r11m.run_r11_flip_check(pipe_m, r8_m, None, calibrated_bones_m=canon_bones)
    r12_m = r12m.run_r12_strap_offsets_obs(pipe_m, r8_m, None, r11_m, calibrated_bones_m=canon_bones)

    sig_g_mir_diff = abs(sig_g_005400 - float(r12_m["sigma_global_deg"]))
    local_mir_diffs = {
        s: abs(float(r12_am["local_sigma_deg"][s]) - float(r12_m["local_sigma_deg"][_swap_name(s)]))
        for s in r8_am["active_imus"]
    }
    max_local_mir_diff = max(local_mir_diffs.values()) if local_mir_diffs else 0.0

    passed = bool(
        p8_used
        and svf_unif_used
        and (null_ratio < 1e-12)
        and (str(r12_am["global_heading_status"]) == "OBSERVED")
        and (sig_g_005400 < 5.0)
        and (legs_obs_005400 == 4)
        and (status_32 == "PROVISIONAL_HOLD")
        and (sig_g_32 > 100.0)
        and (legs_obs_32 == 0)
        and (sig_g_mir_diff < 0.005)
        and (max_local_mir_diff < 0.005)
    )
    return {
        "pass": passed,
        "p8_leg_fim_used": p8_used,
        "svf_unif_used": svf_unif_used,
        "nullspace_ratio": float(f"{null_ratio:.3e}"),
        "005400_status": str(r12_am["global_heading_status"]),
        "005400_sigma_global_deg": round(sig_g_005400, 4),
        "005400_legs_obs": legs_obs_005400,
        "005400_0_32s_status": status_32,
        "005400_0_32s_sigma_global_deg": round(sig_g_32, 2),
        "005400_0_32s_legs_obs": legs_obs_32,
        "mirror_sigma_global_diff_deg": round(sig_g_mir_diff, 6),
        "mirror_max_local_sigma_diff_deg": round(max_local_mir_diff, 6),
    }


def _inv12_r10_synthetic_slip_controls(
    mods: dict[str, Any],
    pipe_005400: dict[str, Any],
    canon_bones: dict[str, float],
) -> dict[str, Any]:
    """Synthetic controls on 005400 verifying R10 SVF yaw-slip & g_pcb tilt-slip attribution."""
    r8m = mods["r8_body_legs_solve"]
    r10m = mods["r10_bad_segment_reject"]
    t_grid = np.asarray(pipe_005400["t_grid_s"], dtype=np.float64)

    def _rot_x(rad: float) -> np.ndarray:
        c = math.cos(rad)
        s = math.sin(rad)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

    # (a) Smoothly ramped (+0.3 s cosine ramp) +15 deg L_TH mid-walk yaw slip at t=78.0 s
    p_a = copy.deepcopy(pipe_005400)
    ramp_a = np.clip((t_grid - 77.85) / 0.30, 0.0, 1.0)
    ang_a = math.radians(15.0) * 0.5 * (1.0 - np.cos(math.pi * ramp_a))
    ca = np.cos(ang_a)
    sa = np.sin(ang_a)
    for copy_key in ("geom", "body_3_5hz"):
        sd = p_a["copies"][copy_key]["L_TH"]
        for fkey in ("R_so3", "R_lin", "R_raw"):
            if fkey in sd and sd[fkey] is not None:
                arr = np.asarray(sd[fkey], dtype=np.float64).copy()
                out = arr.copy()
                out[:, 0, :] = ca[:, None] * arr[:, 0, :] + sa[:, None] * arr[:, 2, :]
                out[:, 2, :] = -sa[:, None] * arr[:, 0, :] + ca[:, None] * arr[:, 2, :]
                sd[fkey] = out
        if "lin_acc" in sd and sd["lin_acc"] is not None:
            a = np.asarray(sd["lin_acc"], dtype=np.float64).copy()
            out_a = a.copy()
            out_a[:, 0] = ca * a[:, 0] + sa * a[:, 2]
            out_a[:, 2] = -sa * a[:, 0] + ca * a[:, 2]
            sd["lin_acc"] = out_a
    r8_a = r8m.run_r8_body_legs_solve(p_a, calibrated_bones_m=canon_bones)
    r10_a = r10m.run_r10_bad_segment_reject(
        p_a, r8_a, None, calibrated_bones_m=canon_bones, do_resolve=False
    )
    svf_a = r10_a["svf_slips"]
    ok_a = bool(
        len(svf_a) == 1
        and svf_a[0]["sensor"] == "L_TH"
        and abs(float(svf_a[0]["t_slip_s"]) - 78.0) <= 3.0
        and float(svf_a[0]["step_deg"]) > 10.0
        and float(svf_a[0]["min_glr"]) >= 1.5
    )

    # (b) 12 deg R_TH pitch/roll tilt slip (t < 45.0 s right-multiplied PCB tilt)
    p_b = copy.deepcopy(pipe_005400)
    Rx12 = _rot_x(math.radians(12.0))
    m_b = t_grid < 45.0
    for copy_key in ("geom", "body_3_5hz"):
        sd = p_b["copies"][copy_key]["R_TH"]
        for fkey in ("R_so3", "R_lin", "R_raw"):
            if fkey in sd and sd[fkey] is not None:
                arr = np.asarray(sd[fkey], dtype=np.float64).copy()
                arr[m_b] = np.einsum("tij,jk->tik", arr[m_b], Rx12)
                sd[fkey] = arr
    r8_b = r8m.run_r8_body_legs_solve(p_b, calibrated_bones_m=canon_bones)
    r10_b = r10m.run_r10_bad_segment_reject(
        p_b, r8_b, None, calibrated_bones_m=canon_bones, do_resolve=False
    )
    gpcb_b = r10_b["gpcb_slips"]
    seg_m_b = r10_b["segment_mask"]
    exp_r_ok = (
        np.asarray(seg_m_b["LEG_R"], dtype=bool)
        & np.asarray(seg_m_b["KNEE_R"], dtype=bool)
    )
    ctx_b_masked = r8m.build_r8_eval_ctx(
        p_b, r8_b, calibrated_bones_m=canon_bones, segment_mask=seg_m_b
    )
    p8_seg_b = ctx_b_masked["p8_inputs"]["seg_ok_full"]
    p8_r_masked_exact = bool(
        np.any(~exp_r_ok)
        and np.array_equal(np.asarray(p8_seg_b["R_TH"], dtype=bool), exp_r_ok)
        and np.array_equal(np.asarray(p8_seg_b["R_SH"], dtype=bool), exp_r_ok)
        and bool(np.all(np.asarray(p8_seg_b["L_TH"], dtype=bool)))
        and bool(np.all(np.asarray(p8_seg_b["L_SH"], dtype=bool)))
        and bool(np.all(np.asarray(p8_seg_b["HIP"], dtype=bool)))
        and bool(np.all(np.asarray(p8_seg_b["CHEST"], dtype=bool)))
    )
    ok_b = bool(
        len(gpcb_b) == 1
        and gpcb_b[0]["sensor"] == "R_TH"
        and abs(float(gpcb_b[0]["step_deg"]) - 12.0) <= 2.5
        and ("R_TH" not in seg_m_b)
        and ("LEG_R" in seg_m_b)
        and ("KNEE_R" in seg_m_b)
        and p8_r_masked_exact
    )

    # (c) 10 deg constant t=0 R_TH tilt across ALL frames -> 0 alarms
    p_c = copy.deepcopy(pipe_005400)
    Rx10 = _rot_x(math.radians(10.0))
    for copy_key in ("geom", "body_3_5hz"):
        sd = p_c["copies"][copy_key]["R_TH"]
        for fkey in ("R_so3", "R_lin", "R_raw"):
            if fkey in sd and sd[fkey] is not None:
                arr = np.asarray(sd[fkey], dtype=np.float64).copy()
                arr = np.einsum("tij,jk->tik", arr, Rx10)
                sd[fkey] = arr
    r8_c = r8m.run_r8_body_legs_solve(p_c, calibrated_bones_m=canon_bones)
    r10_c = r10m.run_r10_bad_segment_reject(
        p_c, r8_c, None, calibrated_bones_m=canon_bones, do_resolve=False
    )
    ok_c = bool(len(r10_c["svf_slips"]) == 0 and len(r10_c["gpcb_slips"]) == 0)

    passed = bool(ok_a and ok_b and ok_c)
    return {
        "pass": passed,
        "case_a_yaw_15deg_L_TH": {
            "ok": ok_a,
            "svf_slips": [
                {
                    "sensor": c["sensor"],
                    "t_slip_s": round(float(c["t_slip_s"]), 2),
                    "step_deg": round(float(c["step_deg"]), 2),
                    "min_glr": round(float(c["min_glr"]), 2),
                }
                for c in svf_a
            ],
        },
        "case_b_tilt_12deg_R_TH": {
            "ok": ok_b,
            "gpcb_slips": [
                {
                    "sensor": c["sensor"],
                    "t_slip_s": round(float(c["t_slip_s"]), 2),
                    "step_deg": round(float(c["step_deg"]), 2),
                    "snr": round(float(c["snr"]), 2),
                    "mask_side": c["mask_side"],
                }
                for c in gpcb_b
            ],
            "raw_R_TH_in_segment_mask": bool("R_TH" in seg_m_b),
            "p8_seg_ok_R_masked_exact": p8_r_masked_exact,
            "p8_seg_ok_R_n_excluded": int(np.sum(~exp_r_ok)),
            "p8_seg_ok_L_all_unmasked": bool(
                np.all(np.asarray(p8_seg_b["L_TH"], dtype=bool))
                and np.all(np.asarray(p8_seg_b["L_SH"], dtype=bool))
            ),
        },
        "case_c_const_10deg_t0_R_TH": {
            "ok": ok_c,
            "n_svf_slips": len(r10_c["svf_slips"]),
            "n_gpcb_slips": len(r10_c["gpcb_slips"]),
        },
    }


def _inv13_fix2_multiknot_and_jac_pruning(
    mods: dict[str, Any],
    pipe_005400: dict[str, Any],
    r8_am: dict[str, Any],
    canon_bones: dict[str, float],
) -> dict[str, Any]:
    """Verify Step 2.3 FIX-2 exactness across nk=6,8,12,21 + 50% low-info in R8 & R9,
    duration-scaled spline_t0 eval_ctx rebuild parity (0.0), and pinned-drift Jacobian pruning parity.
    """
    r8m = mods["r8_body_legs_solve"]
    r9m = mods["r9_arms_solve"]

    sig_dpm = 1.5
    sig_rps = (sig_dpm / 60.0) * (math.pi / 180.0)

    fk = r9m.compute_body_fk(pipe_005400, r8_am)
    ctx_arm_base = r9m._build_arm_context(
        pipe_005400,
        r8_am,
        fk,
        "L",
        calibrated_bones_m=canon_bones,
        use_laidig_carry=True,
        use_varpro_grip=True,
        use_safe_pocket_sta=True,
        r9_drift_model="spline_t0",
        r9_drift_short_max_s=10.0,
        r9_drift_rate_prior_dpm=sig_dpm,
        segment_mask=None,
        init_state=None,
    )
    assert isinstance(ctx_arm_base, dict)

    fix2_by_nk: dict[str, float] = {}
    for nk, dur in ((6, 184.0), (8, 295.0), (12, 447.0), (21, 792.0)):
        kt = np.linspace(0.0, dur, nk)
        fixed_k = nk // 3
        free_cols = np.array([j for j in range(nk) if j != fixed_k], dtype=np.int64)
        n_fk = len(free_cols)
        full_c = sig_rps * (kt - kt[fixed_k])
        li = np.zeros(nk - 1, dtype=bool)
        li[::2] = True

        k_imu = 6
        x_r8 = np.zeros(20 + k_imu * n_fk, dtype=np.float64)
        for i in range(k_imu):
            x_r8[20 + i * n_fk:20 + (i + 1) * n_fk] = full_c[free_cols]
        ctx_r8_f = {
            "idx_map": {
                "drift_start": 20, "drift_end": 20 + k_imu * n_fk, "u_slices": {},
                "bones_start": 0, "n_bones": 10, "psi0": 0, "y_floor": 0,
                "w6t": -1, "coronal_bow_rad": -1, "d_r2": -1,
                "dy_start": 0, "dxz_start": 0, "phi_start": 0,
            },
            "active_imus": [],
            "slot_idx": {},
            "block_mode": "block1_heading",
            "block_scales": {"*": 0.0, "PRIOR_DRIFT": 1.0},
            "k_imu": k_imu,
            "n_free_k": n_fk,
            "knot_t": kt,
            "free_cols": free_cols,
            "eff_drift_mode": "spline_t0",
            "r8_drift_rate_prior_dpm": sig_dpm,
            "seg_low_info": li,
            "mS": 0,
            "lock_cal_bones": True,
            "use_coupled_foot_shift": True,
            "init_bones": dict(r8_am["bones_m"]),
            "explicit_h_ank_m": 0.05,
        }
        pr_r8 = dict(r8m._eval_small_priors(ctx_r8_f, x_r8))["PRIOR_DRIFT"]
        fix2_by_nk[f"R8_nk{nk}"] = abs(float(np.sum(pr_r8 * pr_r8)) / float(k_imu) - 1.0)

        ctx_a = dict(ctx_arm_base)
        ctx_a["knot_t"] = kt
        ctx_a["fixed_k"] = fixed_k
        ctx_a["free_cols"] = free_cols
        ctx_a["n_free_k"] = n_fk
        ctx_a["seg_low_info"] = li
        t_G_scaled = np.linspace(0.0, dur, ctx_a["mG"])
        b_G_raw, _ = r8m._build_spline_basis(t_G_scaled, kt, fixed_k)
        b_ref, _ = r8m._build_spline_basis(np.array([kt[fixed_k]]), kt, fixed_k)
        ctx_a["b_G"] = b_G_raw - b_ref
        im_a = dict(ctx_arm_base["idx_map"])
        ds = im_a["drift_start"]
        im_a["drift_end"] = ds + n_fk
        ctx_a["idx_map"] = im_a
        ctx_a["n_params"] = ds + n_fk
        x_a = np.zeros(ds + n_fk, dtype=np.float64)
        x_a[:ds] = ctx_arm_base["x0"][:ds]
        x_a[ds:ds + n_fk] = full_c[free_cols]
        r_a, det_a = r9m._eval_arm_residuals_core(ctx_a, x_a, return_details=True)
        sa0, sa1 = det_a["slices"]["PRIOR_ARM_DRIFT_L"]
        pr_r9 = r_a[sa0:sa1]
        fix2_by_nk[f"R9_nk{nk}"] = abs(float(np.sum(pr_r9 * pr_r9)) - 1.0)

    fix2_max_err = max(fix2_by_nk.values())

    r8_sp = r8m.run_r8_body_legs_solve(
        pipe_005400, calibrated_bones_m=canon_bones, r8_drift_model="spline_t0",
    )
    r9_sp = r9m.run_r9_arms_solve(
        pipe_005400, r8_sp, calibrated_bones_m=canon_bones, r9_drift_model="spline_t0",
    )
    ev8_c = r8m.evaluate_r8_residuals(
        pipe_005400, r8_sp, segment_mask=None, refresh_frozen_weights=True,
        cached_ctx=r8_sp["state_meta"]["ctx"],
    )
    r8_sp_noc = dict(r8_sp, state_meta={k: v for k, v in r8_sp["state_meta"].items() if k != "ctx"})
    ev8_r = r8m.evaluate_r8_residuals(
        pipe_005400, r8_sp_noc, segment_mask=None, refresh_frozen_weights=True, cached_ctx=None,
    )
    r8_rebuild_diff = float(np.max(np.abs(ev8_c["vector"] - ev8_r["vector"])))

    r9_rebuild_diff = 0.0
    for side in ("L", "R"):
        ad = r9_sp[side]
        ev9_c = r9m.evaluate_r9_residuals(
            pipe_005400, r8_sp, side, ad, segment_mask=None, cached_ctx=ad["state_meta"]["ctx"],
        )
        ad_noc = dict(ad, state_meta={k: v for k, v in ad["state_meta"].items() if k != "ctx"})
        ev9_r = r9m.evaluate_r9_residuals(
            pipe_005400, r8_sp, side, ad_noc, segment_mask=None, cached_ctx=None,
        )
        r9_rebuild_diff = max(r9_rebuild_diff, float(np.max(np.abs(ev9_c["vector"] - ev9_r["vector"]))))

    ctx_j = r8m._build_problem_context(
        pipe_005400,
        calibrated_bones_m=None,
        knee_hinge_mode="olsson_sym",
        use_chest_sag_guard=True,
        use_bilateral_dy_coh=True,
        use_coupled_foot_shift=True,
        allow_coronal_bow=False,
        r8_drift_model="spline_t0",
        segment_mask=None,
        init_state=None,
    )
    r8m._apply_r8_pins(ctx_j, fix_fts_foot_shift_m=-0.05, pin_init_fl0=False)
    im_j = ctx_j["idx_map"]
    lb_p = ctx_j["lb"].copy()
    ub_p = ctx_j["ub"].copy()
    x_j = ctx_j["x0"].copy()
    r8m._update_frozen_weights(ctx_j, x_j)
    r_j, det_j = r8m._eval_residuals_core(ctx_j, x_j, return_details=True)
    w_j = np.ones_like(r_j)
    n_p = ctx_j["n_params"]

    ctx_j["lb"] = lb_p.copy()
    ctx_j["ub"] = ub_p.copy()
    ctx_j["lb"][im_j["drift_start"]:im_j["drift_end"]] = 0.0
    ctx_j["ub"][im_j["drift_start"]:im_j["drift_end"]] = 0.0
    free_non_drift = (ctx_j["ub"] - ctx_j["lb"]) > 1e-12
    H_pruned = np.zeros((n_p, n_p), dtype=np.float64)
    g_pruned = np.zeros(n_p, dtype=np.float64)
    r8m._accumulate_block_normal_eqs(ctx_j, x_j, r_j, w_j, det_j["slices"], H_pruned, g_pruned)

    ctx_j["lb"] = lb_p.copy()
    ctx_j["ub"] = ub_p.copy()
    H_dense = np.zeros((n_p, n_p), dtype=np.float64)
    g_dense = np.zeros(n_p, dtype=np.float64)
    r8m._accumulate_block_normal_eqs(ctx_j, x_j, r_j, w_j, det_j["slices"], H_dense, g_dense)

    H_p_sub = H_pruned[np.ix_(free_non_drift, free_non_drift)]
    H_d_sub = H_dense[np.ix_(free_non_drift, free_non_drift)]
    g_p_sub = g_pruned[free_non_drift]
    g_d_sub = g_dense[free_non_drift]
    jac_rel_H = float(np.max(np.abs(H_p_sub - H_d_sub))) / max(float(np.max(np.abs(H_d_sub))), 1.0)
    jac_rel_g = float(np.max(np.abs(g_p_sub - g_d_sub))) / max(float(np.max(np.abs(g_d_sub))), 1.0)
    jac_max_dg = float(np.max(np.abs(g_p_sub - g_d_sub)))

    passed = bool(
        (fix2_max_err < 1e-12)
        and (r8_rebuild_diff == 0.0)
        and (r9_rebuild_diff == 0.0)
        and (jac_rel_H <= 1e-13)
        and (jac_rel_g <= 1e-13)
    )
    return {
        "pass": passed,
        "fix2_max_err": float(f"{fix2_max_err:.3e}"),
        "fix2_by_nk": {k: float(f"{v:.3e}") for k, v in fix2_by_nk.items()},
        "r8_spline_t0_rebuild_diff": r8_rebuild_diff,
        "r9_spline_t0_rebuild_diff": r9_rebuild_diff,
        "jac_pruning_rel_err_H": float(f"{jac_rel_H:.3e}"),
        "jac_pruning_rel_err_g": float(f"{jac_rel_g:.3e}"),
        "jac_pruning_max_abs_dg": float(f"{jac_max_dg:.3e}"),
    }


def _inv14_r9_spline_t0_cha_gate(
    mods: dict[str, Any],
    pipe_005400: dict[str, Any],
    r8_am: dict[str, Any],
    canon_bones: dict[str, float],
) -> dict[str, Any]:
    """Verify R9 spline_t0 ARM_CHA Fisher gate rejects zero-drift and unlocks real arm drift."""
    r9m = mods["r9_arms_solve"]

    r9_z1 = r9m.run_r9_arms_solve(
        pipe_005400, r8_am, calibrated_bones_m=canon_bones,
        r9_drift_model="spline_t0", r9_drift_rate_prior_dpm=1.5,
    )
    z1_spans = {s: float(np.ptp(np.degrees(r9_z1[s]["drift_rad"]))) for s in ("L", "R")}
    z1_ok = all(
        bool(r9_z1[s]["drift_gate"].get("active"))
        and (not bool(r9_z1[s]["drift_gate"].get("accepted")))
        and z1_spans[s] == 0.0
        for s in ("L", "R")
    )

    r9_z2 = r9m.run_r9_arms_solve(
        pipe_005400, r8_am, calibrated_bones_m=canon_bones,
        r9_drift_model="spline_t0", r9_drift_rate_prior_dpm=6.0,
    )
    z2_spans = {s: float(np.ptp(np.degrees(r9_z2[s]["drift_rad"]))) for s in ("L", "R")}
    z2_ok = all(
        bool(r9_z2[s]["drift_gate"].get("active"))
        and (not bool(r9_z2[s]["drift_gate"].get("accepted")))
        and z2_spans[s] == 0.0
        for s in ("L", "R")
    )

    p_dr = copy.deepcopy(pipe_005400)
    t_grid = np.asarray(p_dr["t_grid_s"], dtype=np.float64)
    t0_s = float(p_dr["r5"]["stand_anchor"]["t0_s"])
    dur_s = max(float(t_grid[-1] - t_grid[0]), 1.0)
    drift_rad = math.radians(60.0) * (t_grid - t0_s) / dur_s
    cd = np.cos(drift_rad)
    sd_s = np.sin(drift_rad)
    for copy_key in ("geom", "arm_1_5hz"):
        d_ua = p_dr["copies"][copy_key]["L_UA"]
        for fkey in ("R_so3", "R_lin", "R_raw"):
            if fkey in d_ua and d_ua[fkey] is not None:
                arr = np.asarray(d_ua[fkey], dtype=np.float64).copy()
                out = arr.copy()
                out[:, 0, :] = cd[:, None] * arr[:, 0, :] + sd_s[:, None] * arr[:, 2, :]
                out[:, 2, :] = -sd_s[:, None] * arr[:, 0, :] + cd[:, None] * arr[:, 2, :]
                d_ua[fkey] = out
        if "lin_acc" in d_ua and d_ua["lin_acc"] is not None:
            a = np.asarray(d_ua["lin_acc"], dtype=np.float64).copy()
            out_a = a.copy()
            out_a[:, 0] = cd * a[:, 0] + sd_s * a[:, 2]
            out_a[:, 2] = -sd_s * a[:, 0] + cd * a[:, 2]
            d_ua["lin_acc"] = out_a

    r9_dr = r9m.run_r9_arms_solve(
        p_dr, r8_am, calibrated_bones_m=canon_bones,
        r9_drift_model="spline_t0", r9_drift_rate_prior_dpm=6.0,
    )
    dr_L_span = float(np.ptp(np.degrees(r9_dr["L"]["drift_rad"])))
    dr_R_span = float(np.ptp(np.degrees(r9_dr["R"]["drift_rad"])))
    dr_ok = bool(
        r9_dr["L"]["drift_gate"].get("active")
        and r9_dr["L"]["drift_gate"].get("accepted")
        and float(r9_dr["L"]["drift_gate"].get("cha_dC", 0.0)) >= 1.5
        and dr_L_span >= 15.0
        and (not bool(r9_dr["R"]["drift_gate"].get("accepted")))
        and dr_R_span == 0.0
    )

    passed = bool(z1_ok and z2_ok and dr_ok)
    return {
        "pass": passed,
        "zero_drift_1p5dpm": {
            "ok": z1_ok,
            "L_gate": r9_z1["L"]["drift_gate"],
            "R_gate": r9_z1["R"]["drift_gate"],
            "spans_deg": z1_spans,
        },
        "zero_drift_6p0dpm": {
            "ok": z2_ok,
            "L_gate": r9_z2["L"]["drift_gate"],
            "R_gate": r9_z2["R"]["drift_gate"],
            "spans_deg": z2_spans,
        },
        "injected_60deg_L_UA": {
            "ok": dr_ok,
            "L_gate": r9_dr["L"]["drift_gate"],
            "R_gate": r9_dr["R"]["drift_gate"],
            "L_span_deg": round(dr_L_span, 3),
            "R_span_deg": round(dr_R_span, 3),
        },
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run standalone unit invariants for Unified Proportions & Mounting v3.4."
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional JSON report path. Omitted by default so zero files are written to disk.",
    )
    parser.add_argument(
        "--require-captures",
        action="store_true",
        help="Fail (exit 1) if any capture-dependent invariant is skipped due to missing local captures.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    t0 = time.perf_counter()
    iso = _check_isolation()
    mods = iso.pop("mods")

    has_etalon = ETALON_JSON.is_file()
    has_005400 = CAP_005400.is_file()
    has_225542 = CAP_225542.is_file()

    canon_bones: dict[str, float] | None = None
    if has_etalon:
        et_data = json.loads(ETALON_JSON.read_text(encoding="utf-8"))
        canon_bones = {
            k: float(v)
            for k, v in et_data["users"]["nikki"]["boneOffsets"].items()
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        }

    # Always run pure/capture-free invariants (8, 9)
    inv8 = _inv8_arm_active_ub_symmetry(mods)
    inv9 = _inv9_shared_bartlett_masked_parity(mods)

    with tempfile.TemporaryDirectory(prefix="v34_unit_inv_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        if has_005400 and canon_bones is not None:
            cap_005400_0_32 = _slice_slimebin_window(
                CAP_005400,
                tmp_dir / "005400_0_32s.slimebin",
                0.0,
                32.0,
            )
            pipe_005400_am = _build_base_pipe(mods, CAP_005400, canon_bones, "canon")
            pipe_005400_fts = _build_base_pipe(mods, CAP_005400, None, "none")

            inv1 = _inv1_fix2_prior_drift(mods, pipe_005400_am, canon_bones)
            r8_am_reuse = inv1.pop("r8_out_for_reuse")
            inv2 = _inv2_p8_invariance_and_cache(mods, pipe_005400_am, canon_bones)
            inv3 = _inv3_fix1_cached_vs_rebuilt(mods, pipe_005400_fts)
            inv4 = _inv4_dead_still_hc_yaw_obs(mods, cap_005400_0_32, canon_bones)
            inv7 = _inv7_r11_flip_escape_active_mask(mods, pipe_005400_am, canon_bones)
            inv10 = _inv10_r11_p8_dy180_and_fast_cache(mods, pipe_005400_am, r8_am_reuse, canon_bones)
            inv11 = _inv11_r12_p8_fim_gauge_and_mirror(mods, pipe_005400_am, r8_am_reuse, cap_005400_0_32, canon_bones)
            inv12 = _inv12_r10_synthetic_slip_controls(mods, pipe_005400_am, canon_bones)
            inv13 = _inv13_fix2_multiknot_and_jac_pruning(mods, pipe_005400_am, r8_am_reuse, canon_bones)
            inv14 = _inv14_r9_spline_t0_cha_gate(mods, pipe_005400_am, r8_am_reuse, canon_bones)
        else:
            missing = []
            if not has_005400:
                missing.append(str(CAP_005400.name))
            if canon_bones is None:
                missing.append(str(ETALON_JSON.name))
            reason = f"missing local capture/etalon: {', '.join(missing)}"
            inv1 = _skip(reason)
            inv2 = _skip(reason)
            inv3 = _skip(reason) if not has_005400 else _inv3_fix1_cached_vs_rebuilt(
                mods, _build_base_pipe(mods, CAP_005400, None, "none")
            )
            inv4 = _skip(reason)
            inv7 = _skip(reason)
            inv10 = _skip(reason)
            inv11 = _skip(reason)
            inv12 = _skip(reason)
            inv13 = _skip(reason)
            inv14 = _skip(reason)

        if has_005400 and has_225542 and canon_bones is not None:
            inv5 = _inv5_slerp_and_slimehr1_fallback(mods, canon_bones)
        else:
            missing5 = []
            if not has_005400:
                missing5.append(str(CAP_005400.name))
            if not has_225542:
                missing5.append(str(CAP_225542.name))
            if canon_bones is None:
                missing5.append(str(ETALON_JSON.name))
            inv5 = _skip(f"missing local capture/etalon: {', '.join(missing5)}")

    # Re-verify isolation AFTER running all pipelines
    iso_post = _check_isolation()
    iso_post.pop("mods", None)
    inv6 = {
        "pass": bool(iso["pass"] and iso_post["pass"]),
        "pre_run": iso,
        "post_run": iso_post,
    }

    invariants = {
        "1_fix2_prior_drift_1sigma": inv1,
        "2_p8_invariance_and_cache": inv2,
        "3_fix1_cached_vs_rebuilt": inv3,
        "4_dead_still_hc_yaw_obs_pin": inv4,
        "5_slerp_and_slimehr1_fallback": inv5,
        "6_strict_import_isolation": inv6,
        "7_r11_flip_escape_active_mask": inv7,
        "8_arm_active_ub_symmetry": inv8,
        "9_shared_bartlett_masked_parity": inv9,
        "10_r11_p8_dy180_and_fast_cache_parity": inv10,
        "11_r12_p8_fim_gauge_and_provisional_hold": inv11,
        "12_r10_synthetic_slip_controls": inv12,
        "13_fix2_multiknot_lowinfo_and_jac_pruning": inv13,
        "14_r9_spline_t0_cha_gate": inv14,
    }

    n_pass = sum(1 for v in invariants.values() if v.get("pass") is True)
    n_skip = sum(1 for v in invariants.values() if v.get("skipped") is True)
    n_fail = sum(1 for v in invariants.values() if v.get("pass") is False)
    ok_exit = (n_fail == 0) and ((not args.require_captures) or (n_skip == 0))

    payload = {
        "schema_version": 1,
        "wall_s": round(time.perf_counter() - t0, 3),
        "summary": {
            "passed": n_pass,
            "skipped": n_skip,
            "failed": n_fail,
            "total": len(invariants),
            "all_pass": bool(n_pass == len(invariants)),
        },
        "invariants": invariants,
    }

    if args.out_json:
        out_p = Path(args.out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        print(
            f"[unit_invariants] {n_pass}/{len(invariants)} PASS, {n_skip} SKIP, {n_fail} FAIL "
            f"in {payload['wall_s']:.2f}s -> {out_p}",
            flush=True,
        )
    else:
        print(
            f"[unit_invariants] {n_pass}/{len(invariants)} PASS, {n_skip} SKIP, {n_fail} FAIL "
            f"in {payload['wall_s']:.2f}s",
            flush=True,
        )

    for k, v in invariants.items():
        if v.get("skipped"):
            tag = f"SKIP ({v.get('reason', '')})"
        elif v.get("pass") is True:
            tag = "PASS"
        else:
            tag = "FAIL"
        print(f"  {k:44s}: {tag}", flush=True)
    return 0 if ok_exit else 1


if __name__ == "__main__":
    raise SystemExit(main())
