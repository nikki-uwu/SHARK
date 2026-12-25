"""R2: Input-boundary hygiene (R2A) on t_sample_s and universal 100 Hz preconditioning (R2B)."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import signal as ssig
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from r1_loader import SENSORS

GRID_HZ = 100.0
DT_GRID = 1.0 / GRID_HZ
FS_MID_DEFAULT = 1000.0
PRECOND_FC_HZ = 40.0
KAISER_BETA = 8.0
HALF_WIN_S = 0.25

MAX_AGE_MS = 50.0
MAX_BRIDGE_S = 0.15
FREEZE_MIN_S = 0.15
MIN_DT_S = 5e-4
QUAT_NORM_TOL = 0.05
IMU_IMPACT_MPS2 = 45.0
IMU_FLATCLIP_MPS2 = 7.8 * 9.80665
IMU_RAIL_MPS2 = 7.0 * 9.80665
IMPACT_PAD_S = 0.015
OPT_JUMP_PAD_S = 0.020
OPT_JUMP_V_HEAD = 3.5
OPT_JUMP_OM_HEAD_DPS = 550.0
OPT_JUMP_V_HAND = 10.0
OPT_JUMP_OM_HAND_DPS = 2000.0


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) contiguous True runs in a 1D boolean mask."""
    if not np.any(mask):
        return []
    padded = np.concatenate([[False], mask, [False]])
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]
    return list(zip(starts.tolist(), ends.tolist()))


def project_so3_mat_and_rot(M: np.ndarray) -> tuple[np.ndarray, Rotation]:
    """Project (N, 3, 3) matrices onto proper SO(3) via batched polar SVD."""
    n = M.shape[0]
    if n == 0:
        empty = np.empty((0, 3, 3), dtype=np.float64)
        return empty, Rotation.from_matrix(np.eye(3, dtype=np.float64)[None], assume_valid=True)[:0]
    fin = np.all(np.isfinite(M), axis=(1, 2))
    safe = M
    if not np.all(fin):
        safe = np.broadcast_to(np.eye(3, dtype=np.float64), M.shape).copy()
        safe[fin] = M[fin]
    bad = ~fin | ~(np.linalg.det(safe) > 1e-6)
    if np.any(bad):
        if safe is M:
            safe = M.copy()
        safe[bad] = np.eye(3, dtype=np.float64)
    U, _, Vt = np.linalg.svd(safe)
    R_proj = U @ Vt
    neg = np.linalg.det(R_proj) < 0.0
    if np.any(neg):
        U[neg, :, -1] *= -1.0
        R_proj[neg] = U[neg] @ Vt[neg]
    return R_proj, Rotation.from_matrix(R_proj, assume_valid=True)


def _pad_mask_time(t_s: np.ndarray, bad: np.ndarray, pad_s: float) -> np.ndarray:
    """Expand True samples in bad by +/- pad_s along finite timestamps t_s."""
    if not np.any(bad) or pad_s <= 0.0:
        return bad
    fin = np.isfinite(t_s)
    t_bad = t_s[bad & fin]
    if t_bad.size == 0:
        return bad
    idx_fin = np.where(fin)[0]
    order = np.argsort(t_s[idx_fin], kind="mergesort")
    t_sorted = t_s[idx_fin[order]]
    starts = np.searchsorted(t_sorted, t_bad - pad_s, side="left")
    ends = np.searchsorted(t_sorted, t_bad + pad_s, side="right")
    diff = np.zeros(t_sorted.size + 1, dtype=np.int32)
    np.add.at(diff, starts, 1)
    np.add.at(diff, ends, -1)
    out = bad.copy()
    out[idx_fin[order[np.cumsum(diff[:-1]) > 0]]] = True
    return out


def dedup_strict_time(
    t_s: np.ndarray,
    data: np.ndarray | None,
    valid_mask: np.ndarray,
    dedup: bool = True,
    min_dt_s: float = MIN_DT_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Select valid (optionally bitwise-deduped) indices with strictly increasing t_s."""
    idx = np.where(valid_mask & np.isfinite(t_s))[0]
    if idx.size == 0:
        return idx, np.empty(0, dtype=np.float64)
    if dedup and data is not None and idx.size > 1:
        d = data[idx]
        keep = np.ones(idx.size, dtype=bool)
        keep[1:] = np.any(d[1:] != d[:-1], axis=tuple(range(1, d.ndim)))
        idx = idx[keep]
    t_arr = t_s[idx]
    if idx.size <= 1 or np.all(np.diff(t_arr) >= min_dt_s):
        return idx, t_arr
    keep_pos = [0]
    last_t = float(t_arr[0])
    for i in range(1, idx.size):
        ti = float(t_arr[i])
        if ti - last_t >= min_dt_s:
            keep_pos.append(i)
            last_t = ti
    kp = np.asarray(keep_pos, dtype=np.int64)
    return idx[kp], t_arr[kp]


def compute_deriv_observed_mask(
    observed_mask: np.ndarray,
    bridged_mask: np.ndarray,
    discarded_mask: np.ndarray,
    pad_samples: int = 1,
) -> np.ndarray:
    """Exclude bridged interiors, discarded samples, and +/- pad_samples adjacent endpoints."""
    non_obs = np.asarray(bridged_mask, dtype=bool) | np.asarray(discarded_mask, dtype=bool)
    if non_obs.size == 0:
        return np.zeros(0, dtype=bool)
    blocked = non_obs.copy()
    for k in range(1, max(0, pad_samples) + 1):
        blocked[k:] |= non_obs[:-k]
        blocked[:-k] |= non_obs[k:]
    return np.asarray(observed_mask, dtype=bool) & ~blocked


@lru_cache(maxsize=32)
def _kaiser_fir(numtaps: int, fc_hz: float, fs_hz: float) -> np.ndarray:
    """Cached linear-phase Kaiser-windowed anti-aliasing low-pass FIR."""
    return ssig.firwin(numtaps, cutoff=fc_hz, fs=fs_hz, window=("kaiser", KAISER_BETA))


def detect_raw_valid_mask(
    st: dict[str, Any],
    pause: np.ndarray,
    is_head: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """R2A: Binary raw hygiene on t_sample_s (never alters raw arrays).

    Returns (valid_mask, artifact_bad, stats) separating genuine faults from benign
    repeated poll / stale rows. SteamVR velocities are used only as the raw update gate.
    """
    t_s = st["t_sample_s"]
    q = st["quat_xyzw"]
    age = st["age_ms"]
    q_norm = np.linalg.norm(q, axis=1)
    struct_ok = (
        st["connected"]
        & ~pause
        & np.isfinite(age)
        & (age > -0.5)
        & np.isfinite(t_s)
        & np.all(np.isfinite(q), axis=1)
        & (np.abs(q_norm - 1.0) <= QUAT_NORM_TOL)
    )

    if st["is_optical"]:
        p = st["pos_xyz_m"]
        struct_ok &= np.all(np.isfinite(p), axis=1)
        base_ok = struct_ok & (age <= MAX_AGE_MS)
        freeze = np.zeros(len(t_s), dtype=bool)
        if len(t_s) >= 2:
            same = (
                np.all(p[1:] == p[:-1], axis=1)
                & np.all(q[1:] == q[:-1], axis=1)
                & base_ok[1:]
                & base_ok[:-1]
            )
            for s, e in contiguous_runs(same):
                if t_s[e] - t_s[s] > FREEZE_MIN_S:
                    cut = int(np.searchsorted(t_s[s:e + 1], t_s[s] + FREEZE_MIN_S, side="right")) + s
                    freeze[max(s + 1, cut):e + 1] = True

        is_v2 = ("ang_vel_rps" in st) and ("lin_vel_mps" in st)
        if is_v2:
            vel_ok = np.all(np.isfinite(st["ang_vel_rps"]), axis=1) & np.all(np.isfinite(st["lin_vel_mps"]), axis=1)
            upd = st["updated"] & vel_ok
            rep_mask = ~upd & base_ok & ~freeze
            cand = base_ok & ~freeze & upd
        else:
            same_pq = np.zeros(len(t_s), dtype=bool)
            if len(t_s) >= 2:
                same_pq[1:] = (
                    np.all(p[1:] == p[:-1], axis=1)
                    & np.all(q[1:] == q[:-1], axis=1)
                    & base_ok[1:]
                    & base_ok[:-1]
                    & ~freeze[1:]
                    & ~freeze[:-1]
                )
            rep_mask = same_pq
            cand = base_ok & ~freeze & ~same_pq

        jump = np.zeros(len(t_s), dtype=bool)
        u_idx, t_u = dedup_strict_time(t_s, np.concatenate([p, q], axis=1), cand, dedup=not is_v2)
        if u_idx.size >= 2:
            dt = np.diff(t_u)
            v = np.linalg.norm(np.diff(p[u_idx], axis=0), axis=1) / dt
            rot = Rotation.from_quat(q[u_idx])
            om = np.degrees((rot[:-1].inv() * rot[1:]).magnitude()) / dt
            v_lim = OPT_JUMP_V_HEAD if is_head else OPT_JUMP_V_HAND
            om_lim = OPT_JUMP_OM_HEAD_DPS if is_head else OPT_JUMP_OM_HAND_DPS
            hit = (v > v_lim) | (om > om_lim)
            if np.any(hit):
                jump[u_idx[1:][hit]] = True
                jump = _pad_mask_time(t_s, jump, OPT_JUMP_PAD_S)

        valid = cand & ~jump
        artifact_bad = ~(struct_ok & ~freeze & ~jump)
        stats = {
            "n_raw": int(len(t_s)),
            "base_bad": int(np.sum(~base_ok)),
            "freeze": int(np.sum(freeze)),
            "exact_repeat": int(np.sum(rep_mask)),
            "jump": int(np.sum(jump)),
            "fault": int(np.sum(artifact_bad)),
            "valid_n": int(np.sum(valid)),
        }
        return valid, artifact_bad, stats

    # IMU sensor
    has_acc = bool(st.get("has_acceleration", True))
    base_ok = struct_ok & (age <= MAX_AGE_MS)
    acc_bad = np.zeros(len(t_s), dtype=bool)
    if has_acc:
        a = st["lin_acc"]
        a_age = st.get("accel_age_ms", age)
        t_sa = st["t_sample_acc_s"]
        acc_ok = np.all(np.isfinite(a), axis=1) & np.isfinite(a_age) & (a_age > -0.5) & np.isfinite(t_sa)
        struct_ok &= acc_ok
        base_ok &= acc_ok & (a_age <= MAX_AGE_MS)
        amag = np.linalg.norm(a, axis=1)
        flat_clip = base_ok & (amag > IMU_FLATCLIP_MPS2)
        u_a, _ = dedup_strict_time(t_sa, a, base_ok, dedup=True)
        if u_a.size >= 3:
            au = a[u_a]
            am = np.linalg.norm(au, axis=1)
            rail = (
                (np.linalg.norm(au[1:-1] - au[:-2], axis=1) < 1e-4)
                & (np.linalg.norm(au[2:] - au[1:-1], axis=1) < 1e-4)
                & (am[1:-1] > IMU_RAIL_MPS2)
            )
            flat_clip[u_a[1:-1][rail]] = True
        impact = _pad_mask_time(t_sa, base_ok & (amag > IMU_IMPACT_MPS2), IMPACT_PAD_S)
        acc_bad = flat_clip | impact

    valid = base_ok & ~acc_bad
    # Exclude stale age > MAX_AGE_MS rows from artifact_bad so repeated earlier t_sample_s
    # timestamps never retroactively discard valid pre-gap grid samples.
    artifact_bad = ~(struct_ok & ~acc_bad)
    stats = {
        "n_raw": int(len(t_s)),
        "base_bad": int(np.sum(~base_ok)),
        "acc_bad": int(np.sum(acc_bad)),
        "has_acceleration": int(has_acc),
        "fault": int(np.sum(artifact_bad)),
        "valid_n": int(np.sum(valid)),
    }
    return valid, artifact_bad, stats


def precond_resample_100hz(
    t_raw: np.ndarray,
    x_raw: np.ndarray,
    t_grid: np.ndarray,
    valid_mask: np.ndarray,
    artifact_bad: np.ndarray,
    is_quat: bool = False,
    fc_hz: float = PRECOND_FC_HZ,
    fs_out: float = GRID_HZ,
    fs_mid: float = FS_MID_DEFAULT,
    max_gap_s: float = MAX_BRIDGE_S,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """R2B: Universal vector-in -> 100 Hz (40 Hz BW) Kaiser polyphase preconditioning."""
    idx, t_u = dedup_strict_time(t_raw, x_raw, valid_mask, dedup=True)
    n_g = len(t_grid)
    dt_out = 1.0 / fs_out
    vals = Rotation.from_quat(x_raw[idx]).as_matrix().reshape(len(idx), 9) if (is_quat and idx.size) else x_raw[idx].astype(np.float64)
    n_ch = 9 if is_quat else x_raw.shape[1]
    y_lin = np.zeros((n_g, n_ch), dtype=np.float64)
    chunk_ok = np.zeros(n_g, dtype=bool)
    med_dt = dt_out

    if idx.size >= 2:
        dt_u = np.diff(t_u)
        ok_dt = dt_u[(dt_u > 0.0) & (dt_u <= max_gap_s)]
        med_dt = float(np.median(ok_dt)) if ok_dt.size else dt_out
        fs_raw = 1.0 / max(med_dt, 1e-6)
        fc_eff = min(fc_hz, 0.44 * fs_raw) if fs_raw < 60.0 else fc_hz
        fc_eff = max(0.5, min(fc_eff, 0.49 * fs_out))
        M = max(1, int(round(fs_mid / fs_out)), int(math.ceil(2.0 * fs_raw / fs_out)))
        fs_m = M * fs_out
        taps = 2 * int(round(HALF_WIN_S * fs_m)) + 1
        h_fir = _kaiser_fir(taps, round(fc_eff, 6), fs_m)
        cuts = np.where((dt_u > max_gap_s) | (dt_u <= 0.0))[0] + 1
        for s, e in zip(np.r_[0, cuts].tolist(), np.r_[cuts, len(t_u)].tolist()):
            if e - s < 2:
                continue
            ts, ys = t_u[s:e], vals[s:e]
            i0 = int(np.searchsorted(t_grid, ts[0], "left"))
            i1 = int(np.searchsorted(t_grid, ts[-1], "right"))
            if i1 <= i0:
                continue
            if i1 - i0 == 1:
                y_lin[i0] = [np.interp(t_grid[i0], ts, ys[:, c]) for c in range(n_ch)]
            else:
                t_m = t_grid[i0] + np.arange((i1 - i0 - 1) * M + 1, dtype=np.float64) / fs_m
                if (e - s) >= 4:
                    x_m = CubicSpline(ts, ys, axis=0, bc_type="not-a-knot")(t_m)
                else:
                    x_m = np.column_stack([np.interp(t_m, ts, ys[:, c]) for c in range(n_ch)])
                y_lin[i0:i1] = ssig.resample_poly(x_m, 1, M, axis=0, window=h_fir, padtype="line")[:i1 - i0]
            chunk_ok[i0:i1] = True

    discarded = ~chunk_ok
    bridged = np.zeros(n_g, dtype=bool)
    if idx.size >= 2 and np.any(chunk_ok):
        gap_th = min(0.95 * max_gap_s, max(2.5 * med_dt, 0.045))
        hi = np.clip(np.searchsorted(t_u, t_grid, "left"), 1, len(t_u) - 1)
        bad_cs = np.r_[0, np.cumsum(artifact_bad.astype(np.int32))]
        bridged[chunk_ok] = (
            ((bad_cs[idx[hi[chunk_ok]] + 1] - bad_cs[idx[hi[chunk_ok] - 1]]) > 0)
            | ((t_u[hi[chunk_ok]] - t_u[hi[chunk_ok] - 1]) > gap_th)
        )
    if np.any(artifact_bad):
        t_bad = np.sort(t_raw[artifact_bad & np.isfinite(t_raw)])
        if t_bad.size:
            k = np.clip(np.searchsorted(t_bad, t_grid, "left"), 0, t_bad.size - 1)
            d_min = np.minimum(np.abs(t_bad[k] - t_grid), np.abs(t_bad[np.maximum(k - 1, 0)] - t_grid))
            discarded |= (d_min <= 0.75 * dt_out)
    bridged &= ~discarded
    observed = ~(discarded | bridged)

    if is_quat:
        R_lin = y_lin.reshape(n_g, 3, 3)
        R_so3 = np.broadcast_to(np.eye(3, dtype=np.float64), (n_g, 3, 3)).copy()
        if np.any(chunk_ok):
            R_so3[chunk_ok], _ = project_so3_mat_and_rot(R_lin[chunk_ok])
        return R_so3, R_lin, observed, bridged, discarded, chunk_ok
    return y_lin, None, observed, bridged, discarded, chunk_ok


def _merge_channel_masks(
    bq: np.ndarray,
    dq: np.ndarray,
    ckq: np.ndarray,
    bv: np.ndarray,
    dv: np.ndarray,
    ckv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Intersect channel chunk_ok masks and return pairwise-disjoint (obs, br, disc, ck, deriv_obs)."""
    ck = ckq & ckv
    disc = dq | dv | ~ck
    br = (bq | bv) & ~disc
    obs = ~(disc | br)
    deriv_obs = compute_deriv_observed_mask(obs, br, disc, pad_samples=1)
    return obs, br, disc, ck, deriv_obs


def update_imu_lin_acc_100hz(
    gd: dict[str, Any],
    t_sample_acc_s: np.ndarray,
    lin_acc_raw: np.ndarray,
    t_grid_s: np.ndarray,
    valid_mask: np.ndarray,
    artifact_bad: np.ndarray,
) -> None:
    """Re-run R2B precond_resample_100hz on polarity-corrected raw lin_acc preserving ck = ckq & cka."""
    a_100, _, _, ba, da, cka = precond_resample_100hz(
        t_sample_acc_s, lin_acc_raw, t_grid_s, valid_mask, artifact_bad, is_quat=False, fc_hz=PRECOND_FC_HZ
    )
    obs, br, disc, ck, deriv_obs = _merge_channel_masks(
        gd["_bq"], gd["_dq"], gd["_ckq"], ba, da, cka
    )
    gd["lin_acc"] = a_100
    gd["chunk_ok"] = ck
    gd["observed_mask"] = obs
    gd["bridged_mask"] = br
    gd["discarded_mask"] = disc
    gd["deriv_observed_mask"] = deriv_obs


def precondition_imu_stream(
    st: dict[str, Any],
    pause: np.ndarray,
    t_grid_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, int]]:
    """Run R2A + R2B for one IMU stream directly onto the 100 Hz (40 Hz BW) grid."""
    valid, artifact_bad, dc = detect_raw_valid_mask(st, pause, is_head=False)
    has_acc = bool(st.get("has_acceleration", True))

    R_so3, R_lin, oq, bq, dq, ckq = precond_resample_100hz(
        st["t_sample_s"], st["quat_xyzw"], t_grid_s, valid, artifact_bad, is_quat=True, fc_hz=PRECOND_FC_HZ
    )
    assert R_lin is not None

    if has_acc:
        a_100, _, _, ba, da, cka = precond_resample_100hz(
            st["t_sample_acc_s"], st["lin_acc"], t_grid_s, valid, artifact_bad, is_quat=False, fc_hz=PRECOND_FC_HZ
        )
        obs, br, disc, ck, deriv_obs = _merge_channel_masks(bq, dq, ckq, ba, da, cka)
    else:
        a_100 = np.zeros((len(t_grid_s), 3), dtype=np.float64)
        ck = ckq
        disc = dq | ~ck
        br = bq & ~disc
        obs = ~(disc | br)
        deriv_obs = compute_deriv_observed_mask(obs, br, disc, pad_samples=1)

    gd: dict[str, Any] = {
        "is_optical": False,
        "has_acceleration": has_acc,
        "R_so3": R_so3,
        "R_lin": R_lin,
        "lin_acc": a_100,
        "chunk_ok": ck,
        "observed_mask": obs,
        "bridged_mask": br,
        "discarded_mask": disc,
        "deriv_observed_mask": deriv_obs,
        "_bq": bq,
        "_dq": dq,
        "_ckq": ckq,
    }
    return valid, artifact_bad, gd, dc


def precondition_streams(loaded: dict[str, Any]) -> dict[str, Any]:
    """Run R2A binary hygiene + R2B universal 100 Hz (40 Hz BW) preconditioning across all sensors."""
    pause = loaded["pause_tracking"]

    t_max = 0.0
    for s in SENSORS:
        st = loaded["streams"][s]
        t_s = st["t_sample_s"]
        ok_t = st["connected"] & ~pause & np.isfinite(t_s)
        if np.any(ok_t):
            t_max = max(t_max, float(np.max(t_s[ok_t])))
    n_out = max(1, int(math.floor(t_max * GRID_HZ)) + 1)
    t_grid_s = np.arange(n_out, dtype=np.float64) * DT_GRID

    raw_valid_masks: dict[str, np.ndarray] = {}
    raw_artifact_bad: dict[str, np.ndarray] = {}
    grid_data: dict[str, dict[str, Any]] = {}
    dropped_counts: dict[str, dict[str, int]] = {}

    for s in SENSORS:
        st = loaded["streams"][s]
        if not st["is_optical"]:
            valid, ab, gd, dc = precondition_imu_stream(st, pause, t_grid_s)
            raw_valid_masks[s] = valid
            raw_artifact_bad[s] = ab
            grid_data[s] = gd
            dropped_counts[s] = dc
            continue

        valid, ab, dc = detect_raw_valid_mask(st, pause, is_head=(s == "HEAD"))
        R_so3, R_lin, _, bq, dq, ckq = precond_resample_100hz(
            st["t_sample_s"], st["quat_xyzw"], t_grid_s, valid, ab, is_quat=True, fc_hz=PRECOND_FC_HZ
        )
        assert R_lin is not None
        pos_100, _, _, bp, dp, ckp = precond_resample_100hz(
            st["t_sample_s"], st["pos_xyz_m"], t_grid_s, valid, ab, is_quat=False, fc_hz=PRECOND_FC_HZ
        )
        obs, br, disc, ck, deriv_obs = _merge_channel_masks(bq, dq, ckq, bp, dp, ckp)

        raw_valid_masks[s] = valid
        raw_artifact_bad[s] = ab
        grid_data[s] = {
            "is_optical": True,
            "R_so3": R_so3,
            "R_lin": R_lin,
            "pos": pos_100,
            "chunk_ok": ck,
            "observed_mask": obs,
            "bridged_mask": br,
            "discarded_mask": disc,
            "deriv_observed_mask": deriv_obs,
        }
        dropped_counts[s] = dc

    return {
        "t_grid_s": t_grid_s,
        "grid_hz": GRID_HZ,
        "raw_valid_masks": raw_valid_masks,
        "raw_artifact_bad": raw_artifact_bad,
        "grid_data": grid_data,
        "dropped_counts": dropped_counts,
    }
