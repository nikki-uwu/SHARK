"""R2: Input-boundary hygiene (R2A) on t_sample_s and universal 100 Hz preconditioning (R2B)."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import signal as ssig
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from gap_filler import fill_gap
from r1_loader import SENSORS

GRID_HZ = 100.0
DT_GRID = 1.0 / GRID_HZ
FS_MID_DEFAULT = 1000.0
PRECOND_FC_HZ = 40.0
KAISER_BETA = 8.0
HALF_WIN_S = 0.25

MAX_AGE_MS = 50.0
MAX_BRIDGE_S = 0.15  # native diagnostic derivatives and nominal rate estimation
MAX_REPAIR_S = 0.35   # maximum bracketed loss on the native clock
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
    """Deduplicate by sample clock, retaining new packets even at constant values.

    data and dedup remain accepted for compatibility with viewer exporters.
    """
    idx = np.where(valid_mask & np.isfinite(t_s))[0]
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
            eligible = base_ok & ~freeze
            fresh, _ = dedup_strict_time(t_s, None, eligible)
            cand = np.zeros_like(eligible)
            cand[fresh] = True
            rep_mask = eligible & ~cand

        jump = np.zeros(len(t_s), dtype=bool)
        u_idx, t_u = dedup_strict_time(t_s, None, cand)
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
        u_a, _ = dedup_strict_time(t_sa, None, base_ok)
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


def _missing_timestamp_only(st: dict[str, Any], pause: np.ndarray) -> np.ndarray:
    """The packet is unusable, but a clock loss alone needn't split a recording."""
    q = st["quat_xyzw"]
    sound = (st["connected"] & ~pause & np.all(np.isfinite(q), axis=1)
             & (np.abs(np.linalg.norm(q, axis=1) - 1.0) <= QUAT_NORM_TOL))
    missing = ~np.isfinite(st["t_sample_s"])
    if st["is_optical"]:
        sound &= np.all(np.isfinite(st["pos_xyz_m"]), axis=1)
    elif st.get("has_acceleration", True):
        t_sa = st["t_sample_acc_s"]
        missing |= ~np.isfinite(t_sa)
        amag = np.linalg.norm(st["lin_acc"], axis=1)
        imp_pad = _pad_mask_time(t_sa, np.isfinite(amag) & (amag > IMU_IMPACT_MPS2), IMPACT_PAD_S)
        sound &= np.isfinite(amag) & (amag <= IMU_IMPACT_MPS2) & ~imp_pad
    return sound & missing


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
    max_gap_s: float = MAX_REPAIR_S,
    *,
    is_position: bool = False,
    clock_loss: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """R2B: anti-alias intact spans separately, then repair bounded 100 Hz gaps."""
    idx, t_u = dedup_strict_time(t_raw, x_raw, valid_mask)
    hard_fault = artifact_bad if clock_loss is None else artifact_bad & ~clock_loss
    n_g = len(t_grid)
    dt_out = 1.0 / fs_out
    y_lin = np.zeros((n_g, 9 if is_quat else x_raw.shape[1]), dtype=np.float64)
    observed = np.zeros(n_g, dtype=bool)
    repairable = np.zeros(n_g, dtype=bool)

    if idx.size >= 2:
        dt_u = np.diff(t_u)
        ok_dt = dt_u[(dt_u > 0.0) & (dt_u <= MAX_BRIDGE_S)]
        med_dt = float(np.median(ok_dt)) if ok_dt.size else dt_out
        fs_raw = 1.0 / max(med_dt, 1e-6)
        fc_eff = min(fc_hz, 0.44 * fs_raw) if fs_raw < 60.0 else fc_hz
        fc_eff = max(0.5, min(fc_eff, 0.49 * fs_out))
        M = max(1, int(round(fs_mid / fs_out)), int(math.ceil(2.0 * fs_raw / fs_out)))
        fs_m = M * fs_out
        taps = 2 * int(round(HALF_WIN_S * fs_m)) + 1
        h_fir = _kaiser_fir(taps, round(fc_eff, 6), fs_m)

        # Detect gaps on the native clock before touching the 100 Hz grid.
        # Hard faults and gaps beyond the native time cap break filter support.
        gap_th = min(0.95 * MAX_BRIDGE_S, max(2.5 * med_dt, 0.045))
        bad_cs = np.r_[0, np.cumsum(hard_fault, dtype=np.int64)]
        fault = bad_cs[idx[1:] + 1] > bad_cs[idx[:-1]]
        hard = fault | (dt_u > max_gap_s + 1e-9)  # 1 ns round-off guard
        split = hard | (dt_u > gap_th)
        if clock_loss is not None and np.any(clock_loss):
            lost_cs = np.r_[0, np.cumsum(clock_loss, dtype=np.int64)]
            split |= lost_cs[idx[1:] + 1] > lost_cs[idx[:-1]]
        cuts = np.flatnonzero(split) + 1
        prev_end = None
        last_obs_end = None
        pending_hard_break = False
        hard_break_ticks = np.zeros(n_g, dtype=bool)
        for s, e in zip(np.r_[0, cuts], np.r_[cuts, idx.size]):
            if s and hard[s - 1]:
                prev_end = None
                pending_hard_break = True
            ts, ys = t_u[s:e], x_raw[idx[s:e]]
            i0 = int(np.searchsorted(t_grid, ts[0], "left"))
            i1 = int(np.searchsorted(t_grid, ts[-1], "right"))
            if e - s == 1 or i1 <= i0:
                # A tiny island can fall wholly between ticks. Preserve one
                # genuine return at its nearest tick, never extend the ends.
                if s == 0 or e == idx.size:
                    continue
                if (s > 0 and hard[s - 1]) and (e < idx.size and hard[e - 1]):
                    continue
                grid_pos = (ts - t_grid[0]) * fs_out
                j = int(np.argmin(np.abs(grid_pos - np.rint(grid_pos))))
                i0 = int(round(float(grid_pos[j])))
                if not (0 <= i0 < n_g) or observed[i0] or (last_obs_end is not None and i0 < last_obs_end):
                    continue
                i1 = i0 + 1
                y_lin[i0] = Rotation.from_quat(ys[j]).as_matrix().ravel() if is_quat else ys[j]
            else:
                t_m = t_grid[i0] + np.arange((i1-i0-1)*M + 1, dtype=np.float64) / fs_m
                t_m = np.clip(t_m, ts[0], ts[-1])  # sub-ulp endpoint round-off
                if is_quat:
                    x_m = Slerp(ts, Rotation.from_quat(ys))(t_m).as_matrix().reshape(-1, 9)
                else:
                    x_m = PchipInterpolator(ts, ys, axis=0)(t_m)
                if i1-i0 == 1:
                    y_lin[i0] = x_m[0]
                else:
                    y_lin[i0:i1] = ssig.resample_poly(x_m, 1, M, axis=0, window=h_fir, padtype="line")
            if pending_hard_break:
                if last_obs_end is not None and i0 <= last_obs_end:
                    hard_break_ticks[max(0, last_obs_end - 1) : min(n_g, i0 + 1)] = True
                pending_hard_break = False
            if prev_end is not None:
                repairable[prev_end:i0] = True
            observed[i0:i1] = True
            prev_end = i1
            last_obs_end = i1
    else:
        hard_break_ticks = np.zeros(n_g, dtype=bool)

    t_bad = np.sort(t_raw[hard_fault & np.isfinite(t_raw)])
    if t_bad.size:
        k = np.clip(np.searchsorted(t_bad, t_grid, "left"), 0, t_bad.size - 1)
        d_min = np.minimum(np.abs(t_bad[k] - t_grid), np.abs(t_bad[np.maximum(k - 1, 0)] - t_grid))
        blocked = d_min <= 0.75 * dt_out
        observed[blocked] = repairable[blocked] = False
    if np.any(hard_break_ticks):
        observed[hard_break_ticks] = repairable[hard_break_ticks] = False

    kind = "position" if is_position else "acceleration"
    values = y_lin
    R_lin = None
    if is_quat:
        kind = "rotation"
        R_lin = y_lin.reshape(n_g, 3, 3)
        values = np.broadcast_to(np.eye(3), R_lin.shape).copy()
        if np.any(observed):
            values[observed], _ = project_so3_mat_and_rot(R_lin[observed])

    # Work independently on each side of hard breaks. Only estimates extend
    # chunk support. They are never observations or derivative-safe samples.
    bridged = np.zeros(n_g, dtype=bool)
    if np.any(repairable):
        for a, b in contiguous_runs(observed | repairable):
            if not np.any(repairable[a:b]):
                continue
            filled, estimated = fill_gap(values[a:b], ~observed[a:b], kind)
            bridged[a:b] = estimated
            values[a:b][estimated] = filled[estimated]
        if is_quat:
            R_lin[bridged] = values[bridged]
    chunk_ok = observed | bridged
    return values, R_lin, observed, bridged, ~chunk_ok, chunk_ok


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
        t_sample_acc_s, lin_acc_raw, t_grid_s, valid_mask, artifact_bad, clock_loss=gd.get("_clock_loss")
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
    clock_loss = _missing_timestamp_only(st, pause)
    has_acc = bool(st.get("has_acceleration", True))

    R_so3, R_lin, oq, bq, dq, ckq = precond_resample_100hz(
        st["t_sample_s"], st["quat_xyzw"], t_grid_s, valid, artifact_bad, is_quat=True, clock_loss=clock_loss
    )
    assert R_lin is not None

    if has_acc:
        a_100, _, _, ba, da, cka = precond_resample_100hz(
            st["t_sample_acc_s"], st["lin_acc"], t_grid_s, valid, artifact_bad, clock_loss=clock_loss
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
        "_clock_loss": clock_loss,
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
        clock_loss = _missing_timestamp_only(st, pause)
        R_so3, R_lin, _, bq, dq, ckq = precond_resample_100hz(
            st["t_sample_s"], st["quat_xyzw"], t_grid_s, valid, ab, is_quat=True, clock_loss=clock_loss
        )
        assert R_lin is not None
        pos_100, _, _, bp, dp, ckp = precond_resample_100hz(
            st["t_sample_s"], st["pos_xyz_m"], t_grid_s, valid, ab, is_position=True, clock_loss=clock_loss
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
