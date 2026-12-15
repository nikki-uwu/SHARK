"""Continuous Curve & Excursion Evaluation + Diff Engine (Pure-NumPy Library).

Evaluates continuous per-tracker error time curves (Online - Ref) for heading yaw,
mounting offset, 3D strap offset, post-reset convergence, 3D controller hand
closure, and BgRef per-slot publication health across the entire usable timeline
without dropping pre-mount/xfer segments or applying hard arm sigma cliffs.

Pure ASCII. Zero scratch-directory imports.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent

SLOT_NAMES: tuple[str, ...] = (
    "HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA",
)
EDGE_NAMES_9: tuple[str, ...] = (
    "HIP->WAIST",
    "WAIST->CHEST",
    "HIP->L_TH",
    "HIP->R_TH",
    "L_TH->L_SH",
    "R_TH->R_SH",
    "CH->L_UA",
    "CH->R_UA",
    "HIP->CHEST",
)
# (parent_slot, child_slot) for the 8 body tree edges matching forensic_reconstruct.EDGES[:8]
EDGE_PAIRS_8: tuple[tuple[int, int], ...] = (
    (0, 1),  # E0 HIP->WAIST
    (1, 2),  # E1 WAIST->CHEST
    (0, 3),  # E2 HIP->L_TH
    (0, 4),  # E3 HIP->R_TH
    (3, 5),  # E4 L_TH->L_SH
    (4, 6),  # E5 R_TH->R_SH
    (2, 7),  # E6 CH->L_UA
    (2, 8),  # E7 CH->R_UA
)

try:
    import timeline_labels as _timeline_labels
except ImportError:
    try:
        from tools import timeline_labels as _timeline_labels  # type: ignore[no-redef]
    except ImportError:
        _timeline_labels = None  # type: ignore[assignment]


def _wrap_deg(a: np.ndarray | float) -> Any:
    with np.errstate(invalid="ignore"):
        return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _circular_mean_deg(vals_deg: np.ndarray, weights: np.ndarray | None = None) -> float:
    rad = np.radians(vals_deg)
    if weights is not None:
        s = float(np.sum(weights * np.sin(rad)))
        c = float(np.sum(weights * np.cos(rad)))
    else:
        s = float(np.sum(np.sin(rad)))
        c = float(np.sum(np.cos(rad)))
    if math.hypot(s, c) < 1e-12:
        return 0.0
    return math.degrees(math.atan2(s, c))


def _load_timeline_safe(
    recording_name_or_stem: str,
    timelines_dir: Path | None = None,
    eval_windows_path: Path | None = None,
) -> dict[str, Any] | None:
    if _timeline_labels is None:
        return None
    fn = getattr(_timeline_labels, "load_recording_timeline", None)
    if fn is None:
        return None
    try:
        return fn(recording_name_or_stem, timelines_dir=timelines_dir, eval_windows_path=eval_windows_path)
    except Exception:
        return None


def _build_exclude_mask_safe(
    t_s: np.ndarray,
    timeline: dict[str, Any] | None,
    n_slots: int = 9,
) -> np.ndarray:
    n = int(len(t_s))
    if timeline is None or _timeline_labels is None:
        return np.zeros((n, n_slots), dtype=bool)
    fn = getattr(_timeline_labels, "build_artifact_exclude_mask", None)
    if fn is None:
        return np.zeros((n, n_slots), dtype=bool)
    try:
        m = np.asarray(fn(t_s, timeline, n_slots=n_slots), dtype=bool)
        if m.shape == (n, n_slots):
            return m
    except Exception:
        pass
    return np.zeros((n, n_slots), dtype=bool)


def _classify_interval_safe(
    t0_s: float,
    t1_s: float,
    slot_idx: int,
    timeline: dict[str, Any] | None,
) -> dict[str, Any]:
    default = {
        "classification": "clean",
        "artifact_ids": [],
        "artifact_kinds": [],
        "segment_labels": [],
        "overlap_frac": 0.0,
    }
    if timeline is None or _timeline_labels is None:
        return default
    fn = getattr(_timeline_labels, "classify_interval", None)
    if fn is None:
        return default
    try:
        res = fn(float(t0_s), float(t1_s), int(slot_idx), timeline)
        if isinstance(res, dict):
            return {
                "classification": str(res.get("classification", "clean")),
                "artifact_ids": list(res.get("artifact_ids") or []),
                "artifact_kinds": list(res.get("artifact_kinds") or []),
                "segment_labels": list(res.get("segment_labels") or []),
                "overlap_frac": round(float(res.get("overlap_frac", 0.0)), 4),
            }
    except Exception:
        pass
    return default


def _quat_xyzw_to_rotmat_3x3(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q[0] / n, q[1] / n, q[2] / n, q[3] / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def _rotmat_to_quat_xyzw_list(R: np.ndarray) -> list[float]:
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(n) or n <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    inv = 1.0 / n
    if w < 0.0:
        inv = -inv
    return [float(x * inv), float(y * inv), float(z * inv), float(w * inv)]


def _rot_y_3x3(rad: float) -> np.ndarray:
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _extract_ref_meta(ref: dict[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if "__meta_json__" in ref and ref["__meta_json__"] is not None:
        raw = ref["__meta_json__"]
        try:
            text = str(raw.item()) if hasattr(raw, "item") else str(raw)
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                meta.update(parsed)
        except Exception:
            pass
    for k in ("stand_hmd_y", "mode_6t", "segment_boundaries", "rec_id", "bo", "proportions_source"):
        if k in ref and ref[k] is not None and k not in meta:
            meta[k] = ref[k]
    return meta


def _extract_finite_bone_offsets(meta: dict[str, Any]) -> dict[str, float]:
    bo_raw = meta.get("bo")
    if not isinstance(bo_raw, dict):
        return {}
    bone_offsets: dict[str, float] = {}
    for bk, bv in bo_raw.items():
        if (
            isinstance(bk, str)
            and bk
            and isinstance(bv, (int, float))
            and not isinstance(bv, bool)
        ):
            fv = float(bv)
            if math.isfinite(fv):
                bone_offsets[bk] = fv
    return bone_offsets


def build_equalize_seed_from_ref(
    ref: dict[str, Any],
    slimebin_path: str | Path | None = None,
    t_start_s: float = 0.0,
    *,
    f_start: int | None = None,
    duration_s: float | None = None,
    layout: int | None = None,
) -> dict[str, Any]:
    """Build an Equalize seed dict matching Viewer `Equalize @ t_start_s`.

    Single canonical seed builder shared by `run_ref_spike_gate.py`,
    `shark_replay_viewer.py`, and `plot_ref_seeded_divergence.py`, including
    canonical reference `bone_offsets`, `spine_w_sm`, `spine_floor_gain`,
    `use_raw_mount_override` for `xfer_*` / `batch_mount` segments,
    `calibrated_mounting_mode=True`, and `carry_attachment` readiness
    (`raw_mount_override_rc`, `raw_mount_left_xyzw`, `raw_mount_right_xyzw`).
    """
    t_s = np.asarray(ref["t_s"], dtype=np.float64)
    rc = np.asarray(ref["rc"], dtype=np.int32)
    n = int(len(t_s))
    if n < 2:
        raise ValueError(f"Reference too short for Equalize seed: n={n}")

    if f_start is not None:
        f_start_i = int(np.clip(int(f_start), 0, n - 1))
    elif float(t_start_s) <= 0.0:
        f_start_i = 0
    else:
        f_start_i = int(np.clip(np.searchsorted(t_s, float(t_start_s)), 0, n - 1))
        f_ahead = int(np.clip(np.searchsorted(t_s, float(t_s[f_start_i]) + 0.025), f_start_i, n - 1))
        if rc[f_ahead] != rc[f_start_i]:
            idx_r = np.where(rc == rc[f_ahead])[0]
            if len(idx_r) > 0:
                f_start_i = int(idx_r[0])

    t_start = float(t_s[f_start_i])
    if duration_s is None:
        f_end = n - 1
        eff_dur_s = float(t_s[f_end] - t_start)
    else:
        t_end_target = t_start + float(duration_s)
        f_end = int(np.clip(np.searchsorted(t_s, t_end_target), min(n - 1, f_start_i + 1), n - 1))
        eff_dur_s = float(duration_s)

    meta = _extract_ref_meta(ref)
    mode_6t = bool(meta.get("mode_6t", False)) if layout is None else (int(layout) == 6)
    eff_layout = 6 if mode_6t else 9

    yaw_drift = np.asarray(ref["yaw_drift_deg"][f_start_i], dtype=np.float64)
    sigma_yaw = (
        np.asarray(ref["sigma_yaw_deg"][f_start_i], dtype=np.float64)
        if ("sigma_yaw_deg" in ref and ref["sigma_yaw_deg"] is not None)
        else np.full(9, 1.5, dtype=np.float64)
    )
    if "u_hat" in ref and ref["u_hat"] is not None:
        u_hat_ref = np.asarray(ref["u_hat"][f_start_i], dtype=np.float64)
    else:
        u_hat_ref = np.zeros((9, 6), dtype=np.float64)
    if u_hat_ref.shape[0] < 9:
        pad = np.zeros((9, 6), dtype=np.float64)
        pad[: u_hat_ref.shape[0], : u_hat_ref.shape[1]] = u_hat_ref
        u_hat_ref = pad

    u_ch_vec = (
        np.asarray(ref["u_ch_vec"][f_start_i], dtype=np.float64)
        if ("u_ch_vec" in ref and ref["u_ch_vec"] is not None)
        else np.array([0.0, 0.45, -0.10], dtype=np.float64)
    )
    m_ref_deg = (
        np.asarray(ref["m_ref_deg"][f_start_i], dtype=np.float64)
        if ("m_ref_deg" in ref and ref["m_ref_deg"] is not None)
        else np.zeros(9, dtype=np.float64)
    )
    psi_seg_rad = (
        np.asarray(ref["psi_seg_rad"][f_start_i], dtype=np.float64)
        if ("psi_seg_rad" in ref and ref["psi_seg_rad"] is not None)
        else np.zeros(9, dtype=np.float64)
    )
    psi_seg_rad_by_rc: dict[str, list[float]] = {}
    if "psi_seg_rad" in ref and ref["psi_seg_rad"] is not None:
        psi_all = np.asarray(ref["psi_seg_rad"], dtype=np.float64)
        rc_slice = rc[f_start_i : f_end + 1]
        for rc_val in np.unique(rc_slice):
            rel_idx = int(np.argmax(rc_slice == rc_val))
            psi_rc = psi_all[f_start_i + rel_idx]
            psi_seg_rad_by_rc[str(int(rc_val))] = [
                float(x) if np.isfinite(x) else 0.0 for x in psi_rc
            ]

    is_upright = (
        bool(ref["is_upright_obs"][f_start_i])
        if ("is_upright_obs" in ref and ref["is_upright_obs"] is not None)
        else True
    )
    default_hmd_y = (
        float(ref["native_pos"][f_start_i, 0, 1])
        if ("native_pos" in ref and ref["native_pos"] is not None)
        else 1.70
    )
    stand_hmd_y = float(meta.get("stand_hmd_y", default_hmd_y))
    if not math.isfinite(stand_hmd_y) or stand_hmd_y <= 0.25:
        stand_hmd_y = 1.70

    u_min_eig = [60.0] * 9
    seg_id_val = (
        int(ref["seg_id"][f_start_i])
        if ("seg_id" in ref and ref["seg_id"] is not None)
        else -1
    )
    for sb in meta.get("segment_boundaries") or []:
        if int(sb.get("sub_idx", -2)) == seg_id_val or (
            int(sb.get("s0", -1)) <= f_start_i < int(sb.get("s1", -1))
        ):
            um = sb.get("u_min_eig", {}) or {}
            for ei, ename in enumerate(EDGE_NAMES_9):
                val = float(um.get(ename, 60.0))
                if math.isfinite(val) and val > 0.0:
                    u_min_eig[ei] = float(np.clip(val, 45.0, 200.0))
            break

    drift_rate_dpm = [0.0] * 9
    for key in ("drift_rate_dpm", "b_pcb_dpm", "yaw_rate_dpm"):
        if key in ref and ref[key] is not None:
            arr = np.asarray(ref[key], dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == 9:
                drift_rate_dpm = [float(x) if np.isfinite(x) else 0.0 for x in arr[f_start_i]]
            elif arr.ndim == 1 and arr.shape[0] == 9:
                drift_rate_dpm = [float(x) if np.isfinite(x) else 0.0 for x in arr]
            break

    seed: dict[str, Any] = {
        "f_start": int(f_start_i),
        "f_end": int(f_end),
        "t_start_s": t_start,
        "t_end_s": float(t_s[f_end]),
        "duration_s": eff_dur_s,
        "rc_start": int(rc[f_start_i]),
        "layout": eff_layout,
        "calibrated_mounting_mode": True,
        "stand_hmd_y": stand_hmd_y,
        "is_upright_start": is_upright,
        "yaw_drift_deg": [float(x) if np.isfinite(x) else 0.0 for x in yaw_drift],
        "sigma_yaw_deg": [float(x) if np.isfinite(x) else 1.5 for x in sigma_yaw],
        "u_hat_ref": [[float(c) if np.isfinite(c) else 0.0 for c in u_hat_ref[e]] for e in range(9)],
        "u_min_eig": u_min_eig,
        "u_ch_vec": [float(x) if np.isfinite(x) else 0.0 for x in u_ch_vec],
        "m_ref_deg": [float(x) if np.isfinite(x) else 0.0 for x in m_ref_deg],
        "psi_seg_rad": [float(x) if np.isfinite(x) else 0.0 for x in psi_seg_rad],
        "psi_seg_rad_by_rc": psi_seg_rad_by_rc,
        "drift_rate_dpm": drift_rate_dpm,
        "spine_w_sm": 0.0,
        "spine_floor_gain": 1.0,
        "use_raw_mount_override": False,
    }
    if slimebin_path is not None:
        seed["slimebin_path"] = str(Path(slimebin_path))

    # 1. Exact reference skeleton proportions (`bo`) so Equalize (both SHARK and
    #    Stock --shark-off) starts on the exact same bone lengths as `ref_v4_3`
    #    instead of stale `.meta.json` boneOffsets. Gracefully omitted if unavailable.
    bone_offsets = _extract_finite_bone_offsets(meta)
    if bone_offsets:
        seed["bone_offsets"] = bone_offsets
        seed["seed_proportions_source"] = str(meta.get("proportions_source") or "ref_bo")

    # 2. AnalyticalSmoothSpine steady-state EMA init (pre-step state is f_start_i - 1).
    if f_start_i > 0:
        if "spine_w_sm" in ref and ref["spine_w_sm"] is not None:
            v = float(ref["spine_w_sm"][f_start_i - 1])
            if math.isfinite(v):
                seed["spine_w_sm"] = float(np.clip(v, 0.0, 1.0))
        if "spine_floor_gain" in ref and ref["spine_floor_gain"] is not None:
            v = float(ref["spine_floor_gain"][f_start_i - 1])
            if math.isfinite(v):
                seed["spine_floor_gain"] = float(np.clip(v, 0.25, 1.0))

    # 3. Exact R_meas_0 = Ry(psi_seg) * R_raw * L_mount reconstruction for xfer_* / batch_mount segments.
    req = ("L_mount_ref", "psi_seg_rad", "m_ref_deg", "imu_raw_rot", "imu_adj_rot")
    if all(k in ref and ref[k] is not None for k in req):
        if "slot_present" in ref and ref["slot_present"] is not None:
            slot_present = np.asarray(ref["slot_present"], dtype=bool).copy()
        else:
            slot_present = np.ones(9, dtype=bool)
        if mode_6t:
            slot_present[[1, 7, 8]] = False

        psi0 = np.asarray(ref["psi_seg_rad"][f_start_i], dtype=np.float64)
        L_ref0 = np.asarray(ref["L_mount_ref"][f_start_i], dtype=np.float64)
        m_apply = np.radians(np.asarray(ref["m_ref_deg"][f_start_i], dtype=np.float64))
        if mode_6t:
            m_apply[1] = m_apply[0]
        for ka in (7, 8):
            if not slot_present[ka]:
                m_apply[ka] = m_apply[2]

        raw_f0 = np.asarray(ref["imu_raw_rot"][f_start_i], dtype=np.float64)
        adj_f0 = np.asarray(ref["imu_adj_rot"][f_start_i], dtype=np.float64)
        conn_f0 = (
            np.asarray(ref["imu_connected"][f_start_i], dtype=bool)
            if ("imu_connected" in ref and ref["imu_connected"] is not None)
            else np.ones(9, dtype=bool)
        )

        L_sess = np.zeros((9, 3, 3), dtype=np.float64)
        max_diff_deg = 0.0
        for k in range(9):
            if not slot_present[k]:
                L_sess[k] = np.eye(3, dtype=np.float64)
                continue
            L_k = L_ref0[k] @ _rot_y_3x3(float(m_apply[k]))
            if not np.all(np.isfinite(L_k)):
                L_sess[k] = np.eye(3, dtype=np.float64)
                continue
            u_svd, _, vt_svd = np.linalg.svd(L_k)
            L_k = u_svd @ vt_svd
            if np.linalg.det(L_k) < 0.0:
                u_svd[:, -1] *= -1.0
                L_k = u_svd @ vt_svd
            L_sess[k] = L_k

            if conn_f0[k]:
                R_raw = _quat_xyzw_to_rotmat_3x3(raw_f0[k]) if raw_f0.ndim == 2 else raw_f0[k]
                R_adj = _quat_xyzw_to_rotmat_3x3(adj_f0[k]) if adj_f0.ndim == 2 else adj_f0[k]
                R_m0 = _rot_y_3x3(float(psi0[k])) @ R_raw @ L_k
                tr = float(np.trace(R_adj.T @ R_m0))
                ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
                if ang_deg > max_diff_deg:
                    max_diff_deg = ang_deg

        seed["raw_mount_diff_deg"] = round(float(max_diff_deg), 4)
        if max_diff_deg > 0.05:
            q_left: list[list[float]] = []
            q_right: list[list[float]] = []
            for k in range(9):
                if slot_present[k]:
                    ha = 0.5 * float(psi0[k])
                    ql = [0.0, math.sin(ha), 0.0, math.cos(ha)]
                    if ql[3] < 0.0:
                        ql = [-c for c in ql]
                    q_left.append(ql)
                    q_right.append(_rotmat_to_quat_xyzw_list(L_sess[k]))
                else:
                    q_left.append([0.0, 0.0, 0.0, 1.0])
                    q_right.append([0.0, 0.0, 0.0, 1.0])
            seed["use_raw_mount_override"] = True
            seed["raw_mount_override_rc"] = int(seed["rc_start"])
            seed["raw_mount_left_xyzw"] = q_left
            seed["raw_mount_right_xyzw"] = q_right

    return seed


def _compute_dt(t_s: np.ndarray) -> np.ndarray:
    n = int(len(t_s))
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.array([0.00625], dtype=np.float64)
    d0 = float(np.median(np.diff(t_s[: min(400, n)])))
    if not math.isfinite(d0) or d0 <= 0.0:
        d0 = 0.00625
    dt = np.diff(t_s, prepend=t_s[0] - d0)
    return np.clip(dt, 1e-4, 0.25)


def detect_sustained_excursions(
    t_s: np.ndarray,
    err_deg: np.ndarray,
    valid_mask: np.ndarray,
    threshold_deg: float = 10.0,
    min_dur_s: float = 2.0,
    max_gap_s: float = 0.5,
    obs_yaw: np.ndarray | None = None,
    sigma_yaw: np.ndarray | None = None,
    slot_idx: int = 0,
    timeline: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Detect sustained excursions where `|err_deg| > threshold_deg`, bridging dips `< max_gap_s`."""
    t_arr = np.asarray(t_s, dtype=np.float64)
    e_arr = _wrap_deg(np.asarray(err_deg, dtype=np.float64))
    v_arr = np.asarray(valid_mask, dtype=bool)
    n = int(len(t_arr))
    if n < 2:
        return []

    valid = v_arr & np.isfinite(e_arr) & np.isfinite(t_arr)
    active = valid & (np.abs(e_arr) > float(threshold_deg))
    idx = np.flatnonzero(active)
    if idx.size < 2:
        return []

    # Bridge brief dips strictly < max_gap_s inside a continuous excursion.
    splits = np.flatnonzero(np.diff(t_arr[idx]) >= float(max_gap_s)) + 1
    groups = np.split(idx, splits)

    dt_arr = _compute_dt(t_arr)
    obs_arr = np.asarray(obs_yaw, dtype=np.float64) if obs_yaw is not None else None
    sig_arr = np.asarray(sigma_yaw, dtype=np.float64) if sigma_yaw is not None else None
    slot_name = SLOT_NAMES[slot_idx] if 0 <= int(slot_idx) < len(SLOT_NAMES) else f"SLOT_{slot_idx}"

    out: list[dict[str, Any]] = []
    for g in groups:
        i0 = int(g[0])
        i1 = int(g[-1])
        t0 = float(t_arr[i0])
        t1 = float(t_arr[i1])
        dur = max(0.0, t1 - t0)
        if dur < float(min_dur_s):
            continue
        sl = slice(i0, i1 + 1)
        m_sub = valid[sl]
        if not np.any(m_sub):
            continue
        e_sub = e_arr[sl][m_sub]
        w_sub = dt_arr[sl][m_sub]
        w_sum = float(np.sum(w_sub))
        if w_sum <= 0.0:
            mean_abs = float(np.mean(np.abs(e_sub)))
            signed_mean = _circular_mean_deg(e_sub)
        else:
            mean_abs = float(np.sum(np.abs(e_sub) * w_sub) / w_sum)
            signed_mean = _circular_mean_deg(e_sub, w_sub)
        peak_abs = float(np.max(np.abs(e_sub)))

        if dur >= 10.0:
            tier = "10s"
        elif dur >= 5.0:
            tier = "5s"
        else:
            tier = "2s"

        obs_mean: float | None = None
        if obs_arr is not None and len(obs_arr) == n:
            ov = obs_arr[sl][m_sub]
            fin = ov[np.isfinite(ov)]
            if fin.size > 0:
                obs_mean = round(float(np.mean(fin)), 4)

        sig_mean: float | None = None
        if sig_arr is not None and len(sig_arr) == n:
            sv = sig_arr[sl][m_sub]
            fin = sv[np.isfinite(sv)]
            if fin.size > 0:
                sig_mean = round(float(np.mean(fin)), 4)

        cls = _classify_interval_safe(t0, t1, int(slot_idx), timeline)
        out.append({
            "slot_idx": int(slot_idx),
            "slot": slot_name,
            "tier": tier,
            "t0_s": round(t0, 3),
            "t1_s": round(t1, 3),
            "dur_s": round(dur, 3),
            "valid_dur_s": round(min(dur, w_sum), 3),
            "peak_abs_deg": round(peak_abs, 3),
            "mean_abs_deg": round(mean_abs, 3),
            "signed_mean_deg": round(signed_mean, 3),
            "obs_yaw_mean": obs_mean,
            "sigma_yaw_mean": sig_mean,
            "classification": cls["classification"],
            "artifact_ids": cls["artifact_ids"],
            "artifact_kinds": cls["artifact_kinds"],
            "segment_labels": cls["segment_labels"],
            "overlap_frac": cls["overlap_frac"],
        })
    return out


def _ols_slope_deg_per_min(t_s: np.ndarray, err_deg: np.ndarray) -> float | None:
    if t_s.size < 2:
        return None
    t_span = float(t_s[-1] - t_s[0])
    if t_span < 10.0:
        return None
    t_min = (t_s - t_s[0]) / 60.0
    tm = float(np.mean(t_min))
    em = float(np.mean(err_deg))
    dt_c = t_min - tm
    denom = float(np.dot(dt_c, dt_c))
    if denom <= 1e-12:
        return 0.0
    slope = float(np.dot(dt_c, err_deg - em) / denom)
    return slope if math.isfinite(slope) else None


def compute_continuous_slot_metrics(
    t_s: np.ndarray,
    dt_s: np.ndarray,
    err_deg: np.ndarray,
    valid_mask: np.ndarray,
    rc: np.ndarray | None = None,
    circular: bool = True,
) -> dict[str, Any]:
    """Compute time-weighted continuous error metrics and segment drift slopes."""
    t_arr = np.asarray(t_s, dtype=np.float64)
    dt_arr = np.asarray(dt_s, dtype=np.float64)
    e_raw = np.asarray(err_deg, dtype=np.float64)
    e_arr = _wrap_deg(e_raw) if circular else e_raw
    m = (
        np.asarray(valid_mask, dtype=bool)
        & np.isfinite(e_arr)
        & np.isfinite(dt_arr)
        & np.isfinite(t_arr)
        & (dt_arr > 0.0)
    )
    n_valid = int(np.sum(m))
    if n_valid == 0:
        return {
            "n_valid": 0,
            "usable_s": 0.0,
            "area_abs_deg_s": 0.0,
            "mae_deg": None,
            "signed_mean_deg": None,
            "std_deg": None,
            "rms_deg": None,
            "median_abs_deg": None,
            "p95_abs_deg": None,
            "max_abs_deg": None,
            "drift_slope_deg_per_min": None,
            "max_seg_drift_slope_deg_per_min": None,
            "pct_gt_10deg": 0.0,
            "dur_gt_10deg_s": 0.0,
        }

    ev = e_arr[m]
    tv = t_arr[m]
    wv = dt_arr[m]
    av = np.abs(ev)
    usable_s = float(np.sum(wv))
    area_abs = float(np.sum(av * wv))
    mae = area_abs / usable_s
    if circular:
        signed_mean = _circular_mean_deg(ev, wv)
        diff_mean = _wrap_deg(ev - signed_mean)
    else:
        signed_mean = float(np.sum(ev * wv) / usable_s)
        diff_mean = ev - signed_mean
    rms = math.sqrt(float(np.sum((ev * ev) * wv) / usable_s))
    var = max(0.0, float(np.sum((diff_mean ** 2) * wv) / usable_s))
    std = math.sqrt(var)
    p50 = float(np.median(av))
    p95 = float(np.percentile(av, 95))
    max_abs = float(np.max(av))
    dur_gt10 = float(np.sum(wv[av > 10.0]))
    pct_gt10 = 100.0 * dur_gt10 / usable_s

    ev_for_global_slope = np.degrees(np.unwrap(np.radians(ev))) if circular else ev
    global_slope = _ols_slope_deg_per_min(tv, ev_for_global_slope)
    max_seg_slope: float | None = None
    has_rc_breaks = False
    if rc is not None and len(rc) == len(t_arr):
        rc_arr = np.asarray(rc, dtype=np.int32)
        breaks = np.flatnonzero(rc_arr[1:] != rc_arr[:-1]) + 1
        has_rc_breaks = breaks.size > 0
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [len(t_arr)]))
        seg_slopes: list[float] = []
        for s0, s1 in zip(starts.tolist(), ends.tolist()):
            ms = m[s0:s1]
            if not np.any(ms):
                continue
            seg_usable = float(np.sum(dt_arr[s0:s1][ms]))
            if seg_usable < 45.0:
                continue
            seg_e = e_arr[s0:s1][ms]
            if circular:
                seg_e = np.degrees(np.unwrap(np.radians(seg_e)))
            slp = _ols_slope_deg_per_min(t_arr[s0:s1][ms], seg_e)
            if slp is not None:
                seg_slopes.append(abs(slp))
        if seg_slopes:
            max_seg_slope = max(seg_slopes)
    if (not has_rc_breaks) and max_seg_slope is None and global_slope is not None and usable_s >= 45.0:
        max_seg_slope = abs(global_slope)

    return {
        "n_valid": n_valid,
        "usable_s": round(usable_s, 3),
        "area_abs_deg_s": round(area_abs, 3),
        "mae_deg": round(mae, 4),
        "signed_mean_deg": round(signed_mean, 4),
        "std_deg": round(std, 4),
        "rms_deg": round(rms, 4),
        "median_abs_deg": round(p50, 4),
        "p95_abs_deg": round(p95, 4),
        "max_abs_deg": round(max_abs, 4),
        "drift_slope_deg_per_min": None if global_slope is None else round(global_slope, 4),
        "max_seg_drift_slope_deg_per_min": None if max_seg_slope is None else round(max_seg_slope, 4),
        "pct_gt_10deg": round(pct_gt10, 3),
        "dur_gt_10deg_s": round(dur_gt10, 3),
    }


def compute_post_reset_convergence(
    t_s: np.ndarray,
    dt_s: np.ndarray,
    rc: np.ndarray,
    yaw_err_deg: np.ndarray,
    applied_yaw_deg: np.ndarray,
    valid_mask: np.ndarray,
    slot_idx: int,
    timeline: dict[str, Any] | None = None,
    *,
    valid_base_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Evaluate post-reset lock speed, 60 s MAE, and dead-flat plateaus per reset."""
    t_arr = np.asarray(t_s, dtype=np.float64)
    dt_arr = np.asarray(dt_s, dtype=np.float64)
    rc_arr = np.asarray(rc, dtype=np.int32)
    e_arr = np.asarray(yaw_err_deg, dtype=np.float64)
    app_arr = np.asarray(applied_yaw_deg, dtype=np.float64)
    v_arr = np.asarray(valid_mask, dtype=bool) & np.isfinite(e_arr) & np.isfinite(t_arr) & (dt_arr > 0.0)
    vb_arr = (
        np.asarray(valid_base_mask, dtype=bool) & np.isfinite(e_arr) & np.isfinite(t_arr) & (dt_arr > 0.0)
        if valid_base_mask is not None
        else v_arr
    )
    n = int(len(t_arr))
    if n < 2:
        return []

    breaks = np.flatnonzero(rc_arr[1:] != rc_arr[:-1]) + 1
    if breaks.size == 0:
        return []

    out: list[dict[str, Any]] = []
    b_list = breaks.tolist()
    for bi_idx, b in enumerate(b_list):
        t_r = float(t_arr[b])
        rc_new = int(rc_arr[b])
        cls_rst = _classify_interval_safe(t_r - 0.5, t_r + 2.0, int(slot_idx), timeline)
        if cls_rst["classification"] == "labeled_artifact":
            continue

        next_b = b_list[bi_idx + 1] if (bi_idx + 1) < len(b_list) else n
        t_lim = t_r + 120.0
        end_i = int(np.searchsorted(t_arr[b:next_b], t_lim, side="right")) + b
        end_i = max(b + 1, min(next_b, end_i))
        sl = slice(b, end_i)

        t_w = t_arr[sl]
        dt_w = dt_arr[sl]
        e_w = e_arr[sl]
        app_w = app_arr[sl]
        v_w = v_arr[sl]
        vb_w = vb_arr[sl]

        # Initial error: first 2.0 s median |e| (fallback 5.0 s if first 2 s has no valid frames).
        m_init = v_w & (t_w <= t_r + 2.0)
        if not np.any(m_init):
            m_init = v_w & (t_w <= t_r + 5.0)
        initial_err = float(np.median(np.abs(e_w[m_init]))) if np.any(m_init) else None

        # t_lock_s: first time |e| <= 5.0 deg held continuously for >= 2.0 s on valid frames.
        t_lock_s: float | None = None
        v_idx = np.flatnonzero(v_w)
        if v_idx.size >= 3:
            run_start_t: float | None = None
            prev_t = -1e18
            run_cnt = 0
            for j in v_idx.tolist():
                tj = float(t_w[j])
                if abs(float(e_w[j])) <= 5.0:
                    if run_start_t is None or (tj - prev_t) > 0.5:
                        run_start_t = tj
                        run_cnt = 1
                    else:
                        run_cnt += 1
                        if (tj - run_start_t) >= 2.0 and run_cnt >= 3:
                            t_lock_s = max(0.0, run_start_t - t_r)
                            break
                else:
                    run_start_t = None
                    run_cnt = 0
                prev_t = tj

        # 60 s window MAE, signed entry/exit/change, counterfactual HOLD MAE, and applied yaw change
        m_60 = v_w & (t_w <= t_r + 60.0)
        entry_signed: float | None = None
        exit_signed: float | None = None
        delta_err_entry: float | None = None
        hold_mae_60: float | None = None
        if np.any(m_60):
            w60 = dt_w[m_60]
            mae_60 = float(np.sum(np.abs(e_w[m_60]) * w60) / np.sum(w60))
            idx_60 = np.flatnonzero(m_60)
            i_in = int(idx_60[0])
            i_out = int(idx_60[-1])
            entry_signed = float(e_w[i_in])
            exit_signed = float(e_w[i_out])
            delta_err_entry = float(_wrap_deg(exit_signed - entry_signed))
            m_60_app = m_60 & np.isfinite(app_w)
            if np.any(m_60_app):
                app_in = float(app_w[i_in]) if np.isfinite(app_w[i_in]) else float(app_w[np.flatnonzero(m_60_app)[0]])
                w60_h = dt_w[m_60_app]
                e_hold = _wrap_deg(e_w[m_60_app] - (app_w[m_60_app] - app_in))
                hold_mae_60 = float(np.sum(np.abs(e_hold) * w60_h) / np.sum(w60_h))
        else:
            mae_60 = None

        m_t60 = (t_w <= t_r + 60.0) & np.isfinite(app_w)
        if np.any(m_t60):
            app_60 = app_w[m_t60]
            app_chg_60 = float(np.max(np.abs(_wrap_deg(app_60 - app_60[0]))))
        else:
            app_chg_60 = 0.0

        # Dead-flat plateau: error stays > 10 deg for >= 30.0 s (with >= 10 s usable)
        # while applied yaw barely moves (< 1.0 deg).
        dead_flat = False
        act_idx = np.flatnonzero(v_w & (np.abs(e_w) > 10.0))
        if act_idx.size >= 2:
            sp = np.flatnonzero(np.diff(t_w[act_idx]) >= 1.0) + 1
            for grp in np.split(act_idx, sp):
                g0, g1 = int(grp[0]), int(grp[-1])
                span_s = float(t_w[g1] - t_w[g0])
                if span_s < 30.0:
                    continue
                g_sl = slice(g0, g1 + 1)
                g_usable = float(np.sum(dt_w[g_sl][v_w[g_sl]]))
                if g_usable < 10.0:
                    continue
                app_g = app_w[g_sl]
                app_fin = app_g[np.isfinite(app_g)]
                if app_fin.size > 0:
                    chg_g = float(np.max(np.abs(_wrap_deg(app_fin - app_fin[0]))))
                    if chg_g < 1.0:
                        dead_flat = True
                        break

        out.append({
            "reset_t_s": round(t_r, 3),
            "rc_new": rc_new,
            "window_dur_s": round(float(t_w[-1] - t_r), 3),
            "valid_s": round(float(np.sum(dt_w[vb_w])), 3),
            "usable_s": round(float(np.sum(dt_w[v_w])), 3),
            "initial_err_deg": None if initial_err is None else round(initial_err, 3),
            "entry_signed_err_deg": None if entry_signed is None else round(entry_signed, 3),
            "exit_signed_err_deg": None if exit_signed is None else round(exit_signed, 3),
            "delta_err_from_entry_deg": None if delta_err_entry is None else round(delta_err_entry, 3),
            "t_lock_s": None if t_lock_s is None else round(t_lock_s, 3),
            "mae_60s_deg": None if mae_60 is None else round(mae_60, 3),
            "hold_mae_60s_deg": None if hold_mae_60 is None else round(hold_mae_60, 3),
            "applied_change_60s_deg": round(app_chg_60, 3),
            "dead_flat_plateau": bool(dead_flat),
        })
    return out


def _detect_optical_freeze_mask(
    t_s: np.ndarray,
    pos_xyz: np.ndarray,
    conn_mask: np.ndarray,
    eps_m: float = 1e-6,
    min_dur_s: float = 0.25,
) -> np.ndarray:
    """Detect G1-style bit-identical optical controller freezes (`||dp|| < 1e-6` for `>= 0.25 s`)."""
    n = int(len(t_s))
    freeze = np.zeros(n, dtype=bool)
    if n < 2:
        return freeze
    dp = np.linalg.norm(np.diff(pos_xyz, axis=0), axis=-1)
    same = np.zeros(n, dtype=bool)
    same[1:] = conn_mask[1:] & conn_mask[:-1] & np.isfinite(dp) & (dp < float(eps_m))
    idx = np.flatnonzero(same)
    if idx.size == 0:
        return freeze
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    for grp in np.split(idx, splits):
        i0 = max(0, int(grp[0]) - 1)
        i1 = int(grp[-1])
        if float(t_s[i1] - t_s[i0]) >= float(min_dur_s):
            freeze[i0 : i1 + 1] = True
    return freeze


def compute_hand_closure_3d(
    t_s: np.ndarray,
    dt_s: np.ndarray,
    live_elbow_pos: np.ndarray,
    ref_elbow_pos: np.ndarray,
    native_pos: np.ndarray,
    native_connected: np.ndarray,
    valid_mask_l: np.ndarray,
    valid_mask_r: np.ndarray,
    *,
    lying_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute direct 3D physical elbow-to-controller closure for `L_UA` and `R_UA`."""
    t_arr = np.asarray(t_s, dtype=np.float64)
    dt_arr = np.asarray(dt_s, dtype=np.float64)
    live_el = np.asarray(live_elbow_pos, dtype=np.float64)
    ref_el = np.asarray(ref_elbow_pos, dtype=np.float64)
    nat_p = np.asarray(native_pos, dtype=np.float64)
    nat_c = np.asarray(native_connected, dtype=bool)
    ly_arr = np.asarray(lying_mask, dtype=bool) if lying_mask is not None else None

    out: dict[str, Any] = {}
    sides = (
        ("L_UA", 0, 1, np.asarray(valid_mask_l, dtype=bool)),
        ("R_UA", 1, 2, np.asarray(valid_mask_r, dtype=bool)),
    )
    for sname, el_i, nat_i, vmask in sides:
        p_hand = nat_p[:, nat_i, :]
        conn = nat_c[:, nat_i]
        fin_h = np.all(np.isfinite(p_hand), axis=-1) & (np.linalg.norm(p_hand, axis=-1) > 1e-4)
        fin_l = np.all(np.isfinite(live_el[:, el_i, :]), axis=-1)
        fin_r = np.all(np.isfinite(ref_el[:, el_i, :]), axis=-1)
        freeze = _detect_optical_freeze_mask(t_arr, p_hand, conn & fin_h)
        freeze_m = freeze & conn & np.isfinite(dt_arr) & (dt_arr > 0.0)
        freeze_s = float(np.sum(dt_arr[freeze_m])) if np.any(freeze_m) else 0.0

        m = vmask & conn & fin_h & fin_l & fin_r & (~freeze) & np.isfinite(dt_arr) & (dt_arr > 0.0)
        n_val = int(np.sum(m))
        if n_val == 0:
            entry_zero: dict[str, Any] = {
                "n_valid": 0,
                "usable_s": 0.0,
                "freeze_s": round(freeze_s, 3),
                "d_eff_cm": None,
                "live_mae_cm": None,
                "live_p95_cm": None,
                "ref_mae_cm": None,
                "ref_p95_cm": None,
                "excess_mae_cm": None,
                "dur_excess_gt_5cm_s": 0.0,
            }
            if ly_arr is not None:
                empty_posture = {
                    "n_valid": 0,
                    "usable_s": 0.0,
                    "live_mae_cm": None,
                    "ref_mae_cm": None,
                    "excess_mae_cm": None,
                }
                entry_zero["by_posture"] = {
                    "non_lying": dict(empty_posture),
                    "lying": dict(empty_posture),
                }
            out[sname] = entry_zero
            continue

        w = dt_arr[m]
        w_sum = float(np.sum(w))
        d_ref_cm = np.linalg.norm(ref_el[m, el_i, :] - p_hand[m], axis=-1) * 100.0
        d_live_cm = np.linalg.norm(live_el[m, el_i, :] - p_hand[m], axis=-1) * 100.0
        d_eff_cm = float(np.median(d_ref_cm))
        res_ref = np.abs(d_ref_cm - d_eff_cm)
        res_live = np.abs(d_live_cm - d_eff_cm)

        ref_mae = float(np.sum(res_ref * w) / w_sum)
        live_mae = float(np.sum(res_live * w) / w_sum)
        ref_p95 = float(np.percentile(res_ref, 95))
        live_p95 = float(np.percentile(res_live, 95))
        excess_mae = live_mae - ref_mae
        dur_ex5 = float(np.sum(w[(res_live - res_ref) > 5.0]))

        entry: dict[str, Any] = {
            "n_valid": n_val,
            "usable_s": round(w_sum, 3),
            "freeze_s": round(freeze_s, 3),
            "d_eff_cm": round(d_eff_cm, 3),
            "live_mae_cm": round(live_mae, 3),
            "live_p95_cm": round(live_p95, 3),
            "ref_mae_cm": round(ref_mae, 3),
            "ref_p95_cm": round(ref_p95, 3),
            "excess_mae_cm": round(excess_mae, 3),
            "dur_excess_gt_5cm_s": round(dur_ex5, 3),
        }
        if ly_arr is not None:
            ly_m = ly_arr[m]
            by_posture: dict[str, dict[str, Any]] = {}
            for pname, pmask in (("non_lying", ~ly_m), ("lying", ly_m)):
                pn = int(np.sum(pmask))
                if pn == 0:
                    by_posture[pname] = {
                        "n_valid": 0,
                        "usable_s": 0.0,
                        "live_mae_cm": None,
                        "ref_mae_cm": None,
                        "excess_mae_cm": None,
                    }
                else:
                    pw = w[pmask]
                    pw_sum = float(np.sum(pw))
                    p_ref = float(np.sum(res_ref[pmask] * pw) / pw_sum)
                    p_live = float(np.sum(res_live[pmask] * pw) / pw_sum)
                    by_posture[pname] = {
                        "n_valid": pn,
                        "usable_s": round(pw_sum, 3),
                        "live_mae_cm": round(p_live, 3),
                        "ref_mae_cm": round(p_ref, 3),
                        "excess_mae_cm": round(p_live - p_ref, 3),
                    }
            entry["by_posture"] = by_posture
        out[sname] = entry
    return out


def _slice_ref_col(arr: Any, idx: np.ndarray, is_id: bool, dtype: Any) -> np.ndarray:
    if is_id:
        return np.asarray(arr, dtype=dtype)
    return np.asarray(arr[idx], dtype=dtype)


def _has_key(d: dict[str, Any], key: str) -> bool:
    return key in d and d[key] is not None


def evaluate_continuous_curves(
    ref: dict[str, Any],
    live: dict[str, Any],
    recording_name: str,
    mode: str = "normal",
    status_json: dict[str, Any] | None = None,
    timeline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate continuous curves across ALL active slots without `frame_aligned` or `sigma <= 6` cliffs."""
    n_ref = int(ref["n_frames"])
    n_live = int(live["n_frames"])
    idx = np.asarray(live["frame_idx"], dtype=np.int64)
    n = n_live
    layout = int(live.get("layout", 6 if ref.get("mode_6t", False) else 9))
    is_6t = (layout == 6) or bool(ref.get("mode_6t", False))
    is_id = bool(n == n_ref and (n == 0 or (idx[0] == 0 and idx[-1] == n - 1 and np.all(np.diff(idx) == 1))))

    t_s = _slice_ref_col(ref["t_s"], idx, is_id, np.float64)
    dt_s = _compute_dt(t_s)
    rc = _slice_ref_col(ref["rc"], idx, is_id, np.int32)
    total_dur_s = float(np.sum(dt_s)) if n > 0 else 0.0

    slot_present = (
        np.asarray(ref["slot_present"], dtype=bool).copy()
        if _has_key(ref, "slot_present")
        else np.ones(9, dtype=bool)
    )
    active_slot_mask = slot_present.copy()
    if is_6t:
        active_slot_mask[1] = False
        active_slot_mask[7:9] = False

    fresh = _slice_ref_col(ref["fresh"], idx, is_id, bool) if _has_key(ref, "fresh") else np.ones((n, 9), dtype=bool)
    bad_global = _slice_ref_col(ref["bad_global"], idx, is_id, bool) if _has_key(ref, "bad_global") else np.zeros(n, dtype=bool)
    pause_tracking = _slice_ref_col(ref["pause_tracking"], idx, is_id, bool) if _has_key(ref, "pause_tracking") else np.zeros(n, dtype=bool)
    native_connected = (
        _slice_ref_col(ref["native_connected"], idx, is_id, bool)
        if _has_key(ref, "native_connected")
        else np.ones((n, 3), dtype=bool)
    )
    native_age_ms = (
        _slice_ref_col(ref["native_age_ms"], idx, is_id, np.float64)
        if _has_key(ref, "native_age_ms")
        else np.zeros((n, 3), dtype=np.float64)
    )
    hmd_stale = (~native_connected[:, 0]) | (native_age_ms[:, 0] > 50.0)
    bad_global_eff = bad_global | pause_tracking | hmd_stale

    obs_yaw = _slice_ref_col(ref["obs_yaw"], idx, is_id, np.float64) if _has_key(ref, "obs_yaw") else np.zeros((n, 9), dtype=np.float64)
    obs_mount = _slice_ref_col(ref["obs_mount"], idx, is_id, np.float64) if _has_key(ref, "obs_mount") else np.zeros((n, 9), dtype=np.float64)
    obs_pose = _slice_ref_col(ref["obs_pose"], idx, is_id, np.float64) if _has_key(ref, "obs_pose") else np.ones((n, 9), dtype=np.float64)
    obs_strap = _slice_ref_col(ref["obs_strap"], idx, is_id, np.float64) if _has_key(ref, "obs_strap") else (obs_pose * fresh.astype(np.float64))
    sigma_yaw_deg = _slice_ref_col(ref["sigma_yaw_deg"], idx, is_id, np.float64) if _has_key(ref, "sigma_yaw_deg") else np.full((n, 9), 45.0, dtype=np.float64)
    yaw_drift_deg = _slice_ref_col(ref["yaw_drift_deg"], idx, is_id, np.float64) if _has_key(ref, "yaw_drift_deg") else np.zeros((n, 9), dtype=np.float64)

    # Track frame_aligned_frac strictly for transparency (NOT used to mask out xfer_* segments).
    seg_bounds = ref.get("segment_boundaries") or []
    if seg_bounds:
        aligned_full = np.zeros(n_ref, dtype=bool)
        for sb in seg_bounds:
            s0 = max(0, int(sb.get("s0", 0)))
            s1 = min(n_ref, int(sb.get("s1", n_ref)))
            msrc = str(sb.get("mount_src", ""))
            if msrc.startswith(("explicit_", "post_mount_", "native_prior_")):
                aligned_full[s0:s1] = True
        frame_aligned = aligned_full if is_id else aligned_full[idx]
    else:
        frame_aligned = np.ones(n, dtype=bool)
    frame_aligned_frac = float(np.mean(frame_aligned)) if n > 0 else 0.0

    # Timeline & labeled artifact exclusion mask
    tl = timeline if timeline is not None else _load_timeline_safe(recording_name)
    artifact_exclude = _build_exclude_mask_safe(t_s, tl, n_slots=9)
    if np.any(active_slot_mask) and n > 0:
        art_any = np.any(artifact_exclude[:, active_slot_mask], axis=1)
        artifact_excluded_s = float(np.sum(dt_s[art_any]))
        artifact_excluded_frac = artifact_excluded_s / max(1e-9, total_dur_s)
        obs_any = np.any((obs_yaw[:, active_slot_mask] > 0.0) & fresh[:, active_slot_mask], axis=1) & (~bad_global_eff)
        obs_any_frac = float(np.sum(dt_s[obs_any])) / max(1e-9, total_dur_s)
    else:
        artifact_excluded_s = 0.0
        artifact_excluded_frac = 0.0
        obs_any_frac = 0.0

    usable_base = (~bad_global_eff[:, None]) & fresh & (~artifact_exclude)
    is_lying_raw = (
        _slice_ref_col(ref["is_lying"], idx, is_id, bool)
        if _has_key(ref, "is_lying")
        else np.zeros(n, dtype=bool)
    )
    propped_lying_raw = (
        _slice_ref_col(ref["propped_lying_mask"], idx, is_id, bool)
        if _has_key(ref, "propped_lying_mask")
        else np.zeros(n, dtype=bool)
    )
    is_lying_eff = is_lying_raw | propped_lying_raw

    app_yaw = np.asarray(live["applied_yaw_deg"], dtype=np.float64)
    e_yaw_mat = _wrap_deg(app_yaw - yaw_drift_deg)

    per_slot_yaw: dict[str, dict[str, Any]] = {}
    all_excursions: list[dict[str, Any]] = []
    post_reset_conv: dict[str, list[dict[str, Any]]] = {}

    for k in range(9):
        if not active_slot_mask[k]:
            continue
        sname = SLOT_NAMES[k]
        sig_cap = 15.0 if k >= 7 else 12.0
        ym = usable_base[:, k] & (obs_yaw[:, k] > 0.0) & (sigma_yaw_deg[:, k] <= sig_cap)
        metrics = compute_continuous_slot_metrics(t_s, dt_s, e_yaw_mat[:, k], ym, rc=rc)
        valid_k = usable_base[:, k] & np.isfinite(e_yaw_mat[:, k]) & np.isfinite(t_s) & (dt_s > 0.0)
        ym_fin = ym & np.isfinite(e_yaw_mat[:, k]) & np.isfinite(t_s) & (dt_s > 0.0)
        valid_s_k = float(np.sum(dt_s[valid_k]))
        usable_s_k = float(metrics["usable_s"])
        metrics["valid_s"] = round(valid_s_k, 3)
        metrics["unobserved_valid_s"] = round(max(0.0, valid_s_k - usable_s_k), 3)
        metrics["lying_valid_s"] = round(float(np.sum(dt_s[valid_k & is_lying_eff])), 3)
        metrics["lying_scored_s"] = round(float(np.sum(dt_s[ym_fin & is_lying_eff])), 3)
        metrics["usable_frac"] = round(usable_s_k / max(1e-9, total_dur_s), 4) if total_dur_s > 0.0 else 0.0
        metrics["artifact_excluded_s"] = round(float(np.sum(dt_s[artifact_exclude[:, k]])), 3)
        per_slot_yaw[sname] = metrics

        excs = detect_sustained_excursions(
            t_s,
            e_yaw_mat[:, k],
            ym,
            threshold_deg=10.0,
            min_dur_s=2.0,
            max_gap_s=0.5,
            obs_yaw=obs_yaw[:, k],
            sigma_yaw=sigma_yaw_deg[:, k],
            slot_idx=k,
            timeline=tl,
        )
        all_excursions.extend(excs)

        conv = compute_post_reset_convergence(
            t_s,
            dt_s,
            rc,
            e_yaw_mat[:, k],
            app_yaw[:, k],
            ym,
            slot_idx=k,
            timeline=tl,
            valid_base_mask=usable_base[:, k],
        )
        post_reset_conv[sname] = conv

    all_excursions.sort(key=lambda x: (-float(x["dur_s"]), -float(x["peak_abs_deg"])))

    # Mounting error (slots 0..6)
    per_slot_mount: dict[str, dict[str, Any]] = {}
    has_v2 = bool(live.get("has_v2", False))
    has_m_ref = _has_key(ref, "m_ref_deg")
    m_ref_deg = _slice_ref_col(ref["m_ref_deg"], idx, is_id, np.float64) if has_m_ref else np.zeros((n, 9), dtype=np.float64)
    if has_v2 and has_m_ref and live.get("online_mount_deg") is not None:
        om_deg = np.asarray(live["online_mount_deg"], dtype=np.float64)
        e_mount_mat = _wrap_deg(om_deg[:, :7] - m_ref_deg[:, :7])
        for k in range(7):
            if not active_slot_mask[k]:
                continue
            mm = usable_base[:, k] & (obs_mount[:, k] > 0.0)
            per_slot_mount[SLOT_NAMES[k]] = compute_continuous_slot_metrics(t_s, dt_s, e_mount_mat[:, k], mm, rc=rc)

    # Strap offset error (edges 0..7, cm)
    per_edge_strap: dict[str, dict[str, Any]] = {}
    if has_v2 and _has_key(ref, "u_hat") and live.get("u_hat_live") is not None:
        u_live = np.asarray(live["u_hat_live"], dtype=np.float64)
        u_ref = _slice_ref_col(ref["u_hat"], idx, is_id, np.float64)
        u_ref_common = np.asarray(u_ref[:, :8, :], dtype=np.float64).copy()
        if has_m_ref:
            m_rad = np.radians(m_ref_deg)
            cos_m = np.cos(-m_rad)
            sin_m = np.sin(-m_rad)
            has_nz = np.any(m_rad != 0.0, axis=0)
            for ei, (pe, ce) in enumerate(EDGE_PAIRS_8):
                if has_nz[pe]:
                    ux = u_ref_common[:, ei, 0].copy()
                    uz = u_ref_common[:, ei, 2].copy()
                    c, s = cos_m[:, pe], sin_m[:, pe]
                    u_ref_common[:, ei, 0] = c * ux + s * uz
                    u_ref_common[:, ei, 2] = -s * ux + c * uz
                if has_nz[ce]:
                    ux = u_ref_common[:, ei, 3].copy()
                    uz = u_ref_common[:, ei, 5].copy()
                    c, s = cos_m[:, ce], sin_m[:, ce]
                    u_ref_common[:, ei, 3] = c * ux + s * uz
                    u_ref_common[:, ei, 5] = -s * ux + c * uz
        du_euclid_cm = np.linalg.norm((u_live[:, :8, :] - u_ref_common) * 100.0, axis=-1)
        for ei, (pe, ce) in enumerate(EDGE_PAIRS_8):
            if not (active_slot_mask[pe] and active_slot_mask[ce]):
                continue
            sm = usable_base[:, pe] & usable_base[:, ce] & (obs_strap[:, pe] > 0.0) & (obs_strap[:, ce] > 0.0)
            per_edge_strap[EDGE_NAMES_9[ei]] = compute_continuous_slot_metrics(
                t_s, dt_s, du_euclid_cm[:, ei], sm, rc=rc, circular=False
            )

    # 3D physical elbow-to-controller closure (L_UA, R_UA)
    hand_closure: dict[str, Any] = {}
    if (not is_6t) and _has_key(ref, "native_pos") and _has_key(ref, "bone_tail_pos") and live.get("tail_pos") is not None:
        native_pos = _slice_ref_col(ref["native_pos"], idx, is_id, np.float64)
        ref_tail = _slice_ref_col(ref["bone_tail_pos"], idx, is_id, np.float64)
        live_tail = np.asarray(live["tail_pos"], dtype=np.float64)
        # BONE_NAMES[12] = L_UPPER_ARM (tail = left elbow), BONE_NAMES[13] = R_UPPER_ARM (tail = right elbow)
        live_el = live_tail[:, [12, 13], :]
        ref_el = ref_tail[:, [12, 13], :]
        vl = usable_base[:, 7] if active_slot_mask[7] else np.zeros(n, dtype=bool)
        vr = usable_base[:, 8] if active_slot_mask[8] else np.zeros(n, dtype=bool)
        hand_closure = compute_hand_closure_3d(
            t_s, dt_s, live_el, ref_el, native_pos, native_connected, vl, vr,
            lying_mask=is_lying_eff,
        )

    # BgRef publication health & ARM_STARVATION check
    st_json = status_json if status_json is not None else live.get("status_json")
    bg_pub_health = _evaluate_bg_pub_health(
        st_json,
        active_slot_mask=active_slot_mask,
        per_slot_yaw=per_slot_yaw,
        hand_closure=hand_closure,
    )

    # Aggregate summary scalars for fast reporting & corpus scans
    slot_maes = [m["mae_deg"] for m in per_slot_yaw.values() if m["mae_deg"] is not None]
    slot_p95s = [m["p95_abs_deg"] for m in per_slot_yaw.values() if m["p95_abs_deg"] is not None]
    seg_slopes = [
        m["max_seg_drift_slope_deg_per_min"]
        for m in per_slot_yaw.values()
        if m["max_seg_drift_slope_deg_per_min"] is not None
    ]
    clean_excs = [ex for ex in all_excursions if ex["classification"] == "clean"]
    n_dead_flat = sum(
        1 for evs in post_reset_conv.values() for ev in evs if ev.get("dead_flat_plateau")
    )
    hc_excess_vals = [
        v["excess_mae_cm"]
        for v in hand_closure.values()
        if isinstance(v, dict) and v.get("excess_mae_cm") is not None
    ]

    summary = {
        "n_active_slots": int(np.sum(active_slot_mask)),
        "mean_slot_mae_deg": round(float(np.mean(slot_maes)), 4) if slot_maes else None,
        "worst_slot_mae_deg": round(float(np.max(slot_maes)), 4) if slot_maes else None,
        "worst_slot_p95_deg": round(float(np.max(slot_p95s)), 4) if slot_p95s else None,
        "max_seg_drift_slope_deg_per_min": round(float(np.max(seg_slopes)), 4) if seg_slopes else None,
        "n_excursions_gt10_total": int(len(all_excursions)),
        "n_clean_excursions_gt10_ge2s": int(len(clean_excs)),
        "n_clean_excursions_gt10_ge5s": int(sum(1 for e in clean_excs if float(e["dur_s"]) >= 5.0)),
        "n_clean_excursions_gt10_ge10s": int(sum(1 for e in clean_excs if float(e["dur_s"]) >= 10.0)),
        "total_clean_dur_gt10_s": round(float(sum(float(e["dur_s"]) for e in clean_excs)), 3),
        "n_dead_flat_plateaus": int(n_dead_flat),
        "arm_starvation_slots": list(bg_pub_health.get("arm_starvation_slots") or []),
        "max_hand_closure_excess_mae_cm": round(float(np.max(hc_excess_vals)), 3) if hc_excess_vals else None,
    }

    return {
        "schema_version": 1,
        "mode": str(mode),
        "recording": str(recording_name),
        "layout": int(layout),
        "dur_s": round(total_dur_s, 3),
        "frame_aligned_frac": round(frame_aligned_frac, 4),
        "artifact_excluded_s": round(artifact_excluded_s, 3),
        "artifact_excluded_frac": round(artifact_excluded_frac, 4),
        "obs_any_frac": round(obs_any_frac, 4),
        "per_slot_yaw": per_slot_yaw,
        "per_slot_mount": per_slot_mount,
        "per_edge_strap": per_edge_strap,
        "excursions_gt10": all_excursions,
        "post_reset_convergence": post_reset_conv,
        "hand_closure_3d": hand_closure,
        "bg_pub_health": bg_pub_health,
        "summary": summary,
    }


def _evaluate_bg_pub_health(
    status_json: dict[str, Any] | None,
    *,
    active_slot_mask: np.ndarray,
    per_slot_yaw: dict[str, dict[str, Any]],
    hand_closure: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(status_json, dict):
        return {
            "available": False,
            "solves_completed": 0,
            "pub_seq_count": 0,
            "body_pub": 0,
            "arm_pub_l": 0,
            "arm_pub_r": 0,
            "lying_arm_pub_seq_count": 0,
            "lying_arm_pub_l": 0,
            "lying_arm_pub_r": 0,
            "arm_starvation_slots": [],
            "flags": [],
        }

    pub_counts = status_json.get("bg_ref_publish_counts")
    bg_sec = status_json.get("background_reference") or {}
    solves_completed = int(
        (pub_counts or {}).get("solves_completed", bg_sec.get("solves_completed", 0)) or 0
    )
    has_counts = isinstance(pub_counts, dict)
    pub_seq_count = int((pub_counts or {}).get("pub_seq_count", 0) or 0)
    body_pub = int((pub_counts or {}).get("body_pub", 0) or 0)
    arm_pub_l = int((pub_counts or {}).get("arm_pub_l", 0) or 0)
    arm_pub_r = int((pub_counts or {}).get("arm_pub_r", 0) or 0)
    lying_arm_pub_seq_count = int((pub_counts or {}).get("lying_arm_pub_seq_count", 0) or 0)
    lying_arm_pub_l = int((pub_counts or {}).get("lying_arm_pub_l", 0) or 0)
    lying_arm_pub_r = int((pub_counts or {}).get("lying_arm_pub_r", 0) or 0)

    starved: list[str] = []
    flags: list[str] = []
    if has_counts and solves_completed >= 5:
        for k, sname, apub in ((7, "L_UA", arm_pub_l), (8, "R_UA", arm_pub_r)):
            if not active_slot_mask[k]:
                continue
            yaw_entry = per_slot_yaw.get(sname) or {}
            yaw_u = float(yaw_entry.get("usable_s", 0.0) or 0.0)
            mae_raw = yaw_entry.get("mae_deg")
            mae_deg = float(mae_raw) if mae_raw is not None else 0.0
            hc_entry = hand_closure.get(sname) if isinstance(hand_closure.get(sname), dict) else None
            has_hc = hc_entry is not None
            hc_u = float(hc_entry.get("usable_s", 0.0) or 0.0) if has_hc else 0.0
            hc_ex_raw = hc_entry.get("excess_mae_cm") if has_hc else None
            excess_mae_cm = float(hc_ex_raw) if hc_ex_raw is not None else 0.0
            # Observable controller arm with genuine drift/closure error:
            # require >= 30 s usable arm yaw (and >= 15 s controller closure when available)
            # plus non-trivial error (mae_deg >= 3.0 or excess_mae_cm >= 2.0) so unobservable
            # straight-hanging arms (yaw_u == 0) and zero-drift arms do not false-alarm.
            arm_observable = (yaw_u >= 30.0 and hc_u >= 15.0) if has_hc else (yaw_u >= 30.0)
            has_real_error = (mae_deg >= 3.0) or (excess_mae_cm >= 2.0)
            if arm_observable and has_real_error and apub == 0:
                starved.append(sname)
                flags.append(
                    f"ARM_STARVATION:{sname} (arm_pub=0/{solves_completed}, "
                    f"yaw_usable={yaw_u:.1f}s, mae={mae_deg:.2f}deg, hc_excess={excess_mae_cm:.2f}cm)"
                )

    return {
        "available": has_counts,
        "solves_completed": solves_completed,
        "pub_seq_count": pub_seq_count,
        "body_pub": body_pub,
        "arm_pub_l": arm_pub_l,
        "arm_pub_r": arm_pub_r,
        "lying_arm_pub_seq_count": lying_arm_pub_seq_count,
        "lying_arm_pub_l": lying_arm_pub_l,
        "lying_arm_pub_r": lying_arm_pub_r,
        "arm_starvation_slots": starved,
        "flags": flags,
    }


def _clean_dur_gt10_for_slot(cc: dict[str, Any], sname: str, min_dur_s: float = 5.0) -> float:
    tot = 0.0
    for ex in cc.get("excursions_gt10") or []:
        if ex.get("slot") == sname and ex.get("classification") == "clean":
            d = float(ex.get("dur_s", 0.0) or 0.0)
            if d >= min_dur_s:
                tot += d
    return tot


def _dead_flat_count_for_slot(cc: dict[str, Any], sname: str) -> int:
    evs = (cc.get("post_reset_convergence") or {}).get(sname) or []
    return sum(1 for ev in evs if ev.get("dead_flat_plateau"))


def _match_post_reset_t_lock_for_slot(
    cand_cc: dict[str, Any],
    base_cc: dict[str, Any],
    sname: str,
) -> tuple[float | None, float | None, float | None, list[tuple[int, float | None]]]:
    """Match post-reset events by (rc_new, closest reset_t_s <= 2.0 s).

    Returns (d_tl, b_tl_rep, c_tl_rep, lost_locks) where lost_locks lists
    (rc_new, reset_t_s) for matched resets where baseline locked and candidate lost lock.
    """
    c_evs = list((cand_cc.get("post_reset_convergence") or {}).get(sname) or [])
    b_evs = list((base_cc.get("post_reset_convergence") or {}).get(sname) or [])
    if not c_evs or not b_evs:
        return None, None, None, []

    used_c: set[int] = set()
    matched_locked: list[tuple[float, float, float]] = []
    lost_locks: list[tuple[int, float | None]] = []

    for bev in b_evs:
        b_rc = bev.get("rc_new")
        b_t_raw = bev.get("reset_t_s")
        b_t = float(b_t_raw) if b_t_raw is not None else None
        best_ci: int | None = None
        best_dt = float("inf")
        for ci, cev in enumerate(c_evs):
            if ci in used_c:
                continue
            if cev.get("rc_new") != b_rc:
                continue
            c_t_raw = cev.get("reset_t_s")
            c_t = float(c_t_raw) if c_t_raw is not None else None
            if b_t is not None and c_t is not None:
                dt = abs(c_t - b_t)
                if dt <= 2.0 and dt < best_dt:
                    best_dt = dt
                    best_ci = ci
            elif b_t is None and c_t is None:
                best_ci = ci
                best_dt = 0.0
                break
        if best_ci is None:
            continue
        used_c.add(best_ci)
        cev = c_evs[best_ci]
        b_tl = bev.get("t_lock_s")
        c_tl = cev.get("t_lock_s")
        if b_tl is not None and c_tl is None:
            lost_locks.append((int(b_rc) if b_rc is not None else -1, b_t))
        elif b_tl is not None and c_tl is not None:
            bf = float(b_tl)
            cf = float(c_tl)
            matched_locked.append((cf - bf, bf, cf))

    if not matched_locked:
        return None, None, None, lost_locks

    # Pick the worst slowdown (max c_tl - b_tl) so single-reset regressions are never hidden.
    worst_d, worst_b, worst_c = max(matched_locked, key=lambda x: x[0])
    return worst_d, worst_b, worst_c, lost_locks


def diff_continuous_curve_reports(
    cand_cc: dict[str, Any],
    base_cc: dict[str, Any],
    noise_floor_deg: float = 1.0,
) -> dict[str, Any]:
    """Compare candidate vs baseline continuous curve reports with 4-tier +-1.0 deg noise floor."""
    c_slots = cand_cc.get("per_slot_yaw") or {}
    b_slots = base_cc.get("per_slot_yaw") or {}
    common_slots = [s for s in SLOT_NAMES if s in c_slots and s in b_slots]

    c_hc = cand_cc.get("hand_closure_3d") or {}
    b_hc = base_cc.get("hand_closure_3d") or {}
    c_bg = cand_cc.get("bg_pub_health") or {}
    b_bg = base_cc.get("bg_pub_health") or {}

    per_slot: dict[str, dict[str, Any]] = {}
    flags: list[dict[str, Any]] = []
    counts = {"IMPROVED": 0, "UNCHANGED": 0, "TRADE_OFF": 0, "REGRESSED": 0}
    rec_name = str(cand_cc.get("recording") or base_cc.get("recording") or "")
    mode_name = str(cand_cc.get("mode") or base_cc.get("mode") or "normal")

    for sname in common_slots:
        cs = c_slots[sname]
        bs = b_slots[sname]
        c_mae = cs.get("mae_deg")
        b_mae = bs.get("mae_deg")
        c_p95 = cs.get("p95_abs_deg")
        b_p95 = bs.get("p95_abs_deg")
        c_usable = float(cs.get("usable_s", 0.0) or 0.0)
        b_usable = float(bs.get("usable_s", 0.0) or 0.0)

        d_mae = (float(c_mae) - float(b_mae)) if (c_mae is not None and b_mae is not None) else None
        d_p95 = (float(c_p95) - float(b_p95)) if (c_p95 is not None and b_p95 is not None) else None

        c_dur5 = _clean_dur_gt10_for_slot(cand_cc, sname, min_dur_s=5.0)
        b_dur5 = _clean_dur_gt10_for_slot(base_cc, sname, min_dur_s=5.0)
        d_dur_gt10_5s = c_dur5 - b_dur5
        d_dur_gt10_all = float(cs.get("dur_gt_10deg_s", 0.0) or 0.0) - float(bs.get("dur_gt_10deg_s", 0.0) or 0.0)

        c_slp = cs.get("max_seg_drift_slope_deg_per_min")
        b_slp = bs.get("max_seg_drift_slope_deg_per_min")
        d_slp = (abs(float(c_slp)) - abs(float(b_slp))) if (c_slp is not None and b_slp is not None) else None

        c_df = _dead_flat_count_for_slot(cand_cc, sname)
        b_df = _dead_flat_count_for_slot(base_cc, sname)
        new_dead_flat = c_df > b_df

        d_tl, b_tl, c_tl, lost_locks = _match_post_reset_t_lock_for_slot(cand_cc, base_cc, sname)

        # Hand closure 3D regression check on arms
        d_hc_excess: float | None = None
        if sname in c_hc and sname in b_hc:
            chv = (c_hc[sname] or {}).get("excess_mae_cm")
            bhv = (b_hc[sname] or {}).get("excess_mae_cm")
            if chv is not None and bhv is not None:
                d_hc_excess = float(chv) - float(bhv)

        # BgRef ARM_STARVATION / >50% pub-rate drop check
        arm_starv_reason: str | None = None
        if sname in ("L_UA", "R_UA") and c_bg.get("available"):
            cand_starv = set(c_bg.get("arm_starvation_slots") or [])
            base_starv = set(b_bg.get("arm_starvation_slots") or []) if b_bg.get("available") else set()
            if sname in cand_starv and sname not in base_starv:
                arm_starv_reason = f"ARM_STARVATION ({sname} arm_pub=0)"
            elif b_bg.get("available"):
                key_ap = "arm_pub_l" if sname == "L_UA" else "arm_pub_r"
                c_sc = max(1, int(c_bg.get("solves_completed", 0) or 0))
                b_sc = max(1, int(b_bg.get("solves_completed", 0) or 0))
                c_ap = int(c_bg.get(key_ap, 0) or 0)
                b_ap = int(b_bg.get(key_ap, 0) or 0)
                b_rate = b_ap / b_sc
                c_rate = c_ap / c_sc
                if b_ap >= 3 and (c_ap == 0 or (b_rate > 0.0 and c_rate < 0.5 * b_rate and (d_mae is not None and d_mae > 0.5))):
                    arm_starv_reason = f"ARM_PUB_DROP ({b_ap}/{b_sc} -> {c_ap}/{c_sc})"

        reg_reasons: list[str] = []
        imp_reasons: list[str] = []
        tradeoff_reasons: list[str] = []

        if c_usable == 0.0 and b_usable >= 30.0:
            reg_reasons.append(f"coverage_collapse(usable={b_usable:.1f}s->0.0s)")
        if d_mae is not None and d_mae > float(noise_floor_deg):
            reg_reasons.append(f"delta_mae={d_mae:+.2f}deg>{noise_floor_deg:.1f}")
        if d_p95 is not None and d_p95 > 2.0:
            reg_reasons.append(f"delta_p95={d_p95:+.2f}deg>+2.0")
        if d_dur_gt10_5s > 5.0:
            reg_reasons.append(f"clean_excursion_ge5s={d_dur_gt10_5s:+.1f}s>+5.0s")
        slope_above_floor = (
            c_mae is not None
            and b_mae is not None
            and math.isfinite(float(c_mae))
            and math.isfinite(float(b_mae))
            and max(float(c_mae), float(b_mae)) > float(noise_floor_deg)
        )
        if d_slp is not None and min(c_usable, b_usable) >= 60.0 and d_slp > 1.0 and slope_above_floor:
            reg_reasons.append(f"delta_drift_slope={d_slp:+.2f}dpm>+1.0")
        if new_dead_flat:
            reg_reasons.append(f"new_dead_flat_plateau({b_df}->{c_df})")
        if lost_locks:
            reg_reasons.append(f"post_reset_lock_lost(n={len(lost_locks)},rc={lost_locks[0][0]})")
        if arm_starv_reason is not None:
            reg_reasons.append(arm_starv_reason)
        if d_hc_excess is not None and d_hc_excess > 1.0:
            reg_reasons.append(f"hand_closure_excess={d_hc_excess:+.2f}cm>+1.0cm")

        if d_mae is not None and d_mae < -float(noise_floor_deg):
            imp_reasons.append(f"delta_mae={d_mae:+.2f}deg")
        if d_p95 is not None and d_p95 < -1.5 and (d_mae is None or d_mae <= float(noise_floor_deg)):
            imp_reasons.append(f"delta_p95={d_p95:+.2f}deg")
        if d_dur_gt10_5s < -5.0 and (d_mae is None or d_mae <= float(noise_floor_deg)):
            imp_reasons.append(f"clean_excursion_ge5s={d_dur_gt10_5s:+.1f}s")

        if d_tl is not None and b_tl is not None and c_tl is not None:
            if d_tl > 5.0 and imp_reasons:
                tradeoff_reasons.append(f"t_lock={b_tl:.1f}->{c_tl:.1f}s ({d_tl:+.1f}s) while improved")
            elif d_tl > 10.0 and not imp_reasons:
                reg_reasons.append(f"post_reset_t_lock_s={b_tl:.1f}->{c_tl:.1f}s ({d_tl:+.1f}s)>+10.0s")

        if reg_reasons:
            status = "REGRESSED"
        elif tradeoff_reasons:
            status = "TRADE_OFF"
        elif imp_reasons:
            status = "IMPROVED"
        else:
            status = "UNCHANGED"

        counts[status] += 1

        # Find worst clean excursion in candidate for actionable reporting
        slot_excs = [
            ex for ex in (cand_cc.get("excursions_gt10") or [])
            if ex.get("slot") == sname and ex.get("classification") == "clean"
        ]
        worst_exc = slot_excs[0] if slot_excs else None

        per_slot[sname] = {
            "status": status,
            "base_mae_deg": b_mae,
            "cand_mae_deg": c_mae,
            "delta_mae_deg": None if d_mae is None else round(d_mae, 4),
            "base_p95_deg": b_p95,
            "cand_p95_deg": c_p95,
            "delta_p95_deg": None if d_p95 is None else round(d_p95, 4),
            "delta_clean_dur_gt10_5s": round(d_dur_gt10_5s, 3),
            "delta_dur_gt10_s": round(d_dur_gt10_all, 3),
            "delta_max_seg_drift_dpm": None if d_slp is None else round(d_slp, 4),
            "delta_t_lock_s": None if d_tl is None else round(d_tl, 3),
            "delta_hand_closure_excess_cm": None if d_hc_excess is None else round(d_hc_excess, 3),
            "reasons": reg_reasons or tradeoff_reasons or imp_reasons,
        }

        if status in ("REGRESSED", "TRADE_OFF"):
            flags.append({
                "recording": rec_name,
                "mode": mode_name,
                "slot": sname,
                "status": status,
                "reason": "; ".join(reg_reasons or tradeoff_reasons),
                "t0_s": worst_exc["t0_s"] if worst_exc else None,
                "t1_s": worst_exc["t1_s"] if worst_exc else None,
                "peak_abs_deg": worst_exc["peak_abs_deg"] if worst_exc else c_p95,
                "mean_abs_deg": worst_exc["mean_abs_deg"] if worst_exc else c_mae,
                "classification": worst_exc["classification"] if worst_exc else "clean",
                "delta_mae_deg": None if d_mae is None else round(d_mae, 3),
                "delta_p95_deg": None if d_p95 is None else round(d_p95, 3),
            })

    if counts["REGRESSED"] > 0:
        verdict = "REGRESSED"
    elif counts["TRADE_OFF"] > 0:
        verdict = "TRADE_OFF"
    elif counts["IMPROVED"] > 0:
        verdict = "IMPROVED"
    else:
        verdict = "UNCHANGED"

    return {
        "recording": rec_name,
        "mode": mode_name,
        "noise_floor_deg": float(noise_floor_deg),
        "verdict": verdict,
        "has_regression": counts["REGRESSED"] > 0,
        "counts": counts,
        "per_slot": per_slot,
        "flags": flags,
    }


def diff_continuous_time_series(
    t_s: np.ndarray,
    err_cand: np.ndarray,
    err_base: np.ndarray,
    valid_mask: np.ndarray,
    slot_idx: int = 0,
    timeline: dict[str, Any] | None = None,
    sustain_deg: float = 1.5,
    min_dur_s: float = 2.0,
) -> list[dict[str, Any]]:
    """Extract sustained regression windows where `|err_cand| - |err_base|` worsens."""
    t_arr = np.asarray(t_s, dtype=np.float64)
    ec = _wrap_deg(np.asarray(err_cand, dtype=np.float64))
    eb = _wrap_deg(np.asarray(err_base, dtype=np.float64))
    v = np.asarray(valid_mask, dtype=bool) & np.isfinite(t_arr) & np.isfinite(ec) & np.isfinite(eb)
    n = int(len(t_arr))
    if n < 2 or not np.any(v):
        return []

    delta_abs = np.abs(ec) - np.abs(eb)
    dt_arr = _compute_dt(t_arr)
    slot_name = SLOT_NAMES[slot_idx] if 0 <= int(slot_idx) < len(SLOT_NAMES) else f"SLOT_{slot_idx}"

    raw_intervals: list[tuple[int, int, str]] = []
    for thr, mdur, tag in (
        (float(sustain_deg), float(min_dur_s), f">{sustain_deg:.1f}deg>={min_dur_s:.1f}s"),
        (1.0, 10.0, ">1.0deg>=10.0s"),
    ):
        act = v & (delta_abs > thr)
        idx = np.flatnonzero(act)
        if idx.size < 2:
            continue
        splits = np.flatnonzero(np.diff(t_arr[idx]) >= 0.5) + 1
        for grp in np.split(idx, splits):
            i0, i1 = int(grp[0]), int(grp[-1])
            if float(t_arr[i1] - t_arr[i0]) >= mdur:
                raw_intervals.append((i0, i1, tag))

    if not raw_intervals:
        return []

    # Merge overlapping intervals cleanly
    raw_intervals.sort(key=lambda x: (x[0], x[1]))
    merged: list[tuple[int, int, list[str]]] = []
    for i0, i1, tag in raw_intervals:
        if merged and i0 <= merged[-1][1] + 1 and float(t_arr[i0] - t_arr[merged[-1][1]]) < 0.5:
            pi0, pi1, ptags = merged[-1]
            new_tags = ptags if tag in ptags else ptags + [tag]
            merged[-1] = (pi0, max(pi1, i1), new_tags)
        else:
            merged.append((i0, i1, [tag]))

    out: list[dict[str, Any]] = []
    for i0, i1, tags in merged:
        t0 = float(t_arr[i0])
        t1 = float(t_arr[i1])
        dur = max(0.0, t1 - t0)
        sl = slice(i0, i1 + 1)
        mv = v[sl]
        dv = delta_abs[sl][mv]
        wv = dt_arr[sl][mv]
        wsum = float(np.sum(wv))
        mean_d = float(np.sum(dv * wv) / wsum) if wsum > 0.0 else float(np.mean(dv))
        peak_d = float(np.max(dv))
        cls = _classify_interval_safe(t0, t1, int(slot_idx), timeline)
        out.append({
            "slot_idx": int(slot_idx),
            "slot": slot_name,
            "t0_s": round(t0, 3),
            "t1_s": round(t1, 3),
            "dur_s": round(dur, 3),
            "mean_delta_deg": round(mean_d, 3),
            "peak_delta_deg": round(peak_d, 3),
            "triggers": tags,
            "classification": cls["classification"],
            "artifact_ids": cls["artifact_ids"],
            "segment_labels": cls["segment_labels"],
        })
    out.sort(key=lambda x: (-float(x["dur_s"]), -float(x["peak_delta_deg"])))
    return out


def format_continuous_curve_summary(cc: dict[str, Any]) -> str:
    """Format a concise human-readable continuous curve summary for terminal output."""
    sm = cc.get("summary") or {}
    bg = cc.get("bg_pub_health") or {}
    lines = [
        f"[ContinuousCurve] mode={cc.get('mode', 'normal')} | dur={cc.get('dur_s', 0.0):.1f}s | "
        f"frameAligned={cc.get('frame_aligned_frac', 0.0) * 100.0:.1f}% | "
        f"artExcl={cc.get('artifact_excluded_frac', 0.0) * 100.0:.1f}% | "
        f"obsAny={cc.get('obs_any_frac', 0.0) * 100.0:.1f}%",
        "Slot  | Usable(s) |   MAE |   Med |   p95 |   Max |  Bias |  >10s | MaxSegDpm",
        "-" * 75,
    ]
    for sname, m in (cc.get("per_slot_yaw") or {}).items():
        if m.get("n_valid", 0) == 0 or m.get("mae_deg") is None:
            lines.append(f"{sname:5s} | {0.0:9.1f} |     - |     - |     - |     - |     - |   0.0 |         -")
            continue
        slp = f"{m['max_seg_drift_slope_deg_per_min']:9.2f}" if m.get("max_seg_drift_slope_deg_per_min") is not None else "        -"
        lines.append(
            f"{sname:5s} | {m['usable_s']:9.1f} | {m['mae_deg']:5.2f} | {m['median_abs_deg']:5.2f} | "
            f"{m['p95_abs_deg']:5.2f} | {m['max_abs_deg']:5.1f} | {m['signed_mean_deg']:+5.2f} | "
            f"{m['dur_gt_10deg_s']:5.1f} | {slp}"
        )
    hc = cc.get("hand_closure_3d") or {}
    if hc:
        parts = []
        for sname in ("L_UA", "R_UA"):
            h = hc.get(sname)
            if isinstance(h, dict) and h.get("n_valid", 0) > 0:
                parts.append(
                    f"{sname}: live={h['live_mae_cm']:.2f}cm ref={h['ref_mae_cm']:.2f}cm "
                    f"excess={h['excess_mae_cm']:+.2f}cm (dEff={h['d_eff_cm']:.1f}cm, n={h['n_valid']})"
                )
        if parts:
            lines.append("  HandClosure3D: " + " | ".join(parts))
    if bg.get("available"):
        starv = ",".join(bg.get("arm_starvation_slots") or []) or "none"
        lines.append(
            f"  BgRefPub: solves={bg['solves_completed']} pubSeq={bg['pub_seq_count']} "
            f"body={bg['body_pub']} L={bg['arm_pub_l']} R={bg['arm_pub_r']} "
            f"lyingSeq={bg.get('lying_arm_pub_seq_count', 0)} "
            f"lyingL={bg.get('lying_arm_pub_l', 0)} lyingR={bg.get('lying_arm_pub_r', 0)} "
            f"starvation={starv}"
        )
    excs = cc.get("excursions_gt10") or []
    clean_excs = [e for e in excs if e.get("classification") == "clean"]
    lines.append(
        f"  Excursions >10deg (>=2s): total={len(excs)} clean={len(clean_excs)} "
        f"(>=5s:{sm.get('n_clean_excursions_gt10_ge5s', 0)}, >=10s:{sm.get('n_clean_excursions_gt10_ge10s', 0)}, "
        f"deadFlat={sm.get('n_dead_flat_plateaus', 0)})"
    )
    for ex in clean_excs[:8]:
        lines.append(
            f"    ! {ex['slot']:5s} [{ex['t0_s']:7.1f}..{ex['t1_s']:7.1f}s] dur={ex['dur_s']:5.1f}s "
            f"tier={ex['tier']:3s} peak={ex['peak_abs_deg']:5.1f} mean={ex['mean_abs_deg']:5.1f} "
            f"signed={ex['signed_mean_deg']:+5.1f} [{ex['classification']}]"
        )
    return "\n".join(lines)


def format_continuous_diff_table(flags: list[dict[str, Any]]) -> str:
    """Format actionable continuous-curve diff flags table."""
    if not flags:
        return "[ContinuousCurveDiff] 0 continuous-curve regressions or trade-offs."
    hdr = "Recording        | Mode   | Slot  | Status    | Window [t0..t1]  | Peak  | Mean  | Class    | Reason"
    sep = "-" * len(hdr)
    lines = ["[ContinuousCurveDiff] Flagged Slots:", hdr, sep]
    for fl in flags:
        rec_s = str(fl.get("recording", ""))[-16:]
        mode_s = str(fl.get("mode", "normal"))[:6]
        slot_s = str(fl.get("slot", ""))[:5]
        st_s = str(fl.get("status", ""))[:9]
        t0 = fl.get("t0_s")
        t1 = fl.get("t1_s")
        win_s = f"[{t0:6.1f}..{t1:6.1f}]" if (t0 is not None and t1 is not None) else "       -        "
        pk = fl.get("peak_abs_deg")
        mn = fl.get("mean_abs_deg")
        pk_s = f"{pk:5.1f}" if pk is not None else "    -"
        mn_s = f"{mn:5.1f}" if mn is not None else "    -"
        cls_s = str(fl.get("classification", "clean"))[:8]
        rsn = str(fl.get("reason", ""))
        lines.append(
            f"{rec_s:16s} | {mode_s:6s} | {slot_s:5s} | {st_s:9s} | {win_s:16s} | "
            f"{pk_s} | {mn_s} | {cls_s:8s} | {rsn}"
        )
    return "\n".join(lines)
