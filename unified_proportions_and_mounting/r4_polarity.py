"""R4: Vectorized all-48 O_24 / -O_24 accel polarity check using unprojected R_lin''."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from r1_loader import IMU_SENSORS
from r2_precond import update_imu_lin_acc_100hz
from r3_filter_bank import d2_uniform_chunked, filter_single_sensor_band

N_YAW = 12
RIDGE = 0.05
U_CAP = 0.45
EXC_THRESH = 0.35
MIN_EXC = 30
MAX_EXC = 220
FALLBACK_TOP = 120


def build_o24_tables() -> tuple[np.ndarray, list[str], np.ndarray]:
    """Generate exact 24 proper O_24 (det=+1) and 48 combined O_24 / -O_24 matrices matching IkMath.kt."""
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    mats: list[np.ndarray] = []
    labels: list[str] = []
    for p in perms:
        for s0 in (-1.0, 1.0):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    m = np.zeros((3, 3), dtype=np.float64)
                    m[0, p[0]] = s0
                    m[1, p[1]] = s1
                    m[2, p[2]] = s2
                    if np.linalg.det(m) < 0.5:
                        continue
                    if p == (0, 1, 2):
                        if s0 > 0 and s1 > 0 and s2 > 0:
                            lbl = "I"
                        elif s0 > 0 and s1 < 0 and s2 < 0:
                            lbl = "Rx180"
                        elif s0 < 0 and s1 > 0 and s2 < 0:
                            lbl = "Ry180"
                        else:
                            lbl = "Rz180"
                    else:
                        c0 = "+" if s0 > 0 else "-"
                        c1 = "+" if s1 > 0 else "-"
                        c2 = "+" if s2 > 0 else "-"
                        lbl = f"p{p[0]}{p[1]}{p[2]}s{c0}{c1}{c2}"
                    mats.append(m)
                    labels.append(lbl)
    pinned = ["I", "Rx180", "Ry180", "Rz180"]
    order = [labels.index(nm) for nm in pinned] + [i for i, nm in enumerate(labels) if nm not in pinned]
    o24 = np.stack([mats[i] for i in order], axis=0)
    o24_labels = [labels[i] for i in order]
    all48 = np.concatenate([o24, -o24], axis=0)
    all48_labels = o24_labels + [f"-{nm}" for nm in o24_labels]
    return all48, all48_labels, np.array([1] * 24 + [-1] * 24, dtype=np.int32)


ALL48_MATS, ALL48_LABELS, ALL48_DETS = build_o24_tables()
_COARSE_YAWS = np.linspace(-np.pi, np.pi, N_YAW, endpoint=False)
_COARSE_RY = Rotation.from_euler("y", _COARSE_YAWS[:, None]).as_matrix()


def _eval_ops_on_yaws(
    ak48: np.ndarray,
    kk: np.ndarray,
    ar: np.ndarray,
    kr: np.ndarray,
    yaws: np.ndarray,
    op_indices: np.ndarray | None = None,
    Ry: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form vectorized 6x6 ridge-LS residual E(op, yaw) and lever arms u."""
    m = ar.shape[0]
    ops = ak48 if op_indices is None else ak48[op_indices]
    n_op = ops.shape[0]
    n_y = len(yaws)
    if Ry is None:
        Ry = Rotation.from_euler("y", np.asarray(yaws, dtype=np.float64)[:, None]).as_matrix()
    Ry_9 = Ry.reshape(n_y, 9)

    kk_2d = kk.reshape(m * 3, 3)
    kr_2d = kr.reshape(m * 3, 3)
    ktk_k = kk_2d.T @ kk_2d
    ktk_r = kr_2d.T @ kr_2d

    kk_m9 = kk.reshape(m, 9)
    kr_m9 = kr.reshape(m, 9)
    S_kr_99 = (kk_m9.T @ kr_m9).reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
    ktkr_y = (Ry_9 @ S_kr_99).reshape(n_y, 3, 3)

    H = np.zeros((n_y, 6, 6), dtype=np.float64)
    r_diag = RIDGE * float(m)
    eye3 = np.eye(3, dtype=np.float64)
    H[:, :3, :3] = ktk_k[None] + r_diag * eye3[None]
    H[:, 3:, 3:] = ktk_r[None] + r_diag * eye3[None]
    H[:, :3, 3:] = -ktkr_y
    H[:, 3:, :3] = -np.swapaxes(ktkr_y, 1, 2)

    S_k_ar_93 = (kk_m9.T @ ar).reshape(3, 3, 3).transpose(0, 2, 1).reshape(9, 3)
    vk_r = Ry_9 @ S_k_ar_93

    ops_2d = ops.reshape(n_op, m * 3)
    vk_op = ops_2d @ kk_2d
    vr_r = kr_2d.T @ ar.reshape(m * 3)
    ops_oa_m = np.swapaxes(ops, 1, 2).reshape(n_op * 3, m)
    S_op_kr_9_o3 = (ops_oa_m @ kr_m9).reshape(n_op, 9, 3).transpose(1, 0, 2).reshape(9, n_op * 3)
    vr_op = (Ry_9 @ S_op_kr_9_o3).reshape(n_y, n_op, 3).swapaxes(0, 1)

    g = np.empty((n_op, n_y, 6), dtype=np.float64)
    g[:, :, :3] = vk_r[None, :, :] - vk_op[:, None, :]
    g[:, :, 3:] = vr_op - vr_r[None, None, :]

    u = np.linalg.solve(H, g.transpose(1, 2, 0)).transpose(2, 0, 1)

    sum_ar2 = float(np.sum(ar * ar))
    sum_ak2 = np.sum(ops_2d * ops_2d, axis=1)
    S_op_ar_o9 = (ops_oa_m @ ar).reshape(n_op, 9)
    dot_ar_ak = S_op_ar_o9 @ Ry_9.T
    b2 = sum_ar2 + sum_ak2[:, None] - 2.0 * dot_ar_ak
    ug = np.sum(u * g, axis=-1)
    u_reg = np.sum(u * u, axis=-1) * r_diag
    E_total = np.maximum(0.0, b2 - ug - u_reg)
    return E_total, u


def _score_pair(
    cand_R_so3: np.ndarray,
    cand_a: np.ndarray,
    cand_K: np.ndarray,
    cand_ok: np.ndarray,
    ref_a: np.ndarray,
    ref_K: np.ndarray,
    ref_ok: np.ndarray,
) -> dict[str, Any] | None:
    """Compare one candidate IMU against one reference sensor across all 48 ops on deriv_observed_mask."""
    ok = cand_ok & ref_ok
    if int(np.sum(ok)) < MIN_EXC:
        return None
    idx_all = np.where(ok)[0]
    exc = np.maximum(np.linalg.norm(ref_a[idx_all], axis=1), np.linalg.norm(cand_a[idx_all], axis=1))
    sel = idx_all[exc > EXC_THRESH]
    if sel.size < MIN_EXC:
        sel = idx_all[np.argsort(exc)[-min(FALLBACK_TOP, idx_all.size):]]
    elif sel.size > MAX_EXC:
        sel = sel[np.linspace(0, sel.size - 1, MAX_EXC, dtype=np.int32)]

    ar = ref_a[sel]
    ss_tot = float(np.sum(ar * ar))
    if ss_tot < 1e-6:
        return None
    kr = ref_K[sel]
    kk = cand_K[sel]
    Rc = cand_R_so3[sel]
    ac = cand_a[sel]

    ac_loc = np.einsum("tji,tj->ti", Rc, ac)
    ak48_loc = np.einsum("oij,tj->oti", ALL48_MATS, ac_loc)
    ak48 = np.einsum("tij,otj->oti", Rc, ak48_loc)

    E_coarse, _ = _eval_ops_on_yaws(ak48, kk, ar, kr, _COARSE_YAWS, Ry=_COARSE_RY)

    id_y = float(_COARSE_YAWS[int(np.argmin(E_coarse[0]))])
    bp_idx = int(np.argmin(np.min(E_coarse[:24], axis=1)))
    bp_y = float(_COARSE_YAWS[int(np.argmin(E_coarse[bp_idx]))])
    bi_idx = 24 + int(np.argmin(np.min(E_coarse[24:], axis=1)))
    bi_y = float(_COARSE_YAWS[int(np.argmin(E_coarse[bi_idx]))])

    def _refine(op_i: int, y0: float) -> tuple[float, float]:
        fine = y0 + np.radians(np.linspace(-15.0, 15.0, 15))
        Ef, uf = _eval_ops_on_yaws(ak48, kk, ar, kr, fine, np.array([op_i]))
        best_j = int(np.argmin(Ef[0]))
        u_best = uf[0, best_j]
        u_c, u_r = u_best[:3], u_best[3:]
        nc, nr = np.linalg.norm(u_c), np.linalg.norm(u_r)
        if nc > U_CAP or nr > U_CAP:
            u_c = u_c * min(1.0, U_CAP / max(nc, 1e-12))
            u_r = u_r * min(1.0, U_CAP / max(nr, 1e-12))
            Ry = Rotation.from_euler("y", float(fine[best_j])).as_matrix()
            pred_c = ak48[op_i] + np.einsum("tij,j->ti", kk, u_c)
            pred_r = np.einsum("ij,tj->ti", Ry, ar + np.einsum("tij,j->ti", kr, u_r))
            return float(np.sum((pred_c - pred_r) ** 2)), float(fine[best_j])
        return float(Ef[0, best_j]), float(fine[best_j])

    e_id, _ = _refine(0, id_y)
    e_prop, _ = _refine(bp_idx, bp_y)
    e_imp, _ = _refine(bi_idx, bi_y)
    return {
        "e_id": e_id,
        "r2_id": 1.0 - e_id / ss_tot,
        "bp_idx": bp_idx,
        "e_prop": e_prop,
        "r2_prop": 1.0 - e_prop / ss_tot,
        "bi_idx": bi_idx,
        "e_imp": e_imp,
        "r2_imp": 1.0 - e_imp / ss_tot,
    }


def _apply_proper_flip_to_raw_and_refilter(
    loaded: dict[str, Any],
    precond: dict[str, Any],
    body_band: dict[str, dict[str, Any]],
    imu: str,
    op_idx: int,
    raw_ref: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Apply confirmed proper O_24 flip to a copy of raw lin_acc, re-run R2B + R3 body_3_5hz."""
    st = loaded["streams"][imu]
    q = st["quat_xyzw"]
    a_raw = st["lin_acc"]
    a_corr = a_raw.copy()
    ok_q = np.all(np.isfinite(q), axis=1) & (np.linalg.norm(q, axis=1) > 1e-12) & np.all(np.isfinite(a_raw), axis=1)
    if np.any(ok_q):
        O = ALL48_MATS[op_idx]
        R_raw = Rotation.from_quat(q[ok_q]).as_matrix()
        a_loc = np.einsum("nji,nj->ni", R_raw, a_raw[ok_q])
        a_corr[ok_q] = np.einsum("nij,nj->ni", R_raw, a_loc @ O.T)

    gd = precond["grid_data"][imu]
    update_imu_lin_acc_100hz(
        gd,
        st["t_sample_acc_s"],
        a_corr,
        precond["t_grid_s"],
        precond["raw_valid_masks"][imu],
        precond["raw_artifact_bad"][imu],
    )
    body_band[imu] = filter_single_sensor_band(gd, precond["t_grid_s"], "body_3_5hz", raw_ref=raw_ref)
    return a_corr


def verify_and_fix_polarity(
    loaded: dict[str, Any],
    precond: dict[str, Any],
    body_band: dict[str, dict[str, Any]],
    raw_rot_refs: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Run R4 O_24/-O_24 check on body_3_5hz using unprojected d2(R_lin)/dt2 on deriv_observed_mask."""
    K_map: dict[str, np.ndarray] = {}
    connected: list[str] = []
    for s in ["HEAD"] + IMU_SENSORS:
        if s != "HEAD" and not precond["grid_data"][s].get("has_acceleration", True):
            continue
        ok = body_band[s]["deriv_observed_mask"]
        if int(np.sum(ok)) >= MIN_EXC:
            K_raw = d2_uniform_chunked(body_band[s]["R_lin"], body_band[s]["chunk_ok"])
            K_map[s] = np.where(ok[:, None, None], K_raw, 0.0)
            if s != "HEAD":
                connected.append(s)

    polarity: dict[str, dict[str, Any]] = {
        imu: {
            "op_idx": 0,
            "op_name": "I",
            "op_det": 1,
            "flipped": False,
            "quarantined": False,
            "r2_best": 0.0,
            "r2_identity": 0.0,
            "margin": 0.0,
        }
        for imu in IMU_SENSORS
    }
    corrected_raw_acc: dict[str, np.ndarray] = {}

    if not connected:
        return polarity, corrected_raw_acc

    pair_scores: dict[tuple[str, str], dict[str, Any]] = {}
    for imu in connected:
        for ref in ["HEAD"] + connected:
            if ref == imu or ref not in K_map:
                continue
            sc = _score_pair(
                body_band[imu]["R_so3"],
                body_band[imu]["lin_acc"],
                K_map[imu],
                body_band[imu]["deriv_observed_mask"],
                body_band[ref]["lin_acc"],
                K_map[ref],
                body_band[ref]["deriv_observed_mask"],
            )
            if sc is not None:
                pair_scores[(imu, ref)] = sc

    for imu in connected:
        prop_votes: dict[int, list[tuple[float, float]]] = {}
        imp_votes: dict[int, list[tuple[float, float]]] = {}
        strong_id = 0
        best_r2_id = -1e9
        best_r2_any = -1e9

        for ref in ["HEAD"] + connected:
            sc = pair_scores.get((imu, ref))
            if sc is None:
                continue
            r2_id = sc["r2_id"]
            if r2_id > best_r2_id:
                best_r2_id = r2_id
            ratio_p = sc["e_prop"] / max(sc["e_id"], 1e-9)
            ratio_i = sc["e_imp"] / max(sc["e_id"], 1e-9)
            if sc["r2_prop"] > best_r2_any:
                best_r2_any = sc["r2_prop"]
            if sc["r2_imp"] > best_r2_any and sc["r2_imp"] > sc["r2_prop"] + 0.10:
                best_r2_any = sc["r2_imp"]

            if r2_id > 0.65 and ratio_p >= 0.80 and ratio_i >= 0.80:
                strong_id += 1
            if sc["r2_imp"] >= 0.35 and ratio_i < 0.55 and sc["e_imp"] < sc["e_prop"] and sc["r2_imp"] > sc["r2_prop"] + 0.10:
                imp_votes.setdefault(sc["bi_idx"], []).append((ratio_i, sc["r2_imp"]))
            elif sc["bp_idx"] != 0 and ratio_p < 0.55 and sc["r2_prop"] > 0.25:
                prop_votes.setdefault(sc["bp_idx"], []).append((ratio_p, sc["r2_prop"]))

        if best_r2_id < -1e8:
            continue

        imp_winner = None
        if imp_votes:
            top_i, vs = max(imp_votes.items(), key=lambda kv: (len(kv[1]), max(v[1] for v in kv[1])))
            if (len(vs) >= 2 and len(vs) > strong_id) or (len(vs) == 1 and strong_id == 0 and vs[0][0] < 0.32 and vs[0][1] > 0.55):
                imp_winner = (top_i, max(v[1] for v in vs))

        if imp_winner is not None:
            op_i, r2_b = imp_winner
            polarity[imu] = {
                "op_idx": int(op_i),
                "op_name": ALL48_LABELS[op_i],
                "op_det": -1,
                "flipped": False,
                "quarantined": True,
                "r2_best": float(r2_b),
                "r2_identity": float(best_r2_id),
                "margin": float(r2_b - best_r2_id),
            }
            continue

        prop_winner = None
        if prop_votes:
            top_p, vs = max(prop_votes.items(), key=lambda kv: (len(kv[1]), max(v[1] for v in kv[1])))
            max_r2 = max(v[1] for v in vs)
            min_ratio = min(v[0] for v in vs)
            confirmed = (
                (len(vs) >= 2 and len(vs) > strong_id)
                or (len(vs) == 1 and strong_id == 0 and min_ratio < 0.32 and max_r2 > 0.55)
            )
            if confirmed and max_r2 >= 0.42:
                prop_winner = (top_p, max_r2)
            elif len(vs) >= 2 and strong_id == 0:
                polarity[imu] = {
                    "op_idx": int(top_p),
                    "op_name": ALL48_LABELS[top_p],
                    "op_det": 1,
                    "flipped": False,
                    "quarantined": True,
                    "r2_best": float(max_r2),
                    "r2_identity": float(best_r2_id),
                    "margin": float(max_r2 - best_r2_id),
                }
                continue

        if prop_winner is not None:
            op_p, r2_b = prop_winner
            corrected_raw_acc[imu] = _apply_proper_flip_to_raw_and_refilter(
                loaded, precond, body_band, imu, op_p, raw_rot_refs.get(imu)
            )
            polarity[imu] = {
                "op_idx": int(op_p),
                "op_name": ALL48_LABELS[op_p],
                "op_det": 1,
                "flipped": True,
                "quarantined": False,
                "r2_best": float(r2_b),
                "r2_identity": float(best_r2_id),
                "margin": float(r2_b - best_r2_id),
            }
        else:
            polarity[imu] = {
                "op_idx": 0,
                "op_name": "I",
                "op_det": 1,
                "flipped": False,
                "quarantined": False,
                "r2_best": float(best_r2_id),
                "r2_identity": float(best_r2_id),
                "margin": float(max(0.0, best_r2_any - best_r2_id)),
            }

    return polarity, corrected_raw_acc
