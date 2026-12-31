"""Optional blind IMU-to-segment Auto-ID decoupled from core Stage R5 regimes.

Pure NumPy/SciPy, standard ASCII. Consumes R1..R4 body_3_5hz without mutating
any upstream arrays. Direct calls to run_r5_regimes_and_autoid default
run_autoid=False; pipeline/CLI (pipeline_r1_r7.py, pipeline_r1_r12.py,
run_calibration.py) retain the historical advisory default True.
The hips determine side through the two thigh joints. The knees pair each
ankle with a thigh. A tracker cannot decide its own role by an isolated
acceleration that disagrees with every possible joint.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from r1_loader import IMU_SENSORS, OPTICAL_SENSORS
from r3_filter_bank import d2_uniform_chunked

_EPS = 1e-9
_AUTOID_N_YAW = 12
_AUTOID_RIDGE = 0.05
_AUTOID_U_CAP_M = 0.55
_AUTOID_EXC_MPS2 = 0.35
_AUTOID_MIN_EXC = 30
_AUTOID_MAX_EXC = 220
_AUTOID_FALLBACK_TOP = 120
_AUTOID_LR_MIN_M = 0.06
_AUTOID_LR_SNR_THRESH = 15.0

_COARSE_YAWS = np.linspace(-np.pi, np.pi, _AUTOID_N_YAW, endpoint=False)
_COARSE_RY = Rotation.from_euler("y", _COARSE_YAWS[:, None]).as_matrix()

_FULL_IMU_TREE_EDGES = [
    ("CHEST", "WAIST"),
    ("WAIST", "HIP"),
    ("HIP", "L_TH"),
    ("HIP", "R_TH"),
    ("L_TH", "L_SH"),
    ("R_TH", "R_SH"),
    ("CHEST", "L_UA"),
    ("CHEST", "R_UA"),
]
_OPT_TREE_EDGES = [
    ("HEAD", "CHEST"),
    ("L_CTRL", "L_UA"),
    ("R_CTRL", "R_UA"),
]


def _wrap_rad(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _has_imu_acc(r1_r4: dict[str, Any], sensor: str) -> bool:
    st = r1_r4.get("input_stats", {}).get(sensor, {})
    return bool(st.get("has_acceleration", 1))


def _eval_identity_on_yaws(
    ac: np.ndarray,
    kc: np.ndarray,
    ar: np.ndarray,
    kr: np.ndarray,
    yaws: np.ndarray,
    Ry: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form vectorized 6x6 ridge-LS residual E(yaw) and lever arms."""
    m = ar.shape[0]
    n_y = len(yaws)
    if Ry is None:
        Ry = Rotation.from_euler("y", np.asarray(yaws, dtype=np.float64)[:, None]).as_matrix()
    Ry_9 = Ry.reshape(n_y, 9)

    kc_2d = kc.reshape(m * 3, 3)
    kr_2d = kr.reshape(m * 3, 3)
    ktk_c = kc_2d.T @ kc_2d
    ktk_r = kr_2d.T @ kr_2d

    kc_m9 = kc.reshape(m, 9)
    kr_m9 = kr.reshape(m, 9)
    S_kr_99 = (kc_m9.T @ kr_m9).reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
    ktkr_y = (Ry_9 @ S_kr_99).reshape(n_y, 3, 3)

    r_diag = _AUTOID_RIDGE * float(m)
    eye3 = np.eye(3, dtype=np.float64)
    H = np.zeros((n_y, 6, 6), dtype=np.float64)
    H[:, :3, :3] = ktk_c[None] + r_diag * eye3[None]
    H[:, 3:, 3:] = ktk_r[None] + r_diag * eye3[None]
    H[:, :3, 3:] = -ktkr_y
    H[:, 3:, :3] = -np.swapaxes(ktkr_y, 1, 2)

    S_kc_ar_93 = (kc_m9.T @ ar).reshape(3, 3, 3).transpose(0, 2, 1).reshape(9, 3)
    vc_r = Ry_9 @ S_kc_ar_93
    vc_c = kc_2d.T @ ac.reshape(m * 3)
    vr_r = kr_2d.T @ ar.reshape(m * 3)
    S_ac_kr_93 = (ac.T @ kr_m9).reshape(9, 3)
    vr_c = Ry_9 @ S_ac_kr_93

    g = np.empty((n_y, 6), dtype=np.float64)
    g[:, :3] = vc_r - vc_c[None, :]
    g[:, 3:] = vr_c - vr_r[None, :]

    u = np.linalg.solve(H, g[:, :, None])[:, :, 0]

    sum_ar2 = float(np.sum(ar * ar))
    sum_ac2 = float(np.sum(ac * ac))
    dot_ar_ac = (ac.T @ ar).reshape(9) @ Ry_9.T
    b2 = sum_ar2 + sum_ac2 - 2.0 * dot_ar_ac
    ug = np.sum(u * g, axis=-1)
    u_reg = np.sum(u * u, axis=-1) * r_diag
    E = np.maximum(0.0, b2 - ug - u_reg)
    return E, u


def _score_joint_pair(
    ac_all: np.ndarray,
    kc_all: np.ndarray,
    ok_c: np.ndarray,
    ar_all: np.ndarray,
    kr_all: np.ndarray,
    ok_r: np.ndarray,
) -> dict[str, Any] | None:
    """Pairwise S^1 VarPro joint-acceleration fit on body_3_5hz."""
    ok = ok_c & ok_r
    idx_all = np.where(ok)[0]
    if idx_all.size < _AUTOID_MIN_EXC:
        return None
    exc = np.maximum(
        np.linalg.norm(ar_all[idx_all], axis=1),
        np.linalg.norm(ac_all[idx_all], axis=1),
    )
    sel = idx_all[exc > _AUTOID_EXC_MPS2]
    if sel.size < _AUTOID_MIN_EXC:
        sel = idx_all[np.argsort(exc)[-min(_AUTOID_FALLBACK_TOP, idx_all.size):]]
    elif sel.size > _AUTOID_MAX_EXC:
        sel = sel[np.linspace(0, sel.size - 1, _AUTOID_MAX_EXC, dtype=np.int64)]

    ar = ar_all[sel]
    ac = ac_all[sel]
    ss_tot = float(np.sum(ar * ar) + np.sum(ac * ac)) * 0.5
    if ss_tot < 1e-6:
        return None
    kr = kr_all[sel]
    kc = kc_all[sel]

    E_c, _ = _eval_identity_on_yaws(ac, kc, ar, kr, _COARSE_YAWS, Ry=_COARSE_RY)
    y0 = float(_COARSE_YAWS[int(np.argmin(E_c))])

    fine = y0 + np.radians(np.linspace(-18.0, 18.0, 19))
    E_f, u_f = _eval_identity_on_yaws(ac, kc, ar, kr, fine)
    jf = int(np.argmin(E_f))
    psi = _wrap_rad(float(fine[jf]))
    u_c = u_f[jf, :3].copy()
    u_r = u_f[jf, 3:].copy()
    nc, nr = float(np.linalg.norm(u_c)), float(np.linalg.norm(u_r))
    if nc > _AUTOID_U_CAP_M or nr > _AUTOID_U_CAP_M:
        u_c *= min(1.0, _AUTOID_U_CAP_M / max(nc, _EPS))
        u_r *= min(1.0, _AUTOID_U_CAP_M / max(nr, _EPS))
        Ry = Rotation.from_euler("y", psi).as_matrix()
        pc = ac + np.einsum("tij,j->ti", kc, u_c)
        pr = np.einsum("ij,tj->ti", Ry, ar + np.einsum("tij,j->ti", kr, u_r))
        e_best = float(np.sum((pc - pr) ** 2))
    else:
        e_best = float(E_f[jf])

    r2 = float(1.0 - e_best / max(2.0 * ss_tot, _EPS))
    return {
        "r2": r2,
        "err_norm": float(e_best / max(2.0 * ss_tot, _EPS)),
        "psi_r_to_c": psi,
        "u_c": u_c,
        "u_r": u_r,
        "n_pts": int(sel.size),
    }


def _active_tree_edges(
    active_imu_slots: list[str], opt_present: list[str]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    s_set = set(active_imu_slots)
    imu_edges: list[tuple[str, str]] = []
    if "CHEST" in s_set and "WAIST" in s_set and "HIP" in s_set:
        imu_edges.extend([("CHEST", "WAIST"), ("WAIST", "HIP")])
    elif "CHEST" in s_set and "HIP" in s_set:
        imu_edges.append(("CHEST", "HIP"))
    for a, b in _FULL_IMU_TREE_EDGES:
        if (a, b) in (("CHEST", "WAIST"), ("WAIST", "HIP")):
            continue
        if a in s_set and b in s_set:
            imu_edges.append((a, b))
    o_set = set(opt_present)
    opt_edges = [(o, im) for o, im in _OPT_TREE_EDGES if o in o_set and im in s_set]
    return imu_edges, opt_edges


def _estimate_lr_width_irls(
    ref_slot: str,
    left_slot: str,
    right_slot: str,
    pair_fit: dict[tuple[str, str], dict[str, Any]],
    acc_map: dict[str, np.ndarray],
    K_map: dict[str, np.ndarray],
    ok_map: dict[str, np.ndarray],
    e_right_ref_local: np.ndarray,
) -> dict[str, Any]:
    """Scale-free 1-parameter IRLS lateral width check separating left vs right."""
    pf_L = pair_fit.get((ref_slot, left_slot))
    pf_R = pair_fit.get((ref_slot, right_slot))
    if pf_L is None or pf_R is None:
        return {"observable": False, "width_m": 0.0, "snr": 0.0, "n_turn": 0}

    ok = ok_map[ref_slot] & ok_map[left_slot] & ok_map[right_slot]
    idx = np.where(ok)[0]
    if idx.size < 10:
        return {"observable": False, "width_m": 0.0, "snr": 0.0, "n_turn": 0}

    K_ref = K_map[ref_slot][idx]
    power = np.sum(K_ref * K_ref, axis=(1, 2))
    sel_local = power > 0.25
    if int(np.sum(sel_local)) < 10:
        return {"observable": False, "width_m": 0.0, "snr": 0.0, "n_turn": int(np.sum(sel_local))}

    sel = idx[sel_local]
    Ks = K_ref[sel_local]
    g = np.einsum("tij,j->ti", Ks, e_right_ref_local)

    def _joint_in_ref(limb: str, pf: dict[str, Any]) -> np.ndarray:
        u = pf["u_c"]
        psi = pf["psi_r_to_c"]
        v = acc_map[limb][sel] + np.einsum("tij,j->ti", K_map[limb][sel], u)
        cp, sp = math.cos(psi), math.sin(psi)
        out = np.empty_like(v)
        out[:, 0] = cp * v[:, 0] - sp * v[:, 2]
        out[:, 1] = v[:, 1]
        out[:, 2] = sp * v[:, 0] + cp * v[:, 2]
        return out

    y = _joint_in_ref(right_slot, pf_R) - _joint_in_ref(left_slot, pf_L)
    m = len(sel)
    w_obs = np.ones(m, dtype=np.float64)
    w_est = 0.0
    power_tot = float(np.sum(g * g))
    res_1d = np.zeros(m, dtype=np.float64)
    for it in range(5):
        num = float(np.sum(w_obs * np.sum(g * y, axis=1)))
        den = float(np.sum(w_obs * np.sum(g * g, axis=1))) + 1e-6
        w_est = num / den
        diff = y - w_est * g
        dist = np.linalg.norm(diff, axis=1)
        if it < 4:
            w_obs = 1.0 / np.maximum(0.5, dist)
        else:
            gn = np.sum(g * g, axis=1)
            proj = np.sum(g * diff, axis=1)
            res_1d = np.where(gn > 1e-12, np.abs(proj) / np.sqrt(np.maximum(gn, 1e-12)), dist)

    scale = max(0.30, 1.4826 * float(np.median(res_1d)))
    snr = abs(w_est) * math.sqrt(max(power_tot, 0.0)) / scale
    obs = (abs(w_est) >= _AUTOID_LR_MIN_M) and (snr >= _AUTOID_LR_SNR_THRESH)
    return {
        "observable": bool(obs),
        "width_m": float(w_est),
        "snr": float(snr),
        "n_turn": int(m),
    }


def _find_swap_cycles(perm_a: dict[str, str], perm_b: dict[str, str]) -> list[list[str]]:
    inv_b = {v: k for k, v in perm_b.items()}
    diff_nodes = [s for s in perm_a if perm_a[s] != perm_b[s]]
    seen: set[str] = set()
    cycles: list[list[str]] = []
    for start in diff_nodes:
        if start in seen:
            continue
        cyc: list[str] = []
        cur = start
        while cur not in seen:
            seen.add(cur)
            cyc.append(cur)
            cur = inv_b[perm_a[cur]]
        if len(cyc) >= 2:
            cycles.append(cyc)
    return cycles


def _estimate_head_to_ref_psi(
    ref_slot: str,
    slot_to_tid: dict[str, str],
    pair_fit: dict[tuple[str, str], dict[str, Any]],
) -> float | None:
    """A missing path cannot establish which way is right in the HIP frame."""
    if "CHEST" not in slot_to_tid:
        return None
    t_ch = slot_to_tid["CHEST"]
    pf_hc = pair_fit.get(("HEAD", t_ch))
    if pf_hc is None:
        return None
    psi_h_c = pf_hc["psi_r_to_c"]
    if ref_slot == "CHEST":
        return psi_h_c
    if ref_slot == "HIP":
        if "WAIST" in slot_to_tid:
            pf_cw = pair_fit.get((t_ch, slot_to_tid["WAIST"]))
            pf_wh = pair_fit.get((slot_to_tid["WAIST"], slot_to_tid["HIP"]))
            if pf_cw is not None and pf_wh is not None:
                return psi_h_c + pf_cw["psi_r_to_c"] + pf_wh["psi_r_to_c"]
        pf_ch = pair_fit.get((t_ch, slot_to_tid["HIP"]))
        if pf_ch is not None:
            return psi_h_c + pf_ch["psi_r_to_c"]
    return None


def _compute_ref_right_local(
    body: dict[str, dict[str, Any]],
    ref_tid: str,
    psi_head_to_ref: float | None,
    anchor_i0: int | None,
    win_mask: np.ndarray,
    grid_hz: float,
) -> np.ndarray | None:
    if psi_head_to_ref is None:
        return None
    ok_both = (
        np.asarray(body["HEAD"]["observed_mask"], dtype=bool)
        & np.asarray(body[ref_tid]["observed_mask"], dtype=bool)
        & win_mask
    )
    if not np.any(ok_both):
        return None

    n = len(ok_both)
    if anchor_i0 is not None and 0 <= anchor_i0 < n:
        hw = max(5, int(round(0.35 * float(grid_hz))))
        lo = max(0, anchor_i0 - hw)
        hi = min(n, anchor_i0 + hw + 1)
        m = np.zeros(n, dtype=bool)
        m[lo:hi] = True
        m &= ok_both
        ok_use = m if int(np.sum(m)) >= 10 else ok_both
    else:
        ok_use = ok_both

    Rh = body["HEAD"]["R_so3"][ok_use]
    fwd = -Rh[:, :, 2]
    fwd_xz = np.column_stack([fwd[:, 0], np.zeros(len(fwd)), fwd[:, 2]])
    fn = np.linalg.norm(fwd_xz, axis=1, keepdims=True)
    ok_f = fn[:, 0] > 1e-4
    if not np.any(ok_f):
        return None
    fwd_m = np.median(fwd_xz[ok_f] / fn[ok_f], axis=0)
    e_right_room = np.cross(fwd_m, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    e_right_room[1] = 0.0
    ern = float(np.linalg.norm(e_right_room))
    if ern < 1e-6:
        return None
    e_right_room /= ern

    cp, sp = math.cos(psi_head_to_ref), math.sin(psi_head_to_ref)
    e_right_ref_world = np.array(
        [cp * e_right_room[0] + sp * e_right_room[2], 0.0, -sp * e_right_room[0] + cp * e_right_room[2]],
        dtype=np.float64,
    )
    R_ref = body[ref_tid]["R_so3"][ok_use][ok_f]
    v_loc = np.einsum("tji,j->ti", R_ref, e_right_ref_world)
    v_med = np.median(v_loc, axis=0)
    vn = float(np.linalg.norm(v_med))
    if vn < 1e-6:
        return None
    return v_med / vn


def _compute_lr_penalty(
    assign: dict[str, str],
    best_tree_assign: dict[str, str],
    lr_th: dict[str, Any],
    *,
    penalty_per_pair: float = 0.35,
) -> float:
    """Only direct hip joints measure hip width. Knee edges pair the ankles."""
    pen = 0.0
    if lr_th.get("observable") and "L_TH" in assign and "R_TH" in assign:
        if lr_th["width_m"] > 0.0:
            ok_th = (
                assign["L_TH"] == best_tree_assign["L_TH"]
                and assign["R_TH"] == best_tree_assign["R_TH"]
            )
        else:
            ok_th = (
                assign["L_TH"] == best_tree_assign["R_TH"]
                and assign["R_TH"] == best_tree_assign["L_TH"]
            )
        if not ok_th:
            pen += penalty_per_pair
    return pen


def _isolated_acceleration(
    nodes: list[str],
    movable: list[str],
    pair_fit: dict[tuple[str, str], dict[str, Any]],
    acc: dict[str, np.ndarray],
    K: dict[str, np.ndarray],
    ok: dict[str, np.ndarray],
) -> np.ndarray:
    """Find unsupported motion before choosing which joints form the tree."""
    closest = np.full((len(nodes), len(ok[nodes[0]])), np.inf)
    for i, a in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            pf = pair_fit.get((a, b))
            if pf is None:
                continue
            shared = ok[a] & ok[b]
            pa = acc[a][shared] + K[a][shared] @ pf["u_r"]
            pb = acc[b][shared] + K[b][shared] @ pf["u_c"]
            yaw = Rotation.from_euler("y", pf["psi_r_to_c"])
            err = np.sum((yaw.apply(pa) - pb) ** 2, axis=1)
            for k in (i, j):
                closest[k, shared] = np.minimum(closest[k, shared], err)

    # A missing partner is no evidence for or against any assignment.
    closest[np.isposinf(closest)] = 0.0
    total_error = closest.sum(axis=0)
    # Challenge times when one IMU disagrees at even its best joint more
    # than all peers combined. Coherent motion elsewhere can be arbitrarily
    # energetic without providing evidence for that IMU's assignment.
    suspect = closest > total_error - closest
    return np.any(suspect[[s in movable for s in nodes]], axis=0)


def run_blind_autoid(
    r1_r4: dict[str, Any],
    *,
    shuffle_seed: int | None = None,
    t_win_s: tuple[float, float] | None = None,
    anchor_i0: int | None = None,
) -> dict[str, Any]:
    """Single-filtered, R4-aware blind IMU-to-segment Auto-ID on body_3_5hz."""
    t = r1_r4["t_grid_s"]

    win_mask = np.ones(len(t), dtype=bool)
    if t_win_s is not None:
        win_mask = (t >= float(t_win_s[0])) & (t <= float(t_win_s[1]))

    answer = _identify(r1_r4, win_mask, anchor_i0, shuffle_seed)
    isolated = answer.pop("_isolated", None)
    if isolated is None or not np.any(isolated):
        return answer

    # Repeat the complete search with identical withheld times for every
    # competitor. Never promote a runner-up or break a tie by deleting data.
    check = _identify(r1_r4, win_mask & ~isolated, anchor_i0, shuffle_seed, confirm=True)
    answer["withheld_samples"] = int(np.sum(isolated))
    answer["confirmation_margin"] = check["margin"]
    if (not check["identified"]
            or check["movable_slots"] != answer["movable_slots"]
            or check["opt_present"] != answer["opt_present"]
            or check["perm_slot_to_tracker"] != answer["perm_slot_to_tracker"]):
        answer["identified"] = False
        answer["reason"] = "assignment_depends_on_isolated_motion"
    return answer


def _identify(
    r1_r4: dict[str, Any], win_mask: np.ndarray, anchor_i0: int | None,
    shuffle_seed: int | None, *, confirm: bool = False,
) -> dict[str, Any]:
    body = r1_r4["copies"]["body_3_5hz"]
    pol = r1_r4.get("polarity", {})
    active_imu_slots: list[str] = []
    pinned_slots: dict[str, str] = {}
    movable_slots: list[str] = []

    for s in IMU_SENSORS:
        ok_n = int(np.sum(np.asarray(body[s]["deriv_observed_mask"], dtype=bool) & win_mask))
        if ok_n < _AUTOID_MIN_EXC:
            pinned_slots[s] = "disconnected"
            continue
        active_imu_slots.append(s)
        if not _has_imu_acc(r1_r4, s):
            pinned_slots[s] = "no_acceleration"
        elif bool(pol.get(s, {}).get("quarantined", False)):
            pinned_slots[s] = "r4_quarantined"
        else:
            movable_slots.append(s)

    opt_present = [
        o for o in OPTICAL_SENSORS
        if int(np.sum(np.asarray(body[o]["deriv_observed_mask"], dtype=bool) & win_mask)) >= _AUTOID_MIN_EXC
    ]

    if len(movable_slots) < 2:
        return {
            "identified": False,
            "reason": "insufficient_movable_imus",
            "active_slots": active_imu_slots,
            "pinned_slots": pinned_slots,
            "opt_present": opt_present,
            "lr_observable": False,
            "lr_snr": 0.0,
            "lr_width_m": 0.0,
            "knee_cross_ambig": False,
            "swap_cycles": [],
            "perm_slot_to_tracker": {s: s for s in active_imu_slots},
            "margin": 0.0,
        }

    rng = np.random.default_rng(shuffle_seed)
    tracker_slots = list(movable_slots)
    if shuffle_seed is not None:
        rng.shuffle(tracker_slots)

    acc_map: dict[str, np.ndarray] = {}
    K_map: dict[str, np.ndarray] = {}
    ok_map: dict[str, np.ndarray] = {}
    for s in opt_present + active_imu_slots:
        e = body[s]
        ok = np.asarray(e["deriv_observed_mask"], dtype=bool) & win_mask
        K_raw = d2_uniform_chunked(
            np.asarray(e["R_lin"], dtype=np.float64),
            np.asarray(e["chunk_ok"], dtype=bool),
        )
        acc_map[s] = np.where(ok[:, None], np.asarray(e["lin_acc"], dtype=np.float64), 0.0)
        K_map[s] = np.where(ok[:, None, None], K_raw, 0.0)
        ok_map[s] = ok

    pair_fit: dict[tuple[str, str], dict[str, Any]] = {}
    all_nodes = opt_present + tracker_slots
    for i_idx in range(len(all_nodes)):
        na = all_nodes[i_idx]
        if na in pinned_slots and pinned_slots[na] in ("disconnected", "no_acceleration", "r4_quarantined"):
            continue
        for j_idx in range(i_idx + 1, len(all_nodes)):
            nb = all_nodes[j_idx]
            if na in opt_present and nb in opt_present:
                continue
            sc = _score_joint_pair(acc_map[nb], K_map[nb], ok_map[nb], acc_map[na], K_map[na], ok_map[na])
            if sc is not None:
                pair_fit[(na, nb)] = sc
                pair_fit[(nb, na)] = {
                    "r2": sc["r2"],
                    "err_norm": sc["err_norm"],
                    "psi_r_to_c": -sc["psi_r_to_c"],
                    "u_c": sc["u_r"],
                    "u_r": sc["u_c"],
                    "n_pts": sc["n_pts"],
                }

    imu_edges, opt_edges = _active_tree_edges(active_imu_slots, opt_present)

    def _edge_err(a: str, b: str) -> float:
        pf = pair_fit.get((a, b))
        return 1.25 if pf is None else float(min(1.5, pf["err_norm"]))

    slot_order = [s for s in ("CHEST", "L_UA", "R_UA", "WAIST", "HIP", "L_TH", "R_TH", "L_SH", "R_SH") if s in movable_slots]
    for s in movable_slots:
        if s not in slot_order:
            slot_order.append(s)

    movable_set = set(movable_slots)
    movable_opt_edges = [(o, im) for o, im in opt_edges if im in movable_set]
    movable_imu_edges = [(a, b) for a, b in imu_edges if a in movable_set and b in movable_set]

    def _movable_tree_cost(assign: dict[str, str]) -> float:
        return float(
            sum(_edge_err(o, assign[im]) for o, im in movable_opt_edges if im in assign)
            + sum(_edge_err(assign[a], assign[b]) for a, b in movable_imu_edges if a in assign and b in assign)
        )

    fixed_opt_edges: dict[str, list[str]] = {s: [] for s in movable_slots}
    for o, im in movable_opt_edges:
        fixed_opt_edges[im].append(o)

    adj_movable: dict[str, list[str]] = {s: [] for s in movable_slots}
    for a, b in movable_imu_edges:
        adj_movable[a].append(b)
        adj_movable[b].append(a)

    m_sz = len(movable_slots)
    hung_cost = np.zeros((m_sz, m_sz), dtype=np.float64)
    for i, slot in enumerate(movable_slots):
        deg_s = len(adj_movable[slot])
        for j, tid in enumerate(tracker_slots):
            c = sum(_edge_err(o, tid) for o in fixed_opt_edges[slot])
            if deg_s > 0:
                errs = sorted(_edge_err(tid, other) for other in tracker_slots if other != tid)
                c += 0.35 * float(np.sum(errs[:deg_s]))
            hung_cost[i, j] = c
    row_ind, col_ind = linear_sum_assignment(hung_cost)
    hung_perm = {movable_slots[r]: tracker_slots[c] for r, c in zip(row_ind, col_ind)}

    beam_width = 64 if m_sz >= 7 else 120
    beam: list[tuple[float, dict[str, str], frozenset[str]]] = [(0.0, {}, frozenset())]
    for slot in slot_order:
        next_beam: list[tuple[float, dict[str, str], frozenset[str]]] = []
        prior = set(slot_order[: slot_order.index(slot)])
        placed_neighbors = [nb for nb in adj_movable[slot] if nb in prior]
        opt_nbs = fixed_opt_edges[slot]
        for cur_cost, assign, used in beam:
            for tid in tracker_slots:
                if tid in used:
                    continue
                inc = sum(_edge_err(o, tid) for o in opt_nbs) + sum(_edge_err(assign[nb], tid) for nb in placed_neighbors)
                new_assign = dict(assign)
                new_assign[slot] = tid
                next_beam.append((cur_cost + inc, new_assign, used | {tid}))
        next_beam.sort(key=lambda x: x[0])
        beam = next_beam[:beam_width]

    candidates: list[tuple[float, dict[str, str]]] = []
    for c_val, assign, _ in beam:
        full = dict(assign)
        for ps in pinned_slots:
            if ps in active_imu_slots:
                full[ps] = ps
        candidates.append((float(c_val), full))

    h_full = dict(hung_perm)
    for ps in pinned_slots:
        if ps in active_imu_slots:
            h_full[ps] = ps
    if all(h_full != c[1] for c in candidates):
        candidates.append((float(_movable_tree_cost(h_full)), h_full))

    candidates.sort(key=lambda x: x[0])
    best_tree_assign = dict(candidates[0][1])
    for swap_pairs in (
        [("L_TH", "R_TH"), ("L_SH", "R_SH")],
        [("L_TH", "R_TH")],
        [("L_SH", "R_SH")],
        [("L_TH", "R_SH")],
        [("R_TH", "L_SH")],
        [("L_TH", "R_SH"), ("R_TH", "L_SH")],
    ):
        if all(a in movable_slots and b in movable_slots for a, b in swap_pairs):
            sw = dict(best_tree_assign)
            for a, b in swap_pairs:
                sw[a], sw[b] = sw[b], sw[a]
            sc_sw = _movable_tree_cost(sw)
            if all(sw != c[1] for c in candidates):
                candidates.append((float(sc_sw), sw))

    lr_th = {"observable": False, "width_m": 0.0, "snr": 0.0, "n_turn": 0}
    lr_sh = {"observable": False, "width_m": 0.0, "snr": 0.0, "n_turn": 0}
    grid_hz = float(r1_r4["meta"]["grid_hz"])

    ref_slot = "HIP" if "HIP" in movable_set else ""
    if ref_slot and "HEAD" in opt_present:
        ref_tid = best_tree_assign[ref_slot]
        psi_h_to_ref = _estimate_head_to_ref_psi(ref_slot, best_tree_assign, pair_fit)
        e_right_loc = _compute_ref_right_local(body, ref_tid, psi_h_to_ref, anchor_i0, win_mask, grid_hz)
        if e_right_loc is not None and "L_TH" in best_tree_assign and "R_TH" in best_tree_assign:
            lr_th = _estimate_lr_width_irls(
                ref_tid, best_tree_assign["L_TH"], best_tree_assign["R_TH"],
                pair_fit, acc_map, K_map, ok_map, e_right_loc,
            )

    lr_observable = bool(lr_th["observable"])
    lr_snr = float(lr_th["snr"])
    lr_width_m = float(lr_th["width_m"])

    def _lr_penalty(assign: dict[str, str]) -> float:
        if not lr_observable:
            return 0.0
        return _compute_lr_penalty(assign, best_tree_assign, lr_th)

    scored = sorted(
        [(c_val + _lr_penalty(assign), c_val, assign) for c_val, assign in candidates],
        key=lambda x: x[0],
    )
    best_total, best_tree_cost, best_assign = scored[0]
    second_total = scored[1][0] if len(scored) > 1 else best_total
    margin = float(second_total - best_total)

    near_cycles: list[list[str]] = []
    knee_cross_ambig = False
    for tot, _, assign in scored[1:12]:
        if (tot - best_total) <= 0.12:
            for cyc in _find_swap_cycles(best_assign, assign):
                if cyc not in near_cycles:
                    near_cycles.append(cyc)
                cset = set(cyc)
                if ("L_TH" in cset and "R_SH" in cset) or ("R_TH" in cset and "L_SH" in cset):
                    knee_cross_ambig = True
    if not lr_observable and all(s in best_assign for s in ("L_TH", "R_TH", "L_SH", "R_SH")):
        sw_k = dict(best_assign)
        sw_k["L_TH"], sw_k["R_SH"] = sw_k["R_SH"], sw_k["L_TH"]
        if (_movable_tree_cost(sw_k) - best_tree_cost) < 0.15:
            knee_cross_ambig = True

    n_act = len(movable_slots)
    r2_mat = np.eye(n_act, dtype=np.float64)
    for i in range(n_act):
        for j in range(i + 1, n_act):
            pf = pair_fit.get((movable_slots[i], movable_slots[j]))
            val = float(pf["r2"]) if pf is not None else 0.0
            r2_mat[i, j] = val
            r2_mat[j, i] = val

    n_exact = sum(1 for s in active_imu_slots if best_assign.get(s) == s)

    if len(movable_slots) == 2:
        identified = bool(len(scored) > 1 and margin > 0.0)
    else:
        identified = bool(margin >= 0.01)

    result = {
        "identified": identified,
        "active_slots": active_imu_slots,
        "movable_slots": movable_slots,
        "pinned_slots": pinned_slots,
        "opt_present": opt_present,
        "imu_edges": imu_edges,
        "opt_edges": opt_edges,
        "shuffle_seed": shuffle_seed,
        "perm_slot_to_tracker": best_assign,
        "n_exact_match": int(n_exact),
        "n_active": int(len(active_imu_slots)),
        "exact_accuracy": float(n_exact / max(1, len(active_imu_slots))),
        "best_cost": float(best_total),
        "best_tree_cost": float(best_tree_cost),
        "second_cost": float(second_total),
        "margin": margin,
        "swap_cycles": near_cycles,
        "knee_cross_ambig": bool(knee_cross_ambig),
        "lr_observable": lr_observable,
        "lr_snr": lr_snr,
        "lr_width_m": lr_width_m,
        "lr_th": lr_th,
        "lr_sh": lr_sh,
        "hungarian_perm": hung_perm,
        "r2_matrix": r2_mat,
        "r2_matrix_slots": list(movable_slots),
        "cost_matrix_hungarian": hung_cost,
        "cost_matrix_rows": list(movable_slots),
        "cost_matrix_cols": list(tracker_slots),
    }
    if identified and not confirm:
        result["_isolated"] = _isolated_acceleration(
            all_nodes, movable_slots, pair_fit, acc_map, K_map, ok_map,
        )
    return result


def run_blind_autoid_window(
    r1_r4: dict[str, Any],
    *,
    t_win_s: tuple[float, float] | None = None,
    shuffle_seed: int | None = None,
) -> dict[str, Any]:
    """Run blind Auto-ID on a restricted time window."""
    return run_blind_autoid(r1_r4, shuffle_seed=shuffle_seed, t_win_s=t_win_s)
