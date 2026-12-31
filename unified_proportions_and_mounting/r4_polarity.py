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
# The original 15-point refinement has 14 intervals per coarse bin.
_YAW_GRID = np.linspace(-np.pi, np.pi, N_YAW * (15 - 1), endpoint=False)
_RY_GRID = Rotation.from_euler("y", _YAW_GRID[:, None]).as_matrix()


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
    ktkr_y = (np.einsum("yi,ij->yj", Ry_9, S_kr_99)).reshape(n_y, 3, 3)

    H = np.zeros((n_y, 6, 6), dtype=np.float64)
    r_diag = RIDGE * float(m)
    eye3 = np.eye(3, dtype=np.float64)
    H[:, :3, :3] = ktk_k[None] + r_diag * eye3[None]
    H[:, 3:, 3:] = ktk_r[None] + r_diag * eye3[None]
    H[:, :3, 3:] = -ktkr_y
    H[:, 3:, :3] = -np.swapaxes(ktkr_y, 1, 2)

    S_k_ar_93 = (kk_m9.T @ ar).reshape(3, 3, 3).transpose(0, 2, 1).reshape(9, 3)
    vk_r = np.einsum("yi,ij->yj", Ry_9, S_k_ar_93)

    ops_2d = ops.reshape(n_op, m * 3)
    vk_op = np.einsum("oi,ij->oj", ops_2d, kk_2d)
    vr_r = kr_2d.T @ ar.reshape(m * 3)
    ops_oa_m = np.swapaxes(ops, 1, 2).reshape(n_op * 3, m)
    S_op_kr_9_o3 = (np.einsum("oi,ij->oj", ops_oa_m, kr_m9)).reshape(n_op, 9, 3).transpose(1, 0, 2).reshape(9, n_op * 3)
    vr_op = (np.einsum("yi,ij->yj", Ry_9, S_op_kr_9_o3)).reshape(n_y, n_op, 3).swapaxes(0, 1)

    g = np.empty((n_op, n_y, 6), dtype=np.float64)
    g[:, :, :3] = vk_r[None, :, :] - vk_op[:, None, :]
    g[:, :, 3:] = vr_op - vr_r[None, None, :]

    # All operations at one yaw share the same positive definite system.
    finite_sys = np.all(np.isfinite(H), axis=(1, 2)) & np.all(np.isfinite(g), axis=(0, 2))
    L = np.broadcast_to(np.eye(6, dtype=np.float64), H.shape).copy()
    ok_y = finite_sys.copy()
    if np.all(ok_y):
        try:
            L = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            ok_y[:] = False
            for yi in range(n_y):
                try:
                    L[yi] = np.linalg.cholesky(H[yi])
                    ok_y[yi] = True
                except np.linalg.LinAlgError:
                    pass
    else:
        for yi in range(n_y):
            if not ok_y[yi]:
                continue
            try:
                L[yi] = np.linalg.cholesky(H[yi])
            except np.linalg.LinAlgError:
                ok_y[yi] = False
    u = g.copy()
    for j in range(H.shape[-1]):
        u[:, :, j] -= np.einsum("yi,oyi->oy", L[:, j, :j], u[:, :, :j])
        u[:, :, j] /= L[:, j, j]
    for j in reversed(range(H.shape[-1])):
        u[:, :, j] -= np.einsum("yi,oyi->oy", L[:, j+1:, j], u[:, :, j+1:])
        u[:, :, j] /= L[:, j, j]
    # Score the actual bounded levers at every yaw, including both parities.
    for arm in (u[:, :, :3], u[:, :, 3:]):
        arm /= np.maximum(1.0, np.linalg.norm(arm, axis=-1, keepdims=True) / U_CAP)

    sum_ar2 = float(np.sum(ar * ar))
    sum_ak2 = np.sum(ops_2d * ops_2d, axis=1)
    S_op_ar_o9 = (np.einsum("oi,ij->oj", ops_oa_m, ar)).reshape(n_op, 9)
    dot_ar_ak = np.einsum("oi,yi->oy", S_op_ar_o9, Ry_9)
    b2 = sum_ar2 + sum_ak2[:, None] - 2.0 * dot_ar_ak
    ug = np.sum(u * g, axis=-1)
    u_reg = np.sum(u * u, axis=-1) * r_diag
    uHu = np.einsum("oyi,yij,oyj->oy", u, H, u)
    E_total = np.maximum(0.0, b2 - 2.0 * ug + uHu - u_reg)
    if not np.all(ok_y):
        E_total[:, ~ok_y] = np.inf
        u[:, ~ok_y, :] = 0.0
    return E_total, u


def _pair_errors(
    cand: dict[str, Any],
    kk: np.ndarray,
    ref: dict[str, Any],
    kr: np.ndarray,
    sel: np.ndarray,
    *,
    identity_only: bool = False,
) -> np.ndarray:
    """Profile both parities on one joint, observation support and yaw lattice."""
    acc = cand["lin_acc"][sel]
    if identity_only:
        ops = acc[None]
    else:
        R = cand["R_so3"][sel]
        local = np.einsum("tji,tj->ti", R, acc)
        ops = np.einsum("tij,otj->oti", R, np.einsum("oij,tj->oti", ALL48_MATS, local))
        ops[0] = acc
    E, _ = _eval_ops_on_yaws(
        ops, kk[sel], ref["lin_acc"][sel], kr[sel], _YAW_GRID, Ry=_RY_GRID
    )
    return E.min(axis=1)


def _separated(errors: np.ndarray, index: int, power: float) -> bool:
    """The gain over any alternative must exceed the unexplained residual."""
    if not np.isfinite(power) or not np.all(np.isfinite(errors)):
        return False
    loss = errors[index]
    rival = np.delete(errors, index).min()
    return bool(loss < power and rival - loss > loss + np.spacing(power) * errors.size)


def _identity_witnesses(
    pairs: dict[tuple[str, str], np.ndarray],
    source: str,
    ref: str,
    energy: dict[str, float],
) -> set[str]:
    """Which other links distinguish the reference's unchanged axes?"""
    return {
        u for (t, u), errors in pairs.items()
        if t == ref and u != source and _separated(errors, 0, min(energy[ref], energy[u]))
    }


def _persistent(
    original: dict[str, Any],
    trial: dict[str, Any],
    kk: np.ndarray,
    ref: dict[str, Any],
    kr: np.ndarray,
    sel: np.ndarray,
) -> bool:
    """Check the same joint before and after the midpoint of discriminating energy."""
    delta = trial["lin_acc"][sel] - original["lin_acc"][sel]
    if not np.all(np.isfinite(delta)):
        return False
    cumulative = np.cumsum(np.sum(delta ** 2, axis=1))
    if cumulative.size == 0 or cumulative[-1] <= 0.0:
        return False
    split = int(np.searchsorted(cumulative, cumulative[-1] / 2.0)) + 1
    for part in (sel[:split], sel[split:]):
        if part.size < 2:
            return False
        old = _pair_errors(original, kk, ref, kr, part, identity_only=True)[0]
        new = _pair_errors(trial, kk, ref, kr, part, identity_only=True)[0]
        if not (np.isfinite(old) and np.isfinite(new) and new < old):
            return False
    return True



def _trial_raw_transform(
    loaded: dict[str, Any],
    precond: dict[str, Any],
    body_band: dict[str, dict[str, Any]],
    imu: str,
    op_idx: int,
    raw_ref: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Apply a trial map to a copy of raw lin_acc, re-run R2B + R3 body_3_5hz."""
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


def _comparison_cohorts(
    connected: list[str],
    body_band: dict[str, dict[str, Any]],
    K_map: dict[str, np.ndarray],
):
    """Compare only contemporaneous alternatives, sharing work for equal cohorts."""
    ok = {s: body_band[s]["deriv_observed_mask"] for s in K_map}
    active = {s: np.linalg.norm(body_band[s]["lin_acc"], axis=1) > EXC_THRESH for s in K_map}
    groups: dict[tuple[str, ...], list[str]] = {}
    for imu in connected:
        sensors = tuple(
            s for s in K_map
            if s == imu or np.count_nonzero(ok[imu] & ok[s] & (active[imu] | active[s])) >= MIN_EXC
        )
        if len(sensors) > 1:
            groups.setdefault(sensors, []).append(imu)

    for sensors, targets in groups.items():
        valid = np.logical_and.reduce([ok[s] for s in sensors])
        # Every admitted rival must still have support on the common span.
        # If rivals only overlap this target at separate times, abstain.
        comparable = [
            imu for imu in targets if all(
                np.count_nonzero(valid & (active[imu] | active[t])) >= MIN_EXC
                for t in sensors if t != imu
            )
        ]
        if not comparable:
            continue
        sel = np.flatnonzero(valid & np.logical_or.reduce([active[s] for s in sensors]))
        if sel.size > MAX_EXC:
            sel = sel[np.linspace(0, sel.size - 1, MAX_EXC, dtype=np.int32)]
        pairs = {
            (s, t): _pair_errors(body_band[s], K_map[s], body_band[t], K_map[t], sel)
            for s in sensors if s != "HEAD" for t in sensors if t != s
        }
        energy = {s: float(np.sum(body_band[s]["lin_acc"][sel] ** 2)) for s in sensors}
        for imu in comparable:
            yield imu, sensors, sel, pairs, energy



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
            "decision": "insufficient_support",
        }
        for imu in IMU_SENSORS
    }
    corrected_raw_acc: dict[str, np.ndarray] = {}

    if not connected:
        return polarity, corrected_raw_acc

    # R4 runs before tracker assignment. Infer the closest moving joint from
    # the data instead of treating opposite limbs as independent witnesses.
    # All alternatives for one sensor use the same times and signal energy.
    accepted = {}
    refuted_identity: set[str] = set()
    refuted_context: dict[str, tuple[str, list[str], dict[tuple[str, str], np.ndarray], dict[str, float], float]] = {}
    for imu, sensors, sel, pairs, energy in _comparison_cohorts(connected, body_band, K_map):
        state = polarity[imu]
        state["decision"] = "ambiguous"
        partners = [t for t in sensors if t != imu]
        errors = np.stack([pairs[imu, t] for t in partners])
        best = errors.min(axis=0)
        op = int(np.argmin(best))
        ref = partners[int(np.argmin(errors[:, op]))]
        power = energy[imu]
        if power == 0.0:
            continue
        base = float(pairs[imu, ref][0])
        state["r2_identity"] = state["r2_best"] = 1.0 - base / power
        joint_power = min(power, energy[ref])
        if op == 0:
            if _separated(best, 0, joint_power):
                state["decision"] = "identity"
            continue

        def _identity_refuted(loss_op: float) -> bool:
            return bool(
                loss_op < joint_power
                and (best[0] - loss_op) > loss_op + np.spacing(joint_power) * best.size
            )

        # The filter and a rotating PCB-frame map do not commute. Confirm
        # the proposal on a private pre-filter trial, including reflections.
        trial_grid = precond["grid_data"][imu].copy()
        trial_band = {}
        raw = _trial_raw_transform(
            loaded, {**precond, "grid_data": {imu: trial_grid}}, trial_band,
            imu, op, raw_rot_refs.get(imu),
        )
        trial = trial_band[imu]
        if not np.all(trial["deriv_observed_mask"][sel]):
            if _identity_refuted(float(best[op])):
                refuted_identity.add(imu)
                refuted_context[imu] = (ref, partners, pairs, energy, power)
            continue
        trial_errors = _pair_errors(trial, K_map[imu], body_band[ref], K_map[ref], sel)
        loss = float(trial_errors[0])
        best[op] = loss
        if not (_separated(best, op, joint_power) and _separated(trial_errors, 0, joint_power)):
            if _identity_refuted(loss):
                refuted_identity.add(imu)
                refuted_context[imu] = (ref, partners, pairs, energy, power)
            continue
        # The other endpoint may explain the very same mismatch. For -I
        # the two fits are exactly equivalent. Resolve it only with a third
        # independently moving link that anchors the reference at identity.
        witnesses = None
        if ref != "HEAD" and pairs[ref, imu][1:].min() - loss <= loss:
            witnesses = _identity_witnesses(pairs, imu, ref, energy)
            if not witnesses:
                if _identity_refuted(loss):
                    refuted_identity.add(imu)
                    refuted_context[imu] = (ref, partners, pairs, energy, power)
                continue
        if not _persistent(body_band[imu], trial, K_map[imu], body_band[ref], K_map[ref], sel):
            if _identity_refuted(loss):
                refuted_identity.add(imu)
                refuted_context[imu] = (ref, partners, pairs, energy, power)
            continue
        if _identity_refuted(loss):
            refuted_identity.add(imu)
            refuted_context[imu] = (ref, partners, pairs, energy, power)
        accepted[imu] = {
            "op": op, "ref": ref, "loss": loss, "base": base, "power": power,
            "grid": trial_grid, "trial": trial, "raw": raw, "sel": sel, "witnesses": witnesses,
        }

    # If changing A restores its link to B, but changing B fits another
    # partner, these are rival explanations for B. Compare the native
    # trials on identical ticks. No support or no separation rules out both.
    conflicts = set()
    for imu, proposal in accepted.items():
        ref = proposal["ref"]
        if ref not in accepted:
            continue
        rival = accepted[ref]
        matched = np.array_equal(proposal["sel"], rival["sel"])
        if not matched or proposal["power"] <= 0.0 or rival["power"] <= 0.0:
            conflicts.add(imu)
            conflicts.add(ref)
            continue
        norm_errors = np.array([proposal["loss"] / proposal["power"], rival["loss"] / rival["power"]])
        if not _separated(norm_errors, 0, 1.0):
            conflicts.add(imu)
        if not _separated(norm_errors, 1, 1.0):
            conflicts.add(ref)

    applied: set[str] = set()
    for imu, proposal in accepted.items():
        if imu in conflicts:
            continue
        witnesses = proposal["witnesses"]
        if witnesses is not None and not witnesses.difference(accepted):
            continue
        applied.add(imu)
        op, loss = proposal["op"], proposal["loss"]
        base, power = proposal["base"], proposal["power"]
        det = int(ALL48_DETS[op])
        state = polarity[imu]
        state.update(
            op_idx=op, op_name=ALL48_LABELS[op], op_det=det,
            flipped=det > 0, quarantined=det < 0,
            r2_best=1.0 - loss / power,
            margin=(base - loss) / power,
            decision="correct" if det > 0 else "quarantine",
        )
        if det > 0:
            precond["grid_data"][imu].update(proposal["grid"])
            body_band[imu] = proposal["trial"]
            corrected_raw_acc[imu] = proposal["raw"]
    excluded_partners = set(applied)
    for imu in sorted(refuted_identity.difference(applied)):
        # Identity is decisively refuted relative to best[op], yet no single
        # non-identity map could be safely applied (tie, missing witness,
        # non-persistence, or conflict); quarantine instead of flowing on.
        # Do not let an applied (flipped or quarantined) partner contaminate
        # healthy peers with stale pre-flip pair errors.
        ref, partners, pairs, energy, power = refuted_context[imu]
        if ref in excluded_partners:
            remaining = [t for t in partners if t not in excluded_partners]
            if not remaining:
                continue
            rem_errors = np.stack([pairs[imu, t] for t in remaining])
            rem_best = rem_errors.min(axis=0)
            rem_op = int(np.argmin(rem_best))
            rem_ref = remaining[int(np.argmin(rem_errors[:, rem_op]))]
            rem_base = float(pairs[imu, rem_ref][0])
            polarity[imu]["r2_identity"] = polarity[imu]["r2_best"] = 1.0 - rem_base / power
            rem_jp = min(power, energy[rem_ref])
            if rem_op == 0:
                if _separated(rem_best, 0, rem_jp):
                    polarity[imu]["decision"] = "identity"
                continue
            if not (
                np.all(np.isfinite(rem_best))
                and np.isfinite(rem_jp)
                and rem_best[rem_op] < rem_jp
                and (rem_best[0] - rem_best[rem_op]) > rem_best[rem_op] + np.spacing(rem_jp) * rem_best.size
            ):
                continue
            polarity[imu]["r2_best"] = 1.0 - float(rem_best[rem_op]) / power
        polarity[imu]["quarantined"] = True
        polarity[imu]["decision"] = "quarantine"
    return polarity, corrected_raw_acc

