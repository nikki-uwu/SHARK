"""Two-sided physical attachment inference for the offline skeleton.

Each PCB has one vector to its bone's proximal joint. All incident joint
accelerations use that same vector and fixed anatomical geometry. World yaw
and torso mounting pitch/roll are estimated with those vectors.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
from forensic_reconstruct import EDGES, SHORT_NAMES, rot_y_mat

NAMES = (
    "HIP",
    "WAIST",
    "CHEST",
    "LEFT_THIGH",
    "RIGHT_THIGH",
    "LEFT_SHIN",
    "RIGHT_SHIN",
    "LEFT_UPPER_ARM",
    "RIGHT_UPPER_ARM",
)
BIN_SECONDS = 10.0
PCB_SIGMA_M = 0.025  # Local lever uncertainty at half observation credit.
PCB_WALK_M_PER_SQRT_S = 0.0012
LOSS_SCALE = 0.20**2 * 0.25
Y_AXIS = np.array([0.0, 1.0, 0.0])
X_CROSS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
Z_CROSS = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


ANNOTATION_DIR = Path(__file__).resolve().parents[1] / "etalon" / "per_recording"


@lru_cache(maxsize=32)
def _recording_sha256(path, size, mtime_ns):
    """Memoize the content check only for annotated files with unchanged stats."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _annotation_matches(path, events):
    checks = {row.get("recording_sha256") for row in events}
    if not checks or checks == {None}:
        return None
    if len(checks) != 1 or None in checks:
        raise ValueError("Attachment observations contain inconsistent recording fingerprints")
    if not path.is_file():
        return False
    stat = path.stat()
    return _recording_sha256(path.resolve(), stat.st_size, stat.st_mtime_ns) in checks


def trusted_attachment_events(path):
    """Return repository-verified handling observations for this exact recording."""
    path = Path(path)
    manifest = ANNOTATION_DIR / (path.stem + "_attachment_events.json")
    if not manifest.is_file():
        return []
    events = json.loads(manifest.read_text(encoding="utf-8-sig"))
    matches = _annotation_matches(path, events)
    if matches is None:
        raise ValueError(f"Trusted attachment manifest needs a recording SHA-256: {manifest}")
    return normalize_attachment_events(events) if matches else []


def resolve_attachment_events(path, events=None):
    """Omission discovers verified intervals, an explicitly empty list selects the blind run."""
    if events is None:
        return trusted_attachment_events(path)
    if _annotation_matches(Path(path), events) is False:
        raise ValueError("Supplied attachment observations belong to another recording")
    return normalize_attachment_events(events)


def normalize_attachment_events(events):
    """External handling observations supply only identity and an interval."""
    aliases = {name: k for k, name in enumerate(NAMES)}
    aliases.update({name: k for k, name in enumerate(SHORT_NAMES)})
    answer = []
    for event in events or ():
        key = str(event["tracker"]).strip().upper().replace(" ", "_")
        if key not in aliases:
            raise ValueError(f"Unknown attachment tracker {key}")
        lo, hi = float(event["start_s"]), float(event["end_s"])
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo < hi):
            raise ValueError(f"Invalid handling interval {lo}, {hi}")
        answer.append(dict(start_s=lo, end_s=hi, tracker=NAMES[aliases[key]]))
    return sorted(answer, key=lambda e: (e["start_s"], e["end_s"], e["tracker"]))


def _anatomy(bo):
    """Fixed FK joint stations in each proximal bone frame."""
    hip, waist, chest = [bo[k + "Length"] for k in ("hip", "waist", "chest")]
    upper, lower, arm = [bo[k + "Length"] for k in ("upperLeg", "lowerLeg", "upperArm")]
    uch = bo["upperChestLength"]
    shoulder = uch - bo["shouldersDistance"]
    wh, ws = bo["hipsWidth"] / 2, bo["shouldersWidth"] / 2
    zero = [0.0, 0.0, 0.0]
    anchors = np.array(
        [
            [zero, [0, -waist, 0]],
            [zero, [0, -chest, 0]],
            [[-wh, -hip, 0], zero],
            [[wh, -hip, 0], zero],
            [[0, -upper, 0], zero],
            [[0, -upper, 0], zero],
            [[-ws, shoulder, 0], zero],
            [[ws, shoulder, 0], zero],
            [[0, waist, 0], [0, -chest, 0]],
            [[0, uch, 0], zero],
        ]
    )
    # Neutral board -> proximal joint. Chest origin is between the upper chest
    # and chest bones. Others are at their bone midpoint.
    nominal = np.zeros((9, 3))
    nominal[:, 1] = np.array([hip, waist, 0.0, upper, upper, lower, lower, arm, arm]) * 0.5
    return anchors, nominal


def _tilt(a, b):
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]])
    rz = np.array([[cb, -sb, 0.0], [sb, cb, 0.0], [0.0, 0.0, 1.0]])
    S = rx @ rz
    return S, X_CROSS @ S, rx @ Z_CROSS @ rz


def _field_layout(present):
    layout = {}
    d = 0
    for k in np.flatnonzero(present):
        width = 6 if k < 3 else 4
        layout[int(k)] = np.arange(d, d + width)
        d += width
    return layout, d


def _collect(sess, spans, yaw, mount_angle, events, frame_weights=None, M_mount=None):
    """Downsample already anti-aliased native derivatives within each span."""
    out = []
    t = sess["t"]
    # Preserve independent clocks across filter boundaries. Never difference a
    # software transform or bridge a packet gap to manufacture an acceleration.
    for sp in spans:
        a, b = sp["s0"], sp["s1"]
        stride = max(1, int(round(sess["fs_hz"] / 25.0)))
        idx = np.arange(a, b, stride)
        local = idx - a
        prep = sp["prep"]
        R = rot_y_mat(np.radians(yaw[idx]))
        mount = sess["L_mount"][idx]
        K = R @ prep["k_f"][local] @ mount.transpose(0, 1, 3, 2)
        acc = (R @ prep["a_f"][local, :, :, None])[..., 0]
        L = (mount @ M_mount[idx]) if M_mount is not None else (mount @ rot_y_mat(-mount_angle[idx]))
        fresh = sess["fresh_raw"][idx].copy() & ~sess["bad_global"][idx, None]
        for event in events:
            k = NAMES.index(event["tracker"])
            fresh[(t[idx] >= event["start_s"]) & (t[idx] <= event["end_s"]), k] = False
        # Integrate actual represented time, including the truncated final bin.
        dt = np.add.reduceat(sess["dt"][a:b], local)
        if frame_weights is not None:
            fw = np.clip(frame_weights[idx], 0.0, 1.0)
            out.append((idx, K, acc, L, fresh, dt, prep["ah_f"][local], fw))
        else:
            out.append((idx, K, acc, L, fresh, dt, prep["ah_f"][local]))
    return tuple(np.concatenate(cols) for cols in zip(*out))


def _up_angles(up):
    """Coordinates of an up direction in the fixed PCB chart."""
    return np.stack(
        (np.arctan2(up[..., 2], up[..., 1]), np.arcsin(np.clip(-up[..., 0], -1.0, 1.0))), axis=-1
    )


def _up_basis(mounts):
    """Pick a fixed reference for the entire geometry epoch. A longitudinal
    change of chart avoids a gimbal singularity on an unusual remount."""
    base = mounts[0]
    directions = mounts[:, :, 1] @ base
    if np.max(np.abs(directions[:, 0])) < 0.85:
        return base
    charts = rot_y_mat(np.arange(8) * np.pi / 8)
    scores = [np.max(np.abs((directions @ chart)[:, 0])) for chart in charts]
    return base @ charts[int(np.argmin(scores))]


def _split_mount(base, mount):
    """Exactly factor L = A Rx(pitch) Rz(roll) Y. Only Y carries axial gauge."""
    relative = base.T @ mount
    ab = _up_angles(relative[..., 1])
    S = _native_tilt(ab)
    Y = S.swapaxes(-1, -2) @ relative
    return ab, Y


def _endpoint(state, k, D, K, acc, L, layout):
    """World joint acceleration and exact local Jacobian."""
    cols = layout[k]
    v = state[cols[:3]]
    H = rot_y_mat(state[cols[3]])
    if k < 3:
        S, da, db = _tilt(*state[cols[4:]])
        bone = D @ S.T
    else:
        bone = D
    pcb = v + np.einsum("...ij,...j->...i", L, bone)
    joint = (acc + (K @ pcb[..., None])[..., 0]) @ H.T
    J = np.empty((len(joint), 3, len(cols)))
    J[:, :, :3] = H @ K
    J[:, :, 3] = np.cross(Y_AXIS, joint)
    if k < 3:
        JB = J[:, :, :3] @ L
        J[:, :, 4] = np.einsum("...ij,...j->...i", JB, D @ da.T)
        J[:, :, 5] = np.einsum("...ij,...j->...i", JB, D @ db.T)
    return joint, J


def _data_blocks(samples, times, tk, anchors, layout, mode6, include_arm_edges=True):
    if len(samples) == 8:
        idx, K, acc, L, fresh, dt, ah, fw = samples
    else:
        idx, K, acc, L, fresh, dt, ah = samples
        fw = None
    dividers = 0.5 * (tk[:-1] + tk[1:])
    node = np.searchsorted(dividers, times[idx])
    blocks = [[] for _ in tk]
    # Different recorded local calibrations can encode the same physical up
    # with different residual pitch/roll. Keep the two fitted angles in one
    # PCB basis and transport each observation's remaining axial convention.
    charts = {k: _up_basis(L[:, k]) for k in layout if k < 3 and len(idx)}
    axial = {k: _split_mount(A, L[:, k])[1] for k, A in charts.items()}

    def point(k, D, ix):
        if k in charts:
            return (k, axial[k][ix] @ D, K[ix, k], acc[ix, k], charts[k])
        return (k, D, K[ix, k], acc[ix, k], L[ix, k])

    edge_defs = [
        (e, p, c)
        for e, p, c, _ in EDGES
        if (e != 8 if not mode6 else e not in (0, 1)) and (include_arm_edges or e not in (6, 7))
    ]
    edge_defs.append((9, 2, -1))
    by_node = np.searchsorted(node, np.arange(len(tk) + 1))
    for j, (lo, hi) in enumerate(zip(by_node, by_node[1:])):
        for e, p, c in edge_defs:
            if p not in layout or (c >= 0 and c not in layout):
                continue
            valid = fresh[lo:hi, p].copy()
            if c >= 0:
                valid &= fresh[lo:hi, c]
            ix = np.flatnonzero(valid) + lo
            if len(ix) == 0:
                continue
            yp = acc[ix, p]
            yc = acc[ix, c] if c >= 0 else ah[ix]
            scale = 0.25 + 0.25 * np.linalg.norm(yc - yp, axis=1)
            # Arm-shoulder and optical-neck accelerations also include
            # scapular and cervical articulation. Temper their information.
            edge_fw = fw[ix, p] * (fw[ix, c] if c >= 0 else 1.0) if fw is not None else 1.0
            weight = dt[ix] * edge_fw / LOSS_SCALE * (0.5 if e in (6, 7, 9) else 1.0)
            left = point(p, anchors[e, 0], ix)
            right = point(c, anchors[e, 1], ix) if c >= 0 else None
            cols = np.r_[layout[p], layout[c]] if right else layout[p]
            blocks[j].append((left, right, yc, cols, scale**2, weight))
    return blocks


def _linearize(x, blocks, layout, normal=True):
    n, d = x.shape
    G = np.zeros((n, d, d))
    g = np.zeros((n, d))
    cost = 0.0
    for j, parts in enumerate(blocks):
        for left, right, target, cols, scale2, weight in parts:
            jp, J = _endpoint(x[j], *left, layout)
            if right:
                jc, Jc = _endpoint(x[j], *right, layout)
                J = np.concatenate([J, -Jc], axis=2)
            else:
                jc = target
            residual = jp - jc
            sq = np.sum(residual**2, axis=1)
            cost += 0.5 * np.sum(weight * scale2 * np.arctan(sq / scale2))
            if normal:
                w = weight / (1 + (sq / scale2) ** 2)
                A = J.reshape(-1, len(cols))
                W = np.repeat(w, 3)
                G[j][np.ix_(cols, cols)] += A.T @ (W[:, None] * A)
                g[j, cols] += A.T @ (W * residual.reshape(-1))
    return float(cost), G, g


def _time_prior(x, center, prior, link):
    err = x - center
    diff = np.diff(x, axis=0)
    cost = 0.5 * (np.sum(prior * err**2) + np.sum(link * diff**2))
    grad = prior * err
    grad[:-1] -= link * diff
    grad[1:] += link * diff
    diagonal = prior.copy()
    diagonal[:-1] += link
    diagonal[1:] += link
    return cost, grad, diagonal


def _block_solve(H, lin, link, covariance=False):
    """Eliminate successive knot blocks, optionally recover exact marginals."""
    A = H.copy()
    rhs = lin.copy()
    inv = np.empty_like(A)
    for i in range(len(A)):
        if i:
            lam = link[i - 1]
            A[i] -= lam[:, None] * inv[i - 1] * lam[None, :]
            rhs[i] += lam * (inv[i - 1] @ rhs[i - 1])
        inv[i] = np.linalg.inv(0.5 * (A[i] + A[i].T))
    x = np.empty_like(rhs)
    cov = inv.copy() if covariance else None
    for i in reversed(range(len(A))):
        x[i] = inv[i] @ rhs[i]
        if i + 1 < len(A):
            gain = inv[i] * link[i][None, :]
            x[i] += gain @ x[i + 1]
            if covariance:
                cov[i] += gain @ cov[i + 1] @ gain.T
    return x, cov


def _fit(initial, blocks, layout, center, prior, link):
    x = initial.copy()
    history = []
    d = x.shape[1]
    inds = np.arange(d)
    reason = "iteration_limit"
    for _ in range(24):
        cost, G, g = _linearize(x, blocks, layout)
        pc, pg, pd = _time_prior(x, center, prior, link)
        cost += pc
        if not history:
            history.append(cost)
        H = G.copy()
        H[:, inds, inds] += pd + 1.0e-6
        step, _ = _block_solve(H, -g - pg, link)
        alpha = 1.0
        while alpha >= 1.0 / 128:
            trial = x + alpha * step
            data_cost, _, _ = _linearize(trial, blocks, layout, normal=False)
            new = data_cost + _time_prior(trial, center, prior, link)[0]
            if new <= cost:
                break
            alpha *= 0.5
        if alpha < 1.0 / 128:
            reason = "line_search_stationary"
            break
        x = trial
        history.append(new)
        if abs(cost - new) <= 1.0e-5 * max(1.0, cost) and np.max(np.abs(alpha * step)) < 0.001:
            reason = "objective_and_step"
            break
    _, G, g = _linearize(x, blocks, layout)
    _, _, pd = _time_prior(x, center, prior, link)
    H = G.copy()
    H[:, inds, inds] += pd + 1.0e-6
    _, cov = _block_solve(H, np.zeros_like(x), link, True)
    return x, G, g, cov, dict(objective=history, iterations=len(history) - 1, stop=reason)


def _blind_changes(x, G, g, tk, layout):
    """Compare step vs linear drift on disjoint time folds using marginalized
    sensor displacements. Other trackers, heading and torso tilt are nuisance
    coordinates. Candidate timestamps describe brackets, not measured instants.
    """
    out = []
    d = x.shape[1]
    # Weak nuisance regularization stabilizes singular excitation directions.
    regular = np.eye(d) * 1.0e-3
    for k, cols in layout.items():
        v = cols[:3]
        oth = np.setdiff1d(np.arange(d), v)
        Gvv = G[:, v[:, None], v]
        Gvo = G[:, v[:, None], oth]
        Goo = G[:, oth[:, None], oth] + regular[np.ix_(oth, oth)]
        marginal = Gvv - Gvo @ np.linalg.solve(Goo, Gvo.transpose(0, 2, 1))
        grad = g[:, v] - (Gvo @ np.linalg.solve(Goo, g[:, oth, None]))[..., 0]
        rhs = (marginal @ x[:, v, None])[..., 0] - grad
        candidates = []
        for i in range(4, len(tk) - 3):
            ii = np.arange(i - 4, i + 4)
            t0 = 0.5 * (tk[i - 1] + tk[i])
            rel = tk[ii] - t0
            if np.max(abs(rel)) > 55:
                continue
            estimates = []
            gains = []
            gains_const = []
            for fold in (0, 1):
                train = np.arange(8) % 2 == fold
                test = ~train
                costs = []
                for basis in (rel / max(abs(rel)), np.where(rel < 0, -1.0, 1.0)):
                    X = np.array([np.hstack((np.eye(3), b * np.eye(3))) for b in basis])
                    Xt = X[train]
                    A = np.einsum("mij,mik,mkl->jl", Xt, marginal[ii[train]], Xt)
                    b = np.einsum("mij,mi->j", Xt, rhs[ii[train]])
                    ridge = 1.0 / 0.15**2
                    sol = np.linalg.solve(A + ridge * np.eye(6), b + ridge * np.r_[x[i, v], np.zeros(3)])
                    pred = X[test] @ sol
                    costs.append(
                        np.einsum("mi,mij,mj->", pred, marginal[ii[test]], pred)
                        - 2 * np.sum(rhs[ii[test]] * pred)
                    )
                # Also compare step against the constant (no-shift) null hypothesis so
                # linear-ramp boundary extrapolation on quiet/excited transitions cannot
                # trigger false splits when a constant strap fits equally well or better.
                Ac = np.sum(marginal[ii[train]], axis=0)
                bc = np.sum(rhs[ii[train]], axis=0)
                ridge = 1.0 / 0.15**2
                sol_c = np.linalg.solve(Ac + ridge * np.eye(3), bc + ridge * x[i, v])
                pred_c = np.broadcast_to(sol_c, (int(np.sum(test)), 3))
                cost_const = (
                    np.einsum("mi,mij,mj->", pred_c, marginal[ii[test]], pred_c)
                    - 2 * np.sum(rhs[ii[test]] * pred_c)
                )
                estimates.append(2 * sol[3:])
                gains.append(costs[0] - costs[1])
                gains_const.append(cost_const - costs[1])
            norms = np.linalg.norm(estimates, axis=1)
            min_gain = min(min(gains), min(gains_const))
            if min_gain > 9 and min(norms) > 0.044 and np.dot(*estimates) > 0.80 * np.prod(norms):
                candidates.append((min_gain, i))
        keep = []
        for score, i in sorted(candidates, reverse=True):
            if all(abs(tk[i] - tk[j]) >= 40 for j in keep):
                keep.append(i)
                out.append(
                    dict(tracker=NAMES[k], start_s=float(tk[i - 1]), end_s=float(tk[i]), score=float(score))
                )
    return sorted(out, key=lambda a: a["start_s"])


def _native_tilt(ab):
    """Vectorized Rx(pitch) Rz(roll) in the calibrated bone gauge."""
    x, z = ab[..., 0], ab[..., 1]
    cx, sx, cz, sz = np.cos(x), np.sin(x), np.cos(z), np.sin(z)
    S = np.empty(ab.shape[:-1] + (3, 3))
    S[..., 0, 0] = cz
    S[..., 0, 1] = -sz
    S[..., 0, 2] = 0.0
    S[..., 1, 0] = cx * sz
    S[..., 1, 1] = cx * cz
    S[..., 1, 2] = -sx
    S[..., 2, 0] = sx * sz
    S[..., 2, 1] = sx * cz
    S[..., 2, 2] = cx
    return S


def _loosen(link, tk, events, layout, loosen_tilt=True):
    """A handling bracket says *when* continuity may weaken, never its sign."""
    for ev in events:
        k = NAMES.index(ev["tracker"])
        if k not in layout:
            continue
        overlap = (tk[:-1] < ev["end_s"]) & (tk[1:] > ev["start_s"])
        if not np.any(overlap):
            continue
        cols = layout[k]
        # Share a finite slip variance across the bracket, including one whose
        # motion is hidden. Heading is a room quantity distinct from remount.
        ids = np.flatnonzero(overlap)
        tilt_add = [math.radians(18) ** 2] * 2 if (k < 3 and loosen_tilt) else ([0.0, 0.0] if k < 3 else [])
        add = np.array([0.12**2] * 3 + [0.0] + tilt_add)
        inter = np.minimum(tk[ids + 1], ev["end_s"]) - np.maximum(tk[ids], ev["start_s"])
        sl = np.ix_(ids, cols)
        link[sl] = 1.0 / (1.0 / link[sl] + inter[:, None] / inter.sum() * add)


def _loosen_heading_breaks(link, tk, sess, layout):
    """Loosen room heading continuity ONLY for a specific tracker that actually disconnected/rebooted."""
    if len(tk) < 2:
        return
    phys_breaks = sess.get("phys_imu_breaks_by_k")
    if isinstance(phys_breaks, dict):
        for k, cols in layout.items():
            for t_cut in phys_breaks.get(k, ()):
                ids = np.flatnonzero((tk[:-1] <= t_cut) & (tk[1:] >= t_cut))
                if len(ids) > 0:
                    j = int(ids[0])
                    link[j, cols[3]] = 1.0 / (1.0 / link[j, cols[3]] + math.radians(45.0) ** 2)
        return
    if len(sess.get("rc_segments", ())) < 2:
        return
    t = sess["t"]
    n = len(t)
    r_raw = sess.get("r_raw")
    raw = sess.get("raw") or {}
    imu_conn = raw.get("imu_connected")
    if r_raw is None or imu_conn is None:
        return
    imu_conn_b = np.asarray(imu_conn, dtype=bool)
    for sp in sess["rc_segments"][1:]:
        s0 = int(sp["s0"])
        if s0 <= 0 or s0 >= n:
            continue
        b_pre = s0 - 1
        lo_search = int(np.searchsorted(t, float(t[b_pre]) - 2.0, side="left"))
        hi_search = int(np.searchsorted(t, float(t[s0]) + 2.0, side="right"))
        t_cut = float(t[s0])
        ids = np.flatnonzero((tk[:-1] <= t_cut) & (tk[1:] >= t_cut))
        if len(ids) == 0:
            continue
        j = int(ids[0])
        for k, cols in layout.items():
            pre_ok = np.flatnonzero(imu_conn_b[lo_search:b_pre + 1, k])
            post_ok = np.flatnonzero(imu_conn_b[s0:hi_search, k])
            broken = False
            if len(pre_ok) == 0 or len(post_ok) == 0:
                broken = True
            else:
                i_pre = lo_search + int(pre_ok[-1])
                i_post = s0 + int(post_ok[0])
                dt_b = max(0.005, float(t[i_post] - t[i_pre]))
                if dt_b > 1.0 and not bool(np.all(imu_conn_b[i_pre:i_post + 1, k])):
                    broken = True
                else:
                    tr = float(np.trace(r_raw[i_pre, k].T @ r_raw[i_post, k]))
                    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
                    if ang_deg > max(15.0, 1200.0 * dt_b):
                        broken = True
            if broken:
                link[j, cols[3]] = 1.0 / (1.0 / link[j, cols[3]] + math.radians(45.0) ** 2)


def _knots(sess, a, b, events):
    t = sess["t"]
    lo, hi = t[a], t[b - 1]
    n = max(1, int(np.ceil((hi - lo) / BIN_SECONDS)))
    bounds = np.linspace(lo, hi, n + 1)
    centers = (bounds[1:] + bounds[:-1]) * 0.5
    extras = [v for ev in events for v in (ev["start_s"], ev["end_s"]) if lo <= v <= hi]
    if extras:
        centers = centers[np.array([min(abs(v - p) for p in extras) > 0.1 for v in centers])]
    return np.unique(np.r_[centers, extras])


def _fit_arm_pcb_lever(initial, arm_blocks, center, prior, link):
    """Fit 3-DOF arm PCB-to-proximal vector v(t) with arm yaw strictly fixed (extra_world == 0)."""
    x = initial.copy()
    n = len(x)
    inds = np.arange(3)
    history = []

    def _lin(state, normal=True):
        G = np.zeros((n, 3, 3))
        g = np.zeros((n, 3))
        cost = 0.0
        for j, item in enumerate(arm_blocks):
            if item is None:
                continue
            Kk, acck, target, scale2, weight = item
            pred = acck + (Kk @ state[j, :, None])[..., 0]
            residual = pred - target
            sq = np.sum(residual**2, axis=1)
            cost += 0.5 * np.sum(weight * scale2 * np.arctan(sq / scale2))
            if normal:
                w = weight / (1.0 + (sq / scale2) ** 2)
                A = Kk.reshape(-1, 3)
                W = np.repeat(w, 3)
                G[j] += A.T @ (W[:, None] * A)
                g[j] += A.T @ (W * residual.reshape(-1))
        return float(cost), G, g

    for _ in range(16):
        cost, G, g = _lin(x, normal=True)
        pc, pg, pd = _time_prior(x, center, prior, link)
        cost += pc
        if not history:
            history.append(cost)
        H = G.copy()
        H[:, inds, inds] += pd + 1.0e-6
        step, _ = _block_solve(H, -g - pg, link)
        alpha = 1.0
        while alpha >= 1.0 / 128:
            trial = x + alpha * step
            dc, _, _ = _lin(trial, normal=False)
            new = dc + _time_prior(trial, center, prior, link)[0]
            if new <= cost:
                break
            alpha *= 0.5
        if alpha < 1.0 / 128:
            break
        x = trial
        history.append(new)
        if abs(cost - new) <= 1.0e-5 * max(1.0, cost) and np.max(np.abs(alpha * step)) < 0.001:
            break
    _, G, _ = _lin(x, normal=True)
    _, _, pd = _time_prior(x, center, prior, link)
    H = G.copy()
    H[:, inds, inds] += pd + 1.0e-6
    _, cov = _block_solve(H, np.zeros_like(x), link, True)
    return x, G, cov


def _bridge_quiet_hip(t, tk, zero_support, pcb, local_sigma, sigma, events, breaks):
    """Interpolate unsupported HIP lever knots, leaving the heading fit intact.

    The two endpoints must agree within one observability length. Over the
    entire interval even the free random walk must stay within that scale.
    A bridge is an inference, never an observation of strap movement.
    """
    weak = np.max(local_sigma, axis=1) > PCB_SIGMA_M
    filled = np.zeros(len(tk), dtype=bool)
    cuts = np.flatnonzero(np.diff(np.r_[False, weak, False])).reshape((-1, 2))
    for a, b in cuts:
        if a == 0 or b >= len(tk):
            continue
        left, right = tk[a - 1], tk[b]
        duration = right - left
        if (duration <= 0 or PCB_WALK_M_PER_SQRT_S * np.sqrt(duration) > PCB_SIGMA_M
                or np.linalg.norm(pcb[b] - pcb[a - 1]) > PCB_SIGMA_M):
            continue
        if any(ev["tracker"] == "HIP" and ev["start_s"] <= right and
               ev["end_s"] >= left for ev in events):
            continue
        if any(left <= when <= right for when in breaks):
            continue
        # Use the same midpoint cells as the fit. Only fresh literal zeros
        # count, weighted by elapsed time so a high-rate burst cannot dominate.
        lo, hi = (left + tk[a]) / 2, (tk[b - 1] + right) / 2
        i, j = np.searchsorted(t, (lo, hi))
        dt = np.diff(np.r_[lo, t[i:j], hi])
        if i == 0 or np.sum(dt * zero_support[i - 1:j]) <= (hi - lo) / 2:
            continue
        u = ((tk[a:b] - left) / duration)[:, None]
        pcb[a:b] = (1 - u) * pcb[a - 1] + u * pcb[b]
        # Bound endpoint uncertainty with fully correlated errors, plus
        # conditional random-walk variance between the two endpoints.
        endpoint = (1 - u) * sigma[a - 1] + u * sigma[b]
        variance = PCB_WALK_M_PER_SQRT_S**2 * duration * u * (1 - u)
        sigma[a:b] = np.sqrt(endpoint**2 + variance)
        filled[a:b] = True
    return filled


def recover_attachments(
    sess,
    spans,
    yaw_deg,
    sigma_deg,
    m_apply,
    aligned,
    aw,
    u,
    u_ch,
    obs_strap,
    attachment_events,
    detect_changes=True,
    frame_weights=None,
    pcb_to_prox=None,
    fit_torso_tilt=False,
    M_mount=None,
    deferred_hip_levers=None,
):
    """Fit latent board positions, heading refinements, and local torso tilt.
    Updates native arrays used by downstream FK and acceleration passes.

    Body slots (0..6) are solved jointly without rigid CH->UA shoulder-accel
    edges so scapular bias (-16..+22 deg) never pulls body OR arm yaw. Arm
    slots (7..8) then solve only their 3-DOF PCB lever against the refined
    CHEST shoulder acceleration with arm extra_world locked strictly to 0.0.
    """
    t = sess["t"]
    events = normalize_attachment_events(attachment_events)
    for ev in events:
        if ev["end_s"] > t[-1] or not sess["slot_present"][NAMES.index(ev["tracker"])]:
            raise ValueError(f"Attachment handling observation outside available samples: {ev}")
    body_present = sess["slot_present"].copy()
    body_present[7:9] = False
    layout, d = _field_layout(body_present)
    arm_slots = [k for k in (7, 8) if sess["slot_present"][k]]
    anchors, nominal = _anatomy(sess["bo"])
    final_local = (
        (sess["L_mount"] @ M_mount) if M_mount is not None else (sess["L_mount"] @ rot_y_mat(-m_apply))
    )
    if pcb_to_prox is not None:
        pcb_to_prox[:] = np.nan
    diagnostics = dict(
        model="shared_pcb_joint_acceleration",
        provided_events=events,
        inferred_events=[],
        epochs=[],
        bone_offsets_source=sess["proportions_source"],
    )
    if not layout and not arm_slots:
        return diagnostics, final_local
    samples = _collect(sess, spans, yaw_deg, m_apply, events, frame_weights=frame_weights, M_mount=M_mount)
    # Software resets (including proportion/mounting/full/yaw) do not physically
    # move straps or change the single fixed offline skeleton; keep one continuous
    # physical trajectory over [0, len(t)).
    limits = [0, len(t)]
    for start, end in zip(limits, limits[1:]):
        if start >= end:
            continue
        tk = _knots(sess, start, end, events)
        n = len(tk)
        picks = np.clip(np.searchsorted(t, tk), start, end - 1)
        sa, sb = np.searchsorted(samples[0], [start, end])
        epoch_samples = tuple(v[sa:sb] for v in samples)
        ids = np.arange(start, end)
        state_diag = {}
        first_fit = dict(objective=[], iterations=0, stop="empty")
        final_fit = first_fit
        hip_fit = None
        path = np.zeros((len(ids), d))
        charts = {k: _up_basis(epoch_samples[3][:, k]) for k in layout if k < 3 and len(epoch_samples[0])}

        # ------------------------------------------------------------------
        # Step A: Body slots (0..6) joint solve (excludes rigid CH->UA edges)
        # ------------------------------------------------------------------
        x = np.zeros((n, d))
        if layout:
            blocks = _data_blocks(epoch_samples, t, tk, anchors, layout, sess["mode_6t"], include_arm_edges=False)
            center = np.zeros((n, d))
            prior = np.zeros((n, d))
            walk = np.zeros(d)
            for k, cols in layout.items():
                base = (
                    (sess["L_mount"][picks, k] @ M_mount[picks, k])
                    if M_mount is not None
                    else (sess["L_mount"][picks, k] @ rot_y_mat(-m_apply[picks, k]))
                )
                center[:, cols[:3]] = base @ nominal[k]
                ii, kk, _, _, fresh, dt = epoch_samples[:6]
                fw_ep = epoch_samples[7][:, k] if len(epoch_samples) == 8 else 1.0
                bins = np.searchsorted(0.5 * (tk[:-1] + tk[1:]), t[ii])
                excite = dt * fw_ep * fresh[:, k] * np.linalg.norm(kk[:, k], axis=(1, 2)) ** 2
                weight = np.bincount(bins, weights=excite, minlength=n)
                weight = weight / weight.sum() if weight.sum() > 0 else np.full(n, 1.0 / n)
                prior[:, cols[:3]] = weight[:, None] / 0.08**2
                heading_sd = np.radians(np.clip(sigma_deg[picks, k], 5.0, 120.0))
                prior[:, cols[3]] = 1.0 / heading_sd**2
                walk[cols[:3]] = PCB_WALK_M_PER_SQRT_S
                walk[cols[3]] = np.radians(0.30)
                if k < 3:
                    native_up, _ = _split_mount(charts[k], base)
                    native_up[:, 0] = np.unwrap(native_up[:, 0])
                    center[:, cols[4:]] = native_up
                    if fit_torso_tilt:
                        prior[:, cols[4:]] = 1.0 / np.radians(10.0) ** 2 * 0.25
                        walk[cols[4:]] = np.radians(0.11)
                        for sp in sess["rc_segments"]:
                            if sp["is_explicit_mount"] and start <= sp["s0"] < end:
                                j = int(np.argmin(abs(tk - t[sp["s0"]])))
                                observed, _ = _split_mount(charts[k], final_local[sp["s0"], k])
                                observed[0] += (
                                    2 * np.pi * np.round((center[j, cols[4]] - observed[0]) / (2 * np.pi))
                                )
                                old = prior[j, cols[4:]]
                                extra = 1.0 / np.radians(2.0) ** 2
                                center[j, cols[4:]] = (old * center[j, cols[4:]] + extra * observed) / (old + extra)
                                prior[j, cols[4:]] = old + extra
                    else:
                        # Straight-stick joint acceleration without gravity systematically
                        # absorbs real human spine curvature into fake torso pitch/roll
                        # (+17..+22 deg Hip pitch, +55 deg Hip roll). Lock torso up to
                        # gravity-calibrated L_mount unless explicitly enabled.
                        prior[:, cols[4:]] = 1.0e12
                        walk[cols[4:]] = 1.0e-6
            link = 1.0 / (np.maximum(0.001, np.diff(tk))[:, None] * walk[None, :] ** 2)
            _loosen(link, tk, events, layout, loosen_tilt=fit_torso_tilt)
            _loosen_heading_breaks(link, tk, sess, layout)
            x, G, g, cov, first_fit = _fit(center, blocks, layout, center, prior, link)
            inferred = _blind_changes(x, G, g, tk, layout) if detect_changes else []
            inferred = [
                ev
                for ev in inferred
                if not any(
                    ob["tracker"] == ev["tracker"]
                    and ob["end_s"] + BIN_SECONDS >= ev["start_s"]
                    and ob["start_s"] - BIN_SECONDS <= ev["end_s"]
                    for ob in events
                )
            ]
            diagnostics["inferred_events"].extend(inferred)
            final_fit = first_fit
            if inferred:
                _loosen(link, tk, inferred, layout, loosen_tilt=fit_torso_tilt)
                x, G, g, cov, final_fit = _fit(x, blocks, layout, center, prior, link)
            path = np.column_stack([np.interp(t[ids], tk, x[:, j]) for j in range(d)])
            weak = np.ones(d)
            for k_w, cols in layout.items():
                weak[cols[3]] = 1.0 / np.radians(90.0) ** 2
                if k_w < 3:
                    weak[cols[4:]] = (1.0 / np.radians(90.0) ** 2) if fit_torso_tilt else 1.0e12
            local_cov = np.linalg.inv(G + np.diag(weak))
            weak_h = 1.0 / np.radians(90.0) ** 2
            for k, cols in layout.items():
                s = np.sqrt(np.maximum(0.0, np.diagonal(cov[:, cols[:, None], cols], axis1=1, axis2=2)))
                ls = np.sqrt(np.maximum(0.0, np.diagonal(local_cov[:, cols[:, None], cols], axis1=1, axis2=2)))
                quality = 1.0 / (1.0 + (np.max(ls[:, :3], axis=1) / PCB_SIGMA_M) ** 2)
                rho = cov[:, cols[:3, None], cols[3:]] / (
                    np.maximum(s[:, :3, None], 1e-10) * np.maximum(s[:, None, 3:], 1e-10)
                )
                correlation = np.max(np.abs(rho), axis=(1, 2)).tolist()
                # The final pass can report an inferred board position. Keep
                # its original fit for the pose solver and residuals below.
                if k == 0 and deferred_hip_levers is not None:
                    pcb = x[:, cols[:3]]
                    zeros = np.all(sess["raw"]["imu_lin_acc"][:, 0] == 0, axis=1)
                    breaks = list((sess.get("phys_imu_breaks_by_k") or {}).get(0, []))
                    breaks.extend(t[1:][np.diff(t) > 0.15])  # Same gap as session discontinuity.
                    bridged = _bridge_quiet_hip(
                        t, tk, zeros & sess["fresh_raw"][:, 0], pcb, ls[:, :3],
                        s[:, :3], events + inferred, breaks,
                    )
                    if np.any(bridged):
                        hip_fit = path[:, cols[:3]]
                        diagnostics["hip_lever_fit_pcb_to_proximal_m"] = x[:, cols[:3]].tolist()
                        diagnostics["hip_lever_pose_and_residual_source"] = "unbridged_fit"
                        x[:, cols[:3]] = pcb
                        for j in cols[:3]:
                            path[:, j] = np.interp(t[ids], tk, x[:, j])
                        quality[bridged] = 0.0
                        for j in np.flatnonzero(bridged):
                            correlation[j] = None  # The original fit no longer applies here.
                        diagnostics["hip_lever_bridge_knot_s"] = tk[bridged].tolist()
                if pcb_to_prox is not None:
                    pcb_to_prox[ids, k] = path[:, cols[:3]]
                extra_world = path[:, cols[3]]
                H = rot_y_mat(extra_world)
                aligned[ids, k] = H @ aligned[ids, k]
                aw[ids, k] = (H @ aw[ids, k, :, None])[..., 0]
                yaw_deg[ids, k] = (yaw_deg[ids, k] + np.degrees(extra_world) + 180.0) % 360.0 - 180.0
                # Honestly update body yaw uncertainty via conservative Covariance
                # Intersection between Stage 2 and Stage 5's LOCAL marginalized
                # data precision so distant active epochs never collapse dead zones.
                var_loc_h = np.maximum(1.0e-12, local_cov[:, cols[3], cols[3]])
                info_data_k = np.maximum(0.0, 1.0 / var_loc_h - weak_h)
                info_loc_frame = np.interp(t[ids], tk, info_data_k)
                info_p5_frame = np.interp(t[ids], tk, prior[:, cols[3]])
                sig_s2_rad = np.radians(np.clip(sigma_deg[ids, k], 0.5, 180.0))
                info_s2_frame = 1.0 / (sig_s2_rad ** 2)
                w_s5 = info_loc_frame / (info_loc_frame + info_p5_frame + 1.0e-12)
                info_new = (1.0 - w_s5) * info_s2_frame + w_s5 * info_loc_frame
                sigma_deg[ids, k] = np.clip(
                    np.degrees(1.0 / np.sqrt(np.maximum(info_new, 1.0e-12))), 0.5, 180.0
                )
                local_trim = np.empty((n, 0))
                if k < 3:
                    if fit_torso_tilt:
                        base = final_local[ids, k]
                        native_up, Y = _split_mount(charts[k], base)
                        fitted = charts[k] @ _native_tilt(path[:, cols[4:]]) @ Y
                        local_delta = base.transpose(0, 2, 1) @ fitted
                        aligned[ids, k] = aligned[ids, k] @ local_delta
                        final_local[ids, k] = fitted
                        local_trim = _up_angles(local_delta[picks - start, :, 1])
                    else:
                        local_trim = np.zeros((n, 2), dtype=np.float64)
                obs_strap[ids, k] = (
                    np.interp(t[ids], tk, quality) * sess["fresh_raw"][ids, k] * (~sess["bad_global"][ids])
                )
                state_diag[NAMES[k]] = dict(
                    pcb_to_proximal_m=x[:, cols[:3]].tolist(),
                    room_yaw_refinement_deg=np.degrees(x[:, cols[3]]).tolist(),
                    mount_pitch_roll_deg=np.degrees(local_trim).tolist(),
                    pcb_up_basis=charts[k].tolist() if k < 3 else None,
                    pcb_up_angles_deg=np.degrees(x[:, cols[4:]]).tolist(),
                    pcb_up_direction=final_local[picks, k, :, 1].tolist() if k < 3 else None,
                    sigma_pcb_m=s[:, :3].tolist(),
                    data_only_sigma_pcb_m=ls[:, :3].tolist(),
                    sigma_angle_deg=np.degrees(s[:, 3:]).tolist(),
                    data_only_sigma_angle_deg=np.degrees(ls[:, 3:]).tolist(),
                    max_abs_position_angle_correlation=correlation,
                )

        # ------------------------------------------------------------------
        # Step B: Arm slots (7..8) 3-DOF PCB lever only (extra_world == 0.0)
        # ------------------------------------------------------------------
        arm_paths = {}
        if arm_slots and len(epoch_samples[0]):
            ii_e, K_e, acc_e, L_e, fresh_e, dt_e = epoch_samples[:6]
            fw_e = epoch_samples[7] if len(epoch_samples) == 8 else None
            dividers = 0.5 * (tk[:-1] + tk[1:])
            node_e = np.searchsorted(dividers, t[ii_e])
            by_node = np.searchsorted(node_e, np.arange(n + 1))
            ch_axial = _split_mount(charts[2], L_e[:, 2])[1] if 2 in charts else None
            for k_arm in arm_slots:
                e_arm = 6 if k_arm == 7 else 7
                base_a = (
                    (sess["L_mount"][picks, k_arm] @ M_mount[picks, k_arm])
                    if M_mount is not None
                    else (sess["L_mount"][picks, k_arm] @ rot_y_mat(-m_apply[picks, k_arm]))
                )
                center_a = base_a @ nominal[k_arm]
                fw_a = fw_e[:, k_arm] if fw_e is not None else 1.0
                excite_a = dt_e * fw_a * fresh_e[:, k_arm] * np.linalg.norm(K_e[:, k_arm], axis=(1, 2)) ** 2
                w_a = np.bincount(node_e, weights=excite_a, minlength=n)
                w_a = w_a / w_a.sum() if w_a.sum() > 0 else np.full(n, 1.0 / n)
                prior_a = np.repeat(w_a[:, None] / 0.08**2, 3, axis=1)
                link_a = np.zeros((max(0, n - 1), 3), dtype=np.float64)
                if n > 1:
                    link_a = np.repeat(
                        1.0 / (np.maximum(0.001, np.diff(tk))[:, None] * (0.0012**2)), 3, axis=1
                    )
                    for ev in events:
                        if NAMES.index(ev["tracker"]) != k_arm:
                            continue
                        overlap = (tk[:-1] < ev["end_s"]) & (tk[1:] > ev["start_s"])
                        if np.any(overlap):
                            ov_ids = np.flatnonzero(overlap)
                            inter = np.minimum(tk[ov_ids + 1], ev["end_s"]) - np.maximum(tk[ov_ids], ev["start_s"])
                            link_a[ov_ids] = 1.0 / (1.0 / link_a[ov_ids] + (inter[:, None] / inter.sum()) * (0.12**2))

                arm_blocks = [None] * n
                if 2 in layout:
                    for j, (lo, hi) in enumerate(zip(by_node, by_node[1:])):
                        valid = fresh_e[lo:hi, 2] & fresh_e[lo:hi, k_arm]
                        ix = np.flatnonzero(valid) + lo
                        if len(ix) == 0:
                            continue
                        if ch_axial is not None:
                            left_ch = (2, ch_axial[ix] @ anchors[e_arm, 0], K_e[ix, 2], acc_e[ix, 2], charts[2])
                        else:
                            left_ch = (2, anchors[e_arm, 0], K_e[ix, 2], acc_e[ix, 2], L_e[ix, 2])
                        target_sh, _ = _endpoint(x[j], *left_ch, layout)
                        yp = target_sh
                        yc = acc_e[ix, k_arm]
                        scale = 0.25 + 0.25 * np.linalg.norm(yc - yp, axis=1)
                        edge_fw = fw_e[ix, 2] * fw_e[ix, k_arm] if fw_e is not None else 1.0
                        weight = dt_e[ix] * edge_fw / LOSS_SCALE * 0.5
                        arm_blocks[j] = (K_e[ix, k_arm], yc, target_sh, scale**2, weight)

                x_a, G_a, cov_a = _fit_arm_pcb_lever(center_a, arm_blocks, center_a, prior_a, link_a)
                path_a = np.column_stack([np.interp(t[ids], tk, x_a[:, j]) for j in range(3)])
                arm_paths[k_arm] = path_a
                if pcb_to_prox is not None:
                    pcb_to_prox[ids, k_arm] = path_a
                local_cov_a = np.linalg.inv(G_a + np.eye(3)[None, :, :])
                s_a = np.sqrt(np.maximum(0.0, np.diagonal(cov_a, axis1=1, axis2=2)))
                ls_a = np.sqrt(np.maximum(0.0, np.diagonal(local_cov_a, axis1=1, axis2=2)))
                quality_a = 1.0 / (1.0 + (np.max(ls_a, axis=1) / 0.025) ** 2)
                obs_strap[ids, k_arm] = (
                    np.interp(t[ids], tk, quality_a) * sess["fresh_raw"][ids, k_arm] * (~sess["bad_global"][ids])
                )
                state_diag[NAMES[k_arm]] = dict(
                    pcb_to_proximal_m=x_a.tolist(),
                    room_yaw_refinement_deg=[0.0] * n,
                    mount_pitch_roll_deg=[[] for _ in range(n)],
                    pcb_up_basis=None,
                    pcb_up_angles_deg=[[] for _ in range(n)],
                    pcb_up_direction=None,
                    sigma_pcb_m=s_a.tolist(),
                    data_only_sigma_pcb_m=ls_a.tolist(),
                    sigma_angle_deg=sigma_deg[picks, k_arm : k_arm + 1].tolist(),
                    data_only_sigma_angle_deg=[[90.0]] * n,
                    max_abs_position_angle_correlation=[0.0] * n,
                )

        # Reconstruct every joint lever from one physical board point. The
        # optical neck anchor uses the same chest point as the waist/shoulders.
        L = final_local[ids]
        for e, p, c, _ in EDGES:
            for endpoint, k in enumerate((p, c)):
                virtual_waist = k == 1 and k not in layout and 0 in layout
                kk = 0 if virtual_waist else k
                if kk in layout:
                    v = path[:, layout[kk][:3]]
                elif kk in arm_paths:
                    v = arm_paths[kk]
                else:
                    continue
                D = anchors[e, endpoint].copy()
                if virtual_waist:
                    D[1] += sess["bo"]["waistLength"]
                target = u[start:end, e, endpoint * 3 : endpoint * 3 + 3]
                to_bone = L[:, kk].transpose(0, 2, 1)
                if kk == 0 and hip_fit is not None:
                    # Store a view into this HIP endpoint only. The other end
                    # can still be updated independently by the knee fit.
                    inferred = (to_bone @ v[..., None])[..., 0] + D
                    deferred_hip_levers.append((target, inferred))
                    v = hip_fit
                target[:] = (to_bone @ v[..., None])[..., 0] + D
        if 2 in layout:
            u_ch[ids] = u[ids, 1, 3:]
            u_ch[ids, 1] += sess["bo"]["upperChestLength"] + sess["bo"]["chestLength"]
        diagnostics["epochs"].append(
            dict(
                start_s=float(t[start]),
                end_s=float(t[end - 1]),
                times_s=tk.tolist(),
                initial_fit=first_fit,
                final_fit=final_fit,
                trackers=state_diag,
            )
        )
    return diagnostics, final_local
