"""Full 3D SO(3) offline leg mounting solver over time for ref_v5.

Solves continuous right-side 3D mounting corrections M_leg(t, k) in SO(3) for
k in {3: L_TH, 4: R_TH, 5: L_SH, 6: R_SH} on smooth ~10 s knots using coupled
per-leg Gauss-Newton / Cauchy-IRLS on so(3):

  Obs A1: 3D relative angular-velocity knee hinge axial twist (u_th.z, u_sh.z),
          sign-disambiguated by -sign(dphi/dt) (immune to 100+ deg strap spins
          and Seel scalar variance-asymmetry EIV bias).
  Obs A2: Differential knee-hinge roll (u_th.y - u_sh.y), canceling biological
          coupled tibial internal/external rotation (screw-home dgamma/dphi).
  Obs B:  3D flexion-plane bone-shaft consistency (R_rel_c[0, 1], R_rel_c[1, 0])
          on upright mid-flexion [18, 52] deg, turning the old q_ab cot(phi)
          roll-error killer into a direct screw-home-immune observable of both
          relative roll and axial twist.
  Obs C:  Soft calm upright standing gravity gauge anchor (tighter on vertical
          shins, anatomically tolerant on thighs for natural ~2 deg Q-angle),
          strictly gated by dynamic hinge observability so zero-flexion legs
          NEVER bend under single-bone gravity alone (Signal B2 NO-GO).

The time path advances only on paired flexion or a corroborated, tracker-local
reattachment. Ordinary increments hold both pitch gauges and common roll.
A handling label alone quarantines data and grants no change. Physical spin
detection uses repeated flexions plus the board's own raw movement.

The observation chart retains the unconstrained knot smoother for the
shared heading, lever and confidence fits. Its interpolation describes a
provisional coordinate system only. The physical result is solved afresh
from the aligned boards, never using a provisional mount as an observation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from offline_attachment import NAMES as ATT_NAMES
from offline_attachment import normalize_attachment_events
from offline_knee_attachment import infer_knee_twists

LEG_PAIRS = ((3, 5), (4, 6))
KNOT_BIN_S = 10.0
TAU_EFF_S = 0.20

# Per-effective-observation (0.20 s) residual noise scales (radians),
# calibrated to measured chunk-to-chunk walking dispersion (~0.7 deg per 6 s)
SIGMA_TW_RAD = np.radians(7.5)
SIGMA_DROLL_RAD = np.radians(12.0)
SIGMA_PLANE_TH_RAD = np.radians(6.5)
SIGMA_PLANE_SH_RAD = np.radians(8.0)

CAUCHY_TW_RAD = np.radians(12.0)
CAUCHY_DROLL_RAD = np.radians(12.0)
CAUCHY_PLANE_RAD = np.radians(12.0)

# Anatomical standing gravity gauge prior (total epoch precision, scaled by obs_dyn).
# Balanced against the identity prior so casual A-frame standing (+/-2.5 deg) never
# bends clean calibrated legs, while real 5-10 deg mounting tilt confirmed by dynamic
# knee kinematics resolves cleanly onto the tilted bone.
SIGMA_GRAV_ROLL_SH_RAD = np.radians(4.5)
SIGMA_GRAV_PITCH_SH_RAD = np.radians(4.0)
SIGMA_GRAV_ROLL_TH_RAD = np.radians(6.0)
SIGMA_GRAV_PITCH_TH_RAD = np.radians(4.5)

# Weak identity prior (total epoch precision; tightened automatically when obs_dyn -> 0)
SIGMA_ID_TW_RAD = np.radians(45.0)
SIGMA_ID_ROLL_TH_RAD = np.radians(10.0)
SIGMA_ID_ROLL_SH_RAD = np.radians(4.5)
SIGMA_ID_PITCH_RAD = np.radians(5.5)

# Temporal random walk per sqrt(s) between knots
Q_WALK_TW_RAD = np.radians(0.14)
Q_WALK_PR_RAD = np.radians(0.08)

# Loosened transition step sigma across physical strap-spin / handling windows
STEP_LOOSE_TW_RAD = np.radians(120.0)
STEP_LOOSE_PR_RAD = np.radians(22.0)


def _smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def _so3_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues exp([w]_x) for (..., 3) rotation vectors."""
    w = np.asarray(w, dtype=np.float64)
    shape = w.shape[:-1]
    wf = w.reshape(-1, 3)
    th2 = np.sum(wf * wf, axis=1)
    th = np.sqrt(th2)
    small = th < 1e-6
    A = np.where(small, 1.0 - th2 / 6.0 + th2 * th2 / 120.0, np.sin(th) / np.where(small, 1.0, th))
    B = np.where(
        small,
        0.5 - th2 / 24.0 + th2 * th2 / 720.0,
        (1.0 - np.cos(th)) / np.where(small, 1.0, th2),
    )
    wx, wy, wz = wf[:, 0], wf[:, 1], wf[:, 2]
    R = np.empty((len(wf), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - B * (wy * wy + wz * wz)
    R[:, 0, 1] = -A * wz + B * wx * wy
    R[:, 0, 2] = A * wy + B * wx * wz
    R[:, 1, 0] = A * wz + B * wx * wy
    R[:, 1, 1] = 1.0 - B * (wx * wx + wz * wz)
    R[:, 1, 2] = -A * wx + B * wy * wz
    R[:, 2, 0] = -A * wy + B * wx * wz
    R[:, 2, 1] = A * wx + B * wy * wz
    R[:, 2, 2] = 1.0 - B * (wx * wx + wy * wy)
    return R.reshape(shape + (3, 3))


def _so3_log(R: np.ndarray) -> np.ndarray:
    """Float64 atan2 SO(3) log map for (..., 3, 3) rotation matrices, exact near 0 and pi."""
    R = np.asarray(R, dtype=np.float64)
    shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    wx = Rf[:, 2, 1] - Rf[:, 1, 2]
    wy = Rf[:, 0, 2] - Rf[:, 2, 0]
    wz = Rf[:, 1, 0] - Rf[:, 0, 1]
    skew = np.stack([wx, wy, wz], axis=-1)
    wn = np.sqrt(wx * wx + wy * wy + wz * wz)
    tr = Rf[:, 0, 0] + Rf[:, 1, 1] + Rf[:, 2, 2]
    ang = np.arctan2(0.5 * wn, 0.5 * (tr - 1.0))
    small = ang < 1e-4
    near_pi = ang > (np.pi - 1e-2)
    s = np.where(small, 0.5 + (ang * ang) / 12.0, ang / np.where(small | near_pi, 1.0, np.maximum(wn, 1e-12)))
    out = skew * s[:, None]
    if np.any(near_pi):
        for i in np.flatnonzero(near_pi):
            M = Rf[i]
            vals, vecs = np.linalg.eigh(0.5 * (M + M.T))
            ax = vecs[:, int(np.argmax(vals))]
            if float(np.dot(ax, skew[i])) < 0.0:
                ax = -ax
            out[i] = ax * ang[i]
    return out.reshape(shape + (3,))


def _rot_y(ang: np.ndarray) -> np.ndarray:
    c = np.cos(ang)
    s = np.sin(ang)
    R = np.zeros(ang.shape + (3, 3), dtype=np.float64)
    R[..., 0, 0] = c
    R[..., 0, 2] = s
    R[..., 1, 1] = 1.0
    R[..., 2, 0] = -s
    R[..., 2, 2] = c
    return R


def _project_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    det = np.linalg.det(R)
    neg = det < 0.0
    if np.any(neg):
        U[neg, :, -1] *= -1.0
        R[neg] = U[neg] @ Vt[neg]
    return R


def _slerp_knots_to_times(tk: np.ndarray, Mk: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Piecewise geodesic SLERP of SO(3) knots (K, 3, 3) onto native timestamps."""
    K = len(tk)
    if K == 1:
        return np.broadcast_to(Mk[0], (len(t_query), 3, 3)).copy()
    idx = np.clip(np.searchsorted(tk, t_query, side="right") - 1, 0, K - 2)
    t0 = tk[idx]
    t1 = tk[idx + 1]
    alpha = np.clip((t_query - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
    M0 = Mk[idx]
    M1 = Mk[idx + 1]
    dR = np.einsum("nji,njk->nik", M0, M1)
    w = _so3_log(dR)
    return np.einsum("nij,njk->nik", M0, _so3_exp(w * alpha[:, None]))


def _sample_native(t, idx, path, active):
    """Only interpolate between adjacent supported 50 Hz states."""
    left = np.searchsorted(idx, np.arange(len(t)), side="right") - 1
    full = path[left]
    inside = (np.arange(len(t)) != idx[left]) & np.r_[active, False][left]
    if np.any(inside):
        k = left[inside]
        fraction = (t[inside] - t[idx[k]]) / (t[idx[k + 1]] - t[idx[k]])
        d = _so3_log(path[k].transpose(0, 2, 1) @ path[k + 1])
        full[inside] = path[k] @ _so3_exp(d * fraction[:, None])
    return full


def _solve_block_tridiag_6(diag: np.ndarray, off: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve symmetric positive-definite block-tridiagonal system with 6x6 blocks.

    diag: (K, 6, 6), off: (K-1, 6, 6) [upper off-diag block A_{j, j+1}], rhs: (K, 6).
    Returns zeros cleanly if inputs are non-finite or singular.
    """
    if not (np.all(np.isfinite(diag)) and np.all(np.isfinite(off)) and np.all(np.isfinite(rhs))):
        return np.zeros_like(rhs)
    K = diag.shape[0]
    try:
        if K == 1:
            x0 = np.linalg.solve(diag[0], rhs[0])[None, :]
            return x0 if np.all(np.isfinite(x0)) else np.zeros_like(rhs)
        D = diag.copy()
        b = rhs.copy()
        U_off = np.empty_like(off)
        y_fwd = np.empty_like(b)
        for j in range(K - 1):
            # Single 6x6 solve per knot for both off[j] and b[j]
            Z = np.linalg.solve(D[j], np.column_stack((off[j], b[j])))
            X = Z[:, :6]
            y = Z[:, 6]
            U_off[j] = X
            y_fwd[j] = y
            D[j + 1] = D[j + 1] - off[j].T @ X
            D[j + 1] = 0.5 * (D[j + 1] + D[j + 1].T)
            b[j + 1] = b[j + 1] - off[j].T @ y
        x = np.empty_like(b)
        x[K - 1] = np.linalg.solve(D[K - 1], b[K - 1])
        for j in range(K - 2, -1, -1):
            x[j] = y_fwd[j] - U_off[j] @ x[j + 1]
        return x if np.all(np.isfinite(x)) else np.zeros_like(rhs)
    except np.linalg.LinAlgError:
        return np.zeros_like(rhs)


def _extract_bone_y_twist_deg(M: np.ndarray) -> np.ndarray:
    """Extract signed bone-Y axial twist in degrees matching m_ref_deg convention.

    m_ref_deg convention in offline_pose_reconstructor:
      M = Ry(-rad(m_ref_deg))  =>  m_ref_deg = -atan2(M[0, 2], M[0, 0]) in YXZ twist.
    Using exact YXZ Euler decomposition of M: M = Ry(tw) Rx(p) Rz(r) => m_ref = -tw.
    """
    eul = Rotation.from_matrix(M).as_euler("YXZ", degrees=True)
    tw_deg = -eul[:, 0]
    return (tw_deg + 180.0) % 360.0 - 180.0


def _world_ang_vel_50hz(R: np.ndarray, t: np.ndarray, fin: np.ndarray | None = None) -> np.ndarray:
    """Central-difference world angular velocity on ~50 Hz SO(3) sequence, gap- and NaN-safe."""
    N = len(t)
    w = np.zeros((N, 3), dtype=np.float64)
    if N < 3:
        return w
    dt_f = t[1:] - t[:-1]
    valid_step = np.isfinite(dt_f) & (dt_f > 1e-4) & (dt_f < 0.15)
    if fin is not None:
        valid_step &= fin[1:] & fin[:-1]
    dR = np.einsum("nij,nkj->nik", R[1:], R[:-1])
    w_step = np.zeros((N - 1, 3), dtype=np.float64)
    if np.any(valid_step):
        w_step[valid_step] = _so3_log(dR[valid_step]) / dt_f[valid_step, None]
    # Zero-lag symmetric 2-step average of adjacent step velocities
    w[1:-1] = 0.5 * (w_step[:-1] + w_step[1:])
    # On gap boundaries, avoid averaging across invalid steps
    bad_left = ~valid_step[:-1]
    bad_right = ~valid_step[1:]
    w[1:-1] = np.where((bad_left & ~bad_right)[:, None], w_step[1:], w[1:-1])
    w[1:-1] = np.where((bad_right & ~bad_left)[:, None], w_step[:-1], w[1:-1])
    w[1:-1] = np.where((bad_left & bad_right)[:, None], 0.0, w[1:-1])
    w[0] = w_step[0] if valid_step[0] else 0.0
    w[-1] = w_step[-1] if valid_step[-1] else 0.0
    return w


def _build_knots(t0: float, t1: float, transitions: list[tuple[float, float]]) -> np.ndarray:
    """Build ~10 s knots plus crisp boundary knots around physical spin/handling transitions."""
    span = max(0.0, t1 - t0)
    if span <= 1e-6:
        return np.array([t0], dtype=np.float64)
    n_seg = max(1, int(round(span / KNOT_BIN_S)))
    pts = list(np.linspace(t0, t1, n_seg + 1))
    for a, b in transitions:
        ca = float(np.clip(a, t0, t1))
        cb = float(np.clip(b, t0, t1))
        pts.append(ca)
        pts.append(cb)
    pts.sort()
    # Merge knots closer than 0.25 s while preserving exact endpoints
    merged = [pts[0]]
    for x in pts[1:]:
        if x - merged[-1] >= 0.25:
            merged.append(x)
    if abs(merged[-1] - t1) > 1e-6:
        if t1 - merged[-1] < 0.25 and len(merged) > 1:
            merged[-1] = t1
        else:
            merged.append(t1)
    return np.asarray(merged, dtype=np.float64)


def _sanitize_rot_seq(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replace any non-finite 3x3 frames with I and return (R_clean, fin_mask)."""
    fin = np.all(np.isfinite(R), axis=(-2, -1))
    if np.all(fin):
        return R, fin
    R_clean = R.copy()
    R_clean[~fin] = np.eye(3, dtype=np.float64)
    return R_clean, fin


def _right_jacobian(d):
    """Body-frame derivative of Exp(d), including rotations across physical spins."""
    x, y, z = d.T
    zero = np.zeros_like(x)
    S = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=1).reshape(-1, 3, 3)
    a = np.linalg.norm(d, axis=1)[:, None, None]
    b = np.maximum(a, 1.e-4)
    c = np.where(a < 1.e-4, 1/6 - a*a/120, (b - np.sin(b)) / b**3)
    return np.eye(3) - 0.5 * np.sinc(a / (2*np.pi))**2 * S + c * (S @ S)


def _transverse_arc(t, raw, mate):
    """Test a fixed tracker-local axis plus common limb motion.

    The norm of the residual angular velocity after the best fixed-axis
    fit is bounded by the mate's full angular speed under this hypothesis.
    Compare L2 norms, with actual time weights. Multiplying the excess by
    sqrt(duration) gives an angular scale in radians. This can rule out
    a clean shaft turn, but cannot distinguish tilt from articulation.
    """
    dt = np.diff(t)
    if len(dt) < 2:
        return 0.0

    def rates(r):
        dr = r[:-1].transpose(0, 2, 1) @ r[1:]
        return _so3_log(dr) / np.sqrt(dt[:, None])

    singular = np.linalg.svd(rates(raw), compute_uv=False)
    excess = np.linalg.norm(singular[1:]) - np.linalg.norm(rates(mate))
    if excess <= 0.0:
        return 0.0

    # High-frequency vibration can have large angular speed while the
    # orientation stays on a single arc. Require a coherent change of
    # direction along the arc itself. Fit the transverse log components
    # against principal travel f in [0,1]. For a + b f + c f^2, c is the
    # change in slope between f=1/4 and f=3/4, in radians per full turn.
    # A pure turn about ANY fixed axis has exactly zero curvature.
    logs = _so3_log(raw[0].T @ raw)
    weights = np.sqrt(np.r_[dt[0], dt[:-1] + dt[1:], dt[-1]] * 0.5)
    centered = logs - np.average(logs, axis=0, weights=weights**2)
    _, _, axes = np.linalg.svd(weights[:, None] * centered, full_matrices=False)
    travel = centered @ axes[0]
    if np.ptp(travel) == 0:
        return 0.0
    f = (travel - np.min(travel)) / np.ptp(travel)
    design = np.column_stack((np.ones_like(f), f, f**2))
    transverse = centered @ axes[1:].T
    fit, _, rank, _ = np.linalg.lstsq(weights[:, None] * design, weights[:, None] * transverse, rcond=None)
    if rank < 3:
        return 0.0
    return min(np.linalg.norm(fit[2]), excess * np.sqrt(t[-1] - t[0]))


def _observed_duration(dt, exposure):
    """Elapsed walk variance, limited by observation time on each flank.

    Trusted flexion directly supports its own duration. Between bouts,
    give full elapsed variance only once each flank has an effective
    independent observation. Use the product of those exposure fractions
    so an isolated sample at either end cannot unlock a whole knot.
    This scales the prior only. The path never advances in a gap.
    """
    direct = np.minimum(exposure, dt)
    mass = direct / TAU_EFF_S
    before = np.minimum(1.0, np.r_[0.0, np.cumsum(mass[:-1])])
    after = np.minimum(1.0, np.r_[np.cumsum(mass[:0:-1])[::-1], 0.0])
    return np.sum(direct + (dt - direct) * before * after)


def _process(t, tk, w, interval_ok, spins):
    """Return a path parameter and a right-tangent basis for each knot span.

    Only velocity rows A1/A2 identify Y_th, Y_sh and differential Z together.
    Use the intersection of valid flexion stencils at both endpoints. Plane
    and stance may inform a fitted level, never the permission to move it.
    """
    speed = np.minimum(w[:-1], w[1:])
    walk = interval_ok & (speed > 1e-4)
    measure = np.where(walk, speed * TAU_EFF_S, 0.0)
    spin = np.zeros((len(walk), 2), dtype=bool)
    windows = []
    for side, (events, angle) in enumerate(spins):
        for a, b, transverse in events or ():
            i, j = np.searchsorted(t, a), np.searchsorted(t, b, side="right") - 1
            if j <= i:
                continue
            # The corroborated raw arc localizes a transition. The flexion
            # estimate initializes it. Fit its amplitude once from the rows.
            arc = np.interp(np.linspace(a, b, j - i + 1), t, angle)
            travel = np.abs(np.diff(arc))
            if np.sum(travel) > 0.0:
                windows.append((i, j, side, arc[-1] - arc[0], transverse, travel))
                measure[i:j] = travel
                spin[i:j, side] = travel > 0

    # Group strictly overlapping spin windows into disjoint merged clusters so
    # earlier endpoints are never truncated from `picks` and flanking walk
    # counts look outside the full combined handling interval.
    clusters = []
    for row in sorted(windows, key=lambda r: (r[0], r[1], r[2])):
        i, j = row[0], row[1]
        if clusters and i < clusters[-1][1]:
            ci, cj, evs = clusters[-1]
            clusters[-1] = (ci, max(cj, j), evs + [row])
        else:
            clusters.append((i, j, [row]))

    picks = np.unique(np.clip(np.searchsorted(t, tk), 0, len(t) - 1))
    for ci, cj, _ in clusters:
        picks = np.r_[picks[(picks < ci) | (picks > cj)], ci, cj]
    picks = np.unique(picks)
    K = len(picks)
    overlap = any(len(evs) > 1 for _, _, evs in clusters)
    m = 4 if overlap else 3
    fraction = np.zeros((len(t), 2)) if overlap else np.zeros(len(t))
    # Unit-normal variables per transition (3 normally; 4 when thigh and shin
    # spin windows overlap on the same leg so each side owns independent
    # columns), including exact zero columns. No variance floor and no solve
    # against singular precision.
    basis = np.zeros((K, 6, m))
    warm = np.zeros((K, 6))
    for k, (i, j) in enumerate(zip(picks, picks[1:])):
        q = np.cumsum(measure[i:j])
        if q[-1] == 0:
            continue
        if overlap:
            if np.any(walk[i:j]):
                fraction[i + 1:j, :] = (q[:-1] / q[-1])[:, None]
        else:
            fraction[i + 1:j] = q[:-1] / q[-1]
        if np.any(walk[i:j]):
            duration = _observed_duration(np.diff(t[i:j + 1]), measure[i:j])
            basis[k, (1, 4), (0, 1)] = np.sqrt(duration) * Q_WALK_TW_RAD
            basis[k, (2, 5), 2] = np.sqrt(duration / 2) * Q_WALK_PR_RAD * np.array([1., -1.])

    bounds = sorted({0, len(t)}.union(*(c[:2] for c in clusters)))
    for ci, cj, evs in clusters:
        k = np.searchsorted(picks, ci)
        # A known moved board with a retained mate makes the observed
        # differential attributable to that board. Require independent
        # active walks on both sides before releasing this second axis.
        left = bounds[bounds.index(ci) - 1] if ci else 0
        right = bounds[bounds.index(cj) + 1]
        n0 = np.sum(w[left:ci])
        n1 = np.sum(w[cj:right])
        if min(n0, n1) > 2.0:
            # Do not switch gauges on quantization noise. Compare the
            # transverse angular scale with the nominal uncertainty in a
            # change of two measured plane directions, using the existing
            # per-board errors and independent flexion counts. This is a
            # resolution check only. No extra row enters the objective.
            variance = (SIGMA_PLANE_TH_RAD**2 + SIGMA_PLANE_SH_RAD**2) * (1.0 / n0 + 1.0 / n1)
        else:
            variance = np.inf
        if len(evs) == 1:
            i, j, side, angle, transverse, travel = evs[0]
            if overlap:
                q = np.cumsum(travel)
                if q[-1] > 0.0:
                    fraction[i + 1:j, side] = q[:-1] / q[-1]
            y = 1 + 3 * side
            basis[k, y, 0] = STEP_LOOSE_TW_RAD
            warm[k, y] = angle
            if transverse**2 > variance:
                basis[k, y + 1, 1] = STEP_LOOSE_PR_RAD
        else:
            # Overlapping cluster: thigh (side=0) uses cols (0, 1); shin
            # (side=1) uses cols (2, 3). Odd roll cols never collide with the
            # walk differential-Z col (2). Each side keeps its own arc phase.
            for side in (0, 1):
                side_evs = [ev for ev in evs if ev[2] == side]
                if not side_evs:
                    continue
                tw_col = 2 * side
                pr_col = tw_col + 1
                y = 1 + 3 * side
                side_measure = np.zeros(cj - ci, dtype=np.float64)
                total_angle = 0.0
                max_transverse = 0.0
                for i, j, _s, angle, transverse, travel in side_evs:
                    side_measure[i - ci:j - ci] = travel
                    total_angle += angle
                    if abs(transverse) > abs(max_transverse):
                        max_transverse = transverse
                q = np.cumsum(side_measure)
                if q[-1] > 0.0:
                    fraction[ci + 1:cj, side] = q[:-1] / q[-1]
                basis[k, y, tw_col] = STEP_LOOSE_TW_RAD
                warm[k, y] = total_angle
                if max_transverse**2 > variance:
                    basis[k, y + 1, pr_col] = STEP_LOOSE_PR_RAD
    return picks, fraction, basis, warm, walk, spin


def _path(start, picks, f, u, basis):
    """Physical trajectory and derivatives wrt (knot, step).

    Ordinary path M Exp(f u) has right derivative [Exp(f u)^T, f Jr(f u) B].
    This also covers a pure physical shaft spin, for which M e_y is fixed.

    On corroborated multi-axis reattachment, the moved tracker can also
    resolve the pair's differential tilt. The hinge still cannot measure
    flexion zero. Keep the existing YXZ pitch gauge through the remount:
    Ry(f a) M Rz(f b) preserves M[1,2] exactly. Carrying two local YZ logs
    instead can generate a lasting pitch error after a turn and return.
    Derivatives of a and b are the transformed vertical and local Z.
    """
    N = len(f)
    m = basis.shape[2]
    T = np.zeros((N, 6, 6 + m))
    F = np.zeros((len(u), 6, 6 + m))
    samples = np.searchsorted(picks, np.arange(N), side="right") - 1
    mounts = []
    for side, (initial, s) in enumerate(zip(start, (slice(0, 3), slice(3, 6)))):
        f_s = f if f.ndim == 1 else f[:, side]
        d = u[:, s]
        ends = _so3_exp(d)
        M = np.empty_like(ends)
        M[0] = initial
        pr_cols = basis[:, s.start + 2, 1::2]
        turn = np.any(pr_cols != 0, axis=1)
        ends[turn] = _so3_exp(d[turn] * [0, 0, 1])
        for k in range(len(M) - 1):
            M[k + 1] = M[k] @ ends[k] if np.any(d[k]) else M[k]
            if turn[k]:
                M[k + 1] = _rot_y(d[k, 1]) @ M[k + 1]
        phase = f_s[:, None] * d[samples]
        P = _so3_exp(phase)
        turning = turn[samples]
        P[turning] = _so3_exp(phase[turning] * [0, 0, 1])
        path = M[samples] @ P
        path[turning] = _rot_y(phase[turning, 1]) @ path[turning]
        path[f_s == 0] = M[samples[f_s == 0]]
        path[f_s == 1] = M[samples[f_s == 1] + 1]
        mounts.append(path)
        T[:, s, s] = P.transpose(0, 2, 1)
        T[:, s, 6:] = f_s[:, None, None] * (_right_jacobian(phase) @ basis[samples, s])
        F[:, s, s] = ends.transpose(0, 2, 1)
        F[:, s, 6:] = _right_jacobian(d) @ basis[:, s]
        for k in np.flatnonzero(turn):
            pr_col = 1 + 2 * int(np.flatnonzero(pr_cols[k])[0])
            tw_col = pr_col - 1
            sel = turning & (samples == k)
            T[sel, s, 6:] = 0.0
            T[sel, s, 6 + tw_col] = f_s[sel, None] * STEP_LOOSE_TW_RAD * path[sel, 1]
            T[sel, s.start + 2, 6 + pr_col] = f_s[sel] * STEP_LOOSE_PR_RAD
            F[k, s, 6:] = 0.0
            F[k, s, 6 + tw_col] = STEP_LOOSE_TW_RAD * M[k + 1, 1]
            F[k, s.start + 2, 6 + pr_col] = STEP_LOOSE_PR_RAD

    return mounts, T, F


def _split_opening_gauge(F):
    """Separate the three unmeasured opening axes from the hinge fit.

    Local hinge Jacobians suppress pitch and common roll. Transport by
    later Y/Z increments mixes those directions back into Y and Z. Keep
    the three gauge coefficients as constants in the reduced chain, and
    transport their derivatives separately. Only stance and the alignment
    prior can observe them. The physical path and control derivatives are
    unchanged, including across verified reattachments.
    """
    axes = np.eye(6)
    differential = (axes[2] - axes[5]) / np.sqrt(2.0)
    common = (axes[2] + axes[5]) / np.sqrt(2.0)
    support = np.column_stack((axes[1], axes[4], differential))
    gauge = np.empty((len(F), 6, 3))
    gauge[0] = np.column_stack((axes[0], axes[3], common))
    for k in range(1, len(F)):
        gauge[k] = F[k - 1, :, :6] @ gauge[k - 1]

    # Augmented state (supported trajectory, constant opening gauge).
    m = F.shape[2] - 6
    aug = np.zeros((len(F), 9, 9 + m))
    aug[:, :6, :6] = F[:, :, :6]
    aug[:, :6, 9:] = F[:, :, 6:]
    aug[:, 6:, 6:9] = np.eye(3)
    opening = np.vstack((support @ support.T, gauge[0].T))
    return gauge, aug, opening


def _chain_step(H, g, F, controls, opening=None):
    """Eliminate each whitened step exactly, then recover in forward order.

    At each knot x_next = F_x x + F_u du in right-local coordinates.
    Future cost pulls back as F.T @ H_next @ F. The control prior has
    identity Hessian even with zero physical rank. The opening map puts
    the first state into the six physical coordinates before solving.
    """
    K, n, _ = F.shape
    m = controls.shape[1]
    H[:, n:, n:] += np.eye(m)
    g[:, n:] -= controls
    gains = np.empty((K, m, n + 1))
    for k in range(K - 1, -1, -1):
        gains[k] = np.linalg.solve(H[k, n:, n:], np.column_stack((H[k, n:, :n], g[k, n:])))
        cross = H[k, :n, n:] @ gains[k]
        D = H[k, :n, :n] - cross[:, :n]
        D = (D + D.T) * 0.5
        b = g[k, :n] - cross[:, n]
        if k:
            H[k - 1] += F[k - 1].T @ D @ F[k - 1]
            g[k - 1] += F[k - 1].T @ b
    if opening is None:
        opening = np.eye(n)
    x0 = np.linalg.solve(opening.T @ D @ opening, opening.T @ b)
    x = opening @ x0
    step = np.empty_like(controls)
    for k in range(K):
        step[k] = gains[k, :, n] - gains[k, :, :n] @ x
        x = F[k] @ np.r_[x, step[k]]
    return x0, step


def _solve_one_leg_pair(
    t50: np.ndarray,
    dt50: np.ndarray,
    R_hip: np.ndarray,
    R_ch: np.ndarray,
    R_th: np.ndarray,
    R_sh: np.ndarray,
    valid_th: np.ndarray,
    valid_sh: np.ndarray,
    fw_th: np.ndarray,
    fw_sh: np.ndarray,
    transitions_th: list[tuple[float, float]],
    transitions_sh: list[tuple[float, float]],
    init_twist_th_rad: np.ndarray,
    init_twist_sh_rad: np.ndarray,
    exclude_th: np.ndarray,
    exclude_sh: np.ndarray,
    bilateral_stand_gate: np.ndarray | None = None,
    interval_ok: np.ndarray | None = None,
    spin_th: list[tuple[float, float, float]] | None = None,
    spin_sh: list[tuple[float, float, float]] | None = None,
    sensor_chart: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve coupled 6-DOF SO(3) leg mounting (M_th, M_sh) on knots for one leg."""
    N = len(t50)
    all_trans = transitions_th + transitions_sh
    tk = _build_knots(float(t50[0]), float(t50[-1]), all_trans)

    # 0. Sanitize finiteness upfront so 0.0 * NaN can never corrupt weights or Jacobians
    R_hip, fin_hip = _sanitize_rot_seq(R_hip)
    R_ch, fin_ch = _sanitize_rot_seq(R_ch)
    R_th, fin_th = _sanitize_rot_seq(R_th)
    R_sh, fin_sh = _sanitize_rot_seq(R_sh)
    fin_dt = np.isfinite(dt50) & (dt50 > 0.0)
    dt50_clean = np.where(fin_dt, dt50, 0.0)
    fin_fw = np.isfinite(fw_th) & np.isfinite(fw_sh)
    fw_th_clean = np.where(np.isfinite(fw_th), np.clip(fw_th, 0.0, 1.0), 0.0)
    fw_sh_clean = np.where(np.isfinite(fw_sh), np.clip(fw_sh, 0.0, 1.0), 0.0)
    init_twist_th_rad = np.where(np.isfinite(init_twist_th_rad), init_twist_th_rad, 0.0)
    init_twist_sh_rad = np.where(np.isfinite(init_twist_sh_rad), init_twist_sh_rad, 0.0)
    fin_pair = fin_hip & fin_ch & fin_th & fin_sh & fin_dt & fin_fw

    # 1. Precompute SO(3)-invariant / raw kinematic observables at 50 Hz
    w_th_W = _world_ang_vel_50hz(R_th, t50, fin=fin_th)
    w_sh_W = _world_ang_vel_50hz(R_sh, t50, fin=fin_sh)
    w_rel_W = w_sh_W - w_th_W
    spd_rel = np.linalg.norm(w_rel_W, axis=1)
    spd_th = np.linalg.norm(w_th_W, axis=1)
    spd_sh = np.linalg.norm(w_sh_W, axis=1)

    cos_phi = np.clip(np.einsum("ni,ni->n", R_th[:, :, 1], R_sh[:, :, 1]), -1.0, 1.0)
    phi_rad = np.arccos(cos_phi)
    phi_deg = np.degrees(phi_rad)

    # Central-difference dphi/dt (gap-safe)
    dphi_dt = np.zeros(N, dtype=np.float64)
    if N >= 3:
        dt_c = t50[2:] - t50[:-2]
        ok_c = (dt_c > 1e-4) & (dt_c < 0.30) & fin_th[2:] & fin_th[:-2] & fin_sh[2:] & fin_sh[:-2]
        dphi_dt[1:-1] = np.where(ok_c, (phi_rad[2:] - phi_rad[:-2]) / np.where(ok_c, dt_c, 1.0), 0.0)

    # Smooth uprightness & biomechanics sweet-spot masks (NO roll-killing q_twist / q_ab!)
    valid_pair = valid_th & valid_sh & (~exclude_th) & (~exclude_sh) & fin_pair
    w_frame = np.clip(fw_th_clean * fw_sh_clean, 0.0, 1.0)

    q_up_hip = _smoothstep((R_hip[:, 1, 1] - 0.65) / 0.20)
    q_up_ch = _smoothstep((R_ch[:, 1, 1] - 0.65) / 0.20)
    q_up_th = _smoothstep((R_th[:, 1, 1] - 0.45) / 0.25)
    q_up = q_up_hip * q_up_ch * q_up_th

    # Flexion sweet spot: [18, 52] deg tapered smoothly at [14..20] and [50..56] deg
    q_phi_lo = _smoothstep((phi_deg - 14.0) / 6.0)
    q_phi_hi = 1.0 - _smoothstep((phi_deg - 50.0) / 6.0)
    q_phi = q_phi_lo * q_phi_hi

    # SO(3)-invariant relative speed and flexion share.
    q_spd = _smoothstep((np.degrees(spd_rel) - 22.0) / 16.0)
    flex_share = np.abs(dphi_dt) / np.maximum(spd_rel, 1e-6)
    q_share = _smoothstep((flex_share - 0.30) / 0.25)
    q_dphi = _smoothstep((np.degrees(np.abs(dphi_dt)) - 15.0) / 15.0)

    # Effective per-frame weights (in units of independent 0.20 s observations)
    dt_eff = np.clip(dt50_clean, 0.0, 0.10) / TAU_EFF_S
    w_plane = valid_pair.astype(np.float64) * w_frame * q_up * q_phi * dt_eff
    if interval_ok is None:
        interval_ok = valid_pair[:-1] & valid_pair[1:]
    stencil = np.r_[False, interval_ok] & np.r_[interval_ok, False]
    w_vel = w_plane * q_spd * q_share * q_dphi
    if not sensor_chart:
        w_vel *= stencil

    # Signed hinge unit vector (ALWAYS +e_x regardless of 100+ deg mounting spin!)
    sgn_flex = np.where(dphi_dt >= 0.0, -1.0, 1.0)
    u_w_W = (sgn_flex / np.maximum(spd_rel, 1e-8))[:, None] * w_rel_W
    u_w_th = np.einsum("nji,nj->ni", R_th, u_w_W)
    u_w_sh = np.einsum("nji,nj->ni", R_sh, u_w_W)

    # Relative rotation R_rel_0 = R_th^T @ R_sh
    R_rel_0 = np.einsum("nji,njk->nik", R_th, R_sh)

    # Standing gravity mask: prefer bilateral calm upright straight standing (both L & R legs)
    # when all 4 leg slots are present so single-leg contrapposto weight shifts never bias roll.
    if bilateral_stand_gate is not None:
        bi_clean = np.where(np.isfinite(bilateral_stand_gate) & fin_pair, np.clip(bilateral_stand_gate, 0.0, 1.0), 0.0)
        w_stand_raw = bi_clean * np.clip(dt50_clean, 0.0, 0.10)
    else:
        ry_min = np.minimum(np.minimum(R_hip[:, 1, 1], R_ch[:, 1, 1]), np.minimum(R_th[:, 1, 1], R_sh[:, 1, 1]))
        q_st_up = _smoothstep((ry_min - 0.955) / 0.030)
        q_st_w = 1.0 - _smoothstep((np.degrees(np.maximum(spd_th, spd_sh)) - 10.0) / 8.0)
        q_st_phi = 1.0 - _smoothstep((phi_deg - 10.0) / 6.0)
        w_stand_raw = valid_pair.astype(np.float64) * w_frame * q_st_up * q_st_w * q_st_phi * np.clip(dt50_clean, 0.0, 0.10)

    # Bone-local unit gravity vectors g_0 = R^T @ [0, -1, 0] = -R[:, 1, :]
    g0_th = -R_th[:, 1, :]
    g0_sh = -R_sh[:, 1, :]

    # Whole-recording excitation sets the overall prior strength.
    vel_eff_total = float(np.sum(w_vel))       # in 0.20 s units (10.0 = 2.0 s of clean flexing)
    plane_eff_total = float(np.sum(w_plane))
    # Smoothly ramps 0 -> 1 over 0.4..2.0 s of clean active flexion (vel_eff = 2..10)
    obs_dyn = float(_smoothstep((vel_eff_total - 2.0) / 8.0)) * float(_smoothstep((plane_eff_total - 3.0) / 10.0))

    # Normalize standing gravity weights so total epoch standing weight == 1.0 * obs_dyn
    # (anatomical stance bias is systematic, not independent 50 Hz white noise!)
    st_tot_s = float(np.sum(w_stand_raw))
    st_scale = (obs_dyn / st_tot_s) if (st_tot_s > 0.25 and obs_dyn > 1e-4) else 0.0

    if sensor_chart:
        # Keep the observation chart on its original 10 s grid. Its
        # random walk is a regularizer, never a physical measurement.
        picks = np.clip(np.searchsorted(t50, tk), 0, N - 1)
        knot_of_frame = np.searchsorted((tk[:-1] + tk[1:]) * 0.5, t50)
    else:
        picks, f, basis, warm, walk, spin = _process(
            t50, tk, w_vel, interval_ok, ((spin_th, init_twist_th_rad), (spin_sh, init_twist_sh_rad)))
        tk = t50[picks]
        knot_of_frame = np.searchsorted(tk, t50, side="right") - 1
    K = len(tk)
    vel_idx = [np.flatnonzero((knot_of_frame == j) & (w_vel > 1e-4)) for j in range(K)]
    pln_idx = [np.flatnonzero((knot_of_frame == j) & (w_plane > 1e-4)) for j in range(K)]
    st_idx = [np.flatnonzero((knot_of_frame == j) & (w_stand_raw > 1e-4)) for j in range(K)]
    start = [_rot_y(r[:1])[0] for r in (init_twist_th_rad, init_twist_sh_rad)]
    M_th_init = _rot_y(init_twist_th_rad[picks])
    M_sh_init = _rot_y(init_twist_sh_rad[picks])
    controls = np.zeros((K, 3 if sensor_chart else basis.shape[2]))

    # No dynamic evidence and no physical event: exact identity.
    if obs_dyn < 1e-3 and np.max(np.abs(init_twist_th_rad)) < 1e-6 and np.max(np.abs(init_twist_sh_rad)) < 1e-6:
        eye_k = np.broadcast_to(np.eye(3, dtype=np.float64), (K, 3, 3)).copy()
        return (
            tk,
            eye_k,
            eye_k.copy(),
            np.zeros(K, dtype=np.float64),
            np.zeros(K, dtype=np.float64),
            dict(obs_dyn=obs_dyn, vel_eff=vel_eff_total, plane_eff=plane_eff_total, stand_s=st_tot_s, iters=0),
        )

    if sensor_chart:
        M_th = M_th_init.copy()
        M_sh = M_sh_init.copy()
        # Precompute inter-knot link precision (6-vector per edge j -> j+1)
        link_prec = np.zeros((max(0, K - 1), 6), dtype=np.float64)
        if K > 1:
            dt_k = np.maximum(0.05, np.diff(tk))
            base_var_th = np.array([Q_WALK_PR_RAD**2, Q_WALK_TW_RAD**2, Q_WALK_PR_RAD**2], dtype=np.float64)
            base_var_sh = base_var_th.copy()
            var_edge = np.empty((K - 1, 6), dtype=np.float64)
            var_edge[:, :3] = dt_k[:, None] * base_var_th[None, :]
            var_edge[:, 3:] = dt_k[:, None] * base_var_sh[None, :]
            loose_var = np.array([STEP_LOOSE_PR_RAD**2, STEP_LOOSE_TW_RAD**2, STEP_LOOSE_PR_RAD**2], dtype=np.float64)
            for tr_list, sl in ((transitions_th, slice(0, 3)), (transitions_sh, slice(3, 6))):
                for a, b in tr_list:
                    # Loosen ONLY the shifted tracker across intervals overlapping [a, b]
                    ov = (tk[:-1] < b + 0.05) & (tk[1:] > a - 0.05)
                    if np.any(ov):
                        ov_ids = np.flatnonzero(ov)
                        inter = np.maximum(0.0, np.minimum(tk[ov_ids + 1], b) - np.maximum(tk[ov_ids], a))
                        tot_in = float(np.sum(inter))
                        frac = (inter / tot_in) if tot_in > 1e-6 else np.full(len(ov_ids), 1.0 / len(ov_ids))
                        var_edge[ov_ids, sl] += frac[:, None] * loose_var[None, :]
            link_prec = 1.0 / np.maximum(var_edge, 1e-12)

    # Identity prior precision per knot (distributed over K knots, amplified when obs_dyn is low)
    shrink_mult = 1.0 + (0.25 / max(obs_dyn, 1e-3)) ** 2
    # Keep twist prior gentle inside spun segments so 67..103 deg spins are not dragged toward 0
    id_prec_base = np.array(
        [
            1.0 / (SIGMA_ID_PITCH_RAD**2),
            1.0 / (SIGMA_ID_TW_RAD**2),
            1.0 / (SIGMA_ID_ROLL_TH_RAD**2),
            1.0 / (SIGMA_ID_PITCH_RAD**2),
            1.0 / (SIGMA_ID_TW_RAD**2),
            1.0 / (SIGMA_ID_ROLL_SH_RAD**2),
        ],
        dtype=np.float64,
    ) * (shrink_mult / max(K, 1))

    inv_s_tw2 = 1.0 / (SIGMA_TW_RAD**2)
    inv_s_dr2 = 1.0 / (SIGMA_DROLL_RAD**2)
    inv_s_pth2 = 1.0 / (SIGMA_PLANE_TH_RAD**2)
    inv_s_psh2 = 1.0 / (SIGMA_PLANE_SH_RAD**2)
    inv_g_th_r2 = 1.0 / (SIGMA_GRAV_ROLL_TH_RAD**2)
    inv_g_th_p2 = 1.0 / (SIGMA_GRAV_PITCH_TH_RAD**2)
    inv_g_sh_r2 = 1.0 / (SIGMA_GRAV_ROLL_SH_RAD**2)
    inv_g_sh_p2 = 1.0 / (SIGMA_GRAV_PITCH_SH_RAD**2)

    # Keep exported local confidence on the original nearest-knot windows.
    # It summarizes data quality, not permission for a time increment.
    nearest = np.searchsorted((tk[:-1] + tk[1:]) * 0.5, t50)
    n_vel = np.bincount(nearest[w_vel > 1e-4], minlength=K)
    n_plane = np.bincount(nearest[w_plane > 1e-4], minlength=K)
    H_dyn_final = np.zeros((K, 6, 6), dtype=np.float64)
    n_iters = 0

    for it in range(14):
        n_iters = it + 1

        dim = 6 if sensor_chart else (9 + basis.shape[2])
        diag = np.zeros((K, dim, dim))
        rhs = np.zeros((K, dim))
        H_dyn_cur = np.zeros((K, 6, 6))
        if sensor_chart:
            path_th = M_th[knot_of_frame]
            path_sh = M_sh[knot_of_frame]
        else:
            u = warm + np.einsum("nij,nj->ni", basis, controls)
            (path_th, path_sh), T, F = _path(start, picks, f, u, basis)
            gauge, F, opening = _split_opening_gauge(F)

        def add(idx, J, rw, residual, dynamic=True):
            if dynamic:
                split = np.searchsorted(nearest[idx], j, side="right")
                H_dyn_cur[j] += (J[:split] * rw[:split, None]).T @ J[:split]
                if split < len(J):
                    H_dyn_cur[j + 1] += (J[split:] * rw[split:, None]).T @ J[split:]
            if sensor_chart:
                jac = J
            else:
                local = np.einsum("ni,nij->nj", J, T[idx])
                jac = np.zeros((len(idx), 9 + basis.shape[2]))
                jac[:, :6] = local[:, :6]
                jac[:, 9:] = local[:, 6:]
                if not dynamic:
                    jac[:, 6:9] = local[:, :6] @ gauge[j]
            weighted = (jac * rw[:, None]).T
            diag[j] += weighted @ jac
            rhs[j] -= weighted @ residual

        for j in range(K):
            Mt = M_th[j] if sensor_chart else path_th[picks[j]]
            Ms = M_sh[j] if sensor_chart else path_sh[picks[j]]

            # --- Obs A1 (hinge axial twist) + Obs A2 (differential hinge roll) ---
            iv = vel_idx[j]
            if len(iv):
                wv = w_vel[iv]
                ut = np.einsum("ni,nij->nj", u_w_th[iv], path_th[iv])
                us = np.einsum("ni,nij->nj", u_w_sh[iv], path_sh[iv])

                # A1-th: globally convergent axial twist over (-180, 180] deg
                # (matches local ut[:, 2] / ut[:, 0] near 0 while removing the 180 deg antipodal basin)
                ut_xz = np.hypot(ut[:, 0], ut[:, 2])
                r_tw_t = ut_xz * np.arctan2(ut[:, 2], ut[:, 0])
                rw = wv * inv_s_tw2 / (1.0 + (r_tw_t / CAUCHY_TW_RAD) ** 2)
                J = np.zeros((len(iv), 6), dtype=np.float64)
                J[:, 1] = ut_xz
                add(iv, J, rw, r_tw_t)

                # A1-sh: globally convergent axial twist over (-180, 180] deg
                us_xz = np.hypot(us[:, 0], us[:, 2])
                r_tw_s = us_xz * np.arctan2(us[:, 2], us[:, 0])
                rw = wv * inv_s_tw2 / (1.0 + (r_tw_s / CAUCHY_TW_RAD) ** 2)
                J = np.zeros((len(iv), 6), dtype=np.float64)
                J[:, 4] = us_xz
                add(iv, J, rw, r_tw_s)

                # A2: screw-home-canceled differential hinge roll
                # Since u_th.y contains +dgamma*cos(phi) and u_sh.y contains +dgamma,
                # r_dr = ut.y - cos(phi)*us.y cancels tibial rotation identically,
                # and differential projection guarantees zero common-mode roll leak.
                cphi = cos_phi[iv]
                r_dr = ut[:, 1] - cphi * us[:, 1]
                rw = wv * inv_s_dr2 / (1.0 + (r_dr / CAUCHY_DROLL_RAD) ** 2)
                j_dr = 0.5 * (ut[:, 0] + cphi * us[:, 0])
                J = np.zeros((len(iv), 6), dtype=np.float64)
                J[:, 2] = -j_dr
                J[:, 5] = j_dr
                add(iv, J, rw, r_dr)

            # --- Obs B (3D flexion-plane bone-shaft consistency; twist & roll only) ---
            # Exclude direct pitch columns from the hinge equation.
            ip = pln_idx[j]
            if len(ip):
                wp = w_plane[ip]
                # R_rel_c = Mt^T @ R_rel_0 @ Ms
                Rc = path_th[ip].transpose(0, 2, 1) @ R_rel_0[ip] @ path_sh[ip]
                # Backward-bend check: in SlimeVR R_x(-phi)[2, 1] = -sin(phi) < 0.
                # Only keep frames with consistent backward knee flexion hemisphere.
                hem = Rc[:, 2, 1] < 0.15
                if np.any(hem):
                    Rc = Rc[hem]
                    wp = wp[hem]

                    # B-th: r = Rc[:, 0, 1] (exact zero independent of tibial twist!)
                    # Project roll Jacobian strictly onto differential roll (r_th - r_sh)
                    # so 1/(1 - cos(phi)) never amplifies tibial rotation into common-mode roll!
                    a = Rc[:, :, 1]
                    b = Rc[:, 0, :]
                    r_bt = a[:, 0]
                    rw = wp * inv_s_pth2 / (1.0 + (r_bt / CAUCHY_PLANE_RAD) ** 2)
                    j_dr = 0.5 * (a[:, 1] - (-b[:, 0]))
                    J = np.zeros((len(wp), 6), dtype=np.float64)
                    J[:, 1] = -a[:, 2]
                    J[:, 2] = j_dr
                    J[:, 5] = -j_dr
                    add(ip[hem], J, rw, r_bt)

                    # B-sh: r = Rc[:, 1, 0] (differential roll + shin twist)
                    c = Rc[:, :, 0]
                    q = Rc[:, 1, :]
                    r_bs = c[:, 1]
                    rw = wp * inv_s_psh2 / (1.0 + (r_bs / CAUCHY_PLANE_RAD) ** 2)
                    j_dr = 0.5 * ((-c[:, 0]) - q[:, 1])
                    J = np.zeros((len(wp), 6), dtype=np.float64)
                    J[:, 2] = j_dr
                    J[:, 4] = -q[:, 2]
                    J[:, 5] = -j_dr
                    add(ip[hem], J, rw, r_bs)

            # --- Obs C (soft calm upright standing gravity gauge anchor, Cauchy-robust) ---
            ist = st_idx[j]
            if st_scale > 0.0 and len(ist):
                ws = w_stand_raw[ist] * st_scale
                gt = np.einsum("ni,nij->nj", g0_th[ist], path_th[ist])  # (m, 3): Mt^T @ g0_th
                gs = np.einsum("ni,nij->nj", g0_sh[ist], path_sh[ist])  # (m, 3): Ms^T @ g0_sh
                c_g = np.radians(6.0)

                # Thigh roll: gt[:, 0], J_th = [0, -gt[:, 2], +gt[:, 1]]
                rw = ws * inv_g_th_r2 / (1.0 + (gt[:, 0] / c_g) ** 2)
                J = np.zeros((len(ist), 6), dtype=np.float64)
                J[:, 1] = -gt[:, 2]
                J[:, 2] = gt[:, 1]
                add(ist, J, rw, gt[:, 0], dynamic=False)

                # Thigh pitch: gt[:, 2], J_th = [-gt[:, 1], +gt[:, 0], 0]
                rw = ws * inv_g_th_p2 / (1.0 + (gt[:, 2] / c_g) ** 2)
                J = np.zeros((len(ist), 6), dtype=np.float64)
                J[:, 0] = -gt[:, 1]
                J[:, 1] = gt[:, 0]
                add(ist, J, rw, gt[:, 2], dynamic=False)

                # Shin roll: gs[:, 0], J_sh = [0, -gs[:, 2], +gs[:, 1]]
                rw = ws * inv_g_sh_r2 / (1.0 + (gs[:, 0] / c_g) ** 2)
                J = np.zeros((len(ist), 6), dtype=np.float64)
                J[:, 4] = -gs[:, 2]
                J[:, 5] = gs[:, 1]
                add(ist, J, rw, gs[:, 0], dynamic=False)

                # Shin pitch: gs[:, 2], J_sh = [-gs[:, 1], +gs[:, 0], 0]
                rw = ws * inv_g_sh_p2 / (1.0 + (gs[:, 2] / c_g) ** 2)
                J = np.zeros((len(ist), 6), dtype=np.float64)
                J[:, 3] = -gs[:, 1]
                J[:, 4] = gs[:, 0]
                add(ist, J, rw, gs[:, 2], dynamic=False)

            # --- Weak identity / warm-start prior, independent of support ---
            # Pull toward warm-start M_init (which is I outside detected spins,
            # and Ry(delta_spin) inside detected spins so spins are not shrunk!)
            r_id_th = _so3_log(M_th_init[j].T @ Mt)
            r_id_sh = _so3_log(M_sh_init[j].T @ Ms)
            r_id = np.concatenate([r_id_th, r_id_sh])
            if sensor_chart:
                diag[j] += np.diag(id_prec_base)
                rhs[j] -= id_prec_base * r_id
            else:
                prior = np.column_stack((np.eye(6), gauge[j]))
                diag[j, :9, :9] += prior.T @ (id_prec_base[:, None] * prior)
                rhs[j, :9] -= prior.T @ (id_prec_base * r_id)

        H_dyn_final = H_dyn_cur
        if sensor_chart:
            diag += 1e-4 * np.eye(6)
            off = np.empty((K - 1, 6, 6))
            # --- Temporal smoothness links on SO(3) ---
            for j in range(K - 1):
                lp = link_prec[j]
                Lmat = np.diag(lp)
                r_sm_th = _so3_log(M_th[j].T @ M_th[j + 1])
                r_sm_sh = _so3_log(M_sh[j].T @ M_sh[j + 1])
                r_sm = np.concatenate([r_sm_th, r_sm_sh])
                # Residual is M_j^T M_{j+1} = exp(r_sm) -> d(r_sm) = d_{j+1} - d_j
                diag[j] += Lmat
                diag[j + 1] += Lmat
                off[j] = -Lmat
                rhs[j] += lp * r_sm
                rhs[j + 1] -= lp * r_sm

            step = _solve_block_tridiag_6(diag, off, rhs)
            # Clamp per-iteration tangent step to 25 deg for safe SO(3) Gauss-Newton
            max_step = float(np.max(np.abs(step)))
            if max_step > np.radians(25.0):
                step *= np.radians(25.0) / max_step

            M_th = _project_so3(np.einsum("nij,njk->nik", M_th, _so3_exp(step[:, :3])))
            M_sh = _project_so3(np.einsum("nij,njk->nik", M_sh, _so3_exp(step[:, 3:])))
            if max_step < np.radians(0.03):
                break
        else:
            step0, dc = _chain_step(diag, rhs, F, controls, opening)
            du = np.einsum("nij,nj->ni", basis, dc)
            max_step = max(np.max(np.abs(step0)), np.max(np.abs(du)))
            scale = np.radians(25.0) / max(np.radians(25.0), max_step)
            start = np.asarray(start) @ _so3_exp(scale * step0.reshape(2, 3))
            controls += scale * dc
            if max_step < np.radians(0.003):
                break

    if not sensor_chart:
        u = warm + np.einsum("nij,nj->ni", basis, controls)
        (path_th, path_sh), _, _ = _path(start, picks, f, u, basis)
        M_th = path_th[picks]
        M_sh = path_sh[picks]

    # Local data-only 3D Fisher observability per knot (strictly from dynamic hinge H_dyn)
    weak_diag = np.array(
        [
            1.0 / (np.radians(15.0) ** 2),
            1.0 / (np.radians(45.0) ** 2),
            1.0 / (np.radians(15.0) ** 2),
            1.0 / (np.radians(15.0) ** 2),
            1.0 / (np.radians(45.0) ** 2),
            1.0 / (np.radians(15.0) ** 2),
        ],
        dtype=np.float64,
    )
    obs_th_k = np.zeros(K, dtype=np.float64)
    obs_sh_k = np.zeros(K, dtype=np.float64)
    for j in range(K):
        if not np.all(np.isfinite(H_dyn_final[j])) or np.max(np.abs(H_dyn_final[j])) < 1e-10:
            continue
        try:
            cov_loc = np.linalg.inv(H_dyn_final[j] + np.diag(weak_diag))
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(cov_loc)):
            continue
        sig_tw_th = float(np.degrees(np.sqrt(max(1e-12, cov_loc[1, 1]))))
        sig_tw_sh = float(np.degrees(np.sqrt(max(1e-12, cov_loc[4, 4]))))
        # Smooth continuous SNR curve (3.0 deg local 10-s sigma -> 0.50; 1.2 deg -> 0.86; 45 deg -> 0.004)
        obs_th_k[j] = 1.0 / (1.0 + (sig_tw_th / 3.0) ** 2)
        obs_sh_k[j] = 1.0 / (1.0 + (sig_tw_sh / 3.0) ** 2)
        if n_vel[j] < 4 and n_plane[j] < 6:
            obs_th_k[j] = 0.0
            obs_sh_k[j] = 0.0

    diag_info = dict(
        obs_dyn=obs_dyn,
        vel_eff=vel_eff_total,
        plane_eff=plane_eff_total,
        stand_s=st_tot_s,
        iters=n_iters,
        n_knots=K,
    )

    if sensor_chart:
        return tk, M_th, M_sh, obs_th_k, obs_sh_k, diag_info
    turns = []
    for side, z in enumerate((2, 5)):
        f_s = f if f.ndim == 1 else f[:, side]
        for k in np.flatnonzero(np.any(basis[:, z, 1::2] != 0, axis=1)):
            i, j = picks[k:k + 2]
            turns.append((side, i, j, np.r_[f_s[i:j], 1.0], u[k, z - 1], u[k, z]))
    diag_info.update(_path=(path_th, path_sh), _walk=walk, _spin=spin, _turns=turns)
    return tk, M_th, M_sh, obs_th_k, obs_sh_k, diag_info


def solve_leg_mounting_3d(
    sess: dict[str, Any],
    R_aligned: np.ndarray,
    post_dead: np.ndarray,
    attachment_events: list[dict[str, Any]] | None = None,
    w_dcs: np.ndarray | None = None,
    detect_strap_shifts: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Fit the physical pair trajectories, exactly held outside supported intervals."""
    return _fit_leg_pairs(sess, R_aligned, post_dead, attachment_events, w_dcs, detect_strap_shifts, False)


def fit_leg_observation_chart(
    sess: dict[str, Any],
    R_aligned: np.ndarray,
    post_dead: np.ndarray,
    attachment_events: list[dict[str, Any]] | None = None,
    w_dcs: np.ndarray | None = None,
    detect_strap_shifts: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Provisional chart for the coupled sensor fit. Never export as the final mounting."""
    return _fit_leg_pairs(sess, R_aligned, post_dead, attachment_events, w_dcs, detect_strap_shifts, True)


def _fit_leg_pairs(
    sess: dict[str, Any],
    R_aligned: np.ndarray,
    post_dead: np.ndarray,
    attachment_events: list[dict[str, Any]] | None = None,
    w_dcs: np.ndarray | None = None,
    detect_strap_shifts: bool = True,
    sensor_chart: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Solve full 3D SO(3) leg mounting corrections M_leg (N, 9, 3, 3) on slots 3..6.

    Returns:
        M_leg: (N, 9, 3, 3) right-side SO(3) mounting matrices (identity on 0..2, 7..8).
        m_leg_deg: (N, 4) bone-Y axial twist scalar for slots 3..6 (m_ref_deg convention).
        obs_leg: (N, 4) local 3D Fisher observability in [0, 1] for slots 3..6.
        shift_events: list of detected physical leg strap-spin events.
        diag: diagnostic dictionary per leg pair.
    """
    n = int(sess["n"])
    t = sess["t"]
    dt = sess["dt"]
    fresh_raw = sess["fresh_raw"]
    bad_global = sess["bad_global"]
    pause_all = sess["raw"]["pause_tracking"].astype(bool)
    slot_present = sess["slot_present"]

    M_leg = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    m_leg_deg = np.zeros((n, 4), dtype=np.float64)
    obs_leg = np.zeros((n, 4), dtype=np.float64)
    shift_events: list[dict[str, Any]] = []
    diag: dict[str, Any] = {}

    if n < 20 or not (slot_present[0] and slot_present[2]):
        return M_leg, m_leg_deg, obs_leg, shift_events, diag

    # 1. Explicit handling windows from attachment_events
    transitions_by_k: dict[int, list[tuple[float, float]]] = {k: [] for k in (3, 4, 5, 6)}
    in_handle_full = np.zeros((n, 9), dtype=bool)
    for ev in normalize_attachment_events(attachment_events):
        k = ATT_NAMES.index(ev["tracker"])
        if k in transitions_by_k:
            a, b = float(ev["start_s"]), float(ev["end_s"])
            transitions_by_k[k].append((a, b))
            in_handle_full[(t >= a) & (t <= b), k] = True

    spins_by_k = {k: [] for k in transitions_by_k}

    # 2. Automatic large mid-session axial spin detection
    init_twist_rad_full = np.zeros((n, 9), dtype=np.float64)
    knee_events: list[dict[str, Any]] = []
    # All native validity checks precede decimation, even if the caller
    # disables physical event detection or supplies only aligned samples.
    bad = np.zeros_like(fresh_raw, dtype=bool)
    streams = (R_aligned, sess["r_raw"]) if "r_raw" in sess else (R_aligned,)
    for k in (3, 4, 5, 6):
        if slot_present[k]:
            for stream in streams:
                r = stream[:, k]
                valid = np.all(np.isfinite(r), axis=(1, 2))
                valid[valid] &= np.linalg.det(r[valid]) > 0
                bad[:, k] |= ~valid
    if detect_strap_shifts:
        aligned = R_aligned
        # A pre/post hinge witness must itself be usable. The detector
        # otherwise sees apparently healthy walks during tracking pauses.
        detector_valid = fresh_raw & ~bad & ~pause_all[:, None] & ~post_dead[:, None]
        if w_dcs is not None:
            detector_valid &= np.isfinite(w_dcs) & (w_dcs > 0)
        detector = dict(sess, fresh_raw=detector_valid)
        if np.any(bad):
            detector["r_raw"] = sess["r_raw"].copy()
            detector["r_raw"][bad] = np.eye(3)
            aligned = R_aligned.copy()
            aligned[bad] = np.eye(3)
        knee_delta_deg, knee_events = infer_knee_twists(detector, aligned)
        accepted_events = []
        for ev in knee_events:
            k = int(ev["tracker"])
            pair = (k, k + 2) if k < 5 else (k - 2, k)
            # The detector runs at ~40 Hz. Its raw spin and its time
            # profile must both be valid on the full native grid.
            clean_spin = True
            for key in ("observed_entry", "observed_exit"):
                window = ev.get(key)
                if window is None:
                    continue
                a, b = window[:2]
                sl = slice(np.searchsorted(t, a), np.searchsorted(t, b, side="right"))
                # Even a rejected transition contaminates its window.
                in_handle_full[sl, k] = True
                elapsed = np.diff(t[sl])
                clean_spin &= (
                    len(elapsed) > 0 and not np.any(pause_all[sl] | bad_global[sl])
                    and np.all(detector_valid[sl][:, pair])
                    and np.all((elapsed > 0) & (elapsed < 0.15))
                    and np.all(np.diff(sess["rc"][sl]) == 0)
                )
            if not clean_spin:
                continue
            accepted_events.append(ev)
            times = (t >= ev["start_s"]) & (t <= ev["end_s"])
            init_twist_rad_full[times, k] = np.radians(knee_delta_deg[times, k])
            for tr_key in ("observed_entry", "observed_exit"):
                win = ev.get(tr_key)
                if win is not None:
                    a, b = float(win[0]), float(win[1])
                    transitions_by_k[k].append((a, b))
                    in_handle_full[(t >= a) & (t <= b), k] = True
                    sl = slice(np.searchsorted(t, a), np.searchsorted(t, b, side="right"))
                    mate = k + 2 if k < 5 else k - 2
                    transverse = _transverse_arc(t[sl], sess["r_raw"][sl, k], sess["r_raw"][sl, mate])
                    spins_by_k[k].append((a, b, transverse))
                    t_mid = 0.5 * (a + b)
                    f_mid = min(n - 1, max(0, int(np.searchsorted(t, t_mid))))
                    shift_events.append(
                        dict(
                            t_s=t_mid,
                            rc=int(sess["rc"][f_mid]),
                            kind=f"leg_mount_3d_spin_{ATT_NAMES[k]}",
                            score=abs(float(ev["correction_deg"])),
                            tracker=k,
                            window=[a, b],
                        )
                    )
        knee_events = accepted_events
    diag["knee_spin_events"] = knee_events

    # 3. Downsample cleanly to ~50 Hz for fast SO(3) Gauss-Newton solve
    stride = max(1, int(round(float(sess["fs_hz"]) / 50.0)))
    idx50 = np.unique(np.r_[np.arange(0, n, stride), n - 1])
    t50 = t[idx50]
    dt50 = np.add.reduceat(dt, idx50)
    if len(dt50) != len(idx50):
        dt50 = np.r_[np.diff(t50), float(np.median(np.diff(t50))) if len(t50) > 1 else 0.02]

    common_ok_50 = (~bad_global[idx50]) & (~pause_all[idx50]) & (~post_dead[idx50])
    fw_50 = (
        np.ones((len(idx50), 9), dtype=np.float64)
        if w_dcs is None
        else np.where(np.isfinite(w_dcs[idx50]), np.clip(w_dcs[idx50], 0.0, 1.0), 0.0)
    )
    dt50 = np.where(np.isfinite(dt50) & (dt50 > 0.0), dt50, 0.0)

    # Sanitize 50 Hz rotations upfront so non-finite invalid frames never produce 0.0 * NaN
    R_al_50 = R_aligned[idx50].copy()
    fin_R_50 = np.all(np.isfinite(R_al_50), axis=(2, 3))
    if not np.all(fin_R_50):
        R_al_50[~fin_R_50] = np.eye(3, dtype=np.float64)
    fin_R_50 &= ~bad[idx50]
    common_ok_50 = common_ok_50 & fin_R_50[:, 0] & fin_R_50[:, 2]

    # Bilateral calm upright standing gate for Obs C (rejects single-leg contrapposto stance)
    bilateral_stand_gate: np.ndarray | None = None
    if all(bool(slot_present[k]) for k in (3, 4, 5, 6)):
        R_lth_50 = R_al_50[:, 3]
        R_rth_50 = R_al_50[:, 4]
        R_lsh_50 = R_al_50[:, 5]
        R_rsh_50 = R_al_50[:, 6]
        valid_all4 = (
            common_ok_50
            & fresh_raw[idx50, 3]
            & fresh_raw[idx50, 4]
            & fresh_raw[idx50, 5]
            & fresh_raw[idx50, 6]
            & fin_R_50[:, 3]
            & fin_R_50[:, 4]
            & fin_R_50[:, 5]
            & fin_R_50[:, 6]
            & (~in_handle_full[idx50, 3])
            & (~in_handle_full[idx50, 4])
            & (~in_handle_full[idx50, 5])
            & (~in_handle_full[idx50, 6])
        )
        fw_all4 = np.clip(fw_50[:, 3] * fw_50[:, 4] * fw_50[:, 5] * fw_50[:, 6], 0.0, 1.0)
        ry_min_all4 = np.minimum.reduce(
            [
                R_al_50[:, 0, 1, 1],
                R_al_50[:, 2, 1, 1],
                R_lth_50[:, 1, 1],
                R_rth_50[:, 1, 1],
                R_lsh_50[:, 1, 1],
                R_rsh_50[:, 1, 1],
            ]
        )
        q_bi_up = _smoothstep((ry_min_all4 - 0.955) / 0.030)
        spd_all4 = np.maximum.reduce(
            [np.linalg.norm(_world_ang_vel_50hz(R_al_50[:, k], t50, fin=fin_R_50[:, k]), axis=1) for k in (3, 4, 5, 6)]
        )
        q_bi_w = 1.0 - _smoothstep((np.degrees(spd_all4) - 10.0) / 8.0)
        phi_l_deg = np.degrees(
            np.arccos(np.clip(np.einsum("ni,ni->n", R_lth_50[:, :, 1], R_lsh_50[:, :, 1]), -1.0, 1.0))
        )
        phi_r_deg = np.degrees(
            np.arccos(np.clip(np.einsum("ni,ni->n", R_rth_50[:, :, 1], R_rsh_50[:, :, 1]), -1.0, 1.0))
        )
        # Taper cleanly across [10, 13] deg so 9-10 deg real roll error still passes while bent contrapposto knees are rejected
        q_bi_phi = (1.0 - _smoothstep((phi_l_deg - 10.0) / 3.0)) * (1.0 - _smoothstep((phi_r_deg - 10.0) / 3.0))
        bilateral_stand_gate = valid_all4.astype(np.float64) * fw_all4 * q_bi_up * q_bi_w * q_bi_phi

    for leg_i, (th, sh) in enumerate(LEG_PAIRS):
        if not (slot_present[th] and slot_present[sh]):
            continue
        valid_th = common_ok_50 & fresh_raw[idx50, th] & fin_R_50[:, th]
        valid_sh = common_ok_50 & fresh_raw[idx50, sh] & fin_R_50[:, sh]
        clean = ~(bad_global | pause_all | post_dead)
        for k in (th, sh):
            clean &= fresh_raw[:, k] & ~in_handle_full[:, k] & ~bad[:, k]
            clean &= np.all(np.isfinite(R_aligned[:, k]), axis=(1, 2))
            if w_dcs is not None:
                clean &= np.isfinite(w_dcs[:, k]) & (w_dcs[:, k] > 0)
        step_ok = clean[:-1] & clean[1:] & (sess["rc"][:-1] == sess["rc"][1:])
        step_ok &= (np.diff(t) > 0) & (np.diff(t) < 0.15)
        interval_ok = np.logical_and.reduceat(np.r_[step_ok, False], idx50)[:-1]
        interval_ok &= np.diff(t50) < 0.15
        tk, M_th_k, M_sh_k, obs_th_k, obs_sh_k, d_info = _solve_one_leg_pair(
            t50=t50,
            dt50=dt50,
            R_hip=R_al_50[:, 0],
            R_ch=R_al_50[:, 2],
            R_th=R_al_50[:, th],
            R_sh=R_al_50[:, sh],
            valid_th=valid_th,
            valid_sh=valid_sh,
            fw_th=fw_50[:, th],
            fw_sh=fw_50[:, sh],
            transitions_th=transitions_by_k[th],
            transitions_sh=transitions_by_k[sh],
            init_twist_th_rad=init_twist_rad_full[idx50, th],
            init_twist_sh_rad=init_twist_rad_full[idx50, sh],
            exclude_th=in_handle_full[idx50, th],
            exclude_sh=in_handle_full[idx50, sh],
            bilateral_stand_gate=bilateral_stand_gate,
            interval_ok=interval_ok,
            spin_th=spins_by_k[th],
            spin_sh=spins_by_k[sh],
            sensor_chart=sensor_chart,
        )

        # Geodesics are local to adjacent samples. Unsupported edges are
        # exact copies, even if a future knot has a different estimate.
        if "_path" in d_info:
            walk, spin = d_info.pop("_walk"), d_info.pop("_spin")
            pt, ps = d_info.pop("_path")
            M_th_full = _sample_native(t, idx50, pt, walk | spin[:, 0])
            M_sh_full = _sample_native(t, idx50, ps, walk | spin[:, 1])
            # A multi-axis remount has a held pitch gauge. Evaluate the
            # same factorization between 50 Hz samples, not a geodesic.
            for side, i, j, phase, yaw, roll in d_info.pop("_turns"):
                full = (M_th_full, M_sh_full)[side]
                path = (pt, ps)[side]
                sl = slice(idx50[i], idx50[j] + 1)
                f = np.interp(t[sl], t50[i:j + 1], phase)
                Rz = _so3_exp(f[:, None] * np.array([0.0, 0.0, roll]))
                full[sl] = _rot_y(f * yaw) @ (path[i] @ Rz)
        else:
            M_th_full = _slerp_knots_to_times(tk, M_th_k, t)
            M_sh_full = _slerp_knots_to_times(tk, M_sh_k, t)
        M_leg[:, th] = M_th_full
        M_leg[:, sh] = M_sh_full
        m_leg_deg[:, th - 3] = _extract_bone_y_twist_deg(M_th_full)
        m_leg_deg[:, sh - 3] = _extract_bone_y_twist_deg(M_sh_full)

        # Native-frame observability mask (local Fisher quality * validity)
        mask_th = (fresh_raw[:, th] & ~bad[:, th] & (~bad_global) & (~pause_all) & (~post_dead) & (~in_handle_full[:, th])).astype(
            np.float64
        )
        mask_sh = (fresh_raw[:, sh] & ~bad[:, sh] & (~bad_global) & (~pause_all) & (~post_dead) & (~in_handle_full[:, sh])).astype(
            np.float64
        )
        obs_leg[:, th - 3] = np.clip(np.interp(t, tk, obs_th_k) * mask_th, 0.0, 1.0)
        obs_leg[:, sh - 3] = np.clip(np.interp(t, tk, obs_sh_k) * mask_sh, 0.0, 1.0)

        eul_th = Rotation.from_matrix(M_th_k).as_euler("YXZ", degrees=True)
        eul_sh = Rotation.from_matrix(M_sh_k).as_euler("YXZ", degrees=True)
        d_info["th_yxz_med_deg"] = np.median(eul_th, axis=0).tolist()
        d_info["sh_yxz_med_deg"] = np.median(eul_sh, axis=0).tolist()
        d_info["th_yxz_range_deg"] = (np.max(eul_th, axis=0) - np.min(eul_th, axis=0)).tolist()
        d_info["sh_yxz_range_deg"] = (np.max(eul_sh, axis=0) - np.min(eul_sh, axis=0)).tolist()
        diag["left" if leg_i == 0 else "right"] = d_info

    return M_leg, m_leg_deg, obs_leg, shift_events, diag
