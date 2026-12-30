"""Local interpolation for the 100 Hz preconditioning grid."""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

MAX_GAP_TICKS = 35
MAX_CLUSTER_MISSING_TICKS = 50
CONTEXT_TICKS = 50
WHITTAKER_LAMBDA = 431.0


def _windows(missing, good):
    """Cluster short internal gaps. Invalid rows and long gaps break support."""
    breaks = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    clusters = []
    for a, b in breaks.reshape(-1, 2):
        if a == 0 or b == len(good) or b - a > MAX_GAP_TICKS:
            continue
        if not (good[a-1] and good[b]):
            continue
        if (clusters and a - clusters[-1][1] <= CONTEXT_TICKS
                and good[clusters[-1][1]:a].all()):
            clusters[-1][1] = b
        else:
            clusters.append([a, b])
    for a, b in clusters:
        if int(np.sum(~good[a:b])) > MAX_CLUSTER_MISSING_TICKS:
            continue
        lo, hi = max(0, a-CONTEXT_TICKS), min(len(good), b+CONTEXT_TICKS)
        left = np.flatnonzero(~good[lo:a])
        right = np.flatnonzero(~good[b:hi])
        yield (lo + left[-1] + 1 if left.size else lo,
               b + right[0] if right.size else hi)


def _whittaker(y, good):
    """Second differences on the uniform grid, zero weight for missing ticks."""
    n = len(good)
    D = diags([1., -2., 1.], [0, 1, 2], shape=(n-2, n))
    A = diags(good.astype(float)) + WHITTAKER_LAMBDA * (D.T @ D)
    rhs = np.zeros((n, y.shape[1]), dtype=np.float64)
    rhs[good] = y
    return spsolve(A.tocsc(), rhs)[~good]


def _rotation_fill(observed, good):
    """Unwrap unit quaternions continuously and fill missing ticks via Whittaker."""
    r = Rotation.from_matrix(observed)
    q = r.as_quat().astype(np.float64, copy=True)
    for i in range(1, len(q)):
        if float(np.dot(q[i], q[i - 1])) < 0.0:
            q[i] = -q[i]
    q_fill = _whittaker(q, good)
    norms = np.linalg.norm(q_fill, axis=1, keepdims=True)
    bad = norms[:, 0] < 1e-9
    if np.any(bad):
        obs_idx = np.flatnonzero(good)
        miss_idx = np.flatnonzero(~good)[bad]
        nearest = np.argmin(np.abs(obs_idx[None, :] - miss_idx[:, None]), axis=1)
        q_fill[bad] = q[nearest]
        norms[bad] = np.linalg.norm(q_fill[bad], axis=1, keepdims=True)
    return Rotation.from_quat(q_fill / norms).as_matrix()


def fill_gap(values, missing, kind):
    """Return a copy and a mask of reconstructed ticks. Never extrapolate.

    Pass projected R_so3 for 'rotation', or XYZ for 'position'/'acceleration'.
    Only the marked estimates may be copied into an unprojected R_lin stream.
    """
    out = np.array(values, dtype=float, copy=True)
    missing = np.asarray(missing, dtype=bool)
    if kind not in ('rotation', 'position', 'acceleration'):
        raise ValueError('Expected rotation, position or acceleration')
    shape = (3, 3) if kind == 'rotation' else (3,)
    if out.shape[1:] != shape or missing.shape != (len(out),):
        raise ValueError('Expected one boolean per sample and matching signal shape')
    estimated = np.zeros_like(missing)
    if not missing.any():
        return out, estimated
    good = ~missing & np.isfinite(out).all(axis=tuple(range(1, out.ndim)))
    if kind == 'rotation':
        good[good] = np.linalg.det(out[good]) > 0
    for lo, hi in _windows(missing, good):
        keep = good[lo:hi]
        y = out[lo:hi][keep]
        idx = np.flatnonzero(~keep)
        if kind == 'rotation':
            z = _rotation_fill(y, keep)
        elif kind == 'position':
            z = _whittaker(y, keep)
        else:
            t = np.flatnonzero(keep)
            z = np.column_stack([np.interp(idx, t, col) for col in y.T])
        out[lo+idx] = z
        estimated[lo+idx] = True
    return out, estimated
