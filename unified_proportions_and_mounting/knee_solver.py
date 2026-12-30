"""Standalone 10 Hz two-tracker knee offset and relative-yaw solver (pure ASCII)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from r3_filter_bank import _apply_sos_chunked, _build_band_sos, d2_uniform_chunked


def _ry(psi: float) -> np.ndarray:
    c, s = float(np.cos(psi)), float(np.sin(psi))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def solve_knee_offsets_10hz(g_th: dict, g_an: dict, dt: float, dphi_init: float = 0.0) -> dict:
    """Solve (u_th_board, u_an_board, dphi_rad) on all valid paired 10 Hz frames."""
    sos = _build_band_sos("svf4", 10.0)
    def _prep(g: dict) -> tuple[np.ndarray, np.ndarray]:
        ck = np.asarray(g["chunk_ok"], dtype=bool)
        rl, la = np.asarray(g["R_lin"], np.float64), np.asarray(g["lin_acc"], np.float64)
        f = _apply_sos_chunked(np.column_stack((rl.reshape(-1, 9), la)), ck, sos, 10.0)
        return d2_uniform_chunked(f[:, :9].reshape(-1, 3, 3), ck, dt), f[:, 9:12]
    K_th, a_th = _prep(g_th)
    K_an, a_an = _prep(g_an)
    ok = (
        np.asarray(g_th["observed_mask"], bool) & np.asarray(g_an["observed_mask"], bool)
        & np.asarray(g_th["deriv_observed_mask"], bool) & np.asarray(g_an["deriv_observed_mask"], bool)
        & np.all(np.isfinite(a_th), 1) & np.all(np.isfinite(a_an), 1)
        & np.all(np.isfinite(K_th), (1, 2)) & np.all(np.isfinite(K_an), (1, 2))
    )
    n_used = int(np.sum(ok))
    if n_used < 20:
        return {"available": False}
    Kt, Ka, at, aa = K_th[ok], K_an[ok], a_th[ok], a_an[ok]
    def _lin_ls(psi: float) -> tuple[np.ndarray, float]:
        R = _ry(psi)
        A = np.concatenate((Kt, -np.einsum("ij,tjk->tik", R, Ka)), axis=2).reshape(-1, 6)
        b = (aa @ R.T - at).ravel()
        u, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return u, float(np.dot(A @ u - b, A @ u - b))
    cands = list(np.linspace(-np.pi, np.pi, 24, endpoint=False)) + [float(dphi_init)]
    best_psi, best_u, best_ss = 0.0, np.zeros(6), float("inf")
    for psi in cands:
        u_c, ss = _lin_ls(float(psi))
        if np.isfinite(ss) and np.all(np.isfinite(u_c)) and ss < best_ss:
            best_psi, best_u, best_ss = float(psi), u_c, ss
    def _res(p: np.ndarray) -> np.ndarray:
        return ((at + Kt @ p[:3]) - ((aa + Ka @ p[3:6]) @ _ry(float(p[6])).T)).ravel()
    r0 = _res(np.r_[best_u, best_psi]).reshape(-1, 3)
    fsc = max(0.15, 1.4826 * float(np.median(np.linalg.norm(r0, axis=1))))
    p = least_squares(_res, np.r_[best_u, best_psi], loss="cauchy", f_scale=fsc).x
    dphi = float((p[6] + np.pi) % (2.0 * np.pi) - np.pi)
    rf = _res(np.r_[p[:6], dphi]).reshape(-1, 3)
    return {
        "available": True, "u_th_board": p[:3].copy(), "u_an_board": p[3:6].copy(),
        "dphi_rad": dphi, "n_used": n_used,
        "rms_mps2": float(np.sqrt(np.mean(np.sum(rf * rf, axis=1)))),
    }
