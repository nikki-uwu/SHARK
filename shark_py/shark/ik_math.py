"""Numba @njit(nogil=True, cache=True) math kernels matching SlimeVR-Server IkMath (0b6adc1a4).

Quaternions use canonical [w, x, y, z]; mat3 uses flat row-major float64[9].
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

DEG_TO_RAD, RAD_TO_DEG = math.pi / 180.0, 180.0 / math.pi
DEFAULT_ZETA, DEFAULT_GAP_RESET_S, DEFAULT_SVF4_FC_HZ = 0.7071067811865476, 0.15, 4.2
DEFAULT_QUAT_TAU_S = 1.0 / (2.0 * math.pi * 4.0)

@njit(nogil=True, cache=True)
def wrap_rad(rad: float) -> float:
    return ((rad + math.pi) % (2.0 * math.pi)) - math.pi

@njit(nogil=True, cache=True)
def is_finite_xyz(x: float, y: float, z: float) -> bool:
    return math.isfinite(x) and math.isfinite(y) and math.isfinite(z)

@njit(nogil=True, cache=True)
def is_finite_quat(qw: float, qx: float, qy: float, qz: float, min_norm_sq: float = 1e-24) -> bool:
    n2 = qw * qw + qx * qx + qy * qy + qz * qz
    return math.isfinite(n2) and n2 > min_norm_sq

@njit(nogil=True, cache=True)
def hmd_yaw_rad(qw: float, qx: float, qy: float, qz: float) -> float:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    inv = (1.0 / n) if n > 1e-8 else 1.0
    nx, ny, nz, nw = qx * inv, qy * inv, qz * inv, qw * inv
    return math.atan2(2.0 * (nx * nz + nw * ny), 1.0 - 2.0 * (nx * nx + ny * ny))

@njit(nogil=True, cache=True)
def hmd_yaw_rad_from_mat3(r9: np.ndarray, off: int = 0) -> float:
    fx, fz, ux, uz = -np.float64(r9[off + 2]), -np.float64(r9[off + 8]), np.float64(r9[off + 1]), np.float64(r9[off + 7])
    yf = math.atan2(-fx, -fz)
    yb = math.atan2(ux, uz) if (-np.float64(r9[off + 5]) > 0.0) else math.atan2(-ux, -uz)
    return wrap_rad(yf if math.hypot(fx, fz) >= 0.25 else yb)

@njit(nogil=True, cache=True)
def vertical_yaw_rad_from_mat3(r9: np.ndarray, off: int = 0) -> float:
    s, c = np.float64(r9[off + 2]) - np.float64(r9[off + 6]), np.float64(r9[off + 0]) + np.float64(r9[off + 8])
    return 0.0 if (s * s + c * c < 1e-12) else math.atan2(s, c)

@njit(nogil=True, cache=True)
def safe_so3_log_vec(r9: np.ndarray, off: int, out3: np.ndarray) -> None:
    r00, r01, r02 = np.float64(r9[off + 0]), np.float64(r9[off + 1]), np.float64(r9[off + 2])
    r10, r11, r12 = np.float64(r9[off + 3]), np.float64(r9[off + 4]), np.float64(r9[off + 5])
    r20, r21, r22 = np.float64(r9[off + 6]), np.float64(r9[off + 7]), np.float64(r9[off + 8])
    vx, vy, vz = r21 - r12, r02 - r20, r10 - r01
    sn = 0.5 * math.sqrt(vx * vx + vy * vy + vz * vz)
    th = math.atan2(sn, min(1.0, max(-1.0, 0.5 * (r00 + r11 + r22 - 1.0))))
    if th < 1e-7 or sn > 1e-8:
        sc = (0.5 * (1.0 + th * th / 6.0)) if th < 1e-7 else (th / (2.0 * sn))
        out3[0], out3[1], out3[2] = sc * vx, sc * vy, sc * vz
        return
    d0, d1, d2 = max(0.0, 0.5 * (r00 + 1.0)), max(0.0, 0.5 * (r11 + 1.0)), max(0.0, 0.5 * (r22 + 1.0))
    if d0 >= d1 and d0 >= d2:
        ax = math.sqrt(d0)
        ay, az = (r01 + r10) * (0.5 / max(ax, 1e-8)), (r02 + r20) * (0.5 / max(ax, 1e-8))
    elif d1 >= d2:
        ay = math.sqrt(d1)
        ax, az = (r01 + r10) * (0.5 / max(ay, 1e-8)), (r12 + r21) * (0.5 / max(ay, 1e-8))
    else:
        az = math.sqrt(d2)
        ax, ay = (r02 + r20) * (0.5 / max(az, 1e-8)), (r12 + r21) * (0.5 / max(az, 1e-8))
    nrm = math.sqrt(ax * ax + ay * ay + az * az)
    sc = (th / nrm) if nrm >= 1e-12 else 0.0
    out3[0], out3[1], out3[2] = sc * ax, sc * ay, sc * az

@njit(nogil=True, cache=True)
def svd_2x2_scatter(sxx: float, sxz: float, szz: float) -> tuple[float, float, float, float]:
    tr, diff = sxx + szz, sxx - szz
    disc, th = math.hypot(diff, 2.0 * sxz), 0.5 * math.atan2(2.0 * sxz, diff)
    return math.cos(th), math.sin(th), max(0.0, 0.5 * (tr + disc)), max(0.0, 0.5 * (tr - disc))

@njit(nogil=True, cache=True)
def huber_2d_yaw_align(tx: np.ndarray, tz: np.ndarray, sx: np.ndarray, sz: np.ndarray, count: int, act_idx: np.ndarray, w: np.ndarray, delta_hub: float = 0.5, n_iter: int = 6, mag_thresh: float = 0.25, out_info2: np.ndarray | None = None) -> float:
    safe_d = delta_hub if (math.isfinite(delta_hub) and delta_hub > 1e-6) else 0.5
    mag_sq, n_act = mag_thresh * mag_thresh, 0
    for i in range(count):
        txi, tzi, sxi, szi = np.float64(tx[i]), np.float64(tz[i]), np.float64(sx[i]), np.float64(sz[i])
        if math.isfinite(txi + tzi + sxi + szi) and (txi * txi + tzi * tzi + sxi * sxi + szi * szi > mag_sq):
            act_idx[n_act] = i
            n_act += 1
    if n_act >= 8:
        w[:n_act], theta, ok = 1.0, 0.0, True
        for _ in range(n_iter):
            dot = crs = 0.0
            for k in range(n_act):
                i, wk = act_idx[k], np.float64(w[k])
                txi, tzi, sxi, szi = np.float64(tx[i]), np.float64(tz[i]), np.float64(sx[i]), np.float64(sz[i])
                dot += wk * (txi * sxi + tzi * szi)
                crs += wk * (szi * txi - sxi * tzi)
            if not math.isfinite(dot + crs):
                ok = False
                break
            theta = math.atan2(crs, dot)
            c, s = math.cos(theta), math.sin(theta)
            for k in range(n_act):
                i = act_idx[k]
                txi, tzi, sxi, szi = np.float64(tx[i]), np.float64(tz[i]), np.float64(sx[i]), np.float64(sz[i])
                w[k] = 1.0 / max(safe_d, math.hypot((c * sxi + s * szi) - txi, (-s * sxi + c * szi) - tzi))
        if ok:
            c, s, info = math.cos(theta), math.sin(theta), 0.0
            for k in range(n_act):
                i = act_idx[k]
                txi, tzi, sxi, szi = np.float64(tx[i]), np.float64(tz[i]), np.float64(sx[i]), np.float64(sz[i])
                info += np.float64(w[k]) * (txi * (c * sxi + s * szi) + tzi * (-s * sxi + c * szi))
            if math.isfinite(theta + info):
                if out_info2 is not None:
                    out_info2[0], out_info2[1] = theta, max(0.0, info)
                return theta
    if out_info2 is not None:
        out_info2[0] = out_info2[1] = 0.0
    return 0.0

@njit(nogil=True, cache=True)
def _write_eye(out: np.ndarray, n: int, off: int = 0) -> None:
    out[off : off + n * n] = 0.0
    for i in range(n):
        out[off + i * n + i] = 1.0

@njit(nogil=True, cache=True)
def cyclic_jacobi_symmetric(n: int, a_flat: np.ndarray, a_off: int, out_eigs: np.ndarray, work_a: np.ndarray, out_v_flat: np.ndarray | None, ascending: bool = True, max_sweeps: int = 20) -> int:
    nn = n * n
    if n <= 0 or a_off < 0 or max_sweeps <= 0 or a_flat.size < a_off + nn or out_eigs.size < n or work_a.size < nn or (out_v_flat is not None and out_v_flat.size < nn):
        return 0
    a, mat_scale = work_a[:nn].reshape((n, n)), 0.0
    if out_v_flat is not None:
        _write_eye(out_v_flat, n)
    for r in range(n):
        for c in range(r, n):
            val = 0.5 * (np.float64(a_flat[a_off + r * n + c]) + np.float64(a_flat[a_off + c * n + r]))
            if not math.isfinite(val):
                out_eigs[:n] = 0.0
                return 0
            a[r, c] = a[c, r] = val
            mat_scale = max(mat_scale, abs(val))
    if mat_scale > 0.0:
        eps = max(1e-15, 1e-13 * mat_scale)
        for _ in range(max_sweeps):
            max_off = 0.0
            for p in range(n - 1):
                for q in range(p + 1, n):
                    apq = a[p, q]
                    max_off = max(max_off, abs(apq))
                    if abs(apq) <= eps:
                        continue
                    app, aqq = a[p, p], a[q, q]
                    tau = (aqq - app) / (2.0 * apq)
                    t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
                    c, s = 1.0 / math.hypot(1.0, t), t / math.hypot(1.0, t)
                    a[p, p], a[q, q], a[p, q], a[q, p] = app - t * apq, aqq + t * apq, 0.0, 0.0
                    for r in range(n):
                        if r != p and r != q:
                            arp, arq = a[r, p], a[r, q]
                            a[r, p] = a[p, r] = c * arp - s * arq
                            a[r, q] = a[q, r] = s * arp + c * arq
                    if out_v_flat is not None:
                        for r in range(n):
                            ro = r * n
                            vrp, vrq = out_v_flat[ro + p], out_v_flat[ro + q]
                            out_v_flat[ro + p], out_v_flat[ro + q] = c * vrp - s * vrq, s * vrp + c * vrq
            if max_off <= eps:
                break
    for i in range(n):
        out_eigs[i] = a[i, i]
    if not np.all(np.isfinite(out_eigs[:n])):
        out_eigs[:n] = 0.0
        if out_v_flat is not None:
            _write_eye(out_v_flat, n)
        return 0
    for i in range(n - 1):
        best, best_val = i, out_eigs[i]
        for j in range(i + 1, n):
            if (out_eigs[j] < best_val) if ascending else (out_eigs[j] > best_val):
                best, best_val = j, out_eigs[j]
        if best != i:
            out_eigs[best], out_eigs[i] = out_eigs[i], best_val
            if out_v_flat is not None:
                for r in range(n):
                    ro = r * n
                    out_v_flat[ro + i], out_v_flat[ro + best] = out_v_flat[ro + best], out_v_flat[ro + i]
    return 1

@njit(nogil=True, cache=True)
def project_to_so3(m9: np.ndarray, off: int, out9: np.ndarray, out_off: int) -> bool:
    if np.all(np.isfinite(m9[off : off + 9])):
        m = np.empty((3, 3), np.float64)
        for r in range(3):
            for c in range(3):
                m[r, c] = np.float64(m9[off + r * 3 + c])
        mtm = np.ascontiguousarray(np.dot(m.T, m)).ravel()
        eigs, work_a, v9 = np.empty(3), np.empty(9), np.empty(9)
        if cyclic_jacobi_symmetric(3, mtm, 0, eigs, work_a, v9, False, 20) != 0:
            vt = np.ascontiguousarray(v9.reshape((3, 3)).T)
            if (vt[0, 0] * (vt[1, 1] * vt[2, 2] - vt[1, 2] * vt[2, 1]) - vt[0, 1] * (vt[1, 0] * vt[2, 2] - vt[1, 2] * vt[2, 0]) + vt[0, 2] * (vt[1, 0] * vt[2, 1] - vt[1, 1] * vt[2, 0])) < 0.0:
                vt[2] = -vt[2]
            s0, s1 = math.sqrt(max(0.0, eigs[0])), math.sqrt(max(0.0, eigs[1]))
            if s0 > 1e-9 and s1 > 1e-9:
                u0 = np.dot(m, vt[0]) / s0
                n0 = math.sqrt(np.dot(u0, u0))
                if n0 > 1e-9:
                    u0 /= n0
                    u1 = np.dot(m, vt[1]) / s1
                    u1 -= np.dot(u0, u1) * u0
                    n1 = math.sqrt(np.dot(u1, u1))
                    if n1 > 1e-9:
                        u1 /= n1
                        u2 = np.array((u0[1] * u1[2] - u0[2] * u1[1], u0[2] * u1[0] - u0[0] * u1[2], u0[0] * u1[1] - u0[1] * u1[0]))
                        for r in range(3):
                            for c in range(3):
                                out9[out_off + r * 3 + c] = u0[r] * vt[0, c] + u1[r] * vt[1, c] + u2[r] * vt[2, c]
                        return True
    _write_eye(out9, 3, out_off)
    return False

@njit(nogil=True, cache=True, inline="always")
def _finite_prefix(values: np.ndarray, size: int) -> bool:
    for i in range(size):
        if not math.isfinite(values[i]):
            return False
    return True


@njit(nogil=True, cache=True)
def solve_spd_cholesky(n: int, a_flat: np.ndarray, b: np.ndarray, x_out: np.ndarray, l_flat: np.ndarray, reg_eps: float = 1e-12) -> bool:
    nn = n * n
    if n <= 0 or not math.isfinite(reg_eps) or reg_eps <= 0.0 or a_flat.size < nn or b.size < n or x_out.size < n or l_flat.size < nn:
        return False
    if _finite_prefix(b, n) and _finite_prefix(a_flat, nn):
        l_flat[:nn] = 0.0
        a, l_mat, sqrt_reg, ok = a_flat[:nn].reshape((n, n)), l_flat[:nn].reshape((n, n)), math.sqrt(reg_eps), True
        for i in range(n):
            d = np.float64(a[i, i]) - np.dot(l_mat[i, :i], l_mat[i, :i])
            l_ii = math.sqrt(d) if d > reg_eps else sqrt_reg
            if not math.isfinite(d + l_ii) or l_ii <= 0.0:
                ok = False
                break
            l_mat[i, i], inv_l = l_ii, 1.0 / l_ii
            for j in range(i + 1, n):
                l_ji = (0.5 * (np.float64(a[j, i]) + np.float64(a[i, j])) - np.dot(l_mat[j, :i], l_mat[i, :i])) * inv_l
                if not math.isfinite(l_ji):
                    ok = False
                    break
                l_mat[j, i] = l_ji
            if not ok:
                break
        if ok:
            for i in range(n):
                x_out[i] = (np.float64(b[i]) - np.dot(l_mat[i, :i], x_out[:i])) / l_mat[i, i]
            for i in range(n - 1, -1, -1):
                s = np.float64(x_out[i])
                for k in range(i + 1, n):
                    s -= l_mat[k, i] * np.float64(x_out[k])
                x_out[i] = s / l_mat[i, i]
            if _finite_prefix(x_out, n):
                return True
    x_out[:n] = 0.0
    return False

@njit(nogil=True, cache=True)
def invert_spd_diag_from_cholesky(n: int, l_flat: np.ndarray, out_diag: np.ndarray, scratch: np.ndarray) -> None:
    l_mat = l_flat[: n * n].reshape((n, n))
    for k in range(n):
        norm2 = 0.0
        for i in range(k, n):
            zi = ((1.0 if i == k else 0.0) - np.dot(l_mat[i, k:i], scratch[k:i])) / l_mat[i, i]
            scratch[i] = zi
            norm2 += zi * zi
        out_diag[k] = norm2

@njit(nogil=True, cache=True)
def _damp2_exact_forward(x2: np.ndarray, t: np.ndarray, tau_s: float, zeta: float, gap_reset_s: float, out2: np.ndarray) -> None:
    n, d = x2.shape
    if n <= 0 or d <= 0:
        return
    if tau_s <= 1e-6 or n == 1:
        for k in range(n):
            for c in range(d):
                out2[k, c] = np.float64(x2[k, c])
        return
    wn, sig, under = 1.0 / tau_s, zeta / tau_s, zeta < 0.999
    wn2, wd = wn * wn, wn * math.sqrt(max(1e-8, 1.0 - zeta * zeta)) if under else 0.0
    y, v = np.empty(d, np.float64), np.zeros(d, np.float64)
    for c in range(d):
        x0 = np.float64(x2[0, c])
        y[c] = x0
        out2[0, c] = x0
    for k in range(n - 1):
        dt = np.float64(t[k + 1]) - np.float64(t[k])
        if dt <= 0.0 or dt > gap_reset_s:
            for c in range(d):
                xn = np.float64(x2[k + 1, c])
                y[c], v[c], out2[k + 1, c] = xn, 0.0, xn
            continue
        dt_c = min(gap_reset_s, max(1e-6, dt))
        if under:
            ex, cd, sd = math.exp(-sig * dt_c), math.cos(wd * dt_c), math.sin(wd * dt_c)
            c_ee, c_ev, c_ve, c_vv = ex * (cd + (sig / wd) * sd), ex * (sd / wd), ex * ((-sig * sig / wd - wd) * sd), ex * (cd - (sig / wd) * sd)
        else:
            ex = math.exp(-wn * dt_c)
            c_ee, c_ev, c_ve, c_vv = ex * (1.0 + wn * dt_c), ex * dt_c, ex * (-wn2 * dt_c), ex * (1.0 - wn * dt_c)
        for c in range(d):
            uk = 0.5 * (np.float64(x2[k, c]) + np.float64(x2[k + 1, c]))
            e0 = y[c] - uk
            y_new = uk + c_ee * e0 + c_ev * v[c]
            v[c], y[c], out2[k + 1, c] = c_ve * e0 + c_vv * v[c], y_new, y_new

@njit(nogil=True, cache=True)
def zp_filtfilt_exact(x: np.ndarray, n: int, d: int, t: np.ndarray, tau_s: float, zeta: float, gap_reset_s: float, out: np.ndarray) -> None:
    if n <= 0 or d <= 0:
        return
    x2, o2 = x.ravel()[: n * d].reshape((n, d)), out.ravel()[: n * d].reshape((n, d))
    if n < 4 or tau_s <= 1e-6:
        for i in range(n):
            for c in range(d):
                o2[i, c] = np.float64(x2[i, c])
        return
    dts = np.empty(n - 1, np.float64)
    for i in range(n - 1):
        dts[i] = max(1e-4, np.float64(t[i + 1]) - np.float64(t[i]))
    pad = min(n - 1, max(1, int(math.floor(3.0 * tau_s / np.median(dts) + 0.5))))
    n_ext = n + 2 * pad
    t_ext, x_ext, fwd = np.empty(n_ext, np.float64), np.empty((n_ext, d), np.float64), np.empty((n_ext, d), np.float64)
    for i in range(n):
        t_ext[pad + i] = np.float64(t[i])
        for c in range(d):
            x_ext[pad + i, c] = np.float64(x2[i, c])
    for i in range(pad):
        t_ext[i] = 2.0 * t_ext[pad] - t_ext[pad + pad - i]
        t_ext[pad + n + i] = 2.0 * t_ext[pad + n - 1] - t_ext[pad + n - 2 - i]
        for c in range(d):
            x_ext[i, c] = 2.0 * x_ext[pad, c] - x_ext[pad + pad - i, c]
            x_ext[pad + n + i, c] = 2.0 * x_ext[pad + n - 1, c] - x_ext[pad + n - 2 - i, c]
    _damp2_exact_forward(x_ext, t_ext, tau_s, zeta, gap_reset_s, fwd)
    _damp2_exact_forward(fwd[::-1], -t_ext[::-1], tau_s, zeta, gap_reset_s, x_ext)
    for i in range(n):
        for c in range(d):
            o2[i, c] = x_ext[n_ext - 1 - (pad + i), c]

@njit(nogil=True, cache=True)
def zp_filtfilt_quat(q_flat: np.ndarray, n: int, stride: int, off: int, t: np.ndarray, tau_s: float, gap_reset_s: float, out_q: np.ndarray, out_stride: int, out_off: int) -> None:
    if n <= 0:
        return
    q1, o1, qa, qf = q_flat.ravel(), out_q.ravel(), np.empty((n, 4), np.float64), np.empty((n, 4), np.float64)
    for i in range(n):
        s = i * stride + off
        qw, qx, qy, qz = np.float64(q1[s]), np.float64(q1[s + 1]), np.float64(q1[s + 2]), np.float64(q1[s + 3])
        nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        qw, qx, qy, qz = (qw / nrm, qx / nrm, qy / nrm, qz / nrm) if nrm > 1e-12 else (1.0, 0.0, 0.0, 0.0)
        if i > 0 and qa[i - 1, 0] * qw + qa[i - 1, 1] * qx + qa[i - 1, 2] * qy + qa[i - 1, 3] * qz < 0.0:
            qw, qx, qy, qz = -qw, -qx, -qy, -qz
        qa[i, 0], qa[i, 1], qa[i, 2], qa[i, 3] = qw, qx, qy, qz
    zp_filtfilt_exact(qa, n, 4, t, tau_s, DEFAULT_ZETA, gap_reset_s, qf)
    for i in range(n):
        qw, qx, qy, qz = qf[i, 0], qf[i, 1], qf[i, 2], qf[i, 3]
        nrm, d = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), i * out_stride + out_off
        o1[d], o1[d + 1], o1[d + 2], o1[d + 3] = (qw / nrm, qx / nrm, qy / nrm, qz / nrm) if nrm > 1e-12 else (1.0, 0.0, 0.0, 0.0)

@njit(nogil=True, cache=True)
def central_diff1_non_uniform(y: np.ndarray, n: int, d: int, t: np.ndarray, gap_reset_s: float, out_d1: np.ndarray) -> None:
    if n <= 0 or d <= 0:
        return
    y2, o2 = y.ravel()[: n * d].reshape((n, d)), out_d1.ravel()[: n * d].reshape((n, d))
    o2[:] = 0.0
    if n == 1:
        return
    dt0 = np.float64(t[1]) - np.float64(t[0])
    if 0.0 < dt0 <= gap_reset_s:
        d0 = max(dt0, 1e-4)
        for c in range(d):
            o2[0, c] = (np.float64(y2[1, c]) - np.float64(y2[0, c])) / d0
    dtn = np.float64(t[n - 1]) - np.float64(t[n - 2])
    if 0.0 < dtn <= gap_reset_s:
        dn = max(dtn, 1e-4)
        for c in range(d):
            o2[n - 1, c] = (np.float64(y2[n - 1, c]) - np.float64(y2[n - 2, c])) / dn
    for i in range(1, n - 1):
        dt1, dt2 = np.float64(t[i]) - np.float64(t[i - 1]), np.float64(t[i + 1]) - np.float64(t[i])
        ok1, ok2 = 0.0 < dt1 <= gap_reset_s, 0.0 < dt2 <= gap_reset_s
        if ok1 and ok2:
            h1, h2 = max(dt1, 1e-4), max(dt2, 1e-4)
            c0, c1, c2 = -h2 / (h1 * (h1 + h2)), (h2 - h1) / (h1 * h2), h1 / (h2 * (h1 + h2))
            for c in range(d):
                o2[i, c] = c0 * np.float64(y2[i - 1, c]) + c1 * np.float64(y2[i, c]) + c2 * np.float64(y2[i + 1, c])
        elif ok2:
            d2 = max(dt2, 1e-4)
            for c in range(d):
                o2[i, c] = (np.float64(y2[i + 1, c]) - np.float64(y2[i, c])) / d2
        elif ok1:
            d1 = max(dt1, 1e-4)
            for c in range(d):
                o2[i, c] = (np.float64(y2[i, c]) - np.float64(y2[i - 1, c])) / d1

@njit(nogil=True, cache=True)
def central_diff2_non_uniform(y: np.ndarray, n: int, d: int, t: np.ndarray, gap_reset_s: float, out_d2: np.ndarray) -> None:
    if n <= 0 or d <= 0:
        return
    y2, o2 = y.ravel()[: n * d].reshape((n, d)), out_d2.ravel()[: n * d].reshape((n, d))
    o2[:] = 0.0
    if n < 3:
        return
    for i in range(1, n - 1):
        dt1, dt2 = np.float64(t[i]) - np.float64(t[i - 1]), np.float64(t[i + 1]) - np.float64(t[i])
        if 0.0 < dt1 <= gap_reset_s and 0.0 < dt2 <= gap_reset_s:
            h1, h2 = max(dt1, 1e-4), max(dt2, 1e-4)
            inv1, inv2, invs = 1.0 / h1, 1.0 / h2, 2.0 / (h1 + h2)
            for c in range(d):
                y0 = np.float64(y2[i, c])
                o2[i, c] = ((np.float64(y2[i + 1, c]) - y0) * inv2 - (y0 - np.float64(y2[i - 1, c])) * inv1) * invs
    if 0.0 < (np.float64(t[1]) - np.float64(t[0])) <= gap_reset_s:
        o2[0] = o2[1]
    if 0.0 < (np.float64(t[n - 1]) - np.float64(t[n - 2])) <= gap_reset_s:
        o2[n - 1] = o2[n - 2]

@njit(nogil=True, cache=True)
def zp_svf4_and_accel(x: np.ndarray, n: int, d: int, t: np.ndarray, fc_hz: float, gap_reset_s: float, out_filt: np.ndarray | None, out_d2: np.ndarray | None) -> None:
    if n <= 0 or d <= 0 or (out_filt is None and out_d2 is None):
        return
    tau_s, pass1 = 1.0 / (2.0 * math.pi * fc_hz), np.empty(n * d, np.float64)
    zp_filtfilt_exact(x, n, d, t, tau_s, 1.0, gap_reset_s, pass1)
    filt = out_filt if out_filt is not None else np.empty(n * d, np.float64)
    zp_filtfilt_exact(pass1, n, d, t, tau_s, 1.0, gap_reset_s, filt)
    if out_d2 is not None:
        central_diff2_non_uniform(filt, n, d, t, gap_reset_s, out_d2)
