"""Numba @njit(nogil=True, cache=True) math kernels matching SlimeVR-Server IkMath (Wave 3).

Quaternions use canonical [w, x, y, z]; mat3 uses flat row-major float64[9].
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from numba.extending import register_jitable

from shark_py.slimevr.math_quat import hmd_yaw_rad, wrap_deg, wrap_rad

DEG_TO_RAD, RAD_TO_DEG = math.pi / 180.0, 180.0 / math.pi
DEFAULT_ZETA, DEFAULT_GAP_RESET_S, DEFAULT_SVF4_FC_HZ = 0.7071067811865476, 0.15, 4.2

@njit(nogil=True, cache=True)
def is_finite_xyz(x: float, y: float, z: float) -> bool:
    return math.isfinite(x) and math.isfinite(y) and math.isfinite(z)

@njit(nogil=True, cache=True)
def is_finite_quat(qw: float, qx: float, qy: float, qz: float, min_norm_sq: float = 1e-24) -> bool:
    n2 = qw * qw + qx * qx + qy * qy + qz * qz
    return math.isfinite(n2) and n2 > min_norm_sq

@njit(nogil=True, cache=True)
def quat_to_mat3_wxyz(qw: float, qx: float, qy: float, qz: float, out9: np.ndarray, out_off: int = 0) -> None:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    inv = (1.0 / n) if (math.isfinite(n) and n > 1e-12) else 1.0
    nx, ny, nz, nw = qx * inv, qy * inv, qz * inv, qw * inv
    xx, yy, zz = nx * nx, ny * ny, nz * nz
    xy, xz, yz = nx * ny, nx * nz, ny * nz
    xw, yw, zw = nx * nw, ny * nw, nz * nw
    out9[out_off + 0] = 1.0 - 2.0 * (yy + zz)
    out9[out_off + 1] = 2.0 * (xy - zw)
    out9[out_off + 2] = 2.0 * (xz + yw)
    out9[out_off + 3] = 2.0 * (xy + zw)
    out9[out_off + 4] = 1.0 - 2.0 * (xx + zz)
    out9[out_off + 5] = 2.0 * (yz - xw)
    out9[out_off + 6] = 2.0 * (xz - yw)
    out9[out_off + 7] = 2.0 * (yz + xw)
    out9[out_off + 8] = 1.0 - 2.0 * (xx + yy)

@njit(nogil=True, cache=True)
def mat3_to_quat_wxyz(m9: np.ndarray, off: int = 0) -> tuple[float, float, float, float]:
    m0, m1, m2 = np.float64(m9[off + 0]), np.float64(m9[off + 1]), np.float64(m9[off + 2])
    m3, m4, m5 = np.float64(m9[off + 3]), np.float64(m9[off + 4]), np.float64(m9[off + 5])
    m6, m7, m8 = np.float64(m9[off + 6]), np.float64(m9[off + 7]), np.float64(m9[off + 8])
    tr = m0 + m4 + m8
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m7 - m5) / s, (m2 - m6) / s, (m3 - m1) / s
    elif m0 > m4 and m0 > m8:
        s = math.sqrt(1.0 + m0 - m4 - m8) * 2.0
        w, x, y, z = (m7 - m5) / s, 0.25 * s, (m1 + m3) / s, (m2 + m6) / s
    elif m4 > m8:
        s = math.sqrt(1.0 + m4 - m0 - m8) * 2.0
        w, x, y, z = (m2 - m6) / s, (m1 + m3) / s, 0.25 * s, (m5 + m7) / s
    else:
        s = math.sqrt(1.0 + m8 - m0 - m4) * 2.0
        w, x, y, z = (m3 - m1) / s, (m2 + m6) / s, (m5 + m7) / s, 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if (not math.isfinite(n)) or n <= 1e-12:
        return 1.0, 0.0, 0.0, 0.0
    inv = 1.0 / n
    return w * inv, x * inv, y * inv, z * inv

@njit(nogil=True, cache=True)
def hmd_yaw_rad_from_mat3(r9: np.ndarray, off: int = 0) -> float:
    fx, fz, ux, uz = -np.float64(r9[off + 2]), -np.float64(r9[off + 8]), np.float64(r9[off + 1]), np.float64(r9[off + 7])
    yf = math.atan2(-fx, -fz)
    yb = math.atan2(ux, uz) if (-np.float64(r9[off + 5]) > 0.0) else math.atan2(-ux, -uz)
    return wrap_rad(yf if math.hypot(fx, fz) >= 0.25 else yb)

@njit(nogil=True, cache=True)
def vertical_yaw_rad_from_mat3(r9: np.ndarray, off: int = 0) -> float:
    s = np.float64(r9[off + 2]) - np.float64(r9[off + 6])
    c = np.float64(r9[off + 0]) + np.float64(r9[off + 8])
    if (not math.isfinite(s)) or (not math.isfinite(c)) or (s * s + c * c < 1e-12):
        return 0.0
    return math.atan2(s, c)

@njit(nogil=True, cache=True)
def vertical_yaw_deg_from_mat3(r9: np.ndarray, off: int = 0) -> float:
    return vertical_yaw_rad_from_mat3(r9, off) * RAD_TO_DEG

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
def _cyclic_jacobi_symmetric_impl(n: int, a_flat: np.ndarray, a_off: int, out_eigs: np.ndarray, work_a: np.ndarray, out_v_flat: np.ndarray | None, ascending: bool, max_sweeps: int) -> int:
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


@register_jitable
def cyclic_jacobi_symmetric(n: int, a_flat: np.ndarray, a_off: int, out_eigs: np.ndarray, work_a: np.ndarray, out_v_flat: np.ndarray | None, ascending: bool = True, max_sweeps: int = 20) -> int:
    return _cyclic_jacobi_symmetric_impl(int(n), a_flat, int(a_off), out_eigs, work_a, out_v_flat, bool(ascending), int(max_sweeps))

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
def _solve_from_cholesky_in_place_impl(n: int, l_flat: np.ndarray, b: np.ndarray, x_out: np.ndarray) -> bool:
    nn = n * n
    if n <= 0 or l_flat.size < nn or b.size < n or x_out.size < n:
        return False
    # Forward substitution: L * y = b (store y in x_out temporarily)
    for i in range(n):
        i_off = i * n
        s = np.float64(b[i])
        for k in range(i):
            s -= np.float64(l_flat[i_off + k]) * np.float64(x_out[k])
        diag = np.float64(l_flat[i_off + i])
        if (not math.isfinite(diag)) or diag <= 0.0:
            x_out[:n] = 0.0
            return False
        y_i = s / diag
        if not math.isfinite(y_i):
            x_out[:n] = 0.0
            return False
        x_out[i] = y_i
    # Backward substitution: L^T * x = y
    for i in range(n - 1, -1, -1):
        s = np.float64(x_out[i])
        for k in range(i + 1, n):
            s -= np.float64(l_flat[k * n + i]) * np.float64(x_out[k])
        x_i = s / np.float64(l_flat[i * n + i])
        if not math.isfinite(x_i):
            x_out[:n] = 0.0
            return False
        x_out[i] = x_i
    return True


@register_jitable
def solve_from_cholesky_in_place(n: int, l_flat: np.ndarray, b: np.ndarray, x_out: np.ndarray) -> bool:
    return _solve_from_cholesky_in_place_impl(int(n), l_flat, b, x_out)


@njit(nogil=True, cache=True)
def _solve_spd_cholesky_impl(n: int, a_flat: np.ndarray, b: np.ndarray, x_out: np.ndarray, l_flat: np.ndarray, reg_eps: float, strict_spd: bool) -> bool:
    nn = n * n
    if n <= 0 or not math.isfinite(reg_eps) or reg_eps <= 0.0 or a_flat.size < nn or b.size < n or x_out.size < n or l_flat.size < nn:
        return False
    if _finite_prefix(b, n) and _finite_prefix(a_flat, nn):
        l_flat[:nn] = 0.0
        sqrt_reg, ok = math.sqrt(reg_eps), True
        for i in range(n):
            i_off = i * n
            diag_sum = 0.0
            for k in range(i):
                l_ik = np.float64(l_flat[i_off + k])
                diag_sum += l_ik * l_ik
            d = np.float64(a_flat[i_off + i]) - diag_sum
            if (not math.isfinite(d)) or (strict_spd and d <= reg_eps):
                ok = False
                break
            l_ii = math.sqrt(d) if d > reg_eps else sqrt_reg
            if not math.isfinite(l_ii) or l_ii <= 0.0:
                ok = False
                break
            l_flat[i_off + i] = l_ii
            inv_l = 1.0 / l_ii
            for j in range(i + 1, n):
                j_off = j * n
                s = 0.0
                for k in range(i):
                    s += np.float64(l_flat[j_off + k]) * np.float64(l_flat[i_off + k])
                a_ji = 0.5 * (np.float64(a_flat[j_off + i]) + np.float64(a_flat[i_off + j]))
                l_ji = (a_ji - s) * inv_l
                if not math.isfinite(l_ji):
                    ok = False
                    break
                l_flat[j_off + i] = l_ji
            if not ok:
                break
        if ok:
            return solve_from_cholesky_in_place(n, l_flat, b, x_out)
    x_out[:n] = 0.0
    return False


@register_jitable
def solve_spd_cholesky(n: int, a_flat: np.ndarray, b: np.ndarray, x_out: np.ndarray, l_flat: np.ndarray, reg_eps: float = 1e-12, strict_spd: bool = False) -> bool:
    return _solve_spd_cholesky_impl(int(n), a_flat, b, x_out, l_flat, float(reg_eps), bool(strict_spd))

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
def zp_filtfilt_quat_with_scratch(q_flat: np.ndarray, n: int, stride: int, off: int, t: np.ndarray, tau_s: float, gap_reset_s: float, out_q: np.ndarray, out_stride: int, out_off: int, qa: np.ndarray, qf: np.ndarray) -> None:
    if n <= 0:
        return
    q1, o1 = q_flat.ravel(), out_q.ravel()
    for i in range(n):
        s = i * stride + off
        qw, qx, qy, qz = np.float64(q1[s]), np.float64(q1[s + 1]), np.float64(q1[s + 2]), np.float64(q1[s + 3])
        nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if math.isfinite(nrm) and nrm > 1e-12:
            inv = 1.0 / nrm
            qw, qx, qy, qz = qw * inv, qx * inv, qy * inv, qz * inv
        else:
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        if i > 0 and qa[i - 1, 0] * qw + qa[i - 1, 1] * qx + qa[i - 1, 2] * qy + qa[i - 1, 3] * qz < 0.0:
            qw, qx, qy, qz = -qw, -qx, -qy, -qz
        qa[i, 0], qa[i, 1], qa[i, 2], qa[i, 3] = qw, qx, qy, qz
    zp_filtfilt_exact(qa, n, 4, t, tau_s, DEFAULT_ZETA, gap_reset_s, qf)
    for i in range(n):
        qw, qx, qy, qz = qf[i, 0], qf[i, 1], qf[i, 2], qf[i, 3]
        nrm, d = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), i * out_stride + out_off
        if math.isfinite(nrm) and nrm > 1e-12:
            inv = 1.0 / nrm
            o1[d], o1[d + 1], o1[d + 2], o1[d + 3] = qw * inv, qx * inv, qy * inv, qz * inv
        else:
            o1[d], o1[d + 1], o1[d + 2], o1[d + 3] = 1.0, 0.0, 0.0, 0.0

@njit(nogil=True, cache=True)
def zp_filtfilt_quat(q_flat: np.ndarray, n: int, stride: int, off: int, t: np.ndarray, tau_s: float, gap_reset_s: float, out_q: np.ndarray, out_stride: int, out_off: int) -> None:
    if n <= 0:
        return
    qa, qf = np.empty((n, 4), np.float64), np.empty((n, 4), np.float64)
    zp_filtfilt_quat_with_scratch(q_flat, n, stride, off, t, tau_s, gap_reset_s, out_q, out_stride, out_off, qa, qf)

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


@njit(nogil=True, cache=True)
def sort_in_place(buf: np.ndarray, count: int) -> None:
    if count <= 1:
        return
    if count <= 64:
        for i in range(1, count):
            key = buf[i]
            j = i - 1
            while j >= 0 and buf[j] > key:
                buf[j + 1] = buf[j]
                j -= 1
            buf[j + 1] = key
    else:
        for start in range((count >> 1) - 1, -1, -1):
            root = start
            while True:
                child = (root << 1) + 1
                if child >= count:
                    break
                if child + 1 < count and buf[child] < buf[child + 1]:
                    child += 1
                if buf[root] < buf[child]:
                    tmp = buf[root]
                    buf[root] = buf[child]
                    buf[child] = tmp
                    root = child
                else:
                    break
        for end in range(count - 1, 0, -1):
            tmp = buf[end]
            buf[end] = buf[0]
            buf[0] = tmp
            root = 0
            while True:
                child = (root << 1) + 1
                if child >= end:
                    break
                if child + 1 < end and buf[child] < buf[child + 1]:
                    child += 1
                if buf[root] < buf[child]:
                    t2 = buf[root]
                    buf[root] = buf[child]
                    buf[child] = t2
                    root = child
                else:
                    break


@njit(nogil=True, cache=True)
def percentile_sorted(sorted_arr: np.ndarray, count: int, pct: float) -> float:
    if count <= 0:
        return 0.0
    if count == 1:
        return float(sorted_arr[0])
    pos = (pct / 100.0) * (count - 1)
    lo = int(pos)
    if lo < 0:
        lo = 0
    elif lo >= count:
        lo = count - 1
    hi = count - 1 if (lo + 1) >= count else (lo + 1)
    frac = pos - lo
    return float(sorted_arr[lo]) * (1.0 - frac) + float(sorted_arr[hi]) * frac


@njit(nogil=True, cache=True)
def median_in_place(buf: np.ndarray, count: int) -> float:
    if count <= 0:
        return 0.0
    if count == 1:
        return float(buf[0])
    sort_in_place(buf, count)
    mid = count >> 1
    if (count & 1) == 1:
        return float(buf[mid])
    return 0.5 * (float(buf[mid - 1]) + float(buf[mid]))


@njit(nogil=True, cache=True)
def median_small(vals: np.ndarray, count: int) -> float:
    if count <= 0:
        return 0.0
    if count == 1:
        return float(vals[0])
    tmp = np.empty(count, np.float64)
    for i in range(count):
        tmp[i] = np.float64(vals[i])
    return median_in_place(tmp, count)


@njit(nogil=True, cache=True)
def so3_exp(wx: float, wy: float, wz: float, out9: np.ndarray, out_off: int = 0) -> None:
    th2 = wx * wx + wy * wy + wz * wz
    if (not math.isfinite(wx)) or (not math.isfinite(wy)) or (not math.isfinite(wz)) or (not math.isfinite(th2)):
        out9[out_off + 0] = 1.0
        out9[out_off + 1] = 0.0
        out9[out_off + 2] = 0.0
        out9[out_off + 3] = 0.0
        out9[out_off + 4] = 1.0
        out9[out_off + 5] = 0.0
        out9[out_off + 6] = 0.0
        out9[out_off + 7] = 0.0
        out9[out_off + 8] = 1.0
        return
    th = math.sqrt(th2)
    if th < 1e-6:
        a = 1.0 - th2 / 6.0
        b = 0.5 - th2 / 24.0
    else:
        a = math.sin(th) / th
        b = (1.0 - math.cos(th)) / th2
    xx = wx * wx
    yy = wy * wy
    zz = wz * wz
    xy = wx * wy
    xz = wx * wz
    yz = wy * wz
    out9[out_off + 0] = 1.0 - b * (yy + zz)
    out9[out_off + 1] = -a * wz + b * xy
    out9[out_off + 2] = a * wy + b * xz
    out9[out_off + 3] = a * wz + b * xy
    out9[out_off + 4] = 1.0 - b * (xx + zz)
    out9[out_off + 5] = -a * wx + b * yz
    out9[out_off + 6] = -a * wy + b * xz
    out9[out_off + 7] = a * wx + b * yz
    out9[out_off + 8] = 1.0 - b * (xx + yy)


@njit(nogil=True, cache=True)
def so3_log(r9: np.ndarray, r_off: int, out3: np.ndarray, out_off: int = 0) -> None:
    r0 = np.float64(r9[r_off + 0])
    r1 = np.float64(r9[r_off + 1])
    r2 = np.float64(r9[r_off + 2])
    r3 = np.float64(r9[r_off + 3])
    r4 = np.float64(r9[r_off + 4])
    r5 = np.float64(r9[r_off + 5])
    r6 = np.float64(r9[r_off + 6])
    r7 = np.float64(r9[r_off + 7])
    r8 = np.float64(r9[r_off + 8])
    vx = r7 - r5
    vy = r2 - r6
    vz = r3 - r1
    wn = math.sqrt(vx * vx + vy * vy + vz * vz)
    tr = r0 + r4 + r8
    th = math.atan2(0.5 * wn, 0.5 * (tr - 1.0))
    if not math.isfinite(th):
        out3[out_off + 0] = 0.0
        out3[out_off + 1] = 0.0
        out3[out_off + 2] = 0.0
        return
    if th < 1e-5:
        scale = 0.5 + (th * th) / 12.0
        out3[out_off + 0] = scale * vx
        out3[out_off + 1] = scale * vy
        out3[out_off + 2] = scale * vz
        return
    if th < math.pi - 1e-3 and wn > 1e-12:
        scale = th / wn
        out3[out_off + 0] = scale * vx
        out3[out_off + 1] = scale * vy
        out3[out_off + 2] = scale * vz
        return
    # Near-pi branch: extract unit axis from largest column of 0.5 * (R + R^T) + I
    d0 = r0 + 1.0
    d1 = r4 + 1.0
    d2 = r8 + 1.0
    s01 = 0.5 * (r1 + r3)
    s02 = 0.5 * (r2 + r6)
    s12 = 0.5 * (r5 + r7)
    if d0 >= d1 and d0 >= d2:
        ax, ay, az = d0, s01, s02
    elif d1 >= d2:
        ax, ay, az = s01, d1, s12
    else:
        ax, ay, az = s02, s12, d2
    an = math.sqrt(ax * ax + ay * ay + az * az)
    if an > 1e-12:
        ax /= an
        ay /= an
        az /= an
        if wn > 1e-12 and (ax * vx + ay * vy + az * vz < 0.0):
            ax = -ax
            ay = -ay
            az = -az
        out3[out_off + 0] = th * ax
        out3[out_off + 1] = th * ay
        out3[out_off + 2] = th * az
    else:
        out3[out_off + 0] = 0.0
        out3[out_off + 1] = th
        out3[out_off + 2] = 0.0


@njit(nogil=True, cache=True)
def rot_y_mat3(rad: float, out9: np.ndarray, out_off: int = 0) -> None:
    c = math.cos(rad)
    s = math.sin(rad)
    out9[out_off + 0] = c
    out9[out_off + 1] = 0.0
    out9[out_off + 2] = s
    out9[out_off + 3] = 0.0
    out9[out_off + 4] = 1.0
    out9[out_off + 5] = 0.0
    out9[out_off + 6] = -s
    out9[out_off + 7] = 0.0
    out9[out_off + 8] = c


@njit(nogil=True, cache=True)
def swing_twist_yxz(r9: np.ndarray, r_off: int, out_tilt_xz2: np.ndarray, out_off: int = 0) -> float:
    r0 = np.float64(r9[r_off + 0])
    r1 = np.float64(r9[r_off + 1])
    r2 = np.float64(r9[r_off + 2])
    r3 = np.float64(r9[r_off + 3])
    r4 = np.float64(r9[r_off + 4])
    r5 = np.float64(r9[r_off + 5])
    r6 = np.float64(r9[r_off + 6])
    r7 = np.float64(r9[r_off + 7])
    r8 = np.float64(r9[r_off + 8])
    if (
        (not math.isfinite(r0))
        or (not math.isfinite(r1))
        or (not math.isfinite(r2))
        or (not math.isfinite(r3))
        or (not math.isfinite(r4))
        or (not math.isfinite(r5))
        or (not math.isfinite(r6))
        or (not math.isfinite(r7))
        or (not math.isfinite(r8))
    ):
        out_tilt_xz2[out_off + 0] = 0.0
        out_tilt_xz2[out_off + 1] = 0.0
        return 0.0
    gamma_raw = vertical_yaw_rad_from_mat3(r9, r_off)
    gamma = gamma_raw if math.isfinite(gamma_raw) else 0.0
    c = math.cos(gamma)
    s = math.sin(gamma)
    # Q = R_y(-gamma) * R = exp([d_x, 0, d_z]_x)
    q0 = c * r0 - s * r6
    q1 = c * r1 - s * r7
    q2 = c * r2 - s * r8
    q6 = s * r0 + c * r6
    q7 = s * r1 + c * r7
    q8 = s * r2 + c * r8
    vx = q7 - r5
    vy = q2 - q6
    vz = r3 - q1
    wn = math.sqrt(vx * vx + vy * vy + vz * vz)
    th = math.atan2(0.5 * wn, 0.5 * (q0 + r4 + q8 - 1.0))
    if not math.isfinite(th):
        out_tilt_xz2[out_off + 0] = 0.0
        out_tilt_xz2[out_off + 1] = 0.0
        return gamma
    if th < 1e-5:
        scale = 0.5 + (th * th) / 12.0
        dx = scale * vx
        dz = scale * vz
    elif th < math.pi - 1e-3 and wn > 1e-12:
        scale = th / wn
        dx = scale * vx
        dz = scale * vz
    else:
        d0 = q0 + 1.0
        d1 = r4 + 1.0
        d2 = q8 + 1.0
        s01 = 0.5 * (q1 + r3)
        s02 = 0.5 * (q2 + q6)
        s12 = 0.5 * (r5 + q7)
        if d0 >= d1 and d0 >= d2:
            ax, ay, az = d0, s01, s02
        elif d1 >= d2:
            ax, ay, az = s01, d1, s12
        else:
            ax, ay, az = s02, s12, d2
        an = math.sqrt(ax * ax + ay * ay + az * az)
        if an > 1e-12:
            ax /= an
            az /= an
            if wn > 1e-12 and (ax * vx + (ay / an) * vy + az * vz < 0.0):
                ax = -ax
                az = -az
            dx = th * ax
            dz = th * az
        else:
            dx = th
            dz = 0.0
    out_tilt_xz2[out_off + 0] = dx if math.isfinite(dx) else 0.0
    out_tilt_xz2[out_off + 1] = dz if math.isfinite(dz) else 0.0
    return gamma


@njit(nogil=True, cache=True)
def mat3_mul(a: np.ndarray, a_off: int, b: np.ndarray, b_off: int, out9: np.ndarray, out_off: int = 0) -> None:
    a0, a1, a2 = np.float64(a[a_off + 0]), np.float64(a[a_off + 1]), np.float64(a[a_off + 2])
    a3, a4, a5 = np.float64(a[a_off + 3]), np.float64(a[a_off + 4]), np.float64(a[a_off + 5])
    a6, a7, a8 = np.float64(a[a_off + 6]), np.float64(a[a_off + 7]), np.float64(a[a_off + 8])
    b0, b1, b2 = np.float64(b[b_off + 0]), np.float64(b[b_off + 1]), np.float64(b[b_off + 2])
    b3, b4, b5 = np.float64(b[b_off + 3]), np.float64(b[b_off + 4]), np.float64(b[b_off + 5])
    b6, b7, b8 = np.float64(b[b_off + 6]), np.float64(b[b_off + 7]), np.float64(b[b_off + 8])
    out9[out_off + 0] = a0 * b0 + a1 * b3 + a2 * b6
    out9[out_off + 1] = a0 * b1 + a1 * b4 + a2 * b7
    out9[out_off + 2] = a0 * b2 + a1 * b5 + a2 * b8
    out9[out_off + 3] = a3 * b0 + a4 * b3 + a5 * b6
    out9[out_off + 4] = a3 * b1 + a4 * b4 + a5 * b7
    out9[out_off + 5] = a3 * b2 + a4 * b5 + a5 * b8
    out9[out_off + 6] = a6 * b0 + a7 * b3 + a8 * b6
    out9[out_off + 7] = a6 * b1 + a7 * b4 + a8 * b7
    out9[out_off + 8] = a6 * b2 + a7 * b5 + a8 * b8


@njit(nogil=True, cache=True)
def mat3_mul_trans_a(a: np.ndarray, a_off: int, b: np.ndarray, b_off: int, out9: np.ndarray, out_off: int = 0) -> None:
    a0, a1, a2 = np.float64(a[a_off + 0]), np.float64(a[a_off + 1]), np.float64(a[a_off + 2])
    a3, a4, a5 = np.float64(a[a_off + 3]), np.float64(a[a_off + 4]), np.float64(a[a_off + 5])
    a6, a7, a8 = np.float64(a[a_off + 6]), np.float64(a[a_off + 7]), np.float64(a[a_off + 8])
    b0, b1, b2 = np.float64(b[b_off + 0]), np.float64(b[b_off + 1]), np.float64(b[b_off + 2])
    b3, b4, b5 = np.float64(b[b_off + 3]), np.float64(b[b_off + 4]), np.float64(b[b_off + 5])
    b6, b7, b8 = np.float64(b[b_off + 6]), np.float64(b[b_off + 7]), np.float64(b[b_off + 8])
    out9[out_off + 0] = a0 * b0 + a3 * b3 + a6 * b6
    out9[out_off + 1] = a0 * b1 + a3 * b4 + a6 * b7
    out9[out_off + 2] = a0 * b2 + a3 * b5 + a6 * b8
    out9[out_off + 3] = a1 * b0 + a4 * b3 + a7 * b6
    out9[out_off + 4] = a1 * b1 + a4 * b4 + a7 * b7
    out9[out_off + 5] = a1 * b2 + a4 * b5 + a7 * b8
    out9[out_off + 6] = a2 * b0 + a5 * b3 + a8 * b6
    out9[out_off + 7] = a2 * b1 + a5 * b4 + a8 * b7
    out9[out_off + 8] = a2 * b2 + a5 * b5 + a8 * b8


@njit(nogil=True, cache=True)
def mat3_mul_trans_b(a: np.ndarray, a_off: int, b: np.ndarray, b_off: int, out9: np.ndarray, out_off: int = 0) -> None:
    a0, a1, a2 = np.float64(a[a_off + 0]), np.float64(a[a_off + 1]), np.float64(a[a_off + 2])
    a3, a4, a5 = np.float64(a[a_off + 3]), np.float64(a[a_off + 4]), np.float64(a[a_off + 5])
    a6, a7, a8 = np.float64(a[a_off + 6]), np.float64(a[a_off + 7]), np.float64(a[a_off + 8])
    b0, b1, b2 = np.float64(b[b_off + 0]), np.float64(b[b_off + 1]), np.float64(b[b_off + 2])
    b3, b4, b5 = np.float64(b[b_off + 3]), np.float64(b[b_off + 4]), np.float64(b[b_off + 5])
    b6, b7, b8 = np.float64(b[b_off + 6]), np.float64(b[b_off + 7]), np.float64(b[b_off + 8])
    out9[out_off + 0] = a0 * b0 + a1 * b1 + a2 * b2
    out9[out_off + 1] = a0 * b3 + a1 * b4 + a2 * b5
    out9[out_off + 2] = a0 * b6 + a1 * b7 + a2 * b8
    out9[out_off + 3] = a3 * b0 + a4 * b1 + a5 * b2
    out9[out_off + 4] = a3 * b3 + a4 * b4 + a5 * b5
    out9[out_off + 5] = a3 * b6 + a4 * b7 + a5 * b8
    out9[out_off + 6] = a6 * b0 + a7 * b1 + a8 * b2
    out9[out_off + 7] = a6 * b3 + a7 * b4 + a8 * b5
    out9[out_off + 8] = a6 * b6 + a7 * b7 + a8 * b8


@njit(nogil=True, cache=True)
def mat3_mul_vec(r: np.ndarray, r_off: int, vx: float, vy: float, vz: float, out3: np.ndarray, out_off: int = 0) -> None:
    o0 = np.float64(r[r_off + 0]) * vx + np.float64(r[r_off + 1]) * vy + np.float64(r[r_off + 2]) * vz
    o1 = np.float64(r[r_off + 3]) * vx + np.float64(r[r_off + 4]) * vy + np.float64(r[r_off + 5]) * vz
    o2 = np.float64(r[r_off + 6]) * vx + np.float64(r[r_off + 7]) * vy + np.float64(r[r_off + 8]) * vz
    out3[out_off + 0] = o0
    out3[out_off + 1] = o1
    out3[out_off + 2] = o2


@njit(nogil=True, cache=True)
def mat3_mul_trans_vec(r: np.ndarray, r_off: int, vx: float, vy: float, vz: float, out3: np.ndarray, out_off: int = 0) -> None:
    o0 = np.float64(r[r_off + 0]) * vx + np.float64(r[r_off + 3]) * vy + np.float64(r[r_off + 6]) * vz
    o1 = np.float64(r[r_off + 1]) * vx + np.float64(r[r_off + 4]) * vy + np.float64(r[r_off + 7]) * vz
    o2 = np.float64(r[r_off + 2]) * vx + np.float64(r[r_off + 5]) * vy + np.float64(r[r_off + 8]) * vz
    out3[out_off + 0] = o0
    out3[out_off + 1] = o1
    out3[out_off + 2] = o2


# ---------------------------------------------------------------------------
# Proper chiral octahedral rotation group O_24 (Wave 3 IkMath.kt L2008-2087)
#
# CRITICAL WARNING: This O_24 index ordering matches Kotlin IkMath:
#   0 = I, 1 = Rx180, 2 = Ry180, 3 = Rz180 (then remaining 20 proper permutations).
# It DIFFERS from slimevr/tracker.py O24_PERM / IkDefaults.O24_LABELS where:
#   0 = I, 1 = Rz(+90), 2 = Rz(180), 3 = Rz(270), 4 = Rx(180), 5 = Ry(180).
# NEVER pass an IkMath O_24 index (e.g. AccelPolarityFault.o24_index) directly
# into Tracker.accel_polarity_op without explicit remapping!
# ---------------------------------------------------------------------------
O24_COUNT: int = 24
O24_IDX_IDENTITY: int = 0
O24_IDX_RX180: int = 1
O24_IDX_RY180: int = 2
O24_IDX_RZ180: int = 3


def _build_octahedral_o24() -> tuple[np.ndarray, tuple[str, ...]]:
    perms = (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    )
    signs = (-1.0, 1.0)
    mat_list: list[np.ndarray] = []
    lbl_list: list[str] = []
    for p in perms:
        for s0 in signs:
            for s1 in signs:
                for s2 in signs:
                    m = np.zeros(9, dtype=np.float64)
                    m[0 * 3 + p[0]] = s0
                    m[1 * 3 + p[1]] = s1
                    m[2 * 3 + p[2]] = s2
                    det = (
                        m[0] * (m[4] * m[8] - m[5] * m[7])
                        - m[1] * (m[3] * m[8] - m[5] * m[6])
                        + m[2] * (m[3] * m[7] - m[4] * m[6])
                    )
                    if det < 0.5:
                        continue
                    if p == (0, 1, 2):
                        if s0 > 0.0 and s1 > 0.0 and s2 > 0.0:
                            lbl = "I"
                        elif s0 > 0.0 and s1 < 0.0 and s2 < 0.0:
                            lbl = "Rx180"
                        elif s0 < 0.0 and s1 > 0.0 and s2 < 0.0:
                            lbl = "Ry180"
                        else:
                            lbl = "Rz180"
                    else:
                        c0 = "+" if s0 > 0.0 else "-"
                        c1 = "+" if s1 > 0.0 else "-"
                        c2 = "+" if s2 > 0.0 else "-"
                        lbl = f"p{p[0]}{p[1]}{p[2]}s{c0}{c1}{c2}"
                    mat_list.append(m)
                    lbl_list.append(lbl)
    pinned = ("I", "Rx180", "Ry180", "Rz180")
    order: list[int] = [lbl_list.index(nm) for nm in pinned]
    for i, lbl in enumerate(lbl_list):
        if lbl not in pinned:
            order.append(i)
    mats = np.empty((O24_COUNT, 9), dtype=np.float64)
    labels: list[str] = []
    for out_i, src_i in enumerate(order):
        mats[out_i] = mat_list[src_i]
        labels.append(lbl_list[src_i])
    mats.setflags(write=False)
    return mats, tuple(labels)


OCTAHEDRAL_O24_MATS: np.ndarray
OCTAHEDRAL_O24_LABELS: tuple[str, ...]
OCTAHEDRAL_O24_MATS, OCTAHEDRAL_O24_LABELS = _build_octahedral_o24()
OCTAHEDRAL_O24_MATS_FLAT: np.ndarray = OCTAHEDRAL_O24_MATS.ravel()
OCTAHEDRAL_O24_MATS_FLAT.setflags(write=False)

# Exact verified bijection between IkMath OCTAHEDRAL_O24_MATS (0=I, 1=Rx180, 2=Ry180, 3=Rz180, ...)
# and slimevr/tracker.py / IkDefaults O24_PERM/O24_SIGN (0=I, 1=Rz+90, 2=Rz180, 3=Rz270, 4=Rx180, 5=Ry180, ...).
IKMATH_O24_TO_IKDEFAULTS_O24: tuple[int, ...] = (
    0, 4, 5, 2, 19, 18, 16, 17, 15, 1, 3, 14, 9, 8, 7, 6, 13, 12, 11, 10, 23, 21, 22, 20,
)
IKDEFAULTS_O24_TO_IKMATH_O24: tuple[int, ...] = (
    0, 9, 3, 10, 1, 2, 15, 14, 13, 12, 19, 18, 17, 16, 11, 8, 6, 7, 5, 4, 23, 21, 22, 20,
)


def ik_math_o24_to_ik_defaults_o24(idx: int) -> int:
    i = int(idx)
    return IKMATH_O24_TO_IKDEFAULTS_O24[i] if 0 <= i < O24_COUNT else 0


def ik_defaults_o24_to_ik_math_o24(idx: int) -> int:
    i = int(idx)
    return IKDEFAULTS_O24_TO_IKMATH_O24[i] if 0 <= i < O24_COUNT else 0
