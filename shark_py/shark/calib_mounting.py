"""Continuous Auto Mounting Reset (TiltSVD + zpSVF4 Mermaid-Legs + Hand-XYZ; 0b6adc1a4 parity; [w,x,y,z] float64)."""
from __future__ import annotations
import math, threading, time
from dataclasses import make_dataclass
from enum import Enum
from typing import Any, Optional, Sequence
import numpy as np
from numba import njit
from shark_py.shark.ik_capture_buffer import IkCaptureBuffer, IkSkeletonCaptureHelper
from shark_py.shark.ik_math import (central_diff1_non_uniform, huber_2d_yaw_align, is_finite_quat, is_finite_xyz, project_to_so3, svd_2x2_scatter, zp_filtfilt_exact, zp_filtfilt_quat, zp_svf4_and_accel)
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import (DEG_TO_RAD, RAD_TO_DEG, Quaternion, clamp, f32, hmd_yaw_rad, mat3_to_q_s, qangle_r_s, qrot_s, qrot_y_s, qto_mat3_s, wrap_deg, wrap_rad)
from shark_py.slimevr.tracker import ArmsResetModes, Tracker

_TWO_PI, _ZETA_B = 2.0 * math.pi, 0.7071067811865476
@njit(nogil=True, cache=True)
def _q_to_mat3_batch(q: np.ndarray) -> np.ndarray:
    n = q.shape[0]; out = np.empty((n, 9), dtype=np.float64)
    for i in range(n): qto_mat3_s(q[i, 0], q[i, 1], q[i, 2], q[i, 3], out[i], 0)
    return out.reshape((n, 3, 3))
@njit(nogil=True, cache=True)
def _q_angle_deg_s(aw: float, ax: float, ay: float, az: float, bw: float, bx: float, by: float, bz: float) -> float:
    d = math.sqrt((aw * aw + ax * ax + ay * ay + az * az) * (bw * bw + bx * bx + by * by + bz * bz))
    if (not math.isfinite(d)) or d < 1e-12: return 0.0
    ang = qangle_r_s(aw, ax, ay, az, bw, bx, by, bz) * RAD_TO_DEG; return ang if math.isfinite(ang) else 0.0
@njit(nogil=True, cache=True)
def _q_angle_deg_batch(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    n = qa.shape[0]; out = np.empty(n, dtype=np.float64)
    for i in range(n): out[i] = _q_angle_deg_s(qa[i, 0], qa[i, 1], qa[i, 2], qa[i, 3], qb[i, 0], qb[i, 1], qb[i, 2], qb[i, 3])
    return out
@njit(nogil=True, cache=True)
def _svd2x2_plan(sxx: float, sxz: float, szz: float) -> tuple[float, float, float]:
    ux, uz, l1, l2 = svd_2x2_scatter(sxx, sxz, szz); return ux, uz, (math.sqrt(l1) / max(math.sqrt(l2), 1e-6)) if l1 > 1e-12 else 0.0
@njit(nogil=True, cache=True)
def _phi_from_tilt_njit(vx: float, vz: float, role: int, am: int) -> float:
    y, la, ra = math.atan2(vx, vz), role == 7, role == 8
    y += 0.5 * math.pi if ((la and am == 2) or (ra and am == 3)) else (-0.5 * math.pi if ((la and am == 3) or (ra and am == 2)) else 0.0)
    return wrap_rad(-(y - (math.pi if (role != 3 and role != 4) and not (am == 1 and (la or ra)) else 0.0)))
@njit(nogil=True, cache=True)
def _solve_tracker_huber_svd(vx: np.ndarray, vz: np.ndarray, tilt: np.ndarray, cm: np.ndarray, mask: np.ndarray, deep_m: np.ndarray, k: int, am: int, act_deg: float, min_pk: float, min_plan: float) -> tuple[bool, float, float, float]:
    n, bit = vx.shape[0], 1 << k; pk = srx = srz = 0.0; scnt = n_act = n_val = 0
    for i in range(n):
        if mask[i] and (cm[i] & bit) != 0:
            n_val += 1; ti = tilt[i]; pk = max(pk, ti); n_act += 1 if ti >= act_deg else 0
            if deep_m[i]: srx += vx[i]; srz += vz[i]; scnt += 1
    use_all = n_act < 3; m = n_val if use_all else n_act
    if n_val == 0 or m < 2: return False, 0.0, (0.0 if n_val == 0 else pk), 0.0
    if scnt > 0: srx /= scnt; srz /= scnt
    ax, az, perp = np.empty(m), np.empty(m), np.empty(m); j = 0; sxx = sxz = szz = 0.0
    for i in range(n):
        if mask[i] and (cm[i] & bit) != 0 and (use_all or tilt[i] >= act_deg): xi, zi = vx[i], vz[i]; ax[j], az[j] = xi, zi; j += 1; sxx += xi * xi; sxz += xi * zi; szz += zi * zi
    ux, uz, plan = _svd2x2_plan(sxx, sxz, szz); ux, uz = (-ux, -uz) if srx * ux + srz * uz < 0.0 else (ux, uz)
    for _ in range(5):
        for i in range(m): perp[i] = abs(ax[i] * (-uz) + az[i] * ux)
        sc = max(float(np.median(perp)) * 1.4826, 0.015); wxx = wxz = wzz = 0.0
        for i in range(m): w = min(1.0, (1.345 * sc) / max(perp[i], 1e-6)); wxx += w * ax[i] * ax[i]; wxz += w * ax[i] * az[i]; wzz += w * az[i] * az[i]
        ux, uz, _ = _svd2x2_plan(wxx, wxz, wzz); ux, uz = (-ux, -uz) if srx * ux + srz * uz < 0.0 else (ux, uz)
    return (pk >= min_pk) and (plan >= min_plan) and scnt > 0 and math.hypot(srx, srz) >= max(0.08, 0.25 * math.sqrt(max(0.0, (sxx + szz) / m))), _phi_from_tilt_njit(ux, uz, k, am), pk, plan
@njit(nogil=True, cache=True)
def _hand_teleport_filter(cand: np.ndarray, hp: np.ndarray, t_a: np.ndarray, cm: np.ndarray, hh: np.ndarray, req: int, n: int) -> tuple[np.ndarray, int]:
    good, cnt, has_l, lgx, lgy, lgz, lgt = np.empty(cand.shape[0], dtype=np.int64), 0, False, 0.0, 0.0, 0.0, -math.inf
    for ci in range(cand.shape[0]):
        iv = cand[ci]; x, y, z, ti = hp[iv, 0], hp[iv, 1], hp[iv, 2], t_a[iv]
        if has_l and (ti - lgt) < 0.30 and math.sqrt((x - lgx) ** 2 + (y - lgy) ** 2 + (z - lgz) ** 2) > max(0.08, 4.0 * max(1e-3, ti - lgt)):
            if cnt == 1 and iv + 1 < n and (cm[iv + 1] & req) == req and hh[iv + 1]:
                nx, ny, nz = hp[iv + 1, 0], hp[iv + 1, 1], hp[iv + 1, 2]
                if is_finite_xyz(nx, ny, nz) and math.sqrt((nx - x) ** 2 + (ny - y) ** 2 + (nz - z) ** 2) <= 0.08: good[0], lgx, lgy, lgz, lgt = iv, x, y, z, ti
            continue
        good[cnt] = iv; cnt += 1; lgx, lgy, lgz, lgt, has_l = x, y, z, ti, True
    return good, cnt
@njit(nogil=True, cache=True)
def _eval_arm_hand(m_rel: np.ndarray, p_sh: np.ndarray, hp_f: np.ndarray, stride: int, hy_ref: float, phi: float, l_ua: float, l_la: float, d_nom: float, out_st: np.ndarray, out_bm: np.ndarray, out_bs2: np.ndarray) -> int:
    m, psi = m_rel.shape[0], hy_ref + phi; cw, sw, cp, sp = math.cos(psi), math.sin(psi), math.cos(phi), math.sin(phi)
    min_vd, max_vd, asc, c_den, nm = l_la - 0.06, l_la + 0.18, 15.0 * DEG_TO_RAD, 0.045 * 0.045, (m + stride - 1) // stride
    dists, bdists = np.empty(nm), np.empty(nm); n_ev = sph_in = fb_c = b_c = 0; sph_cs = sph_hs = b_scs = 0.0
    for i in range(0, m, stride):
        m01, m11, m21 = m_rel[i, 0, 1], m_rel[i, 1, 1], m_rel[i, 2, 1]; u1x, u1y, u1z = cw * m01 + sw * m21, m11, -sw * m01 + cw * m21
        vx, vy, vz = hp_f[i, 0] - (p_sh[i, 0] - l_ua * u1x), hp_f[i, 1] - (p_sh[i, 1] - l_ua * u1y), hp_f[i, 2] - (p_sh[i, 2] - l_ua * u1z); dist = math.sqrt(vx * vx + vy * vy + vz * vz)
        if dist <= 1e-6: continue
        dists[n_ev] = dist; n_ev += 1; rs = dist - d_nom; ar = abs(rs); sct = (rs * rs) / (rs * rs + c_den); sph_cs += sct; sph_hs += min(0.20, ar) ** 2; sph_in += 1 if ar <= 0.09 else 0
        fr = math.acos(clamp((-vx * u1x - vy * u1y - vz * u1z) / dist, -1.0, 1.0)); v1x, v1y, v1z = cw * vx - sw * vz, vy, sw * vx + cw * vz
        v2x, v2z = m_rel[i, 0, 0] * v1x + m_rel[i, 1, 0] * v1y + m_rel[i, 2, 0] * v1z, m_rel[i, 0, 2] * v1x + m_rel[i, 1, 2] * v1y + m_rel[i, 2, 2] * v1z; vlx, vlz = cp * v2x + sp * v2z, -sp * v2x + cp * v2z
        if 70.0 <= fr * RAD_TO_DEG <= 130.0 and math.hypot(vlx, vlz) >= 0.16:
            fb_c += 1
            if ar <= 0.09: out_bm[b_c], out_bs2[b_c], bdists[b_c] = math.atan2(vlx, -vlz), math.sin(fr) ** 2, dist; b_scs += sct; b_c += 1
    if n_ev == 0: out_st[0], out_st[1], out_st[2], out_st[3], out_st[4], out_st[5] = math.inf, 0.0, 0.0, 9.99, 0.0, 0.0; return 0
    min_b, b_med, b_sc = (50 if stride == 1 else max(8, (50 + stride - 1) // stride)), 0.0, math.inf
    if b_c >= min_b:
        b_med = float(np.median(bdists[:b_c]))
        if min_vd <= b_med <= max_vd:
            bw = ba = 0.0
            for j in range(b_c): mo = out_bm[j]; w = out_bs2[j] / (1.0 + (mo / asc) ** 2); bw += w; ba += w * (1.0 - math.cos(mo))
            b_sc = 0.5 * (sph_cs / n_ev) + 0.5 * (b_scs / b_c) + 2.0 * ((ba / bw) if bw > 1e-6 else 1.0) + 0.3 * (1.0 - b_c / max(1, fb_c))
    out_st[0], out_st[1], out_st[2], out_st[3], out_st[4], out_st[5] = b_sc, float(b_c), b_med, math.sqrt(sph_hs / n_ev), float(sph_in), float(np.median(dists[:n_ev])); return b_c
@njit(nogil=True, cache=True)
def _cauchy_circ_mean(bm: np.ndarray, bs2: np.ndarray, n: int) -> tuple[float, float]:
    if n <= 0: return 0.0, math.pi
    sm, cm, r = np.sin(bm[:n]), np.cos(bm[:n]), np.empty(n); mh = math.atan2(float(np.dot(bs2[:n], sm)), float(np.dot(bs2[:n], cm)))
    for _ in range(4):
        for i in range(n): r[i] = abs(wrap_rad(bm[i] - mh))
        inv2, ws, wc = 1.0 / (max(6.0 * DEG_TO_RAD, 2.0 * 1.4826 * float(np.median(r))) ** 2), 0.0, 0.0
        for i in range(n): w = bs2[i] / (1.0 + r[i] * r[i] * inv2); ws += w * sm[i]; wc += w * cm[i]
        mh = math.atan2(ws, wc)
    for i in range(n): r[i] = abs(wrap_rad(bm[i] - mh))
    return mh, float(np.median(r))
@njit(nogil=True, cache=True)
def _solve_arm_hand_scan(m_rel: np.ndarray, p_sh: np.ndarray, hp_f: np.ndarray, hy_ref: float, l_ua: float, l_la: float, hp_std: float, hp_rstd: float, p92: float) -> tuple[bool, float]:
    m = m_rel.shape[0]; stride, min_vd, max_vd = max(1, m // 1800), l_la - 0.06, l_la + 0.18
    st, bm, bs2, escan = np.empty(6), np.empty(m), np.empty(m), np.empty(90); bb_sc, bb_phi, bb_dn, bb_w, be_r, be_phi, be_dn, we_r, p50_e = math.inf, 0.0, l_la, 0.0, math.inf, 0.0, l_la, 0.0, 0.0
    for di in range(2):
        dn, db_s, db_p, db_w, de_r, de_p, de_w = (l_la if di == 0 else l_la + 0.11), math.inf, 0.0, 0.0, math.inf, 0.0, 0.0
        for k in range(90):
            pc = wrap_rad((-180.0 + 4.0 * k) * DEG_TO_RAD); _eval_arm_hand(m_rel, p_sh, hp_f, stride, hy_ref, pc, l_ua, l_la, dn, st, bm, bs2); escan[k] = st[3]
            if math.isfinite(st[0]): db_s, db_p = (st[0], pc) if st[0] < db_s else (db_s, db_p); db_w = max(db_w, st[0])
            de_r, de_p = (st[3], pc) if st[3] < de_r else (de_r, de_p); de_w = max(de_w, st[3])
        if db_s < bb_sc: bb_sc, bb_phi, bb_dn, bb_w = db_s, db_p, dn, db_w
        if de_r < be_r:
            _eval_arm_hand(m_rel, p_sh, hp_f, 1, hy_ref, de_p, l_ua, l_la, dn, st, bm, bs2)
            if min_vd <= st[5] <= max_vd: escan.sort(); be_r, be_phi, be_dn, we_r, p50_e = de_r, de_p, dn, de_w, 0.5 * (escan[44] + escan[45])
    if math.isfinite(bb_sc):
        pc, s0, s1 = bb_phi, np.array((-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)), np.array((-0.25, -0.05, 0.05, 0.25))
        for it in range(5):
            bc = _eval_arm_hand(m_rel, p_sh, hp_f, 1, hy_ref, pc, l_ua, l_la, bb_dn, st, bm, bs2)
            if bc < 50 or not math.isfinite(st[0]): pc = math.nan; break
            mh, _ = _cauchy_circ_mean(bm, bs2, bc); bp, bo = pc, st[0]
            for sgn in (1.0, -1.0): c = wrap_rad(pc + sgn * mh); _eval_arm_hand(m_rel, p_sh, hp_f, 1, hy_ref, c, l_ua, l_la, bb_dn, st, bm, bs2); bo, bp = (st[0], c) if st[0] < bo else (bo, bp)
            ctr, steps = bp, (s0 if it <= 1 else s1)
            for si in range(steps.shape[0]): c = wrap_rad(ctr + steps[si] * DEG_TO_RAD); _eval_arm_hand(m_rel, p_sh, hp_f, 1, hy_ref, c, l_ua, l_la, bb_dn, st, bm, bs2); bo, bp = (st[0], c) if st[0] < bo else (bo, bp)
            dl = abs(wrap_rad(bp - pc)); pc = bp
            if dl < 0.05 * DEG_TO_RAD: break
        if math.isfinite(pc):
            bc = _eval_arm_hand(m_rel, p_sh, hp_f, 1, hy_ref, pc, l_ua, l_la, bb_dn, st, bm, bs2)
            if bc >= 50 and min_vd <= st[2] <= max_vd and math.isfinite(st[0]):
                mhf, mar = _cauchy_circ_mean(bm, bs2, bc)
                if abs(mhf) <= 22.0 * DEG_TO_RAD and mar <= 25.0 * DEG_TO_RAD and ((bb_w - st[0] >= 0.004) or p92 >= 8.0): return True, pc
    if m >= 35 and p92 >= 14.0 and hp_std >= 0.05 and hp_rstd >= 0.05 and math.isfinite(be_r) and (we_r - be_r) >= 0.025 and (p50_e - be_r) >= 0.012:
        pe, br = be_phi, be_r
        for hs, sd in ((4.0, 0.5), (0.6, 0.1)):
            base = pe
            for s in range(int(math.floor((2.0 * hs) / sd + 0.5)) + 1): c = wrap_rad(base + (-hs + s * sd) * DEG_TO_RAD); _eval_arm_hand(m_rel, p_sh, hp_f, 1, hy_ref, c, l_ua, l_la, be_dn, st, bm, bs2); br, pe = (st[3], c) if (st[3] < br and min_vd <= st[5] <= max_vd) else (br, pe)
        _eval_arm_hand(m_rel, p_sh, hp_f, 1, hy_ref, pe, l_ua, l_la, be_dn, st, bm, bs2)
        if int(st[4]) >= 35 and int(st[4]) * 2 >= m and min_vd <= st[5] <= max_vd and st[3] <= 0.065 and (we_r - st[3]) >= 0.025 and (p50_e - st[3]) >= 0.012: return True, pe
    return False, 0.0
@njit(nogil=True, cache=True)
def _live_update_njit(ts: float, cm: int, q9: np.ndarray, hp: np.ndarray, hr: np.ndarray, r_st: np.ndarray, sq_pk: float, l_pk: np.ndarray, l_pl: np.ndarray, l_cf: np.ndarray, lat_cf: np.ndarray, lat_pl: np.ndarray, bf: np.ndarray, bi: np.ndarray, pos_h: np.ndarray, t_h: np.ndarray, hw: int, hc: int, y_st: float, exp_h: float) -> tuple[float, int, int, int]:
    hy, sl = hmd_yaw_rad(hr[0], hr[1], hr[2], hr[3]), hw % 64; pos_h[sl, 0], pos_h[sl, 1], pos_h[sl, 2], t_h[sl], hw, hc, spd, wf = hp[0], hp[1], hp[2], ts, hw + 1, min(64, hc + 1), 0.0, 0
    for off in range(1, hc):
        pi = (hw - 1 - off) % 64; dt = ts - t_h[pi]
        if dt >= 0.10:
            if dt <= 0.60: vx, vz = (hp[0] - pos_h[pi, 0]) / dt, (hp[2] - pos_h[pi, 2]) / dt; spd = math.hypot(vx, vz); wf = 1 if (spd > 0.25 and hp[1] >= y_st - 0.22 * exp_h and math.cos(math.atan2(-vx, -vz) - hy) > 0.5) else 0
            break
    m9, tl, vxa, vza, mx_t = np.empty(9), np.full(9, -1.0), np.zeros(9), np.zeros(9), 0.0
    for k in range(9):
        if (cm & (1 << k)) == 0: continue
        qto_mat3_s(q9[k, 0], q9[k, 1], q9[k, 2], q9[k, 3], m9, 0); r3, r4, r5 = r_st[k, 3], r_st[k, 4], r_st[k, 5]
        vx, vy, vz = m9[0] * r3 + m9[1] * r4 + m9[2] * r5, m9[3] * r3 + m9[4] * r4 + m9[5] * r5, m9[6] * r3 + m9[7] * r4 + m9[8] * r5
        td = math.acos(clamp(vy, -1.0, 1.0)) * RAD_TO_DEG; tl[k], vxa[k], vza[k], l_pk[k], mx_t = td, vx, vz, max(l_pk[k], td), max(mx_t, td)
    th_t = 0.5 * (tl[3] + tl[4]) if (tl[3] >= 0.0 and tl[4] >= 0.0) else (tl[3] if tl[3] >= 0.0 else (tl[4] if tl[4] >= 0.0 else mx_t))
    uw = spd > 0.35 and hp[1] >= y_st - 0.15 * exp_h and th_t < 25.0
    for k in range(9):
        if tl[k] < 0.0: continue
        active, b_ok, b_pl = (not uw) and tl[k] >= 5.0, False, 0.0
        if active:
            bf[5, k] = max(bf[5, k], tl[k])
            if tl[k] >= 3.0:
                bf[0, k] += vxa[k] ** 2; bf[1, k] += vxa[k] * vza[k]; bf[2, k] += vza[k] ** 2; bi[0, k] += 1
                if tl[k] >= 0.70 * max(bf[5, k], 3.0): bf[3, k] += vxa[k]; bf[4, k] += vza[k]; bi[1, k] += 1
        if bf[5, k] >= 15.0 and bi[0, k] >= 5:
            _, _, b_pl = _svd2x2_plan(bf[0, k], bf[1, k], bf[2, k]); sc = bi[1, k]
            b_ok = b_pl >= 3.0 and sc > 0 and math.hypot(bf[3, k] / sc, bf[4, k] / sc) >= max(0.08, 0.25 * math.sqrt(max(0.0, (bf[0, k] + bf[2, k]) / bi[0, k])))
        if active: l_pl[k], l_cf[k] = max(lat_pl[k], b_pl), lat_cf[k] or b_ok
        else:
            if b_ok: lat_cf[k], lat_pl[k] = True, max(lat_pl[k], b_pl)
            bf[:, k] = 0.0; bi[0, k] = bi[1, k] = 0; l_pl[k], l_cf[k] = lat_pl[k], lat_cf[k]
    return max(sq_pk, th_t), wf, hw, hc
@njit(nogil=True, cache=True)
def _stand_win_rates_njit(ts: float, cm: int, q9: np.ndarray, hp: np.ndarray, hr: np.ndarray, t_b: np.ndarray, cm_b: np.ndarray, q_b: np.ndarray, hp_b: np.ndarray, hr_b: np.ndarray, head: int, cnt: int, cap: int, win_s: float) -> tuple[int, float, float, float, float]:
    w_sl, dt_w, imu_om, hmd_om, hmd_vy = -1, 0.0, 0.0, 0.0, 0.0
    for r in range(cnt - 2, -1, -1):
        cs = (head + r) % cap; dt = ts - t_b[cs]; w_sl, dt_w = cs, dt
        if dt >= win_s - 1e-4: break
    if w_sl >= 0 and dt_w > 1e-4:
        hmd_om, hmd_vy, comm = _q_angle_deg_s(hr_b[w_sl, 0], hr_b[w_sl, 1], hr_b[w_sl, 2], hr_b[w_sl, 3], hr[0], hr[1], hr[2], hr[3]) / dt_w, abs(hp[1] - hp_b[w_sl, 1]) / dt_w, cm & int(cm_b[w_sl])
        for k in range(7 if (comm & 0x7F) != 0 else 9):
            if (comm & (1 << k)) != 0: imu_om = max(imu_om, _q_angle_deg_s(q_b[w_sl, k, 0], q_b[w_sl, k, 1], q_b[w_sl, k, 2], q_b[w_sl, k, 3], q9[k, 0], q9[k, 1], q9[k, 2], q9[k, 3]) / dt_w)
    return w_sl, dt_w, imu_om, hmd_om, hmd_vy

def _wrap_deg_a(a: np.ndarray) -> np.ndarray: return ((a + 180.0) % 360.0) - 180.0
def _finite_nz3(p: np.ndarray) -> np.ndarray: return np.all(np.isfinite(p), axis=1) & (np.sum(p * p, axis=1) > 1e-8)
def _circ_mean(a: np.ndarray) -> float: return math.atan2(float(np.sum(np.sin(a))), float(np.sum(np.cos(a))))
def _med_dt(t: np.ndarray) -> float: return clamp(float(np.median(np.maximum(1e-3, np.diff(t)))) if t.size > 1 else 0.02, 0.004, 0.20)
def _sl(a: np.ndarray, off: int, n: int, *sh: int) -> np.ndarray: m = math.prod(sh); return np.asarray(a.ravel()[off * m : (off + n) * m], np.float64).reshape((n,) + sh)
def _hmd_yaw_batch(q: np.ndarray) -> np.ndarray: n = np.linalg.norm(q, axis=1, keepdims=True); qn = q / np.where(n > 1e-8, n, 1.0); return np.arctan2(2.0 * (qn[:, 1] * qn[:, 3] + qn[:, 0] * qn[:, 2]), 1.0 - 2.0 * (qn[:, 1] ** 2 + qn[:, 2] ** 2))
def _so3_mean(mats: np.ndarray) -> tuple[np.ndarray, Quaternion]: rm = np.empty(9); project_to_so3(np.sum(mats, 0).ravel(), 0, rm, 0); return rm, Quaternion(*mat3_to_q_s(rm, 0))
def _rot_y_m3(ang: float) -> np.ndarray: c, s = math.cos(ang), math.sin(ang); return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)
def _rot_xz_vec(a: np.ndarray, ang: float) -> np.ndarray: c, s = math.cos(ang), math.sin(ang); return np.column_stack((c * a[:, 0] + s * a[:, 2], a[:, 1], -s * a[:, 0] + c * a[:, 2]))
def _max_yaw_dev_deg(hy: np.ndarray) -> float: return float(np.max(np.abs(_wrap_deg_a((hy - _circ_mean(hy)) * RAD_TO_DEG))))
def _fwd_mask(base: np.ndarray, hspd: np.ndarray, hvx: np.ndarray, hvz: np.ndarray, hy: np.ndarray) -> np.ndarray: return base & (hspd > 0.25) & (np.cos(np.arctan2(-hvx, -hvz) - hy) > 0.5)
def _wcirc_med(a: np.ndarray, w: np.ndarray, m: int) -> float:
    if m <= 2: return 0.0 if m <= 0 else (float(wrap_rad(a[0])) if m == 1 else (float(wrap_rad(a[0] + 0.5 * wrap_rad(a[1] - a[0]))) if abs(w[0] - w[1]) <= 1e-6 * (w[0] + w[1]) else float(wrap_rad(a[0] if w[0] > w[1] else a[1]))))
    aa = a[:m]; return float(wrap_rad(aa[int(np.argmin(np.abs(((aa[None, :] - aa[:, None] + math.pi) % _TWO_PI) - math.pi) @ w[:m]))]))
def _slide_ext(a: np.ndarray, w: int, op: Any, fill: float) -> np.ndarray:
    nw = a.size - w + 1; pad = (w - (a.size % w)) % w
    if w <= 1: return a[:nw].copy()
    b = (np.pad(a, (0, pad), constant_values=fill) if pad else a).reshape(-1, w); return op(op.accumulate(b[:, ::-1], 1)[:, ::-1].ravel()[:nw], op.accumulate(b, 1).ravel()[w - 1 : w - 1 + nw])
def _true_runs(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if m.size == 0 or not np.any(m): e = np.empty(0, dtype=np.intp); return e, e
    p = np.empty(m.size + 2, dtype=np.int8); p[0], p[1:-1], p[-1] = 0, m, 0; d = np.diff(p); return np.flatnonzero(d == 1), np.flatnonzero(d == -1)
def _svf_time_mask(t: np.ndarray, gap: float, warm: float, ph_y: np.ndarray, y_st: float, exp_h: float) -> np.ndarray:
    dp = np.concatenate(([True], np.diff(t) <= gap)) if t.size > 1 else np.ones(t.size, np.bool_)
    return dp & np.concatenate((dp[1:], [True])) & ((t - t[0]) >= warm) & ((t[-1] - t) >= warm) & (ph_y >= y_st - 0.22 * exp_h)
def _align_svf(afp: np.ndarray, kfp: np.ndarray, afc: np.ndarray, kfc: np.ndarray, up: Any, uc: Any, sel: np.ndarray, n_it: int, s_fs: float, ho: np.ndarray, with_r: bool = False) -> tuple[float, float, float]:
    ap, ac = afp[sel] + np.einsum("nij,j->ni", kfp[sel], np.asarray(up, np.float64)), afc[sel] + np.einsum("nij,j->ni", kfc[sel], np.asarray(uc, np.float64)); m = ap.shape[0]
    huber_2d_yaw_align(ap[:, 0], ap[:, 2], ac[:, 0], ac[:, 2], m, np.empty(m, np.int64), np.empty(m), 0.5, n_it, 0.25, ho); th, inf = float(ho[0]), float(ho[1]) / s_fs
    return (th, inf, float(np.sum(ap * (ra := _rot_xz_vec(ac, th)))) / (math.sqrt(float(np.sum(ap * ap))) * math.sqrt(float(np.sum(ra * ra))) + 1e-12)) if with_r else (float(wrap_rad(th)), inf, 0.0)
def _leg_wsw_all(q_sl: np.ndarray, r_st: np.ndarray, hy_st: float, phi: Optional[np.ndarray], active: np.ndarray, f_idx: np.ndarray, hvx: np.ndarray, hvz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wsw_d, wsw_v, pv = np.zeros(9), np.zeros(9, np.bool_), np.arctan2(-hvx[f_idx], -hvz[f_idx]); cv, sv = np.cos(-pv), np.sin(-pv)
    for k in (3, 4, 5, 6):
        if not active[k]: continue
        rv = _rot_xz_vec(np.einsum("nij,j->ni", _q_to_mat3_batch(np.ascontiguousarray(q_sl[f_idx, k, :])), r_st[k].reshape(3, 3)[1, :]), hy_st + (float(phi[k]) if phi is not None else 0.0))
        xw, zw = cv * rv[:, 0] + sv * rv[:, 2], -sv * rv[:, 0] + cv * rv[:, 2]; dx, dz = xw - float(np.mean(xw)), zw - float(np.mean(zw))
        u1x, u1z, pl = _svd2x2_plan(float(np.dot(dx, dx)), float(np.dot(dx, dz)), float(np.dot(dz, dz))); wsw_d[k], wsw_v[k] = (-math.atan2(-u1x, -u1z) if u1z < 0.0 else -math.atan2(u1x, u1z)) * RAD_TO_DEG, pl >= 2.2
    return wsw_d, wsw_v
def _edge_u6(u_priors: Optional[Sequence[np.ndarray]], ei: int, dst: np.ndarray) -> None:
    if u_priors is not None and ei < len(u_priors): dst[:6] = u_priors[ei][:6]
    else: ContinuousMountingCalibrator.defaultLegPrior(ei, dst)
def _smooth_capture(n: int, t: np.ndarray, cm: np.ndarray, conn: np.ndarray, q_raw: np.ndarray, hmd_pos: np.ndarray, hmd_rot: np.ndarray, out_ph: np.ndarray, out_qh: np.ndarray, out_qr: np.ndarray) -> None:
    tau, gap = 1.0 / (_TWO_PI * 4.0), 0.15; zp_filtfilt_exact(np.ascontiguousarray(hmd_pos.ravel()[: n * 3], np.float64), n, 3, t, tau, _ZETA_B, gap, out_ph); zp_filtfilt_quat(np.ascontiguousarray(hmd_rot.ravel()[: n * 4], np.float64), n, 4, 0, t, tau, gap, out_qh, 4, 0)
    q_in, q_out, qt = _sl(q_raw, 0, n, 9, 4), out_qr.reshape(n, 9, 4), np.empty(n * 4)
    for k in range(9):
        if not bool(conn[k]): q_out[:, k, 0], q_out[:, k, 1:] = 1.0, 0.0; continue
        v = (cm & (1 << k)) != 0; vi = np.flatnonzero(v)
        if vi.size == 0: q_tk = np.zeros((n, 4)); q_tk[:, 0] = 1.0
        else: idx = np.where(v, np.arange(n, dtype=np.intp), -1); np.maximum.accumulate(idx, out=idx); idx[: int(vi[0])] = int(vi[0]); q_tk = np.ascontiguousarray(q_in[idx, k, :])
        zp_filtfilt_quat(q_tk.ravel(), n, 4, 0, t, tau, gap, qt, 4, 0); q_out[:, k, :] = qt.reshape(n, 4)
def _combine_torso_yaw(tm: np.ndarray, cum_wy: np.ndarray, ex_wy: np.ndarray, ref_i: int, valid: np.ndarray) -> np.ndarray:
    n = tm.shape[0]; unw, pres = np.empty((3, n)), np.empty((3, n), np.bool_)
    for k in range(3): pres[k] = (tm & (1 << k)) != 0; unw[k] = ex_wy[k] + np.rint(((cum_wy[k] - cum_wy[k, ref_i]) - ex_wy[k]) / _TWO_PI) * _TWO_PI
    cnt, out = pres[0].astype(np.int32) + pres[1].astype(np.int32) + pres[2].astype(np.int32), np.zeros(n); m1, m2, m3 = valid & (cnt == 1), valid & (cnt == 2), valid & (cnt >= 3)
    if np.any(m1): out[m1] = np.where(pres[0, m1], unw[0, m1], np.where(pres[1, m1], unw[1, m1], unw[2, m1]))
    if np.any(m2): out[m2] = 0.5 * (np.where(pres[0, m2], unw[0, m2], 0.0) + np.where(pres[1, m2], unw[1, m2], 0.0) + np.where(pres[2, m2], unw[2, m2], 0.0))
    if np.any(m3): a0, a1, a2 = unw[0, m3], unw[1, m3], unw[2, m3]; out[m3] = np.maximum(np.minimum(a0, a1), np.minimum(np.maximum(a0, a1), a2))
    return out
def _filter_svf4_tracker(n: int, raw_off: int, k: int, t_a: np.ndarray, q_raw: np.ndarray, a_raw: np.ndarray, rs_k: np.ndarray, hy_st: float, phi_k: float) -> tuple[np.ndarray, np.ndarray]:
    psi = hy_st + phi_k; r_al = np.ascontiguousarray(np.einsum("ij,njk->nik", _rot_y_m3(psi), _q_to_mat3_batch(np.ascontiguousarray(_sl(q_raw, raw_off, n, 9, 4)[:, k, :])) @ (rs_k.reshape(3, 3).T @ _rot_y_m3(-phi_k)))).ravel()
    af, kf = np.empty(n * 3), np.empty(n * 9); zp_svf4_and_accel(_rot_xz_vec(_sl(a_raw, raw_off, n, 9, 3)[:, k, :], psi).ravel(), n, 3, t_a, 4.5, 0.15, af, None); zp_svf4_and_accel(r_al, n, 9, t_a, 4.5, 0.15, None, kf); return af.reshape(n, 3), kf.reshape(n, 3, 3)
def _build_strap_warm_start(n: int, raw_off: int, t_a: np.ndarray, cm: np.ndarray, conn: np.ndarray, conf: np.ndarray, q_filt: np.ndarray, a_raw: np.ndarray, r_st: np.ndarray, hy_ref: float, phi: np.ndarray, **lens: float) -> Optional[dict[str, np.ndarray]]:
    a_sl, conf_m, max_a = _sl(a_raw, raw_off, n, 9, 3), 0, 0.0
    for k in range(9):
        if conf[k] and np.any(m_k := (cm & (1 << k)) != 0) and np.any(fin := np.isfinite(ak := np.abs(a_sl[m_k, k, :]))) and (mv := float(np.max(ak[fin]))) >= 0.05: conf_m |= 1 << k; max_a = max(max_a, mv)
    if max_a < 0.05: return None
    from shark_py.shark.otpe import OnlineTrackerPositionEstimator; wfm, q_sl, rm_k = (cm & conf_m).astype(np.int32), _sl(q_filt, raw_off, n, 9, 4), [r_st[k].reshape(3, 3).T @ _rot_y_m3(-float(phi[k])) for k in range(9)]
    def extract(k: int, out_r9: np.ndarray, out_a3: np.ndarray, out_fr: np.ndarray) -> None:
        qk, ak = q_sl[:, k, :], a_sl[:, k, :]; ok = ((wfm & (1 << k)) != 0) & np.all(np.isfinite(qk), 1) & np.all(np.isfinite(ak), 1); out_fr[:n] = ok; a2, r3 = out_a3[: n * 3].reshape(n, 3), out_r9[: n * 9].reshape(n, 3, 3); a2[:] = 0.0; r3[:] = 0.0; r3[:, 0, 0] = r3[:, 1, 1] = r3[:, 2, 2] = 1.0
        if np.any(ok): psi = hy_ref + float(phi[k]); r3[ok] = np.einsum("ij,njk->nik", _rot_y_m3(psi), _q_to_mat3_batch(np.ascontiguousarray(qk[ok])) @ rm_k[k]); a2[ok] = _rot_xz_vec(ak[ok], psi)
    fn = getattr(OnlineTrackerPositionEstimator, "solve_batch_zp_svf4_warm_start_streaming", None) or getattr(OnlineTrackerPositionEstimator, "solveBatchZpSvf4WarmStartStreaming", None)
    return None if fn is None else fn(n, t_a, wfm, extract, bool(conn[1]), bool(conn[7]), bool(conn[8]), lens["upperChestLen"], lens["chestLen"], lens["waistLen"], lens["hipLen"], lens["upperLegLen"], lens["lowerLegLen"], lens["upperArmLength"], lens["hipsWidth"], lens["shouldersWidth"], None)

class State(Enum): IDLE, SETTLING, STANDING, CAPTURING = "IDLE", "SETTLING", "STANDING", "CAPTURING"
TrackerMountStatus = make_dataclass("TrackerMountStatus", (("bodyPart", str), ("peakTiltDeg", float), ("planarity", float), ("confident", bool)), frozen=True, slots=True)
MountingResult = make_dataclass("MountingResult", (("appliedCount", int), ("totalCount", int), ("skippedParts", list), ("mermaidRefined", bool), ("summary", str)), frozen=True, slots=True)
MountingSnapshot = make_dataclass("MountingSnapshot", (("state", str), ("elapsedSec", float), ("standLocked", bool), ("squatPeakDeg", float), ("walkFwdSamples", int), ("confidentCount", int), ("totalConnected", int), ("perTracker", list), ("lastResult", Any), ("savedRecordingPath", Any, None), ("savedRecordingName", Any, None), ("savedRecordingBytes", int, 0), ("autoStoppedAtLimit", bool, False)), frozen=True, slots=True)
SolveOutcome = make_dataclass("SolveOutcome", (("valid", bool), ("standLocked", bool), ("qRawStand", list), ("hmdYawStandRad", float), ("phiRad", np.ndarray), ("peakTiltDeg", np.ndarray), ("planarity", np.ndarray), ("confident", np.ndarray), ("connected", np.ndarray), ("mermaidRefined", bool), ("mermaidDeltaDeg", np.ndarray), ("walkFwdSamples", int), ("result", MountingResult), ("solvedStrapWarmStart", Any, None)), slots=True)

class ContinuousMountingCalibrator:
    """Continuous Auto Mounting Reset (TiltSVD + zpSVF4 Mermaid-Legs + Hand-XYZ)."""
    State, TrackerMountStatus, MountingResult, MountingSnapshot, SolveOutcome = State, TrackerMountStatus, MountingResult, MountingSnapshot, SolveOutcome
    NUM_TRACKERS, SETTLING_SEC, STAND_STILL_DEG_S, STAND_HMD_STILL_DEG_S, STAND_HMD_VERT_SPEED_MPS, STAND_HMD_HOLD_DRIFT_M, STAND_WIN_SEC, STAND_WIN_MIN_SEC = 9, 1.0, 3.5, 6.0, 0.12, 0.06, 0.20, 0.15
    STAND_STILL_HOLD_SEC, STAND_BUF_MIN_SEC, STAND_BUF_MAX_SEC, STAND_SOFT_FALLBACK_SEC, STAND_SOFT_MAX_OMEGA_DEG_S, STAND_BUF_CAP = 1.0, 0.8, 6.0, 6.0, 12.0, 1400
    MIN_SAMPLE_INTERVAL_NS, HEARTBEAT_INTERVAL_NS, SAMPLE_INTERVAL_NS, INITIAL_CAPTURE_CAP, MAX_CAPTURE_FRAMES = 5_000_000, 40_000_000, 5_000_000, 2048, 24_000
    MIN_PEAK_TILT_DEG, MIN_PLANARITY, ACTIVE_TILT_DEG, MERMAID_MIN_FWD_SEC, MERMAID_MIN_FWD_SAMPLES, ORIENT_FILT_FC_HZ, SVF_FC_HZ, SVF_WARMUP_SEC, GAP_RESET_SEC, MIN_EDGE_INFO_25HZ, NONSQUAT_MIN_EDGE_INFO_25HZ = 15.0, 3.0, 3.0, 3.0, 75, 4.0, 4.5, 0.35, 0.15, 180.0, 400.0
    DEFAULT_HEAD_SHIFT_M, DEFAULT_NECK_LENGTH_M, DEFAULT_SHOULDERS_WIDTH_M, DEFAULT_SHOULDERS_DISTANCE_M, DEFAULT_UPPER_ARM_LEN_M, DEFAULT_LOWER_ARM_LEN_M = 0.10, 0.10, 0.35, 0.08, 0.26, 0.26
    DEFAULT_UPPER_CHEST_LEN_M, DEFAULT_CHEST_LEN_M, DEFAULT_WAIST_LEN_M, DEFAULT_HIP_LEN_M, DEFAULT_UPPER_LEG_LEN_M, DEFAULT_LOWER_LEG_LEN_M, DEFAULT_HIPS_WIDTH_M = 0.16, 0.16, 0.20, 0.04, 0.42, 0.50, 0.26
    BODY_PARTS = ("HIP", "WAIST", "CHEST", "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG", "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG", "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM")
    LEG_INDICES, _LEG_EDGES = (3, 4, 5, 6), ((2, 0, 3), (3, 0, 4), (4, 3, 5), (5, 4, 6))

    @classmethod
    def computeExpectedStandingBodyHeightM(cls, neckLength: float = 0.10, upperChestLen: float = 0.16, chestLen: float = 0.16, waistLen: float = 0.20, hipLen: float = 0.04, upperLegLen: float = 0.42, lowerLegLen: float = 0.50) -> float:
        tot = float(neckLength) + float(upperChestLen) + float(chestLen) + float(waistLen) + float(hipLen) + float(upperLegLen) + float(lowerLegLen) + 0.02; return float(clamp(tot, 1.10, 2.20)) if math.isfinite(tot) else 1.60
    @staticmethod
    def phiFromTiltVec(vx: float, vz: float, roleIdx: int, armsResetMode: ArmsResetModes = ArmsResetModes.BACK) -> float: return float(_phi_from_tilt_njit(float(vx), float(vz), int(roleIdx), int(armsResetMode)))
    @staticmethod
    def defaultLegPrior(edgeIndex: int, dst6: np.ndarray) -> None:
        dst6[:6] = 0.0
        if edgeIndex in (2, 3): dst6[0], dst6[1], dst6[4] = (-0.13 if edgeIndex == 2 else 0.13), -0.02, 0.21
        elif edgeIndex in (4, 5): dst6[1], dst6[4] = -0.21, 0.25
    @staticmethod
    def fillSkeletonTrackers(skeleton: HumanSkeleton, dst: list[Optional[Tracker]]) -> None: pt = skeleton.pos_trackers; hip, waist = pt[6], pt[5]; dst[:] = [hip if hip is not None else waist, waist if hip is not None else None, pt[4] if pt[4] is not None else pt[3], pt[7], pt[8], pt[9], pt[10], pt[15], pt[16]]
    @classmethod
    def getSkeletonTrackers(cls, skeleton: HumanSkeleton) -> list[Optional[Tracker]]: dst: list[Optional[Tracker]] = [None] * 9; cls.fillSkeletonTrackers(skeleton, dst); return dst
    @classmethod
    def _invalid_outcome(cls, conn: np.ndarray, reason: str, stand_locked: bool = False, q_stand: Optional[list[Quaternion]] = None, hy_stand: float = 0.0) -> SolveOutcome: cb = np.asarray(conn, np.bool_).copy(); return SolveOutcome(False, stand_locked, list(q_stand) if q_stand is not None else [Quaternion.IDENTITY] * 9, hy_stand, np.zeros(9), np.zeros(9), np.zeros(9), np.zeros(9, bool), cb, False, np.zeros(9), 0, MountingResult(0, int(np.count_nonzero(cb)), [cls.BODY_PARTS[k] for k in range(9) if cb[k]], False, reason))
    default_leg_prior, fill_skeleton_trackers, get_skeleton_trackers = defaultLegPrior, fillSkeletonTrackers, getSkeletonTrackers
    @classmethod
    def applyOutcomeToSkeleton(cls, outcome: SolveOutcome, skeleton: HumanSkeleton, resetSource: str = "ContinuousAutoMount") -> int:
        yaw_q = lambda r: np.array(qrot_y_s(f32(r)), np.float64); yaw_st, applied = float(outcome.hmdYawStandRad), 0; ref_st = yaw_q(yaw_st)
        for k, tr in enumerate(cls.getSkeletonTrackers(skeleton)):
            if tr is None or (not tr.send_data) or tr.is_external_6dof: continue
            if bool(outcome.confident[k]) and tr.allow_mounting: tr.apply_continuous_mounting_from_stand(np.asarray(outcome.qRawStand[k], np.float64), f32(yaw_st), f32(float(outcome.phiRad[k]))); applied += 1
            elif (not bool(outcome.confident[k])) and tr.allow_reset and tr.needs_reset: tr.reset_full(ref_st)
        if applied > 0:
            pt, head = skeleton.pos_trackers, skeleton.head_tracker; hq = head.get_adjusted_rot() if (head is not None and head.send_data and head.has_rot) else None
            href = yaw_q(hmd_yaw_rad(hq[0], hq[1], hq[2], hq[3])) if (hq is not None and is_finite_quat(hq[0], hq[1], hq[2], hq[3], 1e-24)) else ref_st
            for foot, shin in ((pt[11], pt[9]), (pt[12], pt[10])):
                if foot is None or (not foot.allow_reset) or foot.is_computed or (not foot.send_data) or foot.is_external_6dof: continue
                qs = shin.get_physics_rot() if (shin is not None and shin.send_data and shin.has_rot) else None
                (foot.reset_full if (foot.needs_reset or not foot.has_reset_applied) else foot.reset_yaw)(yaw_q(hmd_yaw_rad(qs[0], qs[1], qs[2], qs[3])) if (qs is not None and is_finite_quat(qs[0], qs[1], qs[2], qs[3], 1e-24) and qrot_s(qs[0], qs[1], qs[2], qs[3], 0.0, 1.0, 0.0)[1] > f32(0.70)) else href)
            for ex in [pt[2], pt[13], pt[14], pt[19], pt[20], pt[17], pt[18]] + ([pt[3]] if pt[4] is not None else []):
                if ex is not None and ex.allow_reset and (not ex.is_computed) and (not ex.has_pos) and ex.send_data and (not ex.is_external_6dof) and (ex.needs_reset or not ex.has_reset_applied): ex.reset_full(href)
            lt, loc = getattr(skeleton, "leg_tweaks", None), getattr(skeleton, "localizer", None)
            if lt is not None:
                if (loc is None or not getattr(loc, "enabled", False)) and hasattr(lt, "reset_floor_level"): lt.reset_floor_level()
                if hasattr(lt, "reset_buffer"): lt.reset_buffer()
            if loc is not None and hasattr(loc, "reset"): loc.reset()
        return applied
    apply_outcome_to_skeleton = applyOutcomeToSkeleton
    @classmethod
    def computeStandBodyWorldYawRad(cls, n: int, tArr: np.ndarray, dtMed: float, hyArr: np.ndarray, hyStand: float, hmdPosFilt: np.ndarray, hmdSpd: np.ndarray, yStand: float, expectedBodyHeightM: float, maxTorsoTiltArr: np.ndarray, torsoConnMask: np.ndarray, cumTorsoWy: np.ndarray, exactTorsoWy: np.ndarray, standRefIdx: int, firstRealSquatIdx: int, lastRealSquatIdx: int, hasExplicitStandWindow: bool) -> float:
        if n < 3: return float(hyStand)
        t_a, hy_a, ph_y, spd_a, tm_a = tArr[:n], hyArr[:n], hmdPosFilt.ravel()[: n * 3][1::3], hmdSpd[:n], torsoConnMask[:n]; dur = float(t_a[-1] - t_a[0]); trim_cut = float(t_a[-1]) - (2.2 if dur >= 4.0 else min(1.5, 0.35 * dur))
        vup = (tm_a != 0) & (maxTorsoTiltArr[:n] <= 8.0) & (ph_y >= yStand - 0.10 * expectedBodyHeightM); byaw = _combine_torso_yaw(tm_a, cumTorsoWy[:, :n], exactTorsoWy[:, :n], standRefIdx, vup)
        h_ok, b_ok, dtl, dtr, vn = np.ones(n, np.bool_), np.ones(n, np.bool_), t_a[1:-1] - t_a[:-2], t_a[2:] - t_a[1:-1], vup[:-2] & vup[2:]; dts, dt0 = dtl + dtr, float(t_a[1] - t_a[0])
        h_ok[1:-1], h_ok[0] = (dtl <= cls.GAP_RESET_SEC) & (dtr <= cls.GAP_RESET_SEC) & (dts > 1e-3) & (np.abs(_wrap_deg_a((hy_a[2:] - hy_a[:-2]) * RAD_TO_DEG)) / np.where(dts > 1e-3, dts, 1.0) <= 12.0), not (dt0 > cls.GAP_RESET_SEC or dt0 <= 1e-3 or abs(wrap_deg((hy_a[1] - hy_a[0]) * RAD_TO_DEG)) / dt0 > 12.0)
        b_ok[1:-1], fdt, dy = (~vn) | (np.abs(_wrap_deg_a((byaw[2:] - byaw[:-2]) * RAD_TO_DEG)) / np.where(vn & (dts != 0.0), dts, 1.0) <= 15.0), np.empty(n), ((hy_a - byaw + math.pi) % _TWO_PI) - math.pi; fdt[:-1], fdt[-1] = np.clip(np.diff(t_a), 0.004, 0.20), float(dtMed)
        all_i = np.flatnonzero(vup & (t_a < trim_cut) & h_ok & b_ok); pre_i, post_i = all_i[all_i < (firstRealSquatIdx if firstRealSquatIdx > 0 else 0)], all_i[all_i >= ((lastRealSquatIdx + 1) if lastRealSquatIdx >= 0 else n)]
        pw_i = post_i[spd_a[post_i] > 0.18]; all_d, pre_d, post_d, pw_d = (float(np.sum(fdt[x])) if x.size else 0.0 for x in (all_i, pre_i, post_i, pw_i)); ba, bw = np.empty(241), np.empty(241)
        def bmed(idx: np.ndarray) -> float:
            cnt, m, s, step = idx.size, 0, 0, max(1, (idx.size + 239) // 240)
            while s < cnt and m < 241: e = min(cnt, s + step); ba[m], bw[m] = dy[idx[(s + e) >> 1]], float(np.sum(fdt[idx[s:e]])); m += 1; s = e
            return _wcirc_med(ba, bw, m)
        inl = lambda idx, med, tol: float(np.sum(fdt[idx[np.abs(_wrap_deg_a((dy[idx] - med) * RAD_TO_DEG)) <= tol]])) if idx.size else 0.0
        if hasExplicitStandWindow: return mp if (post_d >= 3.0 and post_i.size >= 5 and (ip := inl(post_i, mp := bmed(post_i), 8.0)) >= 3.0 and ip >= 0.65 * post_d) else (bmed(all_i) if (all_d >= 0.4 and all_i.size > 0) else float(hyStand))
        if pre_d >= 1.5 and pre_i.size >= 5 and post_d >= 2.0 and post_i.size >= 5 and inl(pre_i, mpre := bmed(pre_i), 5.0) >= 0.65 * pre_d and inl(post_i, mpost := bmed(post_i), 5.0) >= 0.65 * post_d and abs(wrap_deg((mpre - mpost) * RAD_TO_DEG)) <= 4.0 and abs(wrap_deg((mpre - hyStand) * RAD_TO_DEG)) > 3.5 and abs(wrap_deg((mpost - hyStand) * RAD_TO_DEG)) > 3.5: return mpost if post_d >= 3.0 else bmed(all_i)
        return mw if (pw_d >= 3.0 and pw_i.size >= 5 and (iw := inl(pw_i, mw := bmed(pw_i), 6.0)) >= 3.0 and iw >= 0.65 * pw_d and abs(wrap_deg((mw - hyStand) * RAD_TO_DEG)) > 4.0) else float(hyStand)
    @classmethod
    def solveTiltSvdStage(cls, n: int, rawOff: int, tArr: np.ndarray, connMask: np.ndarray, qRawFilt: np.ndarray, hmdPosFilt: np.ndarray, hyArr: np.ndarray, hmdSpd: np.ndarray, rStandCopy: np.ndarray, hyStand: float, yStand: float, expectedBodyHeightM: float, connCopy: np.ndarray, armsCopy: Sequence[ArmsResetModes], dtMed: float, fs: float, padSamples: int, torsoAndArmBoutFallback: bool, standStartIdx: int, standEndIdx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        t_a, cm, ph_y, hy_a, spd_a, r_st, q_sl = tArr[:n], connMask[:n], hmdPosFilt.ravel()[: n * 3][1::3], hyArr[:n], hmdSpd[:n], rStandCopy.reshape(9, 3, 3), _sl(qRawFilt, rawOff, n, 9, 4)
        vx, vz, tilt, cum_wy, ex_wy, max_any, l_t, r_t, max_tt, t_cm = np.zeros((9, n)), np.zeros((9, n)), np.zeros((9, n)), np.zeros((3, n)), np.zeros((3, n)), np.zeros(n), np.full(n, -1.0), np.full(n, -1.0), np.zeros(n), np.zeros(n, np.int32)
        ysc = lambda a, b: (np.sum(a[:, 0, :] * b[:, 2, :], 1) - np.sum(a[:, 2, :] * b[:, 0, :], 1), np.sum(a[:, 0, :] * b[:, 0, :], 1) + np.sum(a[:, 2, :] * b[:, 2, :], 1))
        for k in range(9):
            if (ik := np.flatnonzero((cm & (1 << k)) != 0)).size == 0: continue
            mk, rsk = _q_to_mat3_batch(np.ascontiguousarray(q_sl[ik, k, :])), r_st[k]; vy = np.einsum("nij,j->ni", mk, rsk[1, :]); td = np.arccos(np.clip(vy[:, 1], -1.0, 1.0)) * RAD_TO_DEG
            vx[k, ik], vz[k, ik], tilt[k, ik], max_any[ik] = vy[:, 0], vy[:, 2], td, np.maximum(max_any[ik], td)
            if k in (3, 4): (l_t if k == 3 else r_t)[ik] = td
            if k < 3:
                t_cm[ik] |= 1 << k; max_tt[ik] = np.maximum(max_tt[ik], td); es, ec = ysc(mk, rsk[None, :, :]); ex_wy[k, ik], cv = np.where(es * es + ec * ec < 1e-12, 0.0, np.arctan2(es, ec)), np.zeros(ik.size)
                if ik.size > 1: ds, dc = ysc(mk[1:], mk[:-1]); np.cumsum(np.where(((t_a[ik[1:]] - t_a[ik[:-1]]) <= cls.GAP_RESET_SEC) & (ds * ds + dc * dc >= 1e-12), np.arctan2(ds, dc), 0.0), out=cv[1:])
                pa = np.full(n, -1, dtype=np.intp); pa[ik] = np.arange(ik.size); np.maximum.accumulate(pa, out=pa); cum_wy[k] = np.where(pa >= 0, cv[np.maximum(0, pa)], 0.0)
        th_t, has_sw = np.where((l_t >= 0.0) & (r_t >= 0.0), 0.5 * (l_t + r_t), np.where(l_t >= 0.0, l_t, np.where(r_t >= 0.0, r_t, max_any))), (0 <= standStartIdx < n) and (standEndIdx > standStartIdx)
        lo_r, hi_r = (standStartIdx, min(n, standEndIdx)) if has_sw else (0, max(1, min(int(bi[0]) if (bi := np.flatnonzero((th_t >= 15.0) | (max_tt >= 15.0) | (ph_y < yStand - 0.12 * expectedBodyHeightM))).size else n, max(1, int(2.0 * fs)))))
        ref_i, lag = (lo_r + int(np.argmin(np.where(slm, max_tt[lo_r:hi_r], np.inf)))) if np.any(slm := t_cm[lo_r:hi_r] != 0) else lo_r, max(1, int(0.25 * fs))
        up_f = (t_cm != 0) & (max_tt <= 4.5) & (ph_y >= yStand - 0.05 * expectedBodyHeightM); raw_uy = _combine_torso_yaw(t_cm, cum_wy, ex_wy, ref_i, up_f)
        iz = np.where(~up_f, np.arange(n, dtype=np.intp), -1); np.maximum.accumulate(iz, out=iz); ui = np.where((np.arange(n, dtype=np.intp) - iz) > lag, np.arange(n, dtype=np.intp), -1); np.maximum.accumulate(ui, out=ui); tyaw = np.where(ui >= 0, raw_uy[np.maximum(0, ui - lag)], 0.0)
        if np.any(nz := tyaw != 0.0):
            ca, sa = np.cos(-tyaw), np.sin(-tyaw)
            for k in range(9):
                if np.any(rm := nz & ((cm & (1 << k)) != 0)): xk, zk = vx[k, rm], vz[k, rm]; vx[k, rm], vz[k, rm] = ca[rm] * xk + sa[rm] * zk, -sa[rm] * xk + ca[rm] * zk
        nw_m = ~((spd_a > 0.35) & (ph_y >= yStand - 0.15 * expectedBodyHeightM) & (th_t < 25.0)); max_nw, min_drop, req_bi, (ep_s, ep_e) = (float(np.max(th_t[nw_m])) if np.any(nw_m) else 0.0), 0.15 * expectedBodyHeightM, bool(connCopy[3]) and bool(connCopy[4]), _true_runs(nw_m & (th_t >= 5.0))
        def ep_clean(s: int, e: int, pk_lo: float) -> bool:
            csl = cm[s:e]; return (e - s) >= 5 and pk_lo <= float(np.max(th_t[s:e])) <= 88.0 and (yStand - float(np.min(ph_y[s:e]))) >= min_drop and not ((req_bi and any((float(np.max(tilt[tk, s:e][m])) if np.any(m := (csl & (1 << tk)) != 0) else 0.0) < 20.0 for tk in (3, 4))) or any(np.any(ms := (csl & (1 << sk)) != 0) and float(np.max(tilt[sk, s:e][ms])) > 65.0 for sk in (5, 6)))
        max_csq = max((float(np.max(th_t[s:e])) for s, e in zip(ep_s.tolist(), ep_e.tolist()) if ep_clean(s, e, 25.0)), default=0.0) if max_nw > 92.0 else 0.0; gate_csq, ep_thr, sq_m = max_csq > 0.0, max(10.0, 0.50 * (max_csq if max_csq > 0.0 else max_nw)), np.zeros(n, np.bool_)
        for s, e in zip(ep_s.tolist(), ep_e.tolist()):
            if (ep_clean(s, e, ep_thr) if gate_csq else (float(np.max(th_t[s:e])) >= ep_thr)): sq_m[max(0, s - padSamples) : min(n, e + padSamples)] = True
        frs, lrs = (-1, -1)
        if int(np.count_nonzero(sq_m)) >= 15:
            if (rsq := np.flatnonzero(sq_m & ((th_t >= 12.0) | (max_tt >= 12.0)))).size: frs, lrs = int(rsq[0]), int(rsq[-1])
        else: sq_m[:] = True
        wy_st = cls.computeStandBodyWorldYawRad(n, t_a, dtMed, hy_a, hyStand, hmdPosFilt, spd_a, yStand, expectedBodyHeightM, max_tt, t_cm, cum_wy, ex_wy, ref_i, frs, lrs, has_sw)
        deep_m = sq_m & (th_t >= 0.70 * max(float(np.max(th_t[sq_m])) if np.any(sq_m) else 0.0, 1.0)); deep_m = deep_m if int(np.count_nonzero(deep_m)) >= 3 else sq_m.copy()
        phi, pk_a, pl_a, conf, bm, bdm, bad_dy = np.zeros(9), np.zeros(9), np.zeros(9), np.zeros(9, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_), (lambda s_y, s_h: (yStand - float(np.min(s_y))) < 0.18 * expectedBodyHeightM or _max_yaw_dev_deg(s_h) > 28.0)
        for k in range(9):
            if not bool(connCopy[k]): continue
            am = int(armsCopy[k]); ok, phi[k], pk_a[k], pl_a[k] = _solve_tracker_huber_svd(vx[k], vz[k], tilt[k], cm, sq_m, deep_m, k, am, cls.ACTIVE_TILT_DEG, cls.MIN_PEAK_TILT_DEG, cls.MIN_PLANARITY)
            conf[k], is_th, is_sh = ok, k in (3, 4), k in (5, 6); sd_leg = (not torsoAndArmBoutFallback) and (is_th or is_sh) and (pk_a[k] > 92.0)
            if ok or not (k in (7, 8) or (torsoAndArmBoutFallback and k <= 6) or sd_leg): continue
            oth, min_tb, b_sc, b_phi, b_pk, b_pl = (4 if k == 3 else 3), max(5, int(0.8 * fs)), -1.0, phi[k], pk_a[k], pl_a[k]
            for s, e in zip(*[x.tolist() for x in _true_runs(nw_m & (tilt[k] >= 5.0))]):
                if (epk := float(np.max(tilt[k, s:e]))) < cls.MIN_PEAK_TILT_DEG or (e - s) < 5: continue
                pl, pr = max(0, s - padSamples), min(n, e + padSamples); bm_sl, bdm_sl, min_bp = True, tilt[k, pl:pr] >= 0.70 * epk, (6.0 if sd_leg else 0.0)
                if is_th:
                    if epk < 28.0 or (e - s) < min_tb: continue
                    if epk <= 92.0:
                        if (not np.any(sq_m[pl:pr])) or bad_dy(ph_y[pl:pr], hy_a[pl:pr]) or (bool(connCopy[oth]) and float(np.max(tilt[oth, pl:pr])) < 25.0): continue
                        min_bp = 6.0 if sd_leg else 12.0
                    else:
                        sl_t, sl_d = tilt[k, pl:pr], yStand - ph_y[pl:pr]; tok = nw_m[pl:pr] & (sl_t >= 12.0) & (sl_t <= 70.0) & (sl_d >= 0.12 * expectedBodyHeightM) & ((~bool(connCopy[oth])) | ((tilt[oth, pl:pr] >= 10.0) & (tilt[oth, pl:pr] <= 85.0))) & ((~bool(connCopy[k + 2])) | (tilt[k + 2, pl:pr] <= 65.0))
                        if int(np.count_nonzero(tok)) < max(5, int(0.45 * fs)) or (tpk := float(np.max(sl_t[tok]))) < 28.0 or not (bool(np.any(sq_m[pl:pr][tok])) or gate_csq) or float(np.max(sl_d[tok])) < 0.18 * expectedBodyHeightM or _max_yaw_dev_deg(hy_a[pl:pr][tok]) > 28.0: continue
                        bm_sl, bdm_sl, min_bp = tok, tok & (sl_t >= 0.70 * tpk), 6.0
                elif sd_leg and is_sh and (epk > 92.0 or bad_dy(ph_y[pl:pr], hy_a[pl:pr])): continue
                bm[:] = False; bdm[:] = False; bm[pl:pr], bdm[pl:pr] = bm_sl, bdm_sl; ok_b, pb, pkb, plb = _solve_tracker_huber_svd(vx[k], vz[k], tilt[k], cm, bm, bdm, k, am, cls.ACTIVE_TILT_DEG, cls.MIN_PEAK_TILT_DEG, cls.MIN_PLANARITY)
                if ok_b and (min_bp == 0.0 or plb >= min_bp) and (plb * pkb) > b_sc: b_sc, b_phi, b_pk, b_pl = plb * pkb, pb, pkb, plb
            if b_sc > 0.0: phi[k], pk_a[k], pl_a[k], conf[k] = b_phi, b_pk, b_pl, True
        return phi, pk_a, pl_a, conf, wy_st, th_t
    @classmethod
    def solveUpperArmFromHandXyz(cls, n: int, rawOff: int, tArr: np.ndarray, connMask: np.ndarray, qRawFilt: np.ndarray, phFilt: np.ndarray, qhFilt: np.ndarray, rStandCh: np.ndarray, rStandUa: np.ndarray, phiChest: float, hyRefOut: float, armIdx: int, sideSgn: float, hasHand: np.ndarray, handPos: np.ndarray, headShift: float, neckLength: float, shouldersWidth: float, shouldersDistance: float, upperArmLength: float, lowerArmLength: float) -> Optional[float]:
        if n < 35 or len(hasHand) < n or handPos.size < n * 3: return None
        req, max_r, cm, hh, hp, ph, qh = (1 << 2) | (1 << armIdx), max(1.45, 0.5 * shouldersWidth + shouldersDistance + upperArmLength + lowerArmLength + 0.40), np.asarray(connMask[:n], np.int32), np.asarray(hasHand[:n], np.bool_), _sl(handPos, 0, n, 3), _sl(phFilt, 0, n, 3), _sl(qhFilt, 0, n, 4)
        if (cand := np.flatnonzero(((cm & req) == req) & hh & _finite_nz3(hp))).size < 35: return None
        rh_c = _q_to_mat3_batch(np.ascontiguousarray(qh[cand]))
        if (cand := cand[np.linalg.norm(hp[cand] - (ph[cand] + headShift * rh_c[:, :, 2] - neckLength * rh_c[:, :, 1]), axis=1) <= max_r]).size < 35 or (gbm := _hand_teleport_filter(cand.astype(np.int64), hp, tArr[:n], cm, hh, req, n))[1] < 35: return None
        gi, m = gbm[0][: gbm[1]], gbm[1]; hp_f = np.empty((m, 3)); zp_filtfilt_exact(np.ascontiguousarray(hp[gi]), m, 3, np.ascontiguousarray(tArr[gi]), 1.0 / (_TWO_PI * cls.ORIENT_FILT_FC_HZ), _ZETA_B, cls.GAP_RESET_SEC, hp_f)
        rh_g, q3 = _q_to_mat3_batch(np.ascontiguousarray(qh[gi])), np.asarray(qRawFilt, np.float64).reshape(-1, 9, 4)
        rch = np.einsum("ij,njk->nik", _rot_y_m3(hyRefOut + phiChest), _q_to_mat3_batch(np.ascontiguousarray(q3[rawOff + gi, 2, :])) @ (rStandCh.reshape(3, 3).T @ _rot_y_m3(-phiChest)))
        p_sh = np.ascontiguousarray(ph[gi] + headShift * rh_g[:, :, 2] - neckLength * rh_g[:, :, 1] + np.einsum("nij,j->ni", rch, np.array((sideSgn * 0.5 * shouldersWidth, -shouldersDistance, 0.0))))
        m_rel = np.ascontiguousarray(_q_to_mat3_batch(np.ascontiguousarray(q3[rawOff + gi, armIdx, :])) @ rStandUa.reshape(3, 3).T); rel = hp_f - p_sh
        ok, res_phi = _solve_arm_hand_scan(m_rel, p_sh, hp_f, hyRefOut, upperArmLength, lowerArmLength, math.sqrt(float(np.mean(np.sum((hp_f - np.mean(hp_f, 0)) ** 2, 1)))), math.sqrt(float(np.mean(np.sum((rel - np.mean(rel, 0)) ** 2, 1)))), float(np.percentile(np.arccos(np.clip(m_rel[:, 1, 1], -1.0, 1.0)) * RAD_TO_DEG, 92.0)))
        return float(res_phi) if ok else None
    @classmethod
    def _run_mermaid_walk_polish(cls, n: int, raw_off: int, t_a: np.ndarray, cm: np.ndarray, q_raw: np.ndarray, a_raw: np.ndarray, ph_f: np.ndarray, hy_a: np.ndarray, hvx: np.ndarray, hvz: np.ndarray, hspd: np.ndarray, r_st: np.ndarray, hy_st: float, y_st: float, exp_h: float, phi: np.ndarray, conf: np.ndarray, th_t: np.ndarray, u_priors: Optional[Sequence[np.ndarray]], learned_u: bool) -> tuple[int, bool, np.ndarray]:
        delta, fs = np.zeros(9), 1.0 / _med_dt(t_a); s_fs, min_fwd, a_sl, q_sl = fs / 25.0, max(cls.MERMAID_MIN_FWD_SAMPLES, int(round(cls.MERMAID_MIN_FWD_SEC * fs))), _sl(a_raw, raw_off, n, 9, 3), _sl(q_raw, raw_off, n, 9, 4)
        a_ch = _rot_xz_vec(a_sl[:, 2, :], hy_st + (float(phi[2]) if conf[2] else 0.0)); zp_svf4_and_accel(a_ch.ravel(), n, 3, t_a, cls.SVF_FC_HZ, cls.GAP_RESET_SEC, a_ch.ravel(), None)
        col1_y = lambda k: np.einsum("nj,j->n", _q_to_mat3_batch(np.ascontiguousarray(q_sl[:, k, :]))[:, 1, :], r_st[k].reshape(3, 3)[1, :])
        up_f = _svf_time_mask(t_a, cls.GAP_RESET_SEC, cls.SVF_WARMUP_SEC, ph_f.ravel()[: n * 3][1::3], y_st, exp_h) & (col1_y(2) >= 0.78) & (col1_y(0) >= 0.78) & (np.minimum(col1_y(3) if conf[3] else np.ones(n), col1_y(4) if conf[4] else np.ones(n)) >= 0.65) & (np.linalg.norm(a_ch, axis=1) <= 3.2) & (np.abs(a_ch[:, 1]) <= 2.8)
        fwd_f = _fwd_mask(up_f, hspd, hvx, hvz, hy_a); tot_fwd = int(np.count_nonzero(fwd_f)); ws_i = int(np.searchsorted(t_a - t_a[0], cls.SVF_WARMUP_SEC, side="left")); dsq = np.flatnonzero((th_t[ws_i:n] >= 25.0) & (~up_f[ws_i:n]))
        wa = min(n, (ws_i + int(dsq[-1]) + 1 if dsq.size else ws_i) + int(1.5 * fs)); iw0 = wa if int(np.count_nonzero(fwd_f[wa:n])) >= min_fwd else ws_i; nw = n - iw0
        if tot_fwd < min_fwd or nw < max(50, int(1.5 * fs)): return tot_fwd, False, delta
        ac_xz2, up_w = a_ch[iw0:n, 0] ** 2 + a_ch[iw0:n, 2] ** 2, up_f[iw0:n]; n_up = int(np.count_nonzero(up_w)); up_fr, ac_tr, mb_w = n_up / nw, (float(np.sum(np.sqrt(ac_xz2[up_w]))) / n_up if n_up else 0.0), up_w.copy()
        if ac_tr > 0.95:
            win, pr, ji = max(3, int(fs + 0.5)), np.concatenate(([0.0], np.cumsum(ac_xz2))), np.arange(nw); hlf = win >> 1
            if int(np.count_nonzero(cand := up_w & (np.sqrt(np.maximum(0.0, (pr[np.minimum(nw, ji + win - hlf)] - pr[np.maximum(0, ji - hlf)]) / win)) <= 1.35))) >= int(6.0 * fs): mb_w, ac_tr = cand, float(np.mean(np.sqrt(ac_xz2[cand])))
        d_e, inf_e, r_v, r_h = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4, np.bool_)
        if int(np.count_nonzero(mb_w)) >= max(25, int(fs)) and conf[0] and (conf[3] or conf[4]):
            has_acc, u6, ho, filt = np.any(np.abs(a_sl) >= 0.05, axis=(0, 2)), np.zeros(6), np.zeros(2), (lambda k: _filter_svf4_tracker(n, raw_off, k, t_a, q_raw, a_raw, r_st[k], hy_st, float(phi[k])))
            def solve_e(le: int, afp: np.ndarray, kfp: np.ndarray, afc: np.ndarray, kfc: np.ndarray) -> None:
                ei, pk, ck = cls._LEG_EDGES[le]; _edge_u6(u_priors, ei, u6)
                if (sj := np.flatnonzero(mb_w & ((cm[iw0:n] & ((1 << pk) | (1 << ck))) == ((1 << pk) | (1 << ck))))).size >= 10: d_e[le], inf_e[le], r_v[le] = _align_svf(afp, kfp, afc, kfc, u6[:3], u6[3:], iw0 + sj, 6, s_fs, ho, True); r_h[le] = True
            af0, kf0 = filt(0) if has_acc[0] else (None, None)
            for lt, ls, tk, sk in ((0, 2, 3, 5), (1, 3, 4, 6)):
                if conf[tk] and has_acc[tk]:
                    aft, kft = filt(tk)
                    if af0 is not None: solve_e(lt, af0, kf0, aft, kft)
                    if conf[sk] and has_acc[sk]: solve_e(ls, aft, kft, *filt(sk))
        mr = float(np.mean(r_v[r_h])) if np.any(r_h) else 0.0; bs, bf, svf_d, svf_i, svf_m = (0.20 <= ac_tr <= 1.25) and mr >= 0.85 and up_fr >= 0.45, (not learned_u) and (0.20 <= ac_tr <= 1.25) and mr >= 0.75 and up_fr >= 0.45, np.zeros(9), np.zeros(9), np.zeros(9, np.bool_)
        for lt, ls, tk, sk in ((0, 2, 3, 5), (1, 3, 4, 6)):
            if conf[tk] and inf_e[lt] >= cls.MIN_EDGE_INFO_25HZ: svf_d[tk], svf_i[tk], svf_m[tk] = wrap_deg(d_e[lt] * RAD_TO_DEG), inf_e[lt], True
            if conf[sk] and svf_m[tk] and inf_e[ls] >= cls.MIN_EDGE_INFO_25HZ: svf_d[sk], svf_i[sk], svf_m[sk] = wrap_deg((d_e[lt] + d_e[ls]) * RAD_TO_DEG), inf_e[ls], True
        f_idx = iw0 + np.flatnonzero(fwd_f[iw0:n]); nf, applied = int(f_idx.size), False; wsw_d, wsw_v = _leg_wsw_all(q_sl, r_st, hy_st, phi, conf, f_idx, hvx, hvz) if nf >= min_fwd else (np.zeros(9), np.zeros(9, np.bool_))
        if up_fr >= 0.45 and (bs or bf) and nf >= min_fwd:
            for k in cls.LEG_INDICES:
                if not conf[k]: continue
                ka, kw, ko = svf_d[k], wsw_d[k], bool(wsw_v[k]); ao, db, rw = bool(svf_m[k]) and (bs or (bf and ko)) and svf_i[k] >= cls.MIN_EDGE_INFO_25HZ, (5.5 if k in (3, 4) else 12.0), (6.0 if k in (3, 4) else 4.0)
                if ao and ko and (ka * kw > 0.0) and abs(wrap_deg(ka - kw)) <= 14.0 and (mg := abs(v := 0.55 * ka + 0.45 * kw)) > db: s = min(1.0, (mg - db) / rw); delta[k] = math.copysign((mg - 0.5 * db * (1.0 - 0.7 * s)) * s, v); applied = True
                elif ao and (not ko) and (mg := abs(ka)) > (g := max(db + 3.0, 10.0)): s = min(1.0, (mg - g) / 6.0); delta[k] = math.copysign((mg - 3.5 * (1.0 - 0.5 * s)) * s, ka); applied = True
        return nf, applied, delta
    @classmethod
    def _run_non_squat_walk_fallback(cls, n: int, raw_off: int, t_a: np.ndarray, cm: np.ndarray, conn: np.ndarray, q_raw: np.ndarray, a_raw: np.ndarray, ph_f: np.ndarray, ph_raw: np.ndarray, qh_raw: np.ndarray, hy_a: np.ndarray, hvx: np.ndarray, hvz: np.ndarray, hspd: np.ndarray, r_st: np.ndarray, hy_st: float, y_st: float, exp_h: float, phi: np.ndarray, conf: np.ndarray, u_priors: Optional[Sequence[np.ndarray]]) -> tuple[int, bool]:
        fs = 1.0 / _med_dt(t_a); s_fs, a_sl = fs / 25.0, _sl(a_raw, raw_off, n, 9, 3)
        if float(np.max(np.abs(a_sl[:, 0, :]))) < 0.05 or float(np.max(np.abs(a_sl[:, 2, :]))) < 0.05: return 0, False
        up_b = _svf_time_mask(t_a, cls.GAP_RESET_SEC, cls.SVF_WARMUP_SEC, ph_f.ravel()[: n * 3][1::3], y_st, exp_h); f_idx = np.flatnonzero(_fwd_mask(up_b, hspd, hvx, hvz, hy_a)); nf = int(f_idx.size)
        if int(np.count_nonzero(up_b)) < max(50, int(2.0 * fs)): return nf, False
        ho, applied, min_sel, filt = np.zeros(2), False, max(25, int(fs)), (lambda k, ph: _filter_svf4_tracker(n, raw_off, k, t_a, q_raw, a_raw, r_st[k], hy_st, ph))
        def align(pi: int, ci: int, afp: np.ndarray, kfp: np.ndarray, afc: np.ndarray, kfc: np.ndarray, up: Any, uc: Any) -> tuple[float, float]: req = (1 << ci) | ((1 << pi) if pi >= 0 else 0); sel = np.flatnonzero(up_b & ((cm & req) == req)); return _align_svf(afp, kfp, afc, kfc, up, uc, sel, 8, s_fs, ho)[:2] if sel.size >= min_sel else (0.0, 0.0)
        if not conf[2]:
            afh, kfh = np.empty(n * 3), np.empty(n * 9); zp_svf4_and_accel(np.ascontiguousarray(ph_raw.ravel()[: n * 3], np.float64), n, 3, t_a, cls.SVF_FC_HZ, cls.GAP_RESET_SEC, None, afh); zp_svf4_and_accel(_q_to_mat3_batch(np.ascontiguousarray(_sl(qh_raw, 0, n, 4))).ravel(), n, 9, t_a, cls.SVF_FC_HZ, cls.GAP_RESET_SEC, None, kfh)
            if (ti := align(-1, 2, afh.reshape(n, 3), kfh.reshape(n, 3, 3), *filt(2, 0.0), (0.0, -0.08, 0.13), (0.0, 0.18, 0.0)))[1] >= cls.NONSQUAT_MIN_EDGE_INFO_25HZ: phi[2], conf[2], applied = ti[0], True, True
        if not conf[2]: return nf, False
        af2, kf2 = filt(2, float(phi[2]))
        for pk, ck, up, uc in ((2, 1, (0.0, -0.18, 0.0), (0.0, 0.10, 0.0)), (1, 0, (0.0, -0.10, 0.0), (0.0, 0.12, 0.0)), (2, 0, (0.0, -0.35, 0.0), (0.0, 0.12, 0.0))):
            if conn[ck] and (not conf[ck]) and conf[pk] and (pk != 1 or conn[1]) and (ti := align(pk, ck, *((af2, kf2) if pk == 2 else filt(pk, float(phi[pk]))), *filt(ck, 0.0), up, uc))[1] >= cls.NONSQUAT_MIN_EDGE_INFO_25HZ: phi[ck], conf[ck], applied = ti[0], True, True
        if not conf[0]: return nf, applied
        af0, kf0, u6 = *filt(0, float(phi[0])), np.zeros(6); wsw_d, wsw_v = _leg_wsw_all(_sl(q_raw, raw_off, n, 9, 4), r_st, hy_st, None, conn, f_idx, hvx, hvz) if nf >= max(cls.MERMAID_MIN_FWD_SAMPLES, int(round(cls.MERMAID_MIN_FWD_SEC * fs))) else (np.zeros(9), np.zeros(9, np.bool_))
        for le, (ei, pk, ck) in enumerate(cls._LEG_EDGES):
            if (not conn[ck]) or conf[ck] or (le >= 2 and not conf[pk]): continue
            _edge_u6(u_priors, ei, u6); th, inf = align(pk, ck, *((af0, kf0) if le < 2 else filt(pk, float(phi[pk]))), *filt(ck, 0.0), u6[:3], u6[3:])
            if inf >= cls.NONSQUAT_MIN_EDGE_INFO_25HZ and ((not wsw_v[ck]) or min(abs(wrap_deg(th * RAD_TO_DEG - wsw_d[ck])), abs(wrap_deg(th * RAD_TO_DEG - wrap_deg(wsw_d[ck] + 180.0)))) <= 40.0): phi[ck], conf[ck], applied = th, True, True
        return nf, applied
    @classmethod
    def solveFromPrimitiveArrays(cls, n: int, rawOff: int, tArr: np.ndarray, connMask: np.ndarray, qRawFilt: np.ndarray, qRawFloat: np.ndarray, aRaw: np.ndarray, hmdPosFilt: np.ndarray, hmdRotFilt: np.ndarray, hmdPosRawFloat: np.ndarray, hmdRotRawFloat: np.ndarray, rStandCopy: np.ndarray, qStandCopy: list[Quaternion], hyStand: float, yStand: float, connCopy: np.ndarray, armsCopy: Sequence[ArmsResetModes], hasHandL: Optional[np.ndarray] = None, handPosL: Optional[np.ndarray] = None, hasHandR: Optional[np.ndarray] = None, handPosR: Optional[np.ndarray] = None, uNomPriors: Optional[Sequence[np.ndarray]] = None, usingLearnedU: bool = False, torsoAndArmBoutFallback: bool = False, allowNonSquatWalkFallback: bool = False, standStartIdx: int = -1, standEndIdx: int = -1, headShift: float = 0.10, neckLength: float = 0.10, shouldersWidth: float = 0.35, shouldersDistance: float = 0.08, upperArmLength: float = 0.26, lowerArmLength: float = 0.26, upperChestLen: float = 0.16, chestLen: float = 0.16, waistLen: float = 0.20, hipLen: float = 0.04, upperLegLen: float = 0.42, lowerLegLen: float = 0.50, hipsWidth: float = 0.26, computeStrapWarmStart: bool = False) -> SolveOutcome:
        conn_b, t_a, cm, exp_h = np.asarray(connCopy, np.bool_).copy(), np.asarray(tArr[:n], np.float64), np.asarray(connMask[:n], np.int32), cls.computeExpectedStandingBodyHeightM(neckLength, upperChestLen, chestLen, waistLen, hipLen, upperLegLen, lowerLegLen)
        dt_m = _med_dt(t_a); fs, pad_s, hy_a, hvel = 1.0 / dt_m, max(2, int(0.20 / dt_m + 0.5)), _hmd_yaw_batch(np.ascontiguousarray(_sl(hmdRotFilt, 0, n, 4))), np.empty((n, 3))
        central_diff1_non_uniform(hmdPosFilt, n, 3, t_a, cls.GAP_RESET_SEC, hvel); hvx, hvz = hvel[:, 0].copy(), hvel[:, 2].copy(); hspd = np.hypot(hvx, hvz)
        phi, pk, pl, conf, wy_st, th_t = cls.solveTiltSvdStage(n, rawOff, t_a, cm, qRawFilt, hmdPosFilt, hy_a, hspd, rStandCopy, hyStand, yStand, exp_h, conn_b, armsCopy, dt_m, fs, pad_s, torsoAndArmBoutFallback, standStartIdx, standEndIdx); m_del, m_ref, w_fwd, ns_app = np.zeros(9), False, 0, False
        if conf[0] and conf[2] and (conf[3] or conf[4]) and n >= max(100, int(4.0 * fs)):
            w_fwd, w_app, wd = cls._run_mermaid_walk_polish(n, rawOff, t_a, cm, qRawFloat, aRaw, hmdPosFilt, hy_a, hvx, hvz, hspd, rStandCopy, wy_st, yStand, exp_h, phi, conf, th_t, uNomPriors, usingLearnedU)
            if w_app:
                for k in cls.LEG_INDICES:
                    if conf[k] and abs(wd[k]) > 1e-4: m_del[k], phi[k], m_ref = wd[k], wrap_rad(phi[k] + wd[k] * DEG_TO_RAD), True
        elif allowNonSquatWalkFallback and conn_b[0] and conn_b[2] and n >= max(100, int(5.0 * fs)) and (t_a[-1] - t_a[0]) >= 5.0: w_fwd, ns_app = cls._run_non_squat_walk_fallback(n, rawOff, t_a, cm, conn_b, qRawFloat, aRaw, hmdPosFilt, hmdPosRawFloat, hmdRotRawFloat, hy_a, hvx, hvz, hspd, rStandCopy, wy_st, yStand, exp_h, phi, conf, uNomPriors)
        if conf[2]:
            for ak, hh, hp, sgn in ((7, hasHandL, handPosL, -1.0), (8, hasHandR, handPosR, 1.0)):
                if conn_b[ak] and hh is not None and hp is not None and not (conf[ak] and pk[ak] >= 20.0 and pl[ak] >= 3.5) and (sp := cls.solveUpperArmFromHandXyz(n, rawOff, t_a, cm, qRawFilt, hmdPosFilt, hmdRotFilt, rStandCopy[2], rStandCopy[ak], float(phi[2]), wy_st, ak, sgn, hh, hp, headShift, neckLength, shouldersWidth, shouldersDistance, upperArmLength, lowerArmLength)) is not None: phi[ak], conf[ak] = sp, True
        skipped, app_c, tot_c = [cls.BODY_PARTS[k] for k in range(9) if conn_b[k] and not conf[k]], int(np.count_nonzero(conn_b & conf)), int(np.count_nonzero(conn_b))
        warm = _build_strap_warm_start(n, rawOff, t_a, cm, conn_b, conf, qRawFilt, aRaw, rStandCopy, wy_st, phi, upperChestLen=upperChestLen, chestLen=chestLen, waistLen=waistLen, hipLen=hipLen, upperLegLen=upperLegLen, lowerLegLen=lowerLegLen, upperArmLength=upperArmLength, hipsWidth=hipsWidth, shouldersWidth=shouldersWidth) if (computeStrapWarmStart and app_c > 0 and n >= 25) else None
        return SolveOutcome(app_c > 0, True, list(qStandCopy), wy_st, phi, pk, pl, conf, conn_b, m_ref, m_del, w_fwd, MountingResult(app_c, tot_c, skipped, m_ref, f"Applied {app_c}/{tot_c} trackers" + (" (Mermaid-Legs refined)" if m_ref else "") + (" (ZP-SVF4 walk)" if ns_app else "") + (f"; skipped {', '.join(skipped)}" if skipped else "")), warm)
    @classmethod
    def solveBatchWithSmartStand(cls, nTotal: int, tSec: np.ndarray, connMask: np.ndarray, qRaw: np.ndarray, aRaw: np.ndarray, hmdPos: np.ndarray, hmdRot: np.ndarray, connCopy: np.ndarray, armsCopy: Sequence[ArmsResetModes], hasHandL: Optional[np.ndarray] = None, handPosL: Optional[np.ndarray] = None, hasHandR: Optional[np.ndarray] = None, handPosR: Optional[np.ndarray] = None, uNomPriors: Optional[Sequence[np.ndarray]] = None, usingLearnedU: bool = False, allowNonSquatWalkFallback: bool = False, outFilteredHmdPos: Optional[np.ndarray] = None, outFilteredHmdRot: Optional[np.ndarray] = None, outFilteredQRaw: Optional[np.ndarray] = None, headShift: float = 0.10, neckLength: float = 0.10, shouldersWidth: float = 0.35, shouldersDistance: float = 0.08, upperArmLength: float = 0.26, lowerArmLength: float = 0.26, upperChestLen: float = 0.16, chestLen: float = 0.16, waistLen: float = 0.20, hipLen: float = 0.04, upperLegLen: float = 0.42, lowerLegLen: float = 0.50, hipsWidth: float = 0.26, computeStrapWarmStart: bool = False) -> SolveOutcome:
        conn_b = np.asarray(connCopy, np.bool_)
        if nTotal < 10 or not np.any(conn_b): return cls._invalid_outcome(conn_b, "Not enough frames captured")
        t_a, cm, exp_h = np.asarray(tSec[:nTotal], np.float64), np.asarray(connMask[:nTotal], np.int32), cls.computeExpectedStandingBodyHeightM(neckLength, upperChestLen, chestLen, waistLen, hipLen, upperLegLen, lowerLegLen)
        ph_f, qh_f, qr_f = (np.empty(nTotal * 3) if outFilteredHmdPos is None else outFilteredHmdPos), (np.empty(nTotal * 4) if outFilteredHmdRot is None else outFilteredHmdRot), np.empty((nTotal, 9, 4)); _smooth_capture(nTotal, t_a, cm, conn_b, qRaw, hmdPos, hmdRot, ph_f, qh_f, qr_f)
        if outFilteredQRaw is not None: outFilteredQRaw.ravel()[: nTotal * 36] = qr_f.ravel()
        t0 = float(t_a[0]); i_set = int(np.searchsorted(t_a - t0, 1.0, side="left")) if (t_a[-1] - t0) >= 15.0 else 0; i_set = 0 if i_set >= nTotal - 10 else i_set
        wl, core_k, om, dt_s, qh2, bm = int(clamp(float(int(1.25 / _med_dt(t_a) + 0.5)), 8.0, float(max(8, nTotal - i_set)))), (7 if np.any(conn_b[:7]) else 9), np.zeros(nTotal), np.maximum(1e-3, np.diff(t_a)), _sl(qh_f, 0, nTotal, 4), cm[:-1] & cm[1:]; mos = _q_angle_deg_batch(qh2[:-1], qh2[1:]) / dt_s
        for k in range(core_k):
            if np.any(bk := (bm & (1 << k)) != 0): mos = np.where(bk & ((dk := _q_angle_deg_batch(np.ascontiguousarray(qr_f[:-1, k, :]), np.ascontiguousarray(qr_f[1:, k, :])) / dt_s) > mos), dk, mos)
        om[1:], om[0], best_s, n_av = mos, mos[0], i_set, nTotal - i_set
        if n_av >= wl:
            nw, pha, pra = n_av - wl + 1, _sl(ph_f, i_set, n_av, 3), _sl(hmdPos, i_set, n_av, 3); ya, oma, vh = pha[:, 1], om[i_set:nTotal], _finite_nz3(pha) & _finite_nz3(pra); wsum = lambda x: (p := np.concatenate(([0.0], np.cumsum(x))))[wl:] - p[:-wl]
            mys, my2, moms, hw = wsum(ya) / wl, wsum(ya * ya) / wl, wsum(oma) / wl, wsum(vh.astype(np.float64)) == wl; sys_, min_ys, pk_oms, hpen = np.sqrt(np.maximum(0.0, my2 - mys * mys)), _slide_ext(ya, wl, np.minimum, np.inf), _slide_ext(oma, wl, np.maximum, -np.inf), np.zeros(nw)
            if hasHandL is not None and handPosL is not None and hasHandR is not None and handPosR is not None and np.any(bhm := wsum((np.asarray(hasHandL[i_set:nTotal], np.bool_) & np.asarray(hasHandR[i_set:nTotal], np.bool_)).astype(np.float64)) > 0.8 * wl):
                lm, rm = wsum(_sl(handPosL, i_set, n_av, 3)[:, 1]) / wl, wsum(_sl(handPosR, i_set, n_av, 3)[:, 1]) / wl; hpen = np.where(bhm, 25.0 * np.maximum(0.0, np.abs(lm - rm) - 0.12) + 35.0 * np.maximum(0.0, np.maximum(lm, rm) - (mys - 0.65)), 0.0)
            any_vh = bool(np.any(hw)); qm, qfm = (moms < 10.0) & (pk_oms < 25.0) & (sys_ < 0.018) & hw, (moms < 15.0) & hw; href = float(np.percentile(mys[qm] if np.any(qm) else (mys[qfm] if np.any(qfm) else ya), 90.0))
            if np.any(ok_w := ((~any_vh) | hw) & (min_ys >= href - 0.06) & (moms < 12.0)): best_s = i_set + int(np.argmin(np.where(ok_w, moms + 0.08 * pk_oms + 50.0 * np.maximum(0.0, href - mys) + 80.0 * sys_ + 0.015 * (t_a[i_set : i_set + nw] - t0) + hpen, np.inf)))
            else:
                fok = (~any_vh) | hw; bw = int(np.argmin(np.where(fok, moms + 0.05 * pk_oms - 50.0 * mys + hpen, np.inf)))
                if (not fok[bw]) or moms[bw] > 25.0: return cls._invalid_outcome(conn_b, "Stand pose not locked")
                best_s = i_set + bw
        we = min(nTotal, best_s + wl); hy_st = _circ_mean(_hmd_yaw_batch(np.ascontiguousarray(qh2[best_s:we]))); phw, prw = _sl(ph_f, best_s, we - best_s, 3), _sl(hmdPos, best_s, we - best_s, 3); yok = _finite_nz3(phw) & _finite_nz3(prw)
        y_st, r_st, q_st = (float(np.mean(phw[yok, 1])) if np.any(yok) else exp_h), np.tile(np.eye(3).ravel(), (9, 1)), [Quaternion.IDENTITY] * 9
        for k in range(9):
            if np.any(sel := (cm[best_s:we] & (1 << k)) != 0): r_st[k], q_st[k] = _so3_mean(_q_to_mat3_batch(np.ascontiguousarray(qr_f[best_s:we][sel, k, :])))
        eo = i_set if (i_set > 0 and nTotal - i_set >= 10) else 0; nev = nTotal - eo; sl1, sl3 = (lambda a: a if (a is None or eo == 0 or len(a) < nTotal) else a[eo:nTotal].copy()), (lambda a: a if (a is None or eo == 0 or a.size < nTotal * 3) else a.ravel()[eo * 3 : nTotal * 3].copy())
        return cls.solveFromPrimitiveArrays(nev, eo, t_a[eo:nTotal], cm[eo:nTotal], qr_f, qRaw, aRaw, ph_f.ravel()[eo * 3 : nTotal * 3], qh_f.ravel()[eo * 4 : nTotal * 4], hmdPos.ravel()[eo * 3 : nTotal * 3], hmdRot.ravel()[eo * 4 : nTotal * 4], r_st, q_st, hy_st, y_st, conn_b, armsCopy, sl1(hasHandL), sl3(handPosL), sl1(hasHandR), sl3(handPosR), uNomPriors, usingLearnedU, True, allowNonSquatWalkFallback, int(clamp(best_s - eo, 0, max(0, nev - 1))), int(clamp(we - eo, 1, nev)), headShift, neckLength, shouldersWidth, shouldersDistance, upperArmLength, lowerArmLength, upperChestLen, chestLen, waistLen, hipLen, upperLegLen, lowerLegLen, hipsWidth, computeStrapWarmStart)
    solve_batch_with_smart_stand = solveBatchWithSmartStand

    def __init__(self) -> None:
        self._lock, self._state, self._start_ns, self._last_elapsed, self._stand_locked, self._hy_stand, self._y_stand, self._exp_h = threading.RLock(), State.IDLE, 0, 0.0, False, 0.0, 1.60, 1.60
        self._r_stand, self._q_stand, self._conn, self._arms, self._st_buf = np.tile(np.eye(3).ravel(), (9, 1)), [Quaternion.IDENTITY] * 9, np.zeros(9, np.bool_), [ArmsResetModes.BACK] * 9, None
        self._st_head = self._st_cnt = self._d_idx = self._w_fwd = self._l_hc = self._l_hw = 0; self._d_stride, self._still_t, self._still_y, self._sq_pk = 1, -1.0, 0.0, 0.0
        self._cap = IkCaptureBuffer(k_slots=9, use_bitmasks=True, track_fresh_mask=False, include_hand_rot_and_reset=False, initial_cap=2048, max_frames=24_000)
        self._tr_scr: list[Optional[Tracker]] = [None] * 9; self._helper = IkSkeletonCaptureHelper(9)
        self._l_pk, self._l_pl, self._l_cf, self._lat_cf, self._lat_pl = np.zeros(9), np.zeros(9), np.zeros(9, np.bool_), np.zeros(9, np.bool_), np.zeros(9)
        self._b_flt, self._b_int, self._l_pos_h, self._l_t_h, self._last_res, self._last_out = np.zeros((6, 9)), np.zeros((2, 9), np.int32), np.zeros((64, 3)), np.zeros(64), None, None
    state, lastResult, bufferedFrameCount = property(lambda self: self._state), property(lambda self: self._last_res), property(lambda self: int(self._cap.count) + self._st_cnt)
    isActive = is_active = property(lambda self: self._state != State.IDLE)
    def _ensure_st(self) -> dict[str, np.ndarray]:
        if self._st_buf is None: c = self.STAND_BUF_CAP; self._st_buf = {"t": np.zeros(c), "cm": np.zeros(c, np.int32), "om": np.zeros(c), "vy": np.zeros(c), "hy": np.zeros(c), "q": np.zeros((c, 9, 4)), "a": np.zeros((c, 9, 3)), "hp": np.zeros((c, 3)), "hr": np.zeros((c, 4)), "hm": np.zeros(c, np.uint8), "hl": np.zeros((c, 2, 3))}
        return self._st_buf
    def _clear_bufs(self) -> None: self._st_buf = None; self._st_head = self._st_cnt = self._d_idx = 0; self._still_t, self._still_y, self._d_stride = -1.0, 0.0, 1; self._cap.release()
    def _reset_live(self) -> None: self._sq_pk, self._w_fwd, self._l_hc, self._l_hw = 0.0, 0, 0, 0; self._l_cf.fill(False); self._lat_cf.fill(False); self._b_int.fill(0); self._l_pk.fill(0.0); self._l_pl.fill(0.0); self._lat_pl.fill(0.0); self._b_flt.fill(0.0)
    def _clear_helper_ticks(self) -> None: self._helper.last_sample_ns = self._helper.prev_head_tick_ns = 0; self._helper._has_last_sample = False; self._helper.prev_tick_tracker_ns.fill(0)
    def clearLastResult(self) -> None:
        with self._lock: self._last_res = self._last_out = None
    def syncAppliedResult(self, result: MountingResult) -> None:
        with self._lock: self._last_res, self._last_out = result, None
    def start(self, nowNs: Optional[int] = None) -> None:
        with self._lock: self._clear_bufs(); self._ensure_st(); self._cap.ensure_allocated(); self._last_res = self._last_out = None; self._state, self._start_ns, self._last_elapsed = State.SETTLING, (time.monotonic_ns() if nowNs is None else int(nowNs)), 0.0; self._stand_locked, self._hy_stand, self._y_stand, self._exp_h = False, 0.0, 1.60, 1.60; self._conn.fill(False); self._arms = [ArmsResetModes.BACK] * 9; self._helper.reset_timing(); self._reset_live()
    def cancel(self) -> None:
        with self._lock: self._clear_bufs(); self._state, self._stand_locked, self._last_elapsed, self._last_out = State.IDLE, False, 0.0, None; self._helper.reset_timing(); self._reset_live()
    def onTrackingPausedOrHmdOutage(self) -> None:
        with self._lock:
            if self._state != State.IDLE: self._clear_helper_ticks(); self._still_t = -1.0
    clear_last_result, on_tracking_paused_or_hmd_outage = clearLastResult, onTrackingPausedOrHmdOutage
    def tickFromSkeleton(self, skeleton: HumanSkeleton, nowNs: Optional[int] = None) -> None:
        with self._lock:
            if self._state == State.IDLE: return
            t_ns, head = (time.monotonic_ns() if nowNs is None else int(nowNs)), skeleton.head_tracker
            if skeleton.pause_tracking or head is None or (not head.send_data) or (not head.has_pos) or (not head.has_rot) or (not is_finite_xyz(*(hp := head.pos)[:3])) or (not is_finite_quat(*(hq := head.get_adjusted_rot())[:4], 0.0)): self.onTrackingPausedOrHmdOutage(); return
            el = max(0.0, (t_ns - self._start_ns) * 1e-9); self._last_elapsed = el
            if self._state == State.SETTLING:
                if el >= self.SETTLING_SEC: self._state = State.STANDING; self._clear_helper_ticks()
                return
            self.fillSkeletonTrackers(skeleton, self._tr_scr); h = self._helper; ticks, htk = [int(tr.last_data_tick_ns) if tr is not None else 0 for tr in self._tr_scr], int(head.last_data_tick_ns)
            if h._has_last_sample and ((t_ns - h.last_sample_ns) < h.min_sample_interval_ns or ((t_ns - h.last_sample_ns) < h.HEARTBEAT_INTERVAL_NS and not ((htk != 0 and htk != h.prev_head_tick_ns) or any(tk != 0 and tk != int(h.prev_tick_tracker_ns[k]) for k, tk in enumerate(ticks))) and (htk != 0 or any(ticks)))): return
            h.hand_cache.resolve(skeleton, t_ns); lh, rh = h.hand_cache.resolved_l, h.hand_cache.resolved_r; h.prev_tick_tracker_ns[:9], h.prev_head_tick_ns, h.last_sample_ns, h._has_last_sample = ticks, htk, t_ns, True; q9, a9, mask = np.zeros((9, 4)), np.zeros((9, 3)), 0; q9[:, 0] = 1.0
            for k, tr in enumerate(self._tr_scr):
                if tr is not None and tr.send_data and tr.allow_mounting and (not tr.is_external_6dof):
                    mask |= 1 << k; self._conn[k] = True; self._arms[k] = tr.arms_reset_mode; q9[k] = tr.raw_rot
                    if tr.is_imu and tr.has_acc and tr.accel_polarity_trusted: tr.get_reference_adjusted_accel(a9[k])
            hl, hr, o = (lh is not None and lh.has_pos and lh.send_data), (rh is not None and rh.has_pos and rh.send_data), skeleton.offsets
            self._exp_h = self.computeExpectedStandingBodyHeightM(o[1], o[2], o[3], o[5], o[6], o[9], o[10]); self._ingest(el, mask, q9, a9, hp, hq, hl, lh.pos if hl else np.zeros(3), hr, rh.pos if hr else np.zeros(3), False)
    tick_from_skeleton = tickFromSkeleton
    def ingestDirectSample(self, tSec: float, connectedMask: int, qRaw9x4: np.ndarray, aRaw9x3: np.ndarray, hmdPos3: np.ndarray, hmdRot4: np.ndarray, armsMode: ArmsResetModes = ArmsResetModes.BACK, handMask: int = 0, handPos6: Optional[np.ndarray] = None) -> None:
        with self._lock:
            if self._state == State.IDLE: return
            ts, cm = float(tSec), int(connectedMask); self._last_elapsed = max(0.0, ts)
            for k in range(9):
                if (cm & (1 << k)) != 0: self._conn[k] = True; self._arms[k] = armsMode
            if self._state == State.SETTLING:
                if ts < self.SETTLING_SEC: return
                self._state = State.STANDING
            hl, hr = (handPos6 is not None and len(handPos6) >= 6 and (handMask & 1) != 0), (handPos6 is not None and len(handPos6) >= 6 and (handMask & 2) != 0)
            self._ingest(ts, cm, np.asarray(qRaw9x4, np.float64).reshape(9, 4), np.asarray(aRaw9x3, np.float64).reshape(9, 3), np.asarray(hmdPos3, np.float64).ravel()[:3], np.asarray(hmdRot4, np.float64).ravel()[:4], hl, np.asarray(handPos6[:3], np.float64) if hl else np.zeros(3), hr, np.asarray(handPos6[3:6], np.float64) if hr else np.zeros(3), True)
    ingest_direct_sample = ingestDirectSample
    def _ingest(self, ts: float, cm: int, q9: np.ndarray, a9: np.ndarray, hp: np.ndarray, hr: np.ndarray, hl: bool, hpl: np.ndarray, h_r: bool, hpr: np.ndarray, is_dir: bool) -> None:
        if self._state == State.CAPTURING: self._append_cap(ts, cm, q9, a9, hp, hr, hl, hpl, h_r, hpr, is_dir); return
        if self._state != State.STANDING or cm == 0: return
        sb, cap = self._ensure_st(), self.STAND_BUF_CAP
        if self._st_cnt == cap: self._st_head = (self._st_head + 1) % cap; self._st_cnt -= 1
        sl = (self._st_head + self._st_cnt) % cap; self._st_cnt += 1; sb["t"][sl], sb["cm"][sl], sb["q"][sl], sb["a"][sl], sb["hp"][sl], sb["hr"][sl], sb["hm"][sl], sb["hl"][sl, 0], sb["hl"][sl, 1], sb["hy"][sl] = ts, cm, q9, a9, hp, hr, (1 if hl else 0) | (2 if h_r else 0), hpl, hpr, hmd_yaw_rad(hr[0], hr[1], hr[2], hr[3])
        w_sl, dt_w, imu_om, hmd_om, hmd_vy = _stand_win_rates_njit(ts, cm, q9, hp, hr, sb["t"], sb["cm"], sb["q"], sb["hp"], sb["hr"], self._st_head, self._st_cnt, cap, self.STAND_WIN_SEC); sb["om"][sl], sb["vy"][sl] = max(imu_om, hmd_om), hmd_vy; span = ts - sb["t"][self._st_head]
        if w_sl >= 0 and dt_w >= self.STAND_WIN_MIN_SEC and imu_om < self.STAND_STILL_DEG_S and hmd_om < self.STAND_HMD_STILL_DEG_S and hmd_vy < self.STAND_HMD_VERT_SPEED_MPS:
            if self._still_t < 0.0 or abs(hp[1] - self._still_y) >= self.STAND_HMD_HOLD_DRIFT_M: self._still_t, self._still_y = ts, float(hp[1])
            elif (ts - self._still_t) >= self.STAND_STILL_HOLD_SEC - 1e-6 and span >= self.STAND_BUF_MIN_SEC and self._st_cnt - (rs := next((r for r in range(self._st_cnt) if sb["t"][(self._st_head + r) % cap] >= self._still_t - 1e-6), self._st_cnt)) >= 5: self._lock_stand(rs, self._st_cnt); return
        else: self._still_t = -1.0
        if span >= self.STAND_SOFT_FALLBACK_SEC and self._st_cnt >= 5:
            idx = (self._st_head + np.arange(self._st_cnt)) % cap; hp_r, t_r, om_r, vy_r = sb["hp"][idx], sb["t"][idx], sb["om"][idx], sb["vy"][idx]; vh = _finite_nz3(hp_r)
            has_ry, max_ry, er, sr = bool(np.any(vh)), (float(np.max(hp_r[vh, 1])) if np.any(vh) else -math.inf), np.minimum(self._st_cnt, np.searchsorted(t_r, t_r + self.STAND_STILL_HOLD_SEC - 1e-6, side="left") + 1), np.arange(self._st_cnt); wc = er - sr
            pom, pvy, pyv, pvc = (np.concatenate(([0.0], np.cumsum(x))) for x in (om_r, vy_r, np.where(vh, hp_r[:, 1], 0.0), vh.astype(np.float64))); mom, mvy, vc = (pom[er] - pom[sr]) / np.maximum(1, wc), (pvy[er] - pvy[sr]) / np.maximum(1, wc), pvc[er] - pvc[sr]
            if np.any(ok := (wc >= 5) & ((t_r[er - 1] - t_r) >= 0.95) & (mvy < self.STAND_HMD_VERT_SPEED_MPS) & ((~has_ry) | ((vc > 0) & ((pyv[er] - pyv[sr]) / np.maximum(1.0, vc) >= max_ry - 0.15 * self._exp_h)))) and mom[(bs := int(np.argmin(np.where(ok, mom, np.inf))))] < self.STAND_SOFT_MAX_OMEGA_DEG_S: self._lock_stand(bs, int(er[bs])); return
        while self._st_cnt > 1 and (ts - sb["t"][self._st_head]) > self.STAND_BUF_MAX_SEC + 0.05: self._st_head = (self._st_head + 1) % cap; self._st_cnt -= 1
    def _append_cap(self, ts: float, cm: int, q9: np.ndarray, a9: np.ndarray, hp: np.ndarray, hr: np.ndarray, hl: bool, hpl: np.ndarray, h_r: bool, hpr: np.ndarray, is_dir: bool) -> None:
        if is_dir:
            seq = self._d_idx; self._d_idx += 1
            if (self._d_stride > 1 and (seq & (self._d_stride - 1)) != 0): return
            if self._cap.count >= self.MAX_CAPTURE_FRAMES:
                self._cap.compact_half_in_place(); self._d_stride = min(1024, self._d_stride << 1)
                if (seq & (self._d_stride - 1)) != 0: return
        elif self._cap.count >= self.MAX_CAPTURE_FRAMES: self._cap.compact_half_in_place(); self._helper.double_sample_interval()
        self._cap.append_frame(ts, hp, hr, q9, a9, conn_mask=cm, has_l=hl, hand_pos_l=hpl, has_r=h_r, hand_pos_r=hpr)
        self._sq_pk, wf_inc, self._l_hw, self._l_hc = _live_update_njit(ts, cm, q9, hp, hr, self._r_stand, self._sq_pk, self._l_pk, self._l_pl, self._l_cf, self._lat_cf, self._lat_pl, self._b_flt, self._b_int, self._l_pos_h, self._l_t_h, self._l_hw, self._l_hc, self._y_stand, self._exp_h); self._w_fwd += wf_inc
    def _lock_stand(self, rel_s: int, rel_e: int) -> None:
        sb, cap = self._st_buf, self.STAND_BUF_CAP; assert sb is not None; sl = (self._st_head + np.arange(rel_s, rel_e)) % cap; hpa = sb["hp"][sl]; hok = _finite_nz3(hpa); self._hy_stand, self._y_stand = _circ_mean(sb["hy"][sl]), (float(np.mean(hpa[hok, 1])) if np.any(hok) else self._exp_h)
        for k in range(9): sel = (sb["cm"][sl] & (1 << k)) != 0; self._r_stand[k], self._q_stand[k] = _so3_mean(_q_to_mat3_batch(np.ascontiguousarray(sb["q"][sl][sel, k, :]))) if np.any(sel) else (np.eye(3).ravel(), Quaternion.IDENTITY)
        self._stand_locked, self._state = True, State.CAPTURING; self._cap.ensure_allocated()
        for r in range(rel_e, self._st_cnt):
            if self._cap.count >= self.MAX_CAPTURE_FRAMES: break
            s = (self._st_head + r) % cap; hm = int(sb["hm"][s]); self._append_cap(float(sb["t"][s]), int(sb["cm"][s]), sb["q"][s], sb["a"][s], sb["hp"][s], sb["hr"][s], (hm & 1) != 0, sb["hl"][s, 0], (hm & 2) != 0, sb["hl"][s, 1], False)
        self._d_stride, self._d_idx, self._st_buf, self._st_head, self._st_cnt, self._still_t = 1, int(self._cap.count), None, 0, 0, -1.0
    def stopAndSolve(self, uNomPriors: Optional[Sequence[np.ndarray]] = None, usingLearnedU: bool = False, headShift: float = 0.10, neckLength: float = 0.10, shouldersWidth: float = 0.35, shouldersDistance: float = 0.08, upperArmLength: float = 0.26, lowerArmLength: float = 0.26, upperChestLen: float = 0.16, chestLen: float = 0.16, waistLen: float = 0.20, hipLen: float = 0.04, upperLegLen: float = 0.42, lowerLegLen: float = 0.50, hipsWidth: float = 0.26) -> SolveOutcome:
        with self._lock:
            if self._state == State.IDLE: return self._last_out if self._last_out is not None else self._invalid_outcome(np.zeros(9, bool), self._last_res.summary if self._last_res else "Auto-Mount is not active")
            wl, nc = self._stand_locked, int(self._cap.count); t_a, cm, qr, ar, hp, hr, hhl, hpl, hhr, hpr = self._cap.t_sec, self._cap.conn_mask, self._cap.q_raw, self._cap.a_raw, self._cap.hmd_pos, self._cap.hmd_rot, self._cap.has_hand_l, self._cap.hand_pos_l, self._cap.has_hand_r, self._cap.hand_pos_r
            rst, qst, hys, ys, cc, ac = self._r_stand.copy(), list(self._q_stand), self._hy_stand, self._y_stand, self._conn.copy(), list(self._arms); self._clear_bufs(); self._state, self._stand_locked, self._last_elapsed = State.IDLE, False, 0.0; self._helper.reset_timing()
            if (not wl) or nc < 3 or t_a is None or cm is None or qr is None or ar is None or hp is None or hr is None or (not np.any(cc)): out = self._invalid_outcome(cc, "Stand pose not locked" if not wl else "Not enough squat frames captured", wl, qst, hys)
            else: ph_f, qh_f, qr_f = np.empty(nc * 3), np.empty(nc * 4), np.empty((nc, 9, 4)); _smooth_capture(nc, t_a[:nc], cm[:nc], cc, qr[:nc], hp[:nc], hr[:nc], ph_f, qh_f, qr_f); out = self.solveFromPrimitiveArrays(nc, 0, t_a[:nc], cm[:nc], qr_f, qr[:nc], ar[:nc], ph_f, qh_f, hp[:nc], hr[:nc], rst, qst, hys, ys, cc, ac, hhl, hpl, hhr, hpr, uNomPriors, usingLearnedU, False, True, -1, -1, headShift, neckLength, shouldersWidth, shouldersDistance, upperArmLength, lowerArmLength, upperChestLen, chestLen, waistLen, hipLen, upperLegLen, lowerLegLen, hipsWidth, True)
            self._last_res, self._last_out = out.result, out; self._reset_live(); return out
    def stopAndApply(self, skeleton: HumanSkeleton, trackerPositionEstimator: Any = None) -> SolveOutcome:
        with self._lock:
            if self._state == State.IDLE: return self._last_out if self._last_out is not None else self._invalid_outcome(np.zeros(9, bool), self._last_res.summary if self._last_res else "Auto-Mount is not active")
            o, est, u_nom, lc = skeleton.offsets, trackerPositionEstimator, [], 0; self._exp_h = self.computeExpectedStandingBodyHeightM(o[1], o[2], o[3], o[5], o[6], o[9], o[10]); ga = lambda a, b, d=None: (getattr(est, a, None) or getattr(est, b, d)) if est is not None else d
            ig, ws, cu, cp = ga("is_edge_green", "isEdgeGreen", lambda _: False), bool(ga("warm_started", "warmStarted", False)), ga("copy_edge_u", "copyEdgeU"), ga("copy_edge_prior", "copyEdgePrior")
            for e in range(8):
                dst = np.zeros(6)
                if est is not None and cu is not None and cp is not None: use_l = (2 <= e <= 5) and (bool(ig(e)) or ws); (cu if use_l else cp)(e, dst); lc += int(use_l)
                else: self.defaultLegPrior(e, dst)
                u_nom.append(dst)
            out = self.stopAndSolve(u_nom, lc == 4, float(o[0]), float(o[1]), float(o[15]), float(o[14]), float(o[16]), float(o[17]), float(o[2]), float(o[3]), float(o[5]), float(o[6]), float(o[9]), float(o[10]), float(o[8]))
            if out.valid:
                self.applyOutcomeToSkeleton(out, skeleton, "ContinuousAutoMount")
                if out.solvedStrapWarmStart is not None and est is not None:
                    for a, b, arg in (("set_nominal_priors_from_skeleton", "setNominalPriorsFromSkeleton", skeleton), ("load_warm_start", "loadWarmStartDoubleArrays", out.solvedStrapWarmStart), ("capture_current_mount_rot_fix", "captureCurrentMountRotFix", skeleton)):
                        if (fn := ga(a, b)) is not None: fn(arg)
            return out
    stop_and_solve, stop_and_apply = stopAndSolve, stopAndApply
    def snapshot(self) -> MountingSnapshot:
        with self._lock: per = [TrackerMountStatus(self.BODY_PARTS[k], round(float(self._l_pk[k]) * 10.0) / 10.0, round(float(self._l_pl[k]) * 10.0) / 10.0, bool(self._l_cf[k])) for k in range(9) if self._conn[k]]; return MountingSnapshot(self._state.name, round(self._last_elapsed * 100.0) / 100.0, self._stand_locked, round(self._sq_pk * 10.0) / 10.0, self._w_fwd, sum(1 for p in per if p.confident), len(per), per, self._last_res)

__all__ = ["ContinuousMountingCalibrator", "State", "TrackerMountStatus", "MountingResult", "MountingSnapshot", "SolveOutcome"]
