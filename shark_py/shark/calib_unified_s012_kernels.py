"""Compiled sequential / decision-critical kernels for Wave 3 Stage 0-2 (K1, K2, K3).

Contains ONLY the genuinely stateful or combinatorial Stage 0-2 routines that cannot be
expressed cleanly in vectorized NumPy without altering tie-break / state-machine semantics
(Plan Sec 2.4):
  - K1: 40 Hz stream scans (`zero_phase_filter_chunks`, `stream_resample_map`,
        `detect_hmd_step_and_splice`, `prep_ctrl_pos`, `prep_ctrl_rot`,
        `bin_and_despike_accel`).
  - K2: Stage 1B branch-and-bound role-assignment DFS (added in Stage 1B pass).
  - K3: Stage 2 greedy farthest-point white-ball coresets + planted-side hysteresis
        (added in Stage 2 pass).

All compiled functions use `@njit(nogil=True, cache=True)` with no `fastmath`,
no `parallel=True`, and no `jitclass`. Pure ASCII.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from shark_py.shark.calib_unified_types import (
    GAP_RESET_S,
    MAX_BODY_SLOTS,
    SLOT_CHEST,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_R_TH,
)
from shark_py.shark.ik_math import (
    RAD_TO_DEG,
    median_in_place,
    zp_filtfilt_exact,
)

_ZETA_BUTTER2: float = 0.7071067811865476


# ---------------------------------------------------------------------------
# K1: Stateful 40 Hz stream scans (Stage 0A)
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True, inline="always")
def _is_hmd_uninit(hmd_pos: np.ndarray, ri: int, max_hmd_norm: float) -> bool:
    px = hmd_pos[ri, 0]
    py = hmd_pos[ri, 1]
    pz = hmd_pos[ri, 2]
    if (not math.isfinite(px)) or (not math.isfinite(py)) or (not math.isfinite(pz)):
        return True
    return max_hmd_norm > 0.25 and abs(px) < 1e-6 and abs(py) < 1e-6 and abs(pz) < 1e-6


@njit(nogil=True, cache=True)
def zero_phase_filter_chunks(
    x: np.ndarray,
    n: int,
    d: int,
    t: np.ndarray,
    valid: np.ndarray,
    tau_s: float,
    out: np.ndarray,
) -> None:
    """Apply exact chunked zero-phase 2nd-order Butterworth filter over valid runs >= 12 frames."""
    xf = x.ravel()
    of = out.ravel()
    nd = n * d
    for k in range(nd):
        of[k] = xf[k]
    chunk_in = np.empty(nd, np.float64)
    chunk_out = np.empty(nd, np.float64)
    chunk_t = np.empty(n, np.float64)
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n and valid[j]:
            j += 1
        seg_len = j - i
        if seg_len >= 12:
            for u in range(seg_len):
                chunk_t[u] = t[i + u]
            src_base = i * d
            seg_nd = seg_len * d
            for k in range(seg_nd):
                chunk_in[k] = xf[src_base + k]
            zp_filtfilt_exact(
                chunk_in,
                seg_len,
                d,
                chunk_t,
                tau_s,
                _ZETA_BUTTER2,
                GAP_RESET_S,
                chunk_out,
            )
            for k in range(seg_nd):
                of[src_base + k] = chunk_out[k]
        i = j


@njit(nogil=True, cache=True)
def stream_resample_map(
    t_raw: np.ndarray,
    t0_raw: float,
    t_u: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build nearest-sample index, half-dt bin bounds, and gap mask on uniform 40 Hz grid."""
    n_raw = t_raw.size
    n_u = t_u.size
    near_idx = np.empty(n_u, np.int32)
    bin_start = np.empty(n_u, np.int32)
    bin_end = np.empty(n_u, np.int32)
    gap_ok = np.empty(n_u, np.bool_)
    r_ptr = 0
    b_ptr_l = 0
    b_ptr_r = 0
    half_dt = 0.5 * dt
    for u in range(n_u):
        target_t = t0_raw + t_u[u]
        while r_ptr + 1 < n_raw and t_raw[r_ptr + 1] < target_t:
            r_ptr += 1
        best = r_ptr
        if r_ptr + 1 < n_raw and abs(t_raw[r_ptr + 1] - target_t) < abs(t_raw[r_ptr] - target_t):
            best = r_ptr + 1
        near_idx[u] = best
        gap_ok[u] = abs(t_raw[best] - target_t) < GAP_RESET_S
        t_lo = target_t - half_dt
        t_hi = target_t + half_dt
        while b_ptr_l < n_raw and t_raw[b_ptr_l] < t_lo:
            b_ptr_l += 1
        while b_ptr_r < n_raw and t_raw[b_ptr_r] <= t_hi:
            b_ptr_r += 1
        if b_ptr_r > b_ptr_l:
            bin_start[u] = b_ptr_l
            bin_end[u] = b_ptr_r
        else:
            bin_start[u] = best
            bin_end[u] = best + 1
    return near_idx, bin_start, bin_end, gap_ok


@njit(nogil=True, cache=True)
def detect_hmd_step_and_splice(
    t_raw: np.ndarray,
    hmd_pos: np.ndarray,
    hmd_rot: np.ndarray,
    q_raw: np.ndarray,
    conn_mat: np.ndarray,
    active_slots: np.ndarray,
    raw_idx_for_slot: np.ndarray,
    near_idx: np.ndarray,
    t_u: np.ndarray,
    trim: int,
    max_hmd_norm: float,
    uninit_imu_mask: np.ndarray,
    gap_ok: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Detect HMD vertical origin step offsets and multi-tracker recording splices."""
    n_raw = t_raw.size
    n_u = near_idx.size
    y_step_corr = np.zeros(n_raw, np.float64)
    cum_step_y = 0.0
    last_fin_idx = -1
    last_fin_x = 0.0
    last_fin_y = 0.0
    last_fin_z = 0.0
    pre_med = np.empty(5, np.float64)
    post_med = np.empty(5, np.float64)
    for i in range(n_raw):
        if not _is_hmd_uninit(hmd_pos, i, max_hmd_norm):
            px = hmd_pos[i, 0]
            py = hmd_pos[i, 1]
            pz = hmd_pos[i, 2]
            if last_fin_idx >= 0:
                dt_step = t_raw[i] - t_raw[last_fin_idx]
                dy_step = py - last_fin_y
                dxz_step = math.hypot(px - last_fin_x, pz - last_fin_z)
                if 1e-6 <= dt_step <= 0.10 and abs(dy_step) > 0.12 and dxz_step < 0.08:
                    n_pre = 0
                    p = last_fin_idx
                    while p >= 0 and n_pre < 5 and (t_raw[last_fin_idx] - t_raw[p]) <= 0.15:
                        if not _is_hmd_uninit(hmd_pos, p, max_hmd_norm):
                            pre_med[n_pre] = hmd_pos[p, 1]
                            n_pre += 1
                        p -= 1
                    n_post = 0
                    q = i
                    while q < n_raw and n_post < 5 and (t_raw[q] - t_raw[i]) <= 0.15:
                        if not _is_hmd_uninit(hmd_pos, q, max_hmd_norm):
                            post_med[n_post] = hmd_pos[q, 1]
                            n_post += 1
                        q += 1
                    if n_pre >= 2 and n_post >= 2:
                        m_pre = median_in_place(pre_med, n_pre)
                        m_post = median_in_place(post_med, n_post)
                        if abs(m_post - m_pre) > 0.12:
                            cum_step_y += dy_step
            last_fin_idx = i
            last_fin_x = px
            last_fin_y = py
            last_fin_z = pz
        y_step_corr[i] = cum_step_y

    splice_breaks = np.empty(2, np.float64)
    n_breaks = 0
    n_act = active_slots.size
    for u in range(1, n_u):
        if (not gap_ok[u]) or (not gap_ok[u - 1]):
            continue
        ri0 = near_idx[u - 1]
        ri1 = near_idx[u]
        is_startup = (
            _is_hmd_uninit(hmd_pos, ri0, max_hmd_norm)
            or _is_hmd_uninit(hmd_pos, ri1, max_hmd_norm)
            or uninit_imu_mask[ri0]
            or uninit_imu_mask[ri1]
        )
        dx = hmd_pos[ri1, 0] - hmd_pos[ri0, 0]
        dz = hmd_pos[ri1, 2] - hmd_pos[ri0, 2]
        d_hmd_xz = math.hypot(dx, dz) if (math.isfinite(dx) and math.isfinite(dz)) else 0.0
        rot_jump = False
        q0w, q0x, q0y, q0z = hmd_rot[ri0, 0], hmd_rot[ri0, 1], hmd_rot[ri0, 2], hmd_rot[ri0, 3]
        q1w, q1x, q1y, q1z = hmd_rot[ri1, 0], hmd_rot[ri1, 1], hmd_rot[ri1, 2], hmd_rot[ri1, 3]
        n0 = math.sqrt(q0w * q0w + q0x * q0x + q0y * q0y + q0z * q0z)
        n1 = math.sqrt(q1w * q1w + q1x * q1x + q1y * q1y + q1z * q1z)
        if n0 > 1e-9 and n1 > 1e-9:
            dot_h = abs(q0w * q1w + q0x * q1x + q0y * q1y + q0z * q1z) / (n0 * n1)
            if dot_h > 1.0:
                dot_h = 1.0
            if dot_h < 0.976:
                rot_jump = True
        if d_hmd_xz > 0.12 or rot_jump:
            gap_ok[u - 1] = False
            gap_ok[u] = False
        if (not is_startup) and d_hmd_xz > 0.10:
            imu_jump_cnt = 0
            for ai in range(n_act):
                bi = raw_idx_for_slot[active_slots[ai]]
                if (not conn_mat[ri0, bi]) or (not conn_mat[ri1, bi]):
                    continue
                aw, ax, ay, az = q_raw[ri0, bi, 0], q_raw[ri0, bi, 1], q_raw[ri0, bi, 2], q_raw[ri0, bi, 3]
                bw, bx, by, bz = q_raw[ri1, bi, 0], q_raw[ri1, bi, 1], q_raw[ri1, bi, 2], q_raw[ri1, bi, 3]
                na = math.sqrt(aw * aw + ax * ax + ay * ay + az * az)
                nb = math.sqrt(bw * bw + bx * bx + by * by + bz * bz)
                if na > 1e-9 and nb > 1e-9:
                    dot_i = abs(aw * bw + ax * bx + ay * by + az * bz) / (na * nb)
                    if dot_i > 1.0:
                        dot_i = 1.0
                    if dot_i < 0.9962:
                        imu_jump_cnt += 1
            if imu_jump_cnt >= 3:
                gap_ok[u - 1] = False
                gap_ok[u] = False
                t_break = t_u[u] - t_u[trim]
                if t_break > 0.0 and n_breaks < 2 and (n_breaks == 0 or (t_break - splice_breaks[n_breaks - 1]) >= 0.5):
                    splice_breaks[n_breaks] = t_break
                    n_breaks += 1
    return y_step_corr, splice_breaks, n_breaks


@njit(nogil=True, cache=True)
def prep_ctrl_pos(
    t_raw: np.ndarray,
    t_u: np.ndarray,
    near_idx: np.ndarray,
    gap_ok: np.ndarray,
    y_step_corr: np.ndarray,
    hh: np.ndarray,
    hp: np.ndarray,
    hmd_pos_raw: np.ndarray,
    hmd_pos_trim: np.ndarray,
    trim: int,
    n_trim: int,
    fs_work: float,
    work3_a: np.ndarray,
    valid_u: np.ndarray,
    filt_valid_u: np.ndarray,
    coreset_valid_u: np.ndarray,
) -> int:
    """Resample controller position with freeze detector, teleport despiker, and <=4-frame gap bridging."""
    n_u = near_idx.size
    n_hh = hh.size
    n_hp = hp.shape[0]
    cc = np.zeros(n_u, np.bool_)
    cc_cnt = 0
    for u in range(n_u):
        ri = near_idx[u]
        if ri < n_hh and hh[ri] and ri < n_hp:
            cx = hp[ri, 0]
            cy = hp[ri, 1] - y_step_corr[ri]
            cz = hp[ri, 2]
            fin = math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cz)
            if gap_ok[u] and fin:
                cc[u] = True
                cc_cnt += 1
            work3_a[u, 0] = cx if fin else 0.0
            work3_a[u, 1] = cy if fin else 0.0
            work3_a[u, 2] = cz if fin else 0.0
        else:
            work3_a[u, 0] = 0.0
            work3_a[u, 1] = 0.0
            work3_a[u, 2] = 0.0
    if float(cc_cnt) / float(n_u) <= 0.05:
        return 0

    jump_u = np.zeros(n_u, np.bool_)
    run_freeze = 0
    last_good_u = -1
    for u in range(n_u):
        if u > 0:
            dx_p = work3_a[u, 0] - work3_a[u - 1, 0]
            dy_p = work3_a[u, 1] - work3_a[u - 1, 1]
            dz_p = work3_a[u, 2] - work3_a[u - 1, 2]
            dp_prev = math.sqrt(dx_p * dx_p + dy_p * dy_p + dz_p * dz_p)
        else:
            dp_prev = 0.0
        if u > 0 and dp_prev < 1e-7:
            run_freeze += 1
        else:
            run_freeze = 0
        frozen = run_freeze >= 3
        if run_freeze == 3:
            fb_lo = u - 2
            if fb_lo < 0:
                fb_lo = 0
            for fb in range(fb_lo, u):
                valid_u[fb] = False
        jump = False
        if last_good_u >= 0:
            dt_good = t_u[u] - t_u[last_good_u]
            if dt_good > 0.0:
                gx = work3_a[u, 0] - work3_a[last_good_u, 0]
                gy = work3_a[u, 1] - work3_a[last_good_u, 1]
                gz = work3_a[u, 2] - work3_a[last_good_u, 2]
                d_good = math.sqrt(gx * gx + gy * gy + gz * gz)
                lim = 4.0 * dt_good
                if lim < 0.14:
                    lim = 0.14
                if d_good > lim:
                    jump = True
        ri = near_idx[u]
        if (not jump) and ri > 0 and ri < n_hh and ri < n_hp and hh[ri] and hh[ri - 1]:
            dt_raw = t_raw[ri] - t_raw[ri - 1]
            if 0.0 < dt_raw < 0.015:
                rdx = hp[ri, 0] - hp[ri - 1, 0]
                rdy = hp[ri, 1] - hp[ri - 1, 1]
                rdz = hp[ri, 2] - hp[ri - 1, 2]
                if rdx * rdx + rdy * rdy + rdz * rdz > 0.05 * 0.05:
                    jump = True
        if trim <= u < trim + n_trim:
            ht = u - trim
            hx, hy, hz = hmd_pos_trim[ht, 0], hmd_pos_trim[ht, 1], hmd_pos_trim[ht, 2]
        else:
            hx, hy, hz = hmd_pos_raw[ri, 0], hmd_pos_raw[ri, 1] - y_step_corr[ri], hmd_pos_raw[ri, 2]
        rx = work3_a[u, 0] - hx
        ry = work3_a[u, 1] - hy
        rz = work3_a[u, 2] - hz
        reach = math.sqrt(rx * rx + ry * ry + rz * rz)
        is_valid = cc[u] and (not frozen) and (not jump) and (reach > 0.08) and (reach < 1.55)
        valid_u[u] = is_valid
        jump_u[u] = jump
        if is_valid:
            last_good_u = u

    for u in range(n_u):
        filt_valid_u[u] = valid_u[u]
        coreset_valid_u[u] = valid_u[u]

    # Bridge short <= 4-frame invalid/teleport runs ONLY for zero-phase filtering
    u = 0
    while u < n_u:
        if valid_u[u]:
            u += 1
            continue
        v = u
        while v < n_u and not valid_u[v]:
            v += 1
        gap_len = v - u
        if gap_len <= 4 and u > 0 and v < n_u and (t_u[v] - t_u[u - 1]) <= GAP_RESET_S:
            inv_span = 1.0 / float(gap_len + 1)
            for g in range(u, v):
                alpha = float(g - (u - 1)) * inv_span
                work3_a[g, 0] = work3_a[u - 1, 0] + alpha * (work3_a[v, 0] - work3_a[u - 1, 0])
                work3_a[g, 1] = work3_a[u - 1, 1] + alpha * (work3_a[v, 1] - work3_a[u - 1, 1])
                work3_a[g, 2] = work3_a[u - 1, 2] + alpha * (work3_a[v, 2] - work3_a[u - 1, 2])
                filt_valid_u[g] = True
        u = v

    pad_samples = int(math.floor(0.125 * fs_work + 0.5))
    if pad_samples < 3:
        pad_samples = 3
    for u in range(n_u):
        is_edge = u > 0 and (filt_valid_u[u] != filt_valid_u[u - 1])
        if (jump_u[u] and (not filt_valid_u[u])) or is_edge:
            lo = u - pad_samples
            if lo < 0:
                lo = 0
            hi = u + pad_samples
            if hi >= n_u:
                hi = n_u - 1
            for g in range(lo, hi + 1):
                coreset_valid_u[g] = False
    return 1


@njit(nogil=True, cache=True)
def prep_ctrl_rot(
    t_u: np.ndarray,
    near_idx: np.ndarray,
    valid_u: np.ndarray,
    filt_valid_u: np.ndarray,
    hhr: np.ndarray,
    hr: np.ndarray,
    ua_bi: int,
    q_raw: np.ndarray,
    work4_a: np.ndarray,
) -> bool:
    """Validate optional controller rotation stream, align hemisphere, and NLERP-bridge short gaps."""
    n_u = near_idx.size
    n_hhr = hhr.size
    n_hr = hr.shape[0]
    valid_cnt = 0
    rot_non_ident_cnt = 0
    adj_step_cnt = 0
    noisy_jump_cnt = 0
    prev_valid_u = -1
    prev_qw, prev_qx, prev_qy, prev_qz = 1.0, 0.0, 0.0, 0.0
    for u in range(n_u):
        if not valid_u[u]:
            continue
        valid_cnt += 1
        ri = near_idx[u]
        if ri >= n_hhr or (not hhr[ri]) or ri >= n_hr:
            prev_valid_u = -1
            continue
        qw, qx, qy, qz = hr[ri, 0], hr[ri, 1], hr[ri, 2], hr[ri, 3]
        qn2 = qw * qw + qx * qx + qy * qy + qz * qz
        qv2 = qx * qx + qy * qy + qz * qz
        if (not math.isfinite(qn2)) or qn2 <= 1e-12:
            prev_valid_u = -1
            continue
        inv_nm = 1.0 / math.sqrt(qn2)
        uw, ux, uy, uz = qw * inv_nm, qx * inv_nm, qy * inv_nm, qz * inv_nm
        if (qv2 / qn2) > 1e-8:
            rot_non_ident_cnt += 1
        if prev_valid_u >= 0:
            dt_step = t_u[u] - t_u[prev_valid_u]
            if 0.0 < dt_step <= 0.2:
                adj_step_cnt += 1
                dot_h = abs(prev_qw * uw + prev_qx * ux + prev_qy * uy + prev_qz * uz)
                if dot_h > 1.0:
                    dot_h = 1.0
                hand_jump_deg = 2.0 * math.acos(dot_h) * RAD_TO_DEG
                if hand_jump_deg > 30.0:
                    ua_jump_deg = 0.0
                    if ua_bi >= 0:
                        ri_prev = near_idx[prev_valid_u]
                        pw = q_raw[ri_prev, ua_bi, 0]
                        px = q_raw[ri_prev, ua_bi, 1]
                        py = q_raw[ri_prev, ua_bi, 2]
                        pz = q_raw[ri_prev, ua_bi, 3]
                        cw = q_raw[ri, ua_bi, 0]
                        cx = q_raw[ri, ua_bi, 1]
                        cy = q_raw[ri, ua_bi, 2]
                        cz = q_raw[ri, ua_bi, 3]
                        pn = math.sqrt(pw * pw + px * px + py * py + pz * pz)
                        cn = math.sqrt(cw * cw + cx * cx + cy * cy + cz * cz)
                        if pn > 1e-9 and cn > 1e-9:
                            dot_u = abs(pw * cw + px * cx + py * cy + pz * cz) / (pn * cn)
                            if dot_u > 1.0:
                                dot_u = 1.0
                            ua_jump_deg = 2.0 * math.acos(dot_u) * RAD_TO_DEG
                    lim_ua = 0.5 * hand_jump_deg
                    if lim_ua < 15.0:
                        lim_ua = 15.0
                    if ua_jump_deg < lim_ua:
                        noisy_jump_cnt += 1
        prev_valid_u = u
        prev_qw, prev_qx, prev_qy, prev_qz = uw, ux, uy, uz

    min_non_id = valid_cnt // 10
    if min_non_id < 10:
        min_non_id = 10
    rot_present = valid_cnt > 0 and rot_non_ident_cnt >= min_non_id
    rot_noisy = adj_step_cnt > 0 and noisy_jump_cnt > 0.10 * float(adj_step_cnt)
    usable = rot_present and (not rot_noisy)
    if not usable:
        return False

    last_qw, last_qx, last_qy, last_qz = 1.0, 0.0, 0.0, 0.0
    for u in range(n_u):
        ri = near_idx[u]
        if valid_u[u] and ri < n_hhr and hhr[ri] and ri < n_hr:
            qw, qx, qy, qz = hr[ri, 0], hr[ri, 1], hr[ri, 2], hr[ri, 3]
            nm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if math.isfinite(nm) and nm > 1e-12:
                inv = 1.0 / nm
                qw *= inv
                qx *= inv
                qy *= inv
                qz *= inv
                if qw * last_qw + qx * last_qx + qy * last_qy + qz * last_qz < 0.0:
                    qw, qx, qy, qz = -qw, -qx, -qy, -qz
                last_qw, last_qx, last_qy, last_qz = qw, qx, qy, qz
        work4_a[u, 0] = last_qw
        work4_a[u, 1] = last_qx
        work4_a[u, 2] = last_qy
        work4_a[u, 3] = last_qz

    # NLERP-bridge short <= 4-frame gaps matching filt_valid_u
    u = 0
    while u < n_u:
        if valid_u[u] or (not filt_valid_u[u]):
            u += 1
            continue
        v = u
        while v < n_u and (not valid_u[v]) and filt_valid_u[v]:
            v += 1
        gap_len = v - u
        if gap_len > 0 and u > 0 and v < n_u:
            q0w, q0x, q0y, q0z = work4_a[u - 1, 0], work4_a[u - 1, 1], work4_a[u - 1, 2], work4_a[u - 1, 3]
            q1w, q1x, q1y, q1z = work4_a[v, 0], work4_a[v, 1], work4_a[v, 2], work4_a[v, 3]
            if q0w * q1w + q0x * q1x + q0y * q1y + q0z * q1z < 0.0:
                q1w, q1x, q1y, q1z = -q1w, -q1x, -q1y, -q1z
            inv_span = 1.0 / float(gap_len + 1)
            for g in range(u, v):
                alpha = float(g - (u - 1)) * inv_span
                qw = q0w + alpha * (q1w - q0w)
                qx = q0x + alpha * (q1x - q0x)
                qy = q0y + alpha * (q1y - q0y)
                qz = q0z + alpha * (q1z - q0z)
                nm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                if nm > 1e-12:
                    inv = 1.0 / nm
                    qw *= inv
                    qx *= inv
                    qy *= inv
                    qz *= inv
                work4_a[g, 0] = qw
                work4_a[g, 1] = qx
                work4_a[g, 2] = qy
                work4_a[g, 3] = qz
        u = v
    return True


@njit(nogil=True, cache=True)
def bin_and_despike_accel(
    a_raw: np.ndarray,
    valid_mat: np.ndarray,
    bi: int,
    bin_start: np.ndarray,
    bin_end: np.ndarray,
    ok_u: np.ndarray,
    work3_a: np.ndarray,
) -> float:
    """Bin raw accelerations onto uniform 40 Hz windows with physical clamping and sample-hold."""
    n_u = bin_start.size
    sum_sq_a = 0.0
    cnt_a = 0
    prev_ax = 0.0
    prev_ay = 0.0
    prev_az = 0.0
    max_phys = 35.0
    max_phys_sq = max_phys * max_phys
    max_imp_sq = 80.0 * 80.0
    for u in range(n_u):
        b0 = bin_start[u]
        b1 = bin_end[u]
        sx = sy = sz = 0.0
        n_clean = 0
        sx_c = sy_c = sz_c = 0.0
        n_clamped = 0
        for ri in range(b0, b1):
            if not valid_mat[ri, bi]:
                continue
            ax = a_raw[ri, bi, 0]
            ay = a_raw[ri, bi, 1]
            az = a_raw[ri, bi, 2]
            if (not math.isfinite(ax)) or (not math.isfinite(ay)) or (not math.isfinite(az)):
                continue
            mag_sq = ax * ax + ay * ay + az * az
            if mag_sq <= max_phys_sq:
                sx += ax
                sy += ay
                sz += az
                n_clean += 1
            elif mag_sq <= max_imp_sq:
                sc = max_phys / math.sqrt(mag_sq)
                sx_c += ax * sc
                sy_c += ay * sc
                sz_c += az * sc
                n_clamped += 1
        if n_clean > 0:
            inv_n = 1.0 / float(n_clean)
            fx, fy, fz = sx * inv_n, sy * inv_n, sz * inv_n
            prev_ax, prev_ay, prev_az = fx, fy, fz
        elif n_clamped > 0:
            inv_n = 1.0 / float(n_clamped)
            fx, fy, fz = sx_c * inv_n, sy_c * inv_n, sz_c * inv_n
            prev_ax, prev_ay, prev_az = fx, fy, fz
        else:
            fx, fy, fz = prev_ax, prev_ay, prev_az
        work3_a[u, 0] = fx
        work3_a[u, 1] = fy
        work3_a[u, 2] = fz
        if ok_u[u]:
            sum_sq_a += fx * fx + fy * fy + fz * fz
            cnt_a += 1
    return math.sqrt(sum_sq_a / float(cnt_a)) if cnt_a > 0 else 0.0


# ---------------------------------------------------------------------------
# K2: Stage 1B branch-and-bound role-assignment DFS
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def role_bnb_dfs(
    active: np.ndarray,
    active_imu_slots: np.ndarray,
    slot_is_imu: np.ndarray,
    accel_ok: np.ndarray,
    id_map: np.ndarray,
    order: np.ndarray,
    parent_depth: np.ndarray,
    parent_canon: np.ndarray,
    unary_cost: np.ndarray,
    edge_cost: np.ndarray,
    has_sphere_side: np.ndarray,
    sphere_table: np.ndarray,
    min_from_parent: np.ndarray,
    min_node_unbound: np.ndarray,
    has_leg_sep: bool,
    d_lth: int,
    d_lsh: int,
    d_rth: int,
    d_rsh: int,
    can_break_leg_sym: bool,
    leg_half_lb: np.ndarray,
    min_leg_half_lb: float,
    nres: np.ndarray,
    pair_acc_w: np.ndarray,
    best_assign_in: np.ndarray,
    best_score_in: float,
    best_agree_in: int,
    bnb_cutoff_in: float,
    max_bnb_nodes: int,
) -> tuple[np.ndarray, float, int]:
    """Iterative branch-and-bound DFS over IMU role permutations with exact pruning & tie-break order."""
    k_ord = order.size
    n_act = active.size
    n_imu = active_imu_slots.size
    best_assign = best_assign_in.copy()
    best_score = best_score_in
    best_agree = best_agree_in
    bnb_cutoff = bnb_cutoff_in

    cur_assign = id_map.copy()
    used_raw = np.zeros(MAX_BODY_SLOTS, np.bool_)
    for i in range(n_act):
        c = active[i]
        if not slot_is_imu[c]:
            used_raw[c] = True

    cand_raw = np.empty((k_ord + 1, MAX_BODY_SLOTS), np.int32)
    cand_delta = np.empty((k_ord + 1, MAX_BODY_SLOTS), np.float64)
    st_n = np.zeros(k_ord + 1, np.int32)
    st_ci = np.zeros(k_ord + 1, np.int32)
    st_acc = np.zeros(k_ord + 1, np.float64)
    st_init = np.zeros(k_ord + 1, np.bool_)

    nodes_visited = 0
    d = 0
    st_acc[0] = 0.0
    st_init[0] = False

    while d >= 0:
        if not st_init[d]:
            if nodes_visited >= max_bnb_nodes:
                break
            nodes_visited += 1
            acc_score = st_acc[d]
            if d == k_ord:
                if acc_score < best_score - 1e-9:
                    best_score = acc_score
                    for s in range(MAX_BODY_SLOTS):
                        best_assign[s] = cur_assign[s]
                    ag = 0
                    for i in range(n_act):
                        c = active[i]
                        if cur_assign[c] == id_map[c]:
                            ag += 1
                    best_agree = ag
                    if best_score < bnb_cutoff:
                        bnb_cutoff = best_score
                elif abs(acc_score - best_score) <= 1e-9:
                    ag = 0
                    for i in range(n_act):
                        c = active[i]
                        if cur_assign[c] == id_map[c]:
                            ag += 1
                    if ag > best_agree:
                        best_score = acc_score
                        for s in range(MAX_BODY_SLOTS):
                            best_assign[s] = cur_assign[s]
                        best_agree = ag
                d -= 1
                continue

            rem_lb = 0.0
            for j in range(d, k_ord):
                pj = parent_depth[j]
                if 0 <= pj < d:
                    rem_lb += min_from_parent[j, cur_assign[parent_canon[j]]]
                else:
                    rem_lb += min_node_unbound[j]
            if has_leg_sep and d <= d_rsh:
                if d <= d_lsh:
                    rem_lb += 2.0 * min_leg_half_lb
                else:
                    rem_lb += leg_half_lb[cur_assign[SLOT_L_TH], cur_assign[SLOT_L_SH]] + min_leg_half_lb
            if acc_score + rem_lb > bnb_cutoff + 1e-9:
                d -= 1
                continue

            c_slot = order[d]
            p_slot = parent_canon[d]
            rp = cur_assign[p_slot] if p_slot >= 0 else -1
            sph_side = has_sphere_side[d]
            use_sph = False
            rch = -1
            if sph_side >= 0:
                rch = cur_assign[SLOT_CHEST]
                if rch >= 0 and accel_ok[rch]:
                    use_sph = True

            n_cands = 0
            if not slot_is_imu[c_slot]:
                r = c_slot
                delta = unary_cost[d, r]
                if rp >= 0:
                    delta += edge_cost[d, rp * MAX_BODY_SLOTS + r]
                if use_sph:
                    delta += sphere_table[rch, sph_side, r]
                if has_leg_sep and d == d_rsh:
                    rlt = cur_assign[SLOT_L_TH]
                    rls = cur_assign[SLOT_L_SH]
                    rrt = cur_assign[SLOT_R_TH]
                    w_leg = math.sqrt(pair_acc_w[rlt, rls] * pair_acc_w[rrt, r])
                    delta += 0.8 * w_leg * ((nres[rlt, rls] + nres[rrt, r]) - (nres[rlt, r] + nres[rrt, rls]))
                cand_raw[d, 0] = r
                cand_delta[d, 0] = delta
                n_cands = 1
            else:
                min_rth = cur_assign[SLOT_L_TH] if (can_break_leg_sym and d == d_rth) else -1
                for idx in range(n_imu):
                    r = active_imu_slots[idx]
                    if used_raw[r] or r < min_rth:
                        continue
                    delta = unary_cost[d, r]
                    if rp >= 0:
                        delta += edge_cost[d, rp * MAX_BODY_SLOTS + r]
                    if use_sph:
                        delta += sphere_table[rch, sph_side, r]
                    if has_leg_sep and d == d_rsh:
                        rlt = cur_assign[SLOT_L_TH]
                        rls = cur_assign[SLOT_L_SH]
                        rrt = cur_assign[SLOT_R_TH]
                        w_leg = math.sqrt(pair_acc_w[rlt, rls] * pair_acc_w[rrt, r])
                        delta += 0.8 * w_leg * ((nres[rlt, rls] + nres[rrt, r]) - (nres[rlt, r] + nres[rrt, rls]))
                    cand_raw[d, n_cands] = r
                    cand_delta[d, n_cands] = delta
                    n_cands += 1
                for i in range(1, n_cands):
                    r_key = cand_raw[d, i]
                    d_key = cand_delta[d, i]
                    j = i - 1
                    while j >= 0 and cand_delta[d, j] > d_key:
                        cand_raw[d, j + 1] = cand_raw[d, j]
                        cand_delta[d, j + 1] = cand_delta[d, j]
                        j -= 1
                    cand_raw[d, j + 1] = r_key
                    cand_delta[d, j + 1] = d_key

            st_n[d] = n_cands
            st_ci[d] = 0
            st_init[d] = True
            if n_cands == 0:
                d -= 1
                continue
            r0 = cand_raw[d, 0]
            cur_assign[c_slot] = r0
            if slot_is_imu[c_slot]:
                used_raw[r0] = True
            st_acc[d + 1] = acc_score + cand_delta[d, 0]
            st_init[d + 1] = False
            d += 1
        else:
            c_slot = order[d]
            ci_prev = st_ci[d]
            if slot_is_imu[c_slot]:
                used_raw[cand_raw[d, ci_prev]] = False
            ci_next = ci_prev + 1
            if nodes_visited >= max_bnb_nodes or ci_next >= st_n[d]:
                d -= 1
            else:
                st_ci[d] = ci_next
                r_nxt = cand_raw[d, ci_next]
                cur_assign[c_slot] = r_nxt
                if slot_is_imu[c_slot]:
                    used_raw[r_nxt] = True
                st_acc[d + 1] = st_acc[d] + cand_delta[d, ci_next]
                st_init[d + 1] = False
                d += 1

    return best_assign, best_score, best_agree


# ---------------------------------------------------------------------------
# K3: Stage 2 greedy farthest-point white-ball coreset sampler
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def fps_white_balls_kernel(
    z_flat: np.ndarray,
    n: int,
    d: int,
    valid_w: np.ndarray,
    h: float,
    max_balls: int,
    uniform_sampling: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Two-pass greedy farthest-point white-ball sampler + Voronoi ball weight assignment."""
    good_cnt = 0
    for i in range(n):
        if valid_w[i] > 0.04:
            good_cnt += 1
    if good_cnt > 0:
        good = np.empty(good_cnt, np.int32)
        p = 0
        for i in range(n):
            if valid_w[i] > 0.04:
                good[p] = i
                p += 1
    else:
        good = np.arange(n, dtype=np.int32)
    m = good.size
    if m == 0:
        return np.empty(0, np.int32), np.empty(0, np.float64), 0.0

    if not uniform_sampling:
        if m <= max_balls:
            idx = good.copy()
        else:
            idx = np.empty(max_balls, np.int32)
            for j in range(max_balls):
                pos = (np.int64(j) * np.int64(m - 1)) // np.int64(max_balls - 1) if max_balls > 1 else 0
                idx[j] = good[pos]
        w = np.empty(idx.size, np.float64)
        w_sum = 0.0
        for i in range(idx.size):
            w[i] = valid_w[idx[i]]
            w_sum += w[i]
        if w_sum > 1e-9:
            cap_n = float(idx.size) if idx.size < 80 else 80.0
            scale = cap_n / w_sum
            w_sum = 0.0
            for i in range(idx.size):
                w[i] *= scale
                w_sum += w[i]
        return idx, w, w_sum

    if m <= 1:
        w = np.array((valid_w[good[0]],), np.float64)
        return good.copy(), w, w[0]

    med = np.empty(d, np.float64)
    col_buf = np.empty(m, np.float64)
    for c in range(d):
        for i in range(m):
            col_buf[i] = z_flat[good[i] * d + c]
        med[c] = median_in_place(col_buf, m)

    start = 0
    best_start_sc = 1e300
    for i in range(m):
        z_off = good[i] * d
        d0 = 0.0
        for c in range(d):
            diff = z_flat[z_off + c] - med[c]
            d0 += diff * diff
        sc = d0 / (valid_w[good[i]] + 1e-3)
        if sc < best_start_sc:
            best_start_sc = sc
            start = i

    cap_chosen = max_balls if max_balls < m else m
    chosen = np.empty(cap_chosen, np.int32)
    chosen[0] = start
    n_chosen = 1
    min_d2 = np.empty(m, np.float64)
    s_off = good[start] * d
    for i in range(m):
        i_off = good[i] * d
        d2 = 0.0
        for c in range(d):
            diff = z_flat[i_off + c] - z_flat[s_off + c]
            d2 += diff * diff
        min_d2[i] = d2

    r2 = h * h
    while n_chosen < cap_chosen:
        nxt = -1
        best_val = -1.0
        for i in range(m):
            if valid_w[good[i]] <= 0.18:
                continue
            v = min_d2[i]
            if v > best_val:
                best_val = v
                nxt = i
        if nxt < 0 or min_d2[nxt] < r2:
            break
        chosen[n_chosen] = nxt
        n_chosen += 1
        n_off = good[nxt] * d
        for i in range(m):
            i_off = good[i] * d
            d2 = 0.0
            for c in range(d):
                diff = z_flat[i_off + c] - z_flat[n_off + c]
                d2 += diff * diff
            if d2 < min_d2[i]:
                min_d2[i] = d2

    target_refined = cap_chosen if cap_chosen < 130 else 130
    if 8 <= n_chosen <= 35 and n_chosen < target_refined:
        r2_fine = (0.18 * h) * (0.18 * h)
        while n_chosen < target_refined:
            nxt = -1
            best_val = -1.0
            for i in range(m):
                if valid_w[good[i]] <= 0.18:
                    continue
                v = min_d2[i]
                if v > best_val:
                    best_val = v
                    nxt = i
            if nxt < 0 or min_d2[nxt] < r2_fine:
                break
            chosen[n_chosen] = nxt
            n_chosen += 1
            n_off = good[nxt] * d
            for i in range(m):
                i_off = good[i] * d
                d2 = 0.0
                for c in range(d):
                    diff = z_flat[i_off + c] - z_flat[n_off + c]
                    d2 += diff * diff
                if d2 < min_d2[i]:
                    min_d2[i] = d2

    idx = np.empty(n_chosen, np.int32)
    for b in range(n_chosen):
        idx[b] = good[chosen[b]]
    idx.sort()

    k_balls = n_chosen
    ball_sum_w = np.zeros(k_balls, np.float64)
    for i in range(m):
        g_idx = good[i]
        i_off = g_idx * d
        best_b = 0
        best_d2 = 1e300
        for b in range(k_balls):
            b_off = idx[b] * d
            d2 = 0.0
            for c in range(d):
                diff = z_flat[i_off + c] - z_flat[b_off + c]
                d2 += diff * diff
            if d2 < best_d2:
                best_d2 = d2
                best_b = b
        ball_sum_w[best_b] += valid_w[g_idx]

    w_ball = np.empty(k_balls, np.float64)
    n_eff = 0.0
    for b in range(k_balls):
        damp = ball_sum_w[b] / (ball_sum_w[b] + 1.5)
        wb = damp * valid_w[idx[b]]
        if wb < 0.05:
            wb = 0.05
        elif wb > 1.0:
            wb = 1.0
        w_ball[b] = wb
        n_eff += wb
    return idx, w_ball, n_eff
