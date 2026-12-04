"""Causal active-motion mounting/strap shift detector (SessionShiftDetector.kt @ 0b6adc1a4)."""
from __future__ import annotations

import math, time
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence
import numpy as np
from numba import njit
from ..slimevr.math_quat import qto_mat3_s, wrap_deg
from .ik_math import DEG_TO_RAD, RAD_TO_DEG, svd_2x2_scatter

_CAP, _NS, _VH_LAG, _YS_CAP, _DT_CAP = 2048, 7, 8, 250, 64
_CUE_NAMES = ("none", "tor_walk", "inter_tor", "loc_hinge", "yr_hinge")

# ShiftDetectorState.sf (17,) float64 index constants
SH_SF_MAX_SHIFT_DEG = 0
SH_SF_TOR_WALK_DEG = 1
SH_SF_INTER_TOR_DEG = 2
SH_SF_LOC_HINGE_DEG = 3
SH_SF_YR_HINGE_DEG = 4
SH_SF_ACTIVE_ELAPSED_S = 5
SH_SF_T_LOCO_S = 6
SH_SF_LAST_SAMPLE_S = 7
SH_SF_NEXT_MID_EVAL_S = 8
SH_SF_MID_PERSIST_T0 = 9
SH_SF_FILT_PX = 10
SH_SF_FILT_PY = 11
SH_SF_FILT_PZ = 12
SH_SF_PREV_HMD_YAW = 13
SH_SF_Y_STAND = 14
SH_SF_THRESHOLD_DEG = 15
SH_SF_WINDOW_HORIZON_S = 16

# ShiftDetectorState.si (18,) int64 index constants
SH_SI_SHIFT_DETECTED = 0
SH_SI_DOMINANT_CUE = 1
SH_SI_DISMISSED = 2
SH_SI_EVALUATED = 3
SH_SI_PHASE1_DONE = 4
SH_SI_MID_PERSIST_SLOT = 5
SH_SI_HAS_LAST_SAMPLE = 6
SH_SI_HAS_CONTIG_PREV = 7
SH_SI_LOCO_FOUND = 8
SH_SI_CONTIG_RUN = 9
SH_SI_HAS_FILT_POS = 10
SH_SI_VH_HEAD = 11
SH_SI_VH_COUNT = 12
SH_SI_YS_COUNT = 13
SH_SI_DT_HEAD = 14
SH_SI_DT_COUNT = 15
SH_SI_BUF_HEAD = 16
SH_SI_BUF_COUNT = 17

# ShiftDetectorState.u8 (4,) uint8 index constants
SH_U8_ENABLED = 0
SH_U8_PAUSED = 1


class ShiftDetectorState(NamedTuple):
    sf: np.ndarray   # (17,) float64
    si: np.ndarray   # (18,) int64
    bf: np.ndarray   # (2048, 7) float64
    bs: np.ndarray   # (2048, 7, 7) float64
    bm: np.ndarray   # (2048, 16) uint8
    ys: np.ndarray   # (250,) float64
    ang: np.ndarray  # (2048,) float64
    u8: np.ndarray   # (4,) uint8
    vh: np.ndarray   # (8, 3) float64
    dth: np.ndarray  # (64,) float64
    pv: np.ndarray   # (7,) uint8
    pr: np.ndarray   # (8, 9) float64
    hp: np.ndarray   # (3,) float64
    hr: np.ndarray   # (4,) float64 canonical [w, x, y, z]
    br: np.ndarray   # (7, 4) float64 canonical [w, x, y, z]
    bv: np.ndarray   # (7,) uint8
    ba: np.ndarray   # (7,) float64


def make_shift_detector_state(
    shift_threshold_deg: float = 16.0,
    window_horizon_s: float = 20.0,
    enabled: bool = True,
) -> ShiftDetectorState:
    sf = np.zeros(17, dtype=np.float64)
    si = np.zeros(18, dtype=np.int64)
    u8 = np.zeros(4, dtype=np.uint8)
    u8[SH_U8_ENABLED] = np.uint8(1 if enabled else 0)
    sf[SH_SF_NEXT_MID_EVAL_S] = math.inf
    sf[SH_SF_MID_PERSIST_T0] = math.nan
    si[SH_SI_MID_PERSIST_SLOT] = -1
    sf[SH_SF_THRESHOLD_DEG] = float(shift_threshold_deg)
    sf[SH_SF_WINDOW_HORIZON_S] = float(window_horizon_s)
    hr = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
    return ShiftDetectorState(
        sf=sf,
        si=si,
        bf=np.zeros((_CAP, 7), dtype=np.float64),
        bs=np.zeros((_CAP, _NS, 7), dtype=np.float64),
        bm=np.zeros((_CAP, 16), dtype=np.uint8),
        ys=np.zeros(_YS_CAP, dtype=np.float64),
        ang=np.zeros(_CAP, dtype=np.float64),
        u8=u8,
        vh=np.zeros((_VH_LAG, 3), dtype=np.float64),
        dth=np.zeros(_DT_CAP, dtype=np.float64),
        pv=np.zeros(_NS, dtype=np.uint8),
        pr=np.zeros((_NS + 1, 9), dtype=np.float64),
        hp=np.zeros(3, dtype=np.float64),
        hr=hr,
        br=np.zeros((_NS, 4), dtype=np.float64),
        bv=np.zeros(_NS, dtype=np.uint8),
        ba=np.zeros(_NS, dtype=np.float64),
    )


@dataclass(frozen=True, slots=True)
class ShiftSnapshot:
    shiftDetected: bool; maxShiftDeg: float; dominantCue: str; dismissed: bool; evaluated: bool
    torWalkDeg: float; interTorDeg: float; locHingeDeg: float; yrHingeDeg: float
    tLocoS: float; activeElapsedS: float; locoFound: bool; thresholdDeg: float; windowHorizonS: float


@njit(nogil=True, cache=True)
def _pct_in_place(buf: np.ndarray, n: int, q: float) -> float:
    if n <= 1: return 0.0 if n <= 0 else buf[0]
    buf[:n].sort(); pos = q * (n - 1); lo = max(0, min(n - 1, int(pos))); hi = min(n - 1, lo + 1); f = pos - lo
    return buf[lo] * (1.0 - f) + buf[hi] * f


@njit(nogil=True, cache=True)
def _circ_med_deg(ang: np.ndarray, n: int) -> float:
    if n <= 0: return 0.0
    ss = sc = 0.0
    for i in range(n): r = ang[i] * DEG_TO_RAD; ss += math.sin(r); sc += math.cos(r)
    c0 = math.atan2(ss / n, sc / n) * RAD_TO_DEG
    for i in range(n): ang[i] = wrap_deg(ang[i] - c0)
    return wrap_deg(c0 + _pct_in_place(ang, n, 0.5))


@njit(nogil=True, cache=True)
def _axial_deg(ux: float, uz: float, vx: float, vz: float) -> float:
    d, c = ux * vx + uz * vz, ux * vz - uz * vx
    return abs(0.5 * math.atan2(2.0 * c * d, d * d - c * c) * RAD_TO_DEG)


@njit(nogil=True, cache=True)
def _axis_x_deg(sxx: float, sxz: float, szz: float, min_ratio: float) -> float:
    ux, uz, l1, l0 = svd_2x2_scatter(sxx, sxz, szz)
    return _axial_deg(ux, uz, 1.0, 0.0) if (l1 > 1e-6 and l1 / max(l0, 1e-8) >= min_ratio) else -1.0


@njit(nogil=True, cache=True)
def evaluate_window_njit(sf: np.ndarray, si: np.ndarray, bf: np.ndarray, bs: np.ndarray, bm: np.ndarray, ang: np.ndarray) -> None:
    head, cnt, t_lim, win = si[16], si[17], ((sf[6] + sf[16] + 1e-9) if si[8] != 0 else math.inf), 0
    while win < cnt and bf[(head + win) % _CAP, 0] <= t_lim: win += 1
    if cnt <= 0 or win <= 0: sf[0:5] = 0.0; si[1] = 0; return
    max_tw = max_it = max_lh = max_yh = 0.0; wf_tot = 0
    for i in range(win): wf_tot += bm[(head + i) % _CAP, 0]
    if wf_tot >= 38:
        for k in range(3):
            n = 0
            for i in range(win):
                idx = (head + i) % _CAP
                if bm[idx, 0] and bm[idx, 2 + k]:
                    fx, fz, vx, vz = bs[idx, k, 5], bs[idx, k, 6], bf[idx, 5], bf[idx, 6]
                    ang[n] = math.atan2(fx * vz - fz * vx, fx * vx + fz * vz) * RAD_TO_DEG; n += 1
            if n >= 38: max_tw = max(max_tw, abs(_circ_med_deg(ang, n)))
    for a, b in ((0, 2), (1, 2), (0, 1)):
        n = 0
        for i in range(win):
            idx = (head + i) % _CAP
            if bm[idx, 2 + a] and bm[idx, 2 + b]:
                fax, faz, fbx, fbz = bs[idx, a, 5], bs[idx, a, 6], bs[idx, b, 5], bs[idx, b, 6]
                ang[n] = math.atan2(fax * fbz - faz * fbx, fax * fbx + faz * fbz) * RAD_TO_DEG; n += 1
        if n > 0: max_it = max(max_it, abs(_circ_med_deg(ang, n)))
    sl, sy, sb, cl, cy, cnb, y_st = np.zeros((_NS, 3)), np.zeros((_NS, 3)), np.zeros((2, 3)), np.zeros(_NS, np.int64), np.zeros(_NS, np.int64), 0, sf[14]
    for i in range(win):
        idx = (head + i) % _CAP
        is_wf, is_bd = (bm[idx, 0] != 0), ((y_st - bf[idx, 1]) >= 0.20 and bf[idx, 2] < 25.0)
        for k in range(_NS):
            if not bm[idx, 9 + k]: continue
            wm, w_thr = bs[idx, k, 4], (0.80 if k >= 5 else (1.00 if k >= 3 else 0.50))
            if ((is_wf or is_bd) if k >= 3 else is_bd) and wm >= w_thr:
                lx, lz = bs[idx, k, 0], bs[idx, k, 1]; sl[k, 0] += wm * lx * lx; sl[k, 1] += wm * lx * lz; sl[k, 2] += wm * lz * lz; cl[k] += 1
            if ((k == 5 or k == 6) and is_wf and wm >= 0.90) or (k < 3 and is_bd and wm >= 0.50):
                wx, wz = bs[idx, k, 2], bs[idx, k, 3]; fx, fz = (bf[idx, 5], bf[idx, 6]) if k >= 5 else (bf[idx, 3], bf[idx, 4])
                pr, pf = wz * fx - wx * fz, wx * fx + wz * fz; sy[k, 0] += wm * pr * pr; sy[k, 1] += wm * pr * pf; sy[k, 2] += wm * pf * pf; cy[k] += 1
        if is_wf and bm[idx, 14] and bm[idx, 15] and bs[idx, 5, 4] >= 0.85 and bs[idx, 6, 4] >= 0.85:
            fx, fz = bf[idx, 5], bf[idx, 6]; cnb += 1
            for j in range(2):
                k = 5 + j; wm, wx, wz = bs[idx, k, 4], bs[idx, k, 2], bs[idx, k, 3]; pr, pf = wz * fx - wx * fz, wx * fx + wz * fz
                sb[j, 0] += wm * pr * pr; sb[j, 1] += wm * pr * pf; sb[j, 2] += wm * pf * pf
    for k in range(_NS):
        if cl[k] >= 25: max_lh = max(max_lh, _axis_x_deg(sl[k, 0], sl[k, 1], sl[k, 2], 3.5))
        if ((k == 5 or k == 6) and cy[k] >= 25) or (k < 3 and cy[k] >= 20): max_yh = max(max_yh, _axis_x_deg(sy[k, 0], sy[k, 1], sy[k, 2], 3.5 if k >= 5 else 3.0))
    if cnb >= 25:
        uxl, uzl, l1l, l0l = svd_2x2_scatter(sb[0, 0], sb[0, 1], sb[0, 2]); uxr, uzr, l1r, l0r = svd_2x2_scatter(sb[1, 0], sb[1, 1], sb[1, 2])
        if l1l > 1e-6 and l1l / max(l0l, 1e-8) >= 3.5 and l1r > 1e-6 and l1r / max(l0r, 1e-8) >= 3.5: max_yh = max(max_yh, 0.85 * _axial_deg(uxl, uzl, uxr, uzr))
    sf[1], sf[2], sf[3], sf[4], best, cue = max_tw, max_it, max_lh, max_yh, max_tw, 1
    if max_it > best: best, cue = max_it, 2
    if max_lh > best: best, cue = max_lh, 3
    if max_yh > best: best, cue = max_yh, 4
    sf[0], si[1] = best, (cue if best > 0.0 else 0)


@njit(nogil=True, cache=True)
def evaluate_mid_session_njit(sf: np.ndarray, si: np.ndarray, bf: np.ndarray, bs: np.ndarray, bm: np.ndarray) -> None:
    head, cnt = si[16], si[17]
    if cnt <= 0: return
    t_act, t_min, y_min, sc, cns = sf[5], sf[5] - sf[16] - 1e-9, sf[14] - 0.15, np.zeros((4, 3)), np.zeros(4, np.int64)
    for i in range(cnt):
        idx = (head + i) % _CAP
        if bm[idx, 0] and bf[idx, 0] >= t_min and bf[idx, 1] > y_min:
            for j in range(4):
                k = j + 3
                if bm[idx, 9 + k] and bs[idx, k, 4] >= 0.80:
                    wm, lx, lz = bs[idx, k, 4], bs[idx, k, 0], bs[idx, k, 1]; sc[j, 0] += wm * lx * lx; sc[j, 1] += wm * lx * lz; sc[j, 2] += wm * lz * lz; cns[j] += 1
    best_mid, best_slot, best_gross, any_q = 0.0, -1, 0.0, False
    for j in range(4):
        c, k = cns[j], j + 3
        if c < 12: continue
        deg = _axis_x_deg(sc[j, 0], sc[j, 1], sc[j, 2], 10.0)
        if deg >= 0.0: best_gross = max(best_gross, deg)
        elif c >= 25: deg = _axis_x_deg(sc[j, 0], sc[j, 1], sc[j, 2], 5.0)
        if c >= 25 and deg >= 0.0:
            any_q = True
            if deg > best_mid: best_mid, best_slot = deg, k
    mid_thr = max(max(0.0, sf[15]), 30.0); gross_thr = max(mid_thr, 45.0)
    if best_gross >= gross_thr: sf[3] = sf[0] = best_gross; si[1], si[0], si[3], sf[9], si[5] = 3, 1, 1, math.nan, -1
    elif best_mid >= mid_thr:
        if si[5] != best_slot or math.isnan(sf[9]) or (t_act - sf[9]) > 120.0: sf[9], si[5] = t_act, best_slot
        elif (t_act - sf[9]) >= sf[16] - 1e-9: sf[3] = sf[0] = best_mid; si[1], si[0], si[3], sf[9], si[5] = 3, 1, 1, math.nan, -1
    elif any_q or ((not math.isnan(sf[9])) and (t_act - sf[9]) > 120.0): sf[9], si[5] = math.nan, -1


@njit(nogil=True, cache=True)
def shift_flush_njit(sh: ShiftDetectorState) -> None:
    sh.si[7] = 0; sh.si[9] = 0; sh.si[10] = 0; sh.si[11] = 0; sh.si[12] = 0
    sh.pv[:] = 0


@njit(nogil=True, cache=True)
def shift_reset_session_njit(sh: ShiftDetectorState) -> None:
    thr, hor = sh.sf[15], sh.sf[16]
    sh.sf[:] = 0.0; sh.si[:] = 0; sh.pv[:] = 0
    sh.sf[8] = math.inf; sh.sf[9] = math.nan; sh.si[5] = -1
    sh.sf[15] = thr; sh.sf[16] = hor


@njit(nogil=True, cache=True)
def shift_reset_full_njit(sh: ShiftDetectorState) -> None:
    shift_reset_session_njit(sh)


@njit(nogil=True, cache=True)
def shift_reset_mounting_njit(sh: ShiftDetectorState) -> None:
    shift_reset_session_njit(sh)


@njit(nogil=True, cache=True)
def shift_reset_yaw_njit(sh: ShiftDetectorState) -> None:
    shift_flush_njit(sh)


@njit(nogil=True, cache=True)
def shift_reset_recenter_njit(sh: ShiftDetectorState) -> None:
    shift_flush_njit(sh)


@njit(nogil=True, cache=True)
def shift_dismiss_njit(sh: ShiftDetectorState) -> None:
    sh.si[2] = 1; sh.si[0] = 0; sh.si[4] = 1; sh.si[5] = -1; sh.sf[9] = math.nan


@njit(nogil=True, cache=True)
def shift_mark_calibrated_njit(sh: ShiftDetectorState) -> None:
    shift_reset_session_njit(sh)
    sh.si[4] = 1; sh.si[3] = 1; sh.si[2] = 1


@njit(nogil=True, cache=True)
def shift_set_paused_njit(sh: ShiftDetectorState, paused: bool) -> None:
    sh.u8[SH_U8_PAUSED] = np.uint8(1 if paused else 0)
    if paused: shift_flush_njit(sh)


@njit(nogil=True, cache=True)
def shift_on_unpause_njit(sh: ShiftDetectorState) -> None:
    sh.u8[SH_U8_PAUSED] = np.uint8(0)
    shift_flush_njit(sh)


@njit(nogil=True, cache=True)
def shift_evaluate_window_now_njit(sh: ShiftDetectorState) -> None:
    if sh.si[2] == 0 and sh.si[0] == 0 and sh.si[4] == 0:
        evaluate_window_njit(sh.sf, sh.si, sh.bf, sh.bs, sh.bm, sh.ang)
        sh.si[3] = 1
        if sh.sf[0] >= max(0.0, sh.sf[15]):
            sh.si[0] = 1; sh.si[4] = 1


@njit(nogil=True, cache=True)
def _step_sample_wxyz_njit(
    sh: ShiftDetectorState,
    now_s: float,
    hp: np.ndarray,
    hq_wxyz: np.ndarray,
    hmd_ok: bool,
    br_wxyz: np.ndarray,
    bv: np.ndarray,
    has_w: bool,
    hmd_age: float,
    ba: np.ndarray,
    pause: bool,
    stab: bool,
) -> None:
    sf, si, vh, ys, dth, bf, bs, bm, pv, pr, ang = sh.sf, sh.si, sh.vh, sh.ys, sh.dth, sh.bf, sh.bs, sh.bm, sh.pv, sh.pr, sh.ang
    px, py, pz = np.float64(hp[0]), np.float64(hp[1]), np.float64(hp[2])
    hqw, hqx, hqy, hqz = np.float64(hq_wxyz[0]), np.float64(hq_wxyz[1]), np.float64(hq_wxyz[2]), np.float64(hq_wxyz[3])
    hq_n2 = hqx * hqx + hqy * hqy + hqz * hqz + hqw * hqw
    if (not math.isfinite(now_s)) or pause or stab or (not hmd_ok) or (not math.isfinite(hmd_age)) or hmd_age > 100.0 or not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz) and math.isfinite(hqx) and math.isfinite(hqy) and math.isfinite(hqz) and math.isfinite(hqw) and hq_n2 > 1e-8):
        shift_flush_njit(sh); return
    is_gap = si[7] == 0
    if si[6] == 0: si[6], sf[7], dt, is_gap = 1, now_s, 0.020, True
    else:
        rdt = now_s - sf[7]
        if rdt < -0.5 or rdt > 0.10: shift_flush_njit(sh); sf[7], dt, is_gap = now_s, 0.020, True
        elif rdt < 0.019: return
        else: sf[7] = now_s; dt, is_gap = (0.020, True) if si[7] == 0 else (rdt, False)
    diff_ok = not is_gap; sf[5] = 0.0 if (si[17] == 0 and si[7] == 0) else (sf[5] + (dt if diff_ok else 0.020))
    if diff_ok: w = si[14]; dth[w] = dt; si[14], si[15] = (w + 1) % _DT_CAP, min(_DT_CAP, si[15] + 1)
    if si[10] == 0: sf[10], sf[11], sf[12], si[10] = px, py, pz, 1
    else: al = dt / (0.15 + dt); sf[10] += al * (px - sf[10]); sf[11] += al * (py - sf[11]); sf[12] += al * (pz - sf[12])
    vux = vuz = spd = 0.0; wi, t_act = si[11], sf[5]
    if si[12] == _VH_LAG:
        dts = max(t_act - vh[wi, 0], 1e-3); vhx, vhz = (sf[10] - vh[wi, 1]) / dts, (sf[12] - vh[wi, 2]) / dts
        spd = math.hypot(vhx, vhz); inv_s = 1.0 / max(spd, 1e-6); vux, vuz = vhx * inv_s, vhz * inv_s
    vh[wi, 0], vh[wi, 1], vh[wi, 2], si[11], si[12] = t_act, sf[10], sf[12], (wi + 1) % _VH_LAG, min(_VH_LAG, si[12] + 1)
    r9 = pr[7]; qto_mat3_s(hqw, hqx, hqy, hqz, r9, 0)
    fx, fz = (-r9[2], -r9[8]) if math.hypot(-r9[2], -r9[8]) >= 0.25 else ((-r9[1], -r9[7]) if -r9[5] > 0.0 else (r9[1], r9[7]))
    hfn = max(math.hypot(fx, fz), 1e-12); hfx, hfz = fx / hfn, fz / hfn; hyaw = math.atan2(hfx, hfz)
    hwy, sf[13] = (abs(wrap_deg((hyaw - sf[13]) * RAD_TO_DEG)) / (dt if dt > 1e-4 else 1e-4) if diff_ok else 0.0), hyaw
    if si[13] < _YS_CAP: ys[si[13]] = py; si[13] += 1; ang[: si[13]] = ys[: si[13]]; sf[14] = _pct_in_place(ang, si[13], 0.88)
    is_wf = (spd >= 0.38) and ((vux * hfx + vuz * hfz) > 0.85) and (hwy < 15.0)
    is_loco = is_wf or (((sf[14] - py) >= 0.20) and (hwy < 25.0))
    if si[17] == _CAP: ws = si[16]; si[16] = (ws + 1) % _CAP
    else: ws = (si[16] + si[17]) % _CAP; si[17] += 1
    bf[ws, 0], bf[ws, 1], bf[ws, 2], bf[ws, 3], bf[ws, 4], bf[ws, 5], bf[ws, 6] = t_act, py, hwy, hfx, hfz, vux, vuz
    bm[ws, 0], bm[ws, 1], inv2dt = (1 if is_wf else 0), (1 if is_loco else 0), ((0.5 / (dt if dt > 1e-4 else 1e-4)) if diff_ok else 0.0)
    for k in range(_NS):
        qw, qx, qy, qz = np.float64(br_wxyz[k, 0]), np.float64(br_wxyz[k, 1]), np.float64(br_wxyz[k, 2]), np.float64(br_wxyz[k, 3])
        qn2 = qx * qx + qy * qy + qz * qz + qw * qw
        age_k = np.float64(ba[k])
        ok = (bv[k] != 0) and not (k == 1 and not has_w) and math.isfinite(age_k) and age_k <= 100.0 and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz) and math.isfinite(qw) and qn2 > 1e-8
        bm[ws, 2 + k] = 1 if ok else 0
        if not ok: bm[ws, 9 + k] = 0; pv[k] = 0; bs[ws, k, :] = 0.0; continue
        qto_mat3_s(qw, qx, qy, qz, r9, 0)
        if k < 3: tfn = max(math.hypot(-r9[2], -r9[8]), 1e-6); bs[ws, k, 5], bs[ws, k, 6] = -r9[2] / tfn, -r9[8] / tfn
        if diff_ok and pv[k] != 0:
            p = pr[k]
            wx = ((r9[6] * p[3] + r9[7] * p[4] + r9[8] * p[5]) - (r9[3] * p[6] + r9[4] * p[7] + r9[5] * p[8])) * inv2dt
            wy = ((r9[0] * p[6] + r9[1] * p[7] + r9[2] * p[8]) - (r9[6] * p[0] + r9[7] * p[1] + r9[8] * p[2])) * inv2dt
            wz = ((r9[3] * p[0] + r9[4] * p[1] + r9[5] * p[2]) - (r9[0] * p[3] + r9[1] * p[4] + r9[2] * p[5])) * inv2dt
            bm[ws, 9 + k] = 1; bs[ws, k, 0], bs[ws, k, 1], bs[ws, k, 2], bs[ws, k, 3], bs[ws, k, 4] = r9[0] * wx + r9[3] * wy + r9[6] * wz, r9[2] * wx + r9[5] * wy + r9[8] * wz, wx, wz, math.hypot(wx, wz)
        else: bm[ws, 9 + k] = 0; bs[ws, k, 0:5] = 0.0
        pv[k] = 1; pr[k, :] = r9
    si[7], si[9] = 1, min(_CAP, si[9] + 1)
    if si[8] == 0:
        nd = si[15]; dt_med = 0.020
        if nd > 0: ang[:nd] = dth[:nd]; dt_med = _pct_in_place(ang, nd, 0.5)
        kw = min(_CAP, max(5, int(math.floor(0.40 / max(dt_med, 1e-4) + 0.5))))
        if si[9] >= kw and si[17] >= kw:
            hits, sr, hd = 0, si[17] - kw, si[16]
            for i in range(sr, si[17]): hits += bm[(hd + i) % _CAP, 1]
            if hits >= int(0.60 * kw): si[8], sf[6] = 1, bf[(hd + sr) % _CAP, 0]
    if si[8] != 0 and si[4] == 0 and t_act >= sf[6] + sf[16] - 1e-9:
        evaluate_window_njit(sf, si, bf, bs, bm, ang); si[3] = si[4] = 1
        if si[2] == 0 and sf[0] >= max(0.0, sf[15]): si[0] = 1
        else: sf[8], sf[9], si[5] = t_act + 5.0, math.nan, -1
    elif si[4] != 0 and si[0] == 0 and si[2] == 0 and t_act >= sf[8] - 1e-9:
        sf[8] = t_act + 5.0; evaluate_mid_session_njit(sf, si, bf, bs, bm)


@njit(nogil=True, cache=True)
def shift_ingest_sec_njit(
    sh: ShiftDetectorState,
    now_s: float,
    hmd_pos3: np.ndarray,
    hmd_rot_wxyz: np.ndarray,
    hmd_ok: bool,
    hmd_age_ms: float,
    body_rot_wxyz: np.ndarray,
    body_valid: np.ndarray,
    body_age_ms: np.ndarray,
    has_waist: bool,
    pause_tracking: bool,
    guard_blocked: bool,
) -> None:
    if sh.u8[SH_U8_ENABLED] == 0 or sh.si[0] != 0 or sh.si[2] != 0: return
    if (not math.isfinite(now_s)) or pause_tracking or guard_blocked or (not hmd_ok) or (not math.isfinite(hmd_age_ms)) or hmd_age_ms > 100.0:
        shift_flush_njit(sh); return
    if sh.si[6] != 0 and (-0.5 <= (now_s - sh.sf[7]) < 0.019): return
    _step_sample_wxyz_njit(sh, now_s, hmd_pos3, hmd_rot_wxyz, True, body_rot_wxyz, body_valid, has_waist, hmd_age_ms, body_age_ms, False, False)


@njit(nogil=True, cache=True)
def shift_ingest_njit(
    sh: ShiftDetectorState,
    now_ns: int,
    hmd_pos3: np.ndarray,
    hmd_rot_wxyz: np.ndarray,
    hmd_ok: bool,
    hmd_age_ms: float,
    body_rot_wxyz: np.ndarray,
    body_valid: np.ndarray,
    body_age_ms: np.ndarray,
    has_waist: bool,
    pause_tracking: bool,
    guard_blocked: bool,
) -> None:
    if sh.u8[SH_U8_ENABLED] == 0 or sh.si[0] != 0 or sh.si[2] != 0: return
    if sh.u8[SH_U8_PAUSED] != 0 or pause_tracking or guard_blocked or (not hmd_ok) or (not math.isfinite(hmd_age_ms)) or hmd_age_ms > 100.0:
        shift_flush_njit(sh); return
    now_s = float(now_ns) * 1e-9
    if sh.si[6] != 0 and (-0.5 <= (now_s - sh.sf[7]) < 0.019): return
    _step_sample_wxyz_njit(sh, now_s, hmd_pos3, hmd_rot_wxyz, True, body_rot_wxyz, body_valid, has_waist, hmd_age_ms, body_age_ms, False, False)


class SessionShiftDetector:
    NUM_SLOTS, CAP, DEFAULT_SHIFT_THRESHOLD_DEG, DEFAULT_WINDOW_HORIZON_S = _NS, _CAP, 16.0, 20.0
    SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH = range(7)
    CUE_NONE, CUE_TOR_WALK, CUE_INTER_TOR, CUE_LOC_HINGE, CUE_YR_HINGE = _CUE_NAMES

    shiftDetected = property(lambda s: bool(s.state.si[0]))
    maxShiftDeg = property(lambda s: float(s.state.sf[0]))
    dominantCue = property(lambda s: _CUE_NAMES[int(s.state.si[1])])
    dismissed = property(lambda s: bool(s.state.si[2]))
    evaluated = property(lambda s: bool(s.state.si[3]))

    @property
    def enabled(self) -> bool: return bool(self.state.u8[SH_U8_ENABLED])
    @enabled.setter
    def enabled(self, v: bool) -> None: self.state.u8[SH_U8_ENABLED] = np.uint8(1 if v else 0)

    @property
    def shiftThresholdDeg(self) -> float: return float(self.state.sf[SH_SF_THRESHOLD_DEG])
    @shiftThresholdDeg.setter
    def shiftThresholdDeg(self, v: float) -> None: self.state.sf[SH_SF_THRESHOLD_DEG] = float(v)

    @property
    def windowHorizonS(self) -> float: return float(self.state.sf[SH_SF_WINDOW_HORIZON_S])
    @windowHorizonS.setter
    def windowHorizonS(self, v: float) -> None: self.state.sf[SH_SF_WINDOW_HORIZON_S] = float(v)

    def __init__(self, shiftThresholdDeg: float = 16.0, windowHorizonS: float = 20.0, recenter_guard: Optional[object] = None) -> None:
        self.state: ShiftDetectorState = make_shift_detector_state(float(shiftThresholdDeg), float(windowHorizonS), enabled=True)
        self._recenter_guard = recenter_guard
        self._sf, self._si, self._vh, self._ys, self._dth = self.state.sf, self.state.si, self.state.vh, self.state.ys, self.state.dth
        self._bf, self._bs, self._bm, self._pv, self._pr, self._ang = self.state.bf, self.state.bs, self.state.bm, self.state.pv, self.state.pr, self.state.ang
        self._hp, self._hr, self._br, self._bv, self._ba = self.state.hp, self.state.hr, self.state.br, self.state.bv, self.state.ba
        self._q4 = np.zeros(4, dtype=np.float64)

    def _flush(self) -> None: shift_flush_njit(self.state)
    def dismiss(self) -> None: shift_dismiss_njit(self.state)
    def reset_session(self) -> None: shift_reset_session_njit(self.state)
    def set_paused_for_tracking(self, paused: bool) -> None: shift_set_paused_njit(self.state, bool(paused))
    def on_unpause_tracking(self) -> None: shift_on_unpause_njit(self.state)
    def on_mounting_reset(self, yaw_reset_included: bool = False) -> None: shift_reset_mounting_njit(self.state)
    def mark_calibrated_this_session(self) -> None: shift_mark_calibrated_njit(self.state)

    def snapshot(self) -> ShiftSnapshot:
        sf, si = self.state.sf, self.state.si
        return ShiftSnapshot(bool(si[0]), float(sf[0]), _CUE_NAMES[int(si[1])], bool(si[2]), bool(si[3]), float(sf[1]), float(sf[2]), float(sf[3]), float(sf[4]), float(sf[6]), float(sf[5]), bool(si[8]), float(sf[15]), float(sf[16]))

    def evaluate_window_now(self) -> ShiftSnapshot:
        shift_evaluate_window_now_njit(self.state)
        return self.snapshot()

    def ingest_from_skeleton(self, skeleton: object, nowNs: Optional[int] = None, hmdRecenterGuard: Optional[object] = None) -> None:
        st = self.state; si, sf = st.si, st.sf
        if st.u8[SH_U8_ENABLED] == 0 or si[0] != 0 or si[2] != 0: return
        guard = hmdRecenterGuard if hmdRecenterGuard is not None else self._recenter_guard
        if guard is None and (ikm := getattr(skeleton, "ik_heading_manager", None)) is not None:
            guard = getattr(ikm, "hmd_recenter_guard", getattr(ikm, "hmdRecenterGuard", None))
        head = getattr(skeleton, "head_tracker", None); g_blk = False
        if guard is not None:
            s1, s2 = getattr(guard, "is_stabilizing", getattr(guard, "isStabilizing", False)), getattr(guard, "is_hmd_lost", getattr(guard, "isHmdLost", False))
            g_blk = bool(s1() if callable(s1) else s1) or bool(s2() if callable(s2) else s2)
        pause_trk = bool(getattr(skeleton, "pause_tracking", False))
        if st.u8[SH_U8_PAUSED] != 0 or pause_trk or g_blk or head is None or not (head.send_data and head.has_pos and head.has_rot):
            shift_flush_njit(st); return
        t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        h_age = max(0.0, (t_ns - head.last_data_tick_ns) * 1e-6) if head.last_data_tick_ns > 0 else 0.0
        if h_age > 100.0: shift_flush_njit(st); return
        now_s = float(t_ns) * 1e-9
        if si[6] != 0 and (-0.5 <= (now_s - sf[7]) < 0.019): return
        st.hp[:] = head.pos; hq = head.get_adjusted_rot(self._q4); st.hr[0], st.hr[1], st.hr[2], st.hr[3] = hq[0], hq[1], hq[2], hq[3]
        pt = skeleton.pos_trackers  # type: ignore[attr-defined]
        lh, lw = (pt[6] if pt[6] and pt[6].send_data else None), (pt[5] if pt[5] and pt[5].send_data else None)
        lc, lu = (pt[4] if pt[4] and pt[4].send_data else None), (pt[3] if pt[3] and pt[3].send_data else None)
        has_w = (lh is not None) and (lw is not None)
        for k, tr in enumerate((lh if lh is not None else lw, lw if has_w else None, lc if lc is not None else lu, pt[7], pt[8], pt[9], pt[10])):
            if tr is None or not (tr.send_data and tr.has_rot and tr.accel_polarity_trusted) or tr.needs_reset or tr.is_external_6dof or tr.is_internal or tr.is_hmd or tr.is_computed or tr.has_pos:
                st.bv[k], st.ba[k] = 0, 1e9; continue
            age = max(0.0, (t_ns - tr.last_data_tick_ns) * 1e-6) if tr.last_data_tick_ns > 0 else 0.0
            if age > 100.0: st.bv[k], st.ba[k] = 0, 1e9; continue
            q = tr.get_physics_rot(self._q4)
            st.br[k, 0], st.br[k, 1], st.br[k, 2], st.br[k, 3] = q[0], q[1], q[2], q[3]
            st.bv[k], st.ba[k] = 1, age
        shift_ingest_njit(st, t_ns, st.hp, st.hr, True, h_age, st.br, st.bv, st.ba, has_w, False, False)

    def ingest_sample(self, nowSec: float, hmdPos3: Sequence[float], hmdRot4: Sequence[float], hmdValid: bool, bodyRots4: Sequence[float], bodyValid: Sequence[bool], hasWaist: Optional[bool] = None, hmdAgeMs: float = 0.0, bodyAgesMs: Optional[Sequence[float]] = None, pauseTracking: bool = False, hmdStabilizing: bool = False) -> None:
        # Legacy Kotlin-compat API: hmdRot4 and bodyRots4 are [x, y, z, w].
        st = self.state; si, sf = st.si, st.sf
        if st.u8[SH_U8_ENABLED] == 0 or si[0] != 0 or si[2] != 0: return
        now_s, h_age, hok = float(nowSec), float(hmdAgeMs), bool(hmdValid) and len(hmdPos3) >= 3 and len(hmdRot4) >= 4
        if (not math.isfinite(now_s)) or pauseTracking or hmdStabilizing or (not hok) or (not math.isfinite(h_age)) or h_age > 100.0:
            shift_flush_njit(st); return
        px, py, pz, rx, ry, rz, rw = float(hmdPos3[0]), float(hmdPos3[1]), float(hmdPos3[2]), float(hmdRot4[0]), float(hmdRot4[1]), float(hmdRot4[2]), float(hmdRot4[3])
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz) and math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz) and math.isfinite(rw) and (rx * rx + ry * ry + rz * rz + rw * rw) > 1e-8):
            shift_flush_njit(st); return
        if si[6] != 0 and (-0.5 <= (now_s - sf[7]) < 0.019): return
        st.hp[0], st.hp[1], st.hp[2] = px, py, pz
        st.hr[0], st.hr[1], st.hr[2], st.hr[3] = rw, rx, ry, rz
        nv, nr, na = len(bodyValid), len(bodyRots4), (-1 if bodyAgesMs is None else len(bodyAgesMs))
        use_w = (nv > 1 and bool(bodyValid[1])) if hasWaist is None else bool(hasWaist)
        for k in range(_NS):
            o = k * 4
            if k < nv and bodyValid[k] and o + 3 < nr and (na < 0 or k < na):
                st.bv[k], st.ba[k] = 1, (0.0 if na < 0 else float(bodyAgesMs[k]))
                st.br[k, 0], st.br[k, 1], st.br[k, 2], st.br[k, 3] = float(bodyRots4[o + 3]), float(bodyRots4[o]), float(bodyRots4[o + 1]), float(bodyRots4[o + 2])
            else:
                st.bv[k], st.ba[k] = 0, 1e9
        shift_ingest_sec_njit(st, now_s, st.hp, st.hr, True, h_age, st.br, st.bv, st.ba, use_w, False, False)

    on_yaw_reset = on_recenter_shift = onYawReset = onPlayspaceYawShift = _flush
    on_full_reset = onFullReset = resetSession = reset_session
    onUnpauseTracking = on_unpause_tracking
    onMountingReset = on_mounting_reset
    markCalibratedThisSession = mark_calibrated_this_session
    evaluateWindowNow = evaluate_window_now
    ingestFromSkeleton = ingest_from_skeleton
    ingest = ingest_from_skeleton
    ingestSample = ingest_sample


__all__ = [
    "SH_SF_ACTIVE_ELAPSED_S", "SH_SF_FILT_PX", "SH_SF_FILT_PY", "SH_SF_FILT_PZ",
    "SH_SF_INTER_TOR_DEG", "SH_SF_LAST_SAMPLE_S", "SH_SF_LOC_HINGE_DEG", "SH_SF_MAX_SHIFT_DEG",
    "SH_SF_MID_PERSIST_T0", "SH_SF_NEXT_MID_EVAL_S", "SH_SF_PREV_HMD_YAW", "SH_SF_THRESHOLD_DEG",
    "SH_SF_TOR_WALK_DEG", "SH_SF_T_LOCO_S", "SH_SF_WINDOW_HORIZON_S", "SH_SF_YR_HINGE_DEG",
    "SH_SF_Y_STAND", "SH_SI_BUF_COUNT", "SH_SI_BUF_HEAD", "SH_SI_CONTIG_RUN", "SH_SI_DISMISSED",
    "SH_SI_DOMINANT_CUE", "SH_SI_DT_COUNT", "SH_SI_DT_HEAD", "SH_SI_EVALUATED",
    "SH_SI_HAS_CONTIG_PREV", "SH_SI_HAS_FILT_POS", "SH_SI_HAS_LAST_SAMPLE", "SH_SI_LOCO_FOUND",
    "SH_SI_MID_PERSIST_SLOT", "SH_SI_PHASE1_DONE", "SH_SI_SHIFT_DETECTED", "SH_SI_VH_COUNT",
    "SH_SI_VH_HEAD", "SH_SI_YS_COUNT", "SH_U8_ENABLED", "SH_U8_PAUSED",
    "SessionShiftDetector", "ShiftDetectorState", "ShiftSnapshot",
    "evaluate_mid_session_njit", "evaluate_window_njit", "make_shift_detector_state",
    "shift_dismiss_njit", "shift_evaluate_window_now_njit", "shift_flush_njit",
    "shift_ingest_njit", "shift_ingest_sec_njit", "shift_mark_calibrated_njit",
    "shift_on_unpause_njit", "shift_reset_full_njit", "shift_reset_mounting_njit",
    "shift_reset_recenter_njit", "shift_reset_session_njit", "shift_reset_yaw_njit",
    "shift_set_paused_njit",
]
