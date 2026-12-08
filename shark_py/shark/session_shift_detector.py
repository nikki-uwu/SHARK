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

# Ring buffer column constants: bf (2048, 7), bs (2048, 7, 7), bm (2048, 16)
_BF_T_ACT = 0
_BF_PY = 1
_BF_HWY = 2
_BF_HFX = 3
_BF_HFZ = 4
_BF_VUX = 5
_BF_VUZ = 6

_BS_LX = 0
_BS_LZ = 1
_BS_WX = 2
_BS_WZ = 3
_BS_WM = 4
_BS_FX = 5
_BS_FZ = 6

_BM_IS_WF = 0
_BM_IS_LOCO = 1
_BM_OK_BASE = 2
_BM_OMEGA_BASE = 9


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
    head = si[SH_SI_BUF_HEAD]
    cnt = si[SH_SI_BUF_COUNT]
    t_lim = (sf[SH_SF_T_LOCO_S] + sf[SH_SF_WINDOW_HORIZON_S] + 1e-9) if si[SH_SI_LOCO_FOUND] != 0 else math.inf
    win = 0
    while win < cnt and bf[(head + win) % _CAP, _BF_T_ACT] <= t_lim:
        win += 1
    if cnt <= 0 or win <= 0:
        sf[SH_SF_MAX_SHIFT_DEG : SH_SF_YR_HINGE_DEG + 1] = 0.0
        si[SH_SI_DOMINANT_CUE] = 0
        return
    max_tw = 0.0
    max_it = 0.0
    max_lh = 0.0
    max_yh = 0.0
    wf_tot = 0
    for i in range(win):
        wf_tot += bm[(head + i) % _CAP, _BM_IS_WF]
    if wf_tot >= 38:
        for k in range(3):
            n = 0
            for i in range(win):
                idx = (head + i) % _CAP
                if bm[idx, _BM_IS_WF] and bm[idx, _BM_OK_BASE + k]:
                    fx, fz = bs[idx, k, _BS_FX], bs[idx, k, _BS_FZ]
                    vx, vz = bf[idx, _BF_VUX], bf[idx, _BF_VUZ]
                    ang[n] = math.atan2(fx * vz - fz * vx, fx * vx + fz * vz) * RAD_TO_DEG
                    n += 1
            if n >= 38:
                max_tw = max(max_tw, abs(_circ_med_deg(ang, n)))
    for a, b in ((0, 2), (1, 2), (0, 1)):
        n = 0
        for i in range(win):
            idx = (head + i) % _CAP
            if bm[idx, _BM_OK_BASE + a] and bm[idx, _BM_OK_BASE + b]:
                fax, faz = bs[idx, a, _BS_FX], bs[idx, a, _BS_FZ]
                fbx, fbz = bs[idx, b, _BS_FX], bs[idx, b, _BS_FZ]
                ang[n] = math.atan2(fax * fbz - faz * fbx, fax * fbx + faz * fbz) * RAD_TO_DEG
                n += 1
        if n > 0:
            max_it = max(max_it, abs(_circ_med_deg(ang, n)))
    sl = np.zeros((_NS, 3))
    sy = np.zeros((_NS, 3))
    sb = np.zeros((2, 3))
    cl = np.zeros(_NS, np.int64)
    cy = np.zeros(_NS, np.int64)
    cnb = 0
    y_st = sf[SH_SF_Y_STAND]
    for i in range(win):
        idx = (head + i) % _CAP
        is_wf = bm[idx, _BM_IS_WF] != 0
        is_bd = (y_st - bf[idx, _BF_PY]) >= 0.20 and bf[idx, _BF_HWY] < 25.0
        for k in range(_NS):
            if not bm[idx, _BM_OMEGA_BASE + k]:
                continue
            wm = bs[idx, k, _BS_WM]
            w_thr = 0.80 if k >= 5 else (1.00 if k >= 3 else 0.50)
            if ((is_wf or is_bd) if k >= 3 else is_bd) and wm >= w_thr:
                lx, lz = bs[idx, k, _BS_LX], bs[idx, k, _BS_LZ]
                sl[k, 0] += wm * lx * lx
                sl[k, 1] += wm * lx * lz
                sl[k, 2] += wm * lz * lz
                cl[k] += 1
            if ((k == 5 or k == 6) and is_wf and wm >= 0.90) or (k < 3 and is_bd and wm >= 0.50):
                wx, wz = bs[idx, k, _BS_WX], bs[idx, k, _BS_WZ]
                fx, fz = (bf[idx, _BF_VUX], bf[idx, _BF_VUZ]) if k >= 5 else (bf[idx, _BF_HFX], bf[idx, _BF_HFZ])
                pr, pf = wz * fx - wx * fz, wx * fx + wz * fz
                sy[k, 0] += wm * pr * pr
                sy[k, 1] += wm * pr * pf
                sy[k, 2] += wm * pf * pf
                cy[k] += 1
        if is_wf and bm[idx, _BM_OMEGA_BASE + 5] and bm[idx, _BM_OMEGA_BASE + 6] and bs[idx, 5, _BS_WM] >= 0.85 and bs[idx, 6, _BS_WM] >= 0.85:
            fx, fz = bf[idx, _BF_VUX], bf[idx, _BF_VUZ]
            cnb += 1
            for j in range(2):
                k = 5 + j
                wm, wx, wz = bs[idx, k, _BS_WM], bs[idx, k, _BS_WX], bs[idx, k, _BS_WZ]
                pr, pf = wz * fx - wx * fz, wx * fx + wz * fz
                sb[j, 0] += wm * pr * pr
                sb[j, 1] += wm * pr * pf
                sb[j, 2] += wm * pf * pf
    for k in range(_NS):
        if cl[k] >= 25:
            max_lh = max(max_lh, _axis_x_deg(sl[k, 0], sl[k, 1], sl[k, 2], 3.5))
        if ((k == 5 or k == 6) and cy[k] >= 25) or (k < 3 and cy[k] >= 20):
            max_yh = max(max_yh, _axis_x_deg(sy[k, 0], sy[k, 1], sy[k, 2], 3.5 if k >= 5 else 3.0))
    if cnb >= 25:
        uxl, uzl, l1l, l0l = svd_2x2_scatter(sb[0, 0], sb[0, 1], sb[0, 2])
        uxr, uzr, l1r, l0r = svd_2x2_scatter(sb[1, 0], sb[1, 1], sb[1, 2])
        if l1l > 1e-6 and l1l / max(l0l, 1e-8) >= 3.5 and l1r > 1e-6 and l1r / max(l0r, 1e-8) >= 3.5:
            max_yh = max(max_yh, 0.85 * _axial_deg(uxl, uzl, uxr, uzr))
    sf[SH_SF_TOR_WALK_DEG] = max_tw
    sf[SH_SF_INTER_TOR_DEG] = max_it
    sf[SH_SF_LOC_HINGE_DEG] = max_lh
    sf[SH_SF_YR_HINGE_DEG] = max_yh
    best = max_tw
    cue = 1
    if max_it > best:
        best, cue = max_it, 2
    if max_lh > best:
        best, cue = max_lh, 3
    if max_yh > best:
        best, cue = max_yh, 4
    sf[SH_SF_MAX_SHIFT_DEG] = best
    si[SH_SI_DOMINANT_CUE] = cue if best > 0.0 else 0


@njit(nogil=True, cache=True)
def evaluate_mid_session_njit(sf: np.ndarray, si: np.ndarray, bf: np.ndarray, bs: np.ndarray, bm: np.ndarray) -> None:
    head = si[SH_SI_BUF_HEAD]
    cnt = si[SH_SI_BUF_COUNT]
    if cnt <= 0:
        return
    t_act = sf[SH_SF_ACTIVE_ELAPSED_S]
    t_min = t_act - sf[SH_SF_WINDOW_HORIZON_S] - 1e-9
    y_min = sf[SH_SF_Y_STAND] - 0.15
    sc = np.zeros((4, 3))
    cns = np.zeros(4, np.int64)
    for i in range(cnt):
        idx = (head + i) % _CAP
        if bm[idx, _BM_IS_WF] and bf[idx, _BF_T_ACT] >= t_min and bf[idx, _BF_PY] > y_min:
            for j in range(4):
                k = j + 3
                if bm[idx, _BM_OMEGA_BASE + k] and bs[idx, k, _BS_WM] >= 0.80:
                    wm, lx, lz = bs[idx, k, _BS_WM], bs[idx, k, _BS_LX], bs[idx, k, _BS_LZ]
                    sc[j, 0] += wm * lx * lx
                    sc[j, 1] += wm * lx * lz
                    sc[j, 2] += wm * lz * lz
                    cns[j] += 1
    best_mid = 0.0
    best_slot = -1
    best_gross = 0.0
    any_q = False
    for j in range(4):
        c, k = cns[j], j + 3
        if c < 12:
            continue
        deg = _axis_x_deg(sc[j, 0], sc[j, 1], sc[j, 2], 10.0)
        if deg >= 0.0:
            best_gross = max(best_gross, deg)
        elif c >= 25:
            deg = _axis_x_deg(sc[j, 0], sc[j, 1], sc[j, 2], 5.0)
        if c >= 25 and deg >= 0.0:
            any_q = True
            if deg > best_mid:
                best_mid, best_slot = deg, k
    mid_thr = max(max(0.0, sf[SH_SF_THRESHOLD_DEG]), 30.0)
    gross_thr = max(mid_thr, 45.0)
    if best_gross >= gross_thr:
        sf[SH_SF_LOC_HINGE_DEG] = best_gross
        sf[SH_SF_MAX_SHIFT_DEG] = best_gross
        si[SH_SI_DOMINANT_CUE] = 3
        si[SH_SI_SHIFT_DETECTED] = 1
        si[SH_SI_EVALUATED] = 1
        sf[SH_SF_MID_PERSIST_T0] = math.nan
        si[SH_SI_MID_PERSIST_SLOT] = -1
    elif best_mid >= mid_thr:
        if si[SH_SI_MID_PERSIST_SLOT] != best_slot or math.isnan(sf[SH_SF_MID_PERSIST_T0]) or (t_act - sf[SH_SF_MID_PERSIST_T0]) > 120.0:
            sf[SH_SF_MID_PERSIST_T0] = t_act
            si[SH_SI_MID_PERSIST_SLOT] = best_slot
        elif (t_act - sf[SH_SF_MID_PERSIST_T0]) >= sf[SH_SF_WINDOW_HORIZON_S] - 1e-9:
            sf[SH_SF_LOC_HINGE_DEG] = best_mid
            sf[SH_SF_MAX_SHIFT_DEG] = best_mid
            si[SH_SI_DOMINANT_CUE] = 3
            si[SH_SI_SHIFT_DETECTED] = 1
            si[SH_SI_EVALUATED] = 1
            sf[SH_SF_MID_PERSIST_T0] = math.nan
            si[SH_SI_MID_PERSIST_SLOT] = -1
    elif any_q or ((not math.isnan(sf[SH_SF_MID_PERSIST_T0])) and (t_act - sf[SH_SF_MID_PERSIST_T0]) > 120.0):
        sf[SH_SF_MID_PERSIST_T0] = math.nan
        si[SH_SI_MID_PERSIST_SLOT] = -1


@njit(nogil=True, cache=True)
def shift_flush_njit(sh: ShiftDetectorState) -> None:
    sh.si[SH_SI_HAS_CONTIG_PREV] = 0
    sh.si[SH_SI_CONTIG_RUN] = 0
    sh.si[SH_SI_HAS_FILT_POS] = 0
    sh.si[SH_SI_VH_HEAD] = 0
    sh.si[SH_SI_VH_COUNT] = 0
    sh.pv[:] = 0


@njit(nogil=True, cache=True)
def shift_reset_session_njit(sh: ShiftDetectorState) -> None:
    thr = sh.sf[SH_SF_THRESHOLD_DEG]
    hor = sh.sf[SH_SF_WINDOW_HORIZON_S]
    sh.sf[:] = 0.0
    sh.si[:] = 0
    sh.pv[:] = 0
    sh.sf[SH_SF_NEXT_MID_EVAL_S] = math.inf
    sh.sf[SH_SF_MID_PERSIST_T0] = math.nan
    sh.si[SH_SI_MID_PERSIST_SLOT] = -1
    sh.sf[SH_SF_THRESHOLD_DEG] = thr
    sh.sf[SH_SF_WINDOW_HORIZON_S] = hor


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
    sh.si[SH_SI_DISMISSED] = 1
    sh.si[SH_SI_SHIFT_DETECTED] = 0
    sh.si[SH_SI_PHASE1_DONE] = 1
    sh.si[SH_SI_MID_PERSIST_SLOT] = -1
    sh.sf[SH_SF_MID_PERSIST_T0] = math.nan


@njit(nogil=True, cache=True)
def shift_mark_calibrated_njit(sh: ShiftDetectorState) -> None:
    shift_reset_session_njit(sh)
    sh.si[SH_SI_PHASE1_DONE] = 1
    sh.si[SH_SI_EVALUATED] = 1
    sh.si[SH_SI_DISMISSED] = 1


@njit(nogil=True, cache=True)
def shift_set_paused_njit(sh: ShiftDetectorState, paused: bool) -> None:
    sh.u8[SH_U8_PAUSED] = np.uint8(1 if paused else 0)
    if paused:
        shift_flush_njit(sh)


@njit(nogil=True, cache=True)
def shift_on_unpause_njit(sh: ShiftDetectorState) -> None:
    sh.u8[SH_U8_PAUSED] = np.uint8(0)
    shift_flush_njit(sh)


@njit(nogil=True, cache=True)
def shift_evaluate_window_now_njit(sh: ShiftDetectorState) -> None:
    if sh.si[SH_SI_DISMISSED] == 0 and sh.si[SH_SI_SHIFT_DETECTED] == 0 and sh.si[SH_SI_PHASE1_DONE] == 0:
        evaluate_window_njit(sh.sf, sh.si, sh.bf, sh.bs, sh.bm, sh.ang)
        sh.si[SH_SI_EVALUATED] = 1
        if sh.sf[SH_SF_MAX_SHIFT_DEG] >= max(0.0, sh.sf[SH_SF_THRESHOLD_DEG]):
            sh.si[SH_SI_SHIFT_DETECTED] = 1
            sh.si[SH_SI_PHASE1_DONE] = 1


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
    sf, si, vh, ys, dth, bf, bs, bm, pv, pr, ang = (
        sh.sf, sh.si, sh.vh, sh.ys, sh.dth, sh.bf, sh.bs, sh.bm, sh.pv, sh.pr, sh.ang,
    )
    px, py, pz = np.float64(hp[0]), np.float64(hp[1]), np.float64(hp[2])
    hqw, hqx, hqy, hqz = np.float64(hq_wxyz[0]), np.float64(hq_wxyz[1]), np.float64(hq_wxyz[2]), np.float64(hq_wxyz[3])
    hq_n2 = hqx * hqx + hqy * hqy + hqz * hqz + hqw * hqw
    if (
        (not math.isfinite(now_s))
        or pause
        or stab
        or (not hmd_ok)
        or (not math.isfinite(hmd_age))
        or hmd_age > 100.0
        or not (
            math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)
            and math.isfinite(hqx) and math.isfinite(hqy) and math.isfinite(hqz) and math.isfinite(hqw)
            and hq_n2 > 1e-8
        )
    ):
        shift_flush_njit(sh)
        return
    is_gap = si[SH_SI_HAS_CONTIG_PREV] == 0
    if si[SH_SI_HAS_LAST_SAMPLE] == 0:
        si[SH_SI_HAS_LAST_SAMPLE] = 1
        sf[SH_SF_LAST_SAMPLE_S] = now_s
        dt = 0.020
        is_gap = True
    else:
        rdt = now_s - sf[SH_SF_LAST_SAMPLE_S]
        if rdt < -0.5 or rdt > 0.10:
            shift_flush_njit(sh)
            sf[SH_SF_LAST_SAMPLE_S] = now_s
            dt = 0.020
            is_gap = True
        elif rdt < 0.019:
            return
        else:
            sf[SH_SF_LAST_SAMPLE_S] = now_s
            if si[SH_SI_HAS_CONTIG_PREV] == 0:
                dt, is_gap = 0.020, True
            else:
                dt, is_gap = rdt, False
    diff_ok = not is_gap
    sf[SH_SF_ACTIVE_ELAPSED_S] = (
        0.0
        if (si[SH_SI_BUF_COUNT] == 0 and si[SH_SI_HAS_CONTIG_PREV] == 0)
        else (sf[SH_SF_ACTIVE_ELAPSED_S] + (dt if diff_ok else 0.020))
    )
    if diff_ok:
        w = si[SH_SI_DT_HEAD]
        dth[w] = dt
        si[SH_SI_DT_HEAD] = (w + 1) % _DT_CAP
        si[SH_SI_DT_COUNT] = min(_DT_CAP, si[SH_SI_DT_COUNT] + 1)
    if si[SH_SI_HAS_FILT_POS] == 0:
        sf[SH_SF_FILT_PX] = px
        sf[SH_SF_FILT_PY] = py
        sf[SH_SF_FILT_PZ] = pz
        si[SH_SI_HAS_FILT_POS] = 1
    else:
        al = dt / (0.15 + dt)
        sf[SH_SF_FILT_PX] += al * (px - sf[SH_SF_FILT_PX])
        sf[SH_SF_FILT_PY] += al * (py - sf[SH_SF_FILT_PY])
        sf[SH_SF_FILT_PZ] += al * (pz - sf[SH_SF_FILT_PZ])
    vux = 0.0
    vuz = 0.0
    spd = 0.0
    wi = si[SH_SI_VH_HEAD]
    t_act = sf[SH_SF_ACTIVE_ELAPSED_S]
    if si[SH_SI_VH_COUNT] == _VH_LAG:
        dts = max(t_act - vh[wi, 0], 1e-3)
        vhx = (sf[SH_SF_FILT_PX] - vh[wi, 1]) / dts
        vhz = (sf[SH_SF_FILT_PZ] - vh[wi, 2]) / dts
        spd = math.hypot(vhx, vhz)
        inv_s = 1.0 / max(spd, 1e-6)
        vux = vhx * inv_s
        vuz = vhz * inv_s
    vh[wi, 0] = t_act
    vh[wi, 1] = sf[SH_SF_FILT_PX]
    vh[wi, 2] = sf[SH_SF_FILT_PZ]
    si[SH_SI_VH_HEAD] = (wi + 1) % _VH_LAG
    si[SH_SI_VH_COUNT] = min(_VH_LAG, si[SH_SI_VH_COUNT] + 1)
    r9 = pr[7]
    qto_mat3_s(hqw, hqx, hqy, hqz, r9, 0)
    fx, fz = (-r9[2], -r9[8]) if math.hypot(-r9[2], -r9[8]) >= 0.25 else ((-r9[1], -r9[7]) if -r9[5] > 0.0 else (r9[1], r9[7]))
    hfn = max(math.hypot(fx, fz), 1e-12)
    hfx, hfz = fx / hfn, fz / hfn
    hyaw = math.atan2(hfx, hfz)
    hwy = abs(wrap_deg((hyaw - sf[SH_SF_PREV_HMD_YAW]) * RAD_TO_DEG)) / (dt if dt > 1e-4 else 1e-4) if diff_ok else 0.0
    sf[SH_SF_PREV_HMD_YAW] = hyaw
    if si[SH_SI_YS_COUNT] < _YS_CAP:
        ys[si[SH_SI_YS_COUNT]] = py
        si[SH_SI_YS_COUNT] += 1
        ang[: si[SH_SI_YS_COUNT]] = ys[: si[SH_SI_YS_COUNT]]
        sf[SH_SF_Y_STAND] = _pct_in_place(ang, si[SH_SI_YS_COUNT], 0.88)
    is_wf = (spd >= 0.38) and ((vux * hfx + vuz * hfz) > 0.85) and (hwy < 15.0)
    is_loco = is_wf or (((sf[SH_SF_Y_STAND] - py) >= 0.20) and (hwy < 25.0))
    if si[SH_SI_BUF_COUNT] == _CAP:
        ws = si[SH_SI_BUF_HEAD]
        si[SH_SI_BUF_HEAD] = (ws + 1) % _CAP
    else:
        ws = (si[SH_SI_BUF_HEAD] + si[SH_SI_BUF_COUNT]) % _CAP
        si[SH_SI_BUF_COUNT] += 1
    bf[ws, _BF_T_ACT] = t_act
    bf[ws, _BF_PY] = py
    bf[ws, _BF_HWY] = hwy
    bf[ws, _BF_HFX] = hfx
    bf[ws, _BF_HFZ] = hfz
    bf[ws, _BF_VUX] = vux
    bf[ws, _BF_VUZ] = vuz
    bm[ws, _BM_IS_WF] = 1 if is_wf else 0
    bm[ws, _BM_IS_LOCO] = 1 if is_loco else 0
    inv2dt = (0.5 / (dt if dt > 1e-4 else 1e-4)) if diff_ok else 0.0
    for k in range(_NS):
        qw = np.float64(br_wxyz[k, 0])
        qx = np.float64(br_wxyz[k, 1])
        qy = np.float64(br_wxyz[k, 2])
        qz = np.float64(br_wxyz[k, 3])
        qn2 = qx * qx + qy * qy + qz * qz + qw * qw
        age_k = np.float64(ba[k])
        ok = (
            (bv[k] != 0)
            and not (k == 1 and not has_w)
            and math.isfinite(age_k)
            and age_k <= 100.0
            and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz) and math.isfinite(qw)
            and qn2 > 1e-8
        )
        bm[ws, _BM_OK_BASE + k] = 1 if ok else 0
        if not ok:
            bm[ws, _BM_OMEGA_BASE + k] = 0
            pv[k] = 0
            bs[ws, k, :] = 0.0
            continue
        qto_mat3_s(qw, qx, qy, qz, r9, 0)
        if k < 3:
            tfn = max(math.hypot(-r9[2], -r9[8]), 1e-6)
            bs[ws, k, _BS_FX] = -r9[2] / tfn
            bs[ws, k, _BS_FZ] = -r9[8] / tfn
        if diff_ok and pv[k] != 0:
            p = pr[k]
            wx = ((r9[6] * p[3] + r9[7] * p[4] + r9[8] * p[5]) - (r9[3] * p[6] + r9[4] * p[7] + r9[5] * p[8])) * inv2dt
            wy = ((r9[0] * p[6] + r9[1] * p[7] + r9[2] * p[8]) - (r9[6] * p[0] + r9[7] * p[1] + r9[8] * p[2])) * inv2dt
            wz = ((r9[3] * p[0] + r9[4] * p[1] + r9[5] * p[2]) - (r9[0] * p[3] + r9[1] * p[4] + r9[2] * p[5])) * inv2dt
            bm[ws, _BM_OMEGA_BASE + k] = 1
            bs[ws, k, _BS_LX] = r9[0] * wx + r9[3] * wy + r9[6] * wz
            bs[ws, k, _BS_LZ] = r9[2] * wx + r9[5] * wy + r9[8] * wz
            bs[ws, k, _BS_WX] = wx
            bs[ws, k, _BS_WZ] = wz
            bs[ws, k, _BS_WM] = math.hypot(wx, wz)
        else:
            bm[ws, _BM_OMEGA_BASE + k] = 0
            bs[ws, k, _BS_LX : _BS_WM + 1] = 0.0
        pv[k] = 1
        pr[k, :] = r9
    si[SH_SI_HAS_CONTIG_PREV] = 1
    si[SH_SI_CONTIG_RUN] = min(_CAP, si[SH_SI_CONTIG_RUN] + 1)
    if si[SH_SI_LOCO_FOUND] == 0:
        nd = si[SH_SI_DT_COUNT]
        dt_med = 0.020
        if nd > 0:
            ang[:nd] = dth[:nd]
            dt_med = _pct_in_place(ang, nd, 0.5)
        kw = min(_CAP, max(5, int(math.floor(0.40 / max(dt_med, 1e-4) + 0.5))))
        if si[SH_SI_CONTIG_RUN] >= kw and si[SH_SI_BUF_COUNT] >= kw:
            hits = 0
            sr = si[SH_SI_BUF_COUNT] - kw
            hd = si[SH_SI_BUF_HEAD]
            for i in range(sr, si[SH_SI_BUF_COUNT]):
                hits += bm[(hd + i) % _CAP, _BM_IS_LOCO]
            if hits >= int(0.60 * kw):
                si[SH_SI_LOCO_FOUND] = 1
                sf[SH_SF_T_LOCO_S] = bf[(hd + sr) % _CAP, _BF_T_ACT]
    if si[SH_SI_LOCO_FOUND] != 0 and si[SH_SI_PHASE1_DONE] == 0 and t_act >= sf[SH_SF_T_LOCO_S] + sf[SH_SF_WINDOW_HORIZON_S] - 1e-9:
        evaluate_window_njit(sf, si, bf, bs, bm, ang)
        si[SH_SI_EVALUATED] = 1
        si[SH_SI_PHASE1_DONE] = 1
        if si[SH_SI_DISMISSED] == 0 and sf[SH_SF_MAX_SHIFT_DEG] >= max(0.0, sf[SH_SF_THRESHOLD_DEG]):
            si[SH_SI_SHIFT_DETECTED] = 1
        else:
            sf[SH_SF_NEXT_MID_EVAL_S] = t_act + 5.0
            sf[SH_SF_MID_PERSIST_T0] = math.nan
            si[SH_SI_MID_PERSIST_SLOT] = -1
    elif si[SH_SI_PHASE1_DONE] != 0 and si[SH_SI_SHIFT_DETECTED] == 0 and si[SH_SI_DISMISSED] == 0 and t_act >= sf[SH_SF_NEXT_MID_EVAL_S] - 1e-9:
        sf[SH_SF_NEXT_MID_EVAL_S] = t_act + 5.0
        evaluate_mid_session_njit(sf, si, bf, bs, bm)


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
    if sh.u8[SH_U8_ENABLED] == 0 or sh.si[SH_SI_SHIFT_DETECTED] != 0 or sh.si[SH_SI_DISMISSED] != 0:
        return
    if (not math.isfinite(now_s)) or pause_tracking or guard_blocked or (not hmd_ok) or (not math.isfinite(hmd_age_ms)) or hmd_age_ms > 100.0:
        shift_flush_njit(sh)
        return
    if sh.si[SH_SI_HAS_LAST_SAMPLE] != 0 and (-0.5 <= (now_s - sh.sf[SH_SF_LAST_SAMPLE_S]) < 0.019):
        return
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
    if sh.u8[SH_U8_ENABLED] == 0 or sh.si[SH_SI_SHIFT_DETECTED] != 0 or sh.si[SH_SI_DISMISSED] != 0:
        return
    if sh.u8[SH_U8_PAUSED] != 0 or pause_tracking or guard_blocked or (not hmd_ok) or (not math.isfinite(hmd_age_ms)) or hmd_age_ms > 100.0:
        shift_flush_njit(sh)
        return
    now_s = float(now_ns) * 1e-9
    if sh.si[SH_SI_HAS_LAST_SAMPLE] != 0 and (-0.5 <= (now_s - sh.sf[SH_SF_LAST_SAMPLE_S]) < 0.019):
        return
    _step_sample_wxyz_njit(sh, now_s, hmd_pos3, hmd_rot_wxyz, True, body_rot_wxyz, body_valid, has_waist, hmd_age_ms, body_age_ms, False, False)


class SessionShiftDetector:
    NUM_SLOTS, CAP, DEFAULT_SHIFT_THRESHOLD_DEG, DEFAULT_WINDOW_HORIZON_S = _NS, _CAP, 16.0, 20.0
    SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH = range(7)
    CUE_NONE, CUE_TOR_WALK, CUE_INTER_TOR, CUE_LOC_HINGE, CUE_YR_HINGE = _CUE_NAMES

    shiftDetected = property(lambda s: bool(s.state.si[SH_SI_SHIFT_DETECTED]))
    maxShiftDeg = property(lambda s: float(s.state.sf[SH_SF_MAX_SHIFT_DEG]))
    dominantCue = property(lambda s: _CUE_NAMES[int(s.state.si[SH_SI_DOMINANT_CUE])])
    dismissed = property(lambda s: bool(s.state.si[SH_SI_DISMISSED]))
    evaluated = property(lambda s: bool(s.state.si[SH_SI_EVALUATED]))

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
        return ShiftSnapshot(
            bool(si[SH_SI_SHIFT_DETECTED]),
            float(sf[SH_SF_MAX_SHIFT_DEG]),
            _CUE_NAMES[int(si[SH_SI_DOMINANT_CUE])],
            bool(si[SH_SI_DISMISSED]),
            bool(si[SH_SI_EVALUATED]),
            float(sf[SH_SF_TOR_WALK_DEG]),
            float(sf[SH_SF_INTER_TOR_DEG]),
            float(sf[SH_SF_LOC_HINGE_DEG]),
            float(sf[SH_SF_YR_HINGE_DEG]),
            float(sf[SH_SF_T_LOCO_S]),
            float(sf[SH_SF_ACTIVE_ELAPSED_S]),
            bool(si[SH_SI_LOCO_FOUND]),
            float(sf[SH_SF_THRESHOLD_DEG]),
            float(sf[SH_SF_WINDOW_HORIZON_S]),
        )

    def evaluate_window_now(self) -> ShiftSnapshot:
        shift_evaluate_window_now_njit(self.state)
        return self.snapshot()

    def ingest_from_skeleton(self, skeleton: object, nowNs: Optional[int] = None, hmdRecenterGuard: Optional[object] = None) -> None:
        st = self.state
        si, sf = st.si, st.sf
        if st.u8[SH_U8_ENABLED] == 0 or si[SH_SI_SHIFT_DETECTED] != 0 or si[SH_SI_DISMISSED] != 0:
            return
        guard = hmdRecenterGuard if hmdRecenterGuard is not None else self._recenter_guard
        if guard is None and (ikm := getattr(skeleton, "ik_heading_manager", None)) is not None:
            guard = getattr(ikm, "hmd_recenter_guard", getattr(ikm, "hmdRecenterGuard", None))
        head = getattr(skeleton, "head_tracker", None)
        g_blk = False
        if guard is not None:
            s1 = getattr(guard, "is_stabilizing", getattr(guard, "isStabilizing", False))
            s2 = getattr(guard, "is_hmd_lost", getattr(guard, "isHmdLost", False))
            g_blk = bool(s1() if callable(s1) else s1) or bool(s2() if callable(s2) else s2)
        pause_trk = bool(getattr(skeleton, "pause_tracking", False))
        if st.u8[SH_U8_PAUSED] != 0 or pause_trk or g_blk or head is None or not (head.send_data and head.has_pos and head.has_rot):
            shift_flush_njit(st)
            return
        t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        h_age = max(0.0, (t_ns - head.last_data_tick_ns) * 1e-6) if head.last_data_tick_ns > 0 else 0.0
        if h_age > 100.0:
            shift_flush_njit(st)
            return
        now_s = float(t_ns) * 1e-9
        if si[SH_SI_HAS_LAST_SAMPLE] != 0 and (-0.5 <= (now_s - sf[SH_SF_LAST_SAMPLE_S]) < 0.019):
            return
        st.hp[:] = head.pos
        hq = head.get_adjusted_rot(self._q4)
        st.hr[0], st.hr[1], st.hr[2], st.hr[3] = hq[0], hq[1], hq[2], hq[3]
        pt = skeleton.pos_trackers  # type: ignore[attr-defined]
        lh = pt[6] if pt[6] and pt[6].send_data else None
        lw = pt[5] if pt[5] and pt[5].send_data else None
        lc = pt[4] if pt[4] and pt[4].send_data else None
        lu = pt[3] if pt[3] and pt[3].send_data else None
        has_w = (lh is not None) and (lw is not None)
        for k, tr in enumerate((lh if lh is not None else lw, lw if has_w else None, lc if lc is not None else lu, pt[7], pt[8], pt[9], pt[10])):
            if tr is None or not (tr.send_data and tr.has_rot and tr.accel_polarity_trusted) or tr.needs_reset or tr.is_external_6dof or tr.is_internal or tr.is_hmd or tr.is_computed or tr.has_pos:
                st.bv[k], st.ba[k] = 0, 1e9
                continue
            age = max(0.0, (t_ns - tr.last_data_tick_ns) * 1e-6) if tr.last_data_tick_ns > 0 else 0.0
            if age > 100.0:
                st.bv[k], st.ba[k] = 0, 1e9
                continue
            q = tr.get_physics_rot(self._q4)
            st.br[k, 0], st.br[k, 1], st.br[k, 2], st.br[k, 3] = q[0], q[1], q[2], q[3]
            st.bv[k], st.ba[k] = 1, age
        shift_ingest_njit(st, t_ns, st.hp, st.hr, True, h_age, st.br, st.bv, st.ba, has_w, False, False)

    def ingest_sample(self, nowSec: float, hmdPos3: Sequence[float], hmdRot4: Sequence[float], hmdValid: bool, bodyRots4: Sequence[float], bodyValid: Sequence[bool], hasWaist: Optional[bool] = None, hmdAgeMs: float = 0.0, bodyAgesMs: Optional[Sequence[float]] = None, pauseTracking: bool = False, hmdStabilizing: bool = False) -> None:
        # Legacy Kotlin-compat API: hmdRot4 and bodyRots4 are [x, y, z, w].
        st = self.state
        si, sf = st.si, st.sf
        if st.u8[SH_U8_ENABLED] == 0 or si[SH_SI_SHIFT_DETECTED] != 0 or si[SH_SI_DISMISSED] != 0:
            return
        now_s = float(nowSec)
        h_age = float(hmdAgeMs)
        hok = bool(hmdValid) and len(hmdPos3) >= 3 and len(hmdRot4) >= 4
        if (not math.isfinite(now_s)) or pauseTracking or hmdStabilizing or (not hok) or (not math.isfinite(h_age)) or h_age > 100.0:
            shift_flush_njit(st)
            return
        px, py, pz = float(hmdPos3[0]), float(hmdPos3[1]), float(hmdPos3[2])
        rx, ry, rz, rw = float(hmdRot4[0]), float(hmdRot4[1]), float(hmdRot4[2]), float(hmdRot4[3])
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz) and math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz) and math.isfinite(rw) and (rx * rx + ry * ry + rz * rz + rw * rw) > 1e-8):
            shift_flush_njit(st)
            return
        if si[SH_SI_HAS_LAST_SAMPLE] != 0 and (-0.5 <= (now_s - sf[SH_SF_LAST_SAMPLE_S]) < 0.019):
            return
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
