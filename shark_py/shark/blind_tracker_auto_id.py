"""SO(3)- and yaw-invariant blind tracker auto-ID and swap verifier (SlimeVR @ 0b6adc1a4).

Canonical quaternions are [w, x, y, z]; rotation matrices are flat row-major float64[9].
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

import numpy as np
from numba import njit

from ..slimevr.math_quat import RAD_TO_DEG, qto_mat3_s
from ..slimevr.tracker import NUM_IMUS, SLOT_CHEST, SLOT_HIP, SLOT_L_SH, SLOT_L_TH, SLOT_L_UA, SLOT_R_SH, SLOT_R_TH, SLOT_R_UA, SLOT_WAIST
from .ik_math import central_diff2_non_uniform, hmd_yaw_rad_from_mat3, huber_2d_yaw_align, project_to_so3, solve_spd_cholesky, wrap_rad, zp_filtfilt_exact, zp_svf4_and_accel

SVF_FC_HZ, GAP_RESET_S, EDGE_TRIM_S, TARGET_SAMPLE_DT_S = 4.2, 0.15, 0.40, 0.025
MAX_SUBSAMPLED_FRAMES, MIN_FIT_SAMPLES, MAX_PAIR_FIT_SAMPLES = 6_000, 25, 700
MIN_HAND_FIT_SAMPLES, MAX_HAND_FIT_SAMPLES, N_YAW_GRID = 30, 300, 18
PROMPT_LOW_TURN = "Take 2 steps or turn slightly"
SNR_LR_CONFIDENT, SWAP_W_SIGNED_MIN_CM, SWAP_SNR_UA_MIN, SWAP_W_UA_MIN_CM = 15.0, 8.0, 20.0, 12.0
SWAP_TREE_GAP_MIN, SWAP_NORM_RES_DROP_MIN, SWAP_HIP_WAIST_GAP_MIN = 0.45, 0.15, 0.35
SWAP_STRONG_TREE_GAP_MIN, SWAP_STRONG_NORM_RES_DROP_MIN = 1.50, 0.08
SWAP_TURN_TREE_GAP_FLOOR, SWAP_ARM_HAND_NORM_DROP_MIN, HMD_UPRIGHT_Y_MIN = -0.35, 0.08, 0.45
_SLOTS_6T = np.array((SLOT_HIP, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH), np.int32)
_SLOTS_7T = np.array((SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH), np.int32)
_SLOTS_9T = np.array((SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_UA, SLOT_R_UA), np.int32)
_DFS_ORDER = np.array((SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_UA, SLOT_R_UA), np.int32)
_TH_GRID = -math.pi + np.arange(N_YAW_GRID, dtype=np.float64) * (2.0 * math.pi / N_YAW_GRID)
_COS_GRID, _SIN_GRID = np.cos(_TH_GRID), np.sin(_TH_GRID)
_HAND_REG = np.array((15.0, 15.0, 15.0, 3.0, 3.0, 3.0, 1.0), np.float64)
_ROLE_LABELS = ("HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA")

class Topology(Enum):
    T6, T7, T9 = "T6", "T7", "T9"
class BoneTier(Enum):
    CHEST, WAIST, HIP, THIGH, SHIN, UPPER_ARM = "CHEST", "WAIST", "HIP", "THIGH", "SHIN", "UPPER_ARM"
_ROLE_TIERS = (BoneTier.HIP, BoneTier.WAIST, BoneTier.CHEST, BoneTier.THIGH, BoneTier.THIGH, BoneTier.SHIN, BoneTier.SHIN, BoneTier.UPPER_ARM, BoneTier.UPPER_ARM)
@dataclass(frozen=True, slots=True)
class SwapCandidate:
    roleA: int; roleB: int; label: str; gapScore: float; reason: str
@dataclass(slots=True)
class AutoIdResult:
    ok: bool; topology: Topology; predictedRoles: np.ndarray; boneTiers: list[BoneTier]
    lrConfident: bool; armLrConfident: bool; snrLr: float; wSignedCm: float
    snrUa: float; wUaCm: float; treeScore: float; promptMessage: str | None; swapCandidates: list[SwapCandidate]
@dataclass(frozen=True, slots=True)
class SwapAlert:
    candidates: list[SwapCandidate]; primary: SwapCandidate; message: str; timestampS: float
    snrLr: float; wSignedCm: float; snrUa: float; wUaCm: float; treeGapScore: float
@dataclass(slots=True)
class SwapEvalResult:
    autoId: AutoIdResult; bestTreeGap: float; bestNormResDrop: float; assignedTreeScore: float = math.nan
@dataclass(slots=True)
class EvalWorkspace:
    minCap: int = 0
    polBackupSlotA: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    polBackupSlotQ: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    def ensureFull(self, n: int) -> None:
        n3 = max(int(n), self.minCap) * 3
        if self.polBackupSlotA.size < n3: self.polBackupSlotA = np.empty(n3, dtype=np.float32)
        if self.polBackupSlotQ.size < n3: self.polBackupSlotQ = np.empty(n3, dtype=np.float32)

def isLeftSlot(slot: int) -> bool:
    return slot in (SLOT_L_TH, SLOT_L_SH, SLOT_L_UA, 9)

def isRightSlot(slot: int) -> bool:
    return slot in (SLOT_R_TH, SLOT_R_SH, SLOT_R_UA, 10)

def hasLrMirrorSwap(candidates: Sequence[SwapCandidate]) -> bool:
    for c in candidates:
        if not hasattr(c, "roleA") or not hasattr(c, "roleB"):
            return True
        ra, rb = int(c.roleA), int(c.roleB)
        if (isLeftSlot(ra) and isRightSlot(rb)) or (isRightSlot(ra) and isLeftSlot(rb)):
            return True
    return False

def defaultApplySwapsForCandidates(
    candidates: Sequence[SwapCandidate],
    snrLr: float,
    hasUnassigned: bool = False,
) -> bool:
    if hasUnassigned:
        return float(snrLr) >= SNR_LR_CONFIDENT
    if not candidates:
        return False
    return (float(snrLr) >= SNR_LR_CONFIDENT) or (not hasLrMirrorSwap(candidates))
def _pace_abort(pacer: Any, epoch: int, src: Any) -> bool:
    fn = (getattr(pacer, "maybeYield", None) or getattr(pacer, "shouldAbort", None)) if pacer is not None else None
    return bool(fn(src if src is not None else epoch)) if fn is not None else False
def _opt_hand(mask: Any, pos: Any, n: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    if mask is None or pos is None: return None, None
    m, p = np.asarray(mask, np.bool_).ravel(), np.asarray(pos, np.float64).ravel()
    return (m[:n], p[: n * 3].reshape((n, 3))) if (m.size >= n and p.size >= n * 3) else (None, None)
@njit(nogil=True, cache=True)
def _pct(arr: np.ndarray, n: int, pct: float) -> float:
    if n <= 0: return 0.0
    s, pos = np.sort(arr[:n].copy()), (pct * 0.01) * (n - 1); lo = min(max(int(pos), 0), n - 1)
    return s[lo] * (1.0 - (pos - lo)) + s[min(n - 1, lo + 1)] * (pos - lo)
@njit(nogil=True, cache=True)
def _clamp3(u: np.ndarray, off: int, lim: float) -> None:
    nrm = math.sqrt(u[off] ** 2 + u[off + 1] ** 2 + u[off + 2] ** 2)
    if nrm > lim: sc = lim / nrm; u[off], u[off + 1], u[off + 2] = u[off] * sc, u[off + 1] * sc, u[off + 2] * sc
@njit(nogil=True, cache=True)
def _mv3(m: np.ndarray, v0: float, v1: float, v2: float):
    return m[0, 0] * v0 + m[0, 1] * v1 + m[0, 2] * v2, m[1, 0] * v0 + m[1, 1] * v1 + m[1, 2] * v2, m[2, 0] * v0 + m[2, 1] * v1 + m[2, 2] * v2
@njit(nogil=True, cache=True)
def _aff3(a: np.ndarray, k: np.ndarray, u: np.ndarray, off: int):
    m0, m1, m2 = _mv3(k, u[off], u[off + 1], u[off + 2]); return a[0] + m0, a[1] + m1, a[2] + m2
@njit(nogil=True, cache=True)
def _interp_gaps(n: int, d: int, t: np.ndarray, a: np.ndarray, valid: np.ndarray, is_so3: bool) -> None:
    iv = np.flatnonzero(valid[:n]); nv = iv.size
    if nv == n or nv < 2: return
    i_f, i_l, t_f, t_l, ck, tmp = iv[0], iv[nv - 1], t[iv[0]], t[iv[nv - 1]], 0, np.empty(9)
    for i in range(n):
        if valid[i]: continue
        ti = t[i]
        if i <= i_f or ti <= t_f: a[i] = a[i_f]
        elif i >= i_l or ti >= t_l: a[i] = a[i_l]
        else:
            while ck + 1 < nv and t[iv[ck + 1]] < ti: ck += 1
            i0, i1 = iv[ck], iv[min(nv - 1, ck + 1)]
            if i0 == i1: a[i] = a[i0]
            else:
                dt = t[i1] - t[i0]; al = min(1.0, max(0.0, (ti - t[i0]) / dt)) if dt > 1e-12 else 0.0
                if is_so3:
                    for c in range(9): tmp[c] = a[i0, c] + al * (a[i1, c] - a[i0, c])
                    project_to_so3(tmp, 0, a[i], 0)
                else:
                    for c in range(d): a[i, c] = a[i0, c] + al * (a[i1, c] - a[i0, c])
@njit(nogil=True, cache=True)
def _extract_hmd(ph_in: np.ndarray, hq_in: np.ndarray, hr_in: np.ndarray, n: int, use_q: bool):
    ph, rh, ok = np.zeros((n, 3)), np.zeros((n, 9)), np.zeros(n, np.bool_)
    for i in range(n):
        p0, p1, p2 = np.float64(ph_in[i, 0]), np.float64(ph_in[i, 1]), np.float64(ph_in[i, 2])
        if use_q:
            w, x, y, z = np.float64(hq_in[i, 0]), np.float64(hq_in[i, 1]), np.float64(hq_in[i, 2]), np.float64(hq_in[i, 3]); n2 = w * w + x * x + y * y + z * z
            if math.isfinite(p0 + p1 + p2 + n2) and n2 > 1e-12: ok[i], ph[i, 0], ph[i, 1], ph[i, 2] = True, p0, p1, p2; qto_mat3_s(w, x, y, z, rh[i], 0); continue
        elif math.isfinite(p0 + p1 + p2 + np.float64(np.sum(hr_in[i]))):
            ok[i], ph[i, 0], ph[i, 1], ph[i, 2] = True, p0, p1, p2
            for c in range(9): rh[i, c] = np.float64(hr_in[i, c])
            continue
        rh[i, 0] = rh[i, 4] = rh[i, 8] = 1.0
    return ph, rh, ok
@njit(nogil=True, cache=True)
def _prepare_hmd_njit(n: int, t: np.ndarray, ph_raw: np.ndarray, rh_raw: np.ndarray, hv: np.ndarray):
    dp, dq, fr, froz = np.zeros(n), np.zeros(n), np.zeros(n, np.bool_), np.zeros(n, np.bool_); fr[0] = hv[0]
    for i in range(1, n):
        if hv[i] and hv[i - 1]:
            dpi = math.sqrt((ph_raw[i, 0] - ph_raw[i - 1, 0]) ** 2 + (ph_raw[i, 1] - ph_raw[i - 1, 1]) ** 2 + (ph_raw[i, 2] - ph_raw[i - 1, 2]) ** 2)
            dqi = math.acos(min(1.0, max(-1.0, (np.dot(rh_raw[i], rh_raw[i - 1]) - 1.0) * 0.5))) * RAD_TO_DEG
            dp[i], dq[i], fr[i] = dpi, dqi, (dpi < 1e-7 and dqi < 1e-7)
    for i in range(n - 2):
        if fr[i] and fr[i + 1] and fr[i + 2]: froz[i] = froz[i + 1] = froz[i + 2] = True
    h_ok = hv & (~froz) & (dp <= 0.25) & (dq <= 30.0)
    use_hmd = (int(np.count_nonzero(h_ok)) >= MIN_FIT_SAMPLES) or (not bool(np.all(hv)))
    _interp_gaps(n, 3, t, ph_raw, h_ok, False); _interp_gaps(n, 9, t, rh_raw, h_ok, True)
    p_nk = np.empty((n, 3))
    for i in range(n):
        for r in range(3): p_nk[i, r] = ph_raw[i, r] + 0.13 * rh_raw[i, r * 3 + 2] - 0.08 * rh_raw[i, r * 3 + 1]
    pnk_f, ah_f, rh_f, k_hmd = np.empty(n * 3), np.empty(n * 3), np.empty(n * 9), np.empty(n * 9)
    zp_svf4_and_accel(p_nk.ravel(), n, 3, t, SVF_FC_HZ, GAP_RESET_S, pnk_f, ah_f)
    zp_filtfilt_exact(rh_raw.ravel(), n, 9, t, 1.0 / (2.0 * math.pi * SVF_FC_HZ), 0.7071067811865476, GAP_RESET_S, rh_f)
    rh_f2 = rh_f.reshape((n, 9))
    for i in range(n): project_to_so3(rh_f2[i], 0, rh_f2[i], 0)
    central_diff2_non_uniform(rh_f, n, 9, t, GAP_RESET_S, k_hmd)
    dt_med = _pct(np.maximum(1e-4, t[1:n] - t[: n - 1]), n - 1, 50.0) if n >= 2 else 0.00625
    stride = max(1, int(math.floor(TARGET_SAMPLE_DT_S / max(dt_med, 1e-4) + 0.5)))
    t_lo, t_hi, sel, ns, i = t[0] + EDGE_TRIM_S, t[n - 1] - EDGE_TRIM_S, np.empty(n, np.int32), 0, 0
    while i < n:
        if t_lo <= t[i] <= t_hi: sel[ns] = i; ns += 1; i += stride
        else: i += 1
    idx = sel[:ns] if ns >= MIN_FIT_SAMPLES else np.arange(0, n, stride, np.int32); ns = idx.size
    if ns > MAX_SUBSAMPLED_FRAMES: idx = idx[0:ns : (ns + MAX_SUBSAMPLED_FRAMES - 1) // MAX_SUBSAMPLED_FRAMES].copy(); ns = idx.size
    ts = t[idx]
    dt_s = _pct(np.maximum(1e-4, ts[1:ns] - ts[: ns - 1]), ns - 1, 50.0) if ns >= 2 else 0.025
    return ns, idx, dt_s, use_hmd, ah_f.reshape((n, 3))[idx], k_hmd.reshape((n, 9))[idx], ph_raw[idx], rh_f2[idx], h_ok[idx], pnk_f.reshape((n, 3))[idx]
@njit(nogil=True, cache=True)
def _extract_trackers_njit(n: int, k: int, ns: int, idx: np.ndarray, t: np.ndarray, use_hmd: bool, vh_s: np.ndarray, q_nk4: np.ndarray, r_nk9: np.ndarray, a_nk3: np.ndarray, fr_nk: np.ndarray, slots: np.ndarray, active_m: np.ndarray, mode: int):
    a_s, r_s, k_s, v_s = np.empty((k, ns, 3)), np.empty((k, ns, 9)), np.empty((k, ns, 9)), np.empty((k, ns), np.bool_)
    r_tmp, a_tmp, ok_tmp, af, rf, ko = np.empty((n, 9)), np.empty((n, 3)), np.empty(n, np.bool_), np.empty(n * 3), np.empty(n * 9), np.empty(n * 9)
    for bi in range(k):
        col, all_ok = (slots[bi] if mode == 2 else bi), True; bit = 1 << col
        for i in range(n):
            fr = ((active_m[i] & bit) != 0) if mode == 2 else fr_nk[i, col]
            ax, ay, az = np.float64(a_nk3[i, col, 0]), np.float64(a_nk3[i, col, 1]), np.float64(a_nk3[i, col, 2])
            if mode == 1:
                if fr and math.isfinite(ax + ay + az + np.float64(np.sum(r_nk9[i, col]))):
                    ok_tmp[i], a_tmp[i, 0], a_tmp[i, 1], a_tmp[i, 2] = True, ax, ay, az
                    for c in range(9): r_tmp[i, c] = np.float64(r_nk9[i, col, c])
                    continue
            else:
                w, x, y, z = np.float64(q_nk4[i, col, 0]), np.float64(q_nk4[i, col, 1]), np.float64(q_nk4[i, col, 2]), np.float64(q_nk4[i, col, 3]); n2 = w * w + x * x + y * y + z * z
                if fr and math.isfinite(n2 + ax + ay + az) and n2 > 1e-12: ok_tmp[i], a_tmp[i, 0], a_tmp[i, 1], a_tmp[i, 2] = True, ax, ay, az; qto_mat3_s(w, x, y, z, r_tmp[i], 0); continue
            ok_tmp[i], all_ok, a_tmp[i], r_tmp[i] = False, False, 0.0, 0.0; r_tmp[i, 0] = r_tmp[i, 4] = r_tmp[i, 8] = 1.0
        if not all_ok: _interp_gaps(n, 9, t, r_tmp, ok_tmp, True); _interp_gaps(n, 3, t, a_tmp, ok_tmp, False)
        zp_svf4_and_accel(a_tmp.ravel(), n, 3, t, SVF_FC_HZ, GAP_RESET_S, af, None)
        zp_svf4_and_accel(r_tmp.ravel(), n, 9, t, SVF_FC_HZ, GAP_RESET_S, rf, ko)
        a_s[bi], r_s[bi], k_s[bi], v_s[bi] = af.reshape((n, 3))[idx], rf.reshape((n, 9))[idx], ko.reshape((n, 9))[idx], ((ok_tmp[idx] & vh_s) if use_hmd else ok_tmp[idx])
    return a_s, r_s, k_s, v_s

@njit(nogil=True, cache=True)
def _fit_coupling_njit(ns: int, a1s: np.ndarray, k1s: np.ndarray, v1: np.ndarray, a2s: np.ndarray, k2s: np.ndarray, v2: np.ndarray, lam_pm: float, lmax1: float, lmax2: float, dbase: float, dslope: float, is_hmd: bool):
    raw, act, n_raw, n_act = np.empty(ns, np.int32), np.empty(ns, np.int32), 0, 0
    for i in range(ns):
        if v1[i] and v2[i]:
            raw[n_raw] = i; n_raw += 1
            na1 = a1s[i, 0] ** 2 + a1s[i, 1] ** 2 + a1s[i, 2] ** 2
            na2 = 0.0 if is_hmd else (a2s[i, 0] ** 2 + a2s[i, 1] ** 2 + a2s[i, 2] ** 2)
            fk1 = fk2 = 0.0
            for c in range(9): fk1 += k1s[i, c] * k1s[i, c]; fk2 += k2s[i, c] * k2s[i, c]
            if max(math.sqrt(na1 + na2), 0.15 * math.sqrt(max(fk1, fk2))) > 0.25: act[n_act] = i; n_act += 1
    out = np.zeros(10); out[1], out[2] = 99.0, 9.9
    if n_raw < MIN_FIT_SAMPLES: return out
    use_act = n_act >= MIN_FIT_SAMPLES; uc = n_act if use_act else n_raw
    m = MAX_PAIR_FIT_SAMPLES if uc > MAX_PAIR_FIT_SAMPLES else uc
    a1, a2, k1, k2 = np.empty((m, 3)), np.empty((m, 3)), np.empty((m, 9)), np.empty((m, 9))
    b11, b22, c0, cc, cs = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
    g10, g1c, g1s, g20, g2c, g2s = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    y2_0 = y2_c = y2_s = 0.0
    for q in range(m):
        sp = (q * (uc - 1)) // (MAX_PAIR_FIT_SAMPLES - 1) if uc > MAX_PAIR_FIT_SAMPLES else q
        ii = act[sp] if use_act else raw[sp]
        a10, a11, a12, a20, a21, a22 = a1s[ii, 0], a1s[ii, 1], a1s[ii, 2], a2s[ii, 0], a2s[ii, 1], a2s[ii, 2]
        a1[q, 0], a1[q, 1], a1[q, 2], a2[q, 0], a2[q, 1], a2[q, 2] = a10, a11, a12, a20, a21, a22
        y2_0 += a10 * a10 + a11 * a11 + a12 * a12 + a20 * a20 + a21 * a21 + a22 * a22 - 2.0 * a11 * a21
        y2_c -= 2.0 * (a10 * a20 + a12 * a22); y2_s -= 2.0 * (a10 * a22 - a12 * a20)
        for c in range(9): k1[q, c], k2[q, c] = k1s[ii, c], k2s[ii, c]
        for r in range(3):
            k1r0, k1r1, k1r2 = k1[q, r], k1[q, 3 + r], k1[q, 6 + r]
            k2r0, k2r1, k2r2 = k2[q, r], k2[q, 3 + r], k2[q, 6 + r]
            g10[r] += k1r1 * a21 - (k1r0 * a10 + k1r1 * a11 + k1r2 * a12); g1c[r] += k1r0 * a20 + k1r2 * a22; g1s[r] += k1r0 * a22 - k1r2 * a20
            g20[r] += k2r1 * a11 - (k2r0 * a20 + k2r1 * a21 + k2r2 * a22); g2c[r] += k2r0 * a10 + k2r2 * a12; g2s[r] += k2r2 * a10 - k2r0 * a12
            for col in range(3):
                k1c0, k1c1, k1c2 = k1[q, col], k1[q, 3 + col], k1[q, 6 + col]
                k2c0, k2c1, k2c2 = k2[q, col], k2[q, 3 + col], k2[q, 6 + col]
                b11[r, col] += k1r0 * k1c0 + k1r1 * k1c1 + k1r2 * k1c2; b22[r, col] += k2r0 * k2c0 + k2r1 * k2c1 + k2r2 * k2c2
                c0[r, col] += k1r1 * k2c1; cc[r, col] += k1r0 * k2c0 + k1r2 * k2c2; cs[r, col] += k1r0 * k2c2 - k1r2 * k2c0
    lam, ata, aty, lflat, u_try, u_cur, best_cost, th = lam_pm * m, np.zeros(36), np.zeros(6), np.zeros(36), np.zeros(6), np.zeros(6), 1e18, 0.0
    for ti in range(N_YAW_GRID):
        cg, sg = _COS_GRID[ti], _SIN_GRID[ti]
        for r in range(3):
            aty[r], aty[r + 3] = g10[r] + cg * g1c[r] + sg * g1s[r], g20[r] + cg * g2c[r] + sg * g2s[r]
            for c in range(3):
                v12 = -(c0[r, c] + cg * cc[r, c] + sg * cs[r, c])
                ata[r * 6 + c] = b11[r, c] + (lam if r == c else 0.0)
                ata[(r + 3) * 6 + (c + 3)] = b22[r, c] + (lam if r == c else 0.0)
                ata[r * 6 + (c + 3)] = v12; ata[(c + 3) * 6 + r] = v12
        solve_spd_cholesky(6, ata, aty, u_try, lflat, 1e-12); _clamp3(u_try, 0, lmax1); _clamp3(u_try, 3, lmax2)
        quad = y2_0 + cg * y2_c + sg * y2_s
        for r in range(6):
            ur = u_try[r]; quad -= 2.0 * ur * aty[r]; s_row = 0.0
            for c in range(6): s_row += (ata[r * 6 + c] - (lam if r == c else 0.0)) * u_try[c]
            quad += ur * s_row
        if quad / m < best_cost: best_cost, th = quad / m, _TH_GRID[ti]; u_cur[:] = u_try
    p1x, p1z, p2x, p2z, h_act, h_w, info2 = np.empty(m), np.empty(m), np.empty(m), np.empty(m), np.empty(m, np.int32), np.empty(m), np.zeros(2)
    for _ in range(4):
        c, s = math.cos(th), math.sin(th); ata[:] = 0.0; aty[:] = 0.0
        u0, u1, u2, u3, u4, u5 = u_cur[0], u_cur[1], u_cur[2], u_cur[3], u_cur[4], u_cur[5]
        for q in range(m):
            a10, a11, a12, a20, a21, a22 = a1[q, 0], a1[q, 1], a1[q, 2], a2[q, 0], a2[q, 1], a2[q, 2]
            k10, k11, k12, k13, k14, k15, k16, k17, k18 = k1[q, 0], k1[q, 1], k1[q, 2], k1[q, 3], k1[q, 4], k1[q, 5], k1[q, 6], k1[q, 7], k1[q, 8]
            k20, k21, k22, k23, k24, k25, k26, k27, k28 = k2[q, 0], k2[q, 1], k2[q, 2], k2[q, 3], k2[q, 4], k2[q, 5], k2[q, 6], k2[q, 7], k2[q, 8]
            p10, p11, p12 = a10 + k10 * u0 + k11 * u1 + k12 * u2, a11 + k13 * u0 + k14 * u1 + k15 * u2, a12 + k16 * u0 + k17 * u1 + k18 * u2
            p20, p21, p22 = a20 + k20 * u3 + k21 * u4 + k22 * u5, a21 + k23 * u3 + k24 * u4 + k25 * u5, a22 + k26 * u3 + k27 * u4 + k28 * u5
            rn2 = ((c * p20 + s * p22) - p10) ** 2 + (p21 - p11) ** 2 + ((-s * p20 + c * p22) - p12) ** 2
            y0, y1, y2 = (c * a20 + s * a22) - a10, a21 - a11, (-s * a20 + c * a22) - a12
            rat = rn2 / ((dbase + dslope * math.sqrt(y0 * y0 + y1 * y1 + y2 * y2)) ** 2); cw = 1.0 / (1.0 + rat * rat)
            r03, r04, r05 = -(c * k20 + s * k26), -(c * k21 + s * k27), -(c * k22 + s * k28)
            r13, r14, r15 = -k23, -k24, -k25
            r23, r24, r25 = -(-s * k20 + c * k26), -(-s * k21 + c * k27), -(-s * k22 + c * k28)
            cy0, cy1, cy2 = cw * y0, cw * y1, cw * y2
            aty[0] += k10 * cy0 + k13 * cy1 + k16 * cy2; aty[1] += k11 * cy0 + k14 * cy1 + k17 * cy2; aty[2] += k12 * cy0 + k15 * cy1 + k18 * cy2
            aty[3] += r03 * cy0 + r13 * cy1 + r23 * cy2; aty[4] += r04 * cy0 + r14 * cy1 + r24 * cy2; aty[5] += r05 * cy0 + r15 * cy1 + r25 * cy2
            ata[0] += cw * (k10 * k10 + k13 * k13 + k16 * k16); ata[1] += cw * (k10 * k11 + k13 * k14 + k16 * k17); ata[2] += cw * (k10 * k12 + k13 * k15 + k16 * k18)
            ata[3] += cw * (k10 * r03 + k13 * r13 + k16 * r23); ata[4] += cw * (k10 * r04 + k13 * r14 + k16 * r24); ata[5] += cw * (k10 * r05 + k13 * r15 + k16 * r25)
            ata[7] += cw * (k11 * k11 + k14 * k14 + k17 * k17); ata[8] += cw * (k11 * k12 + k14 * k15 + k17 * k18)
            ata[9] += cw * (k11 * r03 + k14 * r13 + k17 * r23); ata[10] += cw * (k11 * r04 + k14 * r14 + k17 * r24); ata[11] += cw * (k11 * r05 + k14 * r15 + k17 * r25)
            ata[14] += cw * (k12 * k12 + k15 * k15 + k18 * k18)
            ata[15] += cw * (k12 * r03 + k15 * r13 + k18 * r23); ata[16] += cw * (k12 * r04 + k15 * r14 + k18 * r24); ata[17] += cw * (k12 * r05 + k15 * r15 + k18 * r25)
            ata[21] += cw * (r03 * r03 + r13 * r13 + r23 * r23); ata[22] += cw * (r03 * r04 + r13 * r14 + r23 * r24); ata[23] += cw * (r03 * r05 + r13 * r15 + r23 * r25)
            ata[28] += cw * (r04 * r04 + r14 * r14 + r24 * r24); ata[29] += cw * (r04 * r05 + r14 * r15 + r24 * r25)
            ata[35] += cw * (r05 * r05 + r15 * r15 + r25 * r25)
        for r in range(6):
            ata[r * 6 + r] += lam
            for col in range(r + 1, 6): ata[col * 6 + r] = ata[r * 6 + col]
        solve_spd_cholesky(6, ata, aty, u_cur, lflat, 1e-12); _clamp3(u_cur, 0, lmax1); _clamp3(u_cur, 3, lmax2)
        u0, u1, u2, u3, u4, u5 = u_cur[0], u_cur[1], u_cur[2], u_cur[3], u_cur[4], u_cur[5]
        for q in range(m):
            p1x[q], p1z[q] = a1[q, 0] + k1[q, 0] * u0 + k1[q, 1] * u1 + k1[q, 2] * u2, a1[q, 2] + k1[q, 6] * u0 + k1[q, 7] * u1 + k1[q, 8] * u2
            p2x[q], p2z[q] = a2[q, 0] + k2[q, 0] * u3 + k2[q, 1] * u4 + k2[q, 2] * u5, a2[q, 2] + k2[q, 6] * u3 + k2[q, 7] * u4 + k2[q, 8] * u5
        th = wrap_rad(huber_2d_yaw_align(p1x, p1z, p2x, p2z, m, h_act, h_w, 0.4, 4, 0.10, info2))
    cf, sf, rn, sp1, sp2 = math.cos(th), math.sin(th), np.empty(m), 0.0, 0.0
    u0, u1, u2, u3, u4, u5 = u_cur[0], u_cur[1], u_cur[2], u_cur[3], u_cur[4], u_cur[5]
    for q in range(m):
        p10, p11, p12 = a1[q, 0] + k1[q, 0] * u0 + k1[q, 1] * u1 + k1[q, 2] * u2, a1[q, 1] + k1[q, 3] * u0 + k1[q, 4] * u1 + k1[q, 5] * u2, a1[q, 2] + k1[q, 6] * u0 + k1[q, 7] * u1 + k1[q, 8] * u2
        q20, q21, q22 = a2[q, 0] + k2[q, 0] * u3 + k2[q, 1] * u4 + k2[q, 2] * u5, a2[q, 1] + k2[q, 3] * u3 + k2[q, 4] * u4 + k2[q, 5] * u5, a2[q, 2] + k2[q, 6] * u3 + k2[q, 7] * u4 + k2[q, 8] * u5
        p20, p21, p22 = cf * q20 + sf * q22, q21, -sf * q20 + cf * q22
        rn[q] = math.sqrt((p10 - p20) ** 2 + (p11 - p21) ** 2 + (p12 - p22) ** 2); sp1 += p10 * p10 + p11 * p11 + p12 * p12; sp2 += p20 * p20 + p21 * p21 + p22 * p22
    thr = max(1e-6, _pct(rn, m, 85.0)); ss, cn = 0.0, 0
    for q in range(m):
        if rn[q] <= thr: ss += rn[q] * rn[q]; cn += 1
    if cn == 0:
        for q in range(m): ss += rn[q] * rn[q]
        cn = m
    rms = math.sqrt(ss / cn)
    out[0], out[1], out[2], out[3:9], out[9] = 1.0, rms, rms / max(0.30, math.sqrt((sp1 / m) if is_hmd else (0.5 * (sp1 + sp2) / m))), u_cur, th
    return out
@njit(nogil=True, cache=True)
def _fit_hand_sphere_njit(ns: int, pnk: np.ndarray, rc_b: np.ndarray, ri_b: np.ndarray, phand: np.ndarray, valid: np.ndarray, psi_c: float, dt_s: float):
    idx0 = np.flatnonzero(valid[:ns])
    if idx0.size < MIN_HAND_FIT_SAMPLES: return False, 99.0, 0.0
    desp, nd = np.empty(idx0.size, np.int32), 1; desp[0] = idx0[0]
    for q in range(1, idx0.size):
        a, b = idx0[q], idx0[q - 1]
        if math.sqrt((phand[a, 0] - phand[b, 0]) ** 2 + (phand[a, 1] - phand[b, 1]) ** 2 + (phand[a, 2] - phand[b, 2]) ** 2) < 0.08: desp[nd] = a; nd += 1
    if nd < MIN_HAND_FIT_SAMPLES: return False, 99.0, 0.0
    rel_all = np.empty((nd, 3))
    for q in range(nd):
        ii = desp[q]; rel_all[q, 0], rel_all[q, 1], rel_all[q, 2] = phand[ii, 0] - pnk[ii, 0], phand[ii, 1] - pnk[ii, 1], phand[ii, 2] - pnk[ii, 2]
    mx, my, mz, dt_safe, act, na = _pct(rel_all[:, 0], nd, 50.0), _pct(rel_all[:, 1], nd, 50.0), _pct(rel_all[:, 2], nd, 50.0), max(dt_s, 0.01), np.empty(nd, np.int32), 0
    for q in range(nd):
        dr = (math.sqrt((rel_all[q, 0] - rel_all[q - 1, 0]) ** 2 + (rel_all[q, 1] - rel_all[q - 1, 1]) ** 2 + (rel_all[q, 2] - rel_all[q - 1, 2]) ** 2) / dt_safe) if q > 0 else 0.0
        if dr > 0.15 or math.sqrt((rel_all[q, 0] - mx) ** 2 + (rel_all[q, 1] - my) ** 2 + (rel_all[q, 2] - mz) ** 2) > 0.09: act[na] = q; na += 1
    sn = na if na >= 25 else nd; m = MAX_HAND_FIT_SAMPLES if sn > MAX_HAND_FIT_SAMPLES else sn
    idx, rel, sx, sy, sz = np.empty(m, np.int32), np.empty((m, 3)), 0.0, 0.0, 0.0
    for q in range(m):
        sp = (q * (sn - 1)) // (MAX_HAND_FIT_SAMPLES - 1) if sn > MAX_HAND_FIT_SAMPLES else q
        src = act[sp] if na >= 25 else sp; idx[q] = desp[src]
        rx, ry, rz = rel_all[src, 0], rel_all[src, 1], rel_all[src, 2]; rel[q, 0], rel[q, 1], rel[q, 2] = rx, ry, rz; sx += rx; sy += ry; sz += rz
    sx /= m; sy /= m; sz /= m; es = 0.0
    for q in range(m): es += (rel[q, 0] - sx) ** 2 + (rel[q, 1] - sy) ** 2 + (rel[q, 2] - sz) ** 2
    exc_cm = math.sqrt(es / m) * 100.0
    if exc_cm < 5.0: return False, 99.0, exc_cm
    cc, sc, rc_w, ri_s, ri_w = math.cos(psi_c), math.sin(psi_c), np.empty((m, 9)), np.empty((m, 9)), np.empty((m, 9))
    for q in range(m):
        ii = idx[q]
        for col in range(3):
            r0, r1, r2 = rc_b[ii, col], rc_b[ii, 3 + col], rc_b[ii, 6 + col]
            rc_w[q, col], rc_w[q, 3 + col], rc_w[q, 6 + col] = cc * r0 + sc * r2, r1, -sc * r0 + cc * r2
        for c in range(9): ri_s[q, c] = ri_b[ii, c]
    jmat, rvec, l_mat, st, res_cm, best_std = np.empty((m, 7)), np.empty(m), np.zeros(49), np.zeros(7), np.empty(m), 1e18
    jmat[:, 6] = -1.0
    for ti in range(N_YAW_GRID):
        cg, sg, md0, md1, md2 = _COS_GRID[ti], _SIN_GRID[ti], 0.0, 0.0, 0.0
        for q in range(m):
            for col in range(3):
                m0, m1, m2 = ri_s[q, col], ri_s[q, 3 + col], ri_s[q, 6 + col]
                ri_w[q, col], ri_w[q, 3 + col], ri_w[q, 6 + col] = cg * m0 + sg * m2, m1, -sg * m0 + cg * m2
            rx, ry, rz = rel[q, 0], rel[q, 1], rel[q, 2]
            md0 += ri_w[q, 0] * rx + ri_w[q, 3] * ry + ri_w[q, 6] * rz; md1 += ri_w[q, 1] * rx + ri_w[q, 4] * ry + ri_w[q, 7] * rz; md2 += ri_w[q, 2] * rx + ri_w[q, 5] * ry + ri_w[q, 8] * rz
        md0 /= m; md1 /= m; md2 /= m; mdn = max(math.sqrt(md0 * md0 + md1 * md1 + md2 * md2), 1e-6)
        vc0 = vc1 = vc2 = 0.0; vi0, vi1, vi2, lla = 0.25 * md0 / mdn, 0.25 * md1 / mdn, 0.25 * md2 / mdn, 0.28
        for _ in range(10):
            for q in range(m):
                dfx = rel[q, 0] - (rc_w[q, 0] * vc0 + rc_w[q, 1] * vc1 + rc_w[q, 2] * vc2) - (ri_w[q, 0] * vi0 + ri_w[q, 1] * vi1 + ri_w[q, 2] * vi2)
                dfy = rel[q, 1] - (rc_w[q, 3] * vc0 + rc_w[q, 4] * vc1 + rc_w[q, 5] * vc2) - (ri_w[q, 3] * vi0 + ri_w[q, 4] * vi1 + ri_w[q, 5] * vi2)
                dfz = rel[q, 2] - (rc_w[q, 6] * vc0 + rc_w[q, 7] * vc1 + rc_w[q, 8] * vc2) - (ri_w[q, 6] * vi0 + ri_w[q, 7] * vi1 + ri_w[q, 8] * vi2)
                dist = max(math.sqrt(dfx * dfx + dfy * dfy + dfz * dfz), 1e-4); invd = 1.0 / dist; ux, uy, uz = dfx * invd, dfy * invd, dfz * invd
                jmat[q, 0], jmat[q, 1], jmat[q, 2] = -(rc_w[q, 0] * ux + rc_w[q, 3] * uy + rc_w[q, 6] * uz), -(rc_w[q, 1] * ux + rc_w[q, 4] * uy + rc_w[q, 7] * uz), -(rc_w[q, 2] * ux + rc_w[q, 5] * uy + rc_w[q, 8] * uz)
                jmat[q, 3], jmat[q, 4], jmat[q, 5] = -(ri_w[q, 0] * ux + ri_w[q, 3] * uy + ri_w[q, 6] * uz), -(ri_w[q, 1] * ux + ri_w[q, 4] * uy + ri_w[q, 7] * uz), -(ri_w[q, 2] * ux + ri_w[q, 5] * uy + ri_w[q, 8] * uz)
                rvec[q] = -(dist - lla)
            h2, g_vec = jmat.T @ jmat, jmat.T @ rvec
            for r in range(7): h2[r, r] += _HAND_REG[r]
            g_vec[0] -= 15.0 * vc0; g_vec[1] -= 15.0 * vc1; g_vec[2] -= 15.0 * vc2; g_vec[6] -= lla - 0.28
            solve_spd_cholesky(7, h2.ravel(), g_vec, st, l_mat, 1e-12)
            vc0 += min(0.05, max(-0.05, st[0])); vc1 += min(0.05, max(-0.05, st[1])); vc2 += min(0.05, max(-0.05, st[2]))
            vi0 += min(0.05, max(-0.05, st[3])); vi1 += min(0.05, max(-0.05, st[4])); vi2 += min(0.05, max(-0.05, st[5]))
            lla = min(0.42, max(0.14, lla + min(0.05, max(-0.05, st[6]))))
            n1 = math.sqrt(vc0 * vc0 + vc1 * vc1 + vc2 * vc2)
            if n1 > 0.35: sc1 = 0.35 / n1; vc0 *= sc1; vc1 *= sc1; vc2 *= sc1
            n2 = math.sqrt(vi0 * vi0 + vi1 * vi1 + vi2 * vi2)
            if n2 > 0.42: sc2 = 0.42 / n2; vi0 *= sc2; vi1 *= sc2; vi2 *= sc2
        for q in range(m):
            dfx = rel[q, 0] - (rc_w[q, 0] * vc0 + rc_w[q, 1] * vc1 + rc_w[q, 2] * vc2) - (ri_w[q, 0] * vi0 + ri_w[q, 1] * vi1 + ri_w[q, 2] * vi2)
            dfy = rel[q, 1] - (rc_w[q, 3] * vc0 + rc_w[q, 4] * vc1 + rc_w[q, 5] * vc2) - (ri_w[q, 3] * vi0 + ri_w[q, 4] * vi1 + ri_w[q, 5] * vi2)
            dfz = rel[q, 2] - (rc_w[q, 6] * vc0 + rc_w[q, 7] * vc1 + rc_w[q, 8] * vc2) - (ri_w[q, 6] * vi0 + ri_w[q, 7] * vi1 + ri_w[q, 8] * vi2)
            res_cm[q] = abs(math.sqrt(dfx * dfx + dfy * dfy + dfz * dfz) - lla) * 100.0
        thr, ss, cn = max(1.0, _pct(res_cm, m, 90.0)), 0.0, 0
        for q in range(m):
            if res_cm[q] <= thr: ss += res_cm[q] * res_cm[q]; cn += 1
        if cn == 0:
            for q in range(m): ss += res_cm[q] * res_cm[q]
            cn = m
        best_std = min(best_std, math.sqrt(ss / cn))
    return True, best_std, exc_cm
@njit(nogil=True, cache=True)
def _eval_turning_lock_njit(ns: int, rp: np.ndarray, kp: np.ndarray, vp: np.ndarray, al: np.ndarray, kl: np.ndarray, vl: np.ndarray, ar: np.ndarray, kr: np.ndarray, vr: np.ndarray, vh: np.ndarray, ph: np.ndarray, rh: np.ndarray, hy_thr: float, xr_hmd: np.ndarray, psi_p: float, fit_l: np.ndarray, fit_r: np.ndarray):
    cp, sp, cl, sl, cr, sr = math.cos(psi_p), math.sin(psi_p), math.cos(psi_p + fit_l[9]), math.sin(psi_p + fit_l[9]), math.cos(psi_p + fit_r[9]), math.sin(psi_p + fit_r[9])
    mm = vh & vp & vl & vr; um = mm & (ph[:, 1] >= hy_thr) & (rh[:, 4] >= HMD_UPRIGHT_Y_MIN)
    use_m, xr0, xr1, xr2 = (um if int(np.count_nonzero(um)) >= 12 else mm), 1.0, 0.0, 0.0
    if int(np.count_nonzero(use_m)) >= 12:
        sx = sy = sz = 0.0
        for i in range(ns):
            if use_m[i]:
                rx, rz = cp * xr_hmd[i, 0] - sp * xr_hmd[i, 2], sp * xr_hmd[i, 0] + cp * xr_hmd[i, 2]
                sx += rp[i, 0] * rx + rp[i, 6] * rz; sy += rp[i, 1] * rx + rp[i, 7] * rz; sz += rp[i, 2] * rx + rp[i, 8] * rz
        nrm = math.sqrt(sx * sx + sy * sy + sz * sz)
        if nrm > 1e-6: xr0, xr1, xr2 = sx / nrm, sy / nrm, sz / nrm
    u_dot, vidx, nv = (fit_r[3] - fit_l[3]) * xr0 + (fit_r[4] - fit_l[4]) * xr1 + (fit_r[5] - fit_l[5]) * xr2, np.empty(ns, np.int32), 0
    for i in range(ns):
        if mm[i] and np.dot(kp[i], kp[i]) > 0.25: vidx[nv] = i; nv += 1
    if nv < 10: return 0.0, u_dot, 0.0
    gv, yd, gg, gy, wt, res, g_sum = np.empty((nv, 3)), np.empty((nv, 3)), np.empty(nv), np.empty(nv), np.ones(nv), np.empty(nv), 0.0
    for q in range(nv):
        i = vidx[q]; g0, g1, g2 = _mv3(kp[i].reshape((3, 3)), xr0, xr1, xr2); gv[q, 0], gv[q, 1], gv[q, 2] = cp * g0 + sp * g2, g1, -sp * g0 + cp * g2
        pl0, pl1, pl2 = _aff3(al[i], kl[i].reshape((3, 3)), fit_l, 6); pr0, pr1, pr2 = _aff3(ar[i], kr[i].reshape((3, 3)), fit_r, 6)
        yd[q, 0], yd[q, 1], yd[q, 2] = (cr * pr0 + sr * pr2) - (cl * pl0 + sl * pl2), pr1 - pl1, (-sr * pr0 + cr * pr2) - (-sl * pl0 + cl * pl2)
        gg[q], gy[q] = np.dot(gv[q], gv[q]), np.dot(gv[q], yd[q]); g_sum += gg[q]
    w_s = 0.0
    for _ in range(5):
        w_s = float(np.dot(wt, gy)) / (1e-6 + float(np.dot(wt, gg)))
        for q in range(nv): rn = math.sqrt((yd[q, 0] - w_s * gv[q, 0]) ** 2 + (yd[q, 1] - w_s * gv[q, 1]) ** 2 + (yd[q, 2] - w_s * gv[q, 2]) ** 2); res[q], wt[q] = rn, 1.0 / max(0.5, rn)
    return w_s, u_dot, abs(w_s) * math.sqrt(g_sum) / max(0.3, _pct(res, nv, 50.0))
@njit(nogil=True, cache=True)
def _dfs_tree_njit(k: int, chest_c: np.ndarray, top_hmd: np.ndarray, d_rl: np.ndarray, d_par: np.ndarray, d_sym: np.ndarray, d_kind: np.ndarray, grav_c: np.ndarray, arm_c: np.ndarray):
    best_sc, best_a, assign, used, st_bi, st_sc, n_top, d = 1e18, np.zeros(k, np.int32), np.full(k, -1, np.int32), np.zeros(k, np.bool_), np.zeros(k, np.int32), np.zeros(k), top_hmd.size, 0
    while d >= 0:
        if d == k:
            if st_sc[k - 1] < best_sc: best_sc = st_sc[k - 1]; best_a[:] = assign
            d -= 1; continue
        rl = d_rl[d]
        if assign[rl] >= 0: used[assign[rl]] = False; assign[rl] = -1
        cur_sc, pos, placed = (st_sc[d - 1] if d > 0 else 0.0), st_bi[d], False
        if d_kind[d] == 0:
            while pos < n_top:
                bi = top_hmd[pos]; pos += 1
                if not used[bi] and cur_sc + chest_c[bi] < best_sc: st_bi[d], used[bi], assign[rl], st_sc[d], placed = pos, True, bi, cur_sc + chest_c[bi], True; break
        else:
            par_bi, pos = assign[d_par[d]], max(pos, assign[d_sym[d]] if d_sym[d] >= 0 else 0)
            while pos < k:
                bi = pos; pos += 1
                if not used[bi]:
                    nxt = cur_sc + (grav_c[par_bi, bi] if d_kind[d] == 1 else arm_c[par_bi, bi])
                    if nxt < best_sc: st_bi[d], used[bi], assign[rl], st_sc[d], placed = pos, True, bi, nxt, True; break
        if placed:
            d += 1
            if d < k: st_bi[d] = 0
        else: st_bi[d] = 0; d -= 1
    return best_a
@njit(nogil=True, cache=True)
def _hmd_x_right_njit(ns: int, rh_s: np.ndarray) -> np.ndarray:
    xr = np.empty((ns, 3))
    for i in range(ns): hy = hmd_yaw_rad_from_mat3(rh_s[i], 0); xr[i, 0], xr[i, 1], xr[i, 2] = math.cos(hy), 0.0, -math.sin(hy)
    return xr


class BlindTrackerAutoId:
    """SO(3)- and world-yaw-invariant blind tracker auto-ID and swap verifier (6T/7T/9T)."""
    Companion: type[BlindTrackerAutoId]
    @staticmethod
    def roleToBoneTier(role: int) -> BoneTier:
        if 0 <= int(role) < NUM_IMUS: return _ROLE_TIERS[int(role)]
        raise ValueError(f"Invalid role index: {role}")
    @staticmethod
    def roleLabel(role: int) -> str: return _ROLE_LABELS[int(role)] if 0 <= int(role) < NUM_IMUS else f"ROLE_{int(role)}"
    @staticmethod
    def slotsForTopology(topology: Topology) -> np.ndarray: return {Topology.T6: _SLOTS_6T, Topology.T7: _SLOTS_7T, Topology.T9: _SLOTS_9T}[topology].copy()
    @staticmethod
    def _fail(topo: Topology, msg: str) -> AutoIdResult: return AutoIdResult(False, topo, np.empty(0, np.int32), [], False, False, 0.0, 0.0, 0.0, 0.0, 0.0, msg, [])
    @classmethod
    def _solve_blind(cls, use_q: bool, n: int, k: int, tSec: Any, ph: Any, hmdOri: Any, trOri: Any, aBlind: Any, freshBlind: Any, hasHandL: Any, handPosL: Any, hasHandR: Any, handPosR: Any, assignedRoles: Any, workspace: EvalWorkspace | None, pacer: Any, paceEpoch: int, paceEpochSource: Any) -> AutoIdResult:
        n_i, k_i, od, topo = int(n), int(k), (4 if use_q else 9), {6: Topology.T6, 7: Topology.T7, 9: Topology.T9}.get(int(k))
        if topo is None: return cls._fail(Topology.T7, f"Unsupported tracker count: {k_i}")
        t, p, ho, to, ab, fb = (np.asarray(x, d).ravel() for x, d in ((tSec, np.float64), (ph, np.float64), (hmdOri, np.float64), (trOri, np.float64), (aBlind, np.float64), (freshBlind, np.bool_)))
        if n_i < 25 or t.size < n_i or p.size < n_i * 3 or ho.size < n_i * od or to.size < n_i * k_i * od or ab.size < n_i * k_i * 3 or fb.size < n_i * k_i: return cls._fail(topo, f"Insufficient capture frames: {n_i}")
        ph_r, rh_r, hv = _extract_hmd(p[: n_i * 3].reshape((n_i, 3)), ho[: n_i * 4].reshape((n_i, 4)) if use_q else np.empty((1, 4)), np.empty((1, 9)) if use_q else ho[: n_i * 9].reshape((n_i, 9)), n_i, use_q)
        hl_m, hl_p = _opt_hand(hasHandL, handPosL, n_i); hr_m, hr_p = _opt_hand(hasHandR, handPosR, n_i)
        ar = np.asarray(assignedRoles, np.int32).ravel() if assignedRoles is not None else None
        ev = cls._solve_core(n_i, k_i, topo, t[:n_i], ph_r, rh_r, hv, to[: n_i * k_i * 4].reshape((n_i, k_i, 4)) if use_q else np.empty((1, 1, 4)), np.empty((1, 1, 9)) if use_q else to[: n_i * k_i * 9].reshape((n_i, k_i, 9)), ab[: n_i * k_i * 3].reshape((n_i, k_i, 3)), fb[: n_i * k_i].reshape((n_i, k_i)), _SLOTS_6T, np.empty(1, np.int32), 0 if use_q else 1, hl_m, hl_p, hr_m, hr_p, ar, workspace, pacer, paceEpoch, paceEpochSource)
        return ev.autoId if ev is not None else cls._fail(topo, "Solve aborted")
    @classmethod
    def solveFromCapture(cls, n: int, k: int, tSec: np.ndarray, ph: np.ndarray, hmdRot: np.ndarray, qBlind: np.ndarray, aBlind: np.ndarray, freshBlind: np.ndarray, hasHandL: np.ndarray | None = None, handPosL: np.ndarray | None = None, hasHandR: np.ndarray | None = None, handPosR: np.ndarray | None = None, yFloorM: float = 0.0, assignedRoles: np.ndarray | Sequence[int] | None = None, workspace: EvalWorkspace | None = None, pacer: Any = None, paceEpoch: int = 0, paceEpochSource: Any = None) -> AutoIdResult:
        return cls._solve_blind(True, n, k, tSec, ph, hmdRot, qBlind, aBlind, freshBlind, hasHandL, handPosL, hasHandR, handPosR, assignedRoles, workspace, pacer, paceEpoch, paceEpochSource)
    @classmethod
    def solveFromCaptureRotMats(cls, n: int, k: int, tSec: np.ndarray, ph: np.ndarray, rh: np.ndarray, rBlind: np.ndarray, aBlind: np.ndarray, freshBlind: np.ndarray, hasHandL: np.ndarray | None = None, handPosL: np.ndarray | None = None, hasHandR: np.ndarray | None = None, handPosR: np.ndarray | None = None, yFloorM: float = 0.0, assignedRoles: np.ndarray | Sequence[int] | None = None, workspace: EvalWorkspace | None = None, pacer: Any = None, paceEpoch: int = 0, paceEpochSource: Any = None) -> AutoIdResult:
        return cls._solve_blind(False, n, k, tSec, ph, rh, rBlind, aBlind, freshBlind, hasHandL, handPosL, hasHandR, handPosR, assignedRoles, workspace, pacer, paceEpoch, paceEpochSource)
    @classmethod
    def checkAssignedSwapsFromSoa(cls, n: int, tSec: np.ndarray, ph: np.ndarray, hmdRot: np.ndarray, connMask: np.ndarray, freshMask: np.ndarray, qRaw: np.ndarray, aRaw: np.ndarray, hasHandL: np.ndarray | None = None, handPosL: np.ndarray | None = None, hasHandR: np.ndarray | None = None, handPosR: np.ndarray | None = None, yFloorM: float = 0.0) -> list[SwapCandidate]:
        ev = cls.checkAssignedSwapsFromSoaDetailed(n, tSec, ph, hmdRot, connMask, freshMask, qRaw, aRaw, hasHandL, handPosL, hasHandR, handPosR, yFloorM)
        return ev.autoId.swapCandidates if ev is not None else []
    @classmethod
    def checkAssignedSwapsFromSoaDetailed(cls, n: int, tSec: np.ndarray, ph: np.ndarray, hmdRot: np.ndarray, connMask: np.ndarray, freshMask: np.ndarray, qRaw: np.ndarray, aRaw: np.ndarray, hasHandL: np.ndarray | None = None, handPosL: np.ndarray | None = None, hasHandR: np.ndarray | None = None, handPosR: np.ndarray | None = None, yFloorM: float = 0.0, workspace: EvalWorkspace | None = None, pacer: Any = None, paceEpoch: int = 0, paceEpochSource: Any = None) -> SwapEvalResult | None:
        n_i = int(n)
        t, p, hq, cm, fm, qr, ar = (np.asarray(x, d).ravel() for x, d in ((tSec, np.float64), (ph, np.float64), (hmdRot, np.float64), (connMask, np.int32), (freshMask, np.int32), (qRaw, np.float64), (aRaw, np.float64)))
        if n_i < 25 or t.size < n_i or p.size < n_i * 3 or hq.size < n_i * 4 or cm.size < n_i or fm.size < n_i or qr.size < n_i * 36 or ar.size < n_i * 27: return None
        active = cm[:n_i] & fm[:n_i]
        pres = np.count_nonzero((active[:, None] & (1 << np.arange(NUM_IMUS, dtype=np.int32))[None, :]) != 0, axis=0) >= min(25, max(1, n_i // 20))
        if not (pres[SLOT_HIP] and pres[SLOT_CHEST] and pres[SLOT_L_TH] and pres[SLOT_R_TH] and pres[SLOT_L_SH] and pres[SLOT_R_SH]): return None
        slots = _SLOTS_9T if (pres[SLOT_WAIST] and pres[SLOT_L_UA] and pres[SLOT_R_UA]) else (_SLOTS_7T if pres[SLOT_WAIST] else _SLOTS_6T)
        ph_r, rh_r, hv = _extract_hmd(p[: n_i * 3].reshape((n_i, 3)), hq[: n_i * 4].reshape((n_i, 4)), np.empty((1, 9)), n_i, True)
        hl_m, hl_p = _opt_hand(hasHandL, handPosL, n_i); hr_m, hr_p = _opt_hand(hasHandR, handPosR, n_i)
        return cls._solve_core(n_i, int(slots.size), {6: Topology.T6, 7: Topology.T7, 9: Topology.T9}[int(slots.size)], t[:n_i], ph_r, rh_r, hv, qr[: n_i * 36].reshape((n_i, NUM_IMUS, 4)), np.empty((1, 1, 9)), ar[: n_i * 27].reshape((n_i, NUM_IMUS, 3)), np.empty((1, 1), np.bool_), slots, active, 2, hl_m, hl_p, hr_m, hr_p, slots, workspace, pacer, paceEpoch, paceEpochSource)
    evaluateLiveSwaps = evaluate_live_swaps = checkAssignedSwapsFromSoaDetailed
    @classmethod
    def _solve_core(cls, n: int, k: int, topo: Topology, t: np.ndarray, ph_r: np.ndarray, rh_r: np.ndarray, hv: np.ndarray, q_in: np.ndarray, r_in: np.ndarray, a_in: np.ndarray, fr_in: np.ndarray, slots_in: np.ndarray, active_m: np.ndarray, mode: int, hl_m: np.ndarray | None, hl_p: np.ndarray | None, hr_m: np.ndarray | None, hr_p: np.ndarray | None, assigned: np.ndarray | None, ws: EvalWorkspace | None, pacer: Any, epoch: int, src: Any) -> SwapEvalResult | None:
        if ws is not None: ws.ensureFull(n)
        if _pace_abort(pacer, epoch, src): return None
        ns, idx, dt_s, use_hmd, ah_s, kh_s, ph_s, rh_s, vh_s, pnk_s = _prepare_hmd_njit(n, t, ph_r, rh_r, hv)
        if ns < MIN_FIT_SAMPLES: return SwapEvalResult(cls._fail(topo, f"Too few interior samples: {ns}"), 0.0, 0.0)
        if _pace_abort(pacer, epoch, src): return None
        a_s, r_s, k_s, v_s = _extract_trackers_njit(n, k, ns, idx, t, use_hmd, vh_s, q_in, r_in, a_in, fr_in, slots_in, active_m, mode)
        phy, rhy = ph_s[:, 1], rh_s[:, 4]; m_up = vh_s & (rhy >= HMD_UPRIGHT_Y_MIN)
        phy_sel = phy[m_up] if int(np.count_nonzero(m_up)) >= 10 else (phy[vh_s] if int(np.count_nonzero(vh_s)) > 0 else phy)
        hy_thr = _pct(phy_sel, int(phy_sel.size), 85.0) - 0.12
        up_m = vh_s & (phy >= hy_thr) & (rhy >= HMD_UPRIGHT_Y_MIN)
        if int(np.count_nonzero(up_m)) < 10: up_m = (vh_s & (phy >= hy_thr)) if use_hmd else (phy >= hy_thr)
        n_up = int(np.count_nonzero(up_m)); g_mean = np.mean(r_s[:, up_m, 3:6], axis=1) if n_up >= 10 else np.zeros((k, 3))
        pf, cost_m, nr_m, udotg = np.zeros((k, k, 10)), np.full((k, k), 99.0), np.full((k, k), 9.9), np.zeros((k, k)); pf[:, :, 1], pf[:, :, 2] = 99.0, 9.9
        for i in range(k):
            for j in range(i + 1, k):
                if _pace_abort(pacer, epoch, src): return None
                f = _fit_coupling_njit(ns, a_s[i], k_s[i], v_s[i], a_s[j], k_s[j], v_s[j], 0.02, 0.45, 0.45, 0.20, 0.20, False)
                pf[i, j], pf[j, i, :3], pf[j, i, 3:6], pf[j, i, 6:9], pf[j, i, 9] = f, f[:3], f[6:9], f[3:6], -f[9]
                if f[0] > 0.5:
                    us = math.sqrt(float(np.dot(f[3:6], f[3:6]))) + math.sqrt(float(np.dot(f[6:9], f[6:9])))
                    cost_m[i, j] = cost_m[j, i] = f[1] + 0.6 * f[2] + 0.35 * max(0.0, us - 0.35); nr_m[i, j] = nr_m[j, i] = f[2]
                    if n_up >= 10: udotg[i, j], udotg[j, i] = float(np.dot(f[3:6], g_mean[i])), float(np.dot(f[6:9], g_mean[j]))
        hf, hmd_c = np.zeros((k, 10)), np.full(k, 99.0)
        for i in range(k):
            if _pace_abort(pacer, epoch, src): return None
            hf[i] = _fit_coupling_njit(ns, ah_s, kh_s, vh_s, a_s[i], k_s[i], v_s[i], 0.03, 0.35, 0.35, 0.25, 0.25, True)
            if hf[i, 0] > 0.5: hmd_c[i] = hf[i, 1] + 0.6 * hf[i, 2] + (1.0 if hf[i, 4] > 0.02 else 0.0)
        ch_pre, has_arms = int(np.argmin(hmd_c)), (topo is Topology.T9)
        psi_ch_pre, lh_std, rh_std, has_lh, has_rh = float(hf[ch_pre, 9]), np.full(k, 99.0), np.full(k, 99.0), False, False
        for hm, hp, dst, is_l in ((hl_m, hl_p, lh_std, True), (hr_m, hr_p, rh_std, False)):
            if has_arms and hm is not None and hp is not None:
                hp_s = hp[idx]; ok_h = vh_s & hm[idx] & np.all(np.isfinite(hp_s), axis=1) & (np.sum(hp_s * hp_s, axis=1) > 1e-8)
                if int(np.count_nonzero(ok_h)) >= MIN_HAND_FIT_SAMPLES:
                    for i in range(k):
                        if _pace_abort(pacer, epoch, src): return None
                        ok_f, dst[i], exc_cm = _fit_hand_sphere_njit(ns, pnk_s, r_s[ch_pre], r_s[i], hp_s, ok_h & v_s[i], psi_ch_pre, dt_s)
                        if ok_f and exc_cm >= 6.0: has_lh, has_rh = (True, has_rh) if is_l else (has_lh, True)
        slots, r2l = cls.slotsForTopology(topo), np.full(NUM_IMUS, -1, np.int32); r2l[slots] = np.arange(k, dtype=np.int32)
        chL, hpL, waL, lthL, rthL, lshL, rshL, luaL, ruaL = (int(r2l[s]) for s in (SLOT_CHEST, SLOT_HIP, SLOT_WAIST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_UA, SLOT_R_UA))
        s_hmd, has_he = np.argsort(hmd_c, kind="mergesort").astype(np.int32), (has_lh or has_rh)
        h_pen = 0.12 * np.minimum(30.0, np.minimum(lh_std if has_lh else 99.0, rh_std if has_rh else 99.0)) if has_he else np.zeros(k)
        grav_c, arm_c = cost_m + 0.35 * (udotg > 0.02) + 0.35 * (udotg.T < -0.02), cost_m + h_pen[None, :]
        ord_r = [int(r) for r in _DFS_ORDER if r2l[int(r)] >= 0]
        pmap = {SLOT_WAIST: chL, SLOT_HIP: waL if waL >= 0 else chL, SLOT_L_TH: hpL, SLOT_R_TH: hpL, SLOT_L_SH: lthL, SLOT_R_SH: rthL, SLOT_L_UA: chL, SLOT_R_UA: chL}
        best_a = _dfs_tree_njit(k, hmd_c * 1.4, s_hmd[: min(4, k)], np.array([int(r2l[r]) for r in ord_r], np.int32), np.array([pmap.get(r, -1) for r in ord_r], np.int32), np.array([{SLOT_R_TH: lthL, SLOT_R_UA: luaL}.get(r, -1) for r in ord_r], np.int32), np.array([0 if r == SLOT_CHEST else (2 if r in (SLOT_L_UA, SLOT_R_UA) else 1) for r in ord_r], np.int32), grav_c, arm_c)
        xr_hmd, b_hip, b_ch = _hmd_x_right_njit(ns, rh_s), int(best_a[hpL]), int(best_a[chL])
        psi_ch = float(hf[b_ch, 9]); psi_hip = psi_ch + float(pf[b_ch, int(best_a[waL]), 9] + pf[int(best_a[waL]), b_hip, 9]) if waL >= 0 else (psi_ch + float(pf[b_ch, b_hip, 9]))
        _tlock = lambda bp, bl, br, psi: _eval_turning_lock_njit(ns, r_s[bp], k_s[bp], v_s[bp], a_s[bl], k_s[bl], v_s[bl], a_s[br], k_s[br], v_s[br], vh_s, ph_s, rh_s, hy_thr, xr_hmd, psi, pf[bp, bl], pf[bp, br])
        b_tha, b_thb, b_sha, b_shb = int(best_a[lthL]), int(best_a[rthL]), int(best_a[lshL]), int(best_a[rshL])
        w_leg, u_leg, snr_lr = _tlock(b_hip, b_tha, b_thb, psi_hip); w_sig_cm = w_leg * 100.0
        if (w_leg if abs(w_leg) > 1e-3 else u_leg) < 0.0: best_a[lthL], best_a[rthL], best_a[lshL], best_a[rshL], w_sig_cm = b_thb, b_tha, b_shb, b_sha, -w_sig_cm
        w_ua_cm, snr_ua, arm_conf = 0.0, 0.0, False
        if has_arms:
            b_ua, b_ub = int(best_a[luaL]), int(best_a[ruaL])
            w_ua, u_ua, snr_ua = _tlock(b_ch, b_ua, b_ub, psi_ch); w_ua_cm = (w_ua if abs(w_ua) > 1e-3 else u_ua) * 100.0
            hm_ab = (float(lh_std[b_ub] - lh_std[b_ua]) if has_lh else 0.0) + (float(rh_std[b_ua] - rh_std[b_ub]) if has_rh else 0.0)
            m_std = min(min(float(lh_std[b_ua]), float(lh_std[b_ub])) if has_lh else 99.0, min(float(rh_std[b_ua]), float(rh_std[b_ub])) if has_rh else 99.0)
            st_t, st_h = (snr_ua >= SWAP_SNR_UA_MIN and abs(w_ua_cm) >= SWAP_W_UA_MIN_CM), (has_he and m_std < 6.0 and abs(hm_ab) > 0.5); arm_conf = st_t or st_h
            if (w_ua_cm < 0.0) if st_t else ((hm_ab < 0.0) if st_h else (w_ua_cm < 0.0)): best_a[luaL], best_a[ruaL], w_ua_cm = b_ub, b_ua, -w_ua_cm
        edges = ([(chL, waL, True), (waL, hpL, True)] if waL >= 0 else [(chL, hpL, True)]) + [(hpL, lthL, True), (hpL, rthL, True), (lthL, lshL, True), (rthL, rshL, True)] + ([(chL, luaL, False), (chL, ruaL, False)] if has_arms else [])
        def _tsc(arr: np.ndarray) -> float:
            sc = -1.5 * min(12.0, float(hmd_c[int(arr[chL])]))
            for eu, ev, gr in edges:
                bu, bv = int(arr[eu]), int(arr[ev]); sc -= 2.5 * math.log1p(min(12.0, float(cost_m[bu, bv])))
                if gr and float(udotg[bu, bv]) > 0.02: sc -= 0.50
            if has_arms and has_lh: sc -= 0.30 * min(30.0, float(lh_std[int(arr[luaL])]))
            if has_arms and has_rh: sc -= 0.30 * min(30.0, float(rh_std[int(arr[ruaL])]))
            return sc
        _gv = lambda arr: sum((1 if float(udotg[int(arr[eu]), int(arr[ev])]) > 0.02 else 0) + (1 if float(udotg[int(arr[ev]), int(arr[eu])]) < -0.02 else 0) for eu, ev, gr in edges if gr)
        def _nrd(ac: np.ndarray, aa: np.ndarray, rla: int, rlb: int) -> float:
            md = (min(4.0, float(hf[int(ac[chL]), 2])) if hf[int(ac[chL]), 0] > 0.5 else 4.0) - (min(4.0, float(hf[int(aa[chL]), 2])) if hf[int(aa[chL]), 0] > 0.5 else 4.0) if chL in (rla, rlb) else -99.0
            for eu, ev, _ in edges:
                if eu in (rla, rlb) or ev in (rla, rlb): md = max(md, min(4.0, float(nr_m[int(ac[eu]), int(ac[ev])])) - min(4.0, float(nr_m[int(aa[eu]), int(aa[ev])])))
            return md if md > -90.0 else 0.0
        best_tsc, pred = _tsc(best_a), np.zeros(k, np.int32); pred[best_a] = slots
        cands, best_gap, best_drop, ass_sc, r_snr_lr, r_w_cm, r_snr_ua, r_w_ua = [], 0.0, 0.0, math.nan, snr_lr, w_sig_cm, snr_ua, w_ua_cm
        if assigned is not None and len(assigned) == k:
            inv_a, ok_a = np.full(k, -1, np.int32), True
            for bi in range(k):
                rl = int(r2l[int(assigned[bi])]) if 0 <= int(assigned[bi]) < NUM_IMUS else -1
                if rl < 0 or inv_a[rl] >= 0: ok_a = False; break
                inv_a[rl] = bi
            if ok_a:
                ass_sc, gv_a = _tsc(inv_a), _gv(inv_a)
                wl_a, _, r_snr_lr = _tlock(b_hip, int(inv_a[lthL]), int(inv_a[rthL]), psi_hip); r_w_cm, ah_m, am_std = wl_a * 100.0, 0.0, 99.0
                if has_arms:
                    la_b, ra_b = int(inv_a[luaL]), int(inv_a[ruaL])
                    wua_a, uua_a, r_snr_ua = _tlock(b_ch, la_b, ra_b, psi_ch); r_w_ua = (wua_a if abs(wua_a) > 1e-3 else uua_a) * 100.0
                    if has_lh: ah_m += float(lh_std[ra_b] - lh_std[la_b]); am_std = min(am_std, float(lh_std[la_b]), float(lh_std[ra_b]))
                    if has_rh: ah_m += float(rh_std[la_b] - rh_std[ra_b]); am_std = min(am_std, float(rh_std[la_b]), float(rh_std[ra_b]))
                same_th = {int(inv_a[lthL]), int(inv_a[rthL])} == {int(best_a[lthL]), int(best_a[rthL])}
                same_sh = {int(inv_a[lshL]), int(inv_a[rshL])} == {int(best_a[lshL]), int(best_a[rshL])}
                same_arm = has_arms and ({int(inv_a[luaL]), int(inv_a[ruaL])} == {int(best_a[luaL]), int(best_a[ruaL])})
                # Decompose DFS permutation (inv_a -> best_a) into disjoint cycles so cross-body
                # 2-cycles (e.g. CHEST<->L_SH) are tested directly while >=3-cycles never emit bogus pairs.
                best_rl_for_b = np.full(k, -1, np.int32)
                for rl in range(k):
                    best_rl_for_b[int(best_a[rl])] = rl
                perm_rl = np.array([int(best_rl_for_b[int(inv_a[rl])]) for rl in range(k)], np.int32)
                in_multi_cycle = np.zeros(k, np.bool_)
                visited = np.zeros(k, np.bool_)
                pairs: list[tuple[int, int]] = []
                seen_pairs: set[tuple[int, int]] = set()
                def _add_pair(r0: int, r1: int) -> None:
                    p = (r0, r1) if r0 < r1 else (r1, r0)
                    if p[0] != p[1] and p not in seen_pairs:
                        seen_pairs.add(p)
                        pairs.append(p)
                for rl in range(k):
                    if visited[rl]:
                        continue
                    cyc: list[int] = []
                    cur = rl
                    while cur >= 0 and not visited[cur]:
                        visited[cur] = True
                        cyc.append(cur)
                        cur = int(perm_rl[cur])
                    if len(cyc) == 2:
                        _add_pair(int(slots[cyc[0]]), int(slots[cyc[1]]))
                    elif len(cyc) >= 3:
                        for node in cyc:
                            in_multi_cycle[node] = True
                # Always evaluate symmetry-invariant L/R pairs (thighs before shins) when legs/arms are not in a >=3-cycle.
                if same_th and same_sh and not (in_multi_cycle[lthL] or in_multi_cycle[rthL] or in_multi_cycle[lshL] or in_multi_cycle[rshL]):
                    _add_pair(SLOT_L_TH, SLOT_R_TH)
                    _add_pair(SLOT_L_SH, SLOT_R_SH)
                if same_arm and not (in_multi_cycle[luaL] or in_multi_cycle[ruaL]):
                    _add_pair(SLOT_L_UA, SLOT_R_UA)
                if waL >= 0 and not (in_multi_cycle[hpL] or in_multi_cycle[waL]) and {int(inv_a[hpL]), int(inv_a[waL])} == {int(best_a[hpL]), int(best_a[waL])}:
                    _add_pair(SLOT_HIP, SLOT_WAIST)
                # Ensure (L_TH, R_TH) precedes (L_SH, R_SH) when both are checked so paired full-leg logic stays ordered.
                if (SLOT_L_TH, SLOT_R_TH) in seen_pairs and (SLOT_L_SH, SLOT_R_SH) in seen_pairs:
                    i_th, i_sh = pairs.index((SLOT_L_TH, SLOT_R_TH)), pairs.index((SLOT_L_SH, SLOT_R_SH))
                    if i_th > i_sh:
                        pairs[i_sh], pairs[i_th] = pairs[i_th], pairs[i_sh]
                cw = inv_a.copy()
                knee_cross_ambig = False
                if same_th and same_sh and not (in_multi_cycle[lthL] or in_multi_cycle[rthL] or in_multi_cycle[lshL] or in_multi_cycle[rshL]):
                    cw[:] = inv_a; cw[lthL], cw[rthL] = inv_a[rthL], inv_a[lthL]
                    gap_th_pre = _tsc(cw) - ass_sc
                    cw[:] = inv_a; cw[lshL], cw[rshL] = inv_a[rshL], inv_a[lshL]
                    gap_sh_pre = _tsc(cw) - ass_sc
                    knee_cross_ambig = (
                        gap_th_pre >= SWAP_TREE_GAP_MIN
                        and gap_sh_pre >= SWAP_TREE_GAP_MIN
                        and abs(gap_th_pre - gap_sh_pre) < 0.15
                    )
                lth_trig = False
                th_swapped = r_snr_lr >= SNR_LR_CONFIDENT and r_w_cm < -SWAP_W_SIGNED_MIN_CM
                th_ok = r_snr_lr >= SNR_LR_CONFIDENT and r_w_cm > SWAP_W_SIGNED_MIN_CM
                sh_ok = r_snr_ua >= 12.0 and r_w_ua > SWAP_W_UA_MIN_CM
                sh_match = int(inv_a[lshL]) == int(best_a[lshL]) and int(inv_a[rshL]) == int(best_a[rshL])
                for r0, r1 in pairs:
                    ra, rb = (r0, r1) if r0 < r1 else (r1, r0); rla, rlb = int(r2l[ra]), int(r2l[rb])
                    if rla < 0 or rlb < 0: continue
                    cw[:] = inv_a; cw[rla], cw[rlb] = inv_a[rlb], inv_a[rla]
                    gap, drop, lbl = _tsc(cw) - ass_sc, _nrd(inv_a, cw, rla, rlb), f"{cls.roleLabel(ra)}<->{cls.roleLabel(rb)}"
                    suppressed_ambig = False
                    if ra == SLOT_L_TH and rb == SLOT_R_TH:
                        lr_lk = same_th and th_swapped and gap >= SWAP_TURN_TREE_GAP_FLOOR
                        if knee_cross_ambig:
                            if lr_lk:
                                lth_trig = True; cands.append(SwapCandidate(ra, rb, lbl, gap, f"Turning L/R lock (snrLr={r_snr_lr:.1f}, wSigned={r_w_cm:.1f} cm, treeGap={gap:.2f})"))
                            else:
                                suppressed_ambig = True
                        elif lr_lk or (gap >= SWAP_TREE_GAP_MIN and drop >= SWAP_NORM_RES_DROP_MIN and not (th_ok and not sh_match)):
                            lth_trig = True; cands.append(SwapCandidate(ra, rb, lbl, gap, f"Turning L/R lock (snrLr={r_snr_lr:.1f}, wSigned={r_w_cm:.1f} cm, treeGap={gap:.2f})" if lr_lk else f"Kinematic tree gap={gap:.2f}, normResDrop={drop:.2f}"))
                    elif ra == SLOT_L_SH and rb == SLOT_R_SH:
                        pfl = lth_trig and int(inv_a[lshL]) == int(best_a[rshL]) and int(inv_a[rshL]) == int(best_a[lshL])
                        if knee_cross_ambig:
                            if th_ok and gap >= SWAP_TREE_GAP_MIN and drop >= SWAP_NORM_RES_DROP_MIN:
                                cands.append(SwapCandidate(ra, rb, lbl, gap, f"Turning-verified shin swap (snrLr={r_snr_lr:.1f}, wSigned={r_w_cm:.1f} cm, treeGap={gap:.2f})"))
                            else:
                                suppressed_ambig = True
                        elif pfl or (gap >= SWAP_TREE_GAP_MIN and drop >= SWAP_NORM_RES_DROP_MIN and not (lth_trig and sh_match)):
                            cands.append(SwapCandidate(ra, rb, lbl, gap, f"Paired full-leg L/R swap with thighs (snrLr={r_snr_lr:.1f})" if pfl else f"Kinematic tree gap={gap:.2f}, normResDrop={drop:.2f}"))
                    elif ra == SLOT_L_UA and rb == SLOT_R_UA:
                        s_lk = same_arm and r_snr_ua >= SWAP_SNR_UA_MIN and r_w_ua < -SWAP_W_UA_MIN_CM and gap >= SWAP_TURN_TREE_GAP_FLOOR
                        if s_lk or (same_arm and (not sh_ok) and has_he and am_std < 6.0 and ah_m < -0.5 and gap >= 0.35 and drop >= SWAP_ARM_HAND_NORM_DROP_MIN):
                            cands.append(SwapCandidate(ra, rb, lbl, gap, f"Shoulder turning lock (snrUa={r_snr_ua:.1f}, wUa={r_w_ua:.1f} cm, treeGap={gap:.2f})" if s_lk else f"Active hand-sphere L/R mismatch (minStd={am_std:.2f} cm, treeGap={gap:.2f})"))
                    elif ra == SLOT_HIP and rb == SLOT_WAIST:
                        gi = _gv(cw) < gv_a
                        if (gap >= SWAP_TREE_GAP_MIN and drop >= SWAP_NORM_RES_DROP_MIN) or (gap >= SWAP_HIP_WAIST_GAP_MIN and gi):
                            cands.append(SwapCandidate(ra, rb, lbl, gap, f"Kinematic tree gap={gap:.2f}, normResDrop={drop:.2f}, gravImproved={'true' if gi else 'false'}"))
                    elif (gap >= SWAP_TREE_GAP_MIN and drop >= SWAP_NORM_RES_DROP_MIN) or (gap >= SWAP_STRONG_TREE_GAP_MIN and (drop >= SWAP_STRONG_NORM_RES_DROP_MIN or _gv(cw) < gv_a)):
                        cands.append(SwapCandidate(ra, rb, lbl, gap, f"Kinematic tree gap={gap:.2f}, normResDrop={drop:.2f}"))
                    if (not suppressed_ambig) and gap > best_gap:
                        best_gap, best_drop = gap, drop
                if len(cands) > 1: cands.sort(key=lambda c: c.gapScore, reverse=True)
        lr_conf = r_snr_lr >= SNR_LR_CONFIDENT
        return SwapEvalResult(AutoIdResult(True, topo, pred, [cls.roleToBoneTier(int(pred[bi])) for bi in range(k)], lr_conf, arm_conf, r_snr_lr, r_w_cm, r_snr_ua, r_w_ua, best_tsc, PROMPT_LOW_TURN if not lr_conf else None, cands), best_gap, best_drop, ass_sc)

BlindTrackerAutoId.Companion = BlindTrackerAutoId
__all__ = ["AutoIdResult", "BlindTrackerAutoId", "BoneTier", "EDGE_TRIM_S", "EvalWorkspace", "GAP_RESET_S", "HMD_UPRIGHT_Y_MIN", "MAX_HAND_FIT_SAMPLES", "MAX_PAIR_FIT_SAMPLES", "MAX_SUBSAMPLED_FRAMES", "MIN_FIT_SAMPLES", "MIN_HAND_FIT_SAMPLES", "N_YAW_GRID", "PROMPT_LOW_TURN", "SNR_LR_CONFIDENT", "SVF_FC_HZ", "SWAP_ARM_HAND_NORM_DROP_MIN", "SWAP_HIP_WAIST_GAP_MIN", "SWAP_NORM_RES_DROP_MIN", "SWAP_SNR_UA_MIN", "SWAP_STRONG_NORM_RES_DROP_MIN", "SWAP_STRONG_TREE_GAP_MIN", "SWAP_TREE_GAP_MIN", "SWAP_TURN_TREE_GAP_FLOOR", "SWAP_W_SIGNED_MIN_CM", "SWAP_W_UA_MIN_CM", "SwapAlert", "SwapCandidate", "SwapEvalResult", "TARGET_SAMPLE_DT_S", "Topology", "defaultApplySwapsForCandidates", "hasLrMirrorSwap", "isLeftSlot", "isRightSlot"]
for _n in __all__:
    if _n != "BlindTrackerAutoId": setattr(BlindTrackerAutoId, _n, globals()[_n])
