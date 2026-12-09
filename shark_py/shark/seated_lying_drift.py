"""Coupled Seated & Lying 3D PCB Yaw-Drift Pre-Compensation (0b6adc1a4 parity)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import MutableSequence, NamedTuple, Sequence

import numpy as np
from numba import njit

from shark_py.shark.ik_math import (
    RAD_TO_DEG,
    cyclic_jacobi_symmetric,
    solve_spd_cholesky,
    vertical_yaw_rad_from_mat3,
)
from shark_py.slimevr.math_quat import qto_mat3_s, wrap_deg

NUM_IMUS = 9
RLS_DIM = 5
BLK_SAMPLES = 125
HIP_WALK_WIN_CAP = 25
STFT_WIN_CAP = 1500
STFT_MIN_SAMPLES = 500
STFT_NFFT = 2048
SAMPLE_HZ = 25.0
BIN_TRIGGER_S = 0.039
MAX_STEP_DT_S = 0.25
LAM_C0 = 1e-4
TAU_FORGET_S = 3600.0
PHI_SVF_SPAN_MAX_MIN = 6.0
SVF_RW_VAR_DEG2_PER_MIN = 2.25
SVF_HUBER_DELTA_DEG = 6.0
YAW_RESET_A_OBS_TRACE_CAP = 15.0
STFT_DC_MAX_HZ = 0.03
STFT_POST_MIN_HZ = 0.05
STFT_POST_MAX_HZ = 0.30

# sf (9, 16) float64 column indices
SD_SF_PHI_WALK = 0
SD_SF_LAST_SVF_DEG = 1
SD_SF_LAST_SVF_TIME = 2
SD_SF_EST_DRIFT_DPM = 3
SD_SF_APPLIED_DEG = 4
SD_SF_THETA_PRED_DEG = 5
SD_SF_LAST_BLK5_TIME = 6
SD_SF_HIGH_MOT_S = 7
SD_SF_DT_PREV_R = 8
SD_SF_BLK_DT_SUM = 9
SD_SF_BLK_WY_SUM = 10
SD_SF_BLK_VDT_SUM = 11
SD_SF_BLK_WXZ_SQ = 12
SD_SF_BLK_ACC_SQ = 13
SD_SF_PUBLISHED_EST_DPM = 14
SD_SF_PUBLISHED_APPLIED_DEG = 15

# si (9, 15) int64 column indices
SD_SI_ANY_OBS = 0
SD_SI_HAS_SVF = 1
SD_SI_LEARNED_AXES = 2
SD_SI_BLK5_ADMIT = 3
SD_SI_STFT_VETO = 4
SD_SI_SVF_ANCHOR = 5
SD_SI_PREV_ACTIVE = 6
SD_SI_FRESH_TICK = 7
SD_SI_HAS_GPCB = 8
SD_SI_HAS_PREV_R = 9
SD_SI_BLK_IDX = 10
SD_SI_BLK_EXP = 11
SD_SI_BLK_FRESH = 12
SD_SI_STFT_WRITE = 13
SD_SI_STFT_COUNT = 14

# gf (6,) float64 indices
SD_GF_TOTAL_TIME = 0
SD_GF_BIN_ACCUM_DT = 1
SD_GF_HIP_WALK_SUM = 2
SD_GF_FENCE_EX0 = 3
SD_GF_FENCE_EX1 = 4
SD_GF_FENCE_EX2 = 5

# gi (9,) int64 indices
SD_GI_HIP5_WRITE = 0
SD_GI_HIP5_COUNT = 1
SD_GI_HIPW_IDX = 2
SD_GI_HIPW_COUNT = 3
SD_GI_HIPW_ACTIVE = 4
SD_GI_FENCE_ARMED = 5
SD_GI_FENCE_LOCKED = 6
SD_GI_SEATED_ACTIVE = 7
SD_GI_OPT_MASK = 8

# u8 (9,) uint8 flag indices
SD_U8_ENABLED = 0
SD_U8_FENCE_EN = 1
SD_U8_PAUSED_TRACKING = 2
SD_U8_PAUSED_CALIB = 3
SD_U8_STAGGER = 4
SD_U8_LAST_ENABLED = 5
SD_U8_PUBLISHED_ENABLED = 6
SD_U8_PUBLISHED_ACTIVE = 7
SD_U8_PUBLISHED_COUNT = 8

_A_PRIOR = np.zeros(25, dtype=np.float64)
_A_PRIOR[0] = _A_PRIOR[6] = _A_PRIOR[12] = 1.0 / 6.25
_A_PRIOR[18] = 1.0 / 36.0
_A_PRIOR[24] = LAM_C0

_HANN_1500 = 0.5 * (
    1.0 - np.cos((2.0 * math.pi / (STFT_WIN_CAP - 1)) * np.arange(STFT_WIN_CAP, dtype=np.float64))
)
_HANN_1500_WSQ = float(np.dot(_HANN_1500, _HANN_1500))


class SeatedDriftState(NamedTuple):
    rls: np.ndarray        # (9, 4, 25) float64  [A, L, A_obs, A_inv]
    cx: np.ndarray         # (9, 2, 5) float64   [c_vec, x_cur]
    cov: np.ndarray        # (9, 9) float64      frequentist covBNoise per slot
    sf: np.ndarray         # (9, 16) float64     per-slot floats
    si: np.ndarray         # (9, 15) int64       per-slot ints
    sv: np.ndarray         # (9, 18) float64     [phi_pcb(3), gpcb(3), blk_gsum(3), prev_r(9)]
    gf: np.ndarray         # (6,) float64        global floats
    gi: np.ndarray         # (9,) int64          global ints (incl. opt_mask at 8)
    hip: np.ndarray        # (150,) float64      hip5s(125) + hipWalk(25)
    hip_fr: np.ndarray     # (125,) bool_        hip5s fresh flags
    blk_g: np.ndarray      # (9, 125, 3) float64 block gravity vectors
    stft: np.ndarray       # (9, 1500) float64   per-slot STFT wy_dpm circular buffer
    fft_re: np.ndarray     # (2048,) float64     FFT real scratch
    fft_im: np.ndarray     # (2048,) float64     FFT imag scratch
    cos_tbl: np.ndarray    # (1024,) float64     cos(2*pi*k/2048)
    sin_tbl: np.ndarray    # (1024,) float64     -sin(2*pi*k/2048)
    bit_rev: np.ndarray    # (2048,) int32       11-bit reversal permutation
    hann: np.ndarray       # (1500,) float64     1500-pt Hann window
    stft_seg: np.ndarray   # (1500,) float64     STFT unwrapped segment scratch
    stft_win: np.ndarray   # (1500,) float64     STFT dynamic Hann scratch
    a_prior: np.ndarray    # (25,) float64       RLS prior normal matrix
    rc_scr: np.ndarray     # (9,) float64        3x3 rotation matrix scratch
    u8: np.ndarray         # (9,) uint8          boolean/config flags


def make_seated_drift_state(stagger_blocks: bool = False) -> SeatedDriftState:
    stagger = bool(stagger_blocks)
    a_prior = np.ascontiguousarray(_A_PRIOR.copy(), dtype=np.float64)
    rls = np.zeros((NUM_IMUS, 4, 25), dtype=np.float64)
    rls[:, 0, :] = a_prior
    cx = np.zeros((NUM_IMUS, 2, 5), dtype=np.float64)
    cov = np.zeros((NUM_IMUS, 9), dtype=np.float64)
    sf = np.zeros((NUM_IMUS, 16), dtype=np.float64)
    sf[:, SD_SF_LAST_SVF_TIME] = -math.inf
    sf[:, SD_SF_LAST_BLK5_TIME] = -math.inf
    si = np.zeros((NUM_IMUS, 15), dtype=np.int64)
    for k in range(NUM_IMUS):
        s0 = (k * 14) % BLK_SAMPLES if stagger else 0
        si[k, SD_SI_BLK_IDX] = s0
        si[k, SD_SI_BLK_EXP] = BLK_SAMPLES - s0
    sv = np.zeros((NUM_IMUS, 18), dtype=np.float64)
    gf = np.zeros(6, dtype=np.float64)
    gi = np.zeros(9, dtype=np.int64)
    hip = np.zeros(BLK_SAMPLES + HIP_WALK_WIN_CAP, dtype=np.float64)
    hip_fr = np.zeros(BLK_SAMPLES, dtype=np.bool_)
    blk_g = np.zeros((NUM_IMUS, BLK_SAMPLES, 3), dtype=np.float64)
    stft = np.zeros((NUM_IMUS, STFT_WIN_CAP), dtype=np.float64)
    fft_re = np.zeros(STFT_NFFT, dtype=np.float64)
    fft_im = np.zeros(STFT_NFFT, dtype=np.float64)
    half_n = STFT_NFFT >> 1
    angles = (2.0 * math.pi / STFT_NFFT) * np.arange(half_n, dtype=np.float64)
    cos_tbl = np.ascontiguousarray(np.cos(angles), dtype=np.float64)
    sin_tbl = np.ascontiguousarray(-np.sin(angles), dtype=np.float64)
    bit_rev = np.zeros(STFT_NFFT, dtype=np.int32)
    log_n = 0
    tmp_n = STFT_NFFT
    while tmp_n > 1:
        log_n += 1
        tmp_n >>= 1
    for i in range(STFT_NFFT):
        rev = 0
        x = i
        for _ in range(log_n):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        bit_rev[i] = rev
    hann = np.ascontiguousarray(_HANN_1500.copy(), dtype=np.float64)
    stft_seg = np.zeros(STFT_WIN_CAP, dtype=np.float64)
    stft_win = np.zeros(STFT_WIN_CAP, dtype=np.float64)
    rc_scr = np.zeros(9, dtype=np.float64)
    u8 = np.zeros(9, dtype=np.uint8)
    u8[SD_U8_ENABLED] = 1
    u8[SD_U8_FENCE_EN] = 1
    u8[SD_U8_STAGGER] = 1 if stagger else 0
    u8[SD_U8_LAST_ENABLED] = 1
    u8[SD_U8_PUBLISHED_ENABLED] = 1
    return SeatedDriftState(
        rls=rls, cx=cx, cov=cov, sf=sf, si=si, sv=sv, gf=gf, gi=gi,
        hip=hip, hip_fr=hip_fr, blk_g=blk_g, stft=stft,
        fft_re=fft_re, fft_im=fft_im, cos_tbl=cos_tbl, sin_tbl=sin_tbl,
        bit_rev=bit_rev, hann=hann, stft_seg=stft_seg, stft_win=stft_win,
        a_prior=a_prior, rc_scr=rc_scr, u8=u8,
    )


@dataclass(slots=True)
class SeatedDriftTelemetry:
    enabled: bool
    seatedPostureActive: bool
    activeSeatedCount: int
    estDriftDpm: np.ndarray
    appliedSeatedDeg: np.ndarray
    learnedAxisCount: np.ndarray
    bPcbNormDpm: np.ndarray
    bWalkDpm: np.ndarray
    blk5AdmittedCount: np.ndarray
    stftVetoCount: np.ndarray
    svfAnchorCount: np.ndarray


@njit(nogil=True, cache=True)
def _radix2_fft_inplace_njit(
    re: np.ndarray,
    im: np.ndarray,
    cos_tbl: np.ndarray,
    sin_tbl: np.ndarray,
    bit_rev: np.ndarray,
) -> None:
    """Iterative Cooley-Tukey radix-2 DIT FFT in-place (Kotlin radix2FftInPlace parity)."""
    n = re.shape[0]
    if n <= 1 or (n & (n - 1)) != 0:
        return
    for i in range(n):
        j = int(bit_rev[i])
        if i < j:
            tmp_re = re[i]
            re[i] = re[j]
            re[j] = tmp_re
            tmp_im = im[i]
            im[i] = im[j]
            im[j] = tmp_im
    length = 2
    while length <= n:
        half_len = length >> 1
        table_step = n // length
        i = 0
        while i < n:
            k = 0
            for j in range(half_len):
                wr = cos_tbl[k]
                wi = sin_tbl[k]
                idx_even = i + j
                idx_odd = idx_even + half_len
                o_re = re[idx_odd]
                o_im = im[idx_odd]
                t_re = wr * o_re - wi * o_im
                t_im = wr * o_im + wi * o_re
                e_re = re[idx_even]
                e_im = im[idx_even]
                re[idx_even] = e_re + t_re
                im[idx_even] = e_im + t_im
                re[idx_odd] = e_re - t_re
                im[idx_odd] = e_im - t_im
                k += table_step
            i += length
        length <<= 1


@njit(nogil=True, cache=True)
def _compute_stft_njit(
    seg: np.ndarray,
    n: int,
    fft_re: np.ndarray,
    fft_im: np.ndarray,
    cos_tbl: np.ndarray,
    sin_tbl: np.ndarray,
    bit_rev: np.ndarray,
    hann: np.ndarray,
    stft_win: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Packed real/imag dual-signal 2048-pt FFT PSD (Kotlin computeStftStatsLocked parity)."""
    s_tot = 0.0
    h1_sum = 0.0
    h2_sum = 0.0
    h_idx = n >> 1
    for i in range(n):
        v = np.float64(seg[i])
        s_tot += v
        if i < h_idx:
            h1_sum += v
        else:
            h2_sum += v
    dc_signed = s_tot / n
    half_diff = abs(h2_sum / (n - h_idx) - h1_sum / h_idx) if (0 < h_idx < n) else 0.0

    w_sq = 0.0
    if n == STFT_WIN_CAP:
        for i in range(STFT_WIN_CAP):
            w = hann[i]
            s = np.float64(seg[i])
            fft_re[i] = s * w
            fft_im[i] = (s - dc_signed) * w
        w_sq = _HANN_1500_WSQ
    else:
        denom = float(n - 1)
        scale_w = (2.0 * math.pi) / denom
        for i in range(n):
            w = 0.5 * (1.0 - math.cos(scale_w * i))
            stft_win[i] = w
            w_sq += w * w
            s = np.float64(seg[i])
            fft_re[i] = s * w
            fft_im[i] = (s - dc_signed) * w

    for i in range(n, STFT_NFFT):
        fft_re[i] = 0.0
        fft_im[i] = 0.0

    _radix2_fft_inplace_njit(fft_re, fft_im, cos_tbl, sin_tbl, bit_rev)

    psd_scale = 2.0 / (SAMPLE_HZ * (w_sq if w_sq > 1e-12 else 1e-12))
    df = SAMPLE_HZ / STFT_NFFT
    half_n = STFT_NFFT >> 1

    u0 = fft_re[0]
    p_dc = (0.5 * psd_scale * u0 * u0) * df
    p_dc_ac = 0.0
    p_post = 0.0

    for k in range(1, half_n):
        km = STFT_NFFT - k
        re_k = fft_re[k]
        im_k = fft_im[k]
        re_m = fft_re[km]
        im_m = fft_im[km]
        re_sum = re_k + re_m
        re_diff = re_m - re_k
        im_sum = im_k + im_m
        im_diff = im_k - im_m
        u_pow2 = 0.25 * (re_sum * re_sum + im_diff * im_diff)
        v_pow2 = 0.25 * (im_sum * im_sum + re_diff * re_diff)
        f = k * df
        if f < STFT_DC_MAX_HZ:
            p_dc += (psd_scale * u_pow2) * df
            p_dc_ac += (psd_scale * v_pow2) * df
        if STFT_POST_MIN_HZ <= f < STFT_POST_MAX_HZ:
            p_post += (psd_scale * v_pow2) * df

    f_nyq = half_n * df
    if f_nyq < STFT_DC_MAX_HZ:
        u_n = fft_re[half_n]
        p_dc += (0.5 * psd_scale * u_n * u_n) * df
    if STFT_POST_MIN_HZ <= f_nyq < STFT_POST_MAX_HZ:
        v_n = fft_im[half_n]
        p_post += (psd_scale * v_n * v_n) * df

    return p_dc, p_dc_ac, p_post, dc_signed, half_diff


@njit(nogil=True, cache=True)
def _eval_shrink(
    g0: float, g1: float, g2: float, b5: np.ndarray, c9: np.ndarray, ai: np.ndarray
) -> float:
    b0, b1, b2 = b5[0], b5[1], b5[2]
    if (b0 == 0.0 and b1 == 0.0 and b2 == 0.0) or not math.isfinite(g0 + g1 + g2 + b0 + b1 + b2):
        return 0.0
    r_raw = g0 * b0 + g1 * b1 + g2 * b2
    vn = (
        g0 * (c9[0] * g0 + c9[1] * g1 + c9[2] * g2)
        + g1 * (c9[3] * g0 + c9[4] * g1 + c9[5] * g2)
        + g2 * (c9[6] * g0 + c9[7] * g1 + c9[8] * g2)
    )
    vp = (
        g0 * (ai[0] * g0 + ai[1] * g1 + ai[2] * g2)
        + g1 * (ai[5] * g0 + ai[6] * g1 + ai[7] * g2)
        + g2 * (ai[10] * g0 + ai[11] * g1 + ai[12] * g2)
    )
    vr = vn if vn >= vp else vp
    if not math.isfinite(r_raw + vr):
        return 0.0
    db = max(0.60, 1.20 * (math.sqrt(vr) if vr > 0.0 else 0.0))
    ar = abs(r_raw)
    if ar <= db:
        return 0.0
    rat = db / ar
    mag = min(12.0, ar * max(0.0, 1.0 - rat * rat))
    return mag if r_raw >= 0.0 else -mag


@njit(nogil=True, cache=True)
def _solve_rls(k: int, rls: np.ndarray, cx: np.ndarray, cov: np.ndarray, si: np.ndarray, a_prior: np.ndarray) -> None:
    A = rls[k, 0]
    L = rls[k, 1]
    Ao = rls[k, 2]
    Ai = rls[k, 3]
    if not solve_spd_cholesky(5, A, cx[k, 0], cx[k, 1], L, 1e-12):
        return
    sol = np.empty(5, dtype=np.float64)
    for j in range(5):
        for i in range(5):
            s = 1.0 if i == j else 0.0
            ioff = i * 5
            for m in range(i):
                s -= L[ioff + m] * sol[m]
            sol[i] = s / L[ioff + i]
        for i in range(4, -1, -1):
            s = sol[i]
            for m in range(i + 1, 5):
                s -= L[m * 5 + i] * sol[m]
            sol[i] = s / L[i * 5 + i]
        for i in range(5):
            Ai[i * 5 + j] = sol[i]

    for idx in range(25):
        Ao[idx] = A[idx] - a_prior[idx]

    tmp = np.empty(15, dtype=np.float64)
    for r in range(3):
        roff = r * 5
        for col in range(5):
            s = 0.0
            for m in range(5):
                s += Ai[roff + m] * Ao[m * 5 + col]
            tmp[roff + col] = s

    for r in range(3):
        roff = r * 5
        for col in range(3):
            s = 0.0
            for m in range(5):
                s += tmp[roff + m] * Ai[m * 5 + col]
            cov[k, r * 3 + col] = s

    for r in range(3):
        for col in range(r + 1, 3):
            sym = 0.5 * (cov[k, r * 3 + col] + cov[k, col * 3 + r])
            cov[k, r * 3 + col] = sym
            cov[k, col * 3 + r] = sym

    m9 = np.empty(9, dtype=np.float64)
    for r in range(3):
        for col in range(3):
            m9[r * 3 + col] = 0.5 * (Ao[r * 5 + col] + Ao[col * 5 + r])
    eigs3 = np.empty(3, dtype=np.float64)
    w9 = np.empty(9, dtype=np.float64)
    cyclic_jacobi_symmetric(3, m9, 0, eigs3, w9, None, True, 20)
    si[k, SD_SI_LEARNED_AXES] = int(eigs3[0] >= 0.50) + int(eigs3[1] >= 0.50) + int(eigs3[2] >= 0.50)


@njit(nogil=True, cache=True)
def _schur_marg(k: int, idx: int, p_diag: float, rls: np.ndarray, cx: np.ndarray) -> None:
    a = rls[k, 0]
    c = cx[k, 0]
    d = max(1e-9, a[idx * 5 + idx])
    ci = c[idx]
    for i in range(5):
        if i == idx:
            continue
        g = a[i * 5 + idx] / d
        c[i] -= g * ci
        for j in range(5):
            if j != idx:
                a[i * 5 + j] -= g * (a[j * 5 + 4] if idx == 4 else a[15 + j])
    for i in range(5):
        a[idx * 5 + i] = 0.0
        a[i * 5 + idx] = 0.0
    a[idx * 5 + idx] = p_diag
    c[idx] = 0.0


@njit(nogil=True, cache=True)
def _reset_transient_inner(clear_stft: bool, sd: SeatedDriftState) -> None:
    stagger = sd.u8[SD_U8_STAGGER] != 0
    gf, gi, hip, hip_fr, sf, si, sv = sd.gf, sd.gi, sd.hip, sd.hip_fr, sd.sf, sd.si, sd.sv
    gf[1] = 0.0
    gf[2] = 0.0
    for i in range(5):
        gi[i] = 0
    for i in range(hip.shape[0]):
        hip[i] = 0.0
    for i in range(hip_fr.shape[0]):
        hip_fr[i] = False
    for k in range(NUM_IMUS):
        s0 = (k * 14) % BLK_SAMPLES if stagger else 0
        si[k, SD_SI_BLK_IDX] = s0
        si[k, SD_SI_BLK_EXP] = BLK_SAMPLES - s0
        si[k, SD_SI_BLK_FRESH] = 0
        si[k, SD_SI_HAS_PREV_R] = 0
        for j in range(8, 14):
            sf[k, j] = 0.0
        sv[k, 6] = 0.0
        sv[k, 7] = 0.0
        sv[k, 8] = 0.0
        if clear_stft:
            si[k, SD_SI_STFT_WRITE] = 0
            si[k, SD_SI_STFT_COUNT] = 0


@njit(nogil=True, cache=True)
def seated_drift_reset_transient_njit(sd: SeatedDriftState, clear_stft: bool) -> None:
    _reset_transient_inner(clear_stft, sd)
    sd.gi[SD_GI_FENCE_ARMED] = 0
    sd.gi[SD_GI_FENCE_LOCKED] = 0
    sd.gf[SD_GF_FENCE_EX0] = 0.0
    sd.gf[SD_GF_FENCE_EX1] = 0.0
    sd.gf[SD_GF_FENCE_EX2] = 0.0


@njit(nogil=True, cache=True)
def _publish_drift_snapshot(sd: SeatedDriftState) -> None:
    enabled = sd.u8[SD_U8_ENABLED] != 0
    active = (enabled and sd.u8[SD_U8_PAUSED_TRACKING] == 0
              and sd.u8[SD_U8_PAUSED_CALIB] == 0 and sd.gi[SD_GI_SEATED_ACTIVE] != 0)
    count = 0
    for k in range(NUM_IMUS):
        drift = sd.sf[k, SD_SF_EST_DRIFT_DPM]
        sd.sf[k, SD_SF_PUBLISHED_EST_DPM] = drift
        sd.sf[k, SD_SF_PUBLISHED_APPLIED_DEG] = sd.sf[k, SD_SF_APPLIED_DEG]
        if active and abs(drift) > 0.0:
            count += 1
    sd.u8[SD_U8_PUBLISHED_ENABLED] = enabled
    sd.u8[SD_U8_PUBLISHED_ACTIVE] = active
    sd.u8[SD_U8_PUBLISHED_COUNT] = count


@njit(nogil=True, cache=True)
def seated_drift_schur_reset_njit(
    sd: SeatedDriftState, marg_walk: bool, zero_app: bool, zero_hm: bool, upd_est: bool
) -> None:
    rls, cx, cov, sf, si, sv, a_prior = sd.rls, sd.cx, sd.cov, sd.sf, sd.si, sd.sv, sd.a_prior
    omask = int(sd.gi[SD_GI_OPT_MASK])
    p_walk = a_prior[18]
    for k in range(NUM_IMUS):
        _schur_marg(k, 4, LAM_C0, rls, cx)
        sv[k, 0] = 0.0
        sv[k, 1] = 0.0
        sv[k, 2] = 0.0
        sf[k, SD_SF_PHI_WALK] = 0.0
        sf[k, SD_SF_LAST_SVF_DEG] = 0.0
        sf[k, SD_SF_LAST_SVF_TIME] = -math.inf
        si[k, SD_SI_HAS_SVF] = 0
        if marg_walk:
            _schur_marg(k, 3, p_walk, rls, cx)
            tr_obs = (
                (rls[k, 0, 0] - a_prior[0])
                + (rls[k, 0, 6] - a_prior[6])
                + (rls[k, 0, 12] - a_prior[12])
            )
            if math.isfinite(tr_obs) and tr_obs > YAW_RESET_A_OBS_TRACE_CAP:
                sc = YAW_RESET_A_OBS_TRACE_CAP / tr_obs
                for r_i in range(3):
                    cx[k, 0, r_i] *= sc
                    for c_j in range(3):
                        idx_ij = r_i * 5 + c_j
                        rls[k, 0, idx_ij] = a_prior[idx_ij] + sc * (rls[k, 0, idx_ij] - a_prior[idx_ij])
        _solve_rls(k, rls, cx, cov, si, a_prior)
        if zero_app:
            sf[k, SD_SF_APPLIED_DEG] = 0.0
            sf[k, SD_SF_THETA_PRED_DEG] = 0.0
        if zero_hm:
            sf[k, SD_SF_HIGH_MOT_S] = 0.0
        if upd_est:
            if ((omask >> k) & 1) == 0 and si[k, SD_SI_HAS_GPCB] != 0:
                sf[k, SD_SF_EST_DRIFT_DPM] = _eval_shrink(
                    sv[k, 3], sv[k, 4], sv[k, 5], cx[k, 1], cov[k], rls[k, 3]
                )
            else:
                sf[k, SD_SF_EST_DRIFT_DPM] = 0.0
    seated_drift_reset_transient_njit(sd, True)
    _publish_drift_snapshot(sd)


@njit(nogil=True, cache=True)
def seated_drift_reset_full_njit(sd: SeatedDriftState) -> None:
    omask = int(sd.gi[SD_GI_OPT_MASK])
    for i in range(6):
        sd.gf[i] = 0.0
    for i in range(8):
        sd.gi[i] = 0
    sd.gi[SD_GI_OPT_MASK] = omask
    for k in range(NUM_IMUS):
        for m in range(4):
            for j in range(25):
                sd.rls[k, m, j] = sd.a_prior[j] if m == 0 else 0.0
        for m in range(2):
            for j in range(5):
                sd.cx[k, m, j] = 0.0
        for j in range(9):
            sd.cov[k, j] = 0.0
        for j in range(14):
            sd.sf[k, j] = 0.0
        sd.sf[k, SD_SF_LAST_SVF_TIME] = -math.inf
        sd.sf[k, SD_SF_LAST_BLK5_TIME] = -math.inf
        for j in range(15):
            sd.si[k, j] = 0
        for j in range(18):
            sd.sv[k, j] = 0.0
    seated_drift_reset_transient_njit(sd, True)
    _publish_drift_snapshot(sd)


@njit(nogil=True, cache=True)
def seated_drift_on_yaw_reset_njit(sd: SeatedDriftState) -> None:
    seated_drift_schur_reset_njit(sd, True, True, True, True)


@njit(nogil=True, cache=True)
def seated_drift_on_mounting_reset_njit(sd: SeatedDriftState, yaw_reset_included: bool) -> None:
    if yaw_reset_included:
        seated_drift_schur_reset_njit(sd, True, True, True, True)
    else:
        seated_drift_schur_reset_njit(sd, False, False, False, True)


@njit(nogil=True, cache=True)
def seated_drift_on_recenter_shift_njit(sd: SeatedDriftState) -> None:
    seated_drift_schur_reset_njit(sd, False, False, False, True)


@njit(nogil=True, cache=True)
def seated_drift_set_paused_tracking_njit(sd: SeatedDriftState, paused: bool) -> None:
    p_u8 = np.uint8(1 if paused else 0)
    if sd.u8[SD_U8_PAUSED_TRACKING] != p_u8:
        sd.u8[SD_U8_PAUSED_TRACKING] = p_u8
        seated_drift_reset_transient_njit(sd, False)
        _publish_drift_snapshot(sd)


@njit(nogil=True, cache=True)
def seated_drift_set_paused_calib_njit(sd: SeatedDriftState, paused: bool) -> None:
    p_u8 = np.uint8(1 if paused else 0)
    if sd.u8[SD_U8_PAUSED_CALIB] != p_u8:
        sd.u8[SD_U8_PAUSED_CALIB] = p_u8
        if paused:
            seated_drift_schur_reset_njit(sd, False, True, False, False)
        else:
            seated_drift_reset_transient_njit(sd, True)
            _publish_drift_snapshot(sd)


@njit(nogil=True, cache=True)
def seated_drift_on_unpause_tracking_njit(sd: SeatedDriftState) -> None:
    sd.u8[SD_U8_PAUSED_TRACKING] = 0
    seated_drift_reset_transient_njit(sd, False)
    _publish_drift_snapshot(sd)


@njit(nogil=True, cache=True)
def _prep_blk5(k: int, h_ok: bool, sd: SeatedDriftState):
    rls, cx, sf, si, sv, blk_g, a_prior = sd.rls, sd.cx, sd.sf, sd.si, sd.sv, sd.blk_g, sd.a_prior
    if si[k, SD_SI_ANY_OBS] != 0 and sf[k, SD_SF_BLK_DT_SUM] > 0.0:
        al = math.exp(-sf[k, SD_SF_BLK_DT_SUM] / TAU_FORGET_S)
        for i in range(25):
            rls[k, 0, i] = a_prior[i] + al * (rls[k, 0, i] - a_prior[i])
        for i in range(5):
            cx[k, 0, i] *= al
    nf = int(si[k, SD_SI_BLK_FRESH])
    vdt = sf[k, SD_SF_BLK_VDT_SUM]
    es = int(si[k, SD_SI_BLK_EXP])
    if es < 1:
        es = 1
    if h_ok and nf >= 2 and vdt > 1e-6 and (float(nf) / es) >= 0.80:
        gs0, gs1, gs2 = sv[k, 6], sv[k, 7], sv[k, 8]
        gn = math.sqrt(gs0 * gs0 + gs1 * gs1 + gs2 * gs2)
        if gn > 1e-9:
            ig = 1.0 / gn
            gbx, gby, gbz = gs0 * ig, gs1 * ig, gs2 * ig
            mt = 0.0
            for i in range(nf):
                gx, gy, gz = blk_g[k, i, 0], blk_g[k, i, 1], blk_g[k, i, 2]
                cx0 = gy * gbz - gz * gby
                cy0 = gz * gbx - gx * gbz
                cz0 = gx * gby - gy * gbx
                ang = math.atan2(math.sqrt(cx0 * cx0 + cy0 * cy0 + cz0 * cz0), gx * gbx + gy * gby + gz * gbz) * RAD_TO_DEG
                if ang > mt:
                    mt = ang
            wxz = math.sqrt(sf[k, SD_SF_BLK_WXZ_SQ] / nf)
            acc_r = math.sqrt(sf[k, SD_SF_BLK_ACC_SQ] / nf)
            wym = sf[k, SD_SF_BLK_WY_SUM] / vdt
            if mt < 6.0 and wxz < 1.20 and acc_r < 0.30 and abs(wym) < 18.0:
                return True, (abs(wym) > 2.0 and si[k, SD_SI_STFT_COUNT] >= STFT_MIN_SAMPLES), gbx, gby, gbz, wym, wxz, es
    return False, False, 0.0, 0.0, 0.0, 0.0, 0.0, es


@njit(nogil=True, cache=True)
def _finish_blk5(
    k: int, admit: bool, gbx: float, gby: float, gbz: float, wym: float, wxz: float, es: int, has_w: bool, tot_t: float, sd: SeatedDriftState
) -> None:
    rls, cx, cov, sf, si, sv, a_prior = sd.rls, sd.cx, sd.cov, sd.sf, sd.si, sd.sv, sd.a_prior
    if admit:
        x = cx[k, 1]
        ar = abs(wym - (gbx * x[0] + gby * x[1] + gbz * x[2]))
        hub = 1.0 if ar <= 3.5 else 3.5 / max(1e-6, ar)
        se = (2.5 * math.sqrt(float(BLK_SAMPLES) / es) if es < BLK_SAMPLES else 2.5) * (1.0 + 0.35 * (wxz / 1.5))
        w = hub / (se * se)
        g = (gbx, gby, gbz)
        for i in range(3):
            cx[k, 0, i] += w * wym * g[i]
            for j in range(3):
                rls[k, 0, i * 5 + j] += w * g[i] * g[j]
        si[k, SD_SI_ANY_OBS] = 1
        si[k, SD_SI_BLK5_ADMIT] += 1
        sf[k, SD_SF_LAST_BLK5_TIME] = tot_t
        sf[k, SD_SF_HIGH_MOT_S] = 0.0
    if admit or si[k, SD_SI_ANY_OBS] != 0:
        _solve_rls(k, rls, cx, cov, si, a_prior)
        if si[k, SD_SI_FRESH_TICK] != 0 and si[k, SD_SI_HAS_GPCB] != 0:
            sf[k, SD_SF_EST_DRIFT_DPM] = _eval_shrink(
                sv[k, 3], sv[k, 4], sv[k, 5], cx[k, 1], cov[k], rls[k, 3]
            )
    si[k, SD_SI_BLK_IDX] = 0
    si[k, SD_SI_BLK_EXP] = BLK_SAMPLES
    si[k, SD_SI_BLK_FRESH] = 0
    for j in range(9, 16):
        sf[k, j] = 0.0
    sv[k, 6] = 0.0
    sv[k, 7] = 0.0
    sv[k, 8] = 0.0
    if (not has_w) and k == 0:
        sf[1, SD_SF_EST_DRIFT_DPM] = sf[0, SD_SF_EST_DRIFT_DPM]
        sf[1, SD_SF_APPLIED_DEG] = sf[0, SD_SF_APPLIED_DEG]
        si[1, SD_SI_LEARNED_AXES] = si[0, SD_SI_LEARNED_AXES]
        si[1, SD_SI_BLK5_ADMIT] = si[0, SD_SI_BLK5_ADMIT]
        si[1, SD_SI_STFT_VETO] = si[0, SD_SI_STFT_VETO]
        si[1, SD_SI_SVF_ANCHOR] = si[0, SD_SI_SVF_ANCHOR]


@njit(nogil=True, cache=True)
def seated_drift_step_njit(
    sd: SeatedDriftState,
    dt_in: float,
    seated: bool,
    has_w: bool,
    has_la: bool,
    has_ra: bool,
    omask_in: int,
    qx: np.ndarray,
    qy: np.ndarray,
    qz: np.ndarray,
    qw: np.ndarray,
    acc: np.ndarray,
    fresh: np.ndarray,
    adj_yaw: np.ndarray,
    adj_up: np.ndarray,
    cur_app: np.ndarray,
    out_d: np.ndarray,
) -> int:
    """Full seated/lying drift tick including 25 Hz bins, 5 s block commit, and radix-2 STFT veto."""
    if omask_in >= 0:
        omask = omask_in & 0x1FF
        sd.gi[SD_GI_OPT_MASK] = omask
    else:
        omask = int(sd.gi[SD_GI_OPT_MASK]) & 0x1FF

    for k in range(NUM_IMUS):
        out_d[k] = 0.0

    enabled = sd.u8[SD_U8_ENABLED] != 0
    paused_tr = sd.u8[SD_U8_PAUSED_TRACKING] != 0
    paused_cal = sd.u8[SD_U8_PAUSED_CALIB] != 0
    if (not enabled) or paused_tr or paused_cal or (not math.isfinite(dt_in)) or dt_in <= 0.0:
        if (not enabled) and (sd.u8[SD_U8_LAST_ENABLED] != 0 or sd.gi[SD_GI_SEATED_ACTIVE] != 0):
            sd.gi[SD_GI_SEATED_ACTIVE] = 0
            seated_drift_reset_transient_njit(sd, True)
            sd.u8[SD_U8_LAST_ENABLED] = 0
        active = enabled and not paused_tr and not paused_cal and sd.gi[SD_GI_SEATED_ACTIVE] != 0
        if enabled != bool(sd.u8[SD_U8_PUBLISHED_ENABLED]) or active != bool(sd.u8[SD_U8_PUBLISHED_ACTIVE]):
            _publish_drift_snapshot(sd)
        return 0
    sd.u8[SD_U8_LAST_ENABLED] = 1

    stagger = sd.u8[SD_U8_STAGGER] != 0
    fence_en = sd.u8[SD_U8_FENCE_EN] != 0
    gf, gi, hip, hip_fr = sd.gf, sd.gi, sd.hip, sd.hip_fr
    sf, si, sv = sd.sf, sd.si, sd.sv
    rls, cx, cov, blk_g, stft = sd.rls, sd.cx, sd.cov, sd.blk_g, sd.stft
    rc = sd.rc_scr

    gap = dt_in > MAX_STEP_DT_S
    dt = MAX_STEP_DT_S if gap else dt_in
    if gap:
        seated_drift_reset_transient_njit(sd, True)
    if (gi[SD_GI_SEATED_ACTIVE] != 0) != seated:
        gi[SD_GI_FENCE_ARMED] = 0
        gi[SD_GI_FENCE_LOCKED] = 0
        gf[SD_GF_FENCE_EX0] = 0.0
        gf[SD_GF_FENCE_EX1] = 0.0
        gf[SD_GF_FENCE_EX2] = 0.0
    gi[SD_GI_SEATED_ACTIVE] = 1 if seated else 0
    gf[SD_GF_TOTAL_TIME] += dt
    gf[SD_GF_BIN_ACCUM_DT] += dt

    run_bin = gf[SD_GF_BIN_ACCUM_DT] >= BIN_TRIGGER_S
    bin_dt = gf[SD_GF_BIN_ACCUM_DT] if run_bin else 0.0
    if run_bin:
        gf[SD_GF_BIN_ACCUM_DT] = 0.0
        hfr = False
        acc0 = 0.0
        if (omask & 1) == 0:
            a0 = np.float64(acc[0])
            if fresh[0] and math.isfinite(a0):
                hfr = True
                acc0 = abs(a0)
        elif has_w and ((omask >> 1) & 1) == 0 and fresh[1] and math.isfinite(np.float64(acc[1])):
            hfr = True
            acc0 = abs(np.float64(acc[1]))
        elif ((omask >> 2) & 1) == 0 and fresh[2] and math.isfinite(np.float64(acc[2])):
            hfr = True
            acc0 = abs(np.float64(acc[2]))
        else:
            a3 = np.float64(acc[3])
            a4 = np.float64(acc[4])
            b3 = abs(a3) if (((omask >> 3) & 1) == 0 and fresh[3] and math.isfinite(a3)) else -1.0
            b4 = abs(a4) if (((omask >> 4) & 1) == 0 and fresh[4] and math.isfinite(a4)) else -1.0
            bm = b3 if b3 >= b4 else b4
            if bm >= 0.0:
                hfr = True
                acc0 = bm
        wi = int(gi[SD_GI_HIP5_WRITE])
        hip[wi] = acc0 * acc0
        hip_fr[wi] = hfr
        gi[SD_GI_HIP5_WRITE] = (wi + 1) % BLK_SAMPLES
        gi[SD_GI_HIP5_COUNT] = min(BLK_SAMPLES, int(gi[SD_GI_HIP5_COUNT]) + 1)
        if hfr:
            a2 = acc0 * acc0
            hi = int(gi[SD_GI_HIPW_IDX])
            if gi[SD_GI_HIPW_COUNT] == HIP_WALK_WIN_CAP:
                gf[SD_GF_HIP_WALK_SUM] = max(0.0, gf[SD_GF_HIP_WALK_SUM] - hip[BLK_SAMPLES + hi])
            else:
                gi[SD_GI_HIPW_COUNT] += 1
            hip[BLK_SAMPLES + hi] = a2
            gf[SD_GF_HIP_WALK_SUM] += a2
            gi[SD_GI_HIPW_IDX] = (hi + 1) % HIP_WALK_WIN_CAP
            gi[SD_GI_HIPW_ACTIVE] = 1 if math.sqrt(max(0.0, gf[SD_GF_HIP_WALK_SUM]) / gi[SD_GI_HIPW_COUNT]) > 0.55 else 0

    dt_min = dt / 60.0
    hphase = int(si[0, SD_SI_BLK_IDX])
    tot_t = gf[SD_GF_TOTAL_TIME]
    hw_now = gi[SD_GI_HIPW_ACTIVE] != 0

    for k in range(NUM_IMUS):
        opt_k = ((omask >> k) & 1) != 0
        if opt_k or (k == 1 and not has_w) or (k == 7 and not has_la) or (k == 8 and not has_ra):
            if si[k, SD_SI_PREV_ACTIVE] != 0:
                s0 = (k * 14) % BLK_SAMPLES if stagger else 0
                si[k, SD_SI_PREV_ACTIVE] = 0
                si[k, SD_SI_HAS_PREV_R] = 0
                si[k, SD_SI_BLK_FRESH] = 0
                si[k, SD_SI_STFT_WRITE] = 0
                si[k, SD_SI_STFT_COUNT] = 0
                si[k, SD_SI_BLK_IDX] = s0
                si[k, SD_SI_BLK_EXP] = BLK_SAMPLES - s0
                for j in range(7, 14):
                    sf[k, j] = 0.0
                sv[k, 6] = 0.0
                sv[k, 7] = 0.0
                sv[k, 8] = 0.0
            si[k, SD_SI_FRESH_TICK] = 0
            sf[k, SD_SF_EST_DRIFT_DPM] = 0.0
            if opt_k:
                out_d[k] = 0.0
                sf[k, SD_SF_APPLIED_DEG] = 0.0
                sf[k, SD_SF_THETA_PRED_DEG] = 0.0
            continue
        if si[k, SD_SI_PREV_ACTIVE] == 0:
            si[k, SD_SI_PREV_ACTIVE] = 1
            s0 = (hphase + k * 14) % BLK_SAMPLES if stagger else hphase
            si[k, SD_SI_BLK_IDX] = s0
            si[k, SD_SI_BLK_EXP] = BLK_SAMPLES - s0
        x0 = np.float64(qx[k])
        y0 = np.float64(qy[k])
        z0 = np.float64(qz[k])
        w0 = np.float64(qw[k])
        q_ok = math.isfinite(x0 + y0 + z0 + w0) and (x0 * x0 + y0 * y0 + z0 * z0 + w0 * w0) > 1e-12
        fr_k = bool(fresh[k]) and q_ok
        si[k, SD_SI_FRESH_TICK] = 1 if fr_k else 0
        if (fr_k or si[k, SD_SI_HAS_GPCB] == 0) and q_ok:
            if run_bin and fr_k:
                qto_mat3_s(w0, x0, y0, z0, rc, 0)
                r3, r4, r5 = rc[3], rc[4], rc[5]
            else:
                d = w0 * w0 + x0 * x0 + y0 * y0 + z0 * z0
                if d == 0.0:
                    r3, r4, r5 = 0.0, 0.0, 0.0
                else:
                    inv = 1.0 / d
                    ww, xx, yy, zz = w0 * w0, x0 * x0, y0 * y0, z0 * z0
                    r3 = 2.0 * (x0 * y0 + w0 * z0) * inv
                    r4 = (ww - xx + yy - zz) * inv
                    r5 = 2.0 * (y0 * z0 - w0 * x0) * inv
            ig = 1.0 / max(1e-12, math.sqrt(r3 * r3 + r4 * r4 + r5 * r5))
            sv[k, 3] = r3 * ig
            sv[k, 4] = r4 * ig
            sv[k, 5] = r5 * ig
            si[k, SD_SI_HAS_GPCB] = 1
        if fr_k and si[k, SD_SI_HAS_GPCB] != 0:
            g0, g1, g2 = sv[k, 3], sv[k, 4], sv[k, 5]
            sv[k, 0] += g0 * dt_min
            sv[k, 1] += g1 * dt_min
            sv[k, 2] += g2 * dt_min
            if hw_now:
                sf[k, SD_SF_PHI_WALK] += dt_min
            rs = _eval_shrink(g0, g1, g2, cx[k, 1], cov[k], rls[k, 3])
            sf[k, SD_SF_EST_DRIFT_DPM] = rs
            if (
                seated
                and si[k, SD_SI_BLK5_ADMIT] >= (8 if k >= 7 else 0)
                and (tot_t - sf[k, SD_SF_LAST_BLK5_TIME]) <= (240.0 if k >= 7 else 360.0)
                and (k < 7 or sf[k, SD_SF_HIGH_MOT_S] <= 20.0)
            ):
                dp = (rs / 60.0) * dt
                sf[k, SD_SF_THETA_PRED_DEG] += dp
                out_d[k] = -dp
                sf[k, SD_SF_APPLIED_DEG] -= dp
        elif not fr_k:
            sf[k, SD_SF_EST_DRIFT_DPM] = 0.0

        if run_bin:
            sf[k, SD_SF_BLK_DT_SUM] += bin_dt
            si[k, SD_SI_BLK_IDX] += 1
            if fr_k:
                if si[k, SD_SI_HAS_PREV_R] == 0:
                    for m in range(9):
                        sv[k, 9 + m] = rc[m]
                    si[k, SD_SI_HAS_PREV_R] = 1
                    sf[k, SD_SF_DT_PREV_R] = 0.0
                else:
                    odt = sf[k, SD_SF_DT_PREV_R] + bin_dt
                    sf[k, SD_SF_DT_PREV_R] = 0.0
                    if odt <= MAX_STEP_DT_S:
                        p0, p1, p2 = sv[k, 9], sv[k, 10], sv[k, 11]
                        p3, p4, p5 = sv[k, 12], sv[k, 13], sv[k, 14]
                        p6, p7, p8 = sv[k, 15], sv[k, 16], sv[k, 17]
                        d00 = rc[0] * p0 + rc[1] * p1 + rc[2] * p2
                        d01 = rc[0] * p3 + rc[1] * p4 + rc[2] * p5
                        d02 = rc[0] * p6 + rc[1] * p7 + rc[2] * p8
                        d10 = rc[3] * p0 + rc[4] * p1 + rc[5] * p2
                        d11 = rc[3] * p3 + rc[4] * p4 + rc[5] * p5
                        d12 = rc[3] * p6 + rc[4] * p7 + rc[5] * p8
                        d20 = rc[6] * p0 + rc[7] * p1 + rc[8] * p2
                        d21 = rc[6] * p3 + rc[7] * p4 + rc[8] * p5
                        d22 = rc[6] * p6 + rc[7] * p7 + rc[8] * p8
                        v0, v1, v2 = d21 - d12, d02 - d20, d10 - d01
                        wn = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
                        fac = (
                            (math.atan2(0.5 * wn, 0.5 * (d00 + d11 + d22 - 1.0)) / max(1e-12, wn))
                            if wn > 1e-6
                            else 0.5
                        ) * (RAD_TO_DEG / max(1e-4, odt))
                        wx, wy_dps, wz = v0 * fac, v1 * fac, v2 * fac
                        wy_dpm = wy_dps * 60.0
                        av = np.float64(acc[k])
                        af = math.isfinite(av)
                        if (wx * wx + wy_dps * wy_dps + wz * wz) > 100.0 or (abs(av) if af else 0.0) > 0.35:
                            sf[k, SD_SF_HIGH_MOT_S] = min(40.0, sf[k, SD_SF_HIGH_MOT_S] + odt)
                        sw = int(si[k, SD_SI_STFT_WRITE])
                        stft[k, sw] = wy_dpm
                        si[k, SD_SI_STFT_WRITE] = (sw + 1) % STFT_WIN_CAP
                        si[k, SD_SI_STFT_COUNT] = min(STFT_WIN_CAP, int(si[k, SD_SI_STFT_COUNT]) + 1)
                        if af and si[k, SD_SI_BLK_FRESH] < BLK_SAMPLES:
                            nf = int(si[k, SD_SI_BLK_FRESH])
                            g0, g1, g2 = sv[k, 3], sv[k, 4], sv[k, 5]
                            blk_g[k, nf, 0] = g0
                            blk_g[k, nf, 1] = g1
                            blk_g[k, nf, 2] = g2
                            sv[k, 6] += g0
                            sv[k, 7] += g1
                            sv[k, 8] += g2
                            si[k, SD_SI_BLK_FRESH] = nf + 1
                            sf[k, SD_SF_BLK_WY_SUM] += wy_dpm * odt
                            sf[k, SD_SF_BLK_VDT_SUM] += odt
                            sf[k, SD_SF_BLK_WXZ_SQ] += wx * wx + wz * wz
                            sf[k, SD_SF_BLK_ACC_SQ] += av * av
                    for m in range(9):
                        sv[k, 9 + m] = rc[m]
            elif si[k, SD_SI_HAS_PREV_R] != 0:
                sf[k, SD_SF_DT_PREV_R] += bin_dt

    if seated:
        if (not fence_en) or (not has_w):
            gi[SD_GI_FENCE_ARMED] = 0
            gi[SD_GI_FENCE_LOCKED] = 0
            gf[SD_GF_FENCE_EX0] = 0.0
            gf[SD_GF_FENCE_EX1] = 0.0
            gf[SD_GF_FENCE_EX2] = 0.0
        else:
            au0, au1, au2 = np.float64(adj_up[0]), np.float64(adj_up[1]), np.float64(adj_up[2])
            ay0, ay1, ay2 = np.float64(adj_yaw[0]), np.float64(adj_yaw[1]), np.float64(adj_yaw[2])
            ca0, ca1, ca2 = np.float64(cur_app[0]), np.float64(cur_app[1]), np.float64(cur_app[2])
            if fresh[0] and fresh[1] and fresh[2] and math.isfinite(au0 + au1 + au2 + ay0 + ay1 + ay2 + ca0 + ca1 + ca2):
                if au0 <= 0.35 or au1 <= 0.35 or au2 <= 0.50:
                    gf[SD_GF_FENCE_EX0] = 0.0
                    gf[SD_GF_FENCE_EX1] = 0.0
                    gf[SD_GF_FENCE_EX2] = 0.0
                else:
                    t0, t1, t2 = wrap_deg(ay0 + ca0), wrap_deg(ay1 + ca1), wrap_deg(ay2 + ca2)
                    ok = gi[SD_GI_FENCE_ARMED] != 0
                    if (not ok) and gi[SD_GI_FENCE_LOCKED] == 0:
                        ok = max(abs(wrap_deg(t0 - t1)), max(abs(wrap_deg(t0 - t2)), abs(wrap_deg(t1 - t2)))) <= 25.0
                        gi[SD_GI_FENCE_ARMED if ok else SD_GI_FENCE_LOCKED] = 1
                    if ok:
                        ir = 1.0 / RAD_TO_DEG
                        r0, r1, r2 = t0 * ir, t1 * ir, t2 * ir
                        mu = math.atan2(
                            math.sin(r0) + math.sin(r1) + math.sin(r2),
                            math.cos(r0) + math.cos(r1) + math.cos(r2),
                        ) * RAD_TO_DEG
                        d0, d1, d2 = wrap_deg(t0 - mu), wrap_deg(t1 - mu), wrap_deg(t2 - mu)
                        dm = d0 if (d0 - d1) * (d2 - d0) >= 0.0 else (d1 if (d1 - d0) * (d2 - d1) >= 0.0 else d2)
                        ref_y = wrap_deg(mu + dm)
                        slew = 0.25 * dt
                        ty = (t0, t1, t2)
                        for k in range(3):
                            err = wrap_deg(ty[k] - ref_y)
                            ae = abs(err)
                            if ((omask >> k) & 1) != 0 or ae <= 24.0:
                                gf[SD_GF_FENCE_EX0 + k] = 0.0
                            elif ae > 25.0:
                                gf[SD_GF_FENCE_EX0 + k] += dt
                                if gf[SD_GF_FENCE_EX0 + k] >= 20.0:
                                    sm = min(ae - 25.0, slew)
                                    fd = -sm if err > 0.0 else sm
                                    out_d[k] += fd
                                    sf[k, SD_SF_APPLIED_DEG] += fd

    if not has_w:
        si[1, SD_SI_FRESH_TICK] = si[0, SD_SI_FRESH_TICK]
        out_d[1] = out_d[0]
        sf[1, SD_SF_EST_DRIFT_DPM] = sf[0, SD_SF_EST_DRIFT_DPM]
        if seated and si[0, SD_SI_FRESH_TICK] != 0:
            sf[1, SD_SF_APPLIED_DEG] = sf[0, SD_SF_APPLIED_DEG]

    cmask = 0
    if run_bin:
        for k in range(NUM_IMUS):
            if (
                ((omask >> k) & 1) == 0
                and not ((k == 1 and not has_w) or (k == 7 and not has_la) or (k == 8 and not has_ra))
                and si[k, SD_SI_BLK_IDX] >= BLK_SAMPLES
            ):
                cmask |= 1 << k
        if cmask != 0:
            h_ok = True
            fc = 0
            hsum = 0.0
            n_hip = int(gi[SD_GI_HIP5_COUNT])
            for i in range(n_hip):
                if hip_fr[i]:
                    fc += 1
                    hsum += hip[i]
            if fc > 0:
                h_ok = math.sqrt(max(0.0, hsum) / fc) <= 0.55

            seg = sd.stft_seg
            for k in range(NUM_IMUS):
                if ((cmask >> k) & 1) == 0:
                    continue
                ok, need_s, gbx, gby, gbz, wym, wxz, es = _prep_blk5(k, h_ok, sd)
                admit = ok
                if ok and need_s:
                    sn = int(si[k, SD_SI_STFT_COUNT])
                    st_idx = 0 if sn < STFT_WIN_CAP else int(si[k, SD_SI_STFT_WRITE])
                    for i in range(sn):
                        idx_r = st_idx + i
                        if idx_r >= STFT_WIN_CAP:
                            idx_r -= STFT_WIN_CAP
                        seg[i] = stft[k, idx_r]
                    p_dc, p_ac, p_post, dc, hd = _compute_stft_njit(
                        seg, sn, sd.fft_re, sd.fft_im, sd.cos_tbl, sd.sin_tbl, sd.bit_rev, sd.hann, sd.stft_win
                    )
                    if (
                        not (abs(dc) <= 10.0 and abs(wym) <= 10.0 and hd <= 3.5 and (p_ac / (p_post + 1.0)) <= 0.40)
                        and (p_dc / (p_post + 1.0)) > 0.40
                    ):
                        admit = False
                        si[k, SD_SI_STFT_VETO] += 1
                _finish_blk5(k, admit, gbx, gby, gbz, wym, wxz, es, has_w, tot_t, sd)
    if cmask or seated != bool(sd.u8[SD_U8_PUBLISHED_ACTIVE]) or not sd.u8[SD_U8_PUBLISHED_ENABLED]:
        _publish_drift_snapshot(sd)
    return cmask


@njit(nogil=True, cache=True)
def seated_drift_feed_svf_njit(
    sd: SeatedDriftState,
    cor_deg: np.ndarray,
    mask_obs: np.ndarray,
    node_info: np.ndarray,
    ch_i: float,
    min_i: float,
    dw: bool,
    dla: bool,
    dra: bool,
    omask_in: int,
) -> bool:
    """Feed SVF4 yaw-drift anchor observations into per-slot 5-state RLS."""
    if (
        sd.u8[SD_U8_ENABLED] == 0
        or sd.u8[SD_U8_PAUSED_TRACKING] != 0
        or sd.u8[SD_U8_PAUSED_CALIB] != 0
        or (not math.isfinite(ch_i))
        or ch_i < min_i * 0.5
    ):
        return False
    omask = (int(sd.gi[SD_GI_OPT_MASK]) if omask_in < 0 else omask_in) & 0x1FF
    tot_t = sd.gf[SD_GF_TOTAL_TIME]
    rls, cx, cov, sf, si, sv, a_prior = sd.rls, sd.cx, sd.cov, sd.sf, sd.si, sd.sv, sd.a_prior
    any_u = False
    for k in range(NUM_IMUS):
        if ((omask >> k) & 1) != 0 or (dw and k == 1) or (dla and k == 7) or (dra and k == 8) or (not mask_obs[k]):
            continue
        cd = np.float64(cor_deg[k])
        ni = np.float64(node_info[k])
        if not math.isfinite(cd + ni):
            continue
        ik = max(ni, ch_i) if k == 2 else ni
        p0, p1, p2, pw = sv[k, 0], sv[k, 1], sv[k, 2], sf[k, SD_SF_PHI_WALK]
        phi_norm = math.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
        if (
            (not math.isfinite(ik))
            or ik < min_i
            or (phi_norm < 1e-4 and pw < 1e-4)
            or (tot_t - sf[k, SD_SF_LAST_SVF_TIME] < 8.0)
        ):
            continue
        had_svf = si[k, SD_SI_HAS_SVF] != 0
        op = -cd
        ys = op if not had_svf else sf[k, SD_SF_LAST_SVF_DEG] + wrap_deg(op - sf[k, SD_SF_LAST_SVF_DEG])
        si[k, SD_SI_HAS_SVF] = 1
        sf[k, SD_SF_LAST_SVF_DEG] = ys
        sf[k, SD_SF_LAST_SVF_TIME] = tot_t
        se = (3.5 if k <= 2 else (5.0 if k <= 6 else 7.0)) * max(1.0, math.sqrt(300.0 / ik))
        var_eff = se * se + SVF_RW_VAR_DEG2_PER_MIN * (phi_norm if phi_norm > 1.0 else 1.0)
        hub = 1.0
        if had_svf:
            x = cx[k, 1]
            ar = abs(ys - (p0 * x[0] + p1 * x[1] + p2 * x[2] + pw * x[3] + x[4]))
            if ar > SVF_HUBER_DELTA_DEG:
                hub = SVF_HUBER_DELTA_DEG / ar
        ws = hub / var_eff
        h = (p0, p1, p2, pw, 1.0)
        for i in range(5):
            cx[k, 0, i] += ws * ys * h[i]
            for j in range(5):
                rls[k, 0, i * 5 + j] += ws * h[i] * h[j]
        if phi_norm >= PHI_SVF_SPAN_MAX_MIN:
            _schur_marg(k, 4, LAM_C0, rls, cx)
            sv[k, 0] = 0.0
            sv[k, 1] = 0.0
            sv[k, 2] = 0.0
            sf[k, SD_SF_PHI_WALK] = 0.0
            w0 = hub / (se * se)
            rls[k, 0, 24] += w0
            cx[k, 0, 4] += w0 * ys
        si[k, SD_SI_ANY_OBS] = 1
        si[k, SD_SI_SVF_ANCHOR] += 1
        _solve_rls(k, rls, cx, cov, si, a_prior)
        any_u = True
        if si[k, SD_SI_HAS_GPCB] != 0:
            sf[k, SD_SF_EST_DRIFT_DPM] = _eval_shrink(
                sv[k, 3], sv[k, 4], sv[k, 5], cx[k, 1], cov[k], rls[k, 3]
            )
    if any_u:
        _publish_drift_snapshot(sd)
    return any_u


def _arr(src, buf: np.ndarray, dt) -> np.ndarray:
    if isinstance(src, np.ndarray) and src.dtype == dt and src.ndim == 1 and src.shape[0] >= 9 and src.flags.c_contiguous:
        return src
    for i in range(9):
        buf[i] = src[i]
    return buf


class SeatedLyingDriftEstimator:
    """Thin Python facade over SeatedDriftState (0b6adc1a4 parity)."""

    NUM_IMUS, RLS_DIM = NUM_IMUS, RLS_DIM

    def __init__(self, stagger_blocks: bool = False, *, staggerBlocks: bool | None = None) -> None:
        stagger = bool(stagger_blocks if staggerBlocks is None else staggerBlocks)
        self.state: SeatedDriftState = make_seated_drift_state(stagger)
        # Zero-copy aliases into self.state (single source of truth)
        self._rls = self.state.rls
        self._cx = self.state.cx
        self._cov = self.state.cov
        self._sf = self.state.sf
        self._si = self.state.si
        self._sv = self.state.sv
        self._gf = self.state.gf
        self._gi = self.state.gi
        self._hip = self.state.hip
        self._hip_fr = self.state.hip_fr
        self._blk_g = self.state.blk_g
        self._stft = self.state.stft
        self._scr_f = [np.zeros(9, dtype=np.float64) for _ in range(9)]
        self._scr_b = np.zeros(9, dtype=np.bool_)
        self.latest_telemetry = SeatedDriftTelemetry(
            True, False, 0, np.zeros(9), np.zeros(9), np.zeros(9, np.int32),
            np.zeros(9), np.zeros(9), np.zeros(9, np.int64), np.zeros(9, np.int64), np.zeros(9, np.int64),
        )
        self._publish_telemetry()

    @property
    def enabled(self) -> bool:
        return self.state.u8[SD_U8_ENABLED] != 0

    @enabled.setter
    def enabled(self, v: bool) -> None:
        self.state.u8[SD_U8_ENABLED] = 1 if v else 0

    @property
    def torsoSafetyFenceEnabled(self) -> bool:
        return self.state.u8[SD_U8_FENCE_EN] != 0

    @torsoSafetyFenceEnabled.setter
    def torsoSafetyFenceEnabled(self, v: bool) -> None:
        self.state.u8[SD_U8_FENCE_EN] = 1 if v else 0

    torso_safety_fence_enabled = torsoSafetyFenceEnabled

    @property
    def pausedForTracking(self) -> bool:
        return self.state.u8[SD_U8_PAUSED_TRACKING] != 0

    @pausedForTracking.setter
    def pausedForTracking(self, v: bool) -> None:
        self.state.u8[SD_U8_PAUSED_TRACKING] = 1 if v else 0

    @property
    def pausedForCalibration(self) -> bool:
        return self.state.u8[SD_U8_PAUSED_CALIB] != 0

    @pausedForCalibration.setter
    def pausedForCalibration(self, v: bool) -> None:
        self.state.u8[SD_U8_PAUSED_CALIB] = 1 if v else 0

    @property
    def latestTelemetry(self) -> SeatedDriftTelemetry:
        return self.latest_telemetry

    @latestTelemetry.setter
    def latestTelemetry(self, v: SeatedDriftTelemetry) -> None:
        self.latest_telemetry = v

    @staticmethod
    def verticalYawDegFromMat3(r9: Sequence[float] | np.ndarray, off: int = 0) -> float:
        arr = r9 if (isinstance(r9, np.ndarray) and r9.dtype == np.float64 and r9.flags.c_contiguous) else np.ascontiguousarray(r9, dtype=np.float64)
        return float(vertical_yaw_rad_from_mat3(arr, int(off)) * RAD_TO_DEG)

    def _publish_telemetry(self) -> None:
        d = self.latest_telemetry
        st = self.state
        en = st.u8[SD_U8_ENABLED] != 0
        act = en and (st.u8[SD_U8_PAUSED_TRACKING] == 0) and (st.u8[SD_U8_PAUSED_CALIB] == 0) and (st.gi[SD_GI_SEATED_ACTIVE] != 0)
        d.estDriftDpm[:] = st.sf[:, SD_SF_EST_DRIFT_DPM]
        d.appliedSeatedDeg[:] = st.sf[:, SD_SF_APPLIED_DEG]
        d.learnedAxisCount[:] = st.si[:, SD_SI_LEARNED_AXES]
        d.bPcbNormDpm[:] = np.sqrt(np.sum(st.cx[:, 1, :3] ** 2, axis=1))
        d.bWalkDpm[:] = st.cx[:, 1, 3]
        d.blk5AdmittedCount[:] = st.si[:, SD_SI_BLK5_ADMIT]
        d.stftVetoCount[:] = st.si[:, SD_SI_STFT_VETO]
        d.svfAnchorCount[:] = st.si[:, SD_SI_SVF_ANCHOR]
        d.enabled = en
        d.seatedPostureActive = act
        d.activeSeatedCount = int(np.count_nonzero(np.abs(st.sf[:, SD_SF_EST_DRIFT_DPM]) > 0.0)) if act else 0

    def get_telemetry(self, copyArrays: bool = True) -> SeatedDriftTelemetry:
        self._publish_telemetry()
        d = self.latest_telemetry
        if not copyArrays:
            return d
        return SeatedDriftTelemetry(
            d.enabled, d.seatedPostureActive, d.activeSeatedCount,
            d.estDriftDpm.copy(), d.appliedSeatedDeg.copy(), d.learnedAxisCount.copy(),
            d.bPcbNormDpm.copy(), d.bWalkDpm.copy(),
            d.blk5AdmittedCount.copy(), d.stftVetoCount.copy(), d.svfAnchorCount.copy(),
        )

    def set_optical_slot_mask(self, mask: int) -> None:
        self.state.gi[SD_GI_OPT_MASK] = int(mask) & 0x1FF

    def get_optical_slot_mask(self) -> int:
        return int(self.state.gi[SD_GI_OPT_MASK])

    def get_estimated_bpcb(self, slot: int) -> np.ndarray:
        return self.state.cx[slot, 1, :3].copy() if 0 <= slot < NUM_IMUS else np.zeros(3)

    def get_estimated_bwalk(self, slot: int) -> float:
        return float(self.state.cx[slot, 1, 3]) if 0 <= slot < NUM_IMUS else 0.0

    def get_theta_pred_deg(self, slot: int) -> float:
        return float(self.state.sf[slot, SD_SF_THETA_PRED_DEG]) if 0 <= slot < NUM_IMUS else 0.0

    def get_cov_b_noise(self, slot: int) -> np.ndarray:
        return self.state.cov[slot].copy() if 0 <= slot < NUM_IMUS else np.zeros(9)

    def compute_stft_ratio_dc_post(self, samplesDpm: Sequence[float] | np.ndarray, count: int | None = None) -> float:
        a = np.ascontiguousarray(samplesDpm, dtype=np.float64).ravel()
        n = min(a.size if count is None else int(count), a.size, STFT_WIN_CAP)
        if n <= 1:
            return 0.0
        st = self.state
        p_dc, _, p_post, _, _ = _compute_stft_njit(
            a, n, st.fft_re, st.fft_im, st.cos_tbl, st.sin_tbl, st.bit_rev, st.hann, st.stft_win
        )
        return float(p_dc / (p_post + 1.0))

    def step_tick(
        self,
        dtS: float,
        seatedPosture: bool,
        hasWaist: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
        rawQx: Sequence[float],
        rawQy: Sequence[float],
        rawQz: Sequence[float],
        rawQw: Sequence[float],
        accNormMps2: Sequence[float],
        freshMask: Sequence[bool],
        adjYawDeg: Sequence[float],
        adjUpY: Sequence[float],
        curAppliedYawDeg: Sequence[float],
        outDeltaAppliedDeg: MutableSequence[float],
        opticalSlotMask: int | None = None,
    ) -> None:
        st = self.state
        mask_in = -1 if opticalSlotMask is None else (int(opticalSlotMask) & 0x1FF)
        is_np = (
            isinstance(outDeltaAppliedDeg, np.ndarray)
            and outDeltaAppliedDeg.dtype == np.float64
            and outDeltaAppliedDeg.ndim == 1
            and outDeltaAppliedDeg.flags.c_contiguous
        )
        out_a = outDeltaAppliedDeg if is_np else self._scr_f[8]
        dt_in = float(dtS)
        en = st.u8[SD_U8_ENABLED] != 0
        prev_s = st.gi[SD_GI_SEATED_ACTIVE] != 0
        s = self._scr_f
        cmask = seated_drift_step_njit(
            st,
            dt_in,
            bool(seatedPosture),
            bool(hasWaist),
            bool(hasLeftArm),
            bool(hasRightArm),
            mask_in,
            _arr(rawQx, s[0], np.float64),
            _arr(rawQy, s[1], np.float64),
            _arr(rawQz, s[2], np.float64),
            _arr(rawQw, s[3], np.float64),
            _arr(accNormMps2, s[4], np.float64),
            _arr(freshMask, self._scr_b, np.bool_),
            _arr(adjYawDeg, s[5], np.float64),
            _arr(adjUpY, s[6], np.float64),
            _arr(curAppliedYawDeg, s[7], np.float64),
            out_a,
        )
        if not is_np:
            for k in range(NUM_IMUS):
                outDeltaAppliedDeg[k] = float(out_a[k])
        want = en and (st.u8[SD_U8_PAUSED_TRACKING] == 0) and (st.u8[SD_U8_PAUSED_CALIB] == 0) and (st.gi[SD_GI_SEATED_ACTIVE] != 0)
        if (
            cmask != 0
            or prev_s != (st.gi[SD_GI_SEATED_ACTIVE] != 0)
            or self.latest_telemetry.enabled != en
            or self.latest_telemetry.seatedPostureActive != want
        ):
            self._publish_telemetry()

    def feed_svf_anchors(
        self,
        svfCorObsDeg: Sequence[float],
        svfMaskObs: Sequence[bool],
        svfNodeInfo: Sequence[float],
        svfChInfo: float,
        minEdgeInfo: float,
        dropWaist: bool,
        dropLeftArm: bool,
        dropRightArm: bool,
        opticalSlotMask: int | None = None,
    ) -> None:
        mask_in = -1 if opticalSlotMask is None else (int(opticalSlotMask) & 0x1FF)
        updated = seated_drift_feed_svf_njit(
            self.state,
            _arr(svfCorObsDeg, self._scr_f[0], np.float64),
            _arr(svfMaskObs, self._scr_b, np.bool_),
            _arr(svfNodeInfo, self._scr_f[1], np.float64),
            float(svfChInfo),
            float(minEdgeInfo),
            bool(dropWaist),
            bool(dropLeftArm),
            bool(dropRightArm),
            mask_in,
        )
        if updated:
            self._publish_telemetry()

    def on_yaw_reset(self) -> None:
        seated_drift_on_yaw_reset_njit(self.state)
        self._publish_telemetry()

    def on_mounting_reset(self, yaw_reset_included: bool = True) -> None:
        seated_drift_on_mounting_reset_njit(self.state, bool(yaw_reset_included))
        self._publish_telemetry()

    def on_recenter_shift(self) -> None:
        seated_drift_on_recenter_shift_njit(self.state)
        self._publish_telemetry()

    def on_full_reset(self) -> None:
        seated_drift_reset_full_njit(self.state)
        self._publish_telemetry()

    def set_paused_for_tracking(self, paused: bool) -> None:
        prev = self.pausedForTracking
        seated_drift_set_paused_tracking_njit(self.state, bool(paused))
        if prev != bool(paused):
            self._publish_telemetry()

    def set_paused_for_calibration(self, paused: bool) -> None:
        prev = self.pausedForCalibration
        seated_drift_set_paused_calib_njit(self.state, bool(paused))
        if prev != bool(paused):
            self._publish_telemetry()

    def on_unpause_tracking(self) -> None:
        seated_drift_on_unpause_tracking_njit(self.state)
        self._publish_telemetry()

    stepTick = step_tick
    feedSvfAnchors = feed_svf_anchors
    getTelemetry = get_telemetry
    setOpticalSlotMask = set_optical_slot_mask
    getOpticalSlotMask = get_optical_slot_mask
    onFullReset = on_full_reset
    reset = on_full_reset
    onYawReset = on_yaw_reset
    onMountingReset = on_mounting_reset
    onRecenterShift = on_recenter_shift
    onUnpauseTracking = on_unpause_tracking
    setPausedForTracking = set_paused_for_tracking
    setPausedForCalibration = set_paused_for_calibration
    getEstimatedBpcb = get_estimated_bpcb
    getEstimatedBWalk = get_estimated_bwalk
    getThetaPredDeg = get_theta_pred_deg
    getCovBNoise = get_cov_b_noise
    computeStftRatioDcPost = compute_stft_ratio_dc_post


__all__ = [
    "NUM_IMUS",
    "RLS_DIM",
    "BLK_SAMPLES",
    "HIP_WALK_WIN_CAP",
    "STFT_WIN_CAP",
    "STFT_MIN_SAMPLES",
    "STFT_NFFT",
    "SD_SF_PHI_WALK",
    "SD_SF_LAST_SVF_DEG",
    "SD_SF_LAST_SVF_TIME",
    "SD_SF_EST_DRIFT_DPM",
    "SD_SF_APPLIED_DEG",
    "SD_SF_THETA_PRED_DEG",
    "SD_SF_LAST_BLK5_TIME",
    "SD_SF_HIGH_MOT_S",
    "SD_SF_DT_PREV_R",
    "SD_SF_BLK_DT_SUM",
    "SD_SF_BLK_WY_SUM",
    "SD_SF_BLK_VDT_SUM",
    "SD_SF_BLK_WXZ_SQ",
    "SD_SF_BLK_ACC_SQ",
    "SD_SI_ANY_OBS",
    "SD_SI_HAS_SVF",
    "SD_SI_LEARNED_AXES",
    "SD_SI_BLK5_ADMIT",
    "SD_SI_STFT_VETO",
    "SD_SI_SVF_ANCHOR",
    "SD_SI_PREV_ACTIVE",
    "SD_SI_FRESH_TICK",
    "SD_SI_HAS_GPCB",
    "SD_SI_HAS_PREV_R",
    "SD_SI_BLK_IDX",
    "SD_SI_BLK_EXP",
    "SD_SI_BLK_FRESH",
    "SD_SI_STFT_WRITE",
    "SD_SI_STFT_COUNT",
    "SD_GF_TOTAL_TIME",
    "SD_GF_BIN_ACCUM_DT",
    "SD_GF_HIP_WALK_SUM",
    "SD_GF_FENCE_EX0",
    "SD_GF_FENCE_EX1",
    "SD_GF_FENCE_EX2",
    "SD_GI_HIP5_WRITE",
    "SD_GI_HIP5_COUNT",
    "SD_GI_HIPW_IDX",
    "SD_GI_HIPW_COUNT",
    "SD_GI_HIPW_ACTIVE",
    "SD_GI_FENCE_ARMED",
    "SD_GI_FENCE_LOCKED",
    "SD_GI_SEATED_ACTIVE",
    "SD_GI_OPT_MASK",
    "SD_U8_ENABLED",
    "SD_U8_FENCE_EN",
    "SD_U8_PAUSED_TRACKING",
    "SD_U8_PAUSED_CALIB",
    "SD_U8_STAGGER",
    "SD_U8_LAST_ENABLED",
    "SeatedDriftState",
    "make_seated_drift_state",
    "_radix2_fft_inplace_njit",
    "_compute_stft_njit",
    "seated_drift_step_njit",
    "seated_drift_feed_svf_njit",
    "seated_drift_reset_transient_njit",
    "seated_drift_schur_reset_njit",
    "seated_drift_reset_full_njit",
    "seated_drift_on_yaw_reset_njit",
    "seated_drift_on_mounting_reset_njit",
    "seated_drift_on_recenter_shift_njit",
    "seated_drift_set_paused_tracking_njit",
    "seated_drift_set_paused_calib_njit",
    "seated_drift_on_unpause_tracking_njit",
    "SeatedDriftTelemetry",
    "SeatedLyingDriftEstimator",
    "get_sd_cfunc_addr",
]


# ---------------------------------------------------------------------------
# Lazy @cfunc(cache=True) C-ABI seam (zero eager compile at import time)
# ---------------------------------------------------------------------------

import threading as _seam_threading
from numba import carray as _seam_carray
from shark_py.shark.seam_abi import (
    ABI_AHR_B_SD_FRESH as _SD_ABI_B_FRESH,
    ABI_AHR_SD_ACC as _SD_ABI_ACC,
    ABI_AHR_SD_CUR as _SD_ABI_CUR,
    ABI_AHR_SD_DELTA as _SD_ABI_DELTA,
    ABI_AHR_SD_QW as _SD_ABI_QW,
    ABI_AHR_SD_QX as _SD_ABI_QX,
    ABI_AHR_SD_QY as _SD_ABI_QY,
    ABI_AHR_SD_QZ as _SD_ABI_QZ,
    ABI_AHR_SD_UPY as _SD_ABI_UPY,
    ABI_AHR_SD_YAW as _SD_ABI_YAW,
    SD_OP_STEP as _SD_OP_STEP,
    SD_PTR_AHR_B9 as _SD_P_B9,
    SD_PTR_AHR_SCRATCH_SD as _SD_P_SCRATCH_SD,
    SIG_SEAM as _SD_SIG_SEAM,
    int_to_voidptr as _seam_i2p,
)


def _sd_cfunc_entry(ptrs, iargs, fargs):
    sd = SeatedDriftState(
        _seam_carray(_seam_i2p(ptrs[0]), (9, 4, 25), np.float64),
        _seam_carray(_seam_i2p(ptrs[1]), (9, 2, 5), np.float64),
        _seam_carray(_seam_i2p(ptrs[2]), (9, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[3]), (9, 16), np.float64),
        _seam_carray(_seam_i2p(ptrs[4]), (9, 15), np.int64),
        _seam_carray(_seam_i2p(ptrs[5]), (9, 18), np.float64),
        _seam_carray(_seam_i2p(ptrs[6]), (6,), np.float64),
        _seam_carray(_seam_i2p(ptrs[7]), (9,), np.int64),
        _seam_carray(_seam_i2p(ptrs[8]), (150,), np.float64),
        _seam_carray(_seam_i2p(ptrs[9]), (125,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[10]), (9, 125, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[11]), (9, 1500), np.float64),
        _seam_carray(_seam_i2p(ptrs[12]), (2048,), np.float64),
        _seam_carray(_seam_i2p(ptrs[13]), (2048,), np.float64),
        _seam_carray(_seam_i2p(ptrs[14]), (1024,), np.float64),
        _seam_carray(_seam_i2p(ptrs[15]), (1024,), np.float64),
        _seam_carray(_seam_i2p(ptrs[16]), (2048,), np.int32),
        _seam_carray(_seam_i2p(ptrs[17]), (1500,), np.float64),
        _seam_carray(_seam_i2p(ptrs[18]), (1500,), np.float64),
        _seam_carray(_seam_i2p(ptrs[19]), (1500,), np.float64),
        _seam_carray(_seam_i2p(ptrs[20]), (25,), np.float64),
        _seam_carray(_seam_i2p(ptrs[21]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[22]), (9,), np.uint8),
    )
    if iargs[0] == _SD_OP_STEP:
        sc = _seam_carray(_seam_i2p(ptrs[_SD_P_SCRATCH_SD]), (9, 9), np.float64)
        b9 = _seam_carray(_seam_i2p(ptrs[_SD_P_B9]), (8, 9), np.bool_)
        seated_drift_step_njit(
            sd, fargs[0], iargs[1] != 0, iargs[2] != 0, iargs[3] != 0, iargs[4] != 0, iargs[5],
            sc[_SD_ABI_QX], sc[_SD_ABI_QY], sc[_SD_ABI_QZ], sc[_SD_ABI_QW],
            sc[_SD_ABI_ACC], b9[_SD_ABI_B_FRESH], sc[_SD_ABI_YAW], sc[_SD_ABI_UPY],
            sc[_SD_ABI_CUR], sc[_SD_ABI_DELTA],
        )
        return 0
    return -1


_SD_CFUNC = None
_SD_CFUNC_LOCK = _seam_threading.Lock()


def get_sd_cfunc_addr() -> int:
    """Lazily compile/load the SeatedLyingDrift @cfunc seam and return its native C address."""
    global _SD_CFUNC
    from numba.core import config as _nb_config
    if _nb_config.DISABLE_JIT:
        return 0
    cf = _SD_CFUNC
    if cf is None:
        with _SD_CFUNC_LOCK:
            cf = _SD_CFUNC
            if cf is None:
                from numba import cfunc as _nb_cfunc
                cf = _nb_cfunc(_SD_SIG_SEAM, nopython=True, cache=True)(_sd_cfunc_entry)
                _SD_CFUNC = cf
    return int(cf.address)
