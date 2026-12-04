"""Full-rate (200 Hz) zero-phase mounting-invariant proportions & guarded 3-DOF arm calibrator.
Mirrors SlimeVR-Server PhysicsProportionsCalibrator.kt (0b6adc1a4) with [w, x, y, z] quats and @njit(nogil=True, cache=True)."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from enum import Enum
import math, threading, time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
from numba import njit
from shark_py.shark.ik_capture_buffer import IkCaptureBuffer, IkSkeletonCaptureHelper
from shark_py.shark.ik_math import solve_spd_cholesky, zp_filtfilt_exact, zp_filtfilt_quat, zp_svf4_and_accel
from shark_py.slimevr.human_skeleton import HumanSkeleton, OFFSET_DEFAULTS, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import Quaternion, clamp, f32, mat3_to_q_s, qto_mat3_s
from shark_py.slimevr.tracker import ArmsResetModes, NUM_IMUS

RAD_TO_DEG, DEG_TO_RAD, _ZETA_CRIT = 180.0 / math.pi, math.pi / 180.0, 0.7071067811865476
class ProportionsStatus(Enum): RAW_DEFAULT = "RAW_DEFAULT"; HEIGHT_SCALED_ONLY = "HEIGHT_SCALED_ONLY"; CALIBRATED = "CALIBRATED"
class CaptureState(Enum): IDLE = "IDLE"; CAPTURING = "CAPTURING"; SOLVED = "SOLVED"; ERROR = "ERROR"
@dataclass(frozen=True, slots=True)
class DetectorResult: status: ProportionsStatus; maxDiffRawCm: float; maxDiffScaledCm: float; currentHeightCm: float
@dataclass(frozen=True, slots=True)
class OffsetDiff: key: str; oldCm: float; proposedCm: float; deltaCm: float
@dataclass(frozen=True, slots=True)
class CalibrationProposal:
    ok: bool; message: str; hmdHeightCm: float; eyeHeightCm: float; estimatedFullHeightCm: float
    footSlideOldCm: float; footSlideNewCm: float; headTurnFrames: int; squatBendFrames: int
    mountingAvailable: bool; mountingAppliedCount: int; mountingTotalCount: int; mountingSkippedParts: List[str]
    mountingMermaidRefined: bool; mountingSummary: str; armsSolved: bool; armFrames: int; armSphereRmsCm: float
    armSummary: str; floorMismatchDetected: bool; estimatedFloorOffsetCm: float; diffs: List[OffsetDiff]
    proposedMeters: Dict[SkeletonConfigOffsets, float]; solvedStrapWarmStart: Optional[Dict[str, np.ndarray]] = None
    swapCandidates: List[Any] = field(default_factory=list); swapSnrLr: float = 0.0; swapLrConfident: bool = False
@dataclass(frozen=True, slots=True)
class CalibratorSnapshot:
    status: str; captureState: str; maxDiffRawCm: float; maxDiffScaledCm: float; currentHeightCm: float
    eyeHeightCm: float; estimatedFullHeightCm: float; elapsedSec: float; frameCount: int; headTurnFrames: int
    squatBendFrames: int; readyToSolve: bool; proposal: Optional[CalibrationProposal]; errorMessage: Optional[str]

@njit(nogil=True, cache=True)
def _q_wxyz_to_mat3_batch(q: np.ndarray) -> np.ndarray:
    n = q.shape[0]; out = np.empty((n, 9), dtype=np.float64)
    for i in range(n):
        w, x, y, z = q[i, 0], q[i, 1], q[i, 2], q[i, 3]
        if w * w + x * x + y * y + z * z >= 1e-24: qto_mat3_s(w, x, y, z, out[i], 0)
        else: out[i, :] = 0.0; out[i, 0] = out[i, 4] = out[i, 8] = 1.0
    return out.reshape((n, 3, 3))
@njit(nogil=True, cache=True)
def _mat3_to_q_wxyz_batch(mats: np.ndarray) -> np.ndarray:
    n = mats.shape[0]; m2 = np.ascontiguousarray(mats).reshape((n, 9)); out = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        w, x, y, z = mat3_to_q_s(m2[i], 0)
        if w * w + x * x + y * y + z * z < 1e-24: w, x, y, z = 1.0, 0.0, 0.0, 0.0
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = w, x, y, z
    return out
@njit(nogil=True, cache=True)
def _solve_box_qp_5d_njit(h: np.ndarray, g0: np.ndarray, lo: np.ndarray, hi: np.ndarray, d: np.ndarray) -> bool:
    for p in range(5): d[p] = 0.5 * (lo[p] + hi[p]) if lo[p] >= hi[p] - 1e-12 else clamp(0.0, lo[p], hi[p])
    for _ in range(512):
        max_ch = 0.0
        for p in range(5):
            hpp = h[p * 5 + p]
            if lo[p] >= hi[p] - 1e-12 or hpp <= 1e-18: continue
            g = g0[p]
            for q in range(5): g += h[p * 5 + q] * d[q]
            nd = clamp(d[p] - g / hpp, lo[p], hi[p]); max_ch, d[p] = max(max_ch, abs(nd - d[p])), nd
        if max_ch <= 1e-13: break
    return True
@njit(nogil=True, cache=True)
def _arm_despike_njit(cand: np.ndarray, hp_all: np.ndarray, t_n: np.ndarray) -> np.ndarray:
    out = np.empty(cand.size, dtype=np.int64); cnt, has_last, lx, ly, lz, lt = 0, False, 0.0, 0.0, 0.0, -1e9
    for k in range(cand.size):
        i = cand[k]; x, y, z, ti = hp_all[i, 0], hp_all[i, 1], hp_all[i, 2], t_n[i]
        if has_last and (ti - lt) <= 0.40 and math.sqrt((x - lx) ** 2 + (y - ly) ** 2 + (z - lz) ** 2) > max(0.08, 3.8 * max(ti - lt, 0.01)): continue
        out[cnt], lx, ly, lz, lt, has_last = i, x, y, z, ti, True; cnt += 1
    return out[:cnt]
@njit(nogil=True, cache=True)
def _find_bouts_njit(mask: np.ndarray, t_n: np.ndarray, comb_tilt: np.ndarray, min_run: int, max_dur: float):
    n = mask.size; st, en, cnt, i = np.empty(n, np.int64), np.empty(n, np.int64), 0, 0
    while i < n:
        if not mask[i]: i += 1; continue
        a = i; i += 1
        while i < n and mask[i] and (t_n[i] - t_n[i - 1]) <= 0.30: i += 1
        b = i
        if (b - a) >= min_run or ((b - a) >= 5 and (t_n[b - 1] - t_n[a]) >= 0.75):
            cur = a
            while cur < b:
                tgt = t_n[cur] + max_dur
                if t_n[b - 1] <= tgt + 3.0: st[cnt], en[cnt], cnt = cur, b, cnt + 1; break
                k0 = k1 = cur
                while k0 < b and t_n[k0] < tgt - 3.0: k0 += 1
                while k1 < b and t_n[k1] < tgt + 3.0: k1 += 1
                k0, k1 = max(cur + min_run, k0), min(b - min_run, k1)
                if k1 <= k0: st[cnt], en[cnt], cnt = cur, b, cnt + 1; break
                best, bv = k0, comb_tilt[k0]
                for k in range(k0 + 1, k1):
                    if comb_tilt[k] < bv: best, bv = k, comb_tilt[k]
                st[cnt], en[cnt], cnt, cur = cur, best, cnt + 1, best
    return st[:cnt], en[:cnt]

def _med(a: np.ndarray) -> float: return 0.0 if a.size == 0 else float(np.median(a))
def _ss01(x: float) -> float: t = clamp(float(x), 0.0, 1.0); return t * t * (3.0 - 2.0 * t)
def _q4_wxyz(q: Any) -> Tuple[float, float, float, float]: return (float(q.w), float(q.x), float(q.y), float(q.z)) if hasattr(q, "w") else (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
def _sig28_raw_deltas(rh: np.ndarray, ral: np.ndarray) -> np.ndarray:
    rs, h = ral[:, :27].astype(np.float64).reshape((-1, 3, 3, 3)), rh.reshape((-1, 3, 3)); hp, wa, ch = rs[:, 0], rs[:, 1], rs[:, 2]
    ang2 = lambda s, a, b: np.arctan2(s * np.sum(a[:, :, 2] * b[:, :, 1], axis=1), np.sum(a[:, :, 1] * b[:, :, 1], axis=1)) * RAD_TO_DEG
    f_th, f_lu, e_cv = ang2(-1.0, wa, ch), ang2(-1.0, hp, wa), ang2(1.0, ch, h)
    tot, tc, tw, th = f_th + f_lu, np.arctan2(ch[:, 1, 2], ch[:, 1, 1]) * RAD_TO_DEG, np.arctan2(wa[:, 1, 2], wa[:, 1, 1]) * RAD_TO_DEG, np.arctan2(h[:, 1, 2], h[:, 1, 1]) * RAD_TO_DEG
    ss, sp = (lambda u: (c := np.clip(u, 0.0, 1.0)) * c * (3.0 - 2.0 * c)), (lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0))
    wr, ec = 1.0 / (1.0 + np.exp(-np.clip((tot - 28.0) / 7.5, -40.0, 40.0))), sp((tot - 8.0) / 3.0) * 3.0
    return np.column_stack((14.0 * np.tanh(ss((tc - 55.0) / 45.0) * wr * (0.10 * sp(e_cv / 4.0) * 4.0 + 0.14 * sp((th - 30.0) / 4.0) * 4.0) / 14.0) * DEG_TO_RAD, 14.5 * np.tanh(ss((tc - 24.0) / 36.0) * (0.09 * ec * (1.0 - wr) + wr * 0.27 * ec) / 14.5) * DEG_TO_RAD, 5.0 * np.tanh(ss((tw - 22.0) / 36.0) * (0.04 * sp((f_lu - 10.0) / 3.0) * 3.0 + 0.05 * wr * sp((f_lu - 15.0) / 3.0) * 3.0) / 5.0) * DEG_TO_RAD))
def _sym_sv_desc(gram: np.ndarray, dim: int, total_w: float) -> np.ndarray:
    m = 0.5 * ((g := np.asarray(gram, np.float64).reshape((dim, dim)) / max(1e-6, float(total_w))) + g.T)
    try: return np.sqrt(np.maximum(0.0, np.linalg.eigvalsh(m)[::-1])) if np.all(np.isfinite(m)) else np.zeros(dim, np.float64)
    except np.linalg.LinAlgError: return np.zeros(dim, np.float64)
def _rep1_dedup(feats: np.ndarray, bin_rad: float, side_bit: int) -> List[Tuple[int, int]]:
    d = feats.shape[1]; keys = np.bitwise_or.reduce((np.clip(np.floor(feats / bin_rad + 0.5).astype(np.int64), -7, 7) + 7) << np.arange(0, d * 4, 4, dtype=np.int64)[None, :], axis=1) | ((side_bit & 1) << (d * 4))
    groups: Dict[int, List[int]] = {}
    for idx, k in enumerate(keys.tolist()): groups.setdefault(k, []).append(idx)
    return sorted(((lis[0], k) if len(lis) == 1 else (lis[int(np.argmin(np.sum((feats[lis] - np.mean(feats[lis], axis=0)) ** 2, axis=1)))], k) for k, lis in groups.items()), key=lambda pair: pair[0])
def _get_off(hpm: Any, k: SkeletonConfigOffsets) -> float:
    return float(hpm.getOffset(k)) if hasattr(hpm, "getOffset") else (float(hpm.offsets[int(k)]) if hasattr(hpm, "offsets") else (float(hpm[k]) if (isinstance(hpm, Mapping) and k in hpm and hpm[k] is not None) else float(OFFSET_DEFAULTS[int(k)])))
def _skel_9_trackers(skel: Any):
    head, pt, g = getattr(skel, "head_tracker", getattr(skel, "headTracker", None)), getattr(skel, "pos_trackers", None), lambda a: getattr(skel, a, None)
    hip, wa, ch, lt, rt, ls, rs, la, ra = (pt[6], pt[5], (pt[4] or pt[3]), pt[7], pt[8], pt[9], pt[10], pt[15], pt[16]) if pt is not None else (g("hipTracker"), g("waistTracker"), (g("chestTracker") or g("upperChestTracker")), g("leftUpperLegTracker"), g("rightUpperLegTracker"), g("leftLowerLegTracker"), g("rightLowerLegTracker"), g("leftUpperArmTracker"), g("rightUpperArmTracker"))
    return head, [hip or wa, wa if hip is not None else None, ch, lt, rt, ls, rs, la, ra], (hip or wa, wa or hip, ch, lt, rt, ls, rs)
def _foot_pos(idx: Any, side: int, ph: np.ndarray, rh: np.ndarray, ral: np.ndarray, rnk: np.ndarray, rch: np.ndarray, rwa: np.ndarray, l_nk: float, l_hd: float, l_ch: float, l_wa: float, l_hi: float, l_th: float, l_sn: float, w_hip: float, h_ank: float) -> np.ndarray:
    p = ph[idx] + rh[idx, :, 2] * l_hd - rnk[idx] * l_nk - l_ch * rch[idx] - l_wa * rwa[idx] - l_hi * ral[idx, 0, :, 1] + (w_hip * (-0.5 if side == 0 else 0.5)) * ral[idx, 0, :, 0] - l_th * ral[idx, 3 + side, :, 1] - max(0.25, l_sn - h_ank) * ral[idx, 5 + side, :, 1]
    p[:, 1] -= h_ank; return p

class PhysicsProportionsCalibrator:
    """Mounting-invariant full-rate proportions + joint mounting + guarded 3-DOF arm calibrator."""
    ProportionsStatus, CaptureState, DetectorResult, OffsetDiff, CalibrationProposal, CalibratorSnapshot = ProportionsStatus, CaptureState, DetectorResult, OffsetDiff, CalibrationProposal, CalibratorSnapshot
    DEFAULT_HEIGHT_M, EYE_HEIGHT_TO_FULL_RATIO, INITIAL_CAP, MAX_FRAMES, NUM_TRACKERS, RAD_TO_DEG = 1.58, 0.936, 2048, 24_000, NUM_IMUS, RAD_TO_DEG
    MIN_SAMPLE_INTERVAL_NS, HEARTBEAT_INTERVAL_NS, SAMPLE_INTERVAL_NS, STALE_IMU_NS = 5_000_000, 40_000_000, 5_000_000, 100_000_000
    MAX_BOUT_DUR_S, POSE_DIV_BIN_RAD, ARM_DIV_BIN_RAD, ORIENT_FILT_FC_HZ, SVF_FC_HZ, SVF_EDGE_TRIM_S = 18.0, 0.14, 0.16, 4.0, 4.2, 0.35
    GAP_RESET_SEC, SLIP_SNAP_THRESH_MPS2, FLOOR_DAMPER_FC_HZ, HN_MIN_TOTAL_DUR_S, HN_MIN_DY_EXC, DEFAULT_CHEST_SPINE_FRAC = 0.15, 3.5, 1.0, 3.0, 0.05, 0.32 / 0.52
    SCALABLE_KEYS = (SkeletonConfigOffsets.NECK, SkeletonConfigOffsets.UPPER_CHEST, SkeletonConfigOffsets.CHEST, SkeletonConfigOffsets.WAIST, SkeletonConfigOffsets.HIP, SkeletonConfigOffsets.UPPER_LEG, SkeletonConfigOffsets.LOWER_LEG, SkeletonConfigOffsets.UPPER_ARM, SkeletonConfigOffsets.LOWER_ARM)
    FIXED_KEYS, _HEIGHT_KEYS = (SkeletonConfigOffsets.HEAD, SkeletonConfigOffsets.HIPS_WIDTH, SkeletonConfigOffsets.SHOULDERS_WIDTH, SkeletonConfigOffsets.SHOULDERS_DISTANCE), SCALABLE_KEYS[:7]
    @classmethod
    def detectStatus(cls, hpm: Any) -> DetectorResult:
        h_m = sum(_get_off(hpm, k) for k in cls._HEIGHT_KEYS); sc = (h_m / cls.DEFAULT_HEIGHT_M) if cls.DEFAULT_HEIGHT_M > 0.1 else 1.0
        mr = max(abs(_get_off(hpm, k) - float(OFFSET_DEFAULTS[int(k)])) * 100.0 for k in cls.SCALABLE_KEYS + cls.FIXED_KEYS)
        ms = max(max(abs(_get_off(hpm, k) - float(OFFSET_DEFAULTS[int(k)]) * sc) * 100.0 for k in cls.SCALABLE_KEYS), max(abs(_get_off(hpm, k) - float(OFFSET_DEFAULTS[int(k)])) * 100.0 for k in cls.FIXED_KEYS))
        return DetectorResult(ProportionsStatus.RAW_DEFAULT if mr < 0.3 else (ProportionsStatus.HEIGHT_SCALED_ONLY if ms < 0.8 else ProportionsStatus.CALIBRATED), mr, ms, h_m * 100.0)
    detectStatusFromMap = detect_status = detectStatus
    @classmethod
    def estimateFloorCorrectedHeightScale(cls, phYStand: float, yFloorM: float = 0.0) -> float: m = float(phYStand) - float(yFloorM); return (m / cls.DEFAULT_HEIGHT_M) if (cls.DEFAULT_HEIGHT_M > 0.1 and m > 0.1) else 1.0
    @staticmethod
    def solveSymmetricLinearSystem(aFlat: np.ndarray, b: np.ndarray, dim: int, xOut: np.ndarray) -> bool: d = int(dim); return bool(solve_spd_cholesky(d, np.asarray(aFlat, np.float64).ravel(), np.asarray(b, np.float64).ravel(), xOut, np.empty(d * d), 1e-18))
    @classmethod
    def solveBoxQp5D(cls, hFlat: np.ndarray, g0: np.ndarray, lo: np.ndarray, hi: np.ndarray, dOut: np.ndarray, *_u: Any, **_kw: Any) -> bool: return bool(_solve_box_qp_5d_njit(np.asarray(hFlat, np.float64).ravel(), np.asarray(g0, np.float64), np.asarray(lo, np.float64), np.asarray(hi, np.float64), dOut))
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.capBuf = IkCaptureBuffer(k_slots=self.NUM_TRACKERS, use_bitmasks=True, track_fresh_mask=True, include_hand_rot_and_reset=True, initial_cap=self.INITIAL_CAP, max_frames=self.MAX_FRAMES)
        self.captureHelper, self.armsResetModes = IkSkeletonCaptureHelper(self.NUM_TRACKERS), [ArmsResetModes.BACK] * self.NUM_TRACKERS
        self._cur_m, self._prev_m, self._ref_m, self._cur_h, self._prev_h = np.zeros((9, 9)), np.zeros((9, 9)), np.zeros((9, 9)), np.zeros(9), np.zeros(9)
        self.hasLivePrev = self.hasLiveRawRef = False; self.prevLiveTSec, self.startNs, self.directSampleStride, self.directSampleIndex = 0.0, 0, 1, 0
        self.captureState, self.lastProposal, self.lastError, self._pendingMountingOutcome, self.liveHeadTurnFrames, self.liveSquatBendFrames = CaptureState.IDLE, None, None, None, 0, 0
    def _release_capture_frames(self) -> None:
        self.capBuf.release(); self.captureHelper.reset_timing(); self.directSampleStride, self.directSampleIndex, self.hasLivePrev, self.hasLiveRawRef, self.prevLiveTSec = 1, 0, False, False, 0.0
    def startCapture(self) -> None:
        with self._lock:
            self._release_capture_frames(); self.capBuf.ensure_allocated(); self.armsResetModes = [ArmsResetModes.BACK] * self.NUM_TRACKERS
            self._pendingMountingOutcome = self.lastProposal = self.lastError = None; self.startNs = self.liveHeadTurnFrames = self.liveSquatBendFrames = 0; self.captureState = CaptureState.CAPTURING
    def cancelCapture(self) -> None:
        with self._lock: self._release_capture_frames(); self._pendingMountingOutcome = self.lastProposal = self.lastError = None; self.captureState = CaptureState.IDLE

    def captureTickFromSkeleton(self, skeleton: Any, nowNs: Optional[int] = None) -> None:
        now_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        with self._lock:
            if self.captureState != CaptureState.CAPTURING: return
            head, t9, req = _skel_9_trackers(skeleton)
            if head is None or not (getattr(head, "send_data", False) and getattr(head, "has_pos", False) and getattr(head, "has_rot", False)) or any(x is None for x in req): return
            if not self.captureHelper.capture_tick_from_skeleton(skeleton, now_ns, self.capBuf, t_sec=0.0 if self.startNs == 0 else (now_ns - self.startNs) * 1e-9, trackers=t9, require_finite=False, absent_need_reset=False): return
            if self.startNs == 0: self.startNs = now_ns
            idx = self.capBuf.count - 1; cm, qr_row = int(self.capBuf.conn_mask[idx]), self.capBuf.q_raw[idx]
            for k in range(self.NUM_TRACKERS):
                if (cm & (1 << k)) != 0:
                    if t9[k] is not None: self.armsResetModes[k] = getattr(t9[k], "arms_reset_mode", ArmsResetModes.BACK)
                    qto_mat3_s(*qr_row[k, :4], self._cur_m[k], 0)
                elif k < 7 and req[k] is not None and getattr(req[k], "send_data", False): qto_mat3_s(*req[k].raw_rot[:4], self._cur_m[k], 0)
                else: self._cur_m[k, :] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            qto_mat3_s(*self.capBuf.hmd_rot[idx, :4], self._cur_h, 0); self._update_live_counters(float(self.capBuf.t_sec[idx]))
    def addDirectSampleV2(self, tS: float, connectedMask: int, phX: float, phY: float, phZ: float, qH: Any, qRaw9x4: np.ndarray, aRaw9x3: Optional[np.ndarray] = None, freshMask: Optional[int] = None, hasHandL: bool = False, handPosL: Optional[Sequence[float]] = None, qHandL: Any = Quaternion.IDENTITY, handRawNeedResetL: bool = True, hasHandR: bool = False, handPosR: Optional[Sequence[float]] = None, qHandR: Any = Quaternion.IDENTITY, handRawNeedResetR: bool = True, armsMode: ArmsResetModes = ArmsResetModes.BACK, hasHandRotL: Optional[bool] = None, hasHandRotR: Optional[bool] = None) -> None:
        with self._lock:
            self.captureState, seq, self.directSampleIndex = CaptureState.CAPTURING, self.directSampleIndex, self.directSampleIndex + 1
            if self.directSampleStride > 1 and (seq & (self.directSampleStride - 1)) != 0: return
            self.capBuf.ensure_allocated()
            if self.capBuf.count >= self.MAX_FRAMES:
                self.capBuf.compact_half_in_place(); self.directSampleStride = min(1024, self.directSampleStride << 1)
                if (seq & (self.directSampleStride - 1)) != 0: return
            q9, a9 = np.asarray(qRaw9x4, np.float64).reshape((9, 4)), (np.zeros((9, 3)) if aRaw9x3 is None else np.asarray(aRaw9x3, np.float64).reshape((9, 3)))
            qh4, ql4, qr4, id4, nid = np.array(_q4_wxyz(qH)), np.array(_q4_wxyz(qHandL)), np.array(_q4_wxyz(qHandR)), np.array((1.0, 0.0, 0.0, 0.0)), (lambda q: abs(q[1]) > 1e-4 or abs(q[2]) > 1e-4 or abs(q[3]) > 1e-4 or abs(abs(q[0]) - 1.0) > 1e-4)
            hr_l, hr_r = hasHandL and (nid(ql4) if hasHandRotL is None else bool(hasHandRotL)), hasHandR and (nid(qr4) if hasHandRotR is None else bool(hasHandRotR))
            for k in range(9):
                if (connectedMask & (1 << k)) != 0: self.armsResetModes[k] = armsMode; qto_mat3_s(*q9[k, :4], self._cur_m[k], 0)
                else: self._cur_m[k, :] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            qto_mat3_s(*qh4, self._cur_h, 0); self.capBuf.append_frame(float(tS), np.array((phX, phY, phZ)), qh4, q9, a9, conn_mask=int(connectedMask), fresh_mask=int(connectedMask if freshMask is None else freshMask), has_l=bool(hasHandL), hand_pos_l=np.asarray(handPosL if (hasHandL and handPosL is not None) else (0.0, 0.0, 0.0)), has_rot_l=hr_l, hand_rot_l=ql4 if hr_l else id4, need_rst_l=bool(handRawNeedResetL), has_r=bool(hasHandR), hand_pos_r=np.asarray(handPosR if (hasHandR and handPosR is not None) else (0.0, 0.0, 0.0)), has_rot_r=hr_r, hand_rot_r=qr4 if hr_r else id4, need_rst_r=bool(handRawNeedResetR)); self._update_live_counters(float(tS))
    def _update_live_counters(self, t_s: float) -> None:
        if not self.hasLivePrev: self._prev_m[:], self._prev_h[:], self.prevLiveTSec, self.hasLivePrev = self._cur_m, self._cur_h, t_s, True; return
        dt = max(t_s - self.prevLiveTSec, 1e-3); ang = lambda a, b: math.acos(clamp((float(np.dot(a, b)) - 1.0) * 0.5, -1.0, 1.0)) * RAD_TO_DEG / dt
        wh, wc, whip, wlt, wrt = ang(self._prev_h, self._cur_h), ang(self._prev_m[2], self._cur_m[2]), ang(self._prev_m[0], self._cur_m[0]), ang(self._prev_m[3], self._cur_m[3]), ang(self._prev_m[4], self._cur_m[4])
        if (not self.hasLiveRawRef) and max(wh, wc, whip, wlt, wrt) < 15.0: self._ref_m[:], self.hasLiveRawRef = self._cur_m, True
        ct = lambda k: clamp(float(np.dot(self._cur_m[k, 3:6], self._ref_m[k, 3:6])) if self.hasLiveRawRef else float(self._cur_m[k, 4]), -1.0, 1.0)
        uc, uh, ult, urt, uls, urs = ct(2), ct(0), ct(3), ct(4), ct(5), ct(6)
        if uc > 0.92 and ult > 0.92 and urt > 0.92 and wh > 25.0 and wc < 15.0 and whip < 12.0: self.liveHeadTurnFrames += 1
        if (uc < 0.94 or ult < 0.94 or urt < 0.94) and uh > -0.25 and uls > 0.45 and urs > 0.45: self.liveSquatBendFrames += 1
        self._prev_m[:], self._prev_h[:], self.prevLiveTSec = self._cur_m, self._cur_h, t_s

    def stopAndSolve(self, hpm: Any, yFloorM: float = 0.0, uNomPriors: Optional[Sequence[np.ndarray]] = None, usingLearnedU: bool = False) -> CalibrationProposal:
        with self._lock:
            if self.captureState != CaptureState.CAPTURING: return self.lastProposal if self.lastProposal is not None else self._fail_solve(self.lastError or "Proportions capture is not active.", keep_state=True)
            self._pendingMountingOutcome, n, t, b = None, self.capBuf.count, self.capBuf.t_sec, self.capBuf
            if n < 60 or t is None or (float(t[n - 1]) - float(t[0])) < 2.3: return self._fail_solve(f"Not enough frames captured ({n}). Record at least 5 seconds of standing, head turns, and squats/bends.")
            args = (n, *(getattr(b, k)[:n].copy() for k in ("t_sec", "hmd_pos", "hmd_rot", "conn_mask", "fresh_mask", "q_raw", "a_raw", "has_hand_l", "has_hand_rot_l", "hand_pos_l", "hand_rot_l", "hand_need_reset_l", "has_hand_r", "has_hand_rot_r", "hand_pos_r", "hand_rot_r", "hand_need_reset_r")), list(self.armsResetModes))
            hc, sc = self.liveHeadTurnFrames, self.liveSquatBendFrames; self._release_capture_frames()
            return self.solveFromCanonicalArrays(*args, hpm=hpm, yFloorM=yFloorM, uNomPriors=uNomPriors, usingLearnedU=usingLearnedU, liveHeadTurnCount=hc, liveSquatBendCount=sc, runAssignedSwaps=True)
    def solveFromCanonicalArrays(self, nFrames: int, tSec: np.ndarray, hmdPosArr: np.ndarray, hmdRotArr: np.ndarray, connMaskArr: np.ndarray, freshMaskArr: np.ndarray, qRawArr: np.ndarray, aRawArr: np.ndarray, hasHandLArr: np.ndarray, hasHandRotLArr: np.ndarray, handPosLArr: np.ndarray, handRotLArr: np.ndarray, handNeedRstLArr: np.ndarray, hasHandRArr: np.ndarray, hasHandRotRArr: np.ndarray, handPosRArr: np.ndarray, handRotRArr: np.ndarray, handNeedRstRArr: np.ndarray, armsCopy: Sequence[ArmsResetModes], hpm: Any, yFloorM: float = 0.0, uNomPriors: Optional[Sequence[np.ndarray]] = None, usingLearnedU: bool = False, liveHeadTurnCount: Optional[int] = None, liveSquatBendCount: Optional[int] = None, runAssignedSwaps: bool = True) -> CalibrationProposal:
        with self._lock:
            self._pendingMountingOutcome, n = None, int(nFrames); self.liveHeadTurnFrames, self.liveSquatBendFrames = (self.liveHeadTurnFrames if liveHeadTurnCount is None else int(liveHeadTurnCount)), (self.liveSquatBendFrames if liveSquatBendCount is None else int(liveSquatBendCount))
            t, clean, fl = np.asarray(tSec, np.float64).ravel()[:n], False, lambda a, dt, k=1: np.asarray(a, dt).ravel()[: n * k]
            if n < 60 or (float(t[n - 1]) - float(t[0])) < 2.3: return self._fail_solve(f"Not enough frames captured ({n}). Record at least 5 seconds of standing, head turns, and squats/bends.")
            try:
                hp, hr, cm, fm, qr, ar = fl(hmdPosArr, np.float32, 3), fl(hmdRotArr, np.float32, 4), fl(connMaskArr, np.int32), fl(freshMaskArr, np.int32), fl(qRawArr, np.float32, 36), fl(aRawArr, np.float32, 27)
                hhl, hhrl, hpl, hrl, hnl = fl(hasHandLArr, bool), fl(hasHandRotLArr, bool), fl(handPosLArr, np.float32, 3), fl(handRotLArr, np.float32, 4), fl(handNeedRstLArr, bool)
                hhr, hhrr, hpr, hrr, hnr = fl(hasHandRArr, bool), fl(hasHandRotRArr, bool), fl(handPosRArr, np.float32, 3), fl(handRotRArr, np.float32, 4), fl(handNeedRstRArr, bool)
                prop, mnt = self._solve_core(n, t, hp, hr, cm, fm, qr, ar, hhl, hhrl, hpl, hrl, hnl, hhr, hhrr, hpr, hrr, hnr, armsCopy, hpm, float(yFloorM), uNomPriors, bool(usingLearnedU), self.liveSquatBendFrames)
                if not prop.ok: clean = True; return prop
                if runAssignedSwaps and mnt is not None and mnt.valid:
                    vbits, a3 = cm & fm, ar.reshape((n, 9, 3)); acc_m = sum((1 << k) for k in range(9) if np.any(b := (vbits & (1 << k)) != 0) and np.any(f := np.isfinite(a3[b, k])) and float(np.max(np.abs(a3[b, k])[f])) >= 0.05)
                    try:
                        from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId
                        se = BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed(n=n, tSec=t, ph=hp, hmdRot=hr, connMask=cm, freshMask=(fm & acc_m).astype(np.int32), qRaw=qr, aRaw=ar, hasHandL=hhl, handPosL=hpl, hasHandR=hhr, handPosR=hpr, yFloorM=float(yFloorM))
                        if (aid := getattr(se, "autoId", None) if se is not None else None) is not None: prop = replace(prop, swapCandidates=list(getattr(aid, "swapCandidates", [])), swapSnrLr=float(getattr(aid, "snrLr", 0.0)), swapLrConfident=bool(getattr(aid, "lrConfident", False)))
                    except ImportError: pass
                self._pendingMountingOutcome, self.lastProposal, self.captureState, self.lastError, clean = mnt, prop, CaptureState.SOLVED, None, True; return prop
            finally:
                if not clean and self.captureState == CaptureState.CAPTURING: self.captureState, self.lastError, self._pendingMountingOutcome = CaptureState.ERROR, self.lastError or "Proportions calibration failed unexpectedly.", None
                self._release_capture_frames()
    def _solve_core(self, n: int, t: np.ndarray, hp, hr, cm, fm, qr, ar, hhl, hhrl, hpl, hrl, hnl, hhr, hhrr, hpr, hrr, hnr, armsCopy, hpm: Any, y_floor: float, u_priors, use_u: bool, live_sq: int):
        from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
        ph_sm, qh_sm, q_sm, cm_or = np.zeros(n * 3), np.zeros(n * 4), np.zeros(n * 36, np.float32), (int(np.bitwise_or.reduce(cm)) if n > 0 else 0)
        out = ContinuousMountingCalibrator.solveBatchWithSmartStand(nTotal=n, tSec=t, connMask=cm, qRaw=qr, aRaw=ar, hmdPos=hp, hmdRot=hr, connCopy=np.array([(cm_or & (1 << k)) != 0 for k in range(9)], bool), armsCopy=armsCopy, hasHandL=hhl, handPosL=hpl, hasHandR=hhr, handPosR=hpr, uNomPriors=u_priors, usingLearnedU=use_u, outFilteredHmdPos=ph_sm, outFilteredHmdRot=qh_sm, outFilteredQRaw=q_sm)
        has_wa = bool(out.connected[1]); t_conf = int(bool(out.confident[0])) + int((not has_wa) or bool(out.confident[1])) + int(bool(out.confident[2]))
        bends_ok = (t_conf == 3) and max(float(out.peakTiltDeg[2]), float(out.peakTiltDeg[1]) if has_wa else 0.0) >= 35.0 and max(float(out.peakTiltDeg[3]), float(out.peakTiltDeg[4])) < 25.0
        if not out.valid or t_conf < 3 or ((int(bool(out.confident[3])) + int(bool(out.confident[4]))) < 2 and not bends_ok): return self._fail_solve(f"Mounting not observable cleanly ({out.result.summary}); stand still upright briefly then do clear squats or bends."), None
        r_al, r_h = self._align_mounting(n, cm, q_sm, out), _q_wxyz_to_mat3_batch(qh_sm.reshape((n, 4))).reshape(n * 9)
        slip_bad, st_bef, O = self.computeZpSvf4BellyPinchMask(n, t, ar, r_al, out, u_priors), self.detectStatus(hpm).status, SkeletonConfigOffsets
        cur = {k: _get_off(hpm, k) for k in (O.HEAD, O.NECK, O.UPPER_CHEST, O.CHEST, O.WAIST, O.HIP, O.UPPER_LEG, O.LOWER_LEG, O.HIPS_WIDTH, O.SHOULDERS_DISTANCE, O.SHOULDERS_WIDTH, O.UPPER_ARM, O.LOWER_ARM, O.HAND_Y, O.HAND_Z)}
        s_nk, s_hd, n_hd = self.solveHeadNeckClean(n, t, ph_sm, r_h, r_al, cur[O.NECK], cur[O.HEAD], cur[O.UPPER_CHEST] + cur[O.CHEST] + cur[O.WAIST] + cur[O.HIP])
        lb, lb_err = self._run_lower_body(n, t, ph_sm, r_h, r_al, fm, slip_bad, out, has_wa, st_bef, cur[O.UPPER_CHEST], cur[O.CHEST], cur[O.WAIST], cur[O.HIP], cur[O.UPPER_LEG], cur[O.LOWER_LEG], cur[O.HIPS_WIDTH], s_nk, s_hd, n_hd, y_floor)
        if lb is None: return lb_err, None
        l_wa, new_uch, new_ch, l_th, l_sn, w_hip, eye_m, eye_cm, full_cm, fl_mis, fl_off, hmd_cm, sl_old, sl_new, sv3_2, bends_only = lb
        sh_w_init = cur[O.SHOULDERS_WIDTH] if (st_bef == ProportionsStatus.CALIBRATED and cur[O.SHOULDERS_WIDTH] > 1e-4) else clamp(float(OFFSET_DEFAULTS[int(O.SHOULDERS_WIDTH)]) * (eye_m / self.DEFAULT_HEIGHT_M), 0.24, 0.48)
        arm_ok, ua_cm, la_cm, sd_cm, _, arm_rms, arm_n, arm_sum = self.solveArmsGuarded(n, t, ph_sm, r_h, r_al, fm, hhl, hhrl, hpl, hrl, hnl, hhr, hhrr, hpr, hrr, hnr, out, s_nk, s_hd, sh_w_init, cur[O.SHOULDERS_DISTANCE], cur[O.UPPER_ARM], cur[O.LOWER_ARM], cur[O.HAND_Y], cur[O.HAND_Z], 0.95 * max(1.0, eye_m / self.DEFAULT_HEIGHT_M))
        pm: Dict[SkeletonConfigOffsets, float] = {O.HEAD: f32(s_hd), O.NECK: f32(s_nk), O.UPPER_CHEST: f32(new_uch), O.CHEST: f32(new_ch), O.WAIST: f32(l_wa), O.UPPER_LEG: f32(l_th), O.LOWER_LEG: f32(l_sn), O.HIPS_WIDTH: f32(w_hip)}
        mk = lambda key, old, new: OffsetDiff(key, old * 100.0, new * 100.0, (new - old) * 100.0)
        diffs = [mk(nm, cur[k], v) for nm, k, v in (("headShift", O.HEAD, s_hd), ("neckLength", O.NECK, s_nk), ("upperChestLength", O.UPPER_CHEST, new_uch), ("chestLength", O.CHEST, new_ch), ("waistLength", O.WAIST, l_wa), ("upperLegLength", O.UPPER_LEG, l_th), ("lowerLegLength", O.LOWER_LEG, l_sn), ("hipsWidth", O.HIPS_WIDTH, w_hip))]
        if arm_ok:
            ua_m, la_m, sd_m = ua_cm / 100.0, la_cm / 100.0, sd_cm / 100.0; pm[O.UPPER_ARM], pm[O.LOWER_ARM], pm[O.SHOULDERS_DISTANCE] = f32(ua_m), f32(la_m), f32(sd_m)
            diffs += [mk("upperArmLength", cur[O.UPPER_ARM], ua_m), mk("lowerArmLength", cur[O.LOWER_ARM], la_m), mk("shouldersDistance", cur[O.SHOULDERS_DISTANCE], sd_m)]
            if st_bef != ProportionsStatus.CALIBRATED and abs(sh_w_init - cur[O.SHOULDERS_WIDTH]) > 1e-4: pm[O.SHOULDERS_WIDTH] = f32(sh_w_init); diffs.append(mk("shouldersWidth", cur[O.SHOULDERS_WIDTH], sh_w_init))
        warm, m_avail = self._solve_warm_start(n, t, fm, ar, r_al, out, new_uch, new_ch, l_wa, cur[O.HIP], l_th, l_sn, ua_cm / 100.0 if arm_ok else cur[O.UPPER_ARM], w_hip, float(pm.get(O.SHOULDERS_WIDTH, cur[O.SHOULDERS_WIDTH]))), bool(out.valid and out.result.appliedCount > 0)
        msg = f"Solved from {n} frames (headTurns={n_hd}, squats/bends={live_sq}" + (", bends-only legs anchored" if bends_only else "") + (f", mounting={int(out.result.appliedCount)}/{int(out.result.totalCount)}" if m_avail else "") + (f", arms={ua_cm:.1f}/{la_cm:.1f} cm" if arm_ok else "") + f", sv3[2]={sv3_2:.1f})"
        return CalibrationProposal(True, msg, hmd_cm, eye_cm, full_cm, sl_old, sl_new, n_hd, live_sq, m_avail, int(out.result.appliedCount), int(out.result.totalCount), list(out.result.skippedParts), bool(out.mermaidRefined), str(out.result.summary), arm_ok, arm_n, arm_rms, arm_sum, fl_mis, fl_off * 100.0, diffs, pm, warm, []), out
    def _solve_warm_start(self, n: int, t, fm, ar, r_al, out, uch, ch, wa, hip, th, sn, ua, hw, sw_m) -> Optional[Dict[str, np.ndarray]]:
        if not out.valid: return None
        a3 = ar.reshape((n, 9, 3)); s_max = np.array([float(np.max(np.abs(a3[b, k])[f])) if (out.confident[k] and np.any(b := (fm & (1 << k)) != 0) and np.any(f := np.isfinite(a3[b, k]))) else 0.0 for k in range(9)], np.float32)
        if float(np.max(s_max)) < 0.05: return None
        conf_m, psi = sum((1 << k) for k in range(9) if out.confident[k] and float(s_max[k]) >= 0.05), np.array([float(out.hmdYawStandRad) + (float(out.phiRad[k]) if out.confident[k] else 0.0) for k in range(9)])
        cos_w, sin_w, wfm, r9 = np.cos(psi), np.sin(psi), (fm & conf_m).astype(np.int32), r_al.reshape((n, 9, 9))
        def _ext(k: int, out_r: np.ndarray, out_a: np.ndarray, out_f: np.ndarray) -> None:
            ak, rk = a3[:, k].astype(np.float64), r9[:, k].astype(np.float64); ok = ((wfm & (1 << k)) != 0) & np.all(np.isfinite(ak), axis=1) & np.all(np.isfinite(rk), axis=1)
            out_f[:n], oa, orv = ok, out_a[: n * 3].reshape((n, 3)), out_r[: n * 9].reshape((n, 9)); oa[:] = 0.0; orv[:] = 0.0; orv[:, 0] = orv[:, 4] = orv[:, 8] = 1.0
            if np.any(ok): oa[ok, 0], oa[ok, 1], oa[ok, 2], orv[ok] = cos_w[k] * ak[ok, 0] + sin_w[k] * ak[ok, 2], ak[ok, 1], -sin_w[k] * ak[ok, 0] + cos_w[k] * ak[ok, 2], rk[ok]
        try:
            from shark_py.shark import otpe as _otpe
            fn = getattr(_otpe, "solve_batch_zp_svf4_warm_start_streaming", None) or getattr(getattr(_otpe, "OnlineTrackerPositionEstimator", None), "solveBatchZpSvf4WarmStartStreaming", None)
            return None if fn is None else fn(n, t, wfm, _ext, bool(out.connected[1]), bool(out.connected[7]), bool(out.connected[8]), uch, ch, wa, hip, th, sn, ua, hw, sw_m)
        except ImportError: return None
    def _align_mounting(self, n: int, cm: np.ndarray, q_sm: np.ndarray, out: Any) -> np.ndarray:
        right, cw, sw, rs_all = np.zeros((9, 3, 3)), np.zeros(9), np.zeros(9), _q_wxyz_to_mat3_batch(np.array([_q4_wxyz(out.qRawStand[k]) for k in range(9)], np.float64))
        for k in range(9):
            rs_t = rs_all[k].T
            if out.confident[k]: cp, sp, psi = math.cos(-float(out.phiRad[k])), math.sin(-float(out.phiRad[k])), float(out.hmdYawStandRad) + float(out.phiRad[k]); right[k, :, 0], right[k, :, 1], right[k, :, 2] = rs_t[:, 0] * cp - rs_t[:, 2] * sp, rs_t[:, 1], rs_t[:, 0] * sp + rs_t[:, 2] * cp
            else: right[k], psi = rs_t, float(out.hmdYawStandRad)
            cw[k], sw[k] = math.cos(psi), math.sin(psi)
        ov, q_n94 = np.zeros((n, 9, 3, 3), np.float32), q_sm.reshape((n, 9, 4)).astype(np.float64); ov[:, :, 0, 0] = ov[:, :, 1, 1] = ov[:, :, 2, 2] = 1.0
        for k in range(9):
            if np.any(act := (cm & (1 << k)) != 0):
                rm = _q_wxyz_to_mat3_batch(q_n94[act, k]) @ right[k]; ro = np.empty_like(rm)
                ro[:, 0], ro[:, 1], ro[:, 2] = cw[k] * rm[:, 0] + sw[k] * rm[:, 2], rm[:, 1], -sw[k] * rm[:, 0] + cw[k] * rm[:, 2]; ov[act, k] = ro.astype(np.float32)
        if not bool(out.connected[1]):
            h_on, c_on = (cm & 1) != 0, (cm & 4) != 0
            if np.any(both := h_on & c_on):
                qh, qc = _mat3_to_q_wxyz_batch(ov[both, 0].astype(np.float64)), _mat3_to_q_wxyz_batch(ov[both, 2].astype(np.float64))
                ov[both, 1] = _q_wxyz_to_mat3_batch(0.55 * qh + np.where(np.sum(qh * qc, axis=1) < 0.0, -0.45, 0.45)[:, None] * qc).astype(np.float32)
            if np.any(ho := h_on & (~c_on)): ov[ho, 1] = ov[ho, 0]
        return ov.reshape(n * 81)
    def computeZpSvf4BellyPinchMask(self, nFrames: int, tSec: np.ndarray, aRaw: np.ndarray, rAligned: np.ndarray, mountOutcome: Any, uNomPriors: Optional[Sequence[np.ndarray]]) -> np.ndarray:
        n, sb = int(nFrames), np.zeros(int(nFrames), bool)
        if n < 20 or not (mountOutcome.confident[0] and mountOutcome.confident[3] and mountOutcome.confident[4]): return sb
        a3, r9 = aRaw[: n * 27].reshape((n, 9, 3)), rAligned[: n * 81].reshape((n, 9, 9))
        if min(float(np.max(np.abs(a3[:, k]))) for k in (0, 3, 4)) < 0.05: return sb
        def _flt(k: int):
            psi = float(mountOutcome.hmdYawStandRad) + float(mountOutcome.phiRad[k]); cw, sw, ak, af, kf = math.cos(psi), math.sin(psi), a3[:, k].astype(np.float64), np.empty(n * 3), np.empty(n * 9)
            zp_svf4_and_accel(np.column_stack((cw * ak[:, 0] + sw * ak[:, 2], ak[:, 1], -sw * ak[:, 0] + cw * ak[:, 2])).ravel(), n, 3, tSec, self.SVF_FC_HZ, self.GAP_RESET_SEC, af, None)
            zp_svf4_and_accel(np.ascontiguousarray(r9[:, k], np.float64).ravel(), n, 9, tSec, self.SVF_FC_HZ, self.GAP_RESET_SEC, None, kf)
            return af.astype(np.float32).astype(np.float64).reshape((n, 3)), kf.astype(np.float32).astype(np.float64).reshape((n, 3, 3))
        (af_h, kf_h), (af_l, kf_l), (af_r, kf_r), has_u = _flt(0), _flt(3), _flt(4), (uNomPriors is not None and len(uNomPriors) > 3)
        u_l, u_r = (np.asarray(uNomPriors[2], np.float64)[:6] if has_u else np.array((-0.13, -0.02, 0.0, 0.0, 0.21, 0.0))), (np.asarray(uNomPriors[3], np.float64)[:6] if has_u else np.array((0.13, -0.02, 0.0, 0.0, 0.21, 0.0)))
        t = tSec[:n]; val, dt, rl, rr = ((t - t[0]) > self.SVF_EDGE_TRIM_S) & ((t[-1] - t) > self.SVF_EDGE_TRIM_S), np.diff(t), np.zeros(n, np.float32), np.zeros(n)
        val[1:] &= dt <= self.GAP_RESET_SEC; val[:-1] &= dt <= self.GAP_RESET_SEC
        rl[val] = np.linalg.norm((af_h[val] + np.einsum("nij,j->ni", kf_h[val], u_l[:3])) - (af_l[val] + np.einsum("nij,j->ni", kf_l[val], u_l[3:6])), axis=1).astype(np.float32)
        rr[val] = np.linalg.norm((af_h[val] + np.einsum("nij,j->ni", kf_h[val], u_r[:3])) - (af_r[val] + np.einsum("nij,j->ni", kf_r[val], u_r[3:6])), axis=1)
        if (snaps := np.flatnonzero(val & (0.5 * (rl.astype(np.float64) + rr) > self.SLIP_SNAP_THRESH_MPS2))).size == 0: return sb
        evs = [int(snaps[0])]
        for s in snaps[1:].tolist():
            if float(t[s]) - float(t[evs[-1]]) > 1.5: evs.append(s)
        rh, rw = r9[:, 0].astype(np.float64), r9[:, 1].astype(np.float64); hw_deg = np.arccos(np.clip(rh[:, 1] * rw[:, 1] + rh[:, 4] * rw[:, 4] + rh[:, 7] * rw[:, 7], -1.0, 1.0)) * RAD_TO_DEG; out_med, masked = _med(hw_deg), False
        for j in range(len(evs) - 1):
            ta, tb = float(t[evs[j]]), float(t[evs[j + 1]])
            if 1.0 <= (tb - ta) <= 45.0 and np.any(sp := (t >= ta - 0.5) & (t <= tb + 0.5)) and abs(_med(hw_deg[sp]) - out_med) >= 5.0: sb[sp], masked = True, True
        if not masked:
            for ev in evs: sb[np.abs(t - float(t[ev])) <= 1.5] = True
        return sb
    def solveHeadNeckClean(self, n: int, tSec: np.ndarray, ph: np.ndarray, rH: np.ndarray, rAligned: np.ndarray, defaultNeck: float, defaultHeadShift: float, lTorsoEst: float) -> Tuple[float, float, int]:
        if n < 25: return defaultNeck, defaultHeadShift, 0
        t, ph3, rh9, ral = tSec[:n], ph[: n * 3].reshape((n, 3)), rH[: n * 9].reshape((n, 9)), rAligned[: n * 81].reshape((n, 81))
        half, idx = max(1, int(0.075 / clamp(_med(np.maximum(1e-3, np.diff(t))), 0.004, 0.20) + 0.5)), np.arange(n)
        pnx, pnz, i0, i1, dt = ph3[:, 0] + defaultHeadShift * rh9[:, 2] - defaultNeck * rh9[:, 1], ph3[:, 2] + defaultHeadShift * rh9[:, 8] - defaultNeck * rh9[:, 7], np.maximum(0, idx - half), np.minimum(n - 1, idx + half), np.diff(t)
        nk_spd, vstep = np.hypot(pnx[i1] - pnx[i0], pnz[i1] - pnz[i0]) / np.maximum(t[i1] - t[i0], 1e-3), (dt > 0.0) & (dt <= self.GAP_RESET_SEC)
        asp = lambda m9: np.where(vstep, np.arccos(np.clip((np.sum(m9[:-1] * m9[1:], axis=1) - 1.0) * 0.5, -1.0, 1.0)) * RAD_TO_DEG / np.where(vstep, dt, 1.0), 0.0)
        wh, wc, whip, up = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool); wh[1:], wc[1:], whip[1:] = asp(rh9), asp(ral[:, 18:27].astype(np.float64)), asp(ral[:, 0:9].astype(np.float64))
        up[1:] = vstep & np.all(ral[1:, [22, 31, 40]] > np.float32(0.94), axis=1) & (nk_spd[1:] < 0.16 + 0.04 * np.minimum(wh[1:] * DEG_TO_RAD, 4.0)) & (wh[1:] <= 360.0)
        if (matched := np.flatnonzero(up[1:] & (wh[1:] > 25.0) & (wc[1:] < 12.0) & (whip[1:] < 10.0)) + 1).size < 15: return defaultNeck, defaultHeadShift, 0
        bouts, cur = [], [int(matched[0])]
        def _fin(c):
            if c and (float(t[c[-1]]) - float(t[c[0]])) >= 0.65 and (ex := (sr := np.arange(c[0], c[-1] + 1, dtype=np.int64))[up[sr] & (wc[sr] < 16.0)]).size >= 15 and (float(t[ex[-1]]) - float(t[ex[0]])) >= 0.65: bouts.append(ex)
        for k in matched[1:].tolist():
            if float(t[k]) - float(t[cur[-1]]) <= 0.8: cur.append(k)
            else: _fin(cur); cur = [k]
        _fin(cur)
        if not bouts or sum(float(t[b[-1]]) - float(t[b[0]]) for b in bouts) < self.HN_MIN_TOTAL_DUR_S: return defaultNeck, defaultHeadShift, 0
        rh33, r933 = rh9.reshape((n, 3, 3)), ral.reshape((n, 9, 3, 3)).astype(np.float64)
        dr1, dr2, dpt = np.concatenate([rh33[b, :, 1] - np.mean(rh33[b, :, 1], axis=0) for b in bouts]), np.concatenate([rh33[b, :, 2] - np.mean(rh33[b, :, 2], axis=0) for b in bouts]), np.concatenate([(p := ph3[b] - lTorsoEst * (0.57143 * r933[b, 2, :, 1] + 0.35714 * r933[b, 1, :, 1] + 0.07143 * r933[b, 0, :, 1])) - np.mean(p, axis=0) for b in bouts])
        if (tot_n := dr1.shape[0]) == 0 or (float(np.std(dr1[:, 1])) + float(np.std(dr2[:, 1]))) < self.HN_MIN_DY_EXC: return defaultNeck, defaultHeadShift, 0
        c0, c1, yv, h0, h1, w, p0 = dr1.ravel(), dr2.ravel(), -dpt.ravel(), -defaultNeck, defaultHeadShift, np.ones(tot_n * 3), 0.015 * tot_n
        for _ in range(8):
            wc0, wc1 = w * c0, w * c1; a00, a01, a11, b0, b1 = p0 + float(np.dot(wc0, c0)), float(np.dot(wc0, c1)), p0 + float(np.dot(wc1, c1)), p0 * (-defaultNeck) + float(np.dot(wc0, yv)), p0 * defaultHeadShift + float(np.dot(wc1, yv))
            if abs(det := a00 * a11 - a01 * a01) < 1e-12: break
            h0, h1 = clamp((a11 * b0 - a01 * b1) / det, -0.18, -0.03), clamp((-a01 * b0 + a00 * b1) / det, 0.04, 0.20); w = 1.0 / np.sqrt(1.0 + ((c0 * h0 + c1 * h1 - yv) / 0.015) ** 2)
        return -h0, h1, tot_n
    def _run_lower_body(self, n: int, t, ph_sm, r_h, r_al, fm, sb, mnt, has_wa: bool, st_bef, cur_uch, cur_ch, cur_wa, cur_hip, cur_ul, cur_ll, cur_hw, s_nk, s_hd, n_hd: int, y_floor: float):
        frac_ch = clamp((cur_uch + cur_ch) / (cur_uch + cur_ch + cur_wa), 0.48, 0.74) if (st_bef == ProportionsStatus.CALIBRATED and (cur_uch + cur_ch + cur_wa) > 1e-4) else self.DEFAULT_CHEST_SPINE_FRAC
        uch_f, init_p = (clamp(cur_uch / (cur_uch + cur_ch), 0.2, 0.8) if (cur_uch + cur_ch) > 1e-4 else 0.5), np.array((cur_uch + cur_ch + cur_wa, 0.0, cur_ul, cur_ll, cur_hw))
        cur_p, rh9, ral81 = init_p.copy(), r_h.reshape((n, 9)), r_al.reshape((n, 81)); raw_d, rf64 = _sig28_raw_deltas(rh9, ral81), ral81.astype(np.float64)
        m_cos_k = 0.5 * (rf64[:, 28] * rf64[:, 46] + rf64[:, 31] * rf64[:, 49] + rf64[:, 34] * rf64[:, 52] + rf64[:, 37] * rf64[:, 55] + rf64[:, 40] * rf64[:, 58] + rf64[:, 43] * rf64[:, 61])
        up_m = (rh9[:, 4] > 0.97) & np.all(ral81[:, [22, 4, 31, 40, 49, 58]] > np.float32(0.965), axis=1)
        if int(np.count_nonzero(up_m)) < 5: up_m = (rh9[:, 4] > 0.94) & np.all(ral81[:, [22, 4, 31, 40, 49, 58]] > np.float32(0.94), axis=1)
        if int(np.count_nonzero(up_m)) < 5: up_m = np.all(ral81[:, [22, 31, 40]] > np.float32(0.90), axis=1)
        if not np.any(up_m): return None, self._fail_solve("No upright standing pose detected in capture.", headUsed=n_hd)
        ph3, rh33, r933 = ph_sm.reshape((n, 3)), r_h.reshape((n, 3, 3)), rf64.reshape((n, 9, 3, 3))
        ph_y_st, r_nk_c, r_ch_c, r_wa_c, sm_g, d_tau = _med(ph3[up_m, 1]), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n), 1.0 / (2.0 * math.pi * self.FLOOR_DAMPER_FC_HZ)
        def _upd_spine(ch: float) -> None:
            zp_filtfilt_exact(np.where(((ph_y_st - ph3[:, 1]) > clamp(0.25 * ch, 0.35, 0.48)) & (m_cos_k < 0.78), 0.20, 1.0), n, 1, t, d_tau, 1.0, self.GAP_RESET_SEC, sm_g)
            for dst, mat, col in ((r_nk_c, rh33, 0), (r_ch_c, r933[:, 2], 1), (r_wa_c, r933[:, 1], 2)): ang = raw_d[:, col] * sm_g; dst[:] = mat[:, :, 1] * np.cos(ang)[:, None] + mat[:, :, 2] * np.sin(ang)[:, None]
        last_bouts, last_obs, last_sv3, last_bends, last_sh_c, last_sq_c, last_ank = [], [], np.zeros(3), False, 0.0, 0.0, 0.0
        for p_idx in range(2):
            cur_h, prev_ank = s_nk + cur_p[0] + cur_hip + cur_p[2] + cur_p[3], last_ank; _upd_spine(cur_h)
            segs = self._detect_bouts(n, t, ph3, rh33, ral81, r933, r_nk_c, r_ch_c, r_wa_c, fm, sb, up_m, s_nk, s_hd, frac_ch * cur_p[0] + cur_p[1], (1.0 - frac_ch) * cur_p[0] - cur_p[1], cur_hip, cur_p[2], cur_p[3], cur_p[4], last_ank, mnt.confident)
            if not segs or (tot_p := sum(e - s for _, s, e in segs)) < 25: return None, self._fail_solve(f"Not enough planted lower-body stance frames ({0 if not segs else tot_p}). Keep feet planted while squatting/bending.", headUsed=n_hd)
            pres = np.zeros(n, bool); [pres.__setitem__(slice(s, e), True) for _, s, e in segs]; pi = np.flatnonzero(pres)
            ch_d, th_d, sh_d = np.degrees(np.arccos(np.clip(rf64[pi, 22], -1.0, 1.0))), np.degrees(np.arccos(np.clip(np.minimum(ral81[pi, 31], ral81[pi, 40]).astype(np.float64), -1.0, 1.0))), np.degrees(np.arccos(np.clip(np.minimum(ral81[pi, 49], ral81[pi, 58]).astype(np.float64), -1.0, 1.0)))
            ch_m, th_m, sh_m = (float(np.max(ch_d)), float(np.max(th_d)), float(np.max(sh_d))) if pi.size else (0.0, 0.0, 0.0)
            n_dyn = int(np.count_nonzero(dyn_m := (ch_d > 18.0) | (th_d > 18.0)))
            dyn_dur = 0.0 if n_dyn == 0 else (0.04 * n_dyn if n < 2 else float(np.sum(np.clip(np.where((di := pi[dyn_m]) == 0, t[1] - t[0], t[di] - t[np.maximum(0, di - 1)]), 0.002, 0.10))))
            if max(ch_m, th_m) < 22.0 or dyn_dur < 0.8 or n_dyn < 15: return None, self._fail_solve(f"Not enough dynamic squat/bend excitation in planted stance (peak={max(ch_m, th_m):.1f} deg, dynDur={dyn_dur:.2f} s).", headUsed=n_hd)
            vcnt: Dict[int, int] = {}; per = [(side, [(s + li, k) for li, k in _rep1_dedup(r933[s:e, :, :, 1][:, [0, 1, 2, 3 + side, 5 + side], :].reshape((-1, 15)), self.POSE_DIV_BIN_RAD, side)]) for side, s, e in segs]
            for _, reps in per:
                for _, k in reps: vcnt[k] = vcnt.get(k, 0) + 1
            seg_obs = [(side, np.array([r[0] for r in reps], np.int64), np.array([1.0 / vcnt.get(r[1], 1) for r in reps], np.float64)) for side, reps in per]
            sv2, sv3 = self.evalPlantedJacobianSvs(seg_obs, r_al, r_ch_c.ravel(), r_wa_c.ravel(), frac_ch)
            if sv2[0] < 20.0: return None, self._fail_solve(f"Torso/leg motion is too weakly conditioned (sv=[{sv2[0]:.1f}, {sv2[1]:.1f}]). Perform deeper forward bends or squats.", headUsed=n_hd)
            sh_cb = bool(mnt.confident[5]) and bool(mnt.confident[6])
            ank, sh_c, sq_c = ((clamp((0.036 / self.EYE_HEIGHT_TO_FULL_RATIO) * cur_h, 0.045, 0.075) * _ss01((sv3[2] - 10.2) / 1.8)) if sh_cb else 0.0), ((_ss01((sv3[2] - 10.2) / 3.5) * _ss01((sh_m - 14.0) / 10.0)) if sh_cb else 0.0), _ss01((th_m - 24.0) / 10.0) * _ss01((sv2[1] - 4.8) / 4.2)
            nxt_p = self.solveLowerBodyIrlsV2(cur_p, init_p, seg_obs, ph_sm, r_h, r_al, r_nk_c.ravel(), r_ch_c.ravel(), r_wa_c.ravel(), frac_ch, s_nk, s_hd, cur_hip, sq_c, sh_c, ank)
            nxt_h, cur_p, last_bouts, last_obs, last_sv3, last_bends, last_sh_c, last_sq_c, last_ank = s_nk + nxt_p[0] + cur_hip + nxt_p[2] + nxt_p[3], nxt_p, segs, seg_obs, sv3, (th_m < 25.0) or (sv2[1] < 5.0), sh_c, sq_c, ank
            if p_idx == 0 and abs(nxt_h - cur_h) < 0.005 and abs(ank - prev_ank) < 1e-4: break
        eye_m = s_nk + cur_p[0] + cur_hip + cur_p[2] + cur_p[3]; _upd_spine(eye_m)
        meas, raw_fl, obs_b, u_sh_f = ph_y_st - y_floor, (ph_y_st - y_floor) - eye_m, max(0.036, 0.0225 * eye_m), 1.0 - last_sh_c
        u_sh, u_sq, u_hd, u_wa, in_rng = u_sh_f * 0.057 * eye_m, (1.0 - last_sq_c) * 0.175 * eye_m, (1.0 - _ss01(n_hd / 60.0)) * 0.045 * eye_m, (0.0 if has_wa else 0.055 * eye_m), (0.80 <= meas <= 2.30)
        fl_mis = (not in_rng) or (abs(raw_fl) >= math.sqrt(obs_b ** 2 + u_sh ** 2 + u_sq ** 2 + u_hd ** 2 + u_wa ** 2))
        if in_rng and (fl_a := 0.992 * (1.0 - _ss01((clamp(abs(raw_fl) / (0.0465 + 0.070 * (u_sh_f / (u_sh_f + 0.04)) + 0.030 * ((ex_o := max(0.0, math.sqrt(obs_b ** 2 + u_sq ** 2 + u_hd ** 2 + u_wa ** 2) - obs_b)) / (ex_o + 0.025))), 0.0, 1.0) - 0.34) / 0.66))) > 1e-4:
            cur_p = self.solveLowerBodyIrlsV2(cur_p, init_p, last_obs, ph_sm, r_h, r_al, r_nk_c.ravel(), r_ch_c.ravel(), r_wa_c.ravel(), frac_ch, s_nk, s_hd, cur_hip, last_sq_c, last_sh_c, last_ank, meas, fl_a)
            eye_m = s_nk + cur_p[0] + cur_hip + cur_p[2] + cur_p[3]; _upd_spine(eye_m)
        l_ch, l_wa, eye_cm = frac_ch * cur_p[0] + cur_p[1], (1.0 - frac_ch) * cur_p[0] - cur_p[1], eye_m * 100.0
        rms = lambda lc, lw, lt, ls, wh: math.sqrt(sum(float(np.sum(((p := _foot_pos(slice(s, e), sd, ph3, rh33, r933, r_nk_c, r_ch_c, r_wa_c, s_nk, s_hd, lc, lw, cur_hip, lt, ls, wh, last_ank)) - np.mean(p, axis=0)) ** 2)) * 1e4 for sd, s, e in last_bouts if e - s >= 5) / max(1, sum(e - s for _, s, e in last_bouts if e - s >= 5))) if any(e - s >= 5 for _, s, e in last_bouts) else 0.0
        return (l_wa, uch_f * l_ch, (1.0 - uch_f) * l_ch, cur_p[2], cur_p[3], cur_p[4], eye_m, eye_cm, eye_cm / self.EYE_HEIGHT_TO_FULL_RATIO, fl_mis, raw_fl, eye_cm if fl_mis else meas * 100.0, rms(cur_uch + cur_ch, cur_wa, cur_ul, cur_ll, cur_hw), rms(l_ch, l_wa, cur_p[2], cur_p[3], cur_p[4]), float(last_sv3[2]), last_bends), None
    def _detect_bouts(self, n: int, t, ph3, rh33, ral81, r933, r_nk, r_ch, r_wa, fm, sb, up_m, l_nk, l_hd, l_ch, l_wa, l_hi, l_th, l_sn, w_hip, h_ank, m_conf) -> List[Tuple[int, int, int]]:
        if n < 10 or not np.any(up_m): return []
        dt_m, idx = clamp(_med(np.maximum(1e-3, np.diff(t))), 0.004, 0.20), np.arange(n); half, min_r = max(1, int(0.10 / dt_m + 0.5)), max(5, int(0.80 / dt_m + 0.5))
        comb, i0, i1, segs = (np.arccos(np.clip(ral81[:, 22].astype(np.float64), -1.0, 1.0)) + np.arccos(np.clip(np.minimum(ral81[:, 31], ral81[:, 40]).astype(np.float64), -1.0, 1.0))) * RAD_TO_DEG, np.maximum(0, idx - half), np.minimum(n - 1, idx + half), []
        dt_w = np.maximum(t[i1] - t[i0], 1e-3)
        for side in (0, 1):
            pf = _foot_pos(slice(0, n), side, ph3, rh33, r933, r_nk, r_ch, r_wa, l_nk, l_hd, l_ch, l_wa, l_hi, l_th, l_sn, w_hip, h_ank)
            y_st, vel, th_s, oth_s, sh_s = _med(pf[up_m, 1]), np.linalg.norm(pf[i1] - pf[i0], axis=1) / dt_w, 3 + side, 4 - side, 5 + side
            req_f, skip_sh = 1 | 4 | (1 << th_s) | (1 << sh_s), (m_conf is not None and (not bool(m_conf[sh_s])) and bool(m_conf[6 - side]))
            sa, ea = _find_bouts_njit(((fm & req_f) == req_f) & (~sb) & (ral81[:, 4] > np.float32(-0.25)) & (ral81[:, th_s * 9 + 4] > np.float32(0.14)) & (((fm & (1 << oth_s)) == 0) | (ral81[:, oth_s * 9 + 4] > np.float32(0.0))) & (ral81[:, sh_s * 9 + 4].astype(np.float64) > (0.966 if skip_sh else 0.45)) & (vel < 0.25) & (np.abs(pf[:, 1] - y_st) < 0.28), t, comb, min_r, self.MAX_BOUT_DUR_S)
            segs.extend((side, int(sa[k]), int(ea[k])) for k in range(sa.size))
        return segs
    def evalPlantedJacobianSvs(self, segObs: Sequence[Any], rAligned: np.ndarray, rChCol1: np.ndarray, rWaCol1: np.ndarray, fracCh: float) -> Tuple[np.ndarray, np.ndarray]:
        n = rAligned.size // 81; r933, r_ch, r_wa, g3, tot_w = rAligned[: n * 81].reshape((n, 9, 3, 3)).astype(np.float64), rChCol1[: n * 3].reshape((n, 3)), rWaCol1[: n * 3].reshape((n, 3)), np.zeros((3, 3)), 0.0
        for side, idxs, ws in segObs:
            if idxs.size < 3 or (sw := float(np.sum(ws))) <= 1e-12: continue
            J = np.stack((-(fracCh * r_ch[idxs] + (1.0 - fracCh) * r_wa[idxs]), -r933[idxs, 3 + side, :, 1], -r933[idxs, 5 + side, :, 1]), axis=2)
            Jd = (J - (np.tensordot(ws, J, axes=(0, 0)) / sw)[None]) * 100.0; g3 += np.einsum("m,mac,mad->cd", ws, Jd, Jd); tot_w += sw
        return _sym_sv_desc(g3[:2, :2].ravel(), 2, tot_w), _sym_sv_desc(g3.ravel(), 3, tot_w)
    def solveLowerBodyIrlsV2(self, startParams: np.ndarray, initRefParams: np.ndarray, segObs: Sequence[Any], ph: np.ndarray, rH: np.ndarray, rAligned: np.ndarray, rNkCol1: np.ndarray, rChCol1: np.ndarray, rWaCol1: np.ndarray, fracCh: float, neckLength: float, headShift: float, hipLength: float, squatConf: float, shinObsConf: float, ankleOffsetM: float, standingEyeTargetM: Optional[float] = None, standingFloorAlpha: float = 0.0) -> np.ndarray:
        lb, ub = np.array((0.38, -0.06, 0.32, 0.36, 0.18)), np.array((0.78, 0.06, 0.58, 0.66, 0.34))
        x, n_eff = np.clip(np.asarray(startParams, np.float64).copy(), lb, ub), sum(float(np.sum(ws)) for _, _, ws in segObs)
        if n_eff < 20.0 or not any(idxs.size > 0 for _, idxs, _ in segObs): return x
        n = rAligned.size // 81; ph3, rh33, r933 = ph[: n * 3].reshape((n, 3)), rH[: n * 9].reshape((n, 3, 3)), rAligned[: n * 81].reshape((n, 9, 3, 3)).astype(np.float64)
        r_nk, r_ch, r_wa, omc, sq_c, sh_c, pre = rNkCol1[: n * 3].reshape((n, 3)), rChCol1[: n * 3].reshape((n, 3)), rWaCol1[: n * 3].reshape((n, 3)), 1.0 - fracCh, clamp(squatConf, 0.0, 1.0), clamp(shinObsConf, 0.0, 1.0), []
        for side, idxs, ws in segObs:
            if idxs.size < 3 or (sw := float(np.sum(ws))) <= 1e-6: continue
            J = np.stack((-(fracCh * r_ch[idxs] + omc * r_wa[idxs]), -(r_ch[idxs] - r_wa[idxs]), -r933[idxs, 3 + side, :, 1], -r933[idxs, 5 + side, :, 1], (-0.5 if side == 0 else 0.5) * r933[idxs, 0, :, 0]), axis=2)
            pre.append((side, idxs, ws, (J - (np.tensordot(ws, J, axes=(0, 0)) / sw)[None]) * 100.0, sw))
        ax_w, fdir, fcomp, dtot, lbuf = np.array((0.25 + 0.75 * sq_c, 1.0, 0.25 + 0.75 * sq_c)), np.array((1.0, 0.0, 1.0, 1.0, 0.0)), np.zeros(5), np.zeros(5), np.empty(25)
        j_rat, j_thsp, p_spl, p_wh, p_init, w_rat, w_ts = np.array((0.0, 0.0, -1.18, 1.0, 0.0)), np.array((-0.808, 0.0, 1.0, 0.0, 0.0)), (0.20 * n_eff / 3.24) * 1e4, (0.25 * n_eff / 2.25) * 1e4, (5.0 / 400.0) * 1e4, ((0.35 - 0.31 * sh_c) * n_eff / 12.25) * 1e4, (0.35 * (1.0 - sq_c) * n_eff / 9.0) * 1e4
        for it in range(18):
            l_sp, d_spl, l_th, l_sn, w_h = float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])
            l_ch, l_wa, H, g = fracCh * l_sp + d_spl, omc * l_sp - d_spl, np.diag([p_init + 5.0, p_spl + 5.0, p_init + 5.0, 5.0, p_wh + 5.0]), np.array((p_init * (l_sp - float(initRefParams[0])), p_spl * d_spl, p_init * (l_th - float(initRefParams[2])), 0.0, p_wh * (w_h - 0.26 * ((l_sp + hipLength + l_th + l_sn + neckLength) / self.DEFAULT_HEIGHT_M))))
            g += (w_rat * (l_sn - 1.18 * l_th)) * j_rat; H += w_rat * np.outer(j_rat, j_rat)
            if (1.0 - sq_c) > 1e-4: g += (w_ts * (l_th - 0.808 * l_sp)) * j_thsp; H += w_ts * np.outer(j_thsp, j_thsp)
            for side, idxs, ws, Jd, sw in pre:
                pts = _foot_pos(idxs, side, ph3, rh33, r933, r_nk, r_ch, r_wa, neckLength, headShift, l_ch, l_wa, hipLength, l_th, l_sn, w_h, ankleOffsetM)
                res = (pts - (np.tensordot(ws, pts, axes=(0, 0)) / sw)[None]) * 100.0
                wt = ((ws / (1.0 + ((rn := np.linalg.norm(res, axis=1)) / max(2.8, 2.0 * 1.4826 * _med(rn))) ** 2))[:, None] if it >= 5 else ws[:, None] * (1.0 / np.sqrt(1.0 + (res / 2.5) ** 2))) * ax_w[None]
                g += np.einsum("ma,map->p", wt * res, Jd); H += np.einsum("ma,map,maq->pq", wt, Jd, Jd)
            if standingEyeTargetM is not None and standingFloorAlpha > 1e-4:
                fcomp.fill(0.0)
                if solve_spd_cholesky(5, H.ravel(), fdir, fcomp, lbuf, 1e-18) and (ec := float(fcomp[0] + fcomp[2] + fcomp[3])) > 1e-12:
                    ac = clamp(standingFloorAlpha, 0.0, 0.995); pf = (1.0 / ec) * (ac / (1.0 - ac)); g += (pf * ((neckLength + l_sp + hipLength + l_th + l_sn) - standingEyeTargetM)) * fdir; H += pf * np.outer(fdir, fdir)
            if not _solve_box_qp_5d_njit(H.ravel(), g, np.maximum(-0.04, lb - x), np.minimum(0.04, ub - x), dtot): break
            nx = np.clip(x + dtot, lb, ub); step = float(np.max(np.abs(nx - x))); x[:] = nx
            if step < 1e-4: break
        return x
    def solveArmsGuarded(self, n: int, tSec, ph, rH, rAligned, freshMask, hasHandL, hasHandRotL, handPosL, handRotL, handNeedResetL, hasHandR, hasHandRotR, handPosR, handRotR, handNeedResetR, mountOutcome, neckLength: float, headShift: float, curShWidth: float, curShDist: float, curUarm: float, curLarm: float, handOffsetY: float, handOffsetZ: float, maxReachM: float):
        fail = lambda sd_m, rms, cnt, msg: (False, curUarm * 100.0, curLarm * 100.0, sd_m * 100.0, curShWidth * 100.0, rms, cnt, msg)
        if not mountOutcome.confident[2] or (not mountOutcome.confident[7] and not mountOutcome.confident[8]): return fail(curShDist, 0.0, 0, "Upper-arm IMUs not excited cleanly (kept current)")
        if int(np.count_nonzero(hasHandL[:n])) + int(np.count_nonzero(hasHandR[:n])) < 30: return fail(curShDist, 0.0, 0, "Controllers not tracked (kept current)")
        sh_d, sh_w, ph3, rh33, ral81 = clamp(curShDist, 0.04, 0.16), curShWidth, ph[: n * 3].reshape((n, 3)), rH[: n * 9].reshape((n, 3, 3)), rAligned[: n * 81].reshape((n, 81))
        pn, tau4, t, fm = ph3 + rh33[:, :, 2] * headShift - rh33[:, :, 1] * neckLength, 1.0 / (2.0 * math.pi * self.ORIENT_FILT_FC_HZ), tSec[:n], freshMask[:n]
        def _prep(arm_i: int, sgn: float, conf: bool, hh, hhr, hp, hq, hnr):
            if not conf or (cand := np.flatnonzero(hh[:n] & ((fm & 4) != 0) & ((fm & (1 << arm_i)) != 0))).size < 30: return None
            hp_a, hq_a, rch_c = hp[: n * 3].reshape((n, 3)).astype(np.float64), hq[: n * 4].reshape((n, 4)).astype(np.float64), ral81[cand, 18:27].astype(np.float64)
            reach = np.linalg.norm(hp_a[cand] - (pn[cand] + rch_c[:, [0, 3, 6]] * (sgn * sh_w) - rch_c[:, [1, 4, 7]] * sh_d), axis=1)
            if (cand := cand[(np.linalg.norm(hp_a[cand], axis=1) > 1e-4) & (reach >= 0.12) & (reach <= maxReachM)]).size < 30 or (gi := _arm_despike_njit(cand, hp_a, t)).size < 30: return None
            m, tg, hp_r, hq_r = gi.size, t[gi].copy(), np.ascontiguousarray(hp_a[gi]), np.ascontiguousarray(hq_a[gi])
            q_vsq = np.sum(hq_r[:, 1:4] ** 2, axis=1); q_nsq, hhr_g = q_vsq + hq_r[:, 0] ** 2, hhr[gi]
            n_nid, adj_c, noisy_c = int(np.count_nonzero(hhr_g & (q_nsq > 1e-12) & ((q_vsq / np.where(q_nsq > 1e-12, q_nsq, 1.0)) > 1e-8))), 0, 0
            if m > 1 and (adj_c := int(np.count_nonzero(adj := ((dts := np.diff(tg)) > 0.0) & (dts <= 0.2) & hhr_g[:-1] & hhr_g[1:]))) > 0:
                h_jmp = 2.0 * np.arccos(np.clip(np.abs(np.sum(hq_r[:-1] * hq_r[1:], axis=1) / (np.maximum(1e-9, np.sqrt(q_nsq[:-1])) * np.maximum(1e-9, np.sqrt(q_nsq[1:])))), 0.0, 1.0)) * RAD_TO_DEG
                if np.any(big := adj & (h_jmp > 30.0)): ua_m = ral81[gi, arm_i * 9 : (arm_i + 1) * 9].astype(np.float64); noisy_c = int(np.count_nonzero(big & (np.arccos(np.clip((np.sum(ua_m[:-1] * ua_m[1:], axis=1) - 1.0) * 0.5, -1.0, 1.0)) * RAD_TO_DEG < np.maximum(15.0, 0.5 * h_jmp))))
            rch_g, rua_g = ral81[gi, 18:27].astype(np.float64), ral81[gi, arm_i * 9 : (arm_i + 1) * 9].astype(np.float64)
            p_sh0, r_chy, r_uay, rot_ok, hp_f, hq_f = pn[gi] + rch_g[:, [0, 3, 6]] * (sgn * sh_w), rch_g[:, [1, 4, 7]], rua_g[:, [1, 4, 7]], (n_nid >= max(10, m // 10)) and not (adj_c > 0 and noisy_c > 0.10 * adj_c), np.zeros((m, 3)), np.zeros((m, 4))
            zp_filtfilt_exact(hp_r.ravel(), m, 3, tg, tau4, _ZETA_CRIT, self.GAP_RESET_SEC, hp_f.ravel())
            if rot_ok: zp_filtfilt_quat(hq_r.ravel(), m, 4, 0, tg, tau4, self.GAP_RESET_SEC, hq_f.ravel(), 4, 0); hr_f = _q_wxyz_to_mat3_batch(hq_f)
            else: hr_f = np.broadcast_to(np.eye(3), (m, 3, 3)).copy()
            mu = np.mean(r_uay, axis=0); angs, du = np.sort(np.arccos(np.clip(r_uay @ (mu / max(1e-6, float(np.linalg.norm(mu)))), -1.0, 1.0)) * RAD_TO_DEG), r_uay - mu[None]
            if float(angs[((m - 1) * 95) // 100]) < 20.0 or float(_sym_sv_desc((du.T @ du).ravel(), 3, float(m))[1]) < 0.08 or (math.sqrt(float(np.sum((hp_f - np.mean(hp_f, axis=0)[None]) ** 2)) / m) * 100.0) < 5.0: return None
            return (gi, hp_f, hr_f, p_sh0, r_chy, r_uay, hnr[gi].copy(), rot_ok)
        s_l, s_r = _prep(7, -0.5, bool(mountOutcome.confident[7]), hasHandL, hasHandRotL, handPosL, handRotL, handNeedResetL), _prep(8, 0.5, bool(mountOutcome.confident[8]), hasHandR, hasHandRotR, handPosR, handRotR, handNeedResetR)
        if s_l is None and s_r is None: return fail(sh_d, 0.0, 0, "Stationary or unexcited arms (kept current)")
        def _fit(flip_z: bool, opt_zero: bool = False):
            ps_l, rc_l, ru_l, pw_l = [], [], [], []
            for s_idx, sd in ((0, s_l), (1, s_r)):
                if sd is None: continue
                _, hpf, hrf, psh0, rchy, ruay, nr, _ = sd
                pw = hpf.copy() if opt_zero else hpf + hrf[:, :, 1] * handOffsetY + hrf[:, :, 2] * np.where((~nr) if flip_z else nr, -handOffsetZ, handOffsetZ)[:, None]
                v = pw - (psh0 - rchy * sh_d); rep = np.array([r[0] for r in _rep1_dedup(np.concatenate((ruay, v / np.maximum(1e-6, np.linalg.norm(v, axis=1))[:, None]), axis=1), self.ARM_DIV_BIN_RAD, s_idx)], np.int64)
                ps_l.append(psh0[rep]); rc_l.append(rchy[rep]); ru_l.append(ruay[rep]); pw_l.append(pw[rep])
            if not ps_l or (p_sh := np.concatenate(ps_l)).shape[0] < 15: return (curUarm, curLarm, sh_d, 999.0, 999.0, False)
            r_cy, r_uy, pw_a, mo = np.concatenate(rc_l), np.concatenate(ru_l), np.concatenate(pw_l), p_sh.shape[0]
            lua, lla, sdv, step3, lbuf3, p_sd, j1 = clamp(curUarm, 0.15, 0.45), clamp(curLarm, 0.15, 0.45), sh_d, np.zeros(3), np.empty(9), (0.15 * mo / 20.25) * 1e4, np.full(mo, -100.0)
            for it in range(18):
                v = pw_a - (p_sh - sdv * r_cy - lua * r_uy); nrm = np.maximum(1e-6, np.linalg.norm(v, axis=1)); u, res = v / nrm[:, None], (nrm - lla) * 100.0
                wt = (1.0 / np.sqrt(1.0 + (res / 2.5) ** 2)) if it < 5 else (1.0 / (1.0 + (res / max(2.8, 2.0 * 1.4826 * _med(np.abs(res)))) ** 2))
                J3 = np.column_stack((np.sum(u * r_uy, axis=1) * 100.0, j1, np.sum(u * r_cy, axis=1) * 100.0))
                h3, g3 = (J3 * wt[:, None]).T @ J3, J3.T @ (wt * res); h3[2, 2] += p_sd; g3[2] += p_sd * (sdv - sh_d); h3[np.diag_indices(3)] += 1e-2
                if not solve_spd_cholesky(3, h3.ravel(), g3, step3, lbuf3, 1e-18): break
                n_ua, n_la, n_sd = clamp(lua + clamp(-step3[0], -0.04, 0.04), 0.15, 0.45), clamp(lla + clamp(-step3[1], -0.04, 0.04), 0.15, 0.45), clamp(sdv + clamp(-step3[2], -0.04, 0.04), 0.04, 0.16)
                if max(abs(n_ua - lua), abs(n_la - lla), abs(n_sd - sdv)) < 1e-5: lua, lla, sdv = n_ua, n_la, n_sd; break
                lua, lla, sdv = n_ua, n_la, n_sd
            v = pw_a - (p_sh - sdv * r_cy - lua * r_uy); nrm = np.maximum(1e-6, np.linalg.norm(v, axis=1)); res, dot_u = (nrm - lla) * 100.0, np.sum(v * r_uy, axis=1) / nrm
            bent, sv_j = int(np.count_nonzero(((fd := np.arccos(np.clip(-dot_u, -1.0, 1.0)) * RAD_TO_DEG) >= 65.0) & (fd <= 135.0))), _sym_sv_desc(((J2 := np.column_stack((dot_u * 100.0, j1))).T @ J2).ravel(), 2, float(mo))
            cond, in_m = ((float(sv_j[0]) / float(sv_j[1])) if float(sv_j[1]) > 1e-6 else 999.0), (np.abs(res) <= max(6.0, 3.0 * _med(np.abs(res))))
            return (lua, lla, sdv, math.sqrt(float(np.mean((res[in_m] if np.any(in_m) else res) ** 2))), cond if (float(sv_j[1]) >= 12.0 and cond <= 12.0) else (1000.0 + cond), bent >= (int(math.ceil(0.10 * mo)) if mo >= 120 else 12))
        g_ok, v_ok = (lambda c: c[3] <= 4.0 and 0.152 <= c[0] <= 0.448 and 0.152 <= c[1] <= 0.448), (lambda c: g_ok(c) and c[4] < 1000.0 and c[5])
        if not ((s_l is None or s_l[7]) and (s_r is None or s_r[7])): best = _fit(False, True)
        else:
            ce, cf, co = _fit(False, False), _fit(True, False), _fit(False, True); bc = cf if (cf[3] + 0.3 < ce[3]) else ce; cr, orat = bc[1] / max(1e-6, bc[0]), co[1] / max(1e-6, co[0])
            best = (co if (v_ok(co) or co[3] + 0.5 < bc[3]) else bc) if (not g_ok(bc)) else (co if (v_ok(co) and (0.55 <= orat <= 1.25) and (((not (0.68 <= cr <= 1.18)) and co[3] <= bc[3] + 0.3) or (co[3] + 0.8 < bc[3]) or (bc[3] > 1.0 and co[3] < 0.6 * bc[3]))) else bc)
        lua, lla, sdv, rms_in, sv_c, flx = best; un = (s_l[0].size if s_l is not None else 0) + (s_r[0].size if s_r is not None else 0)
        for cond_fail, msg in ((rms_in > 4.0, f"High arm sphere error ({rms_in:.1f} cm > 4 cm; kept current)"), (sv_c >= 1000.0, "Need shoulder lifts + elbow bends together (kept current)"), (not flx, "Need elbow bends in 65..135 deg with shoulder motion (kept current)"), (not (0.152 <= lua <= 0.448 and 0.152 <= lla <= 0.448), "Arm fit hit safety limit (kept current)")):
            if cond_fail: return fail(curShDist, rms_in, un, msg)
        return (True, lua * 100.0, lla * 100.0, sdv * 100.0, sh_w * 100.0, rms_in, un, f"Solved from {un} samples (sphere RMS {rms_in:.2f} cm)")
    def applyLastProposal(self, target: Any, applyMounting: bool = True) -> bool:
        with self._lock:
            if (prop := self.lastProposal) is None or not prop.ok or not prop.proposedMeters: return False
            skel = target if isinstance(target, HumanSkeleton) or hasattr(target, "bone_len") else getattr(target, "skeleton", None); hpm = getattr(target, "humanPoseManager", target) if skel is target else target
            if hasattr(hpm, "setOffset"):
                for k, v in prop.proposedMeters.items(): hpm.setOffset(k, float(v))
                if hasattr(hpm, "updateNodeOffsetsInSkeleton"): hpm.updateNodeOffsetsInSkeleton()
            elif skel is not None and hasattr(skel, "set_offsets"): skel.set_offsets(prop.proposedMeters, recompute=True)
            srv = getattr(hpm, "server", None); scfg = getattr(getattr(getattr(srv, "configManager", None), "vrConfig", None), "skeleton", None) if srv is not None else None
            if scfg is not None and prop.eyeHeightCm > 40.0: scfg.hmdHeight, scfg.floorHeight = f32(prop.eyeHeightCm / 100.0), 0.0
            for obj in (hpm, getattr(srv, "configManager", None)):
                if obj is not None and callable(getattr(obj, "saveConfig", None)): obj.saveConfig()
            mnt, self._pendingMountingOutcome = self._pendingMountingOutcome, None
            if skel is not None:
                if applyMounting and mnt is not None and mnt.valid:
                    from shark_py.shark.calib_mounting import ContinuousMountingCalibrator; ContinuousMountingCalibrator.applyOutcomeToSkeleton(mnt, skel, resetSource="PhysicsProportionsV2")
                else:
                    loc, lt = getattr(skel, "localizer", None), getattr(skel, "leg_tweaks", getattr(skel, "legTweaks", None))
                    if lt is not None:
                        if not (bool(loc.getEnabled()) if (loc is not None and hasattr(loc, "getEnabled")) else False): getattr(lt, "reset_floor_level", getattr(lt, "resetFloorLevel", lambda: None))()
                        getattr(lt, "reset_buffer", getattr(lt, "resetBuffer", lambda: None))()
                    if loc is not None and hasattr(loc, "reset"): loc.reset()
            self.captureState = CaptureState.IDLE; return True
    applyResultToSkeleton = applyLastProposal
    def snapshot(self, hpm: Any) -> CalibratorSnapshot:
        with self._lock:
            det, nf, t = self.detectStatus(hpm), self.capBuf.count, self.capBuf.t_sec; el = (float(t[nf - 1]) - float(t[0])) if (t is not None and nf >= 2) else 0.0
            return CalibratorSnapshot(det.status.name, self.captureState.name, det.maxDiffRawCm, det.maxDiffScaledCm, det.currentHeightCm, det.currentHeightCm, det.currentHeightCm / self.EYE_HEIGHT_TO_FULL_RATIO, el, nf, self.liveHeadTurnFrames, self.liveSquatBendFrames, self.captureState == CaptureState.CAPTURING and nf >= 150 and el >= 5.0 and (self.liveSquatBendFrames >= 25 or self.liveHeadTurnFrames >= 20), self.lastProposal, self.lastError)
    def _fail_solve(self, reason: str, headUsed: Optional[int] = None, keep_state: bool = False) -> CalibrationProposal:
        if not keep_state: self.captureState, self.lastError, self._pendingMountingOutcome = CaptureState.ERROR, reason, None; self._release_capture_frames()
        return CalibrationProposal(False, reason, 0.0, 0.0, 0.0, 0.0, 0.0, self.liveHeadTurnFrames if headUsed is None else int(headUsed), self.liveSquatBendFrames, False, 0, 0, [], False, "", False, 0, 0.0, "", False, 0.0, [], {})
    start_capture, cancel_capture, capture_tick_from_skeleton, stop_and_solve, solve_from_canonical_arrays, apply_last_proposal = startCapture, cancelCapture, captureTickFromSkeleton, stopAndSolve, solveFromCanonicalArrays, applyLastProposal

__all__ = ["ProportionsStatus", "CaptureState", "DetectorResult", "OffsetDiff", "CalibrationProposal", "CalibratorSnapshot", "PhysicsProportionsCalibrator"]
