"""Phase C1 BackgroundReferenceEstimator offline lifecycle, hygiene, and Kotlin parity tests."""
from __future__ import annotations

import gc, json, math, os, sys, threading, time
from contextlib import contextmanager
from pathlib import Path
from typing import Any
import numpy as np, psutil, pytest
from shark_py.shark import bg_reference_estimator as m

B, N_IMUS = m.BackgroundReferenceEstimator, 9
BONE_KEYS = ("headShift", "neckLength", "upperChestLen", "chestLen", "waistLen", "hipLen", "hipsWidth", "upperLegLen", "lowerLegLen", "shouldersWidth", "shouldersDistance", "upperArmLen", "lowerArmLen")
DIAG_FIELDS = ("segmentsSolved", "yawChainsSmoothed", "armFixBActiveMask", "slipCount", "bumpCount", "exitingStrapFrames", "abortedByOverwrite", "abortedByEpoch")
REC_DT = np.dtype([
    ("now_ns", "<i8"), ("wall_ms", "<i8"), ("flags", "<i4"), ("rc", "<i4"), ("hmd_pos", "<f4", (3,)), ("hmd_quat", "<f4", (4,)), ("hmd_age", "<f4"),
    ("lh_pos", "<f4", (3,)), ("lh_quat", "<f4", (4,)), ("lh_age", "<f4"), ("rh_pos", "<f4", (3,)), ("rh_quat", "<f4", (4,)), ("rh_age", "<f4"),
    ("imus", np.dtype([("qr", "<f4", (4,)), ("qa", "<f4", (4,)), ("acc", "<f4", (3,)), ("age", "<f4")]), (9,)), ("pad", "<u1", (776 - (120 + 9 * 48),)),
])
_merr = lambda a, b: float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))

@contextmanager
def _bg(worker: bool = False, bo: dict[str, float] | None = None):
    bg = B(startBackgroundWorker=worker)
    try:
        if bo is not None:
            bg.setEnabledState(True); bg.nominalLagS = B.LAG_NOMINAL_S
            bg.setBoneOffsets(*(bo[k] for k in BONE_KEYS)); bg.onFullReset()
        yield bg
    finally:
        bg.shutdown()

def _synth_frame(now_ns: int, hmd_y: float = 1.65, mode_6t: bool = False, has_l: bool = True, has_r: bool = True, pause: bool = False) -> tuple[Any, ...]:
    t_s = (now_ns % 10_000_000_000_000) * 1e-9
    q_imu = np.zeros(N_IMUS * 4); q_imu[3::4] = 1.0
    p_hmd = np.array([0.02 * math.sin(2.0 * t_s), hmd_y + 0.005 * math.cos(1.5 * t_s), 0.02 * math.cos(2.0 * t_s)])
    fresh = np.ones(N_IMUS, dtype=bool)
    if mode_6t: fresh[[1, 7, 8]] = False
    fresh[7] &= has_l; fresh[8] &= has_r
    return (now_ns, q_imu, np.zeros(N_IMUS * 3), p_hmd, np.array([0.0, 0.0, 0.0, 1.0]), fresh, True, np.array([-0.3, hmd_y - 0.35, -0.2]), has_l, np.array([0.3, hmd_y - 0.35, -0.2]), has_r, mode_6t, has_l, has_r, pause)

def _ingest_n(bg: Any, t0: int, stop: int, start: int = 0, **kw: Any) -> None:
    for i in range(start, stop): bg.ingestDirect(*_synth_frame(t0 + i * 20_000_000, **kw))

_PROJ_ROOT = Path(__file__).resolve().parents[2]


def _require_golden(gold_name: str, need_rec: bool = True) -> tuple[dict[str, Any], Path | None]:
    g_env, r_env = os.environ.get("SHARK_PY_GOLDEN_DIR", "").strip(), os.environ.get("SHARK_PY_RECORDINGS_DIR", "").strip()
    g_dir = Path(g_env) if g_env else (_PROJ_ROOT / "processing_cache" / "parity_goldens")
    r_dir = Path(r_env) if r_env else (_PROJ_ROOT / "sessions_highrate")
    g_path = g_dir / "bgref_probe" / gold_name
    if not g_path.is_file() or not r_dir.is_dir(): pytest.skip(f"Missing golden or recordings dir: {g_path}, {r_dir}")
    g = json.loads(g_path.read_text(encoding="utf-8"))
    if not need_rec: return g, None
    rec_path = r_dir / f"{g['recording']}.slimebin"
    if not rec_path.is_file(): pytest.skip(f"Missing recording: {rec_path}")
    return g, rec_path

def _norm_q(q: np.ndarray) -> np.ndarray:
    q64 = q.astype(np.float64)
    n2 = q64[..., 0] ** 2 + q64[..., 1] ** 2 + q64[..., 2] ** 2 + q64[..., 3] ** 2
    bad = (n2 <= 1e-12) | (~np.isfinite(n2))
    out = (q * (1.0 / np.sqrt(np.where(bad, 1.0, n2))).astype(np.float32)[..., None]).astype(np.float64)
    out[bad] = (0.0, 0.0, 0.0, 1.0)
    return out

def _load_slimebin(path: Path, max_t_sec: float) -> tuple[np.ndarray, int]:
    raw = path.read_bytes()
    assert raw[:8] == b"SLIMEHR1" and REC_DT.itemsize == 776
    arr = np.frombuffer(raw, dtype=REC_DT, offset=32, count=(len(raw) - 32) // 776)
    t0_ns = int(arr["now_ns"][0])
    mask = (arr["now_ns"].astype(np.int64) - t0_ns) * 1e-9 <= max_t_sec
    return arr[: (int(np.argmin(mask)) if not bool(np.all(mask)) else len(arr))], t0_ns

def _fresh_ok(now_ns: int, conn: bool, age_f32: float) -> bool:
    if not conn: return False
    tick = (now_ns - int(round(age_f32 * 1_000_000.0))) if age_f32 >= 0.0 else 0
    return (max(0.0, (now_ns - tick) * 1e-6) if tick > 0 else 0.0) <= 50.0

def _stream_slimebin(bg: Any, arr: np.ndarray, t0_ns: int, psi: np.ndarray, has_l: bool, has_r: bool, is_6t: bool = False, stride_s: float | None = None, lat_s: float = 0.0) -> tuple[list[tuple[int, bool, Any]], list[tuple[int, Any, Any]]]:
    cpsi, spsi = np.cos(psi)[None, :], np.sin(psi)[None, :]
    hq, qa, acc = _norm_q(arr["hmd_quat"]), _norm_q(arr["imus"]["qa"]), arr["imus"]["acc"].astype(np.float64)
    aw = np.stack(((cpsi * acc[:, :, 0] + spsi * acc[:, :, 2]).astype(np.float32).astype(np.float64), acc[:, :, 1], (-spsi * acc[:, :, 0] + cpsi * acc[:, :, 2]).astype(np.float32).astype(np.float64)), axis=2)
    if is_6t: qa[:, (1, 7, 8), :] = 0.0; aw[:, (1, 7, 8), :] = 0.0
    bgQ_all, bgA_all = np.ascontiguousarray(qa.reshape(-1, 36)), np.ascontiguousarray(aw.reshape(-1, 27))
    hp, lp, rp = arr["hmd_pos"].astype(np.float64), arr["lh_pos"].astype(np.float64), arr["rh_pos"].astype(np.float64)
    flags, nows, ha, la, ra, ia = arr["flags"], arr["now_ns"], arr["hmd_age"], arr["lh_age"], arr["rh_age"], arr["imus"]["age"]
    bgPL, bgPR, bgF = np.zeros(3), np.zeros(3), np.zeros(9, dtype=bool)
    next_s, last_v, last_seq, last_rc, last_me, trigs, pubs = stride_s or 0.0, False, -1, -999_999, -999_999, [], []
    for i in range(len(arr)):
        now_ns, fl = int(nows[i]), int(flags[i])
        nat_ok = _fresh_ok(now_ns, (fl & (1 << 12)) != 0, float(ha[i]))
        l_ok = has_l and _fresh_ok(now_ns, (fl & (1 << 13)) != 0, float(la[i]))
        if l_ok: bgPL[:] = lp[i]
        r_ok = has_r and _fresh_ok(now_ns, (fl & (1 << 14)) != 0, float(ra[i]))
        if r_ok: bgPR[:] = rp[i]
        for j in range(9): bgF[j] = False if (is_6t and j in (1, 7, 8)) else _fresh_ok(now_ns, (fl & (1 << (15 + j))) != 0, float(ia[i, j]))
        bg.setHmdStabilizingState(False); bg.setPausedForTrackingState(False)
        ok_in = bg.ingestDirect(now_ns, bgQ_all[i], bgA_all[i], hp[i], hq[i], bgF, nat_ok, bgPL, l_ok, bgPR, r_ok, is_6t, not is_6t, not is_6t, False)
        if stride_s is None: assert ok_in; continue
        t_s = (now_ns - t0_ns) * 1e-9
        if t_s >= next_s:
            while next_s <= t_s: next_s += stride_s
            trigs.append((i, bg.solveWindowSyncForReplay(now_ns, lat_s), bg.getLastDiagSummary()))
        bg.advanceReplayPublish(now_ns)
        cur = bg.getLatestResult(); cv = bool(cur.valid)
        if (cv != last_v) or (cv and (cur.solveSeq != last_seq or cur.rc != last_rc or cur.mountEpoch != last_me)):
            dst = m.BackgroundReferenceResult(); dst.copyFrom(cur); pubs.append((i, dst, bg.getSnapshot()))
            last_v, last_seq, last_rc, last_me = (cv, int(cur.solveSeq), int(cur.rc), int(cur.mountEpoch)) if cv else (False, -1, -999_999, -999_999)
    return trigs, pubs

def test_cooperative_pacer_noop_and_yield_abort() -> None:
    p_off = m.CooperativePacer(budgetNs=100_000, parkNs=5_000_000, checkStride=4, enabled=False)
    p_off.beginPass(1)
    assert all(p_off.maybeYield() is False for _ in range(100))
    assert p_off.yieldCount == 0 and p_off.totalParkNs == 0 and p_off.shouldAbort() is False
    p_off.endPass(); assert p_off.isPassActive() is False
    class _Hooks:
        now, epoch, parks = 1_000_000, 5, []
        def nanoTime(self) -> int: self.now += 200_000; return self.now
        def parkNanos(self, ns: int) -> None: self.parks.append(int(ns)); self.now += int(ns)
        def currentEpoch(self) -> int: return self.epoch
    hooks = _Hooks()
    p = m.CooperativePacer(budgetNs=300_000, parkNs=1_000_000, checkStride=2, hooks=hooks, enabled=True)
    p.beginPass(5)
    assert not any(p.maybeYield() for _ in range(10))
    assert p.yieldCount >= 1 and len(hooks.parks) == p.yieldCount and p.totalParkNs > 0 and 0.0 < p.dutyCycle() < 1.0
    hooks.epoch = 6; assert p.shouldAbort(6) is True and p.maybeYieldNow(6) is True
    p.endPass(); p.reset(); hooks.epoch = 7; p.beginPass(7); assert p.shouldAbort(7) is False
    p.requestAbort(); assert p.isAbortRequested() is True and p.shouldAbort(7) is True and p.maybeYieldNow(7) is True
    p.clearAbort(); assert p.isAbortRequested() is False; p.endPass()

def test_lazy_arena_allocation_and_release() -> None:
    with _bg() as bg:
        s0 = bg.getSnapshot()
        assert bg.isBuffersAllocated() is False and bg.allocatedArenaBytes() == 0
        assert s0.buffersAllocated is False and s0.allocatedBytes == bg.totalAllocatedBytes()
        bg.setEnabledState(False)
        assert bg.ingestDirect(*_synth_frame(10_000_000_000)) is False and bg.isBuffersAllocated() is False and bg.allocatedArenaBytes() == 0
        bg.setEnabledState(True)
        assert bg.ingestDirect(*_synth_frame(10_000_000_000)) is True and bg.isBuffersAllocated() is True and bg.allocatedArenaBytes() == 6_800_371
        assert bg.totalAllocatedBytes() <= m.MAX_ARENA_BYTES and bg.totalAllocatedBytes() <= int(6.50 * 1024 * 1024)
        bg.releaseBuffers(); assert bg.isBuffersAllocated() is False and bg.allocatedArenaBytes() == 0
        assert bg.ensureBuffersAllocated() is True and bg.allocatedArenaBytes() == 6_800_371
        bg.shutdown(); assert bg.isBuffersAllocated() is False and bg.allocatedArenaBytes() == 0

def test_pending_reset_time_slot_and_cold_start_no_alloc() -> None:
    with _bg() as bg:
        bg.onFullReset()
        assert bg.isBuffersAllocated() is False and bg.allocatedArenaBytes() == 0 and bg.resetRingCount == 0
        assert bg.pendingResetTimeSlotIdx == -1 and bg.getCurrentRc() == 1 and bg.getCurrentMountEpoch() == 1
        t0 = 50_000_000_000; _ingest_n(bg, t0, 60)
        assert bg.isBuffersAllocated() is True and bg.resetRingCount == 0 and bg.getRingWriteCommitSeqForTest() >= 50
        bg.setPausedForCalibrationState(True); bg.onYawReset()
        slot = bg.pendingResetTimeSlotIdx
        assert slot >= 0 and bg.arena is not None and int(bg.arena.rstType[slot]) == m.ResetType.YAW.code
        t_rec = float(bg.arena.rstTSec[slot]); bg.setPausedForCalibrationState(False)
        t_post = t0 + 60 * 20_000_000 + 3_000_000_000
        assert bg.ingestDirect(*_synth_frame(t_post)) is True and bg.pendingResetTimeSlotIdx == -1
        assert abs(float(bg.arena.rstTSec[slot]) - (t_post - t0) * 1e-9) < 1e-9 and float(bg.arena.rstTSec[slot]) > t_rec + 2.5

def test_use_cal_debias_ring_wrap_and_start_vs_reset_anchor() -> None:
    with _bg() as bg:
        assert m.CAL_PRIOR_HIST_CAP == 8 and bg.useCalDebias is True and bg.ensureBuffersAllocated() is True and bg.arena is not None
        a, ne = bg.arena, m.NUM_EDGES_TOTAL
        for rc in range(1, 12): bg.putCalPriorInSnap(a, rc, np.full(ne, rc * 0.05), np.array([(i % 2) == (rc % 2) for i in range(ne)], dtype=bool))
        assert all(bg.findCalPriorSlot(a.snapCalPriorRc, rc) == -1 for rc in (1, 2, 3))
        for rc in range(4, 12):
            s = bg.findCalPriorSlot(a.snapCalPriorRc, rc)
            assert 0 <= s < 8 and np.allclose(a.snapCalPriorEdgeYaw[s * ne : (s + 1) * ne], rc * 0.05)
        wr0, s7 = a.snapCalPriorWriteIdx, bg.findCalPriorSlot(a.snapCalPriorRc, 7)
        bg.putCalPriorInSnap(a, 7, np.full(ne, 0.77), np.ones(ne, dtype=bool))
        assert bg.findCalPriorSlot(a.snapCalPriorRc, 7) == s7 and a.snapCalPriorWriteIdx == wr0 and np.allclose(a.snapCalPriorEdgeYaw[s7 * ne : (s7 + 1) * ne], 0.77)
        t0 = 100_000_000_000; _ingest_n(bg, t0, 250); bg.onYawReset(); _ingest_n(bg, t0, 500, 250)
        bg.useCalDebias = True; assert bg.solveWindowSyncForReplay(t0 + 500 * 20_000_000, 0.5) is True
        d_on = bg.getLastDiagSummary(); assert d_on.segmentsSolved == 2 and d_on.yawChainsSmoothed == 0
        bg.useCalDebias = False; assert bg.solveWindowSyncForReplay(t0 + 500 * 20_000_000, 0.5) is True
        d_off = bg.getLastDiagSummary(); assert d_off.segmentsSolved == 2 and d_off.yawChainsSmoothed >= 1

def test_reset_types_mounting_only_vs_mounting_vs_full_vs_yaw() -> None:
    with _bg() as bg:
        assert bg.ensureBuffersAllocated() is True and bg.arena is not None
        t0 = 20_000_000_000; bg.ingestDirect(*_synth_frame(t0))
        cases = ((lambda: bg.onMountingReset(yawResetIncluded=False), 1, m.ResetType.MOUNTING_ONLY.code), (lambda: bg.onMountingReset(yawResetIncluded=True), 1, m.ResetType.MOUNTING.code), (bg.onFullReset, 1, m.ResetType.FULL.code), (bg.onYawReset, 0, m.ResetType.YAW.code))
        for idx, (fn, d_me, code) in enumerate(cases, 1):
            rc0, me0 = bg.getCurrentRc(), bg.getCurrentMountEpoch(); fn()
            assert bg.getCurrentRc() == rc0 + 1 and bg.getCurrentMountEpoch() == me0 + d_me and int(bg.arena.rstType[(bg.resetRingWriteIdx - 1) & 31]) == code
            if idx < 4: bg.ingestDirect(*_synth_frame(t0 + idx * 20_000_000))

def test_6t_7t_9t_and_optical_slot_masking() -> None:
    for mode_6t, has_l, has_r in ((True, False, False), (False, False, False), (False, True, True)):
        with _bg() as bg:
            t0 = 30_000_000_000; _ingest_n(bg, t0, 260, mode_6t=mode_6t, has_l=has_l, has_r=has_r); t_end = t0 + 260 * 20_000_000
            assert bg.solveWindowSyncForReplay(t_end, 0.5) is True and bg.advanceReplayPublish(t_end + 600_000_000) is True
            r = bg.getLatestResult()
            assert r.valid is True and r.topologyMode6T is mode_6t and r.hasLeftArm is has_l and r.hasRightArm is has_r
            if mode_6t: assert all(int(r.obsState[s]) == 0 for s in (1, 7, 8))
            elif not has_l and not has_r: assert int(r.obsState[7]) == 0 and int(r.obsState[8]) == 0
    with _bg() as bg:
        r = m.BackgroundReferenceResult(); r.valid, r.armCtrlActiveMask = True, 3
        r.psiBgDeg[:], r.sigmaBgDeg[:], r.obsState[:] = np.arange(1, 10) * 5.0, 4.0, 2
        r.lsPub9x9[:], r.mBgDeg[:], r.mountFisher[:], r.armCtrlDeffM[:], r.armCtrlSigmaDeg[:] = np.eye(9).ravel() * 10.0, 3.0, 25.0, 0.45, 6.0
        bg.zeroOpticalResultSlots(r, (1 << 0) | (1 << 7))
        for s in (0, 7): assert r.psiBgDeg[s] == 0.0 and r.obsState[s] == 0 and np.all(r.lsPub9x9[s * 9 : s * 9 + 9] == 0.0) and np.all(r.lsPub9x9[s::9] == 0.0)
        assert r.mBgDeg[0] == 0.0 and r.mountFisher[0] == 0.0 and (r.armCtrlActiveMask & 3) == 2
        assert r.psiBgDeg[2] == 15.0 and r.obsState[2] == 2 and r.lsPub9x9[20] == 10.0 and r.mBgDeg[2] == 3.0 and r.mountFisher[2] == 25.0

def test_arm_hmm_batch_cpu_parity_and_no_torch_import() -> None:
    rng, nb, kb = np.random.default_rng(20261203), 24, m.ARM_HMM_K
    q_rad, slip_rad = m.ARM_HMM_Q_DEG_RT_S * m.DEG_TO_RAD, m.ARM_HMM_RST_SLIP_SIG_DEG * m.DEG_TO_RAD
    with _bg() as bg:
        assert bg.ensureBuffersAllocated() is True and bg.arena is not None
        a, grid, t_idx = bg.arena, np.arange(kb), np.arange(nb)
        bm0 = m.HMM_BIN_META_OFF + t_idx * m.HMM_BIN_META_STRIDE
        batch_ll, rst_m = np.zeros((2, nb, kb)), np.zeros((2, nb - 1), dtype=bool)
        fwd_k, bwd_k = np.zeros((2, nb - 1, kb)), np.zeros((2, nb - 1, kb))
        refs = {k: np.zeros((2, nb)) for k in ("th_sm", "sig_loc", "s_loc", "m_far")}
        for b in range(2):
            ll = -0.5 * ((rng.standard_normal((nb, kb)) * 0.4) ** 2)
            c = ((35 + t_idx * 2 + b * 40) % kb)[:, None]
            d = np.minimum(np.abs(grid - c), kb - np.abs(grid - c)); ll += -0.08 * (d ** 2)
            alt = (c[::5] + 70) % kb
            da = np.minimum(np.abs(grid - alt), kb - np.abs(grid - alt)); ll[::5] = np.logaddexp(ll[::5], -0.10 * (da ** 2) - 2.0)
            batch_ll[b] = ll; a.chainDhw.fill(0.0); a.chainLDiff.fill(0.0)
            if b == 1:
                dhw = 0.42; a.chainDhw[m.NUM_IMUS + 7], a.chainLDiff[m.NUM_IMUS + 7], rst_m[b, 10] = dhw, 1.2, True
                sig_c = math.hypot(m.ARM_HMM_RST_CONT_SIG_DEG * m.DEG_TO_RAD, q_rad * math.sqrt(m.ARM_HMM_DT_BIN_S))
                for sgn, dst in ((-dhw, fwd_k), (dhw, bwd_k)):
                    bg.buildArmWrappedGaussianKernel(sgn, sig_c, m.ARM_HMM_RST_P_SLIP, slip_rad, a.gridLocW, m.LOCW_KERN_WORK)
                    dst[b, 10] = a.gridLocW[m.LOCW_KERN_WORK : m.LOCW_KERN_WORK + kb]
            a.gridObs[bm0 + m.BM_TSESS] = t_idx.astype(np.float64) * m.ARM_HMM_DT_BIN_S
            a.gridObs[bm0 + m.BM_SEG] = np.where((b == 1) & (t_idx >= 11), 1.0, 0.0)
            a.gridObs[m.HMM_LL_OFF : m.HMM_LL_OFF + nb * kb] = ll.ravel()
            assert bg.runArmCircularHmm1d(a, 0, 7, nb, False, False, 0.0, 1e9, False, bg.getCurrentMountEpoch(), False, 0) is True
            for key, fld in (("th_sm", m.BM_THSM), ("sig_loc", m.BM_SIGLOC), ("s_loc", m.BM_SLOC), ("m_far", m.BM_MFAR)):
                refs[key][b] = a.gridObs[bm0 + fld]
        out = m.run_arm_circular_hmm_1d_batch(batch_ll, m.ARM_HMM_K7_STEP, rst_m, (fwd_k, bwd_k), None, "cpu", "float64")
        assert all(_merr(out[k], refs[k]) < tol for k, tol in (("th_sm", 1e-12), ("sig_loc", 1e-11), ("s_loc", 1e-12), ("m_far", 1e-11)))
        assert "torch" not in sys.modules

@pytest.mark.tier2
def test_five_cycle_lifecycle_rss_determinism_and_zero_zombies() -> None:
    proc = psutil.Process(os.getpid())
    t_before, c_before = {t.ident for t in threading.enumerate()}, len(proc.children(recursive=True))
    outs, rss, fresh, pl, pr = [], [], np.ones(N_IMUS, dtype=bool), np.array([-0.3, 1.3, -0.2]), np.array([0.3, 1.3, -0.2])
    for _ in range(5):
        with _bg(True) as bg:
            bg.setEnabledState(True); bg.onFullReset(); t0 = 1_000_000_000_000
            for i in range(260):
                ang = 0.002 * i; q_imu, a_w = np.zeros(N_IMUS * 4), np.zeros(N_IMUS * 3)
                q_imu[1::4], q_imu[3::4] = math.sin(0.5 * ang), math.cos(0.5 * ang)
                a_w[0::3], a_w[2::3] = 0.4 * math.sin(0.12 * i), 0.4 * math.cos(0.12 * i)
                bg.ingestDirect(t0 + i * 20_000_000, q_imu, a_w, np.array([0.05 * math.sin(0.05 * i), 1.68, 0.05 * math.cos(0.05 * i)]), np.array([0.0, math.sin(0.5 * ang), 0.0, math.cos(0.5 * ang)]), fresh, True, pl, True, pr, True, False, True, True, False)
            t_end = t0 + 260 * 20_000_000
            assert bg.solveWindowSyncForReplay(t_end, 0.5) is True and bg.advanceReplayPublish(t_end + 600_000_000) is True
            r = bg.getLatestResult(); assert r.valid is True
            outs.append((r.psiBgDeg.copy(), r.lsPub9x9.copy(), r.mBgDeg.copy(), int(r.solveSeq)))
        assert bg.isBuffersAllocated() is False and bg.allocatedArenaBytes() == 0
        gc.collect(); rss.append(proc.memory_info().rss)
    assert all(np.array_equal(outs[0][k], outs[4][k]) for k in range(3)) and outs[0][3] == outs[4][3]
    assert (rss[4] - rss[0]) / (1024.0 * 1024.0) < 16.0
    time.sleep(0.05)
    assert not [t.name for t in threading.enumerate() if t.is_alive() and t.ident not in t_before]
    assert len(proc.children(recursive=True)) == c_before and "torch" not in sys.modules

def test_ascii_and_scratch_path_hygiene() -> None:
    bad_token = "to_" + "delete"
    for p in (Path(m.__file__).resolve(), Path(__file__).resolve()):
        raw = p.read_bytes(); assert all(b <= 127 for b in raw) and bad_token not in raw.decode("ascii")
    assert "torch" not in sys.modules

def test_kotlin_parity_static_math() -> None:
    d, _ = _require_golden("bgref_static_math.json", need_rec=False)
    for c in d["cyclicJacobi6x6Eigenvalues"]:
        out = np.zeros(6); ret = B.cyclicJacobi6x6Eigenvalues(np.array(c["a"], dtype=np.float64), c["aOff"], out, np.zeros(36))
        assert abs(ret - c["minEigRet"]) < 1e-10 and _merr(out, c["outEigs6"]) < 1e-9
    for c in d["woodburyInfoPredict9x9"]:
        out = np.zeros(81); B.woodburyInfoPredict9x9(np.array(c["lPost81"], dtype=np.float64), np.array(c["qDiag9"], dtype=np.float64), out, np.zeros(81), np.zeros(81), np.zeros(81))
        assert _merr(out, c["outLPred81"]) < 1e-8
    for c in d["huber2dYawAlign3Out"]:
        out3, cnt = np.zeros(3), int(c["count"])
        B.huber2dYawAlign3Out(np.array(c["tx"], dtype=np.float64), np.array(c["tz"], dtype=np.float64), np.array(c["sx"], dtype=np.float64), np.array(c["sz"], dtype=np.float64), cnt, np.zeros(max(1, cnt), dtype=np.int32), np.zeros(max(1, cnt)), c["deltaHub"], c["nIter"], c["magThresh"], c["fsScale"], out3)
        assert _merr(out3, c["out3"]) < 1e-12
    assert all(abs(B.verticalYawRadFromMat3(np.array(c["r"], dtype=np.float64), c["off"]) - c["yawRad"]) < 1e-14 for c in d["verticalYawRadFromMat3"])
    assert all(abs(B.hmdYawRadFromMat3(np.array(c["r"], dtype=np.float64), c["off"]) - c["yawRad"]) < 1e-14 for c in d["hmdYawRadFromMat3"])
    assert all(B.sym9Index(i, j) == d["sym9Index"][i][j] for i in range(9) for j in range(9))
    with _bg() as bg:
        for c in d["zpSvf4AndD2"]:
            t_sec, x = np.array(c["tSec"], dtype=np.float64), np.array(c["x"], dtype=np.float64); oy, od2 = np.zeros_like(x), np.zeros_like(x)
            assert bg.runZpSvf4AndD2ForTest(t_sec, x, c["fcHz"], c["gapResetS"], oy, od2) is bool(c["ok"]) and _merr(oy, c["outY"]) < 1e-13 and _merr(od2, c["outD2"]) < 1e-10
    assert "torch" not in sys.modules

@pytest.mark.slow
@pytest.mark.parametrize("gold_name", ["bgref_5s_023041.json", "bgref_5s_065729.json"])
def test_kotlin_parity_5s_ingest_ring_aa(gold_name: str) -> None:
    g, rec_path = _require_golden(gold_name); assert rec_path is not None
    arr, t0_ns = _load_slimebin(rec_path, float(g["maxTSec"])); assert len(arr) == int(g["framesFed"])
    with _bg(bo=g["boneOffsets"]) as bg:
        u6 = np.zeros(6)
        for e in range(m.NUM_EDGES_TOTAL): bg.copyUNomForTest(e, u6); assert _merr(u6, g["uNom"][e]) < 1e-15
        _stream_slimebin(bg, arr, t0_ns, np.array(g["segPsiRc0"], dtype=np.float64), bool(g["anyLHandConn"]), bool(g["anyRHandConn"]))
        pre, post, last_now = g["preSolveState"], g["postSolveAt5s"], int(arr["now_ns"][-1])
        assert bg.getRingWriteCommitSeqForTest() == int(pre["writeCommitSeq"]) and abs(bg.getSimTimeSec(last_now) - float(pre["simTimeSec"])) < 1e-12
        assert abs(bg.getCausalStandHmdYForTest() - float(pre["causalStandHmdY"])) < 1e-12
        assert bg.getCurrentRc() == int(pre["currentRc"]) and bg.getCurrentMountEpoch() == int(pre["currentMountEpoch"])
        assert bg.allocatedArenaBytes() == int(g["allocatedArenaBytes"]) and bg.totalAllocatedBytes() == int(g["totalAllocatedBytes"])
        assert _merr([bg.readAaYForTest(ch) for ch in range(70)], pre["aaY70"]) < 1e-12
        acc3 = np.zeros(3)
        for s_idx, gold_row in enumerate(pre["ringAcc27PerSeq"]):
            row = [x for slot in range(9) if bg.readRingAccForTest(s_idx, slot, acc3) for x in acc3.tolist()]
            assert len(row) == 27 and _merr(row, gold_row) < 1e-12
        assert bg.solveWindowSyncForReplay(last_now, float(post["replayLatencyS"])) is bool(post["solveAt5sOk"])
        assert bg.advanceReplayPublish(last_now) is bool(post["advanceBeforeDelay"]) and bg.advanceReplayPublish(int(post["publishTargetNs"])) is bool(post["advanceAtDelay"])
        r, gr = bg.getLatestResult(), post["result"]
        assert r.valid is bool(gr["valid"]) and all(int(getattr(r, k)) == int(gr[k]) for k in ("solveSeq", "rc", "mountEpoch")) and r.obsState.tolist() == gr["obsState"]
        assert all(_merr(getattr(r, f), gr[f]) < tol for f, tol in (("psiBgDeg", 1e-9), ("sigmaBgDeg", 1e-9), ("lsPub9x9", 1e-8)))
    assert "torch" not in sys.modules

@pytest.mark.slow
@pytest.mark.parametrize("gold_name", ["bgref_5min_023041_9t.json", "bgref_5min_023041_6t.json", "bgref_5min_065729_9t.json"])
def test_kotlin_parity_5min_replay(gold_name: str) -> None:
    g, rec_path = _require_golden(gold_name); assert rec_path is not None
    arr, t0_ns = _load_slimebin(rec_path, float(g["maxTSec"]))
    assert len(arr) == int(g["framesFed"]) and g["resetTransitionsFed"] == [] and g["recenterEvents"] == []
    with _bg(bo=g["boneOffsets"]) as bg:
        psi = {int(k): np.array(v, dtype=np.float64) for k, v in g["segPsiByRc"].items()}.get(int(arr["rc"][0]), np.zeros(9))
        trigs, pubs = _stream_slimebin(bg, arr, t0_ns, psi, bool(g["anyLHandConn"]), bool(g["anyRHandConn"]), bool(g["isSixTracker"]), float(g["strideS"]), float(g["replayLatencyS"]))
        assert len(trigs) == len(g["solveTriggers"]) and len(pubs) == len(g["publishedResults"])
        for (f_py, ok_py, d_py), gt in zip(trigs, g["solveTriggers"]):
            assert f_py == int(gt["frameIdx"]) and ok_py is bool(gt["solveOk"]) and all(getattr(d_py, f) == gt["diagSummary"][f] for f in DIAG_FIELDS)
        pub_tols = (("psiBgDeg", 1e-8), ("sigmaBgDeg", 1e-8), ("lsPub9x9", 1e-6), ("uBg", 1e-10), ("gBg", 1e-7), ("rhsBg", 1e-8), ("minEigBg", 1e-8), ("mBgDeg", 1e-8), ("mountFisher", 1e-8), ("armCtrlDeffM", 1e-6), ("armCtrlSigmaDeg", 1e-6))
        for (f_py, r_py, s_py), gp in zip(pubs, g["publishedResults"]):
            gr, gs = gp["result"], gp["snapshot"]
            assert f_py == int(gp["frameIdx"]) and bool(r_py.valid) is bool(gr["valid"]) and all(int(getattr(r_py, k)) == int(gr[k]) for k in ("solveSeq", "rc", "mountEpoch", "armCtrlActiveMask"))
            assert r_py.obsState.tolist() == gr["obsState"] and [bool(x) for x in r_py.hasRhsBg] == gr["hasRhsBg"] and [bool(x) for x in r_py.slipCleanBg] == gr["slipCleanBg"]
            assert all(int(getattr(s_py, k)) == int(gs[k]) for k in ("greenStrapEdges", "obsSlots", "mountObservedSlots"))
            assert abs(r_py.tPubSec - float(gr["tPubSec"])) < 1e-12 and abs(r_py.tSolveSec - float(gr["tSolveSec"])) < 1e-12
            assert all(_merr(getattr(r_py, f), gr[f]) < tol for f, tol in pub_tols)
        fs = g["finalState"]; fp = fs["priors"]
        assert bg.getRingWriteCommitSeqForTest() == int(fs["writeCommitSeq"]) and abs(bg.getCausalStandHmdYForTest() - float(fs["causalStandHmdY"])) < 1e-12 and abs(bg.getLastExitedTSecForTest() - float(fs["lastExitedTSec"])) < 1e-12
        mu9, l81 = np.zeros(9), np.zeros(81)
        assert bg.copyYawPriorForTest(mu9, l81) is bool(fp["yawPrior"]["valid"]) and _merr(mu9, fp["yawPrior"]["mu"]) < 1e-10 and _merr(l81, fp["yawPrior"]["L"]) < 1e-9
        g36, rhs6 = np.zeros(36), np.zeros(6)
        for e, ge in enumerate(fp["strapPrior"]):
            g36.fill(0.0); rhs6.fill(0.0)
            assert bg.copyStrapPriorForTest(e, g36, rhs6) is bool(ge["valid"]) and _merr(g36, ge["g36"]) < 1e-7 and _merr(rhs6, ge["rhs6"]) < 1e-8
        mc, ms, mf = np.zeros(7), np.zeros(7), np.zeros(7); bg.copyMountPriorForTest(mc, ms, mf)
        assert _merr(mc, fp["mountPrior"]["c"]) < 1e-10 and _merr(ms, fp["mountPrior"]["s"]) < 1e-10 and _merr(mf, fp["mountPrior"]["f"]) < 1e-10
        cy, cl = np.zeros(m.NUM_EDGES_TOTAL), np.zeros(m.NUM_EDGES_TOTAL, dtype=bool)
        assert bg.copyCalEdgePriorForTest(cy, cl) == int(fp["calEdgePrior"]["rc"]) and _merr(cy, fp["calEdgePrior"]["yaw"]) < 1e-12 and cl.tolist() == fp["calEdgePrior"]["locked"]
    assert "torch" not in sys.modules


@pytest.mark.tier2
def test_worker_throttled_freerun_floor_zero_catchup_and_epoch_race() -> None:
    """Verify Python BackgroundReferenceEstimator workerLoop 15s floor, zero catch-up, stride sanitization, and epoch/release race."""
    assert m.STRIDE_S == 15.0 and B.STRIDE_S == 15.0
    base_ns = 10_000_000_000

    # 1. Epoch-bump and releaseBuffers race guard: worker_start_ns must NOT overwrite _lastSolveStartNs when stale/released.
    with _bg(worker=False) as bg_race:
        bg_race.runMountingPass = False
        bg_race.runArmFixB = False
        _ingest_n(bg_race, base_ns, 50)
        stale_ep = bg_race.solveEpoch.get() + 1
        assert bg_race.executeWindowSolve(bg_race.writeCommitSeq.get(), bg_race.currentSimTimeSec(), stale_ep, True, bg_race.nominalLagS, True, worker_start_ns=base_ns + 20_000_000_000) is False
        assert bg_race.getLastSolveStartNsForTest() == 0
        bg_race.releaseBuffers()
        assert bg_race.executeWindowSolve(50, 1.0, bg_race.solveEpoch.get(), True, bg_race.nominalLagS, True, worker_start_ns=base_ns + 20_000_000_000) is False
        assert bg_race.getLastSolveStartNsForTest() == 0
        # Stride sanitization: NaN -> STRIDE_S (15.0), < 1.0 -> 1.0
        bg_race.solveStrideS = float("nan")
        assert bg_race._safe_stride_s() == 15.0
        bg_race.solveStrideS = 0.25
        assert bg_race._safe_stride_s() == 1.0

    # 2. Live workerLoop throttled free-run: 15s floor, immediate launch after 22s CPU-lagged solve, zero catch-up burst.
    with _bg(worker=True) as bg:
        bg.runMountingPass = False
        bg.runArmFixB = False
        bg.startWorker()

        def wait_solves(target: int, timeout_s: float = 5.0) -> bool:
            dl = time.monotonic() + timeout_s
            while time.monotonic() < dl:
                if bg.solvesCompleted >= target:
                    return True
                time.sleep(0.01)
            return bg.solvesCompleted >= target

        # 0..10.0 s (< 15.0 s floor): 0 solves
        _ingest_n(bg, base_ns, 500, start=0)
        time.sleep(0.08)
        assert bg.solvesCompleted == 0 and bg.getLastSolveStartNsForTest() == 0

        # 10.0..15.5 s (>= 15.0 s floor): Solve #1 launches
        _ingest_n(bg, base_ns, 775, start=500)
        assert wait_solves(1), "Solve #1 must complete once elapsed >= 15.0 s"
        s1_ns = bg.getLastSolveStartNsForTest()
        assert s1_ns >= base_ns + 15_000_000_000

        # Pause Solve #2 mid-flight after _lastSolveStartNs is recorded inside arenaLock
        entered = threading.Event()
        release = threading.Event()
        orig_adv = bg.advanceReplayPublish

        def _hooked_adv(now_ns: int) -> bool:
            if not entered.is_set():
                entered.set()
                release.wait(timeout=5.0)
            return orig_adv(now_ns)

        bg.advanceReplayPublish = _hooked_adv
        # Advance 15.5 s (t: 15.5 -> 31.0 s) -> triggers Solve #2
        _ingest_n(bg, base_ns, 1550, start=775)
        assert entered.wait(timeout=5.0), "Solve #2 must launch once elapsed >= 15.0 s"
        s2_ns = bg.getLastSolveStartNsForTest()
        assert s2_ns - s1_ns >= 15_000_000_000

        # Simulate 22.0 s CPU lag while Solve #2 is in flight (t: 31.0 -> 53.0 s)
        _ingest_n(bg, base_ns, 2650, start=1550)
        last_lag_ns = base_ns + 2649 * 20_000_000
        release.set()

        # Solve #2 finishes with elapsed = 22.0 s >= 15.0 s -> Solve #3 launches immediately anchored to last_lag_ns
        assert wait_solves(3), "Solve #3 must launch immediately after 22s CPU-lagged Solve #2"
        s3_ns = bg.getLastSolveStartNsForTest()
        assert s3_ns == last_lag_ns

        # Advance only 10.0 s (t: 53.0 -> 63.0 s): ZERO catch-up burst
        _ingest_n(bg, base_ns, 3150, start=2650)
        time.sleep(0.08)
        assert bg.solvesCompleted == 3, "Zero catch-up: Solve #4 must not fire before full 15.0 s after Solve #3"

        # Advance another 6.0 s (total 16.0 s >= 15.0 s since Solve #3): Solve #4 launches
        _ingest_n(bg, base_ns, 3450, start=3150)
        assert wait_solves(4), "Solve #4 must launch once full 15.0 s elapses after Solve #3"
        assert bg.getLastSolveStartNsForTest() - s3_ns >= 15_000_000_000
    assert "torch" not in sys.modules
