"""Phase C1 BackgroundReferenceEstimator offline lifecycle, hygiene, and Kotlin parity tests.

Covers:
1. Always-on offline unit & lifecycle tests:
   - CooperativePacer deterministic no-op and paced yield/abort behavior
   - Lazy _Arena allocation (0 B disabled -> 6,800,029 B <= 6.50 MiB -> 0 B released/shutdown)
   - pendingResetTimeSlotIdx paused-calibration timestamping and arena-is-None -> ResetType.START
   - useCalDebias + CAL_PRIOR_HIST_CAP = 8 ring wrap and START vs reset-anchored gating
   - onMountingReset(yawResetIncluded=False/True) vs onFullReset vs onYawReset
   - 6T / 7T / 9T slot/edge masking and optical slot masking
   - run_arm_circular_hmm_1d_batch CPU FP64 parity vs _ArmHmmMixin.runArmCircularHmm1d
     plus strict ``"torch" not in sys.modules``
   - 5-cycle clean start/shutdown RSS (< 16 MB steady growth, Cycle 1 == Cycle 5 determinism,
     0 child/zombie processes, 0 lingering daemon threads)
   - Pure ASCII and zero scratch-path hygiene checks
2. Compiled Kotlin 0b6adc1a4 differential parity tests (gated by ``SHARK_PY_GOLDEN_DIR``
   and ``SHARK_PY_RECORDINGS_DIR``; skipped cleanly if unset):
   - bgref_static_math.json (all 7 static/test math helpers incl. zpSvf4AndD2)
   - bgref_5s_023041.json & bgref_5s_065729.json (ingest, 70 AA channels, ringAcc, 5s solve/publish)
   - bgref_5min_023041_9t.json, bgref_5min_023041_6t.json, bgref_5min_065729_9t.json
     (all 11 triggers & 11 publishes across 0..335 s + finalState priors)
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pytest

from shark_py.shark import bg_reference_estimator as bg_mod
from shark_py.shark.bg_reference_estimator import (
    ARM_HMM_K,
    ARM_HMM_K7_STEP,
    ARM_HMM_DT_BIN_S,
    ARM_HMM_Q_DEG_RT_S,
    ARM_HMM_RST_CONT_SIG_DEG,
    ARM_HMM_RST_P_SLIP,
    ARM_HMM_RST_SLIP_SIG_DEG,
    BM_MFAR,
    BM_SEG,
    BM_SIGLOC,
    BM_SLOC,
    BM_THSM,
    BM_TSESS,
    CAL_PRIOR_HIST_CAP,
    DEG_TO_RAD,
    HMM_BIN_META_OFF,
    HMM_BIN_META_STRIDE,
    HMM_LL_OFF,
    LOCW_KERN_WORK,
    MAX_ARENA_BYTES,
    NUM_EDGES_TOTAL,
    NUM_IMUS,
    BackgroundReferenceEstimator,
    BackgroundReferenceResult,
    BackgroundReferenceSnapshot,
    CooperativePacer,
    DiagSummary,
    ResetType,
    run_arm_circular_hmm_1d_batch,
)

HEADER_BYTES = 32
RECORD_BYTES = 776
N_IMUS = 9


# ---------------------------------------------------------------------------
# Helpers for golden discovery and exact BgRefParityOracle.java stream feeding
# ---------------------------------------------------------------------------


def _require_golden_and_rec_dirs() -> tuple[Path, Path]:
    g_env = os.environ.get("SHARK_PY_GOLDEN_DIR", "").strip()
    r_env = os.environ.get("SHARK_PY_RECORDINGS_DIR", "").strip()
    if not g_env or not r_env:
        pytest.skip("Set SHARK_PY_GOLDEN_DIR and SHARK_PY_RECORDINGS_DIR to run Kotlin parity tests")
    g_dir = Path(g_env) / "bgref_probe"
    r_dir = Path(r_env)
    if not g_dir.is_dir():
        pytest.skip(f"Golden directory missing: {g_dir}")
    if not r_dir.is_dir():
        pytest.skip(f"Recordings directory missing: {r_dir}")
    return g_dir, r_dir


def _norm_quat_f32_to_f64(
    qx: np.ndarray, qy: np.ndarray, qz: np.ndarray, qw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of BgRefParityOracle.normQuatXyzwInto (FP64 norm -> FP32 inv -> FP64)."""
    n2 = (
        qx.astype(np.float64) ** 2
        + qy.astype(np.float64) ** 2
        + qz.astype(np.float64) ** 2
        + qw.astype(np.float64) ** 2
    )
    bad = (n2 <= 1e-12) | (~np.isfinite(n2))
    safe_n2 = np.where(bad, 1.0, n2)
    inv = (1.0 / np.sqrt(safe_n2)).astype(np.float32)
    ox = np.where(bad, 0.0, (qx * inv).astype(np.float64))
    oy = np.where(bad, 0.0, (qy * inv).astype(np.float64))
    oz = np.where(bad, 0.0, (qz * inv).astype(np.float64))
    ow = np.where(bad, 1.0, (qw * inv).astype(np.float64))
    return ox, oy, oz, ow


def _load_slimebin_prefix(path: Path, max_t_sec: float) -> tuple[np.ndarray, int]:
    raw = path.read_bytes()
    assert raw[:8] == b"SLIMEHR1", f"Unexpected slimebin magic in {path}"
    n_total = (len(raw) - HEADER_BYTES) // RECORD_BYTES
    imu_dt = np.dtype(
        [("qr", "<f4", (4,)), ("qa", "<f4", (4,)), ("acc", "<f4", (3,)), ("age", "<f4")]
    )
    rec_dt = np.dtype(
        [
            ("now_ns", "<i8"),
            ("wall_ms", "<i8"),
            ("flags", "<i4"),
            ("rc", "<i4"),
            ("hmd_pos", "<f4", (3,)),
            ("hmd_quat", "<f4", (4,)),
            ("hmd_age", "<f4"),
            ("lh_pos", "<f4", (3,)),
            ("lh_quat", "<f4", (4,)),
            ("lh_age", "<f4"),
            ("rh_pos", "<f4", (3,)),
            ("rh_quat", "<f4", (4,)),
            ("rh_age", "<f4"),
            ("imus", imu_dt, (9,)),
            ("pad", "<u1", (RECORD_BYTES - (120 + 9 * 48),)),
        ]
    )
    assert rec_dt.itemsize == RECORD_BYTES
    arr = np.frombuffer(raw, dtype=rec_dt, offset=HEADER_BYTES, count=n_total)
    t0_ns = int(arr["now_ns"][0])
    t_s = (arr["now_ns"].astype(np.int64) - t0_ns) * 1e-9
    mask = t_s <= max_t_sec
    n_keep = int(np.argmin(mask)) if not bool(np.all(mask)) else len(arr)
    return arr[:n_keep], t0_ns


def _make_configured_bgref(bone_offsets: dict[str, float]) -> BackgroundReferenceEstimator:
    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    bg.setEnabledState(True)
    bg.nominalLagS = BackgroundReferenceEstimator.LAG_NOMINAL_S
    bg.setBoneOffsets(
        bone_offsets["headShift"],
        bone_offsets["neckLength"],
        bone_offsets["upperChestLen"],
        bone_offsets["chestLen"],
        bone_offsets["waistLen"],
        bone_offsets["hipLen"],
        bone_offsets["hipsWidth"],
        bone_offsets["upperLegLen"],
        bone_offsets["lowerLegLen"],
        bone_offsets["shouldersWidth"],
        bone_offsets["shouldersDistance"],
        bone_offsets["upperArmLen"],
        bone_offsets["lowerArmLen"],
    )
    bg.onFullReset()
    return bg


def _age_ms_from_tick(now_ns: int, conn: bool, age_f32: float) -> float:
    tick = (
        (now_ns - int(round(age_f32 * 1_000_000.0)))
        if (conn and age_f32 >= 0.0)
        else (0 if conn else max(1, now_ns - 1_000_000_000))
    )
    return max(0.0, (now_ns - tick) * 1e-6) if tick > 0 else 0.0


def _clone_result(src: BackgroundReferenceResult) -> BackgroundReferenceResult:
    dst = BackgroundReferenceResult()
    dst.copyFrom(src)
    return dst


def _synth_identity_frame(
    now_ns: int,
    hmd_y: float = 1.65,
    mode_6t: bool = False,
    has_l_arm: bool = True,
    has_r_arm: bool = True,
    pause_flag: bool = False,
) -> tuple[Any, ...]:
    t_s = (now_ns % 10_000_000_000_000) * 1e-9
    q_imu = np.zeros(N_IMUS * 4, dtype=np.float64)
    q_imu[3::4] = 1.0
    a_world = np.zeros(N_IMUS * 3, dtype=np.float64)
    # Non-zero smooth HMD micro-motion so the HMD freeze detector treats tracking as live
    p_hmd = np.array(
        [0.02 * math.sin(2.0 * t_s), hmd_y + 0.005 * math.cos(1.5 * t_s), 0.02 * math.cos(2.0 * t_s)],
        dtype=np.float64,
    )
    q_hmd = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    fresh = np.ones(N_IMUS, dtype=bool)
    if mode_6t:
        fresh[1] = False
        fresh[7] = False
        fresh[8] = False
    if not has_l_arm:
        fresh[7] = False
    if not has_r_arm:
        fresh[8] = False
    p_lh = np.array([-0.3, hmd_y - 0.35, -0.2], dtype=np.float64)
    p_rh = np.array([0.3, hmd_y - 0.35, -0.2], dtype=np.float64)
    return (
        now_ns,
        q_imu,
        a_world,
        p_hmd,
        q_hmd,
        fresh,
        True,
        p_lh,
        has_l_arm,
        p_rh,
        has_r_arm,
        mode_6t,
        has_l_arm,
        has_r_arm,
        pause_flag,
    )


# ---------------------------------------------------------------------------
# 1. Always-on offline tests
# ---------------------------------------------------------------------------


def test_cooperative_pacer_noop_and_yield_abort() -> None:
    # Deterministic no-op mode (enabled=False)
    pacer_off = CooperativePacer(budgetNs=100_000, parkNs=5_000_000, checkStride=4, enabled=False)
    pacer_off.beginPass(1)
    for _ in range(100):
        assert pacer_off.maybeYield() is False
    assert pacer_off.yieldCount == 0
    assert pacer_off.totalParkNs == 0
    assert pacer_off.shouldAbort() is False
    pacer_off.endPass()
    assert pacer_off.isPassActive() is False

    # Paced yield + abort with deterministic fake clock hooks
    class _FakeHooks:
        def __init__(self) -> None:
            self.now = 1_000_000
            self.epoch = 5
            self.parks: list[int] = []

        def nanoTime(self) -> int:
            self.now += 200_000
            return self.now

        def parkNanos(self, ns: int) -> None:
            self.parks.append(int(ns))
            self.now += int(ns)

        def currentEpoch(self) -> int:
            return self.epoch

    hooks = _FakeHooks()
    pacer = CooperativePacer(budgetNs=300_000, parkNs=1_000_000, checkStride=2, hooks=hooks, enabled=True)
    pacer.beginPass(5)
    # Trigger a budget-exceeded park
    aborted = False
    for _ in range(10):
        if pacer.maybeYield():
            aborted = True
            break
    assert aborted is False
    assert pacer.yieldCount >= 1
    assert len(hooks.parks) == pacer.yieldCount
    assert pacer.totalParkNs > 0
    assert 0.0 < pacer.dutyCycle() < 1.0

    # Epoch mismatch must abort immediately on check
    hooks.epoch = 6
    assert pacer.shouldAbort(hooks.epoch) is True
    assert pacer.maybeYieldNow(hooks.epoch) is True
    pacer.endPass()

    # Explicit requestAbort must abort even when epoch matches
    pacer.reset()
    hooks.epoch = 7
    pacer.beginPass(7)
    assert pacer.shouldAbort(hooks.epoch) is False
    pacer.requestAbort()
    assert pacer.isAbortRequested() is True
    assert pacer.shouldAbort(hooks.epoch) is True
    assert pacer.maybeYieldNow(hooks.epoch) is True
    pacer.clearAbort()
    assert pacer.isAbortRequested() is False
    pacer.endPass()


def test_lazy_arena_allocation_and_release() -> None:
    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        # Starts unallocated (0 B arena)
        assert bg.isBuffersAllocated() is False
        assert bg.allocatedArenaBytes() == 0
        snap0 = bg.getSnapshot()
        assert snap0.buffersAllocated is False
        assert snap0.allocatedBytes == bg.totalAllocatedBytes()

        # Disabled ingest must not allocate arena
        bg.setEnabledState(False)
        assert bg.isBuffersAllocated() is False
        assert bg.allocatedArenaBytes() == 0
        assert bg.ingestDirect(*_synth_identity_frame(10_000_000_000)) is False
        assert bg.isBuffersAllocated() is False
        assert bg.allocatedArenaBytes() == 0

        # Enabling + ingesting allocates exact arena (6,800,029 B; total <= 6.50 MiB)
        bg.setEnabledState(True)
        assert bg.ingestDirect(*_synth_identity_frame(10_000_000_000)) is True
        assert bg.isBuffersAllocated() is True
        arena_bytes = bg.allocatedArenaBytes()
        total_bytes = bg.totalAllocatedBytes()
        assert arena_bytes == 6_800_029
        assert total_bytes <= MAX_ARENA_BYTES
        assert total_bytes <= int(6.50 * 1024 * 1024)

        # releaseBuffers() drops arena back to 0 B
        bg.releaseBuffers()
        assert bg.isBuffersAllocated() is False
        assert bg.allocatedArenaBytes() == 0

        # Re-allocates cleanly and frees on shutdown()
        assert bg.ensureBuffersAllocated() is True
        assert bg.allocatedArenaBytes() == 6_800_029
        bg.shutdown()
        assert bg.isBuffersAllocated() is False
        assert bg.allocatedArenaBytes() == 0
    finally:
        bg.shutdown()


def test_pending_reset_time_slot_and_cold_start_no_alloc() -> None:
    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        # 1. Cold-start reset with arena is None: zero lazy alloc, zero buffered reset events
        #    (first ingested segment starts as ResetType.START, not a fabricated frame-0 FULL)
        assert bg.isBuffersAllocated() is False
        bg.onFullReset()
        assert bg.isBuffersAllocated() is False
        assert bg.allocatedArenaBytes() == 0
        assert bg.resetRingCount == 0
        assert bg.pendingResetTimeSlotIdx == -1
        assert bg.getCurrentRc() == 1
        assert bg.getCurrentMountEpoch() == 1

        # 2. Ingest initial active frames at t=0..1 s
        t0 = 50_000_000_000
        for i in range(60):
            bg.ingestDirect(*_synth_identity_frame(t0 + i * 20_000_000))
        assert bg.isBuffersAllocated() is True
        assert bg.resetRingCount == 0
        seq_before_pause = bg.getRingWriteCommitSeqForTest()
        assert seq_before_pause >= 50

        # 3. Enter paused-for-calibration state; trigger yaw reset while paused
        bg.setPausedForCalibrationState(True)
        bg.onYawReset()
        slot = bg.pendingResetTimeSlotIdx
        assert slot >= 0
        assert bg.arena is not None
        assert int(bg.arena.rstType[slot]) == ResetType.YAW.code
        t_recorded_during_pause = float(bg.arena.rstTSec[slot])

        # Resume after a 3-second calibration pause; first post-pause frame must stamp rstTSec[slot]
        # to the post-pause session time strictly before writeCommitSeq increments
        bg.setPausedForCalibrationState(False)
        t_post_pause = t0 + 60 * 20_000_000 + 3_000_000_000
        expected_post_t = (t_post_pause - t0) * 1e-9
        assert bg.ingestDirect(*_synth_identity_frame(t_post_pause)) is True
        assert bg.pendingResetTimeSlotIdx == -1
        assert abs(float(bg.arena.rstTSec[slot]) - expected_post_t) < 1e-9
        assert float(bg.arena.rstTSec[slot]) > t_recorded_during_pause + 2.5
    finally:
        bg.shutdown()


def test_use_cal_debias_ring_wrap_and_start_vs_reset_anchor() -> None:
    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        assert CAL_PRIOR_HIST_CAP == 8
        assert bg.useCalDebias is True
        assert bg.ensureBuffersAllocated() is True
        a = bg.arena
        assert a is not None

        # Ring wrap across 11 distinct rc values (capacity = 8)
        for rc_val in range(1, 12):
            yaw9 = np.full(NUM_EDGES_TOTAL, float(rc_val) * 0.05, dtype=np.float64)
            locked9 = np.array([(i % 2) == (rc_val % 2) for i in range(NUM_EDGES_TOTAL)], dtype=bool)
            bg.putCalPriorInSnap(a, rc_val, yaw9, locked9)

        # Oldest 3 (rc=1,2,3) must have been evicted; rc=4..11 must be retained
        for evicted_rc in (1, 2, 3):
            assert bg.findCalPriorSlot(a.snapCalPriorRc, evicted_rc) == -1
        for kept_rc in range(4, 12):
            slot = bg.findCalPriorSlot(a.snapCalPriorRc, kept_rc)
            assert 0 <= slot < CAL_PRIOR_HIST_CAP
            off = slot * NUM_EDGES_TOTAL
            assert np.allclose(a.snapCalPriorEdgeYaw[off : off + NUM_EDGES_TOTAL], float(kept_rc) * 0.05)

        # Updating an existing rc must overwrite in place without advancing write index
        wr_before = a.snapCalPriorWriteIdx
        slot_7 = bg.findCalPriorSlot(a.snapCalPriorRc, 7)
        new_yaw = np.full(NUM_EDGES_TOTAL, 0.77, dtype=np.float64)
        bg.putCalPriorInSnap(a, 7, new_yaw, np.ones(NUM_EDGES_TOTAL, dtype=bool))
        assert bg.findCalPriorSlot(a.snapCalPriorRc, 7) == slot_7
        assert a.snapCalPriorWriteIdx == wr_before
        off_7 = slot_7 * NUM_EDGES_TOTAL
        assert np.allclose(a.snapCalPriorEdgeYaw[off_7 : off_7 + NUM_EDGES_TOTAL], 0.77)

        # START vs reset-anchored gating (with useCalDebias toggle)
        t0 = 100_000_000_000
        # Segment 0 (START): 5 s of stationary data
        for i in range(250):
            bg.ingestDirect(*_synth_identity_frame(t0 + i * 20_000_000))
        # Yaw reset -> Segment 1 (reset-anchored)
        bg.onYawReset()
        for i in range(250, 500):
            bg.ingestDirect(*_synth_identity_frame(t0 + i * 20_000_000))

        # With useCalDebias=True, yawChainsSmoothed == 0 (Fix A disabled)
        bg.useCalDebias = True
        assert bg.solveWindowSyncForReplay(t0 + 500 * 20_000_000, 0.5) is True
        d_on = bg.getLastDiagSummary()
        assert d_on.segmentsSolved == 2
        assert d_on.yawChainsSmoothed == 0

        # With useCalDebias=False, Fix A multi-segment yaw chain smoothing activates
        bg.useCalDebias = False
        assert bg.solveWindowSyncForReplay(t0 + 500 * 20_000_000, 0.5) is True
        d_off = bg.getLastDiagSummary()
        assert d_off.segmentsSolved == 2
        assert d_off.yawChainsSmoothed >= 1
    finally:
        bg.shutdown()


def test_reset_types_mounting_only_vs_mounting_vs_full_vs_yaw() -> None:
    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        assert bg.ensureBuffersAllocated() is True
        a = bg.arena
        assert a is not None
        t0 = 20_000_000_000
        bg.ingestDirect(*_synth_identity_frame(t0))

        rc0 = bg.getCurrentRc()
        me0 = bg.getCurrentMountEpoch()

        # 1. onMountingReset(yawResetIncluded=False) -> MOUNTING_ONLY: rc++, mountEpoch++
        bg.onMountingReset(yawResetIncluded=False)
        assert bg.getCurrentRc() == rc0 + 1
        assert bg.getCurrentMountEpoch() == me0 + 1
        assert int(a.rstType[(bg.resetRingWriteIdx - 1) & 31]) == ResetType.MOUNTING_ONLY.code
        bg.ingestDirect(*_synth_identity_frame(t0 + 20_000_000))

        # 2. onMountingReset(yawResetIncluded=True) -> MOUNTING: rc++, mountEpoch++
        rc1, me1 = bg.getCurrentRc(), bg.getCurrentMountEpoch()
        bg.onMountingReset(yawResetIncluded=True)
        assert bg.getCurrentRc() == rc1 + 1
        assert bg.getCurrentMountEpoch() == me1 + 1
        assert int(a.rstType[(bg.resetRingWriteIdx - 1) & 31]) == ResetType.MOUNTING.code
        bg.ingestDirect(*_synth_identity_frame(t0 + 40_000_000))

        # 3. onFullReset() -> FULL: rc++, mountEpoch++
        rc2, me2 = bg.getCurrentRc(), bg.getCurrentMountEpoch()
        bg.onFullReset()
        assert bg.getCurrentRc() == rc2 + 1
        assert bg.getCurrentMountEpoch() == me2 + 1
        assert int(a.rstType[(bg.resetRingWriteIdx - 1) & 31]) == ResetType.FULL.code
        bg.ingestDirect(*_synth_identity_frame(t0 + 60_000_000))

        # 4. onYawReset() -> YAW: rc++, mountEpoch unchanged
        rc3, me3 = bg.getCurrentRc(), bg.getCurrentMountEpoch()
        bg.onYawReset()
        assert bg.getCurrentRc() == rc3 + 1
        assert bg.getCurrentMountEpoch() == me3
        assert int(a.rstType[(bg.resetRingWriteIdx - 1) & 31]) == ResetType.YAW.code
    finally:
        bg.shutdown()


def test_6t_7t_9t_and_optical_slot_masking() -> None:
    # Verify 6T, 7T (waist present, no arms), and 9T topology flags survive solve + publish
    for label, mode_6t, has_l, has_r in (
        ("6T", True, False, False),
        ("7T", False, False, False),
        ("9T", False, True, True),
    ):
        bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
        try:
            t0 = 30_000_000_000
            for i in range(260):
                bg.ingestDirect(
                    *_synth_identity_frame(
                        t0 + i * 20_000_000,
                        mode_6t=mode_6t,
                        has_l_arm=has_l,
                        has_r_arm=has_r,
                    )
                )
            t_end = t0 + 260 * 20_000_000
            assert bg.solveWindowSyncForReplay(t_end, 0.5) is True
            assert bg.advanceReplayPublish(t_end + 600_000_000) is True
            res = bg.getLatestResult()
            assert res.valid is True, f"{label} did not produce valid result"
            assert res.topologyMode6T is mode_6t
            assert res.hasLeftArm is has_l
            assert res.hasRightArm is has_r
            if mode_6t:
                assert int(res.obsState[1]) == 0
                assert int(res.obsState[7]) == 0
                assert int(res.obsState[8]) == 0
            elif not has_l and not has_r:
                assert int(res.obsState[7]) == 0
                assert int(res.obsState[8]) == 0
        finally:
            bg.shutdown()

    # Verify optical slot masking (zeroOpticalResultSlots)
    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        res = BackgroundReferenceResult()
        res.valid = True
        res.psiBgDeg[:] = np.arange(1, 10, dtype=np.float64) * 5.0
        res.sigmaBgDeg[:] = 4.0
        res.obsState[:] = 2
        res.lsPub9x9[:] = np.eye(9, dtype=np.float64).ravel() * 10.0
        res.mBgDeg[:] = 3.0
        res.mountFisher[:] = 25.0
        res.armCtrlActiveMask = 3
        res.armCtrlDeffM[:] = 0.45
        res.armCtrlSigmaDeg[:] = 6.0

        # Mask HIP (slot 0) and LEFT_UPPER_ARM (slot 7) as external 6DoF optical
        opt_mask = (1 << 0) | (1 << 7)
        bg.zeroOpticalResultSlots(res, opt_mask)

        for s in (0, 7):
            assert res.psiBgDeg[s] == 0.0
            assert res.obsState[s] == 0
            assert np.all(res.lsPub9x9[s * 9 : s * 9 + 9] == 0.0)
            assert np.all(res.lsPub9x9[s::9] == 0.0)
        assert res.mBgDeg[0] == 0.0
        assert res.mountFisher[0] == 0.0
        assert (res.armCtrlActiveMask & 1) == 0
        assert (res.armCtrlActiveMask & 2) == 2
        # Unmasked IMU slot 2 (CHEST) must remain untouched
        assert res.psiBgDeg[2] == 15.0
        assert res.obsState[2] == 2
        assert res.lsPub9x9[2 * 9 + 2] == 10.0
        assert res.mBgDeg[2] == 3.0
        assert res.mountFisher[2] == 25.0
    finally:
        bg.shutdown()


def test_arm_hmm_batch_cpu_parity_and_no_torch_import() -> None:
    rng = np.random.default_rng(20261203)
    n_bins = 24
    k_bins = ARM_HMM_K
    q_rad = ARM_HMM_Q_DEG_RT_S * DEG_TO_RAD
    slip_sig_rad = ARM_HMM_RST_SLIP_SIG_DEG * DEG_TO_RAD

    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        assert bg.ensureBuffersAllocated() is True
        a = bg.arena
        assert a is not None

        # Case A: continuous single-segment sequence + Case B: sequence with a pure-yaw reset at transition 10 -> 11
        batch_ll = np.zeros((2, n_bins, k_bins), dtype=np.float64)
        reset_masks = np.zeros((2, n_bins - 1), dtype=bool)
        fwd_kernels = np.zeros((2, n_bins - 1, k_bins), dtype=np.float64)
        bwd_kernels = np.zeros((2, n_bins - 1, k_bins), dtype=np.float64)
        ref_th = np.zeros((2, n_bins), dtype=np.float64)
        ref_sig = np.zeros((2, n_bins), dtype=np.float64)
        ref_sloc = np.zeros((2, n_bins), dtype=np.float64)
        ref_mfar = np.zeros((2, n_bins), dtype=np.float64)

        for b_idx in range(2):
            ll = -0.5 * ((rng.standard_normal((n_bins, k_bins)) * 0.4) ** 2)
            # Inject strong modal signal so MAP / circular mean / far-mode margin are non-trivial
            for m in range(n_bins):
                center = (35 + m * 2 + b_idx * 40) % k_bins
                d = np.minimum(np.abs(np.arange(k_bins) - center), k_bins - np.abs(np.arange(k_bins) - center))
                ll[m] += -0.08 * (d ** 2)
                if m % 5 == 0:
                    alt = (center + 70) % k_bins
                    da = np.minimum(np.abs(np.arange(k_bins) - alt), k_bins - np.abs(np.arange(k_bins) - alt))
                    ll[m] = np.logaddexp(ll[m], -0.10 * (da ** 2) - 2.0)
            batch_ll[b_idx] = ll

            # Populate arena for scalar runArmCircularHmm1d
            a.chainDhw.fill(0.0)
            a.chainLDiff.fill(0.0)
            has_reset = (b_idx == 1)
            if has_reset:
                dhw = 0.42
                a.chainDhw[1 * NUM_IMUS + 7] = dhw
                a.chainLDiff[1 * NUM_IMUS + 7] = 1.2
                # Transition m=10 -> m+1=11 is edge index 10
                reset_masks[b_idx, 10] = True
                sig_c = math.hypot(ARM_HMM_RST_CONT_SIG_DEG * DEG_TO_RAD, q_rad * math.sqrt(ARM_HMM_DT_BIN_S))
                bg.buildArmWrappedGaussianKernel(-dhw, sig_c, ARM_HMM_RST_P_SLIP, slip_sig_rad, a.gridLocW, LOCW_KERN_WORK)
                fwd_kernels[b_idx, 10] = a.gridLocW[LOCW_KERN_WORK : LOCW_KERN_WORK + k_bins]
                bg.buildArmWrappedGaussianKernel(dhw, sig_c, ARM_HMM_RST_P_SLIP, slip_sig_rad, a.gridLocW, LOCW_KERN_WORK)
                bwd_kernels[b_idx, 10] = a.gridLocW[LOCW_KERN_WORK : LOCW_KERN_WORK + k_bins]

            for m in range(n_bins):
                bm_off = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
                a.gridObs[bm_off + BM_TSESS] = float(m) * ARM_HMM_DT_BIN_S
                a.gridObs[bm_off + BM_SEG] = 1.0 if (has_reset and m >= 11) else 0.0
                ll_off = HMM_LL_OFF + m * k_bins
                a.gridObs[ll_off : ll_off + k_bins] = ll[m]

            ok = bg.runArmCircularHmm1d(
                a=a,
                side=0,
                armSlot=7,
                nBins=n_bins,
                isFirstResetAnchor=False,
                canUseExitPrior=False,
                snapPriorTSec=0.0,
                tNextStartSess=1e9,
                useWarmStart=False,
                epoch=bg.getCurrentMountEpoch(),
                paced=False,
                startSeq=0,
            )
            assert ok is True
            for m in range(n_bins):
                bm_off = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
                ref_th[b_idx, m] = float(a.gridObs[bm_off + BM_THSM])
                ref_sig[b_idx, m] = float(a.gridObs[bm_off + BM_SIGLOC])
                ref_sloc[b_idx, m] = float(a.gridObs[bm_off + BM_SLOC])
                ref_mfar[b_idx, m] = float(a.gridObs[bm_off + BM_MFAR])

        out = run_arm_circular_hmm_1d_batch(
            log_liks=batch_ll,
            k7_step=ARM_HMM_K7_STEP,
            reset_masks=reset_masks,
            reset_kernels=(fwd_kernels, bwd_kernels),
            log_p_init=None,
            device="cpu",
            dtype="float64",
        )
        assert np.max(np.abs(out["th_sm"] - ref_th)) < 1e-12
        assert np.max(np.abs(out["sig_loc"] - ref_sig)) < 1e-11
        assert np.max(np.abs(out["s_loc"] - ref_sloc)) < 1e-12
        assert np.max(np.abs(out["m_far"] - ref_mfar)) < 1e-11
        assert "torch" not in sys.modules
    finally:
        bg.shutdown()


def test_five_cycle_lifecycle_rss_determinism_and_zero_zombies() -> None:
    proc = psutil.Process(os.getpid())
    threads_before = {t.ident for t in threading.enumerate()}
    children_before = len(proc.children(recursive=True))

    cycle_outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    rss_after_cycle: list[int] = []

    for cyc in range(5):
        bg = BackgroundReferenceEstimator(startBackgroundWorker=True)
        try:
            bg.setEnabledState(True)
            bg.onFullReset()
            t0 = 1_000_000_000_000
            for i in range(260):
                ang = 0.002 * i
                q_imu = np.zeros(N_IMUS * 4, dtype=np.float64)
                q_imu[1::4] = math.sin(0.5 * ang)
                q_imu[3::4] = math.cos(0.5 * ang)
                a_world = np.zeros(N_IMUS * 3, dtype=np.float64)
                a_world[0::3] = 0.4 * math.sin(0.12 * i)
                a_world[2::3] = 0.4 * math.cos(0.12 * i)
                p_hmd = np.array([0.05 * math.sin(0.05 * i), 1.68, 0.05 * math.cos(0.05 * i)], dtype=np.float64)
                q_hmd = np.array([0.0, math.sin(0.5 * ang), 0.0, math.cos(0.5 * ang)], dtype=np.float64)
                fresh = np.ones(N_IMUS, dtype=bool)
                bg.ingestDirect(
                    t0 + i * 20_000_000,
                    q_imu,
                    a_world,
                    p_hmd,
                    q_hmd,
                    fresh,
                    True,
                    np.array([-0.3, 1.3, -0.2], dtype=np.float64),
                    True,
                    np.array([0.3, 1.3, -0.2], dtype=np.float64),
                    True,
                    False,
                    True,
                    True,
                    False,
                )
            t_end = t0 + 260 * 20_000_000
            assert bg.solveWindowSyncForReplay(t_end, 0.5) is True
            assert bg.advanceReplayPublish(t_end + 600_000_000) is True
            res = bg.getLatestResult()
            assert res.valid is True
            cycle_outputs.append(
                (
                    res.psiBgDeg.copy(),
                    res.lsPub9x9.copy(),
                    res.mBgDeg.copy(),
                    int(res.solveSeq),
                )
            )
        finally:
            bg.shutdown()
        assert bg.isBuffersAllocated() is False
        assert bg.allocatedArenaBytes() == 0
        gc.collect()
        rss_after_cycle.append(proc.memory_info().rss)

    # Cycle 1 == Cycle 5 bit-for-bit determinism
    assert np.array_equal(cycle_outputs[0][0], cycle_outputs[4][0])
    assert np.array_equal(cycle_outputs[0][1], cycle_outputs[4][1])
    assert np.array_equal(cycle_outputs[0][2], cycle_outputs[4][2])
    assert cycle_outputs[0][3] == cycle_outputs[4][3]

    # Steady RSS growth across cycles 1..5 < 16 MB
    rss_growth_mb = (rss_after_cycle[4] - rss_after_cycle[0]) / (1024.0 * 1024.0)
    assert rss_growth_mb < 16.0, f"Unexpected RSS growth across 5 cycles: {rss_growth_mb:.2f} MB"

    # Zero lingering daemon threads and zero child/zombie processes
    time.sleep(0.05)
    threads_after = {t.ident for t in threading.enumerate() if t.is_alive()}
    leaked_threads = [t.name for t in threading.enumerate() if t.is_alive() and t.ident not in threads_before]
    assert not leaked_threads, f"Lingering threads after shutdown: {leaked_threads}"
    assert len(proc.children(recursive=True)) == children_before
    assert "torch" not in sys.modules


def test_ascii_and_scratch_path_hygiene() -> None:
    bad_token = "to_" + "delete"
    paths = [
        Path(bg_mod.__file__).resolve(),
        Path(__file__).resolve(),
    ]
    for p in paths:
        raw = p.read_bytes()
        non_ascii = [i for i, b in enumerate(raw) if b > 127]
        assert not non_ascii, f"{p.name} contains {len(non_ascii)} non-ASCII bytes (first at {non_ascii[0]})"
        text = raw.decode("ascii")
        assert bad_token not in text, f"{p.name} contains forbidden scratch path token"
    assert "torch" not in sys.modules


# ---------------------------------------------------------------------------
# 2. Compiled Kotlin 0b6adc1a4 differential parity tests
# ---------------------------------------------------------------------------


def test_kotlin_parity_static_math() -> None:
    g_dir, _ = _require_golden_and_rec_dirs()
    gold_path = g_dir / "bgref_static_math.json"
    if not gold_path.is_file():
        pytest.skip(f"Missing golden: {gold_path}")
    d = json.loads(gold_path.read_text(encoding="utf-8"))
    B = BackgroundReferenceEstimator

    # 1. cyclicJacobi6x6Eigenvalues
    for c in d["cyclicJacobi6x6Eigenvalues"]:
        a = np.array(c["a"], dtype=np.float64)
        out = np.zeros(6, dtype=np.float64)
        work = np.zeros(36, dtype=np.float64)
        ret = B.cyclicJacobi6x6Eigenvalues(a, c["aOff"], out, work)
        assert abs(ret - c["minEigRet"]) < 1e-10, f"jacobi ret mismatch on {c['name']}"
        assert np.max(np.abs(out - np.array(c["outEigs6"]))) < 1e-9, f"jacobi eigs mismatch on {c['name']}"

    # 2. woodburyInfoPredict9x9
    for c in d["woodburyInfoPredict9x9"]:
        lp = np.array(c["lPost81"], dtype=np.float64)
        qd = np.array(c["qDiag9"], dtype=np.float64)
        out = np.zeros(81, dtype=np.float64)
        B.woodburyInfoPredict9x9(lp, qd, out, np.zeros(81), np.zeros(81), np.zeros(81))
        assert np.max(np.abs(out - np.array(c["outLPred81"]))) < 1e-8, f"woodbury mismatch on {c['name']}"

    # 3. huber2dYawAlign3Out
    for c in d["huber2dYawAlign3Out"]:
        out3 = np.zeros(3, dtype=np.float64)
        cnt = int(c["count"])
        B.huber2dYawAlign3Out(
            np.array(c["tx"], dtype=np.float64),
            np.array(c["tz"], dtype=np.float64),
            np.array(c["sx"], dtype=np.float64),
            np.array(c["sz"], dtype=np.float64),
            cnt,
            np.zeros(max(1, cnt), dtype=np.int32),
            np.zeros(max(1, cnt), dtype=np.float64),
            c["deltaHub"],
            c["nIter"],
            c["magThresh"],
            c["fsScale"],
            out3,
        )
        assert np.max(np.abs(out3 - np.array(c["out3"]))) < 1e-12, f"huber2d mismatch on {c['name']}"

    # 4. verticalYawRadFromMat3
    for c in d["verticalYawRadFromMat3"]:
        y = B.verticalYawRadFromMat3(np.array(c["r"], dtype=np.float64), c["off"])
        assert abs(y - c["yawRad"]) < 1e-14, f"verticalYaw mismatch on {c['name']}"

    # 5. hmdYawRadFromMat3
    for c in d["hmdYawRadFromMat3"]:
        y = B.hmdYawRadFromMat3(np.array(c["r"], dtype=np.float64), c["off"])
        assert abs(y - c["yawRad"]) < 1e-14, f"hmdYaw mismatch on {c['name']}"

    # 6. sym9Index
    for i in range(9):
        for j in range(9):
            assert B.sym9Index(i, j) == d["sym9Index"][i][j]

    # 7. zpSvf4AndD2
    bg = B(startBackgroundWorker=False)
    try:
        for c in d["zpSvf4AndD2"]:
            t_sec = np.array(c["tSec"], dtype=np.float64)
            x = np.array(c["x"], dtype=np.float64)
            out_y = np.zeros_like(x)
            out_d2 = np.zeros_like(x)
            ok = bg.runZpSvf4AndD2ForTest(t_sec, x, c["fcHz"], c["gapResetS"], out_y, out_d2)
            assert ok is bool(c["ok"])
            assert np.max(np.abs(out_y - np.array(c["outY"]))) < 1e-13
            assert np.max(np.abs(out_d2 - np.array(c["outD2"]))) < 1e-10
    finally:
        bg.shutdown()
    assert "torch" not in sys.modules


@pytest.mark.parametrize("gold_name", ["bgref_5s_023041.json", "bgref_5s_065729.json"])
def test_kotlin_parity_5s_ingest_ring_aa(gold_name: str) -> None:
    g_dir, r_dir = _require_golden_and_rec_dirs()
    gold_path = g_dir / gold_name
    if not gold_path.is_file():
        pytest.skip(f"Missing golden: {gold_path}")
    g = json.loads(gold_path.read_text(encoding="utf-8"))
    rec_path = r_dir / f"{g['recording']}.slimebin"
    if not rec_path.is_file():
        pytest.skip(f"Missing recording: {rec_path}")

    arr, _ = _load_slimebin_prefix(rec_path, float(g["maxTSec"]))
    assert len(arr) == int(g["framesFed"])

    bg = _make_configured_bgref(g["boneOffsets"])
    try:
        u6 = np.zeros(6, dtype=np.float64)
        for e in range(NUM_EDGES_TOTAL):
            bg.copyUNomForTest(e, u6)
            assert np.max(np.abs(u6 - np.array(g["uNom"][e]))) < 1e-15

        psi = np.array(g["segPsiRc0"], dtype=np.float64)
        cpsi = np.cos(psi)
        spsi = np.sin(psi)
        has_l = bool(g["anyLHandConn"])
        has_r = bool(g["anyRHandConn"])

        hqx, hqy, hqz, hqw = _norm_quat_f32_to_f64(
            arr["hmd_quat"][:, 0], arr["hmd_quat"][:, 1], arr["hmd_quat"][:, 2], arr["hmd_quat"][:, 3]
        )
        qa = arr["imus"]["qa"]
        qax, qay, qaz, qaw = _norm_quat_f32_to_f64(qa[:, :, 0], qa[:, :, 1], qa[:, :, 2], qa[:, :, 3])
        acc = arr["imus"]["acc"]
        awx = (
            (cpsi[None, :] * acc[:, :, 0].astype(np.float64) + spsi[None, :] * acc[:, :, 2].astype(np.float64))
            .astype(np.float32)
            .astype(np.float64)
        )
        awy = acc[:, :, 1].astype(np.float64)
        awz = (
            (-spsi[None, :] * acc[:, :, 0].astype(np.float64) + cpsi[None, :] * acc[:, :, 2].astype(np.float64))
            .astype(np.float32)
            .astype(np.float64)
        )

        flags_arr = arr["flags"]
        now_arr = arr["now_ns"]
        hmd_pos = arr["hmd_pos"].astype(np.float64)
        hmd_age = arr["hmd_age"]
        lh_pos = arr["lh_pos"].astype(np.float64)
        lh_age = arr["lh_age"]
        rh_pos = arr["rh_pos"].astype(np.float64)
        rh_age = arr["rh_age"]
        imu_age = arr["imus"]["age"]

        bgQ = np.zeros(36, dtype=np.float64)
        bgA = np.zeros(27, dtype=np.float64)
        bgPH = np.zeros(3, dtype=np.float64)
        bgQH = np.zeros(4, dtype=np.float64)
        bgPL = np.zeros(3, dtype=np.float64)
        bgPR = np.zeros(3, dtype=np.float64)
        bgF = np.zeros(9, dtype=bool)

        for i in range(len(arr)):
            now_ns = int(now_arr[i])
            fl = int(flags_arr[i])
            hmd_conn = (fl & (1 << 12)) != 0
            nat_ok = hmd_conn and (_age_ms_from_tick(now_ns, hmd_conn, float(hmd_age[i])) <= 50.0)
            bgPH[:] = hmd_pos[i]
            bgQH[0] = hqx[i]
            bgQH[1] = hqy[i]
            bgQH[2] = hqz[i]
            bgQH[3] = hqw[i]

            l_ok = False
            if has_l:
                lc = (fl & (1 << 13)) != 0
                if lc and _age_ms_from_tick(now_ns, lc, float(lh_age[i])) <= 50.0:
                    bgPL[:] = lh_pos[i]
                    l_ok = True

            r_ok = False
            if has_r:
                rc_h = (fl & (1 << 14)) != 0
                if rc_h and _age_ms_from_tick(now_ns, rc_h, float(rh_age[i])) <= 50.0:
                    bgPR[:] = rh_pos[i]
                    r_ok = True

            for j in range(9):
                bgQ[4 * j] = qax[i, j]
                bgQ[4 * j + 1] = qay[i, j]
                bgQ[4 * j + 2] = qaz[i, j]
                bgQ[4 * j + 3] = qaw[i, j]
                bgA[3 * j] = awx[i, j]
                bgA[3 * j + 1] = awy[i, j]
                bgA[3 * j + 2] = awz[i, j]
                ic = (fl & (1 << (15 + j))) != 0
                bgF[j] = ic and (_age_ms_from_tick(now_ns, ic, float(imu_age[i, j])) <= 50.0)

            bg.setHmdStabilizingState(False)
            bg.setPausedForTrackingState(False)
            assert bg.ingestDirect(
                now_ns, bgQ, bgA, bgPH, bgQH, bgF, nat_ok, bgPL, l_ok, bgPR, r_ok, False, True, True, False
            )

        # Pre-solve state checks
        pre = g["preSolveState"]
        last_now = int(now_arr[-1])
        seq = bg.getRingWriteCommitSeqForTest()
        assert seq == int(pre["writeCommitSeq"])
        assert abs(bg.getSimTimeSec(last_now) - float(pre["simTimeSec"])) < 1e-12
        assert abs(bg.getCausalStandHmdYForTest() - float(pre["causalStandHmdY"])) < 1e-12
        assert bg.getCurrentRc() == int(pre["currentRc"])
        assert bg.getCurrentMountEpoch() == int(pre["currentMountEpoch"])
        assert bg.allocatedArenaBytes() == int(g["allocatedArenaBytes"])
        assert bg.totalAllocatedBytes() == int(g["totalAllocatedBytes"])

        aa_py = np.array([bg.readAaYForTest(ch) for ch in range(70)], dtype=np.float64)
        assert np.max(np.abs(aa_py - np.array(pre["aaY70"]))) < 1e-12

        acc3 = np.zeros(3, dtype=np.float64)
        for s_idx, gold_row in enumerate(pre["ringAcc27PerSeq"]):
            row_py: list[float] = []
            for slot in range(9):
                assert bg.readRingAccForTest(s_idx, slot, acc3)
                row_py.extend(acc3.tolist())
            assert np.max(np.abs(np.array(row_py) - np.array(gold_row))) < 1e-12

        # Forced 5s solve + replay publish delay gating
        post = g["postSolveAt5s"]
        assert bg.solveWindowSyncForReplay(last_now, float(post["replayLatencyS"])) is bool(post["solveAt5sOk"])
        assert bg.advanceReplayPublish(last_now) is bool(post["advanceBeforeDelay"])
        assert bg.advanceReplayPublish(int(post["publishTargetNs"])) is bool(post["advanceAtDelay"])

        res = bg.getLatestResult()
        gr = post["result"]
        assert res.valid is bool(gr["valid"])
        assert int(res.solveSeq) == int(gr["solveSeq"])
        assert int(res.rc) == int(gr["rc"])
        assert int(res.mountEpoch) == int(gr["mountEpoch"])
        assert res.obsState.tolist() == gr["obsState"]
        assert np.max(np.abs(res.psiBgDeg - np.array(gr["psiBgDeg"]))) < 1e-9
        assert np.max(np.abs(res.sigmaBgDeg - np.array(gr["sigmaBgDeg"]))) < 1e-9
        assert np.max(np.abs(res.lsPub9x9 - np.array(gr["lsPub9x9"]))) < 1e-8
    finally:
        bg.shutdown()
    assert "torch" not in sys.modules


@pytest.mark.parametrize(
    "gold_name",
    [
        "bgref_5min_023041_9t.json",
        "bgref_5min_023041_6t.json",
        "bgref_5min_065729_9t.json",
    ],
)
def test_kotlin_parity_5min_replay(gold_name: str) -> None:
    g_dir, r_dir = _require_golden_and_rec_dirs()
    gold_path = g_dir / gold_name
    if not gold_path.is_file():
        pytest.skip(f"Missing golden: {gold_path}")
    g = json.loads(gold_path.read_text(encoding="utf-8"))
    rec_path = r_dir / f"{g['recording']}.slimebin"
    if not rec_path.is_file():
        pytest.skip(f"Missing recording: {rec_path}")

    arr, t0_ns = _load_slimebin_prefix(rec_path, float(g["maxTSec"]))
    assert len(arr) == int(g["framesFed"])
    assert g["resetTransitionsFed"] == []
    assert g["recenterEvents"] == []

    is_6t = bool(g["isSixTracker"])
    bg = _make_configured_bgref(g["boneOffsets"])
    try:
        seg_psi = {int(k): np.array(v, dtype=np.float64) for k, v in g["segPsiByRc"].items()}
        psi = seg_psi.get(int(arr["rc"][0]), np.zeros(9, dtype=np.float64))
        cpsi = np.cos(psi)
        spsi = np.sin(psi)
        has_l = bool(g["anyLHandConn"])
        has_r = bool(g["anyRHandConn"])

        hqx, hqy, hqz, hqw = _norm_quat_f32_to_f64(
            arr["hmd_quat"][:, 0], arr["hmd_quat"][:, 1], arr["hmd_quat"][:, 2], arr["hmd_quat"][:, 3]
        )
        qa = arr["imus"]["qa"]
        qax, qay, qaz, qaw = _norm_quat_f32_to_f64(qa[:, :, 0], qa[:, :, 1], qa[:, :, 2], qa[:, :, 3])
        acc = arr["imus"]["acc"]
        awx = (
            (cpsi[None, :] * acc[:, :, 0].astype(np.float64) + spsi[None, :] * acc[:, :, 2].astype(np.float64))
            .astype(np.float32)
            .astype(np.float64)
        )
        awy = acc[:, :, 1].astype(np.float64)
        awz = (
            (-spsi[None, :] * acc[:, :, 0].astype(np.float64) + cpsi[None, :] * acc[:, :, 2].astype(np.float64))
            .astype(np.float32)
            .astype(np.float64)
        )

        flags_arr = arr["flags"]
        now_arr = arr["now_ns"]
        hmd_pos = arr["hmd_pos"].astype(np.float64)
        hmd_age = arr["hmd_age"]
        lh_pos = arr["lh_pos"].astype(np.float64)
        lh_age = arr["lh_age"]
        rh_pos = arr["rh_pos"].astype(np.float64)
        rh_age = arr["rh_age"]
        imu_age = arr["imus"]["age"]

        bgQ = np.zeros(36, dtype=np.float64)
        bgA = np.zeros(27, dtype=np.float64)
        bgPH = np.zeros(3, dtype=np.float64)
        bgQH = np.zeros(4, dtype=np.float64)
        bgPL = np.zeros(3, dtype=np.float64)
        bgPR = np.zeros(3, dtype=np.float64)
        bgF = np.zeros(9, dtype=bool)

        stride_s = float(g["strideS"])
        next_solve_s = stride_s
        lat_s = float(g["replayLatencyS"])

        last_sent_valid = False
        last_sent_seq = -1
        last_sent_rc = -999_999
        last_sent_me = -999_999

        trigs: list[tuple[int, bool, DiagSummary]] = []
        pubs: list[tuple[int, BackgroundReferenceResult, BackgroundReferenceSnapshot]] = []

        for i in range(len(arr)):
            now_ns = int(now_arr[i])
            t_s = (now_ns - t0_ns) * 1e-9
            fl = int(flags_arr[i])
            hmd_conn = (fl & (1 << 12)) != 0
            nat_ok = hmd_conn and (_age_ms_from_tick(now_ns, hmd_conn, float(hmd_age[i])) <= 50.0)
            bgPH[:] = hmd_pos[i]
            bgQH[0] = hqx[i]
            bgQH[1] = hqy[i]
            bgQH[2] = hqz[i]
            bgQH[3] = hqw[i]

            l_ok = False
            if has_l:
                lc = (fl & (1 << 13)) != 0
                if lc and _age_ms_from_tick(now_ns, lc, float(lh_age[i])) <= 50.0:
                    bgPL[:] = lh_pos[i]
                    l_ok = True

            r_ok = False
            if has_r:
                rc_h = (fl & (1 << 14)) != 0
                if rc_h and _age_ms_from_tick(now_ns, rc_h, float(rh_age[i])) <= 50.0:
                    bgPR[:] = rh_pos[i]
                    r_ok = True

            for j in range(9):
                if is_6t and j in (1, 7, 8):
                    bgF[j] = False
                    continue
                bgQ[4 * j] = qax[i, j]
                bgQ[4 * j + 1] = qay[i, j]
                bgQ[4 * j + 2] = qaz[i, j]
                bgQ[4 * j + 3] = qaw[i, j]
                bgA[3 * j] = awx[i, j]
                bgA[3 * j + 1] = awy[i, j]
                bgA[3 * j + 2] = awz[i, j]
                ic = (fl & (1 << (15 + j))) != 0
                bgF[j] = ic and (_age_ms_from_tick(now_ns, ic, float(imu_age[i, j])) <= 50.0)

            bg.setHmdStabilizingState(False)
            bg.setPausedForTrackingState(False)
            bg.ingestDirect(
                now_ns,
                bgQ,
                bgA,
                bgPH,
                bgQH,
                bgF,
                nat_ok,
                bgPL,
                l_ok,
                bgPR,
                r_ok,
                is_6t,
                not is_6t,
                not is_6t,
                False,
            )

            if t_s >= next_solve_s:
                while next_solve_s <= t_s:
                    next_solve_s += stride_s
                ok = bg.solveWindowSyncForReplay(now_ns, lat_s)
                trigs.append((i, ok, bg.getLastDiagSummary()))
            bg.advanceReplayPublish(now_ns)

            cur = bg.getLatestResult()
            cur_valid = bool(cur.valid)
            changed = (cur_valid != last_sent_valid) or (
                cur_valid
                and (cur.solveSeq != last_sent_seq or cur.rc != last_sent_rc or cur.mountEpoch != last_sent_me)
            )
            if changed:
                pubs.append((i, _clone_result(cur), bg.getSnapshot()))
                last_sent_valid = cur_valid
                last_sent_seq = int(cur.solveSeq) if cur_valid else -1
                last_sent_rc = int(cur.rc) if cur_valid else -999_999
                last_sent_me = int(cur.mountEpoch) if cur_valid else -999_999

        # 1. Exact trigger & diag parity across all 11 solves
        assert len(trigs) == len(g["solveTriggers"])
        for idx, ((f_py, ok_py, d_py), gt) in enumerate(zip(trigs, g["solveTriggers"])):
            assert f_py == int(gt["frameIdx"]), f"trig[{idx}] frameIdx mismatch"
            assert ok_py is bool(gt["solveOk"]), f"trig[{idx}] solveOk mismatch"
            gd = gt["diagSummary"]
            for fld in (
                "segmentsSolved",
                "yawChainsSmoothed",
                "armFixBActiveMask",
                "slipCount",
                "bumpCount",
                "exitingStrapFrames",
                "abortedByOverwrite",
                "abortedByEpoch",
            ):
                assert getattr(d_py, fld) == gd[fld], f"trig[{idx}].{fld} mismatch"

        # 2. Exact & tight numeric parity across all 11 publishes
        assert len(pubs) == len(g["publishedResults"])
        for idx, ((f_py, r_py, s_py), gp) in enumerate(zip(pubs, g["publishedResults"])):
            gr = gp["result"]
            gs = gp["snapshot"]
            assert f_py == int(gp["frameIdx"]), f"pub[{idx}] frameIdx mismatch"
            assert bool(r_py.valid) is bool(gr["valid"])
            assert int(r_py.solveSeq) == int(gr["solveSeq"])
            assert int(r_py.rc) == int(gr["rc"])
            assert int(r_py.mountEpoch) == int(gr["mountEpoch"])
            assert int(r_py.armCtrlActiveMask) == int(gr["armCtrlActiveMask"])
            assert r_py.obsState.tolist() == gr["obsState"]
            assert [bool(x) for x in r_py.hasRhsBg] == gr["hasRhsBg"]
            assert [bool(x) for x in r_py.slipCleanBg] == gr["slipCleanBg"]
            assert int(s_py.greenStrapEdges) == int(gs["greenStrapEdges"])
            assert int(s_py.obsSlots) == int(gs["obsSlots"])
            assert int(s_py.mountObservedSlots) == int(gs["mountObservedSlots"])

            assert abs(r_py.tPubSec - float(gr["tPubSec"])) < 1e-12
            assert abs(r_py.tSolveSec - float(gr["tSolveSec"])) < 1e-12
            assert np.max(np.abs(r_py.psiBgDeg - np.array(gr["psiBgDeg"]))) < 1e-8
            assert np.max(np.abs(r_py.sigmaBgDeg - np.array(gr["sigmaBgDeg"]))) < 1e-8
            assert np.max(np.abs(r_py.lsPub9x9 - np.array(gr["lsPub9x9"]))) < 1e-6
            assert np.max(np.abs(np.array(r_py.uBg) - np.array(gr["uBg"]))) < 1e-10
            assert np.max(np.abs(np.array(r_py.gBg) - np.array(gr["gBg"]))) < 1e-7
            assert np.max(np.abs(np.array(r_py.rhsBg) - np.array(gr["rhsBg"]))) < 1e-8
            assert np.max(np.abs(r_py.minEigBg - np.array(gr["minEigBg"]))) < 1e-8
            assert np.max(np.abs(r_py.mBgDeg - np.array(gr["mBgDeg"]))) < 1e-8
            assert np.max(np.abs(r_py.mountFisher - np.array(gr["mountFisher"]))) < 1e-8
            assert np.max(np.abs(r_py.armCtrlDeffM - np.array(gr["armCtrlDeffM"]))) < 1e-6
            assert np.max(np.abs(r_py.armCtrlSigmaDeg - np.array(gr["armCtrlSigmaDeg"]))) < 1e-6

        # 3. Final state & priors parity
        fs = g["finalState"]
        assert bg.getRingWriteCommitSeqForTest() == int(fs["writeCommitSeq"])
        assert abs(bg.getCausalStandHmdYForTest() - float(fs["causalStandHmdY"])) < 1e-12
        assert abs(bg.getLastExitedTSecForTest() - float(fs["lastExitedTSec"])) < 1e-12

        fp = fs["priors"]
        mu9 = np.zeros(9, dtype=np.float64)
        l81 = np.zeros(81, dtype=np.float64)
        assert bg.copyYawPriorForTest(mu9, l81) is bool(fp["yawPrior"]["valid"])
        assert np.max(np.abs(mu9 - np.array(fp["yawPrior"]["mu"]))) < 1e-10
        assert np.max(np.abs(l81 - np.array(fp["yawPrior"]["L"]))) < 1e-9

        g36 = np.zeros(36, dtype=np.float64)
        rhs6 = np.zeros(6, dtype=np.float64)
        for e in range(NUM_EDGES_TOTAL):
            g36.fill(0.0)
            rhs6.fill(0.0)
            ge = fp["strapPrior"][e]
            assert bg.copyStrapPriorForTest(e, g36, rhs6) is bool(ge["valid"])
            assert np.max(np.abs(g36 - np.array(ge["g36"]))) < 1e-7
            assert np.max(np.abs(rhs6 - np.array(ge["rhs6"]))) < 1e-8

        mc = np.zeros(7, dtype=np.float64)
        ms = np.zeros(7, dtype=np.float64)
        mf = np.zeros(7, dtype=np.float64)
        bg.copyMountPriorForTest(mc, ms, mf)
        assert np.max(np.abs(mc - np.array(fp["mountPrior"]["c"]))) < 1e-10
        assert np.max(np.abs(ms - np.array(fp["mountPrior"]["s"]))) < 1e-10
        assert np.max(np.abs(mf - np.array(fp["mountPrior"]["f"]))) < 1e-10

        cal_yaw = np.zeros(NUM_EDGES_TOTAL, dtype=np.float64)
        cal_locked = np.zeros(NUM_EDGES_TOTAL, dtype=bool)
        cal_rc = bg.copyCalEdgePriorForTest(cal_yaw, cal_locked)
        assert cal_rc == int(fp["calEdgePrior"]["rc"])
        assert np.max(np.abs(cal_yaw - np.array(fp["calEdgePrior"]["yaw"]))) < 1e-12
        assert cal_locked.tolist() == fp["calEdgePrior"]["locked"]
    finally:
        bg.shutdown()
    assert "torch" not in sys.modules
