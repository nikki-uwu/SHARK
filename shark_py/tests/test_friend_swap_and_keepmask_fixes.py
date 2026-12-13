"""Regression tests for friend-testing swap detection, UI/calibrator swap apply, and allowKeepMask fixes.

Invariant summary:
  1. Fix #1A-1: LiveSwapMonitor / BlindTrackerAutoId detects cross-body swaps (S5 CHEST<->L_SH)
     directly from the full DFS permutation, never emits bogus pairs on S5 or S6b (6-cycle),
     and applySwapToSkeleton restores exact tracker assignments.
  2. Fix #1A-2: LiveSwapMonitor / BlindTrackerAutoId disambiguates S2 (L_SH<->R_SH) vs S1 (L_TH<->R_TH)
     via turning-SNR gate when knee-cross tree gaps tie, preventing L_TH<->R_TH misdiagnosis and flapping.
  3. Fix #1A-3: A single polarity-quarantined slot (user1 protocol <22 HIP R_z(180)) does NOT blind
     LiveSwapMonitor on healthy trackers (S1/S2/S3/S5 detected, S0 0 FP).
  4. Fix #1B: defaultApplySwaps is True on low-turn non-L/R swaps (HIP<->CHEST, L_TH<->L_SH,
     CHEST<->L_SH) and requires snrLr >= 15.0 only on L/R mirror swaps or unassigned auto-ID.
  5. Fix #1C: PhysicsProportionsCalibrator and ContinuousMountingCalibrator surface detected swaps
     and cleanly support applySwaps=True (fixing tracker.position in-place) vs applySwaps=False (ignore).
  6. Fix #2B: allowKeepMask excludes accelPolarityQuarantinedMask slots and moved slots (even when
     rolesSwappedToCanonical=True) so Auto-Mount / Proportions never preserve stale OTPE straps.
  7. PR-review fixes: 2+ quarantined slots (HIP+WAIST, HIP+L_UA) cleanly suppress LiveSwapMonitor,
     Proportions/Auto-Mount swap-apply is idempotent, and role swaps with applyMounting=False cleanly
     reset stale per-slot estimator state.

Tier 1 (parallel-safe, zero shared mutable state). Headroom budget: <= 4 threads, < 500 MB RAM
(OMP/OPENBLAS/MKL/NUMBA/TORCH_NUM_THREADS=1).
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

pytestmark = pytest.mark.slow

from shark_py.shark.blind_tracker_auto_id import (
    BlindTrackerAutoId,
    SwapCandidate,
    defaultApplySwapsForCandidates,
    hasLrMirrorSwap,
)
from shark_py.shark.calib_first_time_setup import FirstTimeSetupCalibrator
from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator
from shark_py.shark.calib_unified_types import (
    SLOT_CHEST,
    SLOT_HIP,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_L_UA,
    SLOT_R_SH,
    SLOT_R_TH,
    SLOT_WAIST,
)
from shark_py.shark.ik_heading_manager import IkHeadingManager
from shark_py.shark.live_swap_monitor import LiveSwapMonitor, applySwapToSkeleton
from shark_py.shark.otpe import ALL_EDGES as OTPE_EDGES, OnlineTrackerPositionEstimator
from shark_py.slimevr.tracker import TrackerPosition, TrackerStatus
from shark_py.io.calib_eval import (
    _set_imu_tracker,
    _set_tracker_pose,
    create_calib_rig,
    raw_default_offsets,
)
from shark_py.tests import _wave3_fixtures as fx

ROOT = Path(__file__).resolve().parents[2]
USER1_054027 = ROOT / "sessions_users" / "user1" / "user1_2026-12-02_054027-01.slimebin"
USER1_060210 = ROOT / "sessions_users" / "user1" / "user1_2026-12-02_060210-02.slimebin"
USER2_000218 = ROOT / "sessions_users" / "user2" / "user2_2026-12-02_000218_walk_sit_stairs_kneel-01.slimebin"
USER2_001549 = ROOT / "sessions_users" / "user2" / "user2_2026-12-02_001549_hip_back_prop_lie_walk-01.slimebin"
USER2_235908 = ROOT / "sessions_users" / "user2" / "user2_2026-12-01_235908_prop_good_sit_lie-01.slimebin"
REC_044516 = ROOT / "sessions_highrate" / "rec_2026-11-29_044516.slimebin"

S0_BASE = {0: 0, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}
S1_LTH_RTH = {0: 0, 2: 2, 3: 4, 4: 3, 5: 5, 6: 6}
S2_LSH_RSH = {0: 0, 2: 2, 3: 3, 4: 4, 5: 6, 6: 5}
S3_LTH_LSH = {0: 0, 2: 2, 3: 5, 4: 4, 5: 3, 6: 6}
S5_LSH_CHEST = {0: 0, 2: 5, 3: 3, 4: 4, 5: 2, 6: 6}
S6B_DERANGE = {0: 5, 2: 3, 3: 6, 4: 0, 5: 2, 6: 4}


def _scramble_cap(cap: fx.Wave3CaptureData, phys_for_raw: Dict[int, int]) -> fx.Wave3CaptureData:
    import dataclasses

    k = cap.q_raw_wxyz.shape[1]
    q_raw = cap.q_raw_wxyz.copy()
    a_raw = cap.a_raw.copy()
    conn = cap.conn_mask.copy()
    fresh = cap.fresh_mask.copy()
    for raw_s, phys_s in phys_for_raw.items():
        if raw_s < k and phys_s < k:
            q_raw[:, raw_s, :] = cap.q_raw_wxyz[:, phys_s, :]
            a_raw[:, raw_s, :] = cap.a_raw[:, phys_s, :]
            bit_c = (cap.conn_mask >> phys_s) & 1
            conn = (conn & ~(1 << raw_s)) | (bit_c << raw_s)
            bit_f = (cap.fresh_mask >> phys_s) & 1
            fresh = (fresh & ~(1 << raw_s)) | (bit_f << raw_s)
    return dataclasses.replace(cap, q_raw_wxyz=q_raw, a_raw=a_raw, conn_mask=conn, fresh_mask=fresh)


def _feed_6t_rig_frame(rig, cap: fx.Wave3CaptureData, i: int, phys_for_raw: Dict[int, int], now_ns: int) -> None:
    p = cap.hmd_pos[i]
    q = cap.hmd_rot_wxyz[i]
    _set_tracker_pose(
        rig.head,
        float(p[0]),
        float(p[1]),
        float(p[2]),
        float(q[0]),
        float(q[1]),
        float(q[2]),
        float(q[3]),
        True,
        0.0,
        now_ns,
    )
    for s in (1, 7, 8):
        if rig.imus[s] is not None:
            rig.imus[s].set_status(TrackerStatus.DISCONNECTED)
    cm = int(cap.conn_mask[i])
    for raw_s, phys_s in phys_for_raw.items():
        tr = rig.imus[raw_s]
        live = bool((cm >> phys_s) & 1)
        qi = cap.q_raw_wxyz[i, phys_s]
        ai = cap.a_raw[i, phys_s]
        _set_imu_tracker(
            tr,
            float(qi[0]),
            float(qi[1]),
            float(qi[2]),
            float(qi[3]),
            float(ai[0]),
            float(ai[1]),
            float(ai[2]),
            live,
            0.0,
            now_ns,
        )


def test_default_apply_swaps_low_turn_non_lr_vs_lr_mirror() -> None:
    """Fix #1B: low-turn non-L/R swaps default True; L/R mirrors & unassigned require snrLr >= 15."""
    cand_hip_chest = [SwapCandidate(SLOT_HIP, SLOT_CHEST, "HIP<->CHEST", 2.34, "tree")]
    cand_lth_lsh = [SwapCandidate(SLOT_L_TH, SLOT_L_SH, "L_TH<->L_SH", 2.31, "tree")]
    cand_chest_lsh = [SwapCandidate(SLOT_CHEST, SLOT_L_SH, "CHEST<->L_SH", 5.02, "tree")]
    cand_lth_rth = [SwapCandidate(SLOT_L_TH, SLOT_R_TH, "L_TH<->R_TH", 2.92, "tree")]
    cand_lsh_rsh = [SwapCandidate(SLOT_L_SH, SLOT_R_SH, "L_SH<->R_SH", 2.92, "tree")]
    cand_multi = cand_hip_chest + cand_lth_rth

    assert hasLrMirrorSwap(cand_hip_chest) is False
    assert hasLrMirrorSwap(cand_lth_lsh) is False
    assert hasLrMirrorSwap(cand_chest_lsh) is False
    assert hasLrMirrorSwap(cand_lth_rth) is True
    assert hasLrMirrorSwap(cand_lsh_rsh) is True
    assert hasLrMirrorSwap(cand_multi) is True

    # Low turn (snrLr = 2.0 < 15.0): non-L/R swaps MUST default to True
    assert defaultApplySwapsForCandidates(cand_hip_chest, snrLr=2.0, hasUnassigned=False) is True
    assert defaultApplySwapsForCandidates(cand_lth_lsh, snrLr=2.0, hasUnassigned=False) is True
    assert defaultApplySwapsForCandidates(cand_chest_lsh, snrLr=2.0, hasUnassigned=False) is True

    # Low turn: L/R mirror swaps & unassigned auto-ID MUST default to False
    assert defaultApplySwapsForCandidates(cand_lth_rth, snrLr=2.0, hasUnassigned=False) is False
    assert defaultApplySwapsForCandidates(cand_lsh_rsh, snrLr=2.0, hasUnassigned=False) is False
    assert defaultApplySwapsForCandidates(cand_multi, snrLr=2.0, hasUnassigned=False) is False
    assert defaultApplySwapsForCandidates([], snrLr=2.0, hasUnassigned=True) is False
    assert defaultApplySwapsForCandidates([], snrLr=20.0, hasUnassigned=False) is False

    # High turn (snrLr >= 15.0): L/R mirror & unassigned default to True
    assert defaultApplySwapsForCandidates(cand_lth_rth, snrLr=18.5, hasUnassigned=False) is True
    assert defaultApplySwapsForCandidates(cand_lsh_rsh, snrLr=18.5, hasUnassigned=False) is True
    assert defaultApplySwapsForCandidates([], snrLr=18.5, hasUnassigned=True) is True


def test_allow_keep_mask_excludes_quarantined_polarity_slots() -> None:
    """Fix #2B: buildAllowKeepMask excludes quarantined polarity slots even when unswapped."""
    ident = np.arange(11, dtype=np.int32)
    q_hip = 1 << SLOT_HIP
    mask_hip = ContinuousMountingCalibrator.buildAllowKeepMask(
        ident,
        rolesSwappedToCanonical=False,
        accelPolarityQuarantinedMask=q_hip,
    )
    assert len(mask_hip) == len(OTPE_EDGES)
    for idx, ed in enumerate(OTPE_EDGES):
        touches_hip = (int(ed.child) == SLOT_HIP) or (int(ed.parent) == SLOT_HIP)
        assert mask_hip[idx] == (not touches_hip), f"Edge {ed.name} expected {not touches_hip}, got {mask_hip[idx]}"

    # Even when rolesSwappedToCanonical=True, quarantined slots must STILL be excluded!
    mask_swapped = ContinuousMountingCalibrator.buildAllowKeepMask(
        ident,
        rolesSwappedToCanonical=True,
        accelPolarityQuarantinedMask=q_hip,
    )
    assert mask_swapped == mask_hip

    # Non-identity S5 (CHEST <-> L_SH): moved slots MUST stay excluded even when rolesSwappedToCanonical=True!
    perm_s5 = np.arange(11, dtype=np.int32)
    perm_s5[SLOT_CHEST] = SLOT_L_SH
    perm_s5[SLOT_L_SH] = SLOT_CHEST
    mask_s5_swapped = ContinuousMountingCalibrator.buildAllowKeepMask(
        perm_s5,
        rolesSwappedToCanonical=True,
        accelPolarityQuarantinedMask=0,
    )
    mask_s5_unswapped = ContinuousMountingCalibrator.buildAllowKeepMask(
        perm_s5,
        rolesSwappedToCanonical=False,
        accelPolarityQuarantinedMask=0,
    )
    assert mask_s5_swapped == mask_s5_unswapped
    for idx, ed in enumerate(OTPE_EDGES):
        moved = (
            int(ed.child) in (SLOT_CHEST, SLOT_L_SH)
            or int(ed.parent) in (SLOT_CHEST, SLOT_L_SH)
        )
        assert mask_s5_swapped[idx] == (not moved), (
            f"Edge {ed.name} keepMask must be False on moved slots even when rolesSwappedToCanonical=True"
        )


def test_live_swap_monitor_s5_ankle_chest_and_s6b_real_user2() -> None:
    """Fix #1A-1: real user2 S5 (CHEST<->L_SH) emits exact pair (never bogus) and fixes cleanly; S6b emits 0 bogus pairs."""
    if not USER2_000218.is_file():
        pytest.skip(f"Missing real capture: {USER2_000218}")
    cap = fx.load_real_capture_slice(USER2_000218, 170.0, 235.0, k_slots=9, use_cache=False)

    # S5: CHEST <-> L_SH
    cap_s5 = _scramble_cap(cap, S5_LSH_CHEST)
    mon = LiveSwapMonitor()
    q36 = np.zeros(36, dtype=np.float64)
    a27 = np.zeros(27, dtype=np.float64)
    seen_labels = []
    last_alert = None
    for i in range(cap_s5.n_frames):
        ts = float(cap_s5.t_sec[i] - cap_s5.t_sec[0])
        cm = int(cap_s5.conn_mask[i])
        q36[:] = cap_s5.q_raw_wxyz[i].reshape(36)
        a27[:] = cap_s5.a_raw[i].reshape(27)
        mon.ingestSample(ts, cap_s5.hmd_pos[i], cap_s5.hmd_rot_wxyz[i], cm, cm, q36, a27)
        if i > 0 and i % 1500 == 0:
            al = mon.evaluateIfDue(ts, minEvalIntervalS=5.0, minMotionFrames=400, yFloorM=0.0)
            if al is not None:
                seen_labels.append(al.primary.label)
                last_alert = al
    assert seen_labels, "S5 (CHEST<->L_SH) must trigger LiveSwapMonitor on user2/000218"
    assert set(seen_labels) == {"CHEST<->L_SH"}, f"Expected ONLY CHEST<->L_SH, got {seen_labels}"

    # Apply the reported swap on a real skeleton and confirm exact restoration
    rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    orig_chest = rig.imus[SLOT_CHEST]
    orig_lsh = rig.imus[SLOT_L_SH]
    assert last_alert is not None
    assert applySwapToSkeleton(rig.skel, last_alert.primary.roleA, last_alert.primary.roleB) is True
    assert rig.skel.imu_trackers[SLOT_CHEST] is orig_lsh
    assert rig.skel.imu_trackers[SLOT_L_SH] is orig_chest

    # S6b: full 6-cycle derangement must NEVER emit a bogus single-pair swap
    cap_s6b = _scramble_cap(cap, S6B_DERANGE)
    mon_6b = LiveSwapMonitor()
    for i in range(cap_s6b.n_frames):
        ts = float(cap_s6b.t_sec[i] - cap_s6b.t_sec[0])
        cm = int(cap_s6b.conn_mask[i])
        q36[:] = cap_s6b.q_raw_wxyz[i].reshape(36)
        a27[:] = cap_s6b.a_raw[i].reshape(27)
        mon_6b.ingestSample(ts, cap_s6b.hmd_pos[i], cap_s6b.hmd_rot_wxyz[i], cm, cm, q36, a27)
        if i > 0 and i % 1500 == 0:
            al = mon_6b.evaluateIfDue(ts, minEvalIntervalS=5.0, minMotionFrames=400, yFloorM=0.0)
            assert al is None, f"S6b 6-cycle must not emit bogus single-pair swap, got {al}"


def test_live_swap_monitor_s2_shin_vs_thigh_real_user2() -> None:
    """Fix #1A-2: real user2/001549 S2 (L_SH<->R_SH) never misdiagnoses as L_TH<->R_TH; S1 emits ONLY L_TH<->R_TH."""
    if not USER2_001549.is_file():
        pytest.skip(f"Missing real capture: {USER2_001549}")
    cap = fx.load_real_capture_slice(USER2_001549, 450.0, 545.0, k_slots=9, use_cache=False)
    q36 = np.zeros(36, dtype=np.float64)
    a27 = np.zeros(27, dtype=np.float64)
    for perm, expected in ((S2_LSH_RSH, "L_SH<->R_SH"), (S1_LTH_RTH, "L_TH<->R_TH")):
        sc_cap = _scramble_cap(cap, perm)
        mon = LiveSwapMonitor()
        labels = []
        for i in range(sc_cap.n_frames):
            ts = float(sc_cap.t_sec[i] - sc_cap.t_sec[0])
            cm = int(sc_cap.conn_mask[i])
            q36[:] = sc_cap.q_raw_wxyz[i].reshape(36)
            a27[:] = sc_cap.a_raw[i].reshape(27)
            mon.ingestSample(ts, sc_cap.hmd_pos[i], sc_cap.hmd_rot_wxyz[i], cm, cm, q36, a27)
            if i > 0 and i % 1500 == 0:
                al = mon.evaluateIfDue(ts, minEvalIntervalS=5.0, minMotionFrames=400, yFloorM=0.0)
                if al is not None:
                    labels.append(al.primary.label)
        assert labels, f"Expected {expected} detection on user2/001549"
        assert set(labels) == {expected}, f"Expected ONLY {expected} (no misdiagnosis/flapping), got {labels}"


def test_live_swap_monitor_user1_quarantined_hip_still_detects_swaps() -> None:
    """Fix #1A-3: user1 quarantined HIP (accel_polarity_trusted=False) does NOT blind healthy swap detection."""
    if not USER1_060210.is_file():
        pytest.skip(f"Missing real capture: {USER1_060210}")
    cap = fx.load_real_capture_slice(USER1_060210, 480.0, 595.0, k_slots=9, use_cache=False)

    cases = (
        (S0_BASE, None),
        (S1_LTH_RTH, "L_TH<->R_TH"),
        (S2_LSH_RSH, "L_SH<->R_SH"),
        (S3_LTH_LSH, "L_TH<->L_SH"),
        (S5_LSH_CHEST, "CHEST<->L_SH"),
    )
    t0 = float(cap.t_sec[0])

    def _run_case(perm: Dict[int, int]) -> list[str]:
        rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
        rig.imus[SLOT_HIP].accel_polarity_trusted = False
        mon = LiveSwapMonitor()
        labels: list[str] = []
        for i in range(0, cap.n_frames, 2):
            ts = float(cap.t_sec[i] - t0)
            ns = int(1_000_000_000 + ts * 1e9)
            _feed_6t_rig_frame(rig, cap, i, perm, ns)
            mon.ingestFromSkeleton(rig.skel, nowNs=ns)
            if i > 0 and i % 2000 == 0:
                al = mon.evaluateIfDue(ts, minEvalIntervalS=5.0, minMotionFrames=400, yFloorM=0.0)
                if al is not None:
                    labels.append(al.primary.label)
        return labels

    if os.environ.get("PYTEST_XDIST_WORKER"):
        results = [_run_case(perm) for perm, _ in cases]
    else:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = [ex.submit(_run_case, perm) for perm, _ in cases]
            results = [fut.result() for fut in futures]

    for (_, expected), labels in zip(cases, results):
        if expected is None:
            assert labels == [], f"Quarantined-HIP S0 must have 0 false alarms, got {labels}"
        else:
            assert labels, f"Quarantined-HIP user1 must still detect {expected}"
            assert set(labels) == {expected}, f"Expected ONLY {expected}, got {labels}"


def test_live_swap_monitor_two_quarantined_slots_bails_out_cleanly() -> None:
    """PR-review Fix #2: 2+ quarantined slots (HIP+WAIST, HIP+L_UA) bail out and return None."""
    if not USER1_060210.is_file():
        pytest.skip(f"Missing real capture: {USER1_060210}")
    cap = fx.load_real_capture_slice(USER1_060210, 480.0, 540.0, k_slots=9, use_cache=False)
    t0 = float(cap.t_sec[0])

    for extra_slot in (SLOT_WAIST, SLOT_L_UA):
        rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
        rig.imus[SLOT_HIP].accel_polarity_trusted = False
        rig.imus[extra_slot].accel_polarity_trusted = False
        mon = LiveSwapMonitor()
        for i in range(0, cap.n_frames, 2):
            ts = float(cap.t_sec[i] - t0)
            ns = int(1_000_000_000 + ts * 1e9)
            _feed_6t_rig_frame(rig, cap, i, S5_LSH_CHEST, ns)
            _set_imu_tracker(rig.imus[extra_slot], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0, ns)
            mon.ingestFromSkeleton(rig.skel, nowNs=ns)
            if i > 0 and i % 2000 == 0:
                al = mon.evaluateIfDue(ts, minEvalIntervalS=5.0, minMotionFrames=400, yFloorM=0.0)
                assert al is None, f"2+ quarantined slots (HIP+{extra_slot}) must return None, got {al}"


def test_proportions_and_automount_swap_apply_vs_ignore_real_user2() -> None:
    """Fix #1C: Proportions and Auto-Mount surface swaps and fix tracker positions on applySwaps=True vs ignore on False."""
    if not USER2_235908.is_file():
        pytest.skip(f"Missing real capture: {USER2_235908}")
    cap = fx.load_real_capture_slice(USER2_235908, 15.9, 87.8, k_slots=9, use_cache=False)
    t0 = float(cap.t_sec[0])

    # 1. PhysicsProportionsCalibrator: applySwaps=True fixes CHEST<->L_SH; applySwaps=False preserves original positions
    for do_apply_swaps in (False, True):
        rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
        phys_chest_tr = rig.imus[SLOT_L_SH]  # S5: raw slot 5 (L_SH) receives physical CHEST
        phys_lsh_tr = rig.imus[SLOT_CHEST]   # S5: raw slot 2 (CHEST) receives physical L_SH
        pcal = PhysicsProportionsCalibrator()
        pcal.startCapture()
        for i in range(0, cap.n_frames, 2):
            ns = int(1_000_000_000 + (float(cap.t_sec[i]) - t0) * 1e9)
            _feed_6t_rig_frame(rig, cap, i, S5_LSH_CHEST, ns)
            pcal.captureTickFromSkeleton(rig.skel, nowNs=ns)
        prop = pcal.stopAndSolve(rig.skel, yFloorM=0.0)
        assert prop.ok, f"Proportions solve failed: {prop.message}"
        assert prop.swapDetected is True
        assert prop.swapCount == 1
        assert prop.defaultApplySwaps is True
        assert any(c.label == "CHEST<->L_SH" for c in prop.swapCandidates)
        assert pcal.applyLastProposal(rig.skel, applyMounting=True, applySwaps=do_apply_swaps) is True
        if do_apply_swaps:
            assert rig.skel.imu_trackers[SLOT_CHEST] is phys_chest_tr
            assert rig.skel.imu_trackers[SLOT_L_SH] is phys_lsh_tr
            assert phys_chest_tr.position == TrackerPosition.CHEST
            assert phys_lsh_tr.position == TrackerPosition.LEFT_LOWER_LEG
            cleared_prop = pcal.lastProposal
            assert cleared_prop is not None
            assert cleared_prop.swapDetected is False
            assert cleared_prop.swapCount == 0
            assert cleared_prop.swapCandidates == []
            assert cleared_prop.defaultApplySwaps is False
            # Duplicate apply with applySwaps=True must be idempotent and never invert back
            assert pcal.applyLastProposal(rig.skel, applyMounting=False, applySwaps=True) is True
            assert rig.skel.imu_trackers[SLOT_CHEST] is phys_chest_tr
            assert rig.skel.imu_trackers[SLOT_L_SH] is phys_lsh_tr
        else:
            assert rig.skel.imu_trackers[SLOT_CHEST] is phys_lsh_tr
            assert rig.skel.imu_trackers[SLOT_L_SH] is phys_chest_tr

    # 2. ContinuousMountingCalibrator: stopAndApply(applySwaps=False) surfaces swap, then applyLastOutcomeSwaps fixes it
    rig_m = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    phys_chest_m = rig_m.imus[SLOT_L_SH]
    phys_lsh_m = rig_m.imus[SLOT_CHEST]
    mcal = ContinuousMountingCalibrator()
    otpe = OnlineTrackerPositionEstimator()
    mcal.start(nowNs=1_000_000_000)
    for i in range(0, cap.n_frames, 2):
        ns = int(1_000_000_000 + (float(cap.t_sec[i]) - t0) * 1e9)
        _feed_6t_rig_frame(rig_m, cap, i, S5_LSH_CHEST, ns)
        mcal.tickFromSkeleton(rig_m.skel, nowNs=ns)
    out = mcal.stopAndApply(rig_m.skel, otpe, applySwaps=False)
    assert out.valid
    assert out.result.swapDetected is True
    assert out.result.swapCount == 1
    assert out.result.defaultApplySwaps is True
    assert any(c.label == "CHEST<->L_SH" for c in out.result.swapCandidates)
    # Before user confirms, tracker positions stay untouched
    assert rig_m.skel.imu_trackers[SLOT_CHEST] is phys_lsh_m
    assert rig_m.skel.imu_trackers[SLOT_L_SH] is phys_chest_m

    # Now user clicks "Apply Swap"
    out_fixed = mcal.applyLastOutcomeSwaps(rig_m.skel, otpe, applySwaps=True)
    assert out_fixed is not None and out_fixed.valid
    assert out_fixed.result.swapDetected is False
    assert out_fixed.result.swapCount == 0
    assert rig_m.skel.imu_trackers[SLOT_CHEST] is phys_chest_m
    assert rig_m.skel.imu_trackers[SLOT_L_SH] is phys_lsh_m

    # Duplicate applyLastOutcomeSwaps(applySwaps=True) must return None (clean no-op)
    out_dup = mcal.applyLastOutcomeSwaps(rig_m.skel, otpe, applySwaps=True)
    assert out_dup is None
    assert rig_m.skel.imu_trackers[SLOT_CHEST] is phys_chest_m
    assert rig_m.skel.imu_trackers[SLOT_L_SH] is phys_lsh_m


def test_role_swap_without_mounting_resets_estimator_state(tmp_path: Path) -> None:
    """PR-review Fix #3: Proportions & FTS swaps with applyMounting=False reset stale per-slot state."""
    if not USER2_235908.is_file():
        pytest.skip(f"Missing real capture: {USER2_235908}")
    cap = fx.load_real_capture_slice(USER2_235908, 15.9, 87.8, k_slots=9, use_cache=False)
    t0 = float(cap.t_sec[0])
    stale_lsh_u = [-0.02, -0.05, 0.04, 0.01, 0.22, 0.03]

    # 1. Proportions apply(applyMounting=False, applySwaps=True)
    rig_p = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    phys_chest_p = rig_p.imus[SLOT_L_SH]
    phys_lsh_p = rig_p.imus[SLOT_CHEST]
    mgr_p = IkHeadingManager(rig_p.skel, configPath=tmp_path / "prop_nomount.yml", startBackgroundWorker=False)
    try:
        mgr_p.handle_proportions_action("start")
        for i in range(0, cap.n_frames, 2):
            ns = int(1_000_000_000 + (float(cap.t_sec[i]) - t0) * 1e9)
            _feed_6t_rig_frame(rig_p, cap, i, S5_LSH_CHEST, ns)
            mgr_p.proportions.captureTickFromSkeleton(rig_p.skel, nowNs=ns)
        mgr_p.handle_proportions_action("stop")
        assert mgr_p.proportions.lastProposal is not None and mgr_p.proportions.lastProposal.swapDetected is True
        mgr_p.otpe.set_active_topology(False, False, False)
        mgr_p.otpe.set_nominal_priors_from_skeleton(rig_p.skel)
        mgr_p.otpe.load_warm_start_per_edge_guarded({"L_TH->L_SH": stale_lsh_u})
        mgr_p.otpe.capture_current_mount_rot_fix(rig_p.skel)
        assert mgr_p.otpe.is_edge_warm_trusted(4) or mgr_p.otpe.is_edge_green(4)

        mgr_p.handle_proportions_action("apply", apply_mounting=False, apply_swaps=True)
        assert rig_p.skel.imu_trackers[SLOT_CHEST] is phys_chest_p
        assert rig_p.skel.imu_trackers[SLOT_L_SH] is phys_lsh_p
        assert not mgr_p.otpe.is_edge_warm_trusted(4)
        assert not mgr_p.otpe.is_edge_green(4)
        assert mgr_p.mounting.lastResult is None
        assert mgr_p.proportions.lastProposal is not None and mgr_p.proportions.lastProposal.swapDetected is False

        # Duplicate apply via IkHeadingManager must keep canonical roles
        mgr_p.handle_proportions_action("apply", apply_mounting=False, apply_swaps=True)
        assert rig_p.skel.imu_trackers[SLOT_CHEST] is phys_chest_p
        assert rig_p.skel.imu_trackers[SLOT_L_SH] is phys_lsh_p
    finally:
        mgr_p.shutdown()

    # 2. First-Time Setup apply(applyMounting=False, applySwaps=True)
    rig_f = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    for unused_s in (1, 7, 8):
        if rig_f.imus[unused_s] is not None:
            rig_f.imus[unused_s].set_status(TrackerStatus.DISCONNECTED)
    phys_chest_f = rig_f.imus[SLOT_L_SH]
    phys_lsh_f = rig_f.imus[SLOT_CHEST]
    mgr_f = IkHeadingManager(rig_f.skel, configPath=tmp_path / "fts_nomount.yml", startBackgroundWorker=False)
    try:
        mgr_f.handle_first_time_setup_action("start")
        for i in range(0, cap.n_frames, 2):
            ns = int(1_000_000_000 + (float(cap.t_sec[i]) - t0) * 1e9)
            _feed_6t_rig_frame(rig_f, cap, i, S5_LSH_CHEST, ns)
            mgr_f.first_time_setup.captureTickFromSkeleton(rig_f.skel, nowNs=ns)
        solved_f = mgr_f.handle_first_time_setup_action("stop")
        assert solved_f.firstTimeSetup.summary is not None and solved_f.firstTimeSetup.summary.ok is True
        mgr_f.otpe.set_active_topology(False, False, False)
        mgr_f.otpe.set_nominal_priors_from_skeleton(rig_f.skel)
        mgr_f.otpe.load_warm_start_per_edge_guarded({"L_TH->L_SH": stale_lsh_u})
        mgr_f.otpe.capture_current_mount_rot_fix(rig_f.skel)
        assert mgr_f.otpe.is_edge_warm_trusted(4) or mgr_f.otpe.is_edge_green(4)

        mgr_f.handle_first_time_setup_action("apply", apply_mounting=False, apply_swaps=True)
        assert rig_f.skel.imu_trackers[SLOT_CHEST] is phys_chest_f
        assert rig_f.skel.imu_trackers[SLOT_L_SH] is phys_lsh_f
        assert not mgr_f.otpe.is_edge_warm_trusted(4)
        assert not mgr_f.otpe.is_edge_green(4)
        assert mgr_f.mounting.lastResult is None
    finally:
        mgr_f.shutdown()


def test_automount_user1_quarantined_hip_does_not_keep_stale_otpe_strap() -> None:
    """Fix #2B end-to-end: proper Rz180 HIP auto-compensates cleanly; improper -Rz180 (det=-1) quarantines and drops stale OTPE HIP straps."""
    if not USER1_054027.is_file():
        pytest.skip(f"Missing real capture: {USER1_054027}")
    import dataclasses
    from shark_py.shark import ik_math

    cap = fx.load_real_capture_slice(USER1_054027, 125.0, 189.0, k_slots=9, use_cache=False)
    t0 = float(cap.t_sec[0])

    rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    otpe = OnlineTrackerPositionEstimator()
    otpe.set_active_topology(False, False, False)
    otpe.set_nominal_priors_from_skeleton(rig.skel)
    # Seed a deliberately bogus stale HIP->L_TH strap (+0.09 m on X) and mark warm-trusted
    stale_hip_u = np.array([-0.067, -0.065, -0.055, -0.015, 0.273, 0.04], dtype=np.float64)
    otpe.load_warm_start_per_edge_guarded({"HIP->L_TH": stale_hip_u.tolist()})
    otpe.capture_current_mount_rot_fix(rig.skel)
    assert otpe.is_edge_warm_trusted(2) or otpe.is_edge_green(2)

    mcal = ContinuousMountingCalibrator()
    mcal.start(nowNs=1_000_000_000)
    for i in range(0, cap.n_frames, 2):
        ns = int(1_000_000_000 + (float(cap.t_sec[i]) - t0) * 1e9)
        _feed_6t_rig_frame(rig, cap, i, S0_BASE, ns)
        mcal.tickFromSkeleton(rig.skel, nowNs=ns)
    out = mcal.stopAndApply(rig.skel, otpe, applySwaps=False)
    assert out.valid
    # Real user1 054027 has proper Rz180 on HIP: Stage 0B auto-compensates it cleanly
    # (faultMask set, quarantinedMask = 0) and exposes O24_IDX_RZ180 for live polarity handoff.
    assert (out.accelPolarityFaultMask & (1 << SLOT_HIP)) != 0
    assert out.accelPolarityO24Idx is not None and int(out.accelPolarityO24Idx[SLOT_HIP]) == ik_math.O24_IDX_RZ180
    assert (out.accelPolarityQuarantinedMask & (1 << SLOT_HIP)) == 0

    # Verify truly unresolvable/improper (det = -1) HIP accel IS quarantined and does NOT keep stale OTPE strap
    a_imp = cap.a_raw.copy()
    a_imp[:, SLOT_HIP, :] = -a_imp[:, SLOT_HIP, :]
    cap_imp = dataclasses.replace(cap, a_raw=a_imp)

    rig_imp = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    otpe_imp = OnlineTrackerPositionEstimator()
    otpe_imp.set_active_topology(False, False, False)
    otpe_imp.set_nominal_priors_from_skeleton(rig_imp.skel)
    otpe_imp.load_warm_start_per_edge_guarded({"HIP->L_TH": stale_hip_u.tolist()})
    otpe_imp.capture_current_mount_rot_fix(rig_imp.skel)
    assert otpe_imp.is_edge_warm_trusted(2) or otpe_imp.is_edge_green(2)

    mcal_imp = ContinuousMountingCalibrator()
    mcal_imp.start(nowNs=1_000_000_000)
    for i in range(0, cap_imp.n_frames, 2):
        ns = int(1_000_000_000 + (float(cap_imp.t_sec[i]) - t0) * 1e9)
        _feed_6t_rig_frame(rig_imp, cap_imp, i, S0_BASE, ns)
        mcal_imp.tickFromSkeleton(rig_imp.skel, nowNs=ns)
    out_imp = mcal_imp.stopAndApply(rig_imp.skel, otpe_imp, applySwaps=False)
    assert out_imp.valid
    assert (out_imp.accelPolarityQuarantinedMask & (1 << SLOT_HIP)) != 0
    # HIP->L_TH (edge 2) touches quarantined HIP, so stale strap MUST NOT be preserved!
    assert not otpe_imp.is_edge_warm_trusted(2)
    assert not otpe_imp.is_edge_green(2)


def test_first_time_setup_apply_excludes_moved_and_newly_assigned_otpe_edges() -> None:
    """PR-review P1/P2: FTS apply(applyMounting=True) blocks stale OTPE keep on moved/blind/needReSolve edges while keeping unmoved clean edges."""
    if not REC_044516.is_file():
        pytest.skip(f"Missing real capture: {REC_044516}")
    cap = fx.load_real_capture_slice(REC_044516, 10.9, 52.0, k_slots=9, use_cache=False)
    t0 = float(cap.t_sec[0])
    stale_lsh_u = [-0.02, -0.05, 0.04, 0.01, 0.22, 0.03]
    stale_rsh_u = [0.02, -0.05, 0.04, -0.01, 0.22, 0.03]

    cases = (
        ("assigned_S5_qMask0", S5_LSH_CHEST, None, True),
        ("mixed_5plus1_blind_S0_qMask0", S0_BASE, SLOT_L_SH, True),
        ("mixed_5plus1_needReSolve_S1_qMask0", S1_LTH_RTH, SLOT_L_SH, False),
    )
    for name, perm, unassign_slot, apply_swaps in cases:
        rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
        for unused_s in (1, 7, 8):
            if rig.imus[unused_s] is not None:
                rig.imus[unused_s].set_status(TrackerStatus.DISCONNECTED)
        if unassign_slot is not None:
            rig.imus[unassign_slot].set_position_role(TrackerPosition.NONE)
            rig.skel.set_trackers([rig.head] + [rig.imus[s] for s in (0, 2, 3, 4, 5, 6)])

        otpe = OnlineTrackerPositionEstimator()
        otpe.set_active_topology(False, False, False)
        otpe.set_nominal_priors_from_skeleton(rig.skel)
        fts = FirstTimeSetupCalibrator()
        fts.start(rig.skel)
        for i in range(0, cap.n_frames, 2):
            ns = int(1_000_000_000 + (float(cap.t_sec[i]) - t0) * 1e9)
            _feed_6t_rig_frame(rig, cap, i, perm, ns)
            fts.captureTickFromSkeleton(rig.skel, nowNs=ns)
        stop_snap = fts.stopAndSolve(rig.skel, otpe)
        assert stop_snap.summary is not None and stop_snap.summary.ok is True, f"{name}: FTS solve failed"

        # Seed stale warm-trusted straps on moved/newly-assigned L_TH->L_SH (edge 4)
        # and unmoved clean R_TH->R_SH (edge 5, strapGamma < 0.65 on ski capture).
        otpe.load_warm_start_per_edge_guarded({"L_TH->L_SH": stale_lsh_u, "R_TH->R_SH": stale_rsh_u})
        otpe.capture_current_mount_rot_fix(rig.skel)
        assert otpe.is_edge_warm_trusted(4)
        assert otpe.is_edge_warm_trusted(5)

        fts.apply(
            rig.skel,
            otpe,
            applyMounting=True,
            applySwaps=apply_swaps,
        )
        assert not otpe.is_edge_green(4), f"{name}: moved/newly-assigned edge 4 must NOT keep stale OTPE strap"
        assert otpe.is_edge_green(5) and otpe.is_edge_warm_trusted(5), (
            f"{name}: unmoved clean edge 5 (strapGamma < 0.65) must preserve pre-existing OTPE strap"
        )
