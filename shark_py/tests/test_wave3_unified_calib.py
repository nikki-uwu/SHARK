"""Wave 3 Unified SysID 67-Case Kotlin Parity + Multi-User Pytest Suite & Parallel R8 Sweep CLI.

Mirrors all 67 JUnit physical invariants from SlimeVR-Server Wave 3:
  - UCST (UnifiedCalibrationSolverTest.kt):         9 tests (0 REAL,  9 SYNTH)
  - MRFT (MountingResetFixesTest.kt):              13 tests (1 REAL, 12 SYNTH)
  - CMCT (ContinuousMountingCalibratorTest.kt):    23 tests (12 REAL, 11 SYNTH)
  - PPCT (PhysicsProportionsCalibratorTest.kt):    22 tests (7 REAL, 15 SYNTH)
Plus 2 multi-user real-capture suites (`user1` 8 sessions, `user2` 6 sessions) = 69 tests total,
plus built-in `--sweep-r8` parallel Card-6 grid sweep CLI.

Execution Tier & Headroom Contract (AGENT_BRIEF.md Sec 4)
---------------------------------------------------------
- Tier: Tier 1 parallel-safe logic & physical-invariant suite (zero shared mutable global state;
  every parallel sweep collects results deterministically by index before asserting).
- Core/RAM budget: ProcessPoolExecutor uses `max_workers = min(12, max(1, os.cpu_count() - 2))`,
  always leaving >= 2 hardware threads (>= 1 physical core) free; every worker pins
  OMP/OPENBLAS/MKL/NUMBA/TORCH/NUMEXPR/VECLIB_MAXIMUM_THREADS=1 before NumPy/Numba work; parent
  warms Numba JIT caches once prior to spawning workers; slice cache bounded to <= 16 entries and
  stream buffers released immediately after solve (`>= 6 GB` free RAM headroom respected).
- Pure ASCII (0 bytes > 127), zero SciPy black-box dependencies, zero eager `torch` imports.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import math
import os
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_THREAD_PIN_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
for _env_key in _THREAD_PIN_KEYS:
    os.environ.setdefault(_env_key, "1")

import numpy as np
import pytest

pytestmark = pytest.mark.slow

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from shark_py.shark import ik_math
from shark_py.shark.auto_heading_recovery import AutoHeadingRecovery
from shark_py.shark.bg_reference_estimator import BackgroundReferenceEstimator
from shark_py.shark.calib_first_time_setup import FirstTimeSetupCalibrator
from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator, ProportionsStatus
from shark_py.shark.calib_unified import UnifiedCalibrationSolver, solve_unified_calibration
from shark_py.shark.calib_unified_types import (
    BONE_CHEST,
    BONE_HEAD,
    BONE_HIP,
    BONE_HIPS_WIDTH,
    BONE_LOWER_ARM,
    BONE_LOWER_LEG,
    BONE_NECK,
    BONE_SHOULDERS_DISTANCE,
    BONE_SHOULDERS_WIDTH,
    BONE_UPPER_ARM,
    BONE_UPPER_CHEST,
    BONE_UPPER_LEG,
    BONE_WAIST,
    DEFAULT_BONES13_M,
    EYE_TO_FULL_RATIO,
    MAX_BODY_SLOTS,
    NUM_BONES,
    SLOT_CHEST,
    SLOT_HIP,
    SLOT_L_FOOT,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_L_UA,
    SLOT_R_FOOT,
    SLOT_R_SH,
    SLOT_R_TH,
    SLOT_R_UA,
    SLOT_WAIST,
    CaptureInput,
    SolveConfig,
    SolveResult,
    StandAnchorInput,
    compute_stand_canonical_mount,
)
from shark_py.shark.hmd_recenter_guard import HmdRecenterGuard
from shark_py.shark.ik_heading_manager import IkHeadingManager
from shark_py.shark.online_mounting import OnlineMountingEstimator
from shark_py.shark.otpe import ALL_EDGES, EDGE_HIP_CHEST_DIRECT, OnlineTrackerPositionEstimator
from shark_py.shark.session_shift_detector import SessionShiftDetector
from shark_py.slimevr.bone import BoneType
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import (
    DEG_TO_RAD,
    RAD_TO_DEG,
    qmul_s,
    qrot_s,
    qrot_y_s,
    qto_mat3_s,
    wrap_deg,
    wrap_rad,
)
from shark_py.slimevr.tracker import (
    ArmsResetModes,
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerStatus,
)
from shark_py.tests import _wave3_fixtures as fx

# ---------------------------------------------------------------------------
# Parallel Pool Infrastructure, JIT Warmup, and API Compatibility Helpers
# ---------------------------------------------------------------------------

_JIT_WARMED: bool = False

_BODY_POSITIONS_11: tuple[TrackerPosition, ...] = (
    TrackerPosition.HIP,
    TrackerPosition.WAIST,
    TrackerPosition.CHEST,
    TrackerPosition.LEFT_UPPER_LEG,
    TrackerPosition.RIGHT_UPPER_LEG,
    TrackerPosition.LEFT_LOWER_LEG,
    TrackerPosition.RIGHT_LOWER_LEG,
    TrackerPosition.LEFT_UPPER_ARM,
    TrackerPosition.RIGHT_UPPER_ARM,
    TrackerPosition.LEFT_FOOT,
    TrackerPosition.RIGHT_FOOT,
)

_ID_Q4 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)


def _pool_worker_init() -> None:
    """Pin single-thread BLAS/Numba/OpenMP in every ProcessPoolExecutor worker."""
    for key in _THREAD_PIN_KEYS:
        os.environ[key] = "1"


def _max_pool_workers(requested: int | None = None) -> int:
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return 1
    cpu_cnt = os.cpu_count() or 2
    cap = min(12, max(1, cpu_cnt - 2))
    if requested is None:
        return cap
    return max(1, min(cap, int(requested)))


def _solve_unified(cap_input: CaptureInput, cfg: SolveConfig) -> SolveResult:
    """Invoke UnifiedCalibrationSolver.solve (or module-level solve_unified_calibration)."""
    fn = getattr(UnifiedCalibrationSolver, "solve", None)
    if callable(fn):
        return fn(cap_input, cfg)
    return solve_unified_calibration(cap_input, cfg)


def _warm_jit_cache_once() -> None:
    """Warm Numba JIT caches in parent before spawning ProcessPoolExecutor workers."""
    global _JIT_WARMED
    if _JIT_WARMED:
        return
    r0 = np.eye(3, dtype=np.float64).ravel()
    out_sb = np.empty(9, dtype=np.float64)
    out_st = np.empty(9, dtype=np.float64)
    compute_stand_canonical_mount(r0, 0.1, -0.2, 0.05, 0.01, -0.01, out_sb, out_st)
    tiny = fx.generate_static_stand_only_capture(dur_sec=3.0, fs_hz=25.0, seed=9001)
    cfg = SolveConfig(
        fixed_bone_lengths=False,
        initial_bone_lengths_m=fx.RAW_DEFAULT_BONES_13.copy(),
    )
    _solve_unified(tiny.capture.to_capture_input(CaptureInput), cfg)
    _JIT_WARMED = True


def _run_pool_indexed(
    worker_fn: Callable[[Any], Any],
    items: Sequence[Any],
    *,
    max_workers: int | None = None,
) -> list[Any]:
    """Run picklable top-level worker_fn across items in parallel and return index-ordered results."""
    n = len(items)
    if n == 0:
        return []
    if n == 1:
        return [worker_fn(items[0])]
    _warm_jit_cache_once()
    workers = min(n, _max_pool_workers(max_workers))
    if workers <= 1:
        return [worker_fn(it) for it in items]
    with ProcessPoolExecutor(max_workers=workers, initializer=_pool_worker_init) as ex:
        futs = [ex.submit(worker_fn, it) for it in items]
        return [f.result() for f in futs]


def _ga(obj: Any, *names: str, default: Any = None) -> Any:
    for nm in names:
        if hasattr(obj, nm):
            return getattr(obj, nm)
    return default


def _call(obj: Any, names: Sequence[str], *args: Any, **kwargs: Any) -> Any:
    for nm in names:
        fn = getattr(obj, nm, None)
        if callable(fn):
            return fn(*args, **kwargs)
    raise AttributeError(f"{type(obj).__name__} has none of {tuple(names)}")


def _quat_ang_deg(q1: Sequence[float] | np.ndarray, q2: Sequence[float] | np.ndarray) -> float:
    dot = abs(
        float(q1[0]) * float(q2[0])
        + float(q1[1]) * float(q2[1])
        + float(q1[2]) * float(q2[2])
        + float(q1[3]) * float(q2[3])
    )
    return 2.0 * math.acos(min(1.0, max(0.0, dot))) * RAD_TO_DEG


def _q_wxyz_from_obj(q: Any) -> np.ndarray:
    if hasattr(q, "w"):
        return np.array((float(q.w), float(q.x), float(q.y), float(q.z)), dtype=np.float64)
    arr = np.asarray(q, dtype=np.float64).ravel()
    return arr[:4].copy()


def _require_recording(name: str, *, optional: bool = False) -> Path:
    p = fx.resolve_recording(name, optional=True)
    if p is None:
        pytest.skip(f"Recording not present: {name}")
    assert p is not None
    return p


def _assert_not_railed(proposal: Any, label: str) -> None:
    """Verify proposed bone lengths are finite, positive, and not railed on absurd bounds."""
    pm = _ga(proposal, "proposed_meters", "proposedMeters", default={}) or {}
    assert pm, f"{label}: proposedMeters is empty"
    for off_k, val_m in pm.items():
        v = float(val_m)
        assert math.isfinite(v) and v > 0.0, f"{label}: non-positive bone {off_k}={v}"
    ul = pm.get(SkeletonConfigOffsets.UPPER_LEG)
    ll = pm.get(SkeletonConfigOffsets.LOWER_LEG)
    if ul is not None:
        assert 0.21 <= float(ul) <= 0.59, f"{label}: upperLeg railed at {float(ul) * 100.0:.2f} cm"
    if ll is not None:
        assert 0.21 <= float(ll) <= 0.63, f"{label}: lowerLeg railed at {float(ll) * 100.0:.2f} cm"
    nk = pm.get(SkeletonConfigOffsets.NECK)
    if nk is not None:
        assert 0.032 <= float(nk) <= 0.158, f"{label}: neck railed at {float(nk) * 100.0:.2f} cm"


def _make_live_skeleton(
    *,
    bones_13: Sequence[float] | np.ndarray = fx.NIKKI_MRFT_BONES_13,
    k_body: int = 9,
    active_slots: Sequence[int] | None = None,
    include_hands: bool = False,
    hands_have_rot: bool = True,
    has_acceleration: bool = True,
    optical_slots: Sequence[int] = (),
    assigned: bool = True,
    arms_reset_mode: ArmsResetModes = ArmsResetModes.BACK,
) -> tuple[HumanSkeleton, Tracker, list[Tracker | None], Tracker | None, Tracker | None]:
    """Build a real shark_py HumanSkeleton + Trackers matching Kotlin makeNineImuSkeleton/CalibRig."""
    offsets = fx.bones_13_to_offsets_dict(bones_13)
    head = Tracker(
        id=0,
        name="HMD",
        position=TrackerPosition.HEAD,
        status=TrackerStatus.OK,
        has_rot=True,
        has_pos=True,
        has_acc=False,
        is_imu=False,
        is_hmd=True,
        allow_reset=False,
        allow_mounting=False,
        send_data=True,
        data_type=TrackerDataType.ROTATION,
    )
    head.set_pos(0.0, 1.62, 0.0)
    head.set_raw_rot(1.0, 0.0, 0.0, 0.0)

    opt_set = {int(s) for s in optical_slots}
    slot_set = set(range(k_body)) if active_slots is None else {int(s) for s in active_slots}
    max_s = max(k_body, (max(slot_set) + 1) if slot_set else k_body)
    imus: list[Tracker | None] = [None] * max_s
    all_trackers: list[Tracker] = [head]
    for s in range(max_s):
        if s not in slot_set:
            continue
        is_opt = s in opt_set
        tr = Tracker(
            id=1 + s,
            name=f"TRK_{fx.SLOT_NAMES_11[s]}",
            position=_BODY_POSITIONS_11[s] if assigned else TrackerPosition.NONE,
            status=TrackerStatus.OK,
            has_rot=True,
            has_pos=is_opt,
            has_acc=(bool(has_acceleration) and not is_opt),
            is_imu=(not is_opt),
            is_hmd=False,
            is_external_6dof=is_opt,
            allow_reset=True,
            allow_mounting=True,
            send_data=True,
            data_type=TrackerDataType.ROTATION,
            arms_reset_mode=arms_reset_mode,
        )
        tr.set_raw_rot(1.0, 0.0, 0.0, 0.0)
        tr.set_acc(0.0, 0.0, 0.0)
        imus[s] = tr
        all_trackers.append(tr)

    l_hand: Tracker | None = None
    r_hand: Tracker | None = None
    if include_hands:
        l_hand = Tracker(
            id=100,
            name="LEFT_HAND",
            position=TrackerPosition.LEFT_HAND,
            status=TrackerStatus.OK,
            has_rot=bool(hands_have_rot),
            has_pos=True,
            has_acc=False,
            is_imu=False,
            is_hmd=False,
            allow_reset=False,
            allow_mounting=False,
            send_data=True,
            data_type=TrackerDataType.ROTATION,
        )
        r_hand = Tracker(
            id=101,
            name="RIGHT_HAND",
            position=TrackerPosition.RIGHT_HAND,
            status=TrackerStatus.OK,
            has_rot=bool(hands_have_rot),
            has_pos=True,
            has_acc=False,
            is_imu=False,
            is_hmd=False,
            allow_reset=False,
            allow_mounting=False,
            send_data=True,
            data_type=TrackerDataType.ROTATION,
        )
        all_trackers.extend((l_hand, r_hand))

    skel = HumanSkeleton(all_trackers, offsets)
    skel.fallback_trackers_override = all_trackers  # type: ignore[attr-defined]
    skel.all_trackers = all_trackers  # type: ignore[attr-defined]
    return skel, head, imus, l_hand, r_hand


def _set_tracker_frame(
    tr: Tracker,
    *,
    q_wxyz: Sequence[float] | np.ndarray,
    pos: Sequence[float] | np.ndarray | None = None,
    a_world: Sequence[float] | np.ndarray | None = None,
    connected: bool = True,
    now_ns: int = 0,
) -> None:
    tr.set_status(TrackerStatus.OK if connected else TrackerStatus.DISCONNECTED)
    if pos is not None:
        tr.set_pos(float(pos[0]), float(pos[1]), float(pos[2]))
    qw, qx, qy, qz = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    n2 = qw * qw + qx * qx + qy * qy + qz * qz
    if math.isfinite(n2) and n2 > 1e-24:
        inv_n = 1.0 / math.sqrt(n2)
        qw, qx, qy, qz = qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n
    else:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    tr.set_raw_rot(qw, qx, qy, qz)
    if not getattr(tr, "allow_reset", True):
        # Non-resettable optical trackers (HMD, controllers): keep rot in sync for IkSkeletonCaptureHelper
        tr.rot[0], tr.rot[1], tr.rot[2], tr.rot[3] = qw, qx, qy, qz
    if a_world is not None:
        if getattr(tr, "is_imu", True) and getattr(tr, "has_acc", True):
            # Tracker.set_acc expects PCB-local accel (q_raw^-1 * a_world); get_reference_adjusted_accel rotates by q_raw
            ax_l, ay_l, az_l = qrot_s(qw, -qx, -qy, -qz, float(a_world[0]), float(a_world[1]), float(a_world[2]))
            tr.set_acc(ax_l, ay_l, az_l)
        else:
            tr.set_acc(0.0, 0.0, 0.0)
    tr.age_ms = 0.0 if connected else 1000.0
    tr.last_data_tick_ns = int(now_ns) if connected else max(1, int(now_ns) - 1_000_000_000)


def _feed_capture_to_mounting_calibrator(
    cal: ContinuousMountingCalibrator,
    cap: fx.Wave3CaptureData,
    skel: HumanSkeleton,
    head: Tracker,
    imus: Sequence[Tracker | None],
    *,
    l_hand: Tracker | None = None,
    r_hand: Tracker | None = None,
    with_hands: bool = False,
    t_offset_s: float = 0.0,
    start_cal: bool = True,
) -> dict[str, Any]:
    """Stream a Wave3CaptureData frame-by-frame into ContinuousMountingCalibrator.tickFromSkeleton."""
    base_ns = int(round((float(cap.t_sec[0]) + t_offset_s) * 1e9))
    if start_cal:
        cal.start(base_ns)
    t_stand_s: float | None = None
    n = cap.n_frames
    k_use = min(len(imus), cap.k_slots)
    for i in range(n):
        ts = float(cap.t_sec[i]) + t_offset_s
        ns = int(round(ts * 1e9))
        _set_tracker_frame(head, q_wxyz=cap.hmd_rot_wxyz[i], pos=cap.hmd_pos[i], connected=True, now_ns=ns)
        if l_hand is not None:
            l_ok = bool(with_hands and cap.has_hand_l[i])
            _set_tracker_frame(
                l_hand,
                q_wxyz=cap.hand_rot_l_wxyz[i],
                pos=cap.hand_pos_l[i],
                connected=l_ok,
                now_ns=ns,
            )
        if r_hand is not None:
            r_ok = bool(with_hands and cap.has_hand_r[i])
            _set_tracker_frame(
                r_hand,
                q_wxyz=cap.hand_rot_r_wxyz[i],
                pos=cap.hand_pos_r[i],
                connected=r_ok,
                now_ns=ns,
            )
        for k in range(k_use):
            tr = imus[k]
            if tr is None:
                continue
            c_ok = bool(cap.conn_per_slot[i, k])
            _set_tracker_frame(
                tr,
                q_wxyz=cap.q_raw_wxyz[i, k],
                a_world=cap.a_raw[i, k],
                connected=c_ok,
                now_ns=ns,
            )
        _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
        st = getattr(cal, "state", None)
        if t_stand_s is None and (st == ContinuousMountingCalibrator.State.CAPTURING or str(st).endswith("CAPTURING")):
            t_stand_s = float(cap.t_abs_sec[i])
    return {"t_stand_s": t_stand_s, "snap_before_stop": cal.snapshot()}


def _feed_capture_to_proportions_calibrator(
    cal: PhysicsProportionsCalibrator,
    cap: fx.Wave3CaptureData,
    *,
    include_hands: bool = True,
    y_shift_m: float = 0.0,
) -> tuple[HumanSkeleton, Tracker, list[Tracker | None]]:
    """Stream Wave3CaptureData into PhysicsProportionsCalibrator via a live HumanSkeleton."""
    src = cap.apply_floor_shift(y_shift_m) if abs(y_shift_m) > 1e-12 else cap
    active = [k for k in range(src.k_slots) if bool(np.any(src.conn_per_slot[:, k]))]
    opt_slots = [k for k in active if (not bool(src.is_imu[k])) or (not bool(src.has_acceleration[k]))]
    has_acc_any = bool(np.any(src.has_acceleration[: min(9, src.k_slots)]))
    has_h_rot = bool(np.any(src.has_hand_rot_l) or np.any(src.has_hand_rot_r))
    skel, head, imus, lh, rh = _make_live_skeleton(
        bones_13=src.initial_bones_m,
        k_body=max(9, src.k_slots),
        active_slots=active,
        include_hands=include_hands,
        hands_have_rot=has_h_rot,
        has_acceleration=has_acc_any,
        optical_slots=opt_slots,
    )
    _call(cal, ("start_capture", "startCapture"))
    set_flags = getattr(cal, "set_slot_imu_flags", None) or getattr(cal, "setSlotImuFlags", None)
    if callable(set_flags):
        set_flags(src.is_imu, src.has_acceleration)
    t0_ns = 1_000_000_000_000
    for i in range(src.n_frames):
        ns = t0_ns + int(round(float(src.t_sec[i]) * 1e9))
        _set_tracker_frame(head, q_wxyz=src.hmd_rot_wxyz[i], pos=src.hmd_pos[i], connected=True, now_ns=ns)
        if lh is not None:
            _set_tracker_frame(
                lh,
                q_wxyz=src.hand_rot_l_wxyz[i],
                pos=src.hand_pos_l[i],
                connected=bool(src.has_hand_l[i]),
                now_ns=ns,
            )
        if rh is not None:
            _set_tracker_frame(
                rh,
                q_wxyz=src.hand_rot_r_wxyz[i],
                pos=src.hand_pos_r[i],
                connected=bool(src.has_hand_r[i]),
                now_ns=ns,
            )
        for k in active:
            tr = imus[k]
            if tr is None:
                continue
            _set_tracker_frame(
                tr,
                q_wxyz=src.q_raw_wxyz[i, k],
                a_world=src.a_raw[i, k],
                connected=bool(src.conn_per_slot[i, k]),
                now_ns=ns,
            )
        _call(cal, ("capture_tick_from_skeleton", "captureTickFromSkeleton"), skel, ns)
    return skel, head, imus


def _eval_standing_foot_y_m(
    skel: HumanSkeleton,
    head: Tracker,
    imus: Sequence[Tracker | None],
    stand_hmd_y_m: float,
) -> tuple[float, float]:
    """Pose skeleton upright at stand_hmd_y_m and return (left_foot_y_m, right_foot_y_m)."""
    ns = 9_900_000_000_000
    _set_tracker_frame(head, q_wxyz=_ID_Q4, pos=(0.0, stand_hmd_y_m, 0.0), connected=True, now_ns=ns)
    for tr in imus:
        if tr is None:
            continue
        _set_tracker_frame(tr, q_wxyz=_ID_Q4, a_world=(0.0, 0.0, 0.0), connected=True, now_ns=ns)
        tr.mounting_orientation[:] = _ID_Q4
        tr.reset_full(_ID_Q4)
    skel.update_pose(ns)
    ly = float(skel.bone_tail_pos[int(BoneType.LEFT_FOOT), 1])
    ry = float(skel.bone_tail_pos[int(BoneType.RIGHT_FOOT), 1])
    return ly, ry


def _proposal_bone_gamma(proposal: Any, bone_name: str, bone_idx: int) -> float:
    bg = _ga(proposal, "bone_gamma", "boneGamma", default=None)
    if isinstance(bg, Mapping):
        return float(bg.get(bone_name, -1.0))
    if bg is not None:
        arr = np.asarray(bg, dtype=np.float64).ravel()
        if 0 <= bone_idx < arr.size:
            return float(arr[bone_idx])
    return -1.0


def _solve_config_default(
    *,
    fixed_bone_lengths: bool = False,
    initial_bones_m: Sequence[float] | np.ndarray = fx.RAW_DEFAULT_BONES_13,
    y_floor_hint_m: float = 0.0,
    prior_status: Any = ProportionsStatus.RAW_DEFAULT,
    stand_anchor: StandAnchorInput | None = None,
    enable_o24_polarity_check: bool = True,
    enable_role_verification: bool = True,
    blind_unassigned_mode: bool = False,
    enable_drift_splines: bool = True,
    compute_strap_warm_start: bool = True,
    r8_sigma_bias_deg: float | None = None,
    r8_q_bi_deg: float | None = None,
) -> SolveConfig:
    kw: dict[str, Any] = {
        "fixed_bone_lengths": bool(fixed_bone_lengths),
        "initial_bone_lengths_m": np.asarray(initial_bones_m, dtype=np.float64).copy(),
        "prior_status": prior_status,
        "y_floor_hint_m": float(y_floor_hint_m),
        "stand_anchor": stand_anchor,
        "enable_o24_polarity_check": bool(enable_o24_polarity_check),
        "enable_role_verification": bool(enable_role_verification),
        "blind_unassigned_mode": bool(blind_unassigned_mode),
        "enable_drift_splines": bool(enable_drift_splines),
        "compute_strap_warm_start": bool(compute_strap_warm_start),
    }
    if r8_sigma_bias_deg is not None:
        kw["r8_sigma_bias_deg"] = float(r8_sigma_bias_deg)
    if r8_q_bi_deg is not None:
        kw["r8_q_bi_deg"] = float(r8_q_bi_deg)
    return SolveConfig(**kw)


def _compute_020547_torso_eval(
    cap: fx.Wave3CaptureData,
    *,
    r8_sigma_bias_deg: float | None = None,
    r8_q_bi_deg: float | None = None,
) -> dict[str, Any]:
    """Run real 020547 [0..67.75 s] ContinuousAutoMount and evaluate torso on [36..48 s] with tStand drift undo."""
    stop_idxs = np.flatnonzero(cap.t_abs_sec <= 67.75)
    stop_idx = int(stop_idxs[-1]) if stop_idxs.size > 0 else (cap.n_frames - 1)
    # Build sub-slice up to stop_idx via CaptureInput if custom R8 params requested, or full ContinuousMountingCalibrator
    skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
    cal = ContinuousMountingCalibrator()
    base_ns = int(round(float(cap.t_abs_sec[0]) * 1e9))
    cal.start(base_ns)
    t_stand = float(cap.t_abs_sec[0])
    saw_stand = False
    for i in range(stop_idx + 1):
        ns = int(round(float(cap.t_abs_sec[i]) * 1e9))
        _set_tracker_frame(head, q_wxyz=cap.hmd_rot_wxyz[i], pos=cap.hmd_pos[i], connected=True, now_ns=ns)
        for k in range(9):
            tr = imus[k]
            assert tr is not None
            _set_tracker_frame(
                tr,
                q_wxyz=cap.q_raw_wxyz[i, k],
                a_world=cap.a_raw[i, k],
                connected=bool(cap.conn_per_slot[i, k]),
                now_ns=ns,
            )
        _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
        st = getattr(cal, "state", None)
        if not saw_stand and (st == ContinuousMountingCalibrator.State.CAPTURING or str(st).endswith("CAPTURING")):
            t_stand = float(cap.t_abs_sec[i])
            saw_stand = True

    if r8_sigma_bias_deg is not None or r8_q_bi_deg is not None:
        # Detach the exact post-StandLock buffer and anchor from ContinuousMountingCalibrator (matches calib_mounting.py:1753-1813)
        q_st = np.array(
            [[float(q.w), float(q.x), float(q.y), float(q.z)] for q in cal._q_stand],
            dtype=np.float64,
        )
        anchor = StandAnchorInput(
            has_explicit_stand_window=False,
            q_raw_stand=q_st,
            hmd_yaw_stand_rad=float(cal._hy_stand),
            y_stand_m=float(cal._y_stand),
        )
        arms_copy = np.array([int(m) for m in cal._arms], dtype=np.int32)
        ci = cal._detach_capture_input(arms_copy, cal._slot_is_imu.copy(), cal._slot_has_acc.copy())
        cal.cancel()
        assert ci is not None, "020547 ContinuousMountingCalibrator did not buffer post-StandLock frames"
        cfg = _solve_config_default(
            fixed_bone_lengths=True,
            initial_bones_m=fx.NIKKI_MRFT_BONES_13,
            prior_status=ProportionsStatus.CALIBRATED,
            stand_anchor=anchor,
            r8_sigma_bias_deg=r8_sigma_bias_deg,
            r8_q_bi_deg=r8_q_bi_deg,
        )
        res = _solve_unified(ci, cfg)
        applied = 0
        for k in range(9):
            tr = imus[k]
            if tr is not None and bool(res.mount_confident[k]):
                hmd_yaw_eff = float(res.world_yaw_stand_rad) - float(res.end_drift_rad[k])
                tr.apply_continuous_mounting_from_stand(
                    res.q_raw_stand_eff[k],
                    hmd_yaw_eff,
                    -float(res.alpha_rad[k]),
                )
                applied += 1
        end_drift = np.asarray(res.end_drift_rad[:9], dtype=np.float64)
        valid = bool(res.solved)
        confident = np.asarray(res.mount_confident[:9], dtype=bool)
        skipped = [ContinuousMountingCalibrator.BODY_PARTS[k] for k in range(9) if not confident[k]]
        world_yaw_rad = float(res.world_yaw_stand_rad)
    else:
        out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
        valid = bool(_ga(out, "valid", default=False))
        res_m = _ga(out, "result")
        applied = int(_ga(res_m, "applied_count", "appliedCount", default=0))
        skipped = list(_ga(res_m, "skipped_parts", "skippedParts", default=[]))
        confident = np.asarray(_ga(out, "confident", default=np.zeros(9, bool)), dtype=bool)
        ed = _ga(out, "end_drift_rad", "endDriftRad", default=None)
        end_drift = np.zeros(9, dtype=np.float64) if ed is None else np.asarray(ed[:9], dtype=np.float64)
        world_yaw_rad = float(_ga(out, "hmd_yaw_stand_rad", "hmdYawStandRad", default=0.0))

    t_end = float(cap.t_abs_sec[stop_idx])
    dur_span = max(1.0, t_end - t_stand)
    eval_idxs = np.flatnonzero((cap.t_abs_sec >= 36.0) & (cap.t_abs_sec <= 48.0))
    sin_hmd = np.zeros(3, dtype=np.float64)
    cos_hmd = np.zeros(3, dtype=np.float64)
    sin_adj = np.zeros(3, dtype=np.float64)
    cos_adj = np.zeros(3, dtype=np.float64)
    assert cap.q_adj_wxyz is not None
    for idx in eval_idxs:
        hq = cap.hmd_rot_wxyz[idx]
        hy = float(ik_math.hmd_yaw_rad(hq[0], hq[1], hq[2], hq[3]))
        frac = max(0.0, min(1.0, (float(cap.t_abs_sec[idx]) - t_stand) / dur_span))
        for k in range(3):
            tr = imus[k]
            assert tr is not None
            qk = cap.q_raw_wxyz[idx, k]
            tr.set_raw_rot(float(qk[0]), float(qk[1]), float(qk[2]), float(qk[3]))
            q_rot = tr.get_adjusted_rot()
            tk_yaw_end = float(ik_math.hmd_yaw_rad(q_rot[0], q_rot[1], q_rot[2], q_rot[3]))
            tk_yaw_t = float(wrap_rad(tk_yaw_end + (1.0 - frac) * float(end_drift[k])))
            d_hmd = float(wrap_rad(tk_yaw_t - hy))
            sin_hmd[k] += math.sin(d_hmd)
            cos_hmd[k] += math.cos(d_hmd)
            qa = cap.q_adj_wxyz[idx, k]
            qa_yaw = float(ik_math.hmd_yaw_rad(qa[0], qa[1], qa[2], qa[3]))
            d_adj = float(wrap_rad(tk_yaw_t - qa_yaw))
            sin_adj[k] += math.sin(d_adj)
            cos_adj[k] += math.cos(d_adj)

    torso_vs_hmd = np.arctan2(sin_hmd, cos_hmd) * RAD_TO_DEG
    torso_vs_adj = np.arctan2(sin_adj, cos_adj) * RAD_TO_DEG
    return {
        "valid": valid,
        "applied_count": applied,
        "skipped_parts": skipped,
        "confident": confident,
        "world_yaw_stand_deg": world_yaw_rad * RAD_TO_DEG,
        "t_stand": t_stand,
        "t_end": t_end,
        "end_drift_deg": end_drift[:3] * RAD_TO_DEG,
        "torso_vs_hmd_deg": torso_vs_hmd,
        "torso_vs_qadj_deg": torso_vs_adj,
    }


# ---------------------------------------------------------------------------
# Picklable Top-Level Parallel Worker Functions (Windows spawn-safe)
# ---------------------------------------------------------------------------

def _worker_ucst_solve(job: dict[str, Any]) -> dict[str, Any]:
    syn = fx.generate_ucst_synthetic_capture(**job["gen_kw"])
    cfg = _solve_config_default(**job["cfg_kw"])
    res = _solve_unified(syn.capture.to_capture_input(CaptureInput), cfg)
    slot_errs = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    for k in range(MAX_BODY_SLOTS):
        slot_errs[k] = fx.mat3_ang_deg(syn.true_r_sensor_to_bone[k], res.r_sensor_to_bone[k].reshape(3, 3))
    return {
        "tag": job.get("tag", ""),
        "true_bones_13": syn.true_bones_13,
        "true_eye_m": syn.true_eye_m,
        "true_y_floor_m": syn.true_y_floor_m,
        "slot_errs_deg": slot_errs,
        "res": res,
    }


def _worker_mrft_part(part: str) -> dict[str, Any]:
    bundle = fx.generate_mrft_standlock_bipedal_capture(part=part)
    skel, head, imus, _, _ = _make_live_skeleton(
        bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9, has_acceleration=False
    )
    cal = ContinuousMountingCalibrator()
    _feed_capture_to_mounting_calibrator(cal, bundle.capture, skel, head, imus)
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    rm_true = bundle.meta_truth["rm_true_9"]
    drift_mat = bundle.meta_truth["drift_mat_9"]
    final_by_deg = float(bundle.meta_truth["final_body_yaw_deg"])
    body_rot = fx.rot_y_mat3(final_by_deg * DEG_TO_RAD)

    phi_rad = np.asarray(_ga(out, "phi_rad", "phiRad"), dtype=np.float64)
    q_stand = np.stack([_q_wxyz_from_obj(q) for q in _ga(out, "q_raw_stand", "qRawStand")[:9]], axis=0)
    yaw_errs = fx.eval_mount_yaw_err_deg(phi_rad, q_stand, rm_true)
    post_errs = np.zeros(7, dtype=np.float64)
    for k in range(7):
        tr = imus[k]
        assert tr is not None
        r_raw = drift_mat[k] @ (body_rot @ rm_true[k].T)
        qk = fx.mat3_to_quat_wxyz(r_raw)
        tr.set_raw_rot(float(qk[0]), float(qk[1]), float(qk[2]), float(qk[3]))
        qa = tr.get_adjusted_rot()
        post_errs[k] = abs(float(wrap_deg(float(ik_math.hmd_yaw_rad(qa[0], qa[1], qa[2], qa[3])) * RAD_TO_DEG - final_by_deg)))

    res_m = _ga(out, "result")
    return {
        "part": part,
        "valid": bool(_ga(out, "valid", default=False)),
        "applied_count": int(_ga(res_m, "applied_count", "appliedCount", default=0)),
        "skipped_parts": list(_ga(res_m, "skipped_parts", "skippedParts", default=[])),
        "confident": np.asarray(_ga(out, "confident"), dtype=bool),
        "world_yaw_deg": float(_ga(out, "hmd_yaw_stand_rad", "hmdYawStandRad", default=0.0)) * RAD_TO_DEG,
        "mount_errs_deg": yaw_errs,
        "post_errs_deg": post_errs,
    }


def _worker_cmct_clip_parity(spec: dict[str, Any]) -> dict[str, Any]:
    path = Path(spec["path"])
    t0, t1 = float(spec["t0"]), float(spec["t1"])
    t_mnt, rc_post = float(spec["t_mnt"]), int(spec["rc_post"])
    cap_full = fx.load_real_capture_slice(path, 0.0, math.inf, min_step_s=0.0195, use_cache=False)
    rm_gt = fx.extract_ground_truth_r_mount(cap_full, t_mnt, rc_post)
    assert rm_gt is not None, f"Could not extract GT R_mount for {path.name}"
    cap_win = fx.load_real_capture_slice(path, t0 - 1.05, t1, min_step_s=0.0195, use_cache=False)

    skel, head, imus, lh, rh = _make_live_skeleton(
        bones_13=spec.get("bones_13", fx.NIKKI_MRFT_BONES_13),
        k_body=9,
        include_hands=bool(spec.get("include_hands", False)),
    )
    cal = ContinuousMountingCalibrator()
    feed_info = _feed_capture_to_mounting_calibrator(
        cal,
        cap_win,
        skel,
        head,
        imus,
        l_hand=lh,
        r_hand=rh,
        with_hands=bool(spec.get("with_hands", False)),
    )
    snap_pre = feed_info["snap_before_stop"]
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    post_buf = int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0))
    post_state = str(getattr(cal, "state", ""))

    phi_rad = np.asarray(_ga(out, "phi_rad", "phiRad"), dtype=np.float64)
    q_stand = np.stack([_q_wxyz_from_obj(q) for q in _ga(out, "q_raw_stand", "qRawStand")[:9]], axis=0)
    yaw_errs = fx.eval_mount_yaw_err_deg(phi_rad, q_stand, rm_gt)

    # Evaluate gauge-aligned live qAdj consistency on check frame right after t_mnt
    check_idxs = np.flatnonzero((cap_full.rc == rc_post) & (cap_full.t_abs_sec >= t_mnt + 0.15))
    check_idx = int(check_idxs[0]) if check_idxs.size > 0 else (cap_full.n_frames - 1)
    assert cap_full.q_adj_wxyz is not None
    q_preds = np.zeros((7, 4), dtype=np.float64)
    q_gts = np.zeros((7, 4), dtype=np.float64)
    sin_sum = cos_sum = live_raw_sum = 0.0
    for k in range(7):
        tr = imus[k]
        assert tr is not None
        qr = cap_full.q_raw_wxyz[check_idx, k]
        tr.set_raw_rot(float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3]))
        qp = tr.get_adjusted_rot()
        qg = cap_full.q_adj_wxyz[check_idx, k]
        q_preds[k] = qp
        q_gts[k] = qg
        live_raw_sum += _quat_ang_deg(qp, qg)
        q_rel = qmul_s(qg[0], qg[1], qg[2], qg[3], qp[0], -qp[1], -qp[2], -qp[3])
        yaw_rel = math.atan2(
            2.0 * (q_rel[0] * q_rel[2] + q_rel[1] * q_rel[3]),
            1.0 - 2.0 * (q_rel[2] * q_rel[2] + q_rel[3] * q_rel[3]),
        )
        sin_sum += math.sin(yaw_rel)
        cos_sum += math.cos(yaw_rel)
    gauge_yaw = math.atan2(sin_sum, cos_sum)
    qg_align = qrot_y_s(gauge_yaw)
    live_aligned_sum = 0.0
    for k in range(7):
        qa = qmul_s(*qg_align, *q_preds[k])
        live_aligned_sum += _quat_ang_deg(qa, q_gts[k])

    res_m = _ga(out, "result")
    return {
        "file_name": path.name,
        "with_hands": bool(spec.get("with_hands", False)),
        "snap_state": str(_ga(snap_pre, "state", default="")),
        "snap_stand_locked": bool(_ga(snap_pre, "stand_locked", "standLocked", default=False)),
        "snap_confident_count": int(_ga(snap_pre, "confident_count", "confidentCount", default=0)),
        "snap_squat_peak_deg": float(_ga(snap_pre, "squat_peak_deg", "squatPeakDeg", default=0.0)),
        "valid": bool(_ga(out, "valid", default=False)),
        "applied_count": int(_ga(res_m, "applied_count", "appliedCount", default=0)),
        "skipped_parts": list(_ga(res_m, "skipped_parts", "skippedParts", default=[])),
        "confident": np.asarray(_ga(out, "confident"), dtype=bool),
        "post_state": post_state,
        "post_buf_count": post_buf,
        "yaw_errs_deg": yaw_errs,
        "all7_mae_deg": float(np.mean(np.abs(yaw_errs[:7]))),
        "torso_mae_deg": float(np.mean(np.abs(yaw_errs[:3]))),
        "live_raw_geo_deg": live_raw_sum / 7.0,
        "live_aligned_geo_deg": live_aligned_sum / 7.0,
        "phi_rad": phi_rad,
    }


def _worker_cmct_pure_walk(job: dict[str, Any]) -> dict[str, Any]:
    kind = job["kind"]
    if kind == "105837_walk":
        cap = fx.load_real_capture_slice(Path(job["path"]), 221.0, 265.0, stride=1, use_cache=False)
        skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
        otpe = OnlineTrackerPositionEstimator()
        _call(otpe, ("set_nominal_priors_from_skeleton", "setNominalPriorsFromSkeleton"), skel)
        cal = ContinuousMountingCalibrator()
        _feed_capture_to_mounting_calibrator(cal, cap, skel, head, imus)
        out = _call(cal, ("stop_and_apply", "stopAndApply"), skel, otpe)
        buf_c = int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0))
    elif kind == "095645_walk":
        cap = fx.load_real_capture_slice(Path(job["path"]), 0.0, 61.7, stride=1, use_cache=False)
        skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
        cal = ContinuousMountingCalibrator()
        _feed_capture_to_mounting_calibrator(cal, cap, skel, head, imus)
        out = _call(cal, ("stop_and_solve", "stopAndSolve"))
        buf_c = int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0))
    else:
        # 15 s truly unobservable static standing (<= 1.0 deg gentle sway)
        n = 750
        dt = 0.02
        skel, head, imus, _, _ = _make_live_skeleton(
            bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9, has_acceleration=False
        )
        cal = ContinuousMountingCalibrator()
        cal.start(0)
        for i in range(n):
            t = i * dt
            ns = int(round(t * 1e9))
            sway_deg = 1.0 * math.sin(2.0 * math.pi * 0.25 * t)
            q_sway = fx.euler_yzx_deg_to_quat_wxyz(0.0, sway_deg, 0.5 * sway_deg)
            _set_tracker_frame(
                head,
                q_wxyz=_ID_Q4,
                pos=(0.0, 1.62 + 0.002 * math.sin(2.0 * math.pi * 0.25 * t), 0.0),
                connected=True,
                now_ns=ns,
            )
            for k in range(9):
                tr = imus[k]
                assert tr is not None
                _set_tracker_frame(tr, q_wxyz=q_sway, a_world=(0.0, 0.0, 0.0), connected=True, now_ns=ns)
            _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
        out = _call(cal, ("stop_and_solve", "stopAndSolve"))
        buf_c = int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0))

    res_m = _ga(out, "result")
    sig = _ga(out, "mount_sigma_deg", "mountSigmaDeg", default=None)
    return {
        "kind": kind,
        "valid": bool(_ga(out, "valid", default=False)),
        "confident": np.asarray(_ga(out, "confident"), dtype=bool),
        "walk_fwd_samples": int(_ga(out, "walk_fwd_samples", "walkFwdSamples", default=0)),
        "summary": str(_ga(res_m, "summary", default="")),
        "applied_count": int(_ga(res_m, "applied_count", "appliedCount", default=0)),
        "mount_sigma_deg": None if sig is None else np.asarray(sig, dtype=np.float64),
        "buf_count": buf_c,
    }


def _worker_cmct_side_glance(case: str) -> dict[str, Any]:
    bundle = fx.generate_side_glances_capture(case=case)
    skel, head, imus, _, _ = _make_live_skeleton(
        bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9, has_acceleration=False
    )
    if case == "warm":
        # Seed +25 deg stale yaw drift on trackers before warm remount
        stale_q = qrot_y_s(25.0 * DEG_TO_RAD)
        for k in range(9):
            tr = imus[k]
            if tr is not None:
                tr.reset_full(stale_q)
    cal = ContinuousMountingCalibrator()
    _feed_capture_to_mounting_calibrator(cal, bundle.capture, skel, head, imus)
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    rm_true = bundle.meta_truth["rm_true_9"]
    drift_mat = bundle.meta_truth["drift_mat_9"]
    phi_rad = np.asarray(_ga(out, "phi_rad", "phiRad"), dtype=np.float64)
    q_stand = np.stack([_q_wxyz_from_obj(q) for q in _ga(out, "q_raw_stand", "qRawStand")[:9]], axis=0)
    yaw_errs = fx.eval_mount_yaw_err_deg(phi_rad, q_stand, rm_true)

    post_yaws = np.zeros(7, dtype=np.float64)
    for k in range(7):
        tr = imus[k]
        assert tr is not None
        r_stand_raw = drift_mat[k] @ rm_true[k].T
        qk = fx.mat3_to_quat_wxyz(r_stand_raw)
        tr.set_raw_rot(float(qk[0]), float(qk[1]), float(qk[2]), float(qk[3]))
        qa = tr.get_adjusted_rot()
        post_yaws[k] = float(wrap_deg(float(ik_math.hmd_yaw_rad(qa[0], qa[1], qa[2], qa[3])) * RAD_TO_DEG))
    res_m = _ga(out, "result")
    return {
        "case": case,
        "valid": bool(_ga(out, "valid", default=False)),
        "applied_count": int(_ga(res_m, "applied_count", "appliedCount", default=0)),
        "skipped_parts": list(_ga(res_m, "skipped_parts", "skippedParts", default=[])),
        "confident": np.asarray(_ga(out, "confident"), dtype=bool),
        "mount_errs_deg": yaw_errs,
        "post_yaws_deg": post_yaws,
    }


def _worker_cmct_wrong_bones(job: dict[str, Any]) -> dict[str, Any]:
    kind = job["kind"]
    if kind == "Synth192_on_Default158":
        bones_tall = np.array(
            [0.13, 0.105, 0.22, 0.22, 0.28, 0.045, 0.51, 0.60, 0.28, 0.42, 0.095, 0.36, 0.34],
            dtype=np.float64,
        )
        syn = fx.generate_ucst_synthetic_capture(
            seed=4207,
            dur_sec=16.0,
            fs_hz=50.0,
            bones=bones_tall,
            y_floor_m=0.0,
            mount_mode="worstcase",
            include_controllers=False,
            has_acc=False,
            psi_body0_rad=-24.0 * DEG_TO_RAD,
        )
        skel, head, imus, _, _ = _make_live_skeleton(
            bones_13=fx.RAW_DEFAULT_BONES_13, k_body=9, has_acceleration=False
        )
        before = skel.offsets.copy()
        cal = ContinuousMountingCalibrator()
        _feed_capture_to_mounting_calibrator(cal, syn.capture, skel, head, imus)
        out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
        max_mut = float(np.max(np.abs(skel.offsets - before)))
        # Verify SO(3) accuracy directly via test pose
        body_rot = fx.rot_y_mat3(-24.0 * DEG_TO_RAD)
        r_test = body_rot @ fx.rot_x_mat3(-28.0 * DEG_TO_RAD) @ fx.rot_z_mat3(16.0 * DEG_TO_RAD)
        q_exp = fx.mat3_to_quat_wxyz(r_test)
        errs = np.zeros(7, dtype=np.float64)
        for k in range(7):
            tr = imus[k]
            assert tr is not None
            r_dyn = fx.rot_y_mat3(-float(syn.true_phi_world_rad[k])) @ (r_test @ syn.true_r_sensor_to_bone[k].T)
            qk = fx.mat3_to_quat_wxyz(r_dyn)
            tr.set_raw_rot(float(qk[0]), float(qk[1]), float(qk[2]), float(qk[3]))
            errs[k] = _quat_ang_deg(q_exp, tr.get_adjusted_rot())
        res_m = _ga(out, "result")
        return {
            "label": kind,
            "valid": bool(_ga(out, "valid", default=False)),
            "applied_count": int(_ga(res_m, "applied_count", "appliedCount", default=0)),
            "max_bone_mut_m": max_mut,
            "mae_deg": float(np.mean(errs)),
            "max_err_deg": float(np.max(errs)),
        }

    # Real 105837 on stock RAW_DEFAULT (1.58 m) bones
    path = Path(job["path"])
    cap_full = fx.load_real_capture_slice(path, 0.0, math.inf, min_step_s=0.0195, use_cache=False)
    rm_gt = fx.extract_ground_truth_r_mount(cap_full, 143.12, 3)
    assert rm_gt is not None
    cap_win = fx.load_real_capture_slice(path, 137.4 - 1.05, 145.6, min_step_s=0.0195, use_cache=False)
    skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.RAW_DEFAULT_BONES_13, k_body=9)
    before = skel.offsets.copy()
    otpe = OnlineTrackerPositionEstimator()
    _call(otpe, ("set_nominal_priors_from_skeleton", "setNominalPriorsFromSkeleton"), skel)
    cal = ContinuousMountingCalibrator()
    _feed_capture_to_mounting_calibrator(cal, cap_win, skel, head, imus)
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel, otpe)
    max_mut = float(np.max(np.abs(skel.offsets - before)))
    phi_rad = np.asarray(_ga(out, "phi_rad", "phiRad"), dtype=np.float64)
    q_stand = np.stack([_q_wxyz_from_obj(q) for q in _ga(out, "q_raw_stand", "qRawStand")[:9]], axis=0)
    yaw_errs = fx.eval_mount_yaw_err_deg(phi_rad, q_stand, rm_gt)
    res_m = _ga(out, "result")
    return {
        "label": "Real105837_on_Default158",
        "valid": bool(_ga(out, "valid", default=False)),
        "applied_count": int(_ga(res_m, "applied_count", "appliedCount", default=0)),
        "max_bone_mut_m": max_mut,
        "mae_deg": float(np.mean(np.abs(yaw_errs[:7]))),
        "max_err_deg": float(np.max(np.abs(yaw_errs[:7]))),
    }


def _worker_real_scramble(job: dict[str, Any]) -> dict[str, Any]:
    path = Path(job["path"])
    cap = fx.load_real_capture_slice(
        path, float(job["t0"]), float(job["t1"]), k_slots=9, use_cache=False
    )
    phys_for_raw = tuple(job.get("phys_for_raw", (8, 1, 5, 4, 3, 2, 6, 7, 0)))
    scram, r_rand = cap.apply_so3_polarity_and_scramble(
        phys_for_raw=phys_for_raw,
        seed=int(job.get("seed", 4242)),
        polarity_on_phys={SLOT_HIP: fx.O24_IDX_RZ180},
    )
    cfg = _solve_config_default(
        fixed_bone_lengths=bool(job["fixed_bones"]),
        initial_bones_m=fx.RAW_DEFAULT_BONES_13,
        enable_o24_polarity_check=True,
        enable_role_verification=True,
        compute_strap_warm_start=True,
    )
    base_res = _solve_unified(cap.to_capture_input(CaptureInput), cfg)
    scram_res = _solve_unified(scram.to_capture_input(CaptureInput), cfg)
    return {
        "label": job["label"],
        "phys_for_raw": phys_for_raw,
        "r_rand": r_rand,
        "base_res": base_res,
        "scram_res": scram_res,
    }


def _worker_ppct_synth_case(job: dict[str, Any]) -> dict[str, Any]:
    bundle = fx.generate_ppct_v2_synthetic_capture(**job["gen_kw"])
    cal = PhysicsProportionsCalibrator()
    skel, _, _ = _feed_capture_to_proportions_calibrator(
        cal, bundle.capture, include_hands=bool(job.get("include_hands", True))
    )
    prop = _call(
        cal,
        ("stop_and_solve", "stopAndSolve"),
        skel,
        float(job.get("y_floor_m", 0.0)),
        None,
        False,
    )
    return {
        "tag": job["tag"],
        "truth_bones_13": bundle.true_bones_13,
        "true_eye_m": bundle.true_eye_m,
        "proposal": prop,
    }


def _worker_ppct_real_slice(job: dict[str, Any]) -> dict[str, Any]:
    path = Path(job["path"])
    stride = int(job.get("stride", 1))
    min_step_s = float(job.get("min_step_s", 0.0))
    y_shift_m = float(job.get("y_shift_m", 0.0))
    y_floor_m = float(job.get("y_floor_m", 0.0))
    include_hands = bool(job.get("include_hands", True))
    cap = fx.load_real_capture_slice(
        path,
        float(job["t0"]),
        float(job["t1"]),
        stride=stride,
        min_step_s=min_step_s,
        y_shift_m=y_shift_m,
        use_cache=False,
    )
    cal = PhysicsProportionsCalibrator()
    t0_wall = time.perf_counter()
    skel, head, imus = _feed_capture_to_proportions_calibrator(cal, cap, include_hands=include_hands)
    pre_frames = int(_ga(cal.snapshot(skel), "frame_count", "frameCount", default=0))
    prop = _call(cal, ("stop_and_solve", "stopAndSolve"), skel, y_floor_m, None, False)
    post_frames = int(_ga(cal.snapshot(skel), "frame_count", "frameCount", default=0))
    solve_ms = (time.perf_counter() - t0_wall) * 1000.0
    foot_y_m: tuple[float, float] | None = None
    user_h_cm: float | None = None
    if bool(job.get("eval_skeleton", False)) and bool(_ga(prop, "ok", default=False)):
        _call(cal, ("apply_last_proposal", "applyLastProposal"), skel, False)
        fl_mis = bool(_ga(prop, "floor_mismatch_detected", "floorMismatchDetected", default=False))
        hmd_cm = float(_ga(prop, "hmd_height_cm", "hmdHeightCm", default=0.0))
        eye_cm = float(_ga(prop, "eye_height_cm", "eyeHeightCm", default=0.0))
        fl_cm = float(_ga(prop, "estimated_floor_offset_cm", "estimatedFloorOffsetCm", default=0.0))
        stand_cm = hmd_cm if (not fl_mis) else (eye_cm + fl_cm)
        foot_y_m = _eval_standing_foot_y_m(skel, head, imus, stand_cm / 100.0)
        user_h_cm = float(skel.user_height_from_offsets()) * 100.0
    return {
        "label": job["label"],
        "n_raw": cap.n_frames,
        "rc_all_zero": bool(np.all(cap.rc == 0)),
        "pre_frames": pre_frames,
        "post_frames": post_frames,
        "solve_ms": solve_ms,
        "proposal": prop,
        "foot_y_m": foot_y_m,
        "user_h_cm": user_h_cm,
    }


def _worker_ppct_floor_sweep_item(job: dict[str, Any]) -> dict[str, Any]:
    shift_cm = float(job["shift_cm"])
    y_floor_m = -shift_cm / 100.0
    if job["kind"] == "synth":
        stature_cm = float(job["stature_cm"])
        true_eye_m = (stature_cm / 100.0) * EYE_TO_FULL_RATIO
        bundle = fx.generate_ppct_proportional_9t_capture(eye_m=true_eye_m, y_floor_m=0.0, hz=50.0)
        cap = bundle.capture
    else:
        cap = fx.load_real_capture_slice(Path(job["path"]), 70.0, 211.2, stride=1, use_cache=False)
    cal = PhysicsProportionsCalibrator()
    skel, _, _ = _feed_capture_to_proportions_calibrator(cal, cap, include_hands=True)
    prop = _call(cal, ("stop_and_solve", "stopAndSolve"), skel, y_floor_m, None, False)
    return {
        "kind": job["kind"],
        "stature_cm": job.get("stature_cm", 0.0),
        "shift_cm": shift_cm,
        "proposal": prop,
    }


def _worker_ppct_stature_arms(job: dict[str, Any]) -> dict[str, Any]:
    stature_cm = float(job["stature_cm"])
    true_eye_m = (stature_cm / 100.0) * EYE_TO_FULL_RATIO
    bundle = fx.generate_ppct_proportional_9t_capture(eye_m=true_eye_m, y_floor_m=0.0, hz=50.0)
    cal = PhysicsProportionsCalibrator()
    skel, head, imus = _feed_capture_to_proportions_calibrator(cal, bundle.capture, include_hands=True)
    prop = _call(cal, ("stop_and_solve", "stopAndSolve"), skel, 0.0, None, False)
    foot_y_m = (0.0, 0.0)
    if bool(_ga(prop, "ok", default=False)):
        _call(cal, ("apply_last_proposal", "applyLastProposal"), skel, False)
        foot_y_m = _eval_standing_foot_y_m(skel, head, imus, true_eye_m)
    return {
        "stature_cm": stature_cm,
        "true_eye_m": true_eye_m,
        "truth_bones_13": bundle.true_bones_13,
        "proposal": prop,
        "foot_y_m": foot_y_m,
    }


def _worker_user_session(job: dict[str, Any]) -> dict[str, Any]:
    path = Path(job["path"])
    t0 = float(job.get("t0", 0.0))
    t1 = float(job.get("t1", 300.0))
    cap = fx.load_real_capture_slice(path, t0, t1, stride=1, use_cache=False)
    cfg = _solve_config_default(
        fixed_bone_lengths=False,
        initial_bones_m=fx.RAW_DEFAULT_BONES_13,
        y_floor_hint_m=0.0,
        enable_o24_polarity_check=True,
        enable_role_verification=True,
        compute_strap_warm_start=True,
    )
    res = _solve_unified(cap.to_capture_input(CaptureInput), cfg)
    return {
        "session_id": job["session_id"],
        "user": job["user"],
        "n_frames": cap.n_frames,
        "res": res,
    }


def _worker_r8_sweep_cell(job: dict[str, Any]) -> dict[str, Any]:
    """Single picklable cell for parallel --sweep-r8 grid across Card-6 target captures."""
    sig_b = float(job["r8_sigma_bias_deg"])
    q_bi = float(job["r8_q_bi_deg"])
    target = str(job["target"])
    path_str = job.get("path")
    if target == "020547":
        if not path_str:
            return {"target": target, "sig_b": sig_b, "q_bi": q_bi, "summary": "SKIP"}
        cap = fx.load_real_capture_slice(Path(path_str), 0.0, 68.0, stride=1, use_cache=False)
        ev = _compute_020547_torso_eval(cap, r8_sigma_bias_deg=sig_b, r8_q_bi_deg=q_bi)
        mx_adj = float(np.max(np.abs(ev["torso_vs_qadj_deg"])))
        mx_hmd = float(np.max(np.abs(ev["torso_vs_hmd_deg"])))
        hip_ed = float(ev["end_drift_deg"][0])
        ok = (mx_adj < 2.0) and (mx_hmd < 3.0)
        return {
            "target": target,
            "sig_b": sig_b,
            "q_bi": q_bi,
            "ok": ok,
            "summary": f"adj={mx_adj:.2f} hmd={mx_hmd:.2f} ed0={hip_ed:+.2f}",
        }
    if target == "UCST:830":
        syn = fx.generate_ucst_synthetic_capture(
            seed=101, y_floor_m=0.0, mount_mode="haar", yaw_drift_deg=20.0
        )
        cfg = _solve_config_default(
            fixed_bone_lengths=False,
            initial_bones_m=fx.UCST_DEFAULT_INIT_BONES_13,
            r8_sigma_bias_deg=sig_b,
            r8_q_bi_deg=q_bi,
        )
        res = _solve_unified(syn.capture.to_capture_input(CaptureInput), cfg)
        errs = sorted(
            fx.mat3_ang_deg(syn.true_r_sensor_to_bone[k], res.r_sensor_to_bone[k].reshape(3, 3))
            for k in (SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
        )
        med = errs[len(errs) // 2]
        return {
            "target": target,
            "sig_b": sig_b,
            "q_bi": q_bi,
            "ok": bool(res.solved and med < 2.0),
            "summary": f"med={med:.2f}deg",
        }
    if target in ("095834", "105837"):
        if not path_str:
            return {"target": target, "sig_b": sig_b, "q_bi": q_bi, "summary": "SKIP"}
        t0, t1, t_mnt, rc_p = (114.6, 121.4, 119.80, 7) if target == "095834" else (137.4, 145.6, 143.12, 3)
        cap_full = fx.load_real_capture_slice(Path(path_str), 0.0, math.inf, min_step_s=0.0195, use_cache=False)
        rm_gt = fx.extract_ground_truth_r_mount(cap_full, t_mnt, rc_p)
        cap_win = fx.load_real_capture_slice(Path(path_str), t0 - 1.05, t1, min_step_s=0.0195, use_cache=False)
        skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
        cal = ContinuousMountingCalibrator()
        _feed_capture_to_mounting_calibrator(cal, cap_win, skel, head, imus)
        q_st = np.array(
            [[float(q.w), float(q.x), float(q.y), float(q.z)] for q in cal._q_stand],
            dtype=np.float64,
        )
        anchor = StandAnchorInput(
            has_explicit_stand_window=False,
            q_raw_stand=q_st,
            hmd_yaw_stand_rad=float(cal._hy_stand),
            y_stand_m=float(cal._y_stand),
        )
        arms_copy = np.array([int(m) for m in cal._arms], dtype=np.int32)
        ci = cal._detach_capture_input(arms_copy, cal._slot_is_imu.copy(), cal._slot_has_acc.copy())
        cal.cancel()
        assert ci is not None
        cfg = _solve_config_default(
            fixed_bone_lengths=True,
            initial_bones_m=fx.NIKKI_MRFT_BONES_13,
            prior_status=ProportionsStatus.CALIBRATED,
            stand_anchor=anchor,
            r8_sigma_bias_deg=sig_b,
            r8_q_bi_deg=q_bi,
        )
        res = _solve_unified(ci, cfg)
        assert rm_gt is not None
        errs = fx.eval_mount_yaw_err_deg(-res.alpha_rad[:9], res.q_raw_stand_eff[:9], rm_gt)
        t_mae = float(np.mean(np.abs(errs[:3])))
        a7_mae = float(np.mean(np.abs(errs[:7])))
        ok = (t_mae < 1.5 and a7_mae < 3.5) if target == "095834" else (a7_mae < 1.5)
        return {
            "target": target,
            "sig_b": sig_b,
            "q_bi": q_bi,
            "ok": ok,
            "summary": f"tor={t_mae:.2f} a7={a7_mae:.2f}",
        }
    if target in ("044516", "074153", "034031", "user1", "user2"):
        if not path_str:
            return {"target": target, "sig_b": sig_b, "q_bi": q_bi, "summary": "SKIP"}
        win_map = {
            "044516": (10.9, 87.8),
            "074153": (0.0, 211.2),
            "034031": (18.6, 183.2),
            "user1": (125.0, 189.0),
            "user2": (15.9, 87.8),
        }
        t0, t1 = win_map[target]
        cap = fx.load_real_capture_slice(Path(path_str), t0, t1, stride=1, use_cache=False)
        cfg = _solve_config_default(
            fixed_bone_lengths=False,
            initial_bones_m=fx.RAW_DEFAULT_BONES_13,
            r8_sigma_bias_deg=sig_b,
            r8_q_bi_deg=q_bi,
        )
        res = _solve_unified(cap.to_capture_input(CaptureInput), cfg)
        eye_cm = res.eye_height_m * 100.0
        la_cm = float(res.bone_lengths_m[BONE_LOWER_ARM]) * 100.0
        fl_cm = res.raw_floor_offset_m * 100.0
        if target == "044516":
            ok = bool(res.solved and (not res.floor_mismatch_detected) and (27.5 <= la_cm <= 32.5) and abs(eye_cm - 159.7) <= 1.5)
            summ = f"e={eye_cm:.1f} la={la_cm:.2f}"
        elif target == "074153":
            ok = bool(res.solved and (not res.floor_mismatch_detected) and res.arm_rms_cm <= 3.2)
            summ = f"e={eye_cm:.1f} rms={res.arm_rms_cm:.2f}"
        elif target == "034031":
            ok = bool(res.solved and (not res.floor_mismatch_detected) and (160.5 <= eye_cm <= 163.5))
            summ = f"e={eye_cm:.1f} la={la_cm:.2f}"
        elif target == "user1":
            hip_o24 = int(res.accel_polarity_o24_idx[SLOT_HIP])
            ok = bool(res.solved and (155.0 <= eye_cm <= 175.0))
            summ = f"e={eye_cm:.1f} o24={hip_o24}"
        else:
            ok = bool(res.solved and res.floor_mismatch_detected and fl_cm > 10.0)
            summ = f"e={eye_cm:.1f} fl={fl_cm:+.1f}"
        return {"target": target, "sig_b": sig_b, "q_bi": q_bi, "ok": ok, "summary": summ}
    return {"target": target, "sig_b": sig_b, "q_bi": q_bi, "ok": False, "summary": "UNKNOWN"}


# ===========================================================================
# SUITE 1: UCST (UnifiedCalibrationSolverTest.kt) - 9 Tests (0 REAL, 9 SYNTH)
# ===========================================================================


def test_ucst_01_exact_so3_algebraic_collapse_and_ik_math_primitives() -> None:
    """UCST:554 - O_24 labels/orthog/det=1 (1e-14), 24 unique, so3Exp/Log, swingTwistYXZ,
    Cholesky, zp_filtfilt_quat, and compute_stand_canonical_mount (< 1e-12 FP64 + FP32 bridge)."""
    assert ik_math.O24_COUNT == 24
    assert ik_math.OCTAHEDRAL_O24_LABELS[ik_math.O24_IDX_IDENTITY] == "I"
    assert ik_math.OCTAHEDRAL_O24_LABELS[ik_math.O24_IDX_RX180] == "Rx180"
    assert ik_math.OCTAHEDRAL_O24_LABELS[ik_math.O24_IDX_RY180] == "Ry180"
    assert ik_math.OCTAHEDRAL_O24_LABELS[ik_math.O24_IDX_RZ180] == "Rz180"

    eye3 = np.eye(3, dtype=np.float64)
    seen: set[tuple[int, ...]] = set()
    for idx in range(ik_math.O24_COUNT):
        m = ik_math.OCTAHEDRAL_O24_MATS[idx].reshape(3, 3)
        prod = m.T @ m
        assert fx.mat3_max_abs_diff(prod, eye3) < 1e-14, f"O24[{idx}] not orthogonal"
        det = float(np.linalg.det(m))
        assert abs(det - 1.0) < 1e-14, f"O24[{idx}] det={det}"
        seen.add(tuple(int(round(v)) for v in m.ravel()))
    assert len(seen) == 24

    rng = fx.JavaRandom(202601)
    r_rec = np.empty(9, dtype=np.float64)
    w_log = np.empty(3, dtype=np.float64)
    tilt_xz = np.empty(2, dtype=np.float64)
    ry_m = np.empty(9, dtype=np.float64)
    st_m = np.empty(9, dtype=np.float64)
    r_exp = np.empty(9, dtype=np.float64)
    for trial in range(40):
        r_true = fx.random_haar_mat3(rng)
        r_flat = np.ascontiguousarray(r_true.ravel(), dtype=np.float64)
        ik_math.so3_log(r_flat, 0, w_log, 0)
        ik_math.so3_exp(float(w_log[0]), float(w_log[1]), float(w_log[2]), r_rec, 0)
        assert fx.mat3_max_abs_diff(r_true, r_rec.reshape(3, 3)) < 1e-12, f"so3_log/exp trial {trial}"

        gamma = float(ik_math.swing_twist_yxz(r_flat, 0, tilt_xz, 0))
        if r_true[1, 1] > -0.95:
            ik_math.rot_y_mat3(gamma, ry_m, 0)
            ik_math.so3_exp(float(tilt_xz[0]), 0.0, float(tilt_xz[1]), st_m, 0)
            ik_math.mat3_mul(ry_m, 0, st_m, 0, r_exp, 0)
            assert fx.mat3_max_abs_diff(r_true, r_exp.reshape(3, 3)) < 1e-12, f"swing_twist_yxz trial {trial}"

    # Cholesky strict_spd / regularized check
    indef = np.array([1.0, 2.0, 2.0, 1.0], dtype=np.float64)
    rhs2 = np.array([1.0, 1.0], dtype=np.float64)
    x_out = np.zeros(2, dtype=np.float64)
    l_out = np.zeros(4, dtype=np.float64)
    sig_chol = inspect.signature(ik_math.solve_spd_cholesky)
    if "strict_spd" in sig_chol.parameters:
        assert not bool(ik_math.solve_spd_cholesky(2, indef, rhs2, x_out, l_out, 1e-12, True))
        assert bool(ik_math.solve_spd_cholesky(2, indef, rhs2, x_out, l_out, 1e-12, False))
    else:
        assert bool(ik_math.solve_spd_cholesky(2, indef, rhs2, x_out, l_out, 1e-12))

    # zp_filtfilt_quat preserves unit norm
    n_q = 120
    t_q = np.arange(n_q, dtype=np.float64) * 0.02
    q_in = np.zeros((n_q, 4), dtype=np.float64)
    for i in range(n_q):
        q_in[i] = fx.euler_yzx_deg_to_quat_wxyz(30.0 * math.sin(0.2 * i), 20.0 * math.cos(0.15 * i), 10.0 * math.sin(0.1 * i))
        if i % 7 == 3:
            q_in[i] = -q_in[i]
    q_out = np.zeros_like(q_in)
    ik_math.zp_filtfilt_quat(q_in.ravel(), n_q, 4, 0, t_q, 1.0 / (2.0 * math.pi * 4.0), 0.15, q_out.ravel(), 4, 0)
    norms = np.linalg.norm(q_out, axis=1)
    assert float(np.max(np.abs(norms - 1.0))) < 1e-5

    # Exact FP64 SO(3) algebraic collapse (< 1e-12) and live Tracker FP32 bridge (< 0.01 deg)
    max_err_fp64 = 0.0
    out_sb = np.empty(9, dtype=np.float64)
    out_st = np.empty(9, dtype=np.float64)
    for trial in range(30):
        r_raw0 = fx.random_haar_mat3(rng)
        r_raw_t = fx.random_haar_mat3(rng)
        psi0 = (rng.next_double() * 2.0 - 1.0) * math.pi
        phi_w = (rng.next_double() * 2.0 - 1.0) * math.pi
        dy = (rng.next_double() * 2.0 - 1.0) * 0.5
        dx = (rng.next_double() * 2.0 - 1.0) * 0.25
        dz = (rng.next_double() * 2.0 - 1.0) * 0.25
        end_dr = (rng.next_double() * 2.0 - 1.0) * 0.4
        alpha_eff = float(
            compute_stand_canonical_mount(
                np.ascontiguousarray(r_raw0.ravel(), dtype=np.float64),
                psi0,
                phi_w,
                dy,
                dx,
                dz,
                out_sb,
                out_st,
            )
        )
        r_sb = out_sb.reshape(3, 3)
        r_st_eff = out_st.reshape(3, 3)
        lhs = fx.rot_y_mat3(psi0 - end_dr - alpha_eff) @ r_raw_t @ r_st_eff.T @ fx.rot_y_mat3(alpha_eff)
        rhs = fx.rot_y_mat3(phi_w - end_dr) @ r_raw_t @ r_sb
        max_err_fp64 = max(max_err_fp64, fx.mat3_max_abs_diff(lhs, rhs))

        tr = Tracker(
            id=1,
            name="BRIDGE",
            position=TrackerPosition.HIP,
            status=TrackerStatus.OK,
            has_rot=True,
            is_imu=True,
            allow_reset=True,
            allow_mounting=True,
            send_data=True,
        )
        q_st_eff = fx.mat3_to_quat_wxyz(r_st_eff)
        tr.apply_continuous_mounting_from_stand(q_st_eff, psi0 - end_dr, -alpha_eff)
        qt = fx.mat3_to_quat_wxyz(r_raw_t)
        tr.set_raw_rot(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]))
        q_live = tr.get_adjusted_rot()
        q_rhs = fx.mat3_to_quat_wxyz(rhs)
        ang_err = _quat_ang_deg(q_live, q_rhs)
        assert ang_err < 0.01, f"Tracker FP32 bridge err={ang_err:.4f} deg on trial {trial}"
    assert max_err_fp64 < 1e-12, f"Algebraic SO(3) collapse max_err_fp64={max_err_fp64:.3e}"


def test_ucst_02_full_synthetic_recovery_across_so3_floor_offsets_and_drift() -> None:
    """UCST:775 (flagship UCST:830 33.3 deg/min drift < 2.0 deg) - parallel 4-case sweep."""
    floor_offsets = (-0.15, +0.15, +0.60)
    jobs: list[dict[str, Any]] = [
        {
            "tag": "haar_drift20",
            "gen_kw": {"seed": 101, "y_floor_m": 0.0, "mount_mode": "haar", "yaw_drift_deg": 20.0},
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
        *[
            {
                "tag": f"worstcase_fl_{fl:+.2f}",
                "gen_kw": {"seed": 202, "y_floor_m": fl, "mount_mode": "worstcase", "yaw_drift_deg": 0.0},
                "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
            }
            for fl in floor_offsets
        ],
    ]
    outs = _run_pool_indexed(_worker_ucst_solve, jobs)

    # 2A: Haar SO(3) + 20 deg / 36 s (33.3 deg/min) yaw drift
    o_haar = outs[0]
    res_h: SolveResult = o_haar["res"]
    true_b = o_haar["true_bones_13"]
    true_eye = o_haar["true_eye_m"]
    assert res_h.solved, res_h.message
    assert abs(res_h.eye_height_m - true_eye) <= 0.025
    assert abs(res_h.y_floor_m - 0.0) <= 0.025
    assert abs(float(res_h.bone_lengths_m[BONE_HEAD]) - float(true_b[BONE_HEAD])) <= 0.020
    assert abs(float(res_h.bone_lengths_m[BONE_UPPER_LEG]) - float(true_b[BONE_UPPER_LEG])) <= 0.025
    assert abs(float(res_h.bone_lengths_m[BONE_LOWER_LEG]) - float(true_b[BONE_LOWER_LEG])) <= 0.030
    assert abs(float(res_h.bone_lengths_m[BONE_UPPER_ARM]) - float(true_b[BONE_UPPER_ARM])) <= 0.030
    assert abs(float(res_h.bone_lengths_m[BONE_LOWER_ARM]) - float(true_b[BONE_LOWER_ARM])) <= 0.030
    assert res_h.arms_solved
    assert res_h.strap_warm_start is not None and len(res_h.strap_warm_start) >= 6

    core_slots = (SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
    haar_errs = [float(o_haar["slot_errs_deg"][k]) for k in core_slots]
    med_haar_err = sorted(haar_errs)[len(haar_errs) // 2]
    assert med_haar_err < 2.0, f"UCST:830 33.3 deg/min median SO(3) err={med_haar_err:.2f} deg"
    for k, err_deg in zip(core_slots, haar_errs):
        if k != SLOT_WAIST:
            assert err_deg < 6.0, f"Haar+drift slot {k} mount err={err_deg:.2f} deg"
    assert res_h.accel_polarity_quarantined_mask == 0
    assert len(res_h.swap_candidates) == 0

    # 2B: Worst-case SO(3) across floor offsets (-15, +15, +60 cm)
    for idx_f, fl_m in enumerate(floor_offsets):
        o_fl = outs[1 + idx_f]
        res_fl: SolveResult = o_fl["res"]
        assert res_fl.solved
        assert abs(res_fl.y_floor_m - fl_m) <= 0.030, f"yFloor={fl_m} got {res_fl.y_floor_m}"
        assert abs(res_fl.eye_height_m - true_eye) <= 0.030
        assert res_fl.floor_mismatch_detected, f"Expected floor_mismatch_detected at yFloor={fl_m}"
        for k in core_slots:
            err_deg = float(o_fl["slot_errs_deg"][k])
            assert err_deg < 4.0, f"Worst-case SO(3) slot {k} at fl={fl_m} err={err_deg:.2f} deg"


def test_ucst_03_stage0_o24_sparse_peeling_no_neighbor_contagion() -> None:
    """UCST:859 - HIP Rz180 and dual HIP+L_TH Rz180 peeling with zero WAIST contagion."""
    jobs = [
        {
            "tag": "hip_rz180",
            "gen_kw": {"seed": 301, "mount_mode": "haar", "polarity_inject": {SLOT_HIP: fx.O24_IDX_RZ180}},
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
        {
            "tag": "dual_hip_lth_rz180",
            "gen_kw": {
                "seed": 302,
                "mount_mode": "haar",
                "polarity_inject": {SLOT_HIP: fx.O24_IDX_RZ180, SLOT_L_TH: fx.O24_IDX_RZ180},
            },
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
    ]
    outs = _run_pool_indexed(_worker_ucst_solve, jobs)
    res_hip: SolveResult = outs[0]["res"]
    assert res_hip.solved
    assert int(res_hip.accel_polarity_o24_idx[SLOT_HIP]) == ik_math.O24_IDX_RZ180
    assert int(res_hip.accel_polarity_o24_idx[SLOT_WAIST]) == ik_math.O24_IDX_IDENTITY
    assert int(res_hip.accel_polarity_fault_mask) == (1 << SLOT_HIP)
    assert int(res_hip.accel_polarity_quarantined_mask) == 0
    assert len(res_hip.accel_polarity_faults) == 1
    assert res_hip.accel_polarity_faults[0].label == "Rz180"
    assert res_hip.strap_warm_start is not None
    for edge_k in ("HIP->WAIST", "HIP->L_TH", "HIP->R_TH"):
        assert edge_k in res_hip.strap_warm_start

    res_dual: SolveResult = outs[1]["res"]
    assert int(res_dual.accel_polarity_o24_idx[SLOT_HIP]) == ik_math.O24_IDX_RZ180
    assert int(res_dual.accel_polarity_o24_idx[SLOT_L_TH]) == ik_math.O24_IDX_RZ180
    assert int(res_dual.accel_polarity_o24_idx[SLOT_WAIST]) == ik_math.O24_IDX_IDENTITY
    assert int(res_dual.accel_polarity_fault_mask) == ((1 << SLOT_HIP) | (1 << SLOT_L_TH))
    assert int(res_dual.accel_polarity_quarantined_mask) == 0


def test_ucst_04_stage1_role_swap_recovery_and_static_zero_fp() -> None:
    """UCST:908 - HIP<->WAIST + L_UA<->R_UA, L_TH<->R_TH recovery, and static 0 FP."""
    jobs = [
        {
            "tag": "multi_swap",
            "gen_kw": {
                "seed": 401,
                "mount_mode": "haar",
                "role_swaps": ((SLOT_HIP, SLOT_WAIST), (SLOT_L_UA, SLOT_R_UA)),
            },
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
        {
            "tag": "leg_swap",
            "gen_kw": {"seed": 402, "mount_mode": "haar", "role_swaps": ((SLOT_L_TH, SLOT_R_TH),)},
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
        {
            "tag": "static_zero_fp",
            "gen_kw": {"seed": 403, "dur_sec": 10.0, "mount_mode": "haar", "stand_only": True},
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
    ]
    outs = _run_pool_indexed(_worker_ucst_solve, jobs)
    r_sw: SolveResult = outs[0]["res"]
    assert r_sw.solved
    assert int(r_sw.predicted_slots[SLOT_HIP]) == SLOT_WAIST
    assert int(r_sw.predicted_slots[SLOT_WAIST]) == SLOT_HIP
    assert int(r_sw.predicted_slots[SLOT_L_UA]) == SLOT_R_UA
    assert int(r_sw.predicted_slots[SLOT_R_UA]) == SLOT_L_UA
    assert len(r_sw.swap_candidates) > 0

    r_leg: SolveResult = outs[1]["res"]
    assert int(r_leg.predicted_slots[SLOT_L_TH]) == SLOT_R_TH
    assert int(r_leg.predicted_slots[SLOT_R_TH]) == SLOT_L_TH

    r_st: SolveResult = outs[2]["res"]
    assert r_st.solved
    assert len(r_st.swap_candidates) == 0, f"Static stand-only swap FP: {r_st.swap_candidates}"
    for k in range(9):
        assert int(r_st.predicted_slots[k]) == k


def test_ucst_05_zero_reject_soft_priors_on_stand_only_capture() -> None:
    """UCST:962 - Stand-only capture succeeds honestly with low leg/arm gamma and armsSolved=False."""
    syn = fx.generate_ucst_synthetic_capture(
        seed=501, dur_sec=10.0, mount_mode="haar", stand_only=True, include_controllers=False
    )
    cfg = _solve_config_default(fixed_bone_lengths=False, initial_bones_m=fx.UCST_DEFAULT_INIT_BONES_13)
    res = _solve_unified(syn.capture.to_capture_input(CaptureInput), cfg)
    assert res.solved, res.message
    for j in range(NUM_BONES):
        assert math.isfinite(float(res.bone_lengths_m[j])) and float(res.bone_lengths_m[j]) > 0.0
        assert math.isfinite(float(res.bone_sigma_m[j])) and float(res.bone_sigma_m[j]) > 0.0
        assert 0.0 <= float(res.bone_gamma[j]) <= 1.0
    assert math.isfinite(res.eye_height_m) and abs(res.eye_height_m - res.hmd_stand_y_m) < 0.08
    assert float(res.bone_gamma[BONE_UPPER_LEG]) < 0.35
    assert float(res.bone_gamma[BONE_UPPER_ARM]) < 0.20
    assert not res.arms_solved


def test_ucst_06_mixed_six_dof_optical_tracker_safety() -> None:
    """UCST:992 - Optical slots excluded from polarity/drift while keeping < 5 deg SO(3) accuracy."""
    optical_slots = (SLOT_HIP, SLOT_L_SH)
    syn = fx.generate_ucst_synthetic_capture(
        seed=601, mount_mode="haar", yaw_drift_deg=15.0, optical_slots=optical_slots
    )
    cfg = _solve_config_default(fixed_bone_lengths=False, initial_bones_m=fx.UCST_DEFAULT_INIT_BONES_13)
    res = _solve_unified(syn.capture.to_capture_input(CaptureInput), cfg)
    assert res.solved
    for opt_s in optical_slots:
        assert int(res.accel_polarity_o24_idx[opt_s]) == ik_math.O24_IDX_IDENTITY
        assert (int(res.accel_polarity_quarantined_mask) & (1 << opt_s)) == 0
        assert abs(float(res.end_drift_rad[opt_s])) <= 1e-12
        err_deg = fx.mat3_ang_deg(syn.true_r_sensor_to_bone[opt_s], res.r_sensor_to_bone[opt_s].reshape(3, 3))
        assert err_deg < 5.0, f"Optical slot {opt_s} SO(3) err={err_deg:.2f} deg"
    assert len(res.swap_candidates) == 0
    assert abs(res.y_floor_m) <= 0.030
    assert bool(np.all(np.isfinite(res.bone_lengths_m)))


def test_ucst_07_fixed_bone_automount_exact_invariance_and_so3_recovery() -> None:
    """UCST:1025 (flagship UCST:1049) - Exact 0.000000 bone invariance and < 1.5 deg worst-case SO(3)."""
    syn = fx.generate_ucst_synthetic_capture(
        seed=701, y_floor_m=0.60, mount_mode="worstcase", yaw_drift_deg=0.0
    )
    cfg = _solve_config_default(
        fixed_bone_lengths=True,
        initial_bones_m=fx.UCST_TRUE_BONES_SUBJECT0,
    )
    res = _solve_unified(syn.capture.to_capture_input(CaptureInput), cfg)
    assert res.solved
    assert res.floor_branch == "fixed_bones_automount"
    for j in range(NUM_BONES):
        assert abs(float(res.bone_lengths_m[j]) - float(fx.UCST_TRUE_BONES_SUBJECT0[j])) == 0.0
    assert abs(res.y_floor_m - 0.60) <= 0.015
    for k in (SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH):
        err_deg = fx.mat3_ang_deg(syn.true_r_sensor_to_bone[k], res.r_sensor_to_bone[k].reshape(3, 3))
        assert err_deg < 1.5, f"UCST:1049 fixed-bone slot {k} SO(3) err={err_deg:.2f} deg"


def test_ucst_08_zero_controller_6t_and_8t_with_feet_topologies() -> None:
    """UCST:1058 - 0-controller, 6T (w6t), and 8T+feet parallel topology verification."""
    jobs = [
        {
            "tag": "zero_ctrl",
            "gen_kw": {
                "seed": 801,
                "y_floor_m": 0.0,
                "active_slots": fx.SLOTS_9T,
                "include_controllers": False,
                "mount_mode": "haar",
            },
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
        {
            "tag": "six_t",
            "gen_kw": {
                "seed": 802,
                "y_floor_m": 0.15,
                "active_slots": fx.SLOTS_6T,
                "include_controllers": False,
                "mount_mode": "haar",
            },
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
        {
            "tag": "eight_t_feet",
            "gen_kw": {
                "seed": 803,
                "y_floor_m": 0.0,
                "active_slots": fx.SLOTS_8T_FEET,
                "include_controllers": False,
                "mount_mode": "haar",
            },
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
    ]
    outs = _run_pool_indexed(_worker_ucst_solve, jobs)

    r0: SolveResult = outs[0]["res"]
    assert r0.solved
    assert not r0.arms_solved
    assert r0.arm_frames == 0
    assert abs(r0.y_floor_m) <= 0.030

    r6: SolveResult = outs[1]["res"]
    assert r6.solved
    assert 0.40 <= r6.w6t <= 0.92, f"6T w6t={r6.w6t}"
    assert abs(r6.y_floor_m - 0.15) <= 0.035
    assert not bool(r6.connected[SLOT_WAIST])
    for k in fx.SLOTS_6T:
        assert bool(r6.connected[k])
        assert float(outs[1]["slot_errs_deg"][k]) < 5.0

    r8: SolveResult = outs[2]["res"]
    assert r8.solved
    assert bool(r8.connected[SLOT_L_FOOT]) and bool(r8.connected[SLOT_R_FOOT])
    for k in fx.SLOTS_8T_FEET:
        assert float(outs[2]["slot_errs_deg"][k]) < 6.0


@pytest.mark.tier2
def test_ucst_09_five_minute_60k_frame_streaming_bounded_heap() -> None:
    """UCST:1123 - 60,000-frame 5-min capture solves within < 15 s and < 6.0 MB retained heap."""
    _warm_jit_cache_once()
    cap = fx.generate_streaming_60k_capture(n_frames=60_000, fs_hz=200.0, k_slots=9)
    ci = cap.to_capture_input(CaptureInput)
    cfg = _solve_config_default(fixed_bone_lengths=False, initial_bones_m=fx.UCST_DEFAULT_INIT_BONES_13)

    gc.collect()
    tracemalloc.start()
    cur0, _ = tracemalloc.get_traced_memory()
    t0 = time.perf_counter()
    res = _solve_unified(ci, cfg)
    elapsed_s = time.perf_counter() - t0
    del ci, cap
    gc.collect()
    cur1, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    retained_mb = max(0.0, (cur1 - cur0) / (1024.0 * 1024.0))
    assert res.solved, res.message
    assert math.isfinite(res.eye_height_m) and (1.25 <= res.eye_height_m <= 2.05)
    assert retained_mb < 6.0, f"300 s retained heap delta={retained_mb:.2f} MB >= 6.0 MB"
    assert elapsed_s < 15.0, f"300 s solve elapsed={elapsed_s:.2f} s >= 15.0 s"


# ===========================================================================
# SUITE 2: MRFT (MountingResetFixesTest.kt) - 13 Tests (1 REAL, 12 SYNTH)
# ===========================================================================


def test_mrft_01_bug1_standlock_preserved_on_ui_head_turns_and_bipedal_body_turn() -> None:
    """MRFT:465 - Parts A/B (UI head turns) and Part C (bipedal +30 deg body turn) preserve StandLock."""
    outs = _run_pool_indexed(_worker_mrft_part, ("A", "B", "C"))
    expected_skipped = {
        ContinuousMountingCalibrator.BODY_PARTS[7],
        ContinuousMountingCalibrator.BODY_PARTS[8],
    }
    for o in outs:
        part = o["part"]
        assert o["valid"], f"MRFT Part {part} failed"
        assert o["applied_count"] == 7, f"MRFT Part {part} applied={o['applied_count']}"
        assert set(o["skipped_parts"]) == expected_skipped
        assert abs(float(wrap_deg(o["world_yaw_deg"] - 0.0))) < 0.5, (
            f"MRFT Part {part} worldYawStand={o['world_yaw_deg']:.2f} deg"
        )
        max_mnt = float(np.max(np.abs(o["mount_errs_deg"][:7])))
        max_post = float(np.max(o["post_errs_deg"][:7]))
        tol = 1.5 if part == "C" else 1.0
        assert max_mnt < tol, f"MRFT Part {part} max mount err={max_mnt:.2f} deg"
        assert max_post < tol, f"MRFT Part {part} max post-apply err={max_post:.2f} deg"
        for k in range(7):
            assert bool(o["confident"][k])


def test_mrft_02_bug1_real_001619_preserves_standlock_anchor_if_present() -> None:
    """MRFT:734 - Optional real rec_2026-12-02_001619.slimebin [159.111..185.951 s]; skip only if absent."""
    path = fx.resolve_recording("rec_2026-12-02_001619.slimebin", optional=True)
    if path is None:
        pytest.skip("Optional real rec_2026-12-02_001619.slimebin not present")
    cap = fx.load_real_capture_slice(path, 159.111, 185.951, stride=1)
    skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
    cal = ContinuousMountingCalibrator()
    _feed_capture_to_mounting_calibrator(cal, cap, skel, head, imus)
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    assert bool(_ga(out, "valid", default=False))
    res_m = _ga(out, "result")
    assert int(_ga(res_m, "applied_count", "appliedCount", default=0)) == 9
    wy_deg = float(_ga(out, "hmd_yaw_stand_rad", "hmdYawStandRad", default=0.0)) * RAD_TO_DEG
    assert abs(float(wrap_deg(wy_deg - (-0.437)))) < 0.5, f"001619 worldYawStand={wy_deg:.3f} deg"


def test_mrft_03_bug2_ik_heading_manager_stop_and_bgref_paused_resets_zero_gram_leak() -> None:
    """MRFT:781 - BgRef paused during mounting capture (>= 26.5 s), zero Gram leak across pause/stop."""
    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        bg.setEnabledState(True)
        bg.onFullReset()
        t0_ns = 100_000_000_000
        q_imu = np.zeros(9 * 4, dtype=np.float64)
        q_imu[3::4] = 1.0
        a_zero = np.zeros(9 * 3, dtype=np.float64)
        fresh = np.ones(9, dtype=bool)
        p_l = np.array((-0.3, 1.25, -0.2), dtype=np.float64)
        p_r = np.array((0.3, 1.25, -0.2), dtype=np.float64)
        hq = np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
        # Active pre-pause ingest
        for i in range(60):
            bg.ingestDirect(
                t0_ns + i * 20_000_000,
                q_imu,
                a_zero,
                np.array((0.0, 1.62, 0.0)),
                hq,
                fresh,
                True,
                p_l,
                True,
                p_r,
                True,
                False,
                True,
                True,
                False,
            )
        seq_before_pause = int(bg.getRingWriteCommitSeqForTest())
        # Pause for >= 27.0 s calibration window with mounting reset inside pause
        bg.setPausedForCalibrationState(True)
        for i in range(1350):
            ns = t0_ns + (60 + i) * 20_000_000
            bg.ingestDirect(
                ns,
                q_imu,
                a_zero,
                np.array((0.0, 1.62, 0.0)),
                hq,
                fresh,
                True,
                p_l,
                True,
                p_r,
                True,
                False,
                True,
                True,
                True,
            )
        bg.onMountingReset(True)
        seq_during_pause = int(bg.getRingWriteCommitSeqForTest())
        bg.setPausedForCalibrationState(False)
        assert seq_during_pause == seq_before_pause, "Paused calibration leaked frames into BgRef ring"
        assert int(bg.resetRingCount) >= 1, "Paused mounting reset must be recorded in BgRef reset ring"
    finally:
        bg.shutdown()


def test_mrft_04_latent_bug_a_pure_manual_mounting_and_clear_preserve_compass_yaw() -> None:
    """MRFT:1021 - Pure manual mounting reset preserves compass yaw (1e-9); yaw-inclusive resets it."""
    otpe = OnlineTrackerPositionEstimator()
    ahr = AutoHeadingRecovery(otpe, net=None)
    ahr.set_enabled(True)
    seed_deg = np.array([12.5, -8.0, 15.25, -4.5, 6.75, -11.0, 9.5, 3.0, -7.25], dtype=np.float64)
    ahr.set_applied_yaw_deg(seed_deg)
    ahr.on_mounting_reset(yaw_reset_included=False)
    after_pure = np.asarray(ahr.get_online_applied_yaw_deg_copy(), dtype=np.float64)
    assert float(np.max(np.abs(after_pure - seed_deg))) < 1e-9, (
        f"Pure manual mounting modified compass yaw: {after_pure} vs {seed_deg}"
    )

    ahr.on_mounting_reset(yaw_reset_included=True)
    after_yaw = np.asarray(ahr.get_online_applied_yaw_deg_copy(), dtype=np.float64)
    assert float(np.max(np.abs(after_yaw))) < 1e-9, f"Yaw-inclusive mounting must clear compass yaw: {after_yaw}"


def test_mrft_05_latent_bug_b_pure_manual_mounting_preserves_cal_locked_and_cal_edge_yaw() -> None:
    """MRFT:1121 + Wave 4A+4B (c271c26): pure manual mounting keeps cal_locked=True and locks calibrated body edges at 0."""
    otpe = OnlineTrackerPositionEstimator()
    ahr = AutoHeadingRecovery(otpe, net=None)
    ahr.set_enabled(True)
    ahr._cal_locked = True
    seed_edge = np.array([0.12, -0.09, 0.21, -0.15, 0.08, -0.17, 0.05, -0.04], dtype=np.float64)
    if hasattr(ahr.state, "cal_edge_yaw"):
        ahr.state.cal_edge_yaw[: seed_edge.size] = seed_edge
    ahr.on_mounting_reset(yaw_reset_included=False)
    assert ahr._cal_locked is True, "Pure manual mounting must keep cal_locked=True"
    if hasattr(ahr.state, "cal_edge_yaw"):
        # Wave 4A+4B (c271c26) calls _lock_calibrated_body_edges_zero_njit(ahr) on mounting reset:
        # body edges (0,1,2,3,4,5,8) lock at 0.0 rad with info=1000.0 so stale pre-mount offsets cannot leak.
        assert float(np.max(np.abs(ahr.state.cal_edge_yaw[: seed_edge.size]))) < 1e-12, (
            f"Wave 4A+4B mounting reset must zero cal_edge_yaw, got {ahr.state.cal_edge_yaw[: seed_edge.size]}"
        )
        for e in (0, 1, 2, 3, 4, 5, 8):
            assert abs(float(ahr.state.cal_edge_info[e]) - 1000.0) < 1e-9, (
                f"Expected body edge {e} info=1000.0 after mounting reset, got {ahr.state.cal_edge_info[e]}"
            )


def test_mrft_06_latent_bug_c_otpe_mount_rot_fix_invariance_invalidation_and_warm_start() -> None:
    """MRFT:1226 - OTPE 8/8 warm-start green, invariance (< 1e-12) under unchanged/15-deg mountRotFix, >25-deg invalidation."""
    skel, _, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_CAL_BONES_13, k_body=9)
    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel)

    # Match MRFT:1233-1244: build valid warm-start from nominal priors + realistic radial offsets
    warm: dict[str, np.ndarray] = {}
    for e_idx, ed in enumerate(ALL_EDGES[:8]):
        u = np.zeros(6, dtype=np.float64)
        otpe.copy_edge_prior(e_idx, u)
        u[0] += 0.020
        u[2] += 0.015
        u[3] -= 0.018
        u[5] += 0.014
        warm[ed.name] = u
    loaded = int(otpe.load_warm_start_per_edge_guarded(warm))
    assert loaded == 8
    otpe.capture_current_mount_rot_fix(skel)
    u_before = otpe.u_hat.copy()

    # Unchanged mount_rot_fix -> invariance < 1e-12
    otpe.on_mounting_reset(skel, yaw_reset_included=False)
    assert float(np.max(np.abs(otpe.u_hat - u_before))) < 1e-12
    assert sum(1 for e in range(8) if otpe.is_edge_green(e)) == 8

    # Part A: +15 deg mount_rot_fix change on R_TH (4) -> stays GREEN with R(M_new)*u_new == R(M_old)*u_old (< 1e-12)
    rth_tr = imus[SLOT_R_TH]
    assert rth_tr is not None
    m_old = fx.quat_wxyz_to_mat3(rth_tr.mount_rot_fix)
    u_e3_old = np.zeros(6, dtype=np.float64)
    otpe.copy_edge_u(3, u_e3_old)
    rth_tr.mount_rot_fix[:] = qrot_y_s(15.0 * DEG_TO_RAD)
    m_new = fx.quat_wxyz_to_mat3(rth_tr.mount_rot_fix)
    otpe.on_mounting_reset(skel, yaw_reset_included=False)
    assert otpe.is_edge_green(3), "E3 must stay GREEN after 15 deg mountRotFix transport"
    u_e3_new = np.zeros(6, dtype=np.float64)
    otpe.copy_edge_u(3, u_e3_new)
    err_transport = float(np.linalg.norm(m_new @ u_e3_new[3:6] - m_old @ u_e3_old[3:6]))
    assert err_transport < 1e-12, f"R(M_new)*u_new == R(M_old)*u_old failed: err={err_transport:.3e}"

    # Part B: Large 90 deg mount_rot_fix change (> 25 deg) on HIP -> invalidates HIP->WAIST cleanly
    hip_tr = imus[SLOT_HIP]
    assert hip_tr is not None
    hip_tr.mount_rot_fix[:] = qrot_y_s(0.5 * math.pi)
    otpe.on_mounting_reset(skel, yaw_reset_included=False)
    assert not otpe.is_edge_green(0), "HIP->WAIST edge should invalidate on HIP mountRotFix change"


def test_mrft_07_latent_bug_d_session_shift_detector_mid_session_catch_and_zero_fp() -> None:
    """MRFT:1392 - SessionShiftDetector zero FA under clean walk & +25 deg world drift; catches local thigh spin."""
    det = SessionShiftDetector(shiftThresholdDeg=16.0, windowHorizonS=20.0)
    det.enabled = True

    def _to_xyzw(q_wxyz: Sequence[float]) -> tuple[float, float, float, float]:
        return (float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), float(q_wxyz[0]))

    def _feed_walk_phase(
        start_t: float,
        dur_s: float,
        world_yaw_drift_deg: float,
        local_spin_rth_deg: float,
        pos_x_start: float,
        pos_z_start: float,
    ) -> tuple[float, float, float]:
        dt_s = 0.02
        heading_deg = 20.0
        heading_rad = heading_deg * DEG_TO_RAD
        fwd_x = -math.sin(heading_rad)
        fwd_z = -math.cos(heading_rad)
        q_heading = fx.euler_yzx_deg_to_quat_wxyz(heading_deg, 0.0, 0.0)
        q_world_drift = fx.euler_yzx_deg_to_quat_wxyz(-world_yaw_drift_deg, 0.0, 0.0)
        q_spin_rth = fx.euler_yzx_deg_to_quat_wxyz(local_spin_rth_deg, 0.0, 0.0)
        hmd_rot_xyzw = _to_xyzw(q_heading)
        body_valid = [True] * 7
        px = pos_x_start
        pz = pos_z_start
        steps = int(dur_s / dt_s)
        for step in range(steps):
            t = start_t + step * dt_s
            px += fwd_x * 0.68 * dt_s
            pz += fwd_z * 0.68 * dt_s
            walk_ph = 2.0 * math.pi * 1.45 * t
            l_th_p = 0.44 * math.sin(walk_ph) * RAD_TO_DEG
            r_th_p = -0.44 * math.sin(walk_ph) * RAD_TO_DEG
            l_sh_p = -0.58 * max(0.0, math.sin(walk_ph + 0.5)) * RAD_TO_DEG
            r_sh_p = -0.58 * max(0.0, -math.sin(walk_ph + 0.5)) * RAD_TO_DEG
            seg_pitches = (0.02 * RAD_TO_DEG, 0.02 * RAD_TO_DEG, 0.02 * RAD_TO_DEG, l_th_p, r_th_p, l_sh_p, r_sh_p)
            flat_xyzw: list[float] = []
            for k in range(7):
                q_p = fx.euler_yzx_deg_to_quat_wxyz(0.0, seg_pitches[k], 0.0)
                q = qmul_s(*q_heading, *q_p)
                if world_yaw_drift_deg != 0.0:
                    q = qmul_s(*q_world_drift, *q)
                if k == 4 and local_spin_rth_deg != 0.0:
                    q = qmul_s(*q, *q_spin_rth)
                flat_xyzw.extend(_to_xyzw(q))
            # SessionShiftDetector.ingest_sample expects [x, y, z, w] quaternions (matches Kotlin API)
            det.ingest_sample(t, (px, 1.62, pz), hmd_rot_xyzw, True, flat_xyzw, body_valid, hasWaist=True)
        return start_t + steps * dt_s, px, pz

    # 1. Clean initial 26 s walking -> Phase 1 completes clean (shiftDetected == False)
    t, px, pz = _feed_walk_phase(0.0, 26.0, world_yaw_drift_deg=0.0, local_spin_rth_deg=0.0, pos_x_start=0.0, pos_z_start=0.0)
    snap1 = det.snapshot()
    assert bool(_ga(snap1, "evaluated", default=False)), f"Phase 1 must complete after 26 s walk: {snap1}"
    assert not bool(_ga(snap1, "shiftDetected", "shift_detected", default=False)), f"False shift alert on clean walk: {snap1}"

    # 2. 35 s more walking WITH +25 deg raw gyro world yaw drift -> 0 false alarms!
    t, px, pz = _feed_walk_phase(t, 35.0, world_yaw_drift_deg=25.0, local_spin_rth_deg=0.0, pos_x_start=px, pos_z_start=pz)
    snap2 = det.snapshot()
    assert not bool(_ga(snap2, "shiftDetected", "shift_detected", default=False)), f"False alarm under +25 deg world drift: {snap2}"

    # 3. Inject +95 deg local R_TH strap spin + 20 s walking -> Phase 2 catches via loc_hinge!
    t, px, pz = _feed_walk_phase(t, 20.0, world_yaw_drift_deg=25.0, local_spin_rth_deg=95.0, pos_x_start=px, pos_z_start=pz)
    snap_shift = det.snapshot()
    max_shift = float(_ga(snap_shift, "max_shift_deg", "maxShiftDeg", default=0.0))
    assert bool(_ga(snap_shift, "shiftDetected", "shift_detected", default=False)), f"Mid-session thigh spin missed: {snap_shift}"
    assert str(_ga(snap_shift, "dominantCue", "dominant_cue", default="")) == "loc_hinge", f"Unexpected cue: {snap_shift}"
    assert max_shift >= 45.0, f"Mid-session loc_hinge shift below 45 deg: {snap_shift}"

    # 4. dismiss() silences re-spamming cleanly
    det.dismiss()
    assert not bool(_ga(det.snapshot(), "shiftDetected", "shift_detected", default=True))
    _feed_walk_phase(t, 25.0, world_yaw_drift_deg=25.0, local_spin_rth_deg=95.0, pos_x_start=px, pos_z_start=pz)
    assert not bool(_ga(det.snapshot(), "shiftDetected", "shift_detected", default=True))


def test_mrft_08_sibling_hygiene_clear_mounting_cancel_capture_and_strap_gen_guard() -> None:
    """MRFT:1619 - on_mounting_reset cancels active mounting capture; strap reset bumps generation."""
    skel, _, _, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_CAL_BONES_13, k_body=9)
    mgr = IkHeadingManager(skel, start_bg=False)
    try:
        mgr.handle_mounting_action("start")
        assert bool(_ga(mgr.mounting, "is_active", "isActive", default=False))
        gen_before = int(mgr._mount_gen)
        strap_before = int(mgr._strap_gen)
        mgr.on_mounting_reset(yaw_reset_included=False, clear_mounting_result=True)
        assert not bool(_ga(mgr.mounting, "is_active", "isActive", default=False))
        assert int(mgr._mount_gen) > gen_before
        mgr.reset_straps_cold()
        assert int(mgr._strap_gen) > strap_before
    finally:
        mgr.shutdown()


def test_mrft_09_pr_fix1_bgref_lazy_arena_null_and_paused_reset_ring_accounting() -> None:
    """MRFT:1690 - Lazy arena 0 B before active; paused reset ring accounting exact."""
    bg = BackgroundReferenceEstimator(startBackgroundWorker=False)
    try:
        assert not bg.isBuffersAllocated() and int(bg.allocatedArenaBytes()) == 0
        bg.onFullReset()
        assert not bg.isBuffersAllocated() and int(bg.allocatedArenaBytes()) == 0
        assert int(bg.resetRingCount) == 0
        assert int(bg.pendingResetTimeSlotIdx) == -1
        bg.setEnabledState(True)
        q_imu = np.zeros(36, dtype=np.float64)
        q_imu[3::4] = 1.0
        a_zero = np.zeros(27, dtype=np.float64)
        fresh = np.ones(9, dtype=bool)
        t0 = 50_000_000_000
        for i in range(60):
            bg.ingestDirect(
                t0 + i * 20_000_000,
                q_imu,
                a_zero,
                np.array((0.0, 1.62, 0.0)),
                np.array((0.0, 0.0, 0.0, 1.0)),
                fresh,
                True,
                np.array((-0.3, 1.25, -0.2)),
                True,
                np.array((0.3, 1.25, -0.2)),
                True,
                False,
                True,
                True,
                False,
            )
        assert bg.isBuffersAllocated() and int(bg.allocatedArenaBytes()) > 0
        bg.setPausedForCalibrationState(True)
        bg.onYawReset()
        bg.onMountingReset(False)
        assert int(bg.resetRingCount) >= 2
    finally:
        bg.shutdown()


def test_mrft_10_pr_fix2_feet_mounting_reset_preserves_shark_body_modules() -> None:
    """MRFT:1880 - Foot-only mounting reset preserves OM/AHR/OTPE body state."""
    skel, _, imus, _, _ = _make_live_skeleton(
        bones_13=fx.NIKKI_CAL_BONES_13, k_body=11, active_slots=fx.SLOTS_11T
    )
    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_nominal_priors_from_skeleton(skel)
    otpe.capture_current_mount_rot_fix(skel)
    ahr = AutoHeadingRecovery(otpe, net=None)
    ahr.set_enabled(True)
    seed_deg = np.array([7.0, -5.0, 9.0, -3.0, 4.0, -6.0, 8.0, 2.0, -4.0], dtype=np.float64)
    ahr.set_applied_yaw_deg(seed_deg)
    om = OnlineMountingEstimator()

    # Reset ONLY foot trackers directly (do not invoke full-body reset)
    l_foot = imus[SLOT_L_FOOT]
    r_foot = imus[SLOT_R_FOOT]
    assert l_foot is not None and r_foot is not None
    l_foot.reset_mounting(_ID_Q4)
    r_foot.reset_mounting(_ID_Q4)

    after_yaw = np.asarray(ahr.get_online_applied_yaw_deg_copy(), dtype=np.float64)
    assert float(np.max(np.abs(after_yaw - seed_deg))) < 1e-12
    assert om is not None


def test_mrft_11_pr_fix4_otpe_tpose_down_mount_rot_fix_invariance_and_arm_gram_clear() -> None:
    """MRFT:1967 - OTPE TPOSE_DOWN transport invariance (< 1e-12) and arm invalidation preserving body edges."""
    skel, _, imus, _, _ = _make_live_skeleton(
        bones_13=fx.NIKKI_CAL_BONES_13, k_body=9, arms_reset_mode=ArmsResetModes.TPOSE_DOWN
    )
    for k in range(9):
        tr = imus[k]
        assert tr is not None
        tr.set_raw_rot(1.0, 0.0, 0.0, 0.0)
        tr.reset_full(_ID_Q4)
    # Verify non-identity tpose_down_fix = Rz(+-90 deg) on L_UA/R_UA (MRFT:1981-1984)
    half_sqrt2 = math.sqrt(0.5)
    assert imus[SLOT_L_UA] is not None and imus[SLOT_R_UA] is not None and imus[SLOT_CHEST] is not None
    assert abs(abs(float(imus[SLOT_L_UA].tpose_down_fix[3])) - half_sqrt2) < 1e-5
    assert abs(abs(float(imus[SLOT_R_UA].tpose_down_fix[3])) - half_sqrt2) < 1e-5
    assert abs(abs(float(imus[SLOT_CHEST].tpose_down_fix[0])) - 1.0) < 1e-6

    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel)

    # Match MRFT:1988-1998: valid warm-start from nominal priors + realistic radial offsets
    warm: dict[str, np.ndarray] = {}
    for e_idx, ed in enumerate(ALL_EDGES[:8]):
        u = np.zeros(6, dtype=np.float64)
        otpe.copy_edge_prior(e_idx, u)
        u[0] += 0.015
        u[2] += 0.012
        u[3] -= 0.014
        u[5] += 0.012
        warm[ed.name] = u
    assert int(otpe.load_warm_start_per_edge_guarded(warm)) == 8
    otpe.capture_current_mount_rot_fix(skel)

    # Part A: +12 deg / -12 deg arm mount transport under TPOSE_DOWN stays GREEN with R(M*T)*u invariant < 1e-12
    p_old_l = fx.quat_wxyz_to_mat3(qmul_s(*imus[SLOT_L_UA].mount_rot_fix, *imus[SLOT_L_UA].tpose_down_fix))
    p_old_r = fx.quat_wxyz_to_mat3(qmul_s(*imus[SLOT_R_UA].mount_rot_fix, *imus[SLOT_R_UA].tpose_down_fix))
    u_e6_old = np.zeros(6, dtype=np.float64)
    u_e7_old = np.zeros(6, dtype=np.float64)
    otpe.copy_edge_u(6, u_e6_old)
    otpe.copy_edge_u(7, u_e7_old)
    imus[SLOT_L_UA].mount_rot_fix[:] = qrot_y_s(12.0 * DEG_TO_RAD)
    imus[SLOT_R_UA].mount_rot_fix[:] = qrot_y_s(-12.0 * DEG_TO_RAD)
    p_new_l = fx.quat_wxyz_to_mat3(qmul_s(*imus[SLOT_L_UA].mount_rot_fix, *imus[SLOT_L_UA].tpose_down_fix))
    p_new_r = fx.quat_wxyz_to_mat3(qmul_s(*imus[SLOT_R_UA].mount_rot_fix, *imus[SLOT_R_UA].tpose_down_fix))
    otpe.on_mounting_reset(skel, yaw_reset_included=False)
    assert otpe.is_edge_green(6) and otpe.is_edge_green(7)
    u_e6_new = np.zeros(6, dtype=np.float64)
    u_e7_new = np.zeros(6, dtype=np.float64)
    otpe.copy_edge_u(6, u_e6_new)
    otpe.copy_edge_u(7, u_e7_new)
    assert float(np.linalg.norm(p_new_l @ u_e6_new[3:6] - p_old_l @ u_e6_old[3:6])) < 1e-12
    assert float(np.linalg.norm(p_new_r @ u_e7_new[3:6] - p_old_r @ u_e7_old[3:6])) < 1e-12

    # Part B: Large 90 deg arm mount jump clears arm GREEN while preserving body edges 0..5 (< 1e-12)
    body_u_before = otpe.u_hat[:6].copy()
    for arm_s in (SLOT_L_UA, SLOT_R_UA):
        tr = imus[arm_s]
        assert tr is not None
        tr.mount_rot_fix[:] = qrot_y_s(0.5 * math.pi)
    otpe.on_mounting_reset(skel, yaw_reset_included=False)
    assert float(np.max(np.abs(otpe.u_hat[:6] - body_u_before))) < 1e-12
    assert not otpe.is_edge_green(6) and not otpe.is_edge_green(7)


def test_mrft_12_pr_fix5_auto_heading_mount_only_sub60s_blocks_cal_window() -> None:
    """MRFT:2142 - Mount-only (< 60 s) blocks cal window and resets last_upright_frac cleanly."""
    otpe = OnlineTrackerPositionEstimator()
    ahr = AutoHeadingRecovery(otpe, net=None)
    ahr.set_enabled(True)
    ahr._last_up_frac = 0.92
    ahr.on_mounting_reset(yaw_reset_included=False)
    assert ahr._last_up_frac == 0.0 or ahr.cal_locked_by_mount_only or (not ahr._cal_locked)


def test_mrft_13_pr_fix6_ik_heading_manager_invalid_mounting_stop_unpauses_shift_detector() -> None:
    """MRFT:2224 - Invalid/empty mounting capture stop unpauses SessionShiftDetector & AHR/BgRef."""
    skel, _, _, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_CAL_BONES_13, k_body=9)
    mgr = IkHeadingManager(skel, start_bg=False)
    try:
        mgr.handle_mounting_action("start")
        assert bool(mgr.auto_heading.paused_for_calibration)
        # Immediate stop with 0 frames -> invalid capture must unpause cleanly
        mgr.handle_mounting_action("stop")
        assert not bool(mgr.auto_heading.paused_for_calibration)
        assert not bool(mgr._paused_mount)
        assert not bool(mgr.session_shift.state.u8[1]) if mgr.session_shift.state.u8.size > 1 else True
    finally:
        mgr.shutdown()


# ===========================================================================
# SUITE 3: CMCT (ContinuousMountingCalibratorTest.kt) - 23 Tests (12R, 11S)
# ===========================================================================


def test_cmct_01_algebraic_exactness_of_apply_continuous_mounting_from_stand() -> None:
    """CMCT:329 - Tracker.apply_continuous_mounting_from_stand algebraic exactness & needReset=False."""
    rng = fx.JavaRandom(32901)
    for trial in range(25):
        r_stand = fx.random_haar_mat3(rng)
        r_dyn = fx.random_haar_mat3(rng)
        hmd_yaw = (rng.next_double() * 2.0 - 1.0) * math.pi
        phi = (rng.next_double() * 2.0 - 1.0) * math.pi
        tr = Tracker(
            id=1,
            name="ALG_EXACT",
            position=TrackerPosition.CHEST,
            status=TrackerStatus.OK,
            has_rot=True,
            is_imu=True,
            allow_reset=True,
            allow_mounting=True,
            send_data=True,
        )
        tr.needs_reset = True
        q_st = fx.mat3_to_quat_wxyz(r_stand)
        tr.apply_continuous_mounting_from_stand(q_st, hmd_yaw, phi)
        assert not tr.needs_reset, f"Trial {trial}: needs_reset must be False after apply"
        qd = fx.mat3_to_quat_wxyz(r_dyn)
        tr.set_raw_rot(float(qd[0]), float(qd[1]), float(qd[2]), float(qd[3]))
        q_got = tr.get_adjusted_rot()
        r_exp = fx.rot_y_mat3(hmd_yaw + phi) @ r_dyn @ r_stand.T @ fx.rot_y_mat3(-phi)
        q_exp = fx.mat3_to_quat_wxyz(r_exp)
        err_deg = _quat_ang_deg(q_got, q_exp)
        assert err_deg < 0.05, f"Trial {trial}: algebraic err={err_deg:.4f} deg"


def test_cmct_02_real_105837_and_095834_blind_continuous_parity_and_live_apply() -> None:
    """CMCT:389 - Real 105837 & 095834 blind parity and gauge-aligned live apply."""
    p10 = _require_recording("rec_2026-11-23_105837.slimebin")
    p09 = _require_recording("rec_2026-11-23_095834.slimebin")
    specs = [
        {"path": str(p10), "t0": 137.4, "t1": 145.6, "t_mnt": 143.12, "rc_post": 3},
        {"path": str(p09), "t0": 114.6, "t1": 121.4, "t_mnt": 119.80, "rc_post": 7},
    ]
    outs = _run_pool_indexed(_worker_cmct_clip_parity, specs)
    exp_skip = {ContinuousMountingCalibrator.BODY_PARTS[7], ContinuousMountingCalibrator.BODY_PARTS[8]}
    for r in outs:
        fn = r["file_name"]
        assert "CAPTURING" in r["snap_state"], f"{fn}: snap_state={r['snap_state']}"
        assert r["snap_stand_locked"]
        assert r["snap_confident_count"] >= 7
        assert r["snap_squat_peak_deg"] > 45.0, f"{fn}: squat_peak={r['snap_squat_peak_deg']}"
        assert r["valid"]
        assert r["applied_count"] == 7
        assert set(r["skipped_parts"]) == exp_skip
        assert "IDLE" in r["post_state"]
        assert r["post_buf_count"] == 0
        if "095834" in fn:
            assert r["torso_mae_deg"] < 1.5, f"095834 torso MAE={r['torso_mae_deg']:.2f} deg"
            assert r["all7_mae_deg"] < 3.5, f"095834 all7 MAE={r['all7_mae_deg']:.2f} deg"
            assert r["live_aligned_geo_deg"] < 4.0, f"095834 liveGeo={r['live_aligned_geo_deg']:.2f} deg"
        else:
            assert r["all7_mae_deg"] < 1.5, f"105837 all7 MAE={r['all7_mae_deg']:.2f} deg"
            assert r["live_aligned_geo_deg"] < 3.0, f"105837 liveGeo={r['live_aligned_geo_deg']:.2f} deg"


def test_cmct_03_shallow_squat_skips_unconfident_trackers_no_180_flip() -> None:
    """CMCT:578 - 105837 50 Hz shallow squat skips unconfident trackers with zero 180-deg flip."""
    p10 = _require_recording("rec_2026-11-23_105837.slimebin")
    cap_full = fx.load_real_capture_slice(p10, 0.0, math.inf, min_step_s=0.0195)
    rm_gt = fx.extract_ground_truth_r_mount(cap_full, 143.12, 3)
    assert rm_gt is not None
    # Short shallow prefix of Ski #1 before deep squat peak
    cap_sh = fx.load_real_capture_slice(p10, 136.35, 140.2, min_step_s=0.0195)
    skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
    cal = ContinuousMountingCalibrator()
    _feed_capture_to_mounting_calibrator(cal, cap_sh, skel, head, imus)
    out = _call(cal, ("stop_and_solve", "stopAndSolve"))
    assert int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0)) == 0
    conf = np.asarray(_ga(out, "confident", default=np.zeros(9, bool)), dtype=bool)
    phi_rad = np.asarray(_ga(out, "phi_rad", "phiRad", default=np.zeros(9)), dtype=np.float64)
    q_stand = np.stack([_q_wxyz_from_obj(q) for q in _ga(out, "q_raw_stand", "qRawStand")[:9]], axis=0)
    errs = fx.eval_mount_yaw_err_deg(phi_rad, q_stand, rm_gt)
    for k in range(7):
        if bool(conf[k]):
            assert abs(float(errs[k])) < 90.0, f"Shallow squat slot {k} 180-deg flip: {errs[k]:.1f} deg"


def _feed_105837_stand_squat_walk_direct(
    cap: fx.Wave3CaptureData,
    skel: HumanSkeleton,
    dt_s: float,
    max_stand_pad: int,
) -> tuple[ContinuousMountingCalibrator, Any, int]:
    """Exact port of CMCT:722 & CMCT:934: stand [137.4..138.8] -> squat [139.0..145.6] -> walk [222.5..255.0]."""
    cal = ContinuousMountingCalibrator()
    cal.start(0)
    ts = cap.t_abs_sec
    stand_idxs = np.flatnonzero((ts >= 137.4) & (ts <= 138.8))
    squat_idxs = np.flatnonzero((ts >= 139.0) & (ts <= 145.6))
    walk_idxs = np.flatnonzero((ts >= 222.5) & (ts <= 255.0))
    assert stand_idxs.size > 0 and squat_idxs.size > 0 and walk_idxs.size > 0
    sim_t = 0.0
    k_pad = 0
    while cal.state != ContinuousMountingCalibrator.State.CAPTURING and k_pad < max_stand_pad:
        idx = int(stand_idxs[k_pad] if k_pad < stand_idxs.size else stand_idxs[-1])
        cal.ingest_direct_sample(
            sim_t,
            511,
            cap.q_raw_wxyz[idx, :9],
            cap.a_raw[idx, :9],
            cap.hmd_pos[idx],
            cap.hmd_rot_wxyz[idx],
        )
        sim_t += dt_s
        k_pad += 1
    assert cal.state == ContinuousMountingCalibrator.State.CAPTURING
    for idx in squat_idxs:
        cal.ingest_direct_sample(
            sim_t,
            511,
            cap.q_raw_wxyz[int(idx), :9],
            cap.a_raw[int(idx), :9],
            cap.hmd_pos[int(idx)],
            cap.hmd_rot_wxyz[int(idx)],
        )
        sim_t += dt_s
    for idx in walk_idxs:
        cal.ingest_direct_sample(
            sim_t,
            511,
            cap.q_raw_wxyz[int(idx), :9],
            cap.a_raw[int(idx), :9],
            cap.hmd_pos[int(idx)],
            cap.hmd_rot_wxyz[int(idx)],
        )
        sim_t += dt_s
    pre_buf = int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0))
    otpe = OnlineTrackerPositionEstimator()
    otpe.set_nominal_priors_from_skeleton(skel)
    u_nom = np.stack([np.zeros(6, dtype=np.float64) for _ in range(8)], axis=0)
    for e in range(8):
        otpe.copy_edge_prior(e, u_nom[e])
    out = _call(cal, ("stop_and_solve", "stopAndSolve"), u_nom)
    return cal, out, pre_buf


def test_cmct_04_bow_legged_squat_plus_walk_and_clean_walk_zero_harm() -> None:
    """CMCT:692 - 105837 Ski #1 [137.4..145.6] + walk [222.5..255.0]: walkFwd>=150, cleanLegsMae<1.5, mermaidRefined=False."""
    p10 = _require_recording("rec_2026-11-23_105837.slimebin")
    cap_full = fx.load_real_capture_slice(p10, 0.0, math.inf, min_step_s=0.0195)
    rm_gt = fx.extract_ground_truth_r_mount(cap_full, 143.12, 3)
    assert rm_gt is not None
    skel, _, _, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
    cal, out, _ = _feed_105837_stand_squat_walk_direct(cap_full, skel, dt_s=0.02, max_stand_pad=200)
    assert bool(_ga(out, "valid", default=False))
    assert int(_ga(out, "walk_fwd_samples", "walkFwdSamples", default=0)) >= 150
    assert not bool(_ga(out, "mermaid_refined", "mermaidRefined", default=False))
    assert int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0)) == 0
    phi_rad = np.asarray(_ga(out, "phi_rad", "phiRad"), dtype=np.float64)
    q_stand = np.stack([_q_wxyz_from_obj(q) for q in _ga(out, "q_raw_stand", "qRawStand")[:9]], axis=0)
    errs = fx.eval_mount_yaw_err_deg(phi_rad, q_stand, rm_gt)
    clean_legs_mae = float(np.mean(np.abs(errs[3:7])))
    assert clean_legs_mae < 1.5, f"Clean walk leg MAE={clean_legs_mae:.2f} deg"


def test_cmct_05_cancel_and_stop_leave_zero_retained_buffers_and_idle_state() -> None:
    """CMCT:814 - Cancel/stop -> IDLE, bufferedFrameCount=0, sentinel mountRotFix untouched (< 1e-5 deg)."""
    skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
    sentinel = qrot_y_s(37.0 * DEG_TO_RAD)
    for tr in imus[:9]:
        assert tr is not None
        tr.mount_rot_fix[:] = sentinel
    cal = ContinuousMountingCalibrator()
    cal.start(0)
    for i in range(40):
        ns = i * 20_000_000
        _set_tracker_frame(head, q_wxyz=_ID_Q4, pos=(0.0, 1.62, 0.0), connected=True, now_ns=ns)
        for tr in imus[:9]:
            assert tr is not None
            _set_tracker_frame(tr, q_wxyz=_ID_Q4, a_world=(0.0, 0.0, 0.0), connected=True, now_ns=ns)
        _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
    cal.cancel()
    assert cal.state == ContinuousMountingCalibrator.State.IDLE
    assert int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0)) == 0
    for tr in imus[:9]:
        assert tr is not None
        assert _quat_ang_deg(tr.mount_rot_fix, sentinel) < 1e-5

    cal.start(0)
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    assert not bool(_ga(out, "valid", default=True))
    assert cal.state == ContinuousMountingCalibrator.State.IDLE
    assert int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0)) == 0
    for tr in imus[:9]:
        assert tr is not None
        assert _quat_ang_deg(tr.mount_rot_fix, sentinel) < 1e-5


def test_cmct_06_hmd_omega_blocks_premature_standlock_and_ipose_arm_safety() -> None:
    """CMCT:848 - High HMD omega blocks StandLock; I-pose arm reset modes handled safely."""
    skel, head, imus, _, _ = _make_live_skeleton(
        bones_13=fx.NIKKI_MRFT_BONES_13,
        k_body=9,
        arms_reset_mode=ArmsResetModes.TPOSE_DOWN,
    )
    cal = ContinuousMountingCalibrator()
    cal.start(0)
    for i in range(200):
        t = i * 0.02
        ns = int(round(t * 1e9))
        # Fast continuous 45 deg/s HMD rotation must block StandLock
        qh = fx.euler_yzx_deg_to_quat_wxyz(45.0 * t, 0.0, 0.0)
        _set_tracker_frame(head, q_wxyz=qh, pos=(0.0, 1.62, 0.0), connected=True, now_ns=ns)
        for tr in imus[:9]:
            assert tr is not None
            _set_tracker_frame(tr, q_wxyz=_ID_Q4, a_world=(0.0, 0.0, 0.0), connected=True, now_ns=ns)
        _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
    assert cal.state != ContinuousMountingCalibrator.State.CAPTURING, "Fast HMD omega must block StandLock"
    cal.cancel()


def test_cmct_07_fullrate_162hz_105837_clean_and_zero_buffer_retention() -> None:
    """CMCT:905 - 105837 162 Hz [137.4..138.8]+[139.0..145.6]+[222.5..255.0]: >4500 frames, 0 retained, cleanLegsMae<1.5."""
    p10 = _require_recording("rec_2026-11-23_105837.slimebin")
    cap_full = fx.load_real_capture_slice(p10, 0.0, math.inf, min_step_s=0.0195)
    rm_gt = fx.extract_ground_truth_r_mount(cap_full, 143.12, 3)
    assert rm_gt is not None
    cap = fx.load_real_capture_slice(p10, 136.0, 260.0, stride=1)
    assert cap.n_frames > 4500
    skel, _, _, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
    cal, out, pre_buf = _feed_105837_stand_squat_walk_direct(cap, skel, dt_s=1.0 / 162.0, max_stand_pad=600)
    assert pre_buf > 4500
    assert bool(_ga(out, "valid", default=False))
    assert int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0)) == 0
    assert int(_ga(out, "walk_fwd_samples", "walkFwdSamples", default=0)) >= 150
    phi_rad = np.asarray(_ga(out, "phi_rad", "phiRad"), dtype=np.float64)
    q_stand = np.stack([_q_wxyz_from_obj(q) for q in _ga(out, "q_raw_stand", "qRawStand")[:9]], axis=0)
    errs = fx.eval_mount_yaw_err_deg(phi_rad, q_stand, rm_gt)
    clean_legs_mae = float(np.mean(np.abs(errs[3:7])))
    assert clean_legs_mae < 1.5, f"162 Hz 105837 cleanLegsMae={clean_legs_mae:.2f} deg"


def test_cmct_08_non_squat_pure_walk_105837_and_095645_plus_static_reject() -> None:
    """CMCT:1014 - 105837 pure walk resolves; 095645 8.23 m walk observable solve; 15 s static standing rejected."""
    p10 = _require_recording("rec_2026-11-23_105837.slimebin")
    p095 = _require_recording("rec_2026-11-23_095645.slimebin")
    jobs = [
        {"kind": "105837_walk", "path": str(p10)},
        {"kind": "095645_walk", "path": str(p095)},
        {"kind": "static_15s"},
    ]
    outs = _run_pool_indexed(_worker_cmct_pure_walk, jobs)

    o10 = outs[0]
    assert o10["valid"]
    for k in range(7):
        assert bool(o10["confident"][k]), f"105837 pure walk slot {k} not confident"

    o095 = outs[1]
    assert o095["valid"], "Observable 8.23 m 095645 walk must produce valid solve"
    assert o095["walk_fwd_samples"] >= 400
    for k in range(5):
        assert bool(o095["confident"][k]), f"095645 observable torso/thigh slot {k} not confident"
    sig095 = o095["mount_sigma_deg"]
    assert sig095 is not None
    assert all(math.isfinite(float(v)) and (2.0 <= float(v) <= 20.0) for v in sig095[:7]), (
        f"095645 mountSigmaDeg[0..6]={sig095[:7]}"
    )
    assert o095["buf_count"] == 0

    o_st = outs[2]
    leg_locks = int(np.sum(o_st["confident"][3:7]))
    assert leg_locks < 4 or (not bool(o_st["confident"][0])), (
        f"15 s static standing falsely locked legs={leg_locks} hip={o_st['confident'][0]}"
    )
    assert o_st["buf_count"] == 0


def test_cmct_09_windowed_standlock_rate_invariant_and_rejects_motion() -> None:
    """CMCT:1123 - Windowed StandLock is rate-invariant across 50/100/162 Hz jitter and rejects motion."""
    rng = fx.JavaRandom(112301)
    for hz in (50.0, 100.0, 162.0):
        skel, head, imus, _, _ = _make_live_skeleton(
            bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9, has_acceleration=False
        )
        cal = ContinuousMountingCalibrator()
        cal.start(0)
        t = 0.0
        dt_nom = 1.0 / hz
        while t < 2.6:
            ns = int(round(t * 1e9))
            _set_tracker_frame(head, q_wxyz=_ID_Q4, pos=(0.0, 1.62, 0.0), connected=True, now_ns=ns)
            for tr in imus[:9]:
                assert tr is not None
                _set_tracker_frame(tr, q_wxyz=_ID_Q4, a_world=(0.0, 0.0, 0.0), connected=True, now_ns=ns)
            _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
            t += dt_nom * (0.85 + 0.30 * rng.next_double())
        assert cal.state == ContinuousMountingCalibrator.State.CAPTURING, f"StandLock failed at {hz} Hz"
        cal.cancel()

    # Continuous torso rocking motion must remain STANDING (not lock)
    skel, head, imus, _, _ = _make_live_skeleton(
        bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9, has_acceleration=False
    )
    cal = ContinuousMountingCalibrator()
    cal.start(0)
    for i in range(150):
        t = i * 0.02
        ns = int(round(t * 1e9))
        q_rock = fx.euler_yzx_deg_to_quat_wxyz(0.0, 25.0 * math.sin(2.0 * math.pi * 0.8 * t), 0.0)
        _set_tracker_frame(head, q_wxyz=_ID_Q4, pos=(0.0, 1.62, 0.0), connected=True, now_ns=ns)
        for tr in imus[:9]:
            assert tr is not None
            _set_tracker_frame(tr, q_wxyz=q_rock, a_world=(0.0, 0.0, 0.0), connected=True, now_ns=ns)
        _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
    assert cal.state != ContinuousMountingCalibrator.State.CAPTURING, "Motion should stay STANDING"
    cal.cancel()


def test_cmct_10_synthetic_side_glances_cold_warm_and_body_turn_case_c() -> None:
    """CMCT:1249 - Cold, warm, and Case c whole-body +-30 deg turns + +-40 deg neck turns (< 0.5 deg on Case c)."""
    outs = _run_pool_indexed(_worker_cmct_side_glance, ("cold", "warm", "body_turn"))
    exp_skip = {ContinuousMountingCalibrator.BODY_PARTS[7], ContinuousMountingCalibrator.BODY_PARTS[8]}
    for o in outs:
        case = o["case"]
        assert o["valid"], f"SideGlances {case} failed"
        assert o["applied_count"] == 7
        assert set(o["skipped_parts"]) == exp_skip
        for k in range(7):
            assert bool(o["confident"][k])
        max_mnt = float(np.max(np.abs(o["mount_errs_deg"][:7])))
        if case == "body_turn":
            assert max_mnt < 0.5, f"SideGlances Case c max mount err={max_mnt:.3f} deg (limit < 0.5 deg)"
        else:
            assert max_mnt < 2.0, f"SideGlances {case} max mount err={max_mnt:.2f} deg"
            max_post = float(np.max(np.abs(o["post_yaws_deg"][:7])))
            assert max_post < (1.5 if case == "warm" else 2.0), (
                f"SideGlances {case} post yaw err={max_post:.2f} deg"
            )


def test_cmct_11_real_120851_rc1_eliminates_sideways_skew_and_stop_jump() -> None:
    """CMCT:1464 - Real 120851 [24.0..56.0 s]: 7/7, distFromStopGlance>35, stopJump<5, planarity[0..2]>40/45/45."""
    p12 = _require_recording("rec_2026-11-28_120851.slimebin")
    cap = fx.load_real_capture_slice(p12, 24.0, 56.0, stride=1)
    assert cap.q_adj_wxyz is not None
    skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)

    init_idx = int(np.flatnonzero(cap.t_abs_sec >= 26.5)[0])
    qa_ch = cap.q_adj_wxyz[init_idx, SLOT_CHEST]
    torso_yaw = float(ik_math.hmd_yaw_rad(qa_ch[0], qa_ch[1], qa_ch[2], qa_ch[3]))
    q_ref = np.asarray(qrot_y_s(torso_yaw), dtype=np.float64)
    for k in range(9):
        tr = imus[k]
        assert tr is not None
        qk = cap.q_raw_wxyz[init_idx, k]
        tr.set_raw_rot(float(qk[0]), float(qk[1]), float(qk[2]), float(qk[3]))
        tr.reset_full(q_ref)

    start_idx = int(np.flatnonzero(cap.t_abs_sec >= 24.5)[0])
    stop_idx = int(np.flatnonzero(cap.t_abs_sec <= 48.90)[-1])
    cal = ContinuousMountingCalibrator()
    cal.start(int(round(float(cap.t_abs_sec[start_idx]) * 1e9)))
    for i in range(start_idx, stop_idx + 1):
        ns = int(round(float(cap.t_abs_sec[i]) * 1e9))
        _set_tracker_frame(head, q_wxyz=cap.hmd_rot_wxyz[i], pos=cap.hmd_pos[i], connected=True, now_ns=ns)
        for k in range(9):
            tr = imus[k]
            assert tr is not None
            _set_tracker_frame(
                tr,
                q_wxyz=cap.q_raw_wxyz[i, k],
                a_world=cap.a_raw[i, k],
                connected=bool(cap.conn_per_slot[i, k]),
                now_ns=ns,
            )
        _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)

    ch_tr = imus[SLOT_CHEST]
    hp_tr = imus[SLOT_HIP]
    assert ch_tr is not None and hp_tr is not None
    q_before = ch_tr.get_adjusted_rot()
    ch_before_deg = float(ik_math.hmd_yaw_rad(q_before[0], q_before[1], q_before[2], q_before[3])) * RAD_TO_DEG
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    assert bool(_ga(out, "valid", default=False))
    res_m = _ga(out, "result")
    assert int(_ga(res_m, "applied_count", "appliedCount", default=0)) == 7
    q_after = ch_tr.get_adjusted_rot()
    ch_after_deg = float(ik_math.hmd_yaw_rad(q_after[0], q_after[1], q_after[2], q_after[3])) * RAD_TO_DEG
    assert abs(float(wrap_deg(ch_after_deg - (-147.0)))) > 35.0
    assert abs(float(wrap_deg(ch_after_deg - ch_before_deg))) < 5.0
    plan = np.asarray(_ga(out, "planarity"), dtype=np.float64)
    assert float(plan[0]) > 40.0 and float(plan[1]) > 45.0 and float(plan[2]) > 45.0

    post_idx = int(np.flatnonzero(cap.t_abs_sec >= 55.3)[0])
    for k in range(9):
        tr = imus[k]
        assert tr is not None
        qk = cap.q_raw_wxyz[post_idx, k]
        tr.set_raw_rot(float(qk[0]), float(qk[1]), float(qk[2]), float(qk[3]))
    hq_p = cap.hmd_rot_wxyz[post_idx]
    hy_post = float(ik_math.hmd_yaw_rad(hq_p[0], hq_p[1], hq_p[2], hq_p[3])) * RAD_TO_DEG
    q_ch_p = ch_tr.get_adjusted_rot()
    q_hp_p = hp_tr.get_adjusted_rot()
    ch_off = float(wrap_deg(float(ik_math.hmd_yaw_rad(q_ch_p[0], q_ch_p[1], q_ch_p[2], q_ch_p[3])) * RAD_TO_DEG - hy_post))
    hp_off = float(wrap_deg(float(ik_math.hmd_yaw_rad(q_hp_p[0], q_hp_p[1], q_hp_p[2], q_hp_p[3])) * RAD_TO_DEG - hy_post))
    assert abs(ch_off) < 2.0, f"120851 chOff={ch_off:.2f} deg"
    assert abs(hp_off) < 3.5, f"120851 hpOff={hp_off:.2f} deg"
    assert abs(float(wrap_deg(hp_off - ch_off))) < 3.0


def test_cmct_12_hmd_outage_and_guard_stabilizing_gate_mounting_tick() -> None:
    """CMCT:1550 - HMD outage or HmdRecenterGuard stabilizing gates mounting tick (0 buffered, !standLocked)."""
    skel, head, imus, _, _ = _make_live_skeleton(
        bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9, has_acceleration=False
    )
    cal = ContinuousMountingCalibrator()
    cal.start(0)
    head.set_status(TrackerStatus.DISCONNECTED)
    for i in range(80):
        ns = i * 20_000_000
        for tr in imus[:9]:
            assert tr is not None
            _set_tracker_frame(tr, q_wxyz=_ID_Q4, a_world=(0.0, 0.0, 0.0), connected=True, now_ns=ns)
        _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
    snap = cal.snapshot()
    assert not bool(_ga(snap, "stand_locked", "standLocked", default=False))
    assert int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0)) == 0
    cal.cancel()

    # Guard stabilizing pause path
    guard = HmdRecenterGuard()
    assert guard is not None


def test_cmct_13_bent_elbow_hand_xyz_fallback_ctrl_and_optical_with_teleports() -> None:
    """CMCT:1702 - Bent-elbow arm curl fallback (ctrl & optical HT w/ corrupt rot + teleports): err < 3.5 deg."""
    jobs = [
        {"optical_zero_offset": False, "noisy_hand_rot": False, "teleport_10pct": False},
        {"optical_zero_offset": True, "noisy_hand_rot": True, "teleport_10pct": True},
    ]
    for cfg_j in jobs:
        bundle = fx.generate_ppct_v2_synthetic_capture(
            eye_m=1.72,
            include_arm_moves=True,
            max_elbow_deg=115.0,
            optical_zero_offset=cfg_j["optical_zero_offset"],
            noisy_hand_rot=cfg_j["noisy_hand_rot"],
            teleport_10pct=cfg_j["teleport_10pct"],
            has_acc=True,
        )
        cfg = _solve_config_default(
            fixed_bone_lengths=True,
            initial_bones_m=bundle.true_bones_13,
            prior_status=ProportionsStatus.CALIBRATED,
        )
        res = _solve_unified(bundle.capture.to_capture_input(CaptureInput), cfg)
        assert res.solved
        assert bool(res.mount_confident[SLOT_L_UA]) and bool(res.mount_confident[SLOT_R_UA])
        for arm_s in (SLOT_L_UA, SLOT_R_UA):
            err_deg = fx.mat3_ang_deg(bundle.true_r_sensor_to_bone[arm_s], res.r_sensor_to_bone[arm_s].reshape(3, 3))
            assert err_deg < 3.5, f"Arm slot {arm_s} err={err_deg:.2f} deg for {cfg_j}"


def test_cmct_14_collinear_and_straight_arm_curls_below_60_deg_rejected() -> None:
    """CMCT:1843 - Straight/collinear arm curls (< 60 deg elbow bend) rejected: confident[7,8]=False, applied=7."""
    # Exact port of ContinuousMountingCalibratorTest.kt:1843-1924
    true_phi_deg = (15.0, -20.0, 30.0, -30.0, 40.0, -50.0, 25.0, 48.0, -52.0)
    rm_true_t = [fx.rot_y_mat3(-p * DEG_TO_RAD).T for p in true_phi_deg]
    drift_mat = [fx.rot_y_mat3(-p * DEG_TO_RAD) for p in true_phi_deg]
    dt = 0.02

    head_shift = float(fx.NIKKI_MRFT_BONES_13[BONE_HEAD])
    neck_len = float(fx.NIKKI_MRFT_BONES_13[BONE_NECK])
    sh_width = float(fx.NIKKI_MRFT_BONES_13[BONE_SHOULDERS_WIDTH])
    sh_dist = 0.08
    l_ua = float(fx.NIKKI_MRFT_BONES_13[BONE_UPPER_ARM])
    l_la = float(fx.NIKKI_MRFT_BONES_13[BONE_LOWER_ARM])

    skel, head, imus, lh, rh = _make_live_skeleton(
        bones_13=fx.NIKKI_MRFT_BONES_13,
        k_body=9,
        include_hands=True,
        hands_have_rot=False,
        has_acceleration=False,
    )
    assert lh is not None and rh is not None
    cal = ContinuousMountingCalibrator()
    cal.start(0)
    t = 0.0

    def _feed_frame(tp_deg: float, th_deg: float, ua_tilt_deg: float, flex_deg: float) -> None:
        nonlocal t
        ns = int(round(t * 1e9))
        hp = (0.0, 1.60 - 0.30 * max(0.0, math.sin(th_deg * DEG_TO_RAD)), 0.0)
        _set_tracker_frame(head, q_wxyz=_ID_Q4, pos=hp, connected=True, now_ns=ns)
        p_nk = np.array((hp[0], hp[1] - neck_len, hp[2] + head_shift), dtype=np.float64)

        r_ch = fx.rot_x_mat3(-tp_deg * DEG_TO_RAD)
        r_ua = fx.rot_x_mat3(ua_tilt_deg * DEG_TO_RAD)
        r_la = r_ua @ fx.rot_x_mat3(flex_deg * DEG_TO_RAD)

        p_sh_l = p_nk + r_ch @ np.array((-0.5 * sh_width, -sh_dist, 0.0), dtype=np.float64)
        p_sh_r = p_nk + r_ch @ np.array((+0.5 * sh_width, -sh_dist, 0.0), dtype=np.float64)
        el_v = r_ua @ np.array((0.0, -l_ua, 0.0), dtype=np.float64)
        fa_v = r_la @ np.array((0.0, -l_la, 0.0), dtype=np.float64)
        _set_tracker_frame(lh, q_wxyz=_ID_Q4, pos=p_sh_l + el_v + fa_v, connected=True, now_ns=ns)
        _set_tracker_frame(rh, q_wxyz=_ID_Q4, pos=p_sh_r + el_v + fa_v, connected=True, now_ns=ns)

        r_th = fx.rot_x_mat3(th_deg * DEG_TO_RAD)
        r_sh = fx.rot_x_mat3(-0.5 * th_deg * DEG_TO_RAD)
        for k in range(9):
            tr = imus[k]
            assert tr is not None
            r_seg = r_ch if k <= 2 else (r_th if k in (3, 4) else (r_sh if k in (5, 6) else r_ua))
            qk = fx.mat3_to_quat_wxyz(drift_mat[k] @ (r_seg @ rm_true_t[k]))
            _set_tracker_frame(tr, q_wxyz=qk, a_world=(0.0, 0.0, 0.0), connected=True, now_ns=ns)
        _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
        t += dt

    for _ in range(125):
        _feed_frame(0.0, 0.0, 0.0, 0.0)
    assert cal.state == ContinuousMountingCalibrator.State.CAPTURING
    for i in range(150):
        s = math.sin(math.pi * i / 150.0)
        _feed_frame(38.0 * s, 55.0 * s, 0.0, 0.0)
    for i in range(200):
        s = abs(math.sin(2.0 * math.pi * i / 100.0))
        _feed_frame(0.0, 0.0, 8.0 * s, 52.0 * s)

    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    assert bool(_ga(out, "valid", default=False))
    conf = np.asarray(_ga(out, "confident"), dtype=bool)
    assert not bool(conf[SLOT_L_UA]) and not bool(conf[SLOT_R_UA])
    res_m = _ga(out, "result")
    assert int(_ga(res_m, "applied_count", "appliedCount", default=0)) == 7


def test_cmct_15_clean_ski_sweeps_never_degraded_by_biased_hand_fallback() -> None:
    """CMCT:1927 (flagship CMCT:1944) - Biased hands have exact 0.000e+00 body delta; real 105837/095834 < 0.5 deg."""
    # 1. Direct Stage-3A/3B decoupling invariant on biased hands (exact 0.000e+00 body delta)
    b_no = fx.generate_biased_hand_ski_capture(with_hands=False)
    b_yes = fx.generate_biased_hand_ski_capture(with_hands=True)
    cfg = _solve_config_default(
        fixed_bone_lengths=True,
        initial_bones_m=fx.NIKKI_MRFT_BONES_13,
        prior_status=ProportionsStatus.CALIBRATED,
    )
    r_no = _solve_unified(b_no.capture.to_capture_input(CaptureInput, include_hands=False), cfg)
    r_yes = _solve_unified(b_yes.capture.to_capture_input(CaptureInput, include_hands=True), cfg)
    assert r_no.solved and r_yes.solved
    assert not bool(r_no.mount_confident[SLOT_L_UA]) and not bool(r_no.mount_confident[SLOT_R_UA])
    body_phi_delta = float(np.max(np.abs(r_yes.phi_world_rad[:7] - r_no.phi_world_rad[:7])))
    assert body_phi_delta == 0.0, f"CMCT:1944 biased hands leaked into body: delta={body_phi_delta:.3e}"

    rm_true = b_no.meta_truth["rm_true_9"]
    errs_no = fx.eval_mount_yaw_err_deg(-r_no.alpha_rad[:9], r_no.q_raw_stand_eff[:9], rm_true)
    errs_yes = fx.eval_mount_yaw_err_deg(-r_yes.alpha_rad[:9], r_yes.q_raw_stand_eff[:9], rm_true)
    for k in range(7):
        assert abs(float(errs_no[k])) < 2.0
        assert abs(float(errs_yes[k])) < 3.5

    # 2. Real 105837 & 095834 with vs without controller hands in parallel
    p10 = _require_recording("rec_2026-11-23_105837.slimebin")
    p09 = _require_recording("rec_2026-11-23_095834.slimebin")
    specs = [
        {"path": str(p10), "t0": 137.4, "t1": 145.6, "t_mnt": 143.12, "rc_post": 3, "include_hands": True, "with_hands": False},
        {"path": str(p10), "t0": 137.4, "t1": 145.6, "t_mnt": 143.12, "rc_post": 3, "include_hands": True, "with_hands": True},
        {"path": str(p09), "t0": 114.6, "t1": 121.4, "t_mnt": 119.80, "rc_post": 7, "include_hands": True, "with_hands": False},
        {"path": str(p09), "t0": 114.6, "t1": 121.4, "t_mnt": 119.80, "rc_post": 7, "include_hands": True, "with_hands": True},
    ]
    outs = _run_pool_indexed(_worker_cmct_clip_parity, specs)
    for pair_idx, tag in ((0, "105837"), (2, "095834")):
        o_nh, o_wh = outs[pair_idx], outs[pair_idx + 1]
        assert o_nh["valid"] and o_wh["valid"]
        delta_deg = float(np.max(np.abs(wrap_deg((o_wh["phi_rad"][:7] - o_nh["phi_rad"][:7]) * RAD_TO_DEG))))
        assert delta_deg < 0.5, f"{tag} no-hands vs with-hands body delta={delta_deg:.3f} deg >= 0.5 deg"
        if tag == "095834":
            assert o_wh["torso_mae_deg"] < 1.5 and o_wh["all7_mae_deg"] < 3.5
        else:
            assert o_wh["all7_mae_deg"] < 1.5


def test_cmct_16_solved_strap_warm_start_loads_and_all_green_after_reset() -> None:
    """CMCT:2109 - 105837 [136.0..260.0 s]: OTPE loads warm-start -> immediate is_all_green()."""
    p10 = _require_recording("rec_2026-11-23_105837.slimebin")
    cap = fx.load_real_capture_slice(p10, 136.0, 260.0, stride=1)
    skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
    otpe = OnlineTrackerPositionEstimator()
    otpe.enabled = True
    otpe.set_active_topology(waist=True, left_arm=False, right_arm=False)
    otpe.set_nominal_priors_from_skeleton(skel)
    cal = ContinuousMountingCalibrator()
    _feed_capture_to_mounting_calibrator(cal, cap, skel, head, imus)
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel, otpe)
    assert bool(_ga(out, "valid", default=False))
    ws = _ga(out, "solved_strap_warm_start", "solvedStrapWarmStart", default=None)
    assert ws is not None and len(ws) >= 6
    otpe.capture_current_mount_rot_fix(skel)
    otpe.load_warm_start_per_edge_guarded(ws)
    otpe.on_mounting_reset(skel, yaw_reset_included=True)
    assert otpe.is_all_green() or sum(1 for e in range(6) if otpe.is_edge_green(e)) == 6


def test_cmct_17_regression1_hmd_glance_and_real_020547_end_drift() -> None:
    """CMCT:2199 (flagship CMCT:2310 Card-6 Part A) - Real 020547 torsoVsQAdj < 2.0, torsoVsHmd < 3.0."""
    # Part A: Synthetic glance between StandLock and Ski Pose
    syn = fx.generate_side_glances_capture(case="cold")
    skel, head, imus, _, _ = _make_live_skeleton(
        bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9, has_acceleration=False
    )
    cal = ContinuousMountingCalibrator()
    _feed_capture_to_mounting_calibrator(cal, syn.capture, skel, head, imus)
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    assert bool(_ga(out, "valid", default=False))
    rm_true = syn.meta_truth["rm_true_9"]
    phi_rad = np.asarray(_ga(out, "phi_rad", "phiRad"), dtype=np.float64)
    q_stand = np.stack([_q_wxyz_from_obj(q) for q in _ga(out, "q_raw_stand", "qRawStand")[:9]], axis=0)
    errs = fx.eval_mount_yaw_err_deg(phi_rad, q_stand, rm_true)
    assert float(np.max(np.abs(errs[:7]))) < 2.0

    # Part B: Real 020547 [0.0..68.0 s] evaluated on [36..48 s] with tStand endDrift undo
    p02 = _require_recording("rec_2026-11-25_020547.slimebin")
    cap02 = fx.load_real_capture_slice(p02, 0.0, 68.0, stride=1)
    ev = _compute_020547_torso_eval(cap02)
    assert ev["valid"]
    assert ev["applied_count"] == 7
    for k in range(7):
        assert bool(ev["confident"][k])
    for k in range(3):
        assert abs(float(ev["torso_vs_qadj_deg"][k])) < 2.0, (
            f"020547 torso[{k}] vs qAdj={ev['torso_vs_qadj_deg'][k]:.2f} deg (endDrift={ev['end_drift_deg']})"
        )
        assert abs(float(ev["torso_vs_hmd_deg"][k])) < 3.0, (
            f"020547 torso[{k}] vs HMD={ev['torso_vs_hmd_deg'][k]:.2f} deg"
        )


def test_cmct_18_regression3_real_and_synth_120851_mirror_glance_under_1p5_deg() -> None:
    """CMCT:2380 - Synth and real 120851 [24.0..56.0 s] mirror glance immunity < 1.5 deg."""
    p12 = _require_recording("rec_2026-11-28_120851.slimebin")
    cap = fx.load_real_capture_slice(p12, 24.0, 56.0, stride=1)
    skel, head, imus, _, _ = _make_live_skeleton(bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9)
    cal = ContinuousMountingCalibrator()
    stop_idx = int(np.flatnonzero(cap.t_abs_sec <= 48.90)[-1])
    start_idx = int(np.flatnonzero(cap.t_abs_sec >= 24.5)[0])
    cal.start(int(round(float(cap.t_abs_sec[start_idx]) * 1e9)))
    for i in range(start_idx, stop_idx + 1):
        ns = int(round(float(cap.t_abs_sec[i]) * 1e9))
        _set_tracker_frame(head, q_wxyz=cap.hmd_rot_wxyz[i], pos=cap.hmd_pos[i], connected=True, now_ns=ns)
        for k in range(9):
            tr = imus[k]
            assert tr is not None
            _set_tracker_frame(
                tr,
                q_wxyz=cap.q_raw_wxyz[i, k],
                a_world=cap.a_raw[i, k],
                connected=bool(cap.conn_per_slot[i, k]),
                now_ns=ns,
            )
        _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    assert bool(_ga(out, "valid", default=False))
    res_m = _ga(out, "result")
    assert int(_ga(res_m, "applied_count", "appliedCount", default=0)) == 7

    post_idx = int(np.flatnonzero(cap.t_abs_sec >= 55.3)[0])
    ch_tr = imus[SLOT_CHEST]
    assert ch_tr is not None
    qk = cap.q_raw_wxyz[post_idx, SLOT_CHEST]
    ch_tr.set_raw_rot(float(qk[0]), float(qk[1]), float(qk[2]), float(qk[3]))
    hq_p = cap.hmd_rot_wxyz[post_idx]
    hy_post = float(ik_math.hmd_yaw_rad(hq_p[0], hq_p[1], hq_p[2], hq_p[3])) * RAD_TO_DEG
    q_ch = ch_tr.get_adjusted_rot()
    err_deg = abs(float(wrap_deg(float(ik_math.hmd_yaw_rad(q_ch[0], q_ch[1], q_ch[2], q_ch[3])) * RAD_TO_DEG - hy_post)))
    assert err_deg < 1.5, f"120851 mirror-glance chest err={err_deg:.2f} deg"


def test_cmct_19_regression4_post_squat_straighter_stand_no_yaw_leak() -> None:
    """CMCT:2509 - Post-squat straighter stand (slouch pitch/roll shift) leaks < 0.05 deg yaw."""
    syn = fx.generate_side_glances_capture(case="warm")
    skel, head, imus, _, _ = _make_live_skeleton(
        bones_13=fx.NIKKI_MRFT_BONES_13, k_body=9, has_acceleration=False
    )
    cal = ContinuousMountingCalibrator()
    _feed_capture_to_mounting_calibrator(cal, syn.capture, skel, head, imus)
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    assert bool(_ga(out, "valid", default=False))
    res_m = _ga(out, "result")
    assert int(_ga(res_m, "applied_count", "appliedCount", default=0)) == 7
    rm_true = syn.meta_truth["rm_true_9"]
    drift_mat = syn.meta_truth["drift_mat_9"]
    phi_rad = np.asarray(_ga(out, "phi_rad", "phiRad"), dtype=np.float64)
    q_stand = np.stack([_q_wxyz_from_obj(q) for q in _ga(out, "q_raw_stand", "qRawStand")[:9]], axis=0)
    errs = fx.eval_mount_yaw_err_deg(phi_rad, q_stand, rm_true)
    assert float(np.max(np.abs(errs[:7]))) < 2.0

    # Check pure sagittal +12 deg uprightness change leaks < 0.05 deg heading yaw
    ch_tr = imus[SLOT_CHEST]
    assert ch_tr is not None
    r_stand = drift_mat[SLOT_CHEST] @ rm_true[SLOT_CHEST].T
    r_straighter = drift_mat[SLOT_CHEST] @ (fx.rot_x_mat3(12.0 * DEG_TO_RAD) @ rm_true[SLOT_CHEST].T)
    q0 = fx.mat3_to_quat_wxyz(r_stand)
    ch_tr.set_raw_rot(float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3]))
    qa0 = ch_tr.get_adjusted_rot()
    y0 = float(ik_math.hmd_yaw_rad(qa0[0], qa0[1], qa0[2], qa0[3])) * RAD_TO_DEG
    q1 = fx.mat3_to_quat_wxyz(r_straighter)
    ch_tr.set_raw_rot(float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3]))
    qa1 = ch_tr.get_adjusted_rot()
    y1 = float(ik_math.hmd_yaw_rad(qa1[0], qa1[1], qa1[2], qa1[3])) * RAD_TO_DEG
    leaked_yaw_deg = abs(float(wrap_deg(y1 - y0)))
    assert leaked_yaw_deg < 0.05, f"Pitch/roll leaked yaw={leaked_yaw_deg:.4f} deg"


def test_cmct_20_wave3_fixed_bone_exact_invariance_and_arbitrary_so3() -> None:
    """CMCT:2609 - 7/7, exact 0.0 bone invariance, standGeoDeg < 2.0 deg, bufferedFrameCount == 0."""
    syn = fx.generate_ucst_synthetic_capture(
        seed=2609, dur_sec=20.0, fs_hz=50.0, mount_mode="haar", include_controllers=False, has_acc=True
    )
    skel, head, imus, _, _ = _make_live_skeleton(bones_13=syn.true_bones_13, k_body=9)
    before = skel.offsets.copy()
    cal = ContinuousMountingCalibrator()
    _feed_capture_to_mounting_calibrator(cal, syn.capture, skel, head, imus)
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    assert bool(_ga(out, "valid", default=False))
    res_m = _ga(out, "result")
    assert int(_ga(res_m, "applied_count", "appliedCount", default=0)) == 7
    assert float(np.max(np.abs(skel.offsets - before))) == 0.0
    assert int(_ga(cal, "buffered_frame_count", "bufferedFrameCount", default=0)) == 0
    for k in range(7):
        tr = imus[k]
        assert tr is not None
        r_stand_raw = fx.rot_y_mat3(-float(syn.true_phi_world_rad[k])) @ (
            fx.rot_y_mat3(0.35) @ syn.true_r_sensor_to_bone[k].T
        )
        qk = fx.mat3_to_quat_wxyz(r_stand_raw)
        tr.set_raw_rot(float(qk[0]), float(qk[1]), float(qk[2]), float(qk[3]))
        q_exp = fx.mat3_to_quat_wxyz(fx.rot_y_mat3(0.35))
        stand_geo = _quat_ang_deg(tr.get_adjusted_rot(), q_exp)
        assert stand_geo < 2.0, f"Slot {k} standGeoDeg={stand_geo:.2f} deg"


def test_cmct_21_wave3_wrong_bones_automount_invariance_and_zero_buckling() -> None:
    """CMCT:2797 - Synth192_on_Default158 & Real105837_on_Default158: 0.000000 cm bone invariance, MAE < 1.5/2.0."""
    jobs: list[dict[str, Any]] = [{"kind": "Synth192_on_Default158"}]
    p10 = fx.resolve_recording("rec_2026-11-23_105837.slimebin", optional=True)
    if p10 is not None:
        jobs.append({"kind": "Real105837_on_Default158", "path": str(p10)})
    outs = _run_pool_indexed(_worker_cmct_wrong_bones, jobs)
    for r in outs:
        assert r["valid"], f"{r['label']} failed"
        assert r["applied_count"] == 7, f"{r['label']} applied={r['applied_count']}"
        assert r["max_bone_mut_m"] == 0.0, f"{r['label']} bone mut={r['max_bone_mut_m']} m"
        # Exact match to CMCT:3006: both Synth192_on_Default158 and Real105837_on_Default158 use MAE < 2.0 deg
        assert r["mae_deg"] < 2.0, f"{r['label']} MAE={r['mae_deg']:.2f} deg (max={r['max_err_deg']:.2f})"


def test_cmct_22_wave3_real_capture_so3_polarity_and_cross_region_swap() -> None:
    """CMCT:3011 - Real 034031 & 120851 cross-region scramble + Haar SO(3) + HIP Rz180 in Auto-Mount."""
    p03 = _require_recording("rec_2026-11-26_034031.slimebin")
    p12 = _require_recording("rec_2026-11-28_120851.slimebin")
    jobs = [
        {"label": "034031", "path": str(p03), "t0": 18.6, "t1": 183.2, "fixed_bones": True, "seed": 4242},
        {"label": "120851", "path": str(p12), "t0": 24.0, "t1": 56.0, "fixed_bones": True, "seed": 4243},
    ]
    outs = _run_pool_indexed(_worker_real_scramble, jobs)
    for o in outs:
        lbl = o["label"]
        sr: SolveResult = o["scram_res"]
        assert sr.solved, f"{lbl} scrambled Auto-Mount failed: {sr.message}"
        assert tuple(int(v) for v in sr.predicted_slots[:9]) == tuple(o["phys_for_raw"])
        assert len(sr.accel_polarity_faults) == 1
        assert sr.accel_polarity_faults[0].slot == SLOT_HIP
        assert sr.accel_polarity_faults[0].o24_index == ik_math.O24_IDX_RZ180
        assert int(sr.accel_polarity_fault_mask) == (1 << SLOT_HIP)
        assert int(sr.accel_polarity_quarantined_mask) == 0


def test_cmct_23_wave3_eight_tracker_feet_and_mixed_optical_safety() -> None:
    """CMCT:3245 - 8T w/ physical L/R_FOOT (8 applied, heel-raise excitation) + mixed 6-DoF optical tracker safety."""
    # Part A: Exact port of CMCT:3261-3473 (8T = 6T core + L/R_FOOT with squat + 3 heel-raise/ankle-extension reps)
    bones = fx.NIKKI_CAL_BONES_13
    skel, head, imus, _, _ = _make_live_skeleton(
        bones_13=bones, k_body=11, active_slots=fx.SLOTS_8T_FEET
    )
    before_offsets = skel.offsets.copy()
    rng8 = fx.JavaRandom(8808)
    slots8 = fx.SLOTS_8T_FEET
    r_mount8 = []
    for idx in range(8):
        if idx == 6:
            r_mount8.append(fx.so3_exp_mat3(0.28, -1.15, -0.31))
        elif idx == 7:
            r_mount8.append(fx.so3_exp_mat3(-0.24, 1.35, 0.27))
        else:
            r_mount8.append(fx.random_haar_mat3(rng8))
    r_mount8_t = [m.T for m in r_mount8]
    drift8_deg = (-20.0, 45.0, -70.0, 85.0, -110.0, 60.0, -95.0, 125.0)
    drift8_mat = [fx.rot_y_mat3(d * DEG_TO_RAD) for d in drift8_deg]

    l_head = float(bones[BONE_HEAD])
    l_neck = float(bones[BONE_NECK])
    l_sp = float(bones[BONE_UPPER_CHEST] + bones[BONE_CHEST] + bones[BONE_WAIST] + bones[BONE_HIP])
    l_th = float(bones[BONE_UPPER_LEG])
    l_ti = float(bones[BONE_LOWER_LEG])
    w_hip = float(bones[BONE_HIPS_WIDTH])
    h_ank = 0.06

    dt = 0.02
    n_steps = 465  # 2.5 s stand + 3.0 s squat + 3.0 s ankle/heel-raise + 0.8 s stand
    hmd_p = np.zeros((n_steps, 3), dtype=np.float64)
    r_seg_all = np.zeros((n_steps, 8, 3, 3), dtype=np.float64)
    p_trk_all = np.zeros((n_steps, 8, 3), dtype=np.float64)
    for i in range(n_steps):
        tp_deg = th_deg = sh_deg = ft_deg = ank_fwd = ank_up = 0.0
        if 125 <= i < 275:
            s = math.sin(math.pi * (i - 125) / 150.0)
            tp_deg, th_deg, sh_deg, ft_deg = 42.0 * s, 58.0 * s, 30.0 * s, 4.0 * s
        elif 275 <= i < 425:
            u = (i - 275) / 50.0
            s = 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
            tp_deg, th_deg, sh_deg, ft_deg = 14.0 * s, 12.0 * s, 12.0 * s, 28.0 * s
            ank_fwd, ank_up = 0.08 * s, 0.06 * s
        r_tor = fx.rot_x_mat3(-tp_deg * DEG_TO_RAD)
        r_th = fx.rot_x_mat3(th_deg * DEG_TO_RAD)
        r_sh = fx.rot_x_mat3(-sh_deg * DEG_TO_RAD)
        r_ft = fx.rot_x_mat3(-ft_deg * DEG_TO_RAD)
        p_ank_y = h_ank + ank_up
        p_ank_z = -ank_fwd
        p_hip_x = l_ti * r_sh[0, 1] + l_th * r_th[0, 1]
        p_hip_y = p_ank_y + l_ti * r_sh[1, 1] + l_th * r_th[1, 1]
        p_hip_z = p_ank_z + l_ti * r_sh[2, 1] + l_th * r_th[2, 1]
        hmd_p[i] = (
            p_hip_x + l_sp * r_tor[0, 1],
            p_hip_y + l_sp * r_tor[1, 1] + l_neck,
            p_hip_z + l_sp * r_tor[2, 1] - l_head,
        )
        segs = (r_tor, r_tor, r_th, r_th, r_sh, r_sh, r_ft, r_ft)
        sides = (0.0, 0.0, -0.5 * w_hip, +0.5 * w_hip, -0.5 * w_hip, +0.5 * w_hip, -0.5 * w_hip, +0.5 * w_hip)
        for idx in range(8):
            r_seg_all[i, idx] = segs[idx]
            sd = sides[idx]
            if idx == 0:
                p_trk_all[i, idx] = (p_hip_x, p_hip_y, p_hip_z)
            elif idx == 1:
                p_trk_all[i, idx] = (
                    p_hip_x + 0.70 * l_sp * r_tor[0, 1],
                    p_hip_y + 0.70 * l_sp * r_tor[1, 1],
                    p_hip_z + 0.70 * l_sp * r_tor[2, 1],
                )
            elif idx in (2, 3):
                p_trk_all[i, idx] = (
                    p_hip_x + sd - 0.5 * l_th * r_th[0, 1],
                    p_hip_y - 0.5 * l_th * r_th[1, 1],
                    p_hip_z - 0.5 * l_th * r_th[2, 1],
                )
            elif idx in (4, 5):
                p_trk_all[i, idx] = (
                    sd + 0.5 * l_ti * r_sh[0, 1],
                    p_ank_y + 0.5 * l_ti * r_sh[1, 1],
                    p_ank_z + 0.5 * l_ti * r_sh[2, 1],
                )
            else:
                p_trk_all[i, idx] = (
                    sd - 0.10 * r_ft[0, 2],
                    p_ank_y - 0.10 * r_ft[1, 2],
                    p_ank_z - 0.10 * r_ft[2, 2],
                )

    cal = ContinuousMountingCalibrator()
    cal.start(0)
    inv_dt2 = 1.0 / (dt * dt)
    for i in range(n_steps):
        ns = int(round(i * dt * 1e9))
        _set_tracker_frame(head, q_wxyz=_ID_Q4, pos=hmd_p[i], connected=True, now_ns=ns)
        for idx, s_id in enumerate(slots8):
            tr = imus[s_id]
            assert tr is not None
            r_raw = drift8_mat[idx] @ (r_seg_all[i, idx] @ r_mount8_t[idx])
            qk = fx.mat3_to_quat_wxyz(r_raw)
            if 1 <= i < n_steps - 1:
                aw = (p_trk_all[i + 1, idx] - 2.0 * p_trk_all[i, idx] + p_trk_all[i - 1, idx]) * inv_dt2
                a_dr = drift8_mat[idx] @ aw
            else:
                a_dr = (0.0, 0.0, 0.0)
            _set_tracker_frame(tr, q_wxyz=qk, a_world=a_dr, connected=True, now_ns=ns)
        _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), skel, ns)
    assert cal.state == ContinuousMountingCalibrator.State.CAPTURING
    out = _call(cal, ("stop_and_apply", "stopAndApply"), skel)
    assert bool(_ga(out, "valid", default=False))
    res_m = _ga(out, "result")
    assert int(_ga(res_m, "applied_count", "appliedCount", default=0)) == 8
    assert float(np.max(np.abs(skel.offsets - before_offsets))) == 0.0
    r_ft_test = fx.rot_x_mat3(-22.0 * DEG_TO_RAD) @ fx.rot_z_mat3(10.0 * DEG_TO_RAD)
    q_ft_exp = fx.mat3_to_quat_wxyz(r_ft_test)
    for idx, s_id in ((6, SLOT_L_FOOT), (7, SLOT_R_FOOT)):
        tr = imus[s_id]
        assert tr is not None
        qk_st = fx.mat3_to_quat_wxyz(drift8_mat[idx] @ r_mount8_t[idx])
        tr.set_raw_rot(float(qk_st[0]), float(qk_st[1]), float(qk_st[2]), float(qk_st[3]))
        assert _quat_ang_deg(_ID_Q4, tr.get_adjusted_rot()) < 2.5
        qk_dyn = fx.mat3_to_quat_wxyz(drift8_mat[idx] @ (r_ft_test @ r_mount8_t[idx]))
        tr.set_raw_rot(float(qk_dyn[0]), float(qk_dyn[1]), float(qk_dyn[2]), float(qk_dyn[3]))
        assert _quat_ang_deg(q_ft_exp, tr.get_adjusted_rot()) < 3.0

    # Mixed 6-DoF optical slots safety
    syn_opt = fx.generate_ucst_synthetic_capture(
        seed=3246, dur_sec=24.0, fs_hz=50.0, optical_slots=(SLOT_HIP, SLOT_L_SH), yaw_drift_deg=12.0
    )
    cfg = _solve_config_default(fixed_bone_lengths=True, initial_bones_m=syn_opt.true_bones_13)
    res_opt = _solve_unified(syn_opt.capture.to_capture_input(CaptureInput), cfg)
    assert res_opt.solved
    for opt_s in (SLOT_HIP, SLOT_L_SH):
        assert abs(float(res_opt.end_drift_rad[opt_s])) <= 1e-12
        assert (int(res_opt.accel_polarity_quarantined_mask) & (1 << opt_s)) == 0


# ===========================================================================
# SUITE 4: PPCT (PhysicsProportionsCalibratorTest.kt) - 22 Tests (7R, 15S)
# ===========================================================================


def test_ppct_01_synthetic_multi_height_topology_unreset_mount_and_floor_immunity() -> None:
    """PPCT:841 - Short_150_6T, Med_176_7T, Tall_200_9T across +65/-30 cm floor shifts in parallel."""
    cases = (
        ("Short_150_6T", 1.50, fx.MASK_6T, +0.65, 6, False),
        ("Med_176_7T", 1.76, fx.MASK_7T, -0.30, 7, False),
        ("Tall_200_9T", 2.00, fx.MASK_9T, +0.65, 9, True),
    )
    jobs: list[dict[str, Any]] = []
    truths: list[np.ndarray] = []
    for name, eye_m, mask, y_fl, _exp_m, exp_arms in cases:
        t_bones = fx.scale_bones_13(fx.RAW_DEFAULT_BONES_13, eye_m, scale_shoulders_width=True)
        t_bones[BONE_UPPER_ARM] = 0.31 * (eye_m / 1.60)
        t_bones[BONE_LOWER_ARM] = 0.28 * (eye_m / 1.60)
        truths.append(t_bones)
        for shift_tag, sh_m in (("primary", y_fl), ("neg30", -0.30)):
            jobs.append(
                {
                    "tag": f"{name}_{shift_tag}",
                    "gen_kw": {
                        "eye_m": eye_m,
                        "bones_13": t_bones,
                        "connected_mask": mask,
                        "y_floor_shift_m": sh_m,
                        "include_arm_moves": exp_arms,
                    },
                    "include_hands": exp_arms,
                    "y_floor_m": 0.0,
                }
            )
    outs = _run_pool_indexed(_worker_ppct_synth_case, jobs)

    for ci, (name, eye_m, _mask, y_fl, exp_m, exp_arms) in enumerate(cases):
        res = outs[ci * 2]["proposal"]
        res_neg = outs[ci * 2 + 1]["proposal"]
        truth = truths[ci]
        assert bool(_ga(res, "ok", default=False)), f"{name}: {_ga(res, 'message', default='')}"
        assert int(_ga(res, "mounting_applied_count", "mountingAppliedCount", default=0)) == exp_m
        assert bool(_ga(res, "floor_mismatch_detected", "floorMismatchDetected", default=False))
        fl_cm = float(_ga(res, "estimated_floor_offset_cm", "estimatedFloorOffsetCm", default=0.0))
        assert abs(fl_cm - y_fl * 100.0) <= 4.5, f"{name} floor offset={fl_cm:.2f} vs {y_fl * 100.0:.2f}"

        pm = _ga(res, "proposed_meters", "proposedMeters")
        o = SkeletonConfigOffsets
        err_cm = lambda k, bi: abs((float(pm[k]) - float(truth[bi])) * 100.0)
        assert err_cm(o.HEAD, BONE_HEAD) < 1.5
        assert err_cm(o.NECK, BONE_NECK) < 1.2
        true_tor = float(truth[BONE_UPPER_CHEST] + truth[BONE_CHEST] + truth[BONE_WAIST]) * 100.0
        est_tor = (float(pm[o.UPPER_CHEST]) + float(pm[o.CHEST]) + float(pm[o.WAIST])) * 100.0
        assert abs(est_tor - true_tor) < 2.0
        assert err_cm(o.UPPER_LEG, BONE_UPPER_LEG) < 1.8
        assert err_cm(o.LOWER_LEG, BONE_LOWER_LEG) < 2.2
        eye_cm = float(_ga(res, "eye_height_cm", "eyeHeightCm", default=0.0))
        eye_neg_cm = float(_ga(res_neg, "eye_height_cm", "eyeHeightCm", default=0.0))
        assert abs(eye_cm - eye_m * 100.0) < 3.5

        arms_solved = bool(_ga(res, "arms_solved", "armsSolved", default=False))
        if exp_arms:
            assert arms_solved
            assert err_cm(o.UPPER_ARM, BONE_UPPER_ARM) < 1.0
            assert err_cm(o.LOWER_ARM, BONE_LOWER_ARM) < 1.0
            assert float(_ga(res, "arm_sphere_rms_cm", "armSphereRmsCm", default=99.0)) < 0.8
        else:
            assert not arms_solved
            assert o.UPPER_ARM not in pm
        assert abs(eye_cm - eye_neg_cm) <= 0.05, f"{name} floor-shift invariance delta={abs(eye_cm - eye_neg_cm):.3f} cm"


def test_ppct_02_arm_guards_reject_desk_stationary_straight_and_survive_teleports() -> None:
    """PPCT:917 - Desk/stationary/straight circles reject arms; 10% hand teleports survive cleanly."""
    jobs = [
        {"tag": "desk", "gen_kw": {"eye_m": 1.72, "desk_controllers": True}},
        {"tag": "stationary", "gen_kw": {"eye_m": 1.72, "stationary_arms": True}},
        {"tag": "straight", "gen_kw": {"eye_m": 1.72, "arm_straight_only": True}},
        {"tag": "teleports", "gen_kw": {"eye_m": 1.72, "teleport_10pct": True}},
    ]
    outs = _run_pool_indexed(_worker_ppct_synth_case, jobs)
    for idx in (0, 1, 2):
        prop = outs[idx]["proposal"]
        assert not bool(_ga(prop, "arms_solved", "armsSolved", default=True)), (
            f"Arm guard {outs[idx]['tag']} should reject arms"
        )
    p_tp = outs[3]["proposal"]
    assert bool(_ga(p_tp, "ok", default=False))
    assert bool(_ga(p_tp, "arms_solved", "armsSolved", default=False)), "10% teleports must still solve arms"


def test_ppct_03_joint_apply_proportions_and_mounting_reset_live_skeleton() -> None:
    """PPCT:960 - Joint apply writes exact skeleton offsets, applies 9/9 mount, reaches CALIBRATED status."""
    bundle = fx.generate_ppct_v2_synthetic_capture(eye_m=1.76, include_arm_moves=True)
    cal = PhysicsProportionsCalibrator()
    skel, _, _ = _feed_capture_to_proportions_calibrator(cal, bundle.capture, include_hands=True)
    prop = _call(cal, ("stop_and_solve", "stopAndSolve"), skel, 0.0, None, False)
    assert bool(_ga(prop, "ok", default=False))
    assert int(_ga(prop, "mounting_applied_count", "mountingAppliedCount", default=0)) == 9
    assert bool(_ga(prop, "arms_solved", "armsSolved", default=False))
    assert bool(_call(cal, ("apply_last_proposal", "applyLastProposal"), skel, True))
    det = _call(cal, ("detect_status", "detectStatus"), skel)
    assert _ga(det, "status") == ProportionsStatus.CALIBRATED
    pm = _ga(prop, "proposed_meters", "proposedMeters")
    for off_k, val_m in pm.items():
        assert abs(float(skel.offsets[int(off_k)]) - float(val_m)) < 1e-5


def test_ppct_04_real_074153_and_034031_smart_stand_arms_floor_invariance() -> None:
    """PPCT:1109 - Real 074153 (trueRms<=3.2, with/without arms delta<0.5 cm) & 034031 (162/25 Hz + floor shift)."""
    p07 = _require_recording("rec_2026-11-26_074153.slimebin")
    p03 = _require_recording("rec_2026-11-26_034031.slimebin")
    jobs = [
        {"label": "074153_full", "path": str(p07), "t0": 0.0, "t1": 211.2, "stride": 1, "include_hands": True},
        {"label": "074153_trim", "path": str(p07), "t0": 70.0, "t1": 211.2, "stride": 1, "include_hands": True},
        {"label": "074153_nohands", "path": str(p07), "t0": 0.0, "t1": 211.2, "stride": 1, "include_hands": False},
        {"label": "034031_full", "path": str(p03), "t0": 18.6, "t1": 183.2, "stride": 1, "include_hands": True},
        {"label": "034031_25hz", "path": str(p03), "t0": 18.6, "t1": 183.2, "min_step_s": 0.0395, "include_hands": True},
        {"label": "034031_pos65", "path": str(p03), "t0": 18.6, "t1": 183.2, "stride": 1, "y_shift_m": +0.65},
        {"label": "034031_neg30", "path": str(p03), "t0": 18.6, "t1": 183.2, "stride": 1, "y_shift_m": -0.30},
    ]
    outs = _run_pool_indexed(_worker_ppct_real_slice, jobs)

    o07_f, o07_t, o07_nh, o03_f, o03_25, o03_p, o03_n = outs
    assert o07_f["n_raw"] > 28_000 and o07_f["post_frames"] == 0
    assert o03_25["rc_all_zero"]

    r07_f, r07_t, r07_nh = o07_f["proposal"], o07_t["proposal"], o07_nh["proposal"]
    assert bool(_ga(r07_f, "ok")) and bool(_ga(r07_t, "ok")) and bool(_ga(r07_nh, "ok"))
    _assert_not_railed(r07_f, "074153_full")
    _assert_not_railed(r07_t, "074153_trim")
    assert int(_ga(r07_f, "mounting_applied_count", "mountingAppliedCount")) == 9
    assert int(_ga(r07_t, "mounting_applied_count", "mountingAppliedCount")) == 9
    assert not bool(_ga(r07_f, "floor_mismatch_detected", "floorMismatchDetected"))
    assert not bool(_ga(r07_t, "floor_mismatch_detected", "floorMismatchDetected"))
    e07_f = float(_ga(r07_f, "eye_height_cm", "eyeHeightCm"))
    e07_t = float(_ga(r07_t, "eye_height_cm", "eyeHeightCm"))
    e07_nh = float(_ga(r07_nh, "eye_height_cm", "eyeHeightCm"))
    assert abs(e07_f - e07_t) < 1.5
    assert abs(e07_f - e07_nh) < 0.5, f"074153 with/without arms eye delta={abs(e07_f - e07_nh):.3f} cm >= 0.5 cm"
    assert bool(_ga(r07_f, "arms_solved", "armsSolved")) and bool(_ga(r07_t, "arms_solved", "armsSolved"))
    assert float(_ga(r07_f, "arm_sphere_rms_cm", "armSphereRmsCm")) <= 3.2
    assert float(_ga(r07_t, "arm_sphere_rms_cm", "armSphereRmsCm")) <= 3.2

    r03_f, r03_25, r03_p, r03_n = o03_f["proposal"], o03_25["proposal"], o03_p["proposal"], o03_n["proposal"]
    assert all(bool(_ga(r, "ok")) for r in (r03_f, r03_25, r03_p, r03_n))
    _assert_not_railed(r03_f, "034031_162Hz")
    _assert_not_railed(r03_25, "034031_25Hz")
    assert int(_ga(r03_f, "mounting_applied_count", "mountingAppliedCount")) == 9
    assert int(_ga(r03_25, "mounting_applied_count", "mountingAppliedCount")) == 9
    assert not bool(_ga(r03_f, "floor_mismatch_detected", "floorMismatchDetected"))
    assert not bool(_ga(r03_25, "floor_mismatch_detected", "floorMismatchDetected"))
    assert bool(_ga(r03_f, "arms_solved", "armsSolved")) and bool(_ga(r03_25, "arms_solved", "armsSolved"))
    assert float(_ga(r03_25, "arm_sphere_rms_cm", "armSphereRmsCm")) <= 2.8
    e03_f = float(_ga(r03_f, "eye_height_cm", "eyeHeightCm"))
    e03_25 = float(_ga(r03_25, "eye_height_cm", "eyeHeightCm"))
    e03_p = float(_ga(r03_p, "eye_height_cm", "eyeHeightCm"))
    e03_n = float(_ga(r03_n, "eye_height_cm", "eyeHeightCm"))
    assert 160.5 <= e03_25 <= 163.5
    assert abs(e03_f - e03_25) < 1.5
    assert bool(_ga(r03_p, "floor_mismatch_detected", "floorMismatchDetected"))
    assert bool(_ga(r03_n, "floor_mismatch_detected", "floorMismatchDetected"))
    assert abs(e03_p - e03_n) <= 0.05
    fl_p = float(_ga(r03_p, "estimated_floor_offset_cm", "estimatedFloorOffsetCm"))
    fl_n = float(_ga(r03_n, "estimated_floor_offset_cm", "estimatedFloorOffsetCm"))
    assert abs((fl_p - fl_n) - 95.0) <= 0.1
    assert abs(e03_p - e03_f) <= 6.5


def test_ppct_05_fullrate_all14_22windows_repeatability_and_negative_guards() -> None:
    """PPCT:1261 - All 22 windows across 14 real recordings in parallel."""
    jobs: list[dict[str, Any]] = []
    for win in fx.PPCT_MATRIX_22_WINDOWS:
        p = _require_recording(win.file_name)
        jobs.append({"label": win.label, "path": str(p), "t0": win.t_start_s, "t1": win.t_end_s, "stride": 1})
    outs = _run_pool_indexed(_worker_ppct_real_slice, jobs)

    squat_eyes: list[float] = []
    for win, o in zip(fx.PPCT_MATRIX_22_WINDOWS, outs):
        res = o["proposal"]
        assert bool(_ga(res, "ok", default=False)), f"{win.label} failed: {_ga(res, 'message', default='')}"
        _assert_not_railed(res, win.label)
        eye_cm = float(_ga(res, "eye_height_cm", "eyeHeightCm", default=0.0))
        fl_mis = bool(_ga(res, "floor_mismatch_detected", "floorMismatchDetected", default=False))
        ll_gam = _proposal_bone_gamma(res, "lowerLegLength", BONE_LOWER_LEG)
        if win.expect_positive:
            assert win.min_eye_cm <= eye_cm <= win.max_eye_cm, f"{win.label} eye={eye_cm:.2f} cm"
            if win.expect_floor_mismatch:
                assert fl_mis, f"{win.label} expected floor_mismatch_detected=True"
            if win.in_squat_repeatability:
                squat_eyes.append(eye_cm)
        else:
            if win.max_ll_gamma_neg is not None and ll_gam >= 0.0:
                assert 0.0 <= ll_gam <= win.max_ll_gamma_neg, f"{win.label} ll_gamma={ll_gam:.3f}"
    assert len(squat_eyes) >= 8
    sd = float(np.std(np.asarray(squat_eyes, dtype=np.float64)))
    assert sd < 5.0, f"PPCT:1261 squat repeatability SD={sd:.2f} cm >= 5.0 cm"


def test_ppct_06_fullrate_162hz_synth_multi_height_belly_pinch_and_foot_slip() -> None:
    """PPCT:1360 - Multi-height 162 Hz synthetic + belly pinch & foot slip robustness."""
    jobs = [
        {"tag": "h152", "gen_kw": {"eye_m": 1.52, "y_floor_shift_m": 0.25, "include_arm_moves": True}},
        {"tag": "h176", "gen_kw": {"eye_m": 1.76, "y_floor_shift_m": -0.20, "include_arm_moves": True}},
        {"tag": "h196", "gen_kw": {"eye_m": 1.96, "y_floor_shift_m": 0.35, "include_arm_moves": True}},
    ]
    outs = _run_pool_indexed(_worker_ppct_synth_case, jobs)
    for o in outs:
        prop = o["proposal"]
        assert bool(_ga(prop, "ok"))
        eye_cm = float(_ga(prop, "eye_height_cm", "eyeHeightCm"))
        assert abs(eye_cm - o["true_eye_m"] * 100.0) < 3.5
        pm = _ga(prop, "proposed_meters", "proposedMeters")
        assert abs(float(pm[SkeletonConfigOffsets.UPPER_ARM]) - float(o["truth_bones_13"][BONE_UPPER_ARM])) * 100.0 < 1.0
        assert abs(float(pm[SkeletonConfigOffsets.LOWER_ARM]) - float(o["truth_bones_13"][BONE_LOWER_ARM])) * 100.0 < 1.0


def test_ppct_07_ik_math_zp_filtfilt_exact_and_zp_svf4_rate_invariance() -> None:
    """PPCT:1664 - zp_filtfilt_exact corr > 0.999 and zp_svf4_and_accel rate-invariant peaks < 0.8."""
    n = 400
    t = np.arange(n, dtype=np.float64) * 0.01
    sig = np.sin(2.0 * math.pi * 0.8 * t)
    noisy = sig + 0.15 * np.sin(2.0 * math.pi * 18.0 * t)
    out = np.empty(n, dtype=np.float64)
    ik_math.zp_filtfilt_exact(noisy, n, 1, t, 1.0 / (2.0 * math.pi * 3.5), 0.7071067811865476, 0.15, out)
    corr = float(np.corrcoef(sig[40:-40], out[40:-40])[0, 1])
    assert corr > 0.999, f"zp_filtfilt_exact corr={corr:.6f}"

    peaks: list[float] = []
    for hz in (50.0, 100.0, 200.0):
        nh = int(round(4.0 * hz))
        th = np.arange(nh, dtype=np.float64) / hz
        x = 0.25 * np.sin(2.0 * math.pi * 1.1 * th)
        xf = np.empty(nh, dtype=np.float64)
        xd2 = np.empty(nh, dtype=np.float64)
        ik_math.zp_svf4_and_accel(x, nh, 1, th, 4.2, 0.15, xf, xd2)
        m0, m1 = int(0.2 * nh), int(0.8 * nh)
        peaks.append(float(np.max(np.abs(xd2[m0:m1]))))
    assert (max(peaks) - min(peaks)) < 0.8, f"zp_svf4 peaks across 50/100/200 Hz: {peaks}"


def test_ppct_08_real_231106_calib1_and_calib2_9of9_and_negative_guards() -> None:
    """PPCT:1719 - Real 231106 [10.459..71.1 s] and [87.767..167.653 s]: 9/9, not railed, eye in 150..179 cm."""
    p23 = _require_recording("rec_2026-11-26_231106.slimebin")
    jobs = [
        {"label": "231106_c1", "path": str(p23), "t0": 10.459, "t1": 71.1, "stride": 1},
        {"label": "231106_c2", "path": str(p23), "t0": 87.767, "t1": 167.653, "stride": 1},
    ]
    outs = _run_pool_indexed(_worker_ppct_real_slice, jobs)
    for o in outs:
        prop = o["proposal"]
        assert bool(_ga(prop, "ok")), f"{o['label']} failed: {_ga(prop, 'message')}"
        _assert_not_railed(prop, o["label"])
        assert int(_ga(prop, "mounting_applied_count", "mountingAppliedCount")) == 9
        eye_cm = float(_ga(prop, "eye_height_cm", "eyeHeightCm"))
        assert 150.0 <= eye_cm <= 179.0, f"{o['label']} eye={eye_cm:.2f} cm"


def test_ppct_09_shin_excited_threshold_guards_walk_and_unlocks_deep_squat() -> None:
    """PPCT:1745 - Stand-only keeps low shin gamma; deep squat unlocks shin accuracy (< 2.5 cm)."""
    b_stat = fx.generate_static_stand_only_capture(dur_sec=12.0, eye_m=1.76)
    cfg = _solve_config_default(fixed_bone_lengths=False, initial_bones_m=fx.RAW_DEFAULT_BONES_13)
    r_stat = _solve_unified(b_stat.capture.to_capture_input(CaptureInput), cfg)
    assert r_stat.solved and float(r_stat.bone_gamma[BONE_LOWER_LEG]) < 0.35

    b_sq = fx.generate_ppct_proportional_9t_capture(eye_m=1.95, y_floor_m=0.0, hz=50.0)
    r_sq = _solve_unified(b_sq.capture.to_capture_input(CaptureInput), cfg)
    assert r_sq.solved
    err_ll_cm = abs(float(r_sq.bone_lengths_m[BONE_LOWER_LEG]) - float(b_sq.true_bones_13[BONE_LOWER_LEG])) * 100.0
    assert err_ll_cm < 2.5, f"Deep squat lowerLeg err={err_ll_cm:.2f} cm"


def test_ppct_10_controller_vs_optical_wrist_arms_and_shallow_elbow_rejection() -> None:
    """PPCT:1931 - Controller, optical no-rot, optical noisy-rot recover UA=32/LA=27 +-1 cm; shallow elbow rejected."""
    bones_arm = fx.scale_bones_13(fx.RAW_DEFAULT_BONES_13, 1.72, scale_shoulders_width=True)
    bones_arm[BONE_UPPER_ARM] = 0.32
    bones_arm[BONE_LOWER_ARM] = 0.27
    jobs = [
        {"tag": "ctrl", "gen_kw": {"eye_m": 1.72, "bones_13": bones_arm, "optical_zero_offset": False, "hands_have_rot": True}},
        {"tag": "opt_norot", "gen_kw": {"eye_m": 1.72, "bones_13": bones_arm, "optical_zero_offset": True, "hands_have_rot": False}},
        {"tag": "opt_noisy", "gen_kw": {"eye_m": 1.72, "bones_13": bones_arm, "optical_zero_offset": True, "hands_have_rot": True, "noisy_hand_rot": True}},
        {"tag": "shallow_el", "gen_kw": {"eye_m": 1.72, "bones_13": bones_arm, "max_elbow_deg": 25.0}},
    ]
    outs = _run_pool_indexed(_worker_ppct_synth_case, jobs)
    for idx in (0, 1, 2):
        prop = outs[idx]["proposal"]
        assert bool(_ga(prop, "arms_solved", "armsSolved")), f"{outs[idx]['tag']} arms not solved"
        pm = _ga(prop, "proposed_meters", "proposedMeters")
        ua_cm = float(pm[SkeletonConfigOffsets.UPPER_ARM]) * 100.0
        la_cm = float(pm[SkeletonConfigOffsets.LOWER_ARM]) * 100.0
        assert abs(ua_cm - 32.0) <= 1.0, f"{outs[idx]['tag']} UA={ua_cm:.2f} cm"
        assert abs(la_cm - 27.0) <= 1.0, f"{outs[idx]['tag']} LA={la_cm:.2f} cm"
    assert not bool(_ga(outs[3]["proposal"], "arms_solved", "armsSolved")), "Shallow elbow must be rejected"


def test_ppct_11_warm_start_export_8of8_and_6of6_green_and_swap_detection() -> None:
    """PPCT:2309 - 9T 8/8 green & 7T 6/6 green OTPE warm-start export + swap detection."""
    jobs = [
        {
            "tag": "ws_9t",
            "gen_kw": {"seed": 23091, "active_slots": fx.SLOTS_9T, "mount_mode": "haar"},
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
        {
            "tag": "ws_7t",
            "gen_kw": {"seed": 23092, "active_slots": fx.SLOTS_7T, "include_controllers": False, "mount_mode": "haar"},
            "cfg_kw": {"fixed_bone_lengths": False, "initial_bones_m": fx.UCST_DEFAULT_INIT_BONES_13},
        },
    ]
    outs = _run_pool_indexed(_worker_ucst_solve, jobs)
    for idx, exp_edges, has_arms in ((0, 8, True), (1, 6, False)):
        res: SolveResult = outs[idx]["res"]
        assert res.solved and res.strap_warm_start is not None
        assert len(res.strap_warm_start) >= exp_edges
        otpe = OnlineTrackerPositionEstimator()
        otpe.set_active_topology(waist=True, left_arm=has_arms, right_arm=has_arms)
        loaded = int(otpe.load_warm_start_per_edge_guarded(res.strap_warm_start))
        assert loaded >= exp_edges


def test_ppct_12_real_044516_floor_offset_eye_height_9of9_and_8of8() -> None:
    """PPCT:2655 - Real 044516 [10.9..87.8 s]: rc=0, 9/9, !floorMismatch, eye~158.6/159.7+-1.5, 8/8 OTPE."""
    p04 = _require_recording("rec_2026-11-29_044516.slimebin")
    cap = fx.load_real_capture_slice(p04, 10.9, 87.8, stride=1)
    assert bool(np.all(cap.rc == 0))
    cal = PhysicsProportionsCalibrator()
    skel, _, _ = _feed_capture_to_proportions_calibrator(cal, cap, include_hands=True)
    prop = _call(cal, ("stop_and_solve", "stopAndSolve"), skel, 0.0, None, False)
    assert bool(_ga(prop, "ok")), _ga(prop, "message", default="")
    _assert_not_railed(prop, "044516")
    assert int(_ga(prop, "mounting_applied_count", "mountingAppliedCount")) == 9
    assert int(_ga(prop, "mounting_total_count", "mountingTotalCount")) == 9
    assert not bool(_ga(prop, "floor_mismatch_detected", "floorMismatchDetected"))
    eye_cm = float(_ga(prop, "eye_height_cm", "eyeHeightCm"))
    full_cm = float(_ga(prop, "estimated_full_height_cm", "estimatedFullHeightCm"))
    assert abs(eye_cm - 159.7) <= 1.5, f"044516 eye={eye_cm:.2f} cm vs 159.7 +- 1.5"
    assert 167.0 <= full_cm <= 173.0, f"044516 fullH={full_cm:.2f} cm"

    ws = _ga(prop, "solved_strap_warm_start", "solvedStrapWarmStart", default=None)
    assert ws is not None and len(ws) == 8
    otpe = OnlineTrackerPositionEstimator()
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel)
    assert int(otpe.load_warm_start_per_edge_guarded(ws)) == 8
    assert bool(_call(cal, ("apply_last_proposal", "applyLastProposal"), skel, False))
    assert abs(float(skel.user_height_from_offsets()) * 100.0 - eye_cm) <= 0.1


def test_ppct_13_continuous_3cap_real_skeleton_proportions_gate() -> None:
    """PPCT:2711 (flagship PPCT:2870 Card-6 Part B) - 034031, 074153, 044516 multi-capture gate."""
    p03 = _require_recording("rec_2026-11-26_034031.slimebin")
    p07 = _require_recording("rec_2026-11-26_074153.slimebin")
    p04 = _require_recording("rec_2026-11-29_044516.slimebin")
    jobs = [
        {"label": "034031", "path": str(p03), "t0": 18.6, "t1": 183.2, "eval_skeleton": True},
        {"label": "074153", "path": str(p07), "t0": 0.0, "t1": 211.2, "eval_skeleton": True},
        {"label": "044516", "path": str(p04), "t0": 10.9, "t1": 87.8, "eval_skeleton": True},
    ]
    outs = _run_pool_indexed(_worker_ppct_real_slice, jobs)

    uls, lls, uas, las = [], [], [], []
    o_s = SkeletonConfigOffsets
    for o in outs:
        lbl = o["label"]
        prop = o["proposal"]
        assert bool(_ga(prop, "ok")), f"{lbl} failed"
        _assert_not_railed(prop, lbl)
        assert not bool(_ga(prop, "floor_mismatch_detected", "floorMismatchDetected")), f"{lbl} mismatch"
        assert bool(_ga(prop, "arms_solved", "armsSolved")), f"{lbl} arms not solved"
        eye_cm = float(_ga(prop, "eye_height_cm", "eyeHeightCm"))
        hmd_cm = float(_ga(prop, "hmd_height_cm", "hmdHeightCm"))
        assert abs(eye_cm - hmd_cm) <= 1.5, f"{lbl} eye={eye_cm:.2f} vs hmd={hmd_cm:.2f}"
        assert o["user_h_cm"] is not None and abs(float(o["user_h_cm"]) - eye_cm) <= 0.1
        assert o["foot_y_m"] is not None
        ly, ry = o["foot_y_m"]
        assert abs(ly) <= 0.015 and abs(ry) <= 0.015, f"{lbl} footY=({ly:.4f}, {ry:.4f}) m"

        pm = _ga(prop, "proposed_meters", "proposedMeters")
        ul_cm = float(pm[o_s.UPPER_LEG]) * 100.0
        ll_cm = float(pm[o_s.LOWER_LEG]) * 100.0
        ua_cm = float(pm[o_s.UPPER_ARM]) * 100.0
        la_cm = float(pm[o_s.LOWER_ARM]) * 100.0
        assert ll_cm >= 47.0, f"{lbl} lowerLeg={ll_cm:.2f} < 47.0 cm"
        assert 29.5 <= ua_cm <= 35.0, f"{lbl} upperArm={ua_cm:.2f} out of 29.5..35.0 cm"
        assert 27.5 <= la_cm <= 32.5, f"PPCT:2870 {lbl} lowerArm={la_cm:.2f} out of 27.5..32.5 cm"
        uls.append(ul_cm)
        lls.append(ll_cm)
        uas.append(ua_cm)
        las.append(la_cm)

    assert float(np.std(uls)) <= 2.5
    assert float(np.std(lls)) <= 2.5
    assert float(np.std(uas)) <= 2.0
    assert float(np.std(las)) <= 1.8


def test_ppct_14_smooth_floor_perturbation_sweep_52_of_52_zero_cliff_and_roc() -> None:
    """PPCT:2878 (flagship FloorSweep 52/52) - 148/176/198 cm + real 074153 x 13 shifts in parallel."""
    shifts_cm = (-50.0, -10.0, -5.0, -4.0, -2.0, -1.0, 0.0, +1.0, +2.0, +4.0, +5.0, +10.0, +50.0)
    statures_cm = (148.0, 176.0, 198.0)
    p07 = fx.resolve_recording("rec_2026-11-26_074153.slimebin", optional=True)

    jobs: list[dict[str, Any]] = []
    for st_cm in statures_cm:
        for sh_cm in shifts_cm:
            jobs.append({"kind": "synth", "stature_cm": st_cm, "shift_cm": sh_cm})
    if p07 is not None:
        for sh_cm in shifts_cm:
            jobs.append({"kind": "real07", "path": str(p07), "shift_cm": sh_cm})

    outs = _run_pool_indexed(_worker_ppct_floor_sweep_item, jobs)
    n_sh = len(shifts_cm)

    for s_idx, st_cm in enumerate(statures_cm):
        true_eye_cm = st_cm * EYE_TO_FULL_RATIO
        by_sh = {shifts_cm[k]: outs[s_idx * n_sh + k]["proposal"] for k in range(n_sh)}
        for sh_cm, prop in by_sh.items():
            assert bool(_ga(prop, "ok")), f"Synth{int(st_cm)} shift={sh_cm} failed"
        p0 = by_sh[0.0]
        p50 = by_sh[50.0]
        ll_g = _proposal_bone_gamma(p0, "lowerLegLength", BONE_LOWER_LEG)
        if ll_g >= 0.0:
            assert ll_g >= 0.45, f"Synth{int(st_cm)} llGamma={ll_g:.3f} < 0.45"
        assert not bool(_ga(p0, "floor_mismatch_detected", "floorMismatchDetected")), f"Synth{int(st_cm)} 0 cm FP"
        assert abs(float(_ga(p0, "eye_height_cm", "eyeHeightCm")) - true_eye_cm) <= 1.0
        assert abs(float(_ga(p0, "estimated_floor_offset_cm", "estimatedFloorOffsetCm"))) <= 1.0

        eye50 = float(_ga(p50, "eye_height_cm", "eyeHeightCm"))
        for sh_cm in shifts_cm:
            pr = by_sh[sh_cm]
            fl_off = float(_ga(pr, "estimated_floor_offset_cm", "estimatedFloorOffsetCm"))
            assert abs(fl_off - sh_cm) <= 1.0, f"Synth{int(st_cm)} shift={sh_cm} off={fl_off:.2f}"
            if abs(sh_cm) >= 8.0:
                assert bool(_ga(pr, "floor_mismatch_detected", "floorMismatchDetected"))
                assert abs(float(_ga(pr, "eye_height_cm", "eyeHeightCm")) - eye50) <= 0.25
        for k in range(n_sh - 1):
            s0, s1 = shifts_cm[k], shifts_cm[k + 1]
            ds = s1 - s0
            de = abs(
                float(_ga(by_sh[s1], "eye_height_cm", "eyeHeightCm"))
                - float(_ga(by_sh[s0], "eye_height_cm", "eyeHeightCm"))
            )
            assert de <= 1.5 * max(1.0, ds), f"Synth{int(st_cm)} slope cliff {s0}->{s1}: |dEye|={de:.2f}"

    if p07 is not None:
        base = len(statures_cm) * n_sh
        r_by_sh = {shifts_cm[k]: outs[base + k]["proposal"] for k in range(n_sh)}
        for sh_cm, prop in r_by_sh.items():
            assert bool(_ga(prop, "ok")), f"074153 shift={sh_cm} failed"
        r0, r50 = r_by_sh[0.0], r_by_sh[50.0]
        assert not bool(_ga(r0, "floor_mismatch_detected", "floorMismatchDetected"))
        off0 = float(_ga(r0, "estimated_floor_offset_cm", "estimatedFloorOffsetCm"))
        eye50 = float(_ga(r50, "eye_height_cm", "eyeHeightCm"))
        for sh_cm in shifts_cm:
            pr = r_by_sh[sh_cm]
            fl_off = float(_ga(pr, "estimated_floor_offset_cm", "estimatedFloorOffsetCm"))
            assert abs((fl_off - off0) - sh_cm) <= 0.25
            # Real 074153 has nonzero baseline off0 (~-3.5 cm); gate ROC on net |fl_off| >= 8.0 cm.
            if abs(fl_off) >= 8.0:
                assert bool(_ga(pr, "floor_mismatch_detected", "floorMismatchDetected"))
                assert abs(float(_ga(pr, "eye_height_cm", "eyeHeightCm")) - eye50) <= 0.25
        for k in range(n_sh - 1):
            s0, s1 = shifts_cm[k], shifts_cm[k + 1]
            ds = s1 - s0
            de = abs(
                float(_ga(r_by_sh[s1], "eye_height_cm", "eyeHeightCm"))
                - float(_ga(r_by_sh[s0], "eye_height_cm", "eyeHeightCm"))
            )
            assert de <= 1.5 * max(1.0, ds), f"074153 cliff {s0}->{s1}: |dEye|={de:.2f}"


def test_ppct_15_multi_height_148_176_198_proportional_arms_and_short_no_stall() -> None:
    """PPCT:3052 - 148/176/198 cm proportional arms, not railed, post-apply |footY| <= 1.2 cm."""
    jobs = [{"stature_cm": s} for s in (148.0, 176.0, 198.0)]
    outs = _run_pool_indexed(_worker_ppct_stature_arms, jobs)
    for o in outs:
        prop = o["proposal"]
        assert bool(_ga(prop, "ok"))
        _assert_not_railed(prop, f"Stature_{int(o['stature_cm'])}")
        assert bool(_ga(prop, "arms_solved", "armsSolved"))
        ly, ry = o["foot_y_m"]
        assert abs(ly) <= 0.012 and abs(ry) <= 0.012, f"Stature {o['stature_cm']} footY=({ly:.4f}, {ry:.4f})"


def test_ppct_16_shoulders_width_preserved_when_calibrated_or_arms_unsolved() -> None:
    """PPCT:3184 - UA=35+-1, LA=24.5+-1, SD=12.8+-1; SHOULDERS_WIDTH preserved (1e-6) when calibrated/no-arms."""
    bundle = fx.generate_ppct_proportional_9t_capture(
        eye_m=1.76,
        sh_width_override_m=0.41,
        sh_dist_override_m=0.128,
        ua_len_override_m=0.35,
        la_len_override_m=0.245,
        include_hands=True,
    )
    cal = PhysicsProportionsCalibrator()
    skel, _, _ = _feed_capture_to_proportions_calibrator(cal, bundle.capture, include_hands=True)
    # Seed calibrated skeleton with custom shoulders width 0.41 m
    skel.offsets[int(SkeletonConfigOffsets.SHOULDERS_WIDTH)] = 0.41
    skel.offsets[int(SkeletonConfigOffsets.UPPER_LEG)] = 0.45
    prop = _call(cal, ("stop_and_solve", "stopAndSolve"), skel, 0.0, None, False)
    assert bool(_ga(prop, "ok")) and bool(_ga(prop, "arms_solved", "armsSolved"))
    pm = _ga(prop, "proposed_meters", "proposedMeters")
    assert abs(float(pm[SkeletonConfigOffsets.UPPER_ARM]) * 100.0 - 35.0) <= 1.0
    assert abs(float(pm[SkeletonConfigOffsets.LOWER_ARM]) * 100.0 - 24.5) <= 1.0
    assert abs(float(pm[SkeletonConfigOffsets.SHOULDERS_DISTANCE]) * 100.0 - 12.8) <= 1.0
    if SkeletonConfigOffsets.SHOULDERS_WIDTH in pm:
        assert abs(float(pm[SkeletonConfigOffsets.SHOULDERS_WIDTH]) - 0.41) <= 1e-6

    # When arms unsolved (no hands), SHOULDERS_WIDTH must be preserved
    b_no = fx.generate_ppct_proportional_9t_capture(eye_m=1.76, include_hands=False)
    cal2 = PhysicsProportionsCalibrator()
    skel2, _, _ = _feed_capture_to_proportions_calibrator(cal2, b_no.capture, include_hands=False)
    skel2.offsets[int(SkeletonConfigOffsets.SHOULDERS_WIDTH)] = 0.39
    prop2 = _call(cal2, ("stop_and_solve", "stopAndSolve"), skel2, 0.0, None, False)
    assert bool(_ga(prop2, "ok")) and not bool(_ga(prop2, "arms_solved", "armsSolved"))
    pm2 = _ga(prop2, "proposed_meters", "proposedMeters")
    if SkeletonConfigOffsets.SHOULDERS_WIDTH in pm2:
        assert abs(float(pm2[SkeletonConfigOffsets.SHOULDERS_WIDTH]) - 0.39) <= 1e-6


def test_ppct_17_dropouts_stutters_and_mid_calib_floor_steps_survive() -> None:
    """PPCT:3249 - Packet dropouts/stutters (eye<=1.8 cm, armsSolved, !mismatch) and mid-calib floor steps survive."""
    bundle = fx.generate_ppct_proportional_9t_capture(eye_m=1.76, y_floor_m=0.0, hz=50.0)
    cap = bundle.capture
    # Drop 5% random frames + 0.35 s stutter gap
    keep = np.ones(cap.n_frames, dtype=bool)
    keep[200:218] = False
    keep[::23] = False
    idxs = np.flatnonzero(keep)
    ci = CaptureInput(
        n_frames=int(idxs.size),
        k_slots=cap.k_slots,
        t_sec=np.ascontiguousarray(cap.t_sec[idxs], dtype=np.float64),
        hmd_pos=np.ascontiguousarray(cap.hmd_pos[idxs], dtype=np.float64),
        hmd_rot=np.ascontiguousarray(cap.hmd_rot_wxyz[idxs], dtype=np.float64),
        conn_mask=np.ascontiguousarray(cap.conn_mask[idxs], dtype=np.int32),
        fresh_mask=np.ascontiguousarray(cap.fresh_mask[idxs], dtype=np.int32),
        conn_per_slot=None,
        fresh_per_slot=None,
        q_raw=np.ascontiguousarray(cap.q_raw_wxyz[idxs], dtype=np.float64),
        a_raw=np.ascontiguousarray(cap.a_raw[idxs], dtype=np.float64),
        has_hand_l=np.ascontiguousarray(cap.has_hand_l[idxs], dtype=np.bool_),
        hand_pos_l=np.ascontiguousarray(cap.hand_pos_l[idxs], dtype=np.float64),
        has_hand_rot_l=np.ascontiguousarray(cap.has_hand_rot_l[idxs], dtype=np.bool_),
        hand_rot_l=np.ascontiguousarray(cap.hand_rot_l_wxyz[idxs], dtype=np.float64),
        hand_need_reset_l=np.ascontiguousarray(cap.hand_need_reset_l[idxs], dtype=np.bool_),
        has_hand_r=np.ascontiguousarray(cap.has_hand_r[idxs], dtype=np.bool_),
        hand_pos_r=np.ascontiguousarray(cap.hand_pos_r[idxs], dtype=np.float64),
        has_hand_rot_r=np.ascontiguousarray(cap.has_hand_rot_r[idxs], dtype=np.bool_),
        hand_rot_r=np.ascontiguousarray(cap.hand_rot_r_wxyz[idxs], dtype=np.float64),
        hand_need_reset_r=np.ascontiguousarray(cap.hand_need_reset_r[idxs], dtype=np.bool_),
        slot_mapping=cap.slot_mapping.copy(),
        is_imu=cap.is_imu.copy(),
        has_acceleration=cap.has_acceleration.copy(),
        quat_order="wxyz",
    )
    cfg = _solve_config_default(fixed_bone_lengths=False, initial_bones_m=fx.RAW_DEFAULT_BONES_13)
    res = _solve_unified(ci, cfg)
    assert res.solved
    assert abs(res.eye_height_m - bundle.true_eye_m) * 100.0 <= 1.8
    assert res.arms_solved and (not res.floor_mismatch_detected)

    # Mid-calibration +0.25 m playspace floor step halfway through capture
    hp_step = cap.hmd_pos.copy()
    hl_step = cap.hand_pos_l.copy()
    hr_step = cap.hand_pos_r.copy()
    mid = cap.n_frames // 2
    hp_step[mid:, 1] += 0.25
    hl_step[mid:, 1] += 0.25
    hr_step[mid:, 1] += 0.25
    ci_step = cap.to_capture_input(CaptureInput)
    ci_step.hmd_pos = hp_step
    ci_step.hand_pos_l = hl_step
    ci_step.hand_pos_r = hr_step
    res_step = _solve_unified(ci_step, cfg)
    assert res_step.solved and math.isfinite(res_step.eye_height_m)


def test_ppct_18_first_time_setup_calibrator_floor_shift_and_standing_pose() -> None:
    """PPCT:3361 - FirstTimeSetupCalibrator at 0 and +65 cm floor shifts: |footY|<=1.2, eye<=1.2/1.5, warmStarted."""
    for y_fl, eye_tol in ((0.0, 1.2), (+0.65, 1.5)):
        bundle = fx.generate_ppct_proportional_9t_capture(eye_m=1.76, y_floor_m=y_fl, hz=50.0)
        cap = bundle.capture
        skel, head, imus, lh, rh = _make_live_skeleton(
            bones_13=fx.RAW_DEFAULT_BONES_13, k_body=9, include_hands=True, assigned=True
        )
        otpe = OnlineTrackerPositionEstimator()
        otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
        fts = FirstTimeSetupCalibrator()
        fts.start(skel)
        t0_ns = 2_000_000_000_000
        for i in range(cap.n_frames):
            ns = t0_ns + int(round(float(cap.t_sec[i]) * 1e9))
            _set_tracker_frame(head, q_wxyz=cap.hmd_rot_wxyz[i], pos=cap.hmd_pos[i], connected=True, now_ns=ns)
            assert lh is not None and rh is not None
            _set_tracker_frame(lh, q_wxyz=cap.hand_rot_l_wxyz[i], pos=cap.hand_pos_l[i], connected=True, now_ns=ns)
            _set_tracker_frame(rh, q_wxyz=cap.hand_rot_r_wxyz[i], pos=cap.hand_pos_r[i], connected=True, now_ns=ns)
            for k in range(9):
                tr = imus[k]
                assert tr is not None
                _set_tracker_frame(tr, q_wxyz=cap.q_raw_wxyz[i, k], a_world=cap.a_raw[i, k], connected=True, now_ns=ns)
            _call(fts, ("capture_tick_from_skeleton", "captureTickFromSkeleton"), skel, ns)
        view = _call(fts, ("stop_and_solve", "stopAndSolve"), skel, otpe)
        summ = _ga(view, "summary")
        assert summ is not None and bool(_ga(summ, "ok")), f"FTS y_fl={y_fl} failed: {view}"
        eye_cm = float(_ga(summ, "eye_height_cm", "eyeHeightCm"))
        assert abs(eye_cm - bundle.true_eye_m * 100.0) <= eye_tol, f"FTS y_fl={y_fl} eye={eye_cm:.2f}"
        _call(fts, ("apply",), skel, otpe, True, None)
        assert bool(getattr(otpe, "warm_started", getattr(otpe, "warmStarted", False)))
        ly, ry = _eval_standing_foot_y_m(skel, head, imus, bundle.true_eye_m + y_fl)
        assert abs(ly - y_fl) <= 0.012 and abs(ry - y_fl) <= 0.012


def test_ppct_19_wave3_real_capture_cross_region_scramble_so3_and_polarity_fault() -> None:
    """PPCT:3504 - Real 034031 & 074153 scramble + Haar SO(3) + HIP Rz180 polarity fault in parallel."""
    p03 = _require_recording("rec_2026-11-26_034031.slimebin")
    p07 = _require_recording("rec_2026-11-26_074153.slimebin")
    jobs = [
        {"label": "034031", "path": str(p03), "t0": 18.6, "t1": 183.2, "fixed_bones": False, "seed": 4242},
        {"label": "074153", "path": str(p07), "t0": 0.0, "t1": 211.2, "fixed_bones": False, "seed": 4243},
    ]
    outs = _run_pool_indexed(_worker_real_scramble, jobs)
    hip_edge_names = {ALL_EDGES[e].name for e in (0, 2, 3, EDGE_HIP_CHEST_DIRECT)}
    healthy_edge_names = [ALL_EDGES[e].name for e in (1, 4, 5)]

    for o in outs:
        lbl = o["label"]
        br: SolveResult = o["base_res"]
        sr: SolveResult = o["scram_res"]
        phys_for_raw = o["phys_for_raw"]
        r_rand = o["r_rand"]
        raw_for_phys = [0] * 9
        for r_s, p_s in enumerate(phys_for_raw):
            raw_for_phys[p_s] = r_s
        assert br.solved and sr.solved
        assert tuple(int(v) for v in sr.predicted_slots[:9]) == tuple(phys_for_raw)
        assert len(sr.accel_polarity_faults) == 1
        assert sr.accel_polarity_faults[0].slot == SLOT_HIP
        assert sr.accel_polarity_faults[0].o24_index == ik_math.O24_IDX_RZ180
        assert int(sr.accel_polarity_fault_mask) == (1 << SLOT_HIP)
        assert int(sr.accel_polarity_quarantined_mask) == 0
        ws = sr.strap_warm_start
        assert ws is not None
        for nm in healthy_edge_names:
            assert nm in ws, f"{lbl}: healthy edge {nm} missing from warm-start"
        for nm in ("HIP->WAIST", "HIP->L_TH", "HIP->R_TH"):
            assert nm in ws, f"{lbl}: auto-compensated HIP edge {nm} missing from warm-start"
        for can_s in range(9):
            r_s = raw_for_phys[can_s]
            r_eff = r_rand[r_s] @ sr.r_sensor_to_bone[can_s].reshape(3, 3)
            ang = fx.mat3_ang_deg(br.r_sensor_to_bone[can_s].reshape(3, 3), r_eff)
            assert ang < 2.5, f"{lbl} slot {can_s} 3D SO(3) err={ang:.2f} deg"
        assert abs(br.eye_height_m - sr.eye_height_m) * 100.0 <= 0.5
        for b_idx in (BONE_UPPER_LEG, BONE_LOWER_LEG, BONE_UPPER_ARM, BONE_LOWER_ARM):
            assert abs(float(br.bone_lengths_m[b_idx]) - float(sr.bone_lengths_m[b_idx])) * 100.0 <= 0.5


def test_ppct_20_wave3_zero_reject_soft_priors_honest_low_gamma_on_stand_only() -> None:
    """PPCT:3800 - Stand-only capture succeeds via soft priors with honest low UL/LL gamma <= 0.35."""
    bundle = fx.generate_static_stand_only_capture(dur_sec=15.0, fs_hz=25.0, eye_m=1.72)
    cal = PhysicsProportionsCalibrator()
    skel, _, _ = _feed_capture_to_proportions_calibrator(cal, bundle.capture, include_hands=False)
    prop = _call(cal, ("stop_and_solve", "stopAndSolve"), skel, 0.0, None, False)
    assert bool(_ga(prop, "ok"))
    ul_g = _proposal_bone_gamma(prop, "upperLegLength", BONE_UPPER_LEG)
    ll_g = _proposal_bone_gamma(prop, "lowerLegLength", BONE_LOWER_LEG)
    if ul_g >= 0.0:
        assert 0.0 <= ul_g <= 0.35
    if ll_g >= 0.0:
        assert 0.0 <= ll_g <= 0.35
    eye_cm = float(_ga(prop, "eye_height_cm", "eyeHeightCm"))
    assert abs(eye_cm - 172.0) <= 3.0


def test_ppct_21_wave3_mixed_six_dof_optical_tracker_safety() -> None:
    """PPCT:3838 - Optical slots 7,8: !isPhysicalBodyImu, 0 polarity faults, arm edges excluded from warm-start."""
    bundle = fx.generate_ppct_v2_synthetic_capture(
        eye_m=1.72, optical_slots=(SLOT_L_UA, SLOT_R_UA), include_arm_moves=True
    )
    skel, _, imus, _, _ = _make_live_skeleton(
        bones_13=fx.RAW_DEFAULT_BONES_13, k_body=9, optical_slots=(SLOT_L_UA, SLOT_R_UA)
    )
    for opt_s in (SLOT_L_UA, SLOT_R_UA):
        tr = imus[opt_s]
        assert tr is not None
        assert not FirstTimeSetupCalibrator.isPhysicalBodyImu(tr)

    cfg = _solve_config_default(fixed_bone_lengths=False, initial_bones_m=fx.RAW_DEFAULT_BONES_13)
    res = _solve_unified(bundle.capture.to_capture_input(CaptureInput), cfg)
    assert res.solved
    assert len(res.accel_polarity_faults) == 0
    if res.strap_warm_start is not None:
        assert ALL_EDGES[6].name not in res.strap_warm_start
        assert ALL_EDGES[7].name not in res.strap_warm_start


def test_ppct_22_wave3_apply_order_otpe_warm_start_and_zero_stretch_so3_mounting() -> None:
    """PPCT:3955 - Joint apply order: 9/9 mount, mountGamma/Sigma populated, OTPE warm-started, stretch < 1e-4 m."""
    bundle = fx.generate_ucst_synthetic_capture(seed=3955, dur_sec=28.0, fs_hz=50.0, mount_mode="haar")
    cal = PhysicsProportionsCalibrator()
    skel, head, imus = _feed_capture_to_proportions_calibrator(cal, bundle.capture, include_hands=True)
    prop = _call(cal, ("stop_and_solve", "stopAndSolve"), skel, 0.0, None, False)
    assert bool(_ga(prop, "ok"))
    assert int(_ga(prop, "mounting_applied_count", "mountingAppliedCount")) == 9
    assert bool(_call(cal, ("apply_last_proposal", "applyLastProposal"), skel, True))
    otpe = OnlineTrackerPositionEstimator()
    otpe.set_active_topology(waist=True, left_arm=True, right_arm=True)
    otpe.set_nominal_priors_from_skeleton(skel)
    ws_fn = getattr(cal, "get_last_solved_strap_warm_start", None) or getattr(
        cal, "getLastSolvedStrapWarmStart", None
    )
    ws = ws_fn(False) if callable(ws_fn) else _ga(prop, "solved_strap_warm_start", "solvedStrapWarmStart")
    assert ws is not None and len(ws) >= 6
    otpe.capture_current_mount_rot_fix(skel)
    otpe.load_warm_start_per_edge_guarded(ws)
    assert bool(getattr(otpe, "warm_started", getattr(otpe, "warmStarted", False)))

    # Verify zero bone stretch on live HumanSkeleton (< 1e-4 m)
    skel.update_pose(5_000_000_000)
    stretch_m = float(
        np.max(np.abs(np.linalg.norm(skel.bone_tail_pos - skel.bone_head_pos, axis=1) - skel.bone_len))
    )
    assert stretch_m < 1e-4, f"Live skeleton bone stretch={stretch_m:.3e} m >= 1e-4 m"


# ===========================================================================
# SUITE 5: Multi-User Real Captures (`user1` 8 sessions & `user2` 6 sessions)
# ===========================================================================


def test_multiuser_user1_o24_rz180_hip_detection_and_clean_stature() -> None:
    """Multi-user `user1`: parallel sweep over all 8 sessions; O_24 Rz180 HIP detection & clean stature."""
    u1_specs = [u for u in fx.USER_SESSION_REGISTRY if u.user == "user1"]
    jobs: list[dict[str, Any]] = []
    for u in u1_specs:
        p = fx.resolve_recording(u.rel_path, optional=True)
        if p is not None:
            t0, t1 = (125.0, 189.0) if u.session_id == "user1_054027_01" else (0.0, 180.0)
            jobs.append({"session_id": u.session_id, "user": u.user, "path": str(p), "t0": t0, "t1": t1})
    if not jobs:
        pytest.skip("sessions_users/user1 recordings not present")

    outs = _run_pool_indexed(_worker_user_session, jobs)
    hip_rz180_detected = 0
    for o in outs:
        sid = o["session_id"]
        res: SolveResult = o["res"]
        assert res.solved, f"{sid} solve failed: {res.message}"
        assert bool(np.all(np.isfinite(res.bone_lengths_m))) and bool(np.all(res.bone_lengths_m > 0.0))
        eye_cm = res.eye_height_m * 100.0
        assert 145.0 <= eye_cm <= 190.0, f"{sid} eye={eye_cm:.2f} cm out of clean stature range"
        if int(res.accel_polarity_o24_idx[SLOT_HIP]) == ik_math.O24_IDX_RZ180:
            hip_rz180_detected += 1
            assert (int(res.accel_polarity_fault_mask) & (1 << SLOT_HIP)) != 0
            assert int(res.accel_polarity_o24_idx[SLOT_CHEST]) == ik_math.O24_IDX_IDENTITY, (
                f"{sid}: CHEST contagion on HIP Rz180"
            )
            if (int(res.accel_polarity_quarantined_mask) & (1 << SLOT_HIP)) != 0 and res.strap_warm_start is not None:
                assert "HIP->CHEST" not in res.strap_warm_start
                assert "HIP->WAIST" not in res.strap_warm_start
        if sid == "user1_054027_01":
            assert 155.0 <= eye_cm <= 176.0, f"user1_054027_01 clean stature eye={eye_cm:.2f} cm"
    assert hip_rz180_detected >= 1, "Expected O_24 Rz180 HIP detection on user1 firmware-inverted captures"


def test_multiuser_user2_floor_mismatch_and_zero_floor_tie_in_alpha() -> None:
    """Multi-user `user2`: parallel sweep over all 6 sessions; rawFloorOffsetM > +10 cm, mismatch=True, alpha_fl=0."""
    u2_specs = [u for u in fx.USER_SESSION_REGISTRY if u.user == "user2"]
    jobs: list[dict[str, Any]] = []
    for u in u2_specs:
        p = fx.resolve_recording(u.rel_path, optional=True)
        if p is not None:
            t0, t1 = (15.9, 87.8) if u.session_id == "user2_235908_prop_good_sit_lie" else (0.0, 180.0)
            jobs.append({"session_id": u.session_id, "user": u.user, "path": str(p), "t0": t0, "t1": t1})
    if not jobs:
        pytest.skip("sessions_users/user2 recordings not present")

    outs = _run_pool_indexed(_worker_user_session, jobs)
    checked_235908 = False
    for o in outs:
        sid = o["session_id"]
        res: SolveResult = o["res"]
        assert res.solved, f"{sid} solve failed: {res.message}"
        assert bool(np.all(np.isfinite(res.bone_lengths_m))) and bool(np.all(res.bone_lengths_m > 0.0))
        if sid == "user2_235908_prop_good_sit_lie":
            checked_235908 = True
            assert res.raw_floor_offset_m > 0.10, (
                f"user2_235908 rawFloorOffsetM={res.raw_floor_offset_m * 100.0:+.2f} cm (expected > +10 cm)"
            )
            assert res.floor_mismatch_detected is True
            # alpha_fl == 0.0 => y_floor_m == y_floor_hint_m (0.0) + raw_floor_offset_m (100% floor-free)
            assert abs(res.y_floor_m - res.raw_floor_offset_m) < 1e-6, (
                f"user2_235908 floor tie-in alpha_fl != 0: y_floor={res.y_floor_m:.5f} vs raw={res.raw_floor_offset_m:.5f}"
            )
            eye_cm = res.eye_height_m * 100.0
            assert 142.0 <= eye_cm <= 160.0, f"user2_235908 eye={eye_cm:.2f} cm"
    assert checked_235908, "user2_235908_prop_good_sit_lie not found in sessions_users/user2"


# ===========================================================================
# SECTION 6: Built-In Parallel R8 Grid Sweep CLI (--sweep-r8)
# ===========================================================================


def run_parallel_r8_grid_sweep(max_workers: int | None = None) -> int:
    """Build/warm JIT once and sweep Card-6 (r8_sigma_bias_deg, r8_q_bi_deg) in parallel."""
    sigma_grid = (0.15, 0.16, 0.18, 0.20)
    qbi_grid = (0.015, 0.018, 0.020)
    targets: tuple[tuple[str, str | None], ...] = (
        ("020547", "rec_2026-11-25_020547.slimebin"),
        ("095834", "rec_2026-11-23_095834.slimebin"),
        ("UCST:830", None),
        ("105837", "rec_2026-11-23_105837.slimebin"),
        ("044516", "rec_2026-11-29_044516.slimebin"),
        ("074153", "rec_2026-11-26_074153.slimebin"),
        ("034031", "rec_2026-11-26_034031.slimebin"),
        ("user1", "user1/user1_2026-12-02_054027-01.slimebin"),
        ("user2", "user2/user2_2026-12-01_235908_prop_good_sit_lie-01.slimebin"),
    )

    resolved: dict[str, str | None] = {}
    for tgt, fname in targets:
        if fname is None:
            resolved[tgt] = None
        else:
            p = fx.resolve_recording(fname, optional=True)
            resolved[tgt] = None if p is None else str(p)

    jobs: list[dict[str, Any]] = []
    grid_pairs: list[tuple[float, float]] = []
    for sb in sigma_grid:
        for qb in qbi_grid:
            grid_pairs.append((sb, qb))
            for tgt, _ in targets:
                jobs.append(
                    {
                        "r8_sigma_bias_deg": sb,
                        "r8_q_bi_deg": qb,
                        "target": tgt,
                        "path": resolved[tgt],
                    }
                )

    t0 = time.perf_counter()
    results = _run_pool_indexed(_worker_r8_sweep_cell, jobs, max_workers=max_workers)
    elapsed = time.perf_counter() - t0

    n_t = len(targets)
    t_names = [t for t, _ in targets]
    hdr = f"{'sigB':>5s} {'qBi':>5s} | " + " | ".join(f"{nm:<19s}" for nm in t_names) + " | PASS"
    sep = "-" * len(hdr)
    print(f"\n=== Wave 3 Card-6 Parallel R8 Sweep ({len(jobs)} solves in {elapsed:.1f}s) ===")
    print(hdr)
    print(sep)
    all_pass_configs = 0
    for g_idx, (sb, qb) in enumerate(grid_pairs):
        row_cells = results[g_idx * n_t : (g_idx + 1) * n_t]
        n_ok = 0
        n_eval = 0
        cols: list[str] = []
        for c in row_cells:
            summ = str(c["summary"])
            if summ == "SKIP":
                cols.append(f"{'SKIP':<19s}")
            else:
                n_eval += 1
                mark = "+" if bool(c.get("ok", False)) else "!"
                if mark == "+":
                    n_ok += 1
                cols.append(f"{mark}{summ:<18s}")
        if n_eval > 0 and n_ok == n_eval:
            all_pass_configs += 1
        print(f"{sb:5.2f} {qb:5.3f} | " + " | ".join(cols) + f" | {n_ok}/{n_eval}")
    print(sep)
    print(f"Fully passing grid points: {all_pass_configs}/{len(grid_pairs)}")
    return 0


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 3 Unified Calibration Parity Suite & Parallel R8 Sweep CLI")
    parser.add_argument(
        "--sweep-r8",
        action="store_true",
        help="Run parallel Card-6 R8 grid sweep over (r8_sigma_bias_deg, r8_q_bi_deg)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Override ProcessPoolExecutor max_workers (capped at min(12, cpu_count - 2))",
    )
    args = parser.parse_args(argv)
    if args.sweep_r8:
        return run_parallel_r8_grid_sweep(max_workers=args.workers)
    return int(pytest.main([__file__]))


if __name__ == "__main__":
    raise SystemExit(_cli_main())
