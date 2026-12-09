"""Cross-platform per-user proportions consistency verifier for SHARK.

Reads canonical per-user bone profiles and good-proportions source_pool lists
directly from ``etalon/user_proportions.json``, runs ``UnifiedCalibrationSolver``
in parallel across each selected user's capture pool, and verifies:
  1. Per-bone cross-capture repeatability (median, std, CV%, max_abs_dev_cm vs
     canonical etalon profile) on observable bones (eyeHeight, headShift,
     neckLength, torsoTotal, upperLegLength, lowerLegLength, plus
     upperArmLength and lowerArmLength on 9T topologies).
  2. Floor-mismatch classification (0 FP on nikki Clean-7 and user1 Clean-3;
     100% TP on user2 Steam Frame +15.5 cm floor offset).
  3. O_24 accelerometer polarity detection (100% HIP=Rz180 on user1 Clean-3;
     0 FP on nikki and user2).

Cross-platform & Spark-safe:
  - Discovers repo root via Path(__file__).resolve().parents[1] with zero
    hardcoded drive paths.
  - Gracefully skips optional ``sessions_users/`` captures when absent on disk
    (reporting explicit SKIPPED_MISSING_OPTIONAL_DATA status) while requiring
    core ``sessions_highrate/`` captures to be present and pass.
  - Honors hardware headroom caps (>= 1 physical core free, >= 8 GB RAM free,
    all *_NUM_THREADS=1, NUMBA_CACHE_DIR left unset) and collects parallel
    ProcessPoolExecutor results deterministically by index.

CLI examples:
  python tools/check_user_proportions.py --verify --user all
  python tools/check_user_proportions.py --verify --user nikki --json-out report.json
  python tools/check_user_proportions.py --user all --emit-draft draft_props.json
"""
from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import multiprocessing
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _pin_single_thread_env() -> None:
    for key in _THREAD_ENV_KEYS:
        os.environ[key] = "1"


_pin_single_thread_env()

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ETALON_PROPORTIONS_PATH: Path = REPO_ROOT / "etalon" / "user_proportions.json"

import numpy as np  # noqa: E402

from shark_py.io.calib_eval import default_worker_count, raw_default_offsets  # noqa: E402
from shark_py.io.slimebin_feeder import (  # noqa: E402
    HR_FLAG_HMD_CONN,
    HR_FLAG_IMU_CONN_BASE,
    HR_FLAG_L_HAND_CONN,
    HR_FLAG_PAUSE_TRACKING,
    HR_FLAG_R_HAND_CONN,
    load_slimebin,
)
from shark_py.shark.calib_unified import UnifiedCalibrationSolver  # noqa: E402
from shark_py.shark.calib_unified_types import (  # noqa: E402
    EYE_TO_FULL_RATIO,
    MAX_BODY_SLOTS,
    NUM_BONES,
    SLOT_NAMES,
    CaptureInput,
    ProportionsStatus,
    SolveConfig,
    compute_stand_canonical_mount,
)
from shark_py.slimevr.human_skeleton import SkeletonConfigOffsets  # noqa: E402

BONE_KEYS_13: tuple[str, ...] = (
    "headShift",
    "neckLength",
    "upperChestLength",
    "chestLength",
    "waistLength",
    "hipLength",
    "upperLegLength",
    "lowerLegLength",
    "hipsWidth",
    "shouldersWidth",
    "shouldersDistance",
    "upperArmLength",
    "lowerArmLength",
)

_BONE_OFFSETS_ORDER_13: tuple[SkeletonConfigOffsets, ...] = (
    SkeletonConfigOffsets.HEAD,
    SkeletonConfigOffsets.NECK,
    SkeletonConfigOffsets.UPPER_CHEST,
    SkeletonConfigOffsets.CHEST,
    SkeletonConfigOffsets.WAIST,
    SkeletonConfigOffsets.HIP,
    SkeletonConfigOffsets.UPPER_LEG,
    SkeletonConfigOffsets.LOWER_LEG,
    SkeletonConfigOffsets.HIPS_WIDTH,
    SkeletonConfigOffsets.SHOULDERS_WIDTH,
    SkeletonConfigOffsets.SHOULDERS_DISTANCE,
    SkeletonConfigOffsets.UPPER_ARM,
    SkeletonConfigOffsets.LOWER_ARM,
)


def _build_raw_default_bones_13() -> np.ndarray:
    offsets = raw_default_offsets()
    arr = np.array([float(offsets[k]) for k in _BONE_OFFSETS_ORDER_13], dtype=np.float64)
    arr.setflags(write=False)
    return arr


RAW_DEFAULT_BONES_13: np.ndarray = _build_raw_default_bones_13()


@dataclass(frozen=True, slots=True)
class CaptureWindowSpec:
    """Cross-platform relative capture window definition for a source_pool ID."""

    label: str
    root_kind: str  # "sessions_highrate" or "sessions_users"
    rel_path: str  # POSIX relative path under the root directory
    t0: float
    t1: float
    notes: str = ""


# Cross-platform relative window catalog for source_pool entries in etalon/user_proportions.json.
CAPTURE_WINDOW_REGISTRY: dict[str, CaptureWindowSpec] = {
    # nikki Clean-7 (6 in sessions_highrate, 1 in sessions_users)
    "034031_calib": CaptureWindowSpec(
        "034031_calib",
        "sessions_highrate",
        "rec_2026-11-26_034031.slimebin",
        18.6,
        183.2,
        "Clean 9T+ctrl calibration",
    ),
    "074153_calib": CaptureWindowSpec(
        "074153_calib",
        "sessions_highrate",
        "rec_2026-11-26_074153.slimebin",
        0.0,
        211.2,
        "Clean 9T+ctrl calibration",
    ),
    "231106_calib": CaptureWindowSpec(
        "231106_calib",
        "sessions_highrate",
        "rec_2026-11-26_231106.slimebin",
        10.459,
        71.1,
        "Clean 9T+ctrl calibration",
    ),
    "044516_calib": CaptureWindowSpec(
        "044516_calib",
        "sessions_highrate",
        "rec_2026-11-29_044516.slimebin",
        10.9,
        87.8,
        "Clean FTS 9T+ctrl calibration",
    ),
    "001800_setup": CaptureWindowSpec(
        "001800_setup",
        "sessions_highrate",
        "autocalib_setup_2026-12-07_001800.slimebin",
        0.0,
        116.83,
        "Floor-reset FTS 9T+ctrl calibration",
    ),
    "040238_setup": CaptureWindowSpec(
        "040238_setup",
        "sessions_highrate",
        "autocalib_setup_2026-12-09_040238.slimebin",
        0.0,
        103.87,
        "Good-proportions FTS 9T+ctrl calibration",
    ),
    "050129_02_prop": CaptureWindowSpec(
        "050129_02_prop",
        "sessions_users",
        "nikki_2h_staged/rec_2026-12-02_050129_-02.slimebin",
        441.0,
        513.7,
        "Staged 2h PropV2 W2 window",
    ),
    # user1 Clean-3 (sessions_users/user1)
    "u1_054027_01_cal": CaptureWindowSpec(
        "u1_054027_01_cal",
        "sessions_users",
        "user1/user1_2026-12-02_054027-01.slimebin",
        125.0,
        189.0,
        "6T BNO085 HIP=Rz180 fresh-boot cal dance",
    ),
    "u1_060210_01_cal": CaptureWindowSpec(
        "u1_060210_01_cal",
        "sessions_users",
        "user1/user1_2026-12-02_060210-01.slimebin",
        27.0,
        79.0,
        "6T BNO085 HIP=Rz180 live prop cal dance",
    ),
    "u1_063513_01_cal": CaptureWindowSpec(
        "u1_063513_01_cal",
        "sessions_users",
        "user1/user1_2026-12-02_063513-01.slimebin",
        0.0,
        45.0,
        "6T BNO085 HIP=Rz180 tagged proportions_good",
    ),
    # user2 Deep-Squat-2 (sessions_users/user2)
    "u2_235908_cal": CaptureWindowSpec(
        "u2_235908_cal",
        "sessions_users",
        "user2/user2_2026-12-01_235908_prop_good_sit_lie-01.slimebin",
        15.9,
        87.8,
        "6T BNO085 SteamFrame +15.5cm floor proportions_good",
    ),
    "u2_003607_pre_sit": CaptureWindowSpec(
        "u2_003607_pre_sit",
        "sessions_users",
        "user2/user2_2026-12-02_003607_smooth20_bend_sit-01.slimebin",
        0.0,
        275.0,
        "6T BNO085 SteamFrame +15.5cm floor deep squat",
    ),
}

# Non-slimebin physical measurement anchors referenced in source_pool.
MANUAL_ANCHOR_LABELS: frozenset[str] = frozenset({"user2_meta_tape_shin"})


@dataclass(frozen=True, slots=True)
class BoneCheckLimit:
    """Consistency verification bounds for one observable bone metric."""

    max_cv_pct: float | None
    max_abs_dev_cm: float
    max_median_abs_dev_cm: float


@dataclass(frozen=True, slots=True)
class UserConsistencySpec:
    """Physics-grounded consistency specification for one user pool."""

    user: str
    is_9t: bool
    require_arms_solved: bool
    expected_floor_mismatch_rate: float  # 0.0 (zero FP) or 1.0 (100% TP)
    min_raw_floor_offset_cm: float | None  # set for true shifted-floor users
    expected_polarity_faults: Mapping[str, str]  # e.g. {"HIP": "Rz180"} or {}
    bone_limits: Mapping[str, BoneCheckLimit]


USER_CONSISTENCY_SPECS: dict[str, UserConsistencySpec] = {
    "nikki": UserConsistencySpec(
        user="nikki",
        is_9t=True,
        require_arms_solved=True,
        expected_floor_mismatch_rate=0.0,
        min_raw_floor_offset_cm=None,
        expected_polarity_faults={},
        bone_limits={
            "eyeHeight": BoneCheckLimit(max_cv_pct=2.0, max_abs_dev_cm=3.5, max_median_abs_dev_cm=2.0),
            "headShift": BoneCheckLimit(max_cv_pct=8.0, max_abs_dev_cm=2.0, max_median_abs_dev_cm=1.2),
            "neckLength": BoneCheckLimit(max_cv_pct=15.0, max_abs_dev_cm=2.5, max_median_abs_dev_cm=1.5),
            "torsoTotal": BoneCheckLimit(max_cv_pct=4.0, max_abs_dev_cm=3.5, max_median_abs_dev_cm=2.0),
            "upperLegLength": BoneCheckLimit(max_cv_pct=3.0, max_abs_dev_cm=2.5, max_median_abs_dev_cm=1.5),
            "lowerLegLength": BoneCheckLimit(max_cv_pct=3.5, max_abs_dev_cm=2.8, max_median_abs_dev_cm=1.5),
            "upperArmLength": BoneCheckLimit(max_cv_pct=7.0, max_abs_dev_cm=3.5, max_median_abs_dev_cm=2.0),
            "lowerArmLength": BoneCheckLimit(max_cv_pct=6.0, max_abs_dev_cm=2.5, max_median_abs_dev_cm=1.5),
        },
    ),
    "user1": UserConsistencySpec(
        user="user1",
        is_9t=False,
        require_arms_solved=False,
        expected_floor_mismatch_rate=0.0,
        min_raw_floor_offset_cm=None,
        expected_polarity_faults={"HIP": "Rz180"},
        bone_limits={
            "eyeHeight": BoneCheckLimit(max_cv_pct=2.0, max_abs_dev_cm=3.0, max_median_abs_dev_cm=2.0),
            "headShift": BoneCheckLimit(max_cv_pct=16.0, max_abs_dev_cm=2.8, max_median_abs_dev_cm=1.5),
            "neckLength": BoneCheckLimit(max_cv_pct=12.0, max_abs_dev_cm=2.5, max_median_abs_dev_cm=1.5),
            "torsoTotal": BoneCheckLimit(max_cv_pct=3.5, max_abs_dev_cm=2.5, max_median_abs_dev_cm=1.5),
            "upperLegLength": BoneCheckLimit(max_cv_pct=3.0, max_abs_dev_cm=2.5, max_median_abs_dev_cm=1.5),
            "lowerLegLength": BoneCheckLimit(max_cv_pct=3.0, max_abs_dev_cm=2.5, max_median_abs_dev_cm=1.5),
        },
    ),
    "user2": UserConsistencySpec(
        user="user2",
        is_9t=False,
        require_arms_solved=False,
        expected_floor_mismatch_rate=1.0,
        min_raw_floor_offset_cm=10.0,
        expected_polarity_faults={},
        bone_limits={
            "eyeHeight": BoneCheckLimit(max_cv_pct=3.0, max_abs_dev_cm=4.0, max_median_abs_dev_cm=2.5),
            "headShift": BoneCheckLimit(max_cv_pct=10.0, max_abs_dev_cm=2.0, max_median_abs_dev_cm=1.5),
            # Only n=2 floor-free captures (235908 had shallow head pitch), so cap dev rather than n=2 CV.
            "neckLength": BoneCheckLimit(max_cv_pct=None, max_abs_dev_cm=3.8, max_median_abs_dev_cm=2.0),
            "torsoTotal": BoneCheckLimit(max_cv_pct=12.0, max_abs_dev_cm=8.0, max_median_abs_dev_cm=4.5),
            "upperLegLength": BoneCheckLimit(max_cv_pct=3.0, max_abs_dev_cm=2.5, max_median_abs_dev_cm=1.5),
            # Floor-free alpha_fl=0 with LLG=0.00..0.36 vs manual tape shin (40.78 cm).
            "lowerLegLength": BoneCheckLimit(max_cv_pct=8.5, max_abs_dev_cm=5.5, max_median_abs_dev_cm=3.8),
        },
    ),
}


def _r(val: float, digits: int = 3) -> float:
    if not math.isfinite(val):
        return 0.0
    out = round(float(val), digits)
    return 0.0 if out == 0.0 else out


def _worker_init() -> None:
    _pin_single_thread_env()
    if (
        sys.platform.startswith("linux")
        and platform.machine().lower() in ("aarch64", "arm64")
        and (os.cpu_count() or 0) == 20
        and hasattr(os, "sched_setaffinity")
    ):
        try:
            os.sched_setaffinity(0, set(range(20)) - {0, 10})
        except Exception:
            pass


def _norm_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert SLIMEHR1 [x, y, z, w] quaternion array to normalized [w, x, y, z] float64."""
    qf = np.asarray(q_xyzw, dtype=np.float64)
    n2 = np.sum(qf * qf, axis=-1, keepdims=True)
    good = np.all(np.isfinite(qf), axis=-1, keepdims=True) & (n2 > 1e-12)
    inv = np.where(good, 1.0 / np.sqrt(np.where(good, n2, 1.0)), 0.0)
    qn = qf * inv
    out = np.empty_like(qn)
    out[..., 0] = qn[..., 3]
    out[..., 1] = qn[..., 0]
    out[..., 2] = qn[..., 1]
    out[..., 3] = qn[..., 2]
    bad = ~good[..., 0]
    if np.any(bad):
        out[bad] = (1.0, 0.0, 0.0, 0.0)
    return np.ascontiguousarray(out, dtype=np.float64)


def load_etalon_proportions(path: Path | None = None) -> dict[str, Any]:
    """Load canonical per-user proportion profiles from etalon/user_proportions.json."""
    target = ETALON_PROPORTIONS_PATH if path is None else Path(path)
    return json.loads(target.read_text(encoding="utf-8"))


def resolve_session_roots(repo_root: Path | None = None) -> tuple[Path | None, Path | None]:
    """Resolve (sessions_highrate_dir, sessions_users_dir) cross-platform."""
    root = REPO_ROOT if repo_root is None else Path(repo_root)

    sessions_dir: Path | None = None
    for env_key in ("SHARK_SESSIONS_DIR", "SHARK_PY_RECORDINGS_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw and Path(raw).is_dir():
            sessions_dir = Path(raw)
            break
    if sessions_dir is None:
        cand = root / "sessions_highrate"
        if cand.is_dir():
            sessions_dir = cand

    users_dir: Path | None = None
    raw_u = os.environ.get("SHARK_USERS_DIR", "").strip()
    if raw_u and Path(raw_u).is_dir():
        users_dir = Path(raw_u)
    else:
        cand_u = root / "sessions_users"
        if cand_u.is_dir():
            users_dir = cand_u

    return sessions_dir, users_dir


def resolve_user_pool_jobs(
    user: str,
    user_profile: Mapping[str, Any],
    sessions_dir: Path | None,
    users_dir: Path | None,
) -> tuple[list[dict[str, Any]], list[str], list[str], list[str]]:
    """Resolve runnable jobs for one user from its etalon source_pool.

    Returns (jobs, skipped_optional, missing_required, manual_anchors).
    """
    source_pool = user_profile.get("source_pool", [])
    jobs: list[dict[str, Any]] = []
    skipped_optional: list[str] = []
    missing_required: list[str] = []
    manual_anchors: list[str] = []

    for entry in source_pool:
        if isinstance(entry, str):
            if entry in MANUAL_ANCHOR_LABELS:
                manual_anchors.append(entry)
                continue
            spec = CAPTURE_WINDOW_REGISTRY.get(entry)
            if spec is None:
                missing_required.append(f"{entry} (unregistered source_pool label)")
                continue
        elif isinstance(entry, Mapping):
            spec = CaptureWindowSpec(
                label=str(entry["label"]),
                root_kind=str(entry.get("root_kind", "sessions_highrate")),
                rel_path=str(entry["rel_path"]),
                t0=float(entry["t0"]),
                t1=float(entry["t1"]),
                notes=str(entry.get("notes", "")),
            )
        else:
            missing_required.append(f"{entry!r} (invalid source_pool entry)")
            continue

        base = sessions_dir if spec.root_kind == "sessions_highrate" else users_dir
        path = (base / Path(spec.rel_path)) if base is not None else None
        if path is not None and path.is_file():
            jobs.append(
                {
                    "user": user,
                    "label": spec.label,
                    "root_kind": spec.root_kind,
                    "rel_path": spec.rel_path,
                    "path": str(path),
                    "t0": float(spec.t0),
                    "t1": float(spec.t1),
                    "notes": spec.notes,
                }
            )
        elif spec.root_kind == "sessions_users":
            skipped_optional.append(spec.label)
        else:
            missing_required.append(f"{spec.label} ({spec.rel_path})")

    return jobs, skipped_optional, missing_required, manual_anchors


def load_slimebin_capture_input(
    slimebin_path: str | Path,
    t0_s: float,
    t1_s: float,
    *,
    stride: int = 1,
) -> CaptureInput:
    """Load a SLIMEHR1 (.slimebin) time slice into UnifiedCalibrationSolver CaptureInput."""
    eff_stride = max(1, int(stride))
    with load_slimebin(slimebin_path, use_memmap=True, run_prescan=False) as rec:
        n_total = rec.n_frames
        if n_total <= 0:
            raise ValueError(f"Empty SLIMEHR1 recording: {slimebin_path}")

        na = rec.records["nano_time"]
        t0_ns = int(na[0])
        i0 = 0 if t0_s <= 0.0 else int(np.searchsorted(na, t0_ns + int(t0_s * 1e9), side="left"))
        i0 = max(0, min(i0, n_total - 1))
        if not math.isfinite(t1_s):
            i1 = n_total
        else:
            i1 = int(np.searchsorted(na, t0_ns + int(t1_s * 1e9), side="left"))
            i1 = max(i0 + 1, min(i1, n_total))

        sel = rec.records[i0:i1:eff_stride]
        n = int(sel.shape[0])
        if n == 0:
            raise ValueError(f"Empty slice [{t0_s}, {t1_s}] in {slimebin_path}")

        raw_flags = np.asarray(sel["flags"], dtype=np.uint32)
        raw_hmd_pos = np.asarray(sel["native"]["pos"][:, 0, :], dtype=np.float64)
        raw_hmd_age = np.asarray(sel["native"]["age_ms"][:, 0], dtype=np.float64)
        valid_frame = (
            ((raw_flags & np.uint32(HR_FLAG_PAUSE_TRACKING)) == 0)
            & ((raw_flags & np.uint32(HR_FLAG_HMD_CONN)) != 0)
            & np.isfinite(raw_hmd_age)
            & (raw_hmd_age <= 100.0)
            & np.all(np.isfinite(raw_hmd_pos), axis=1)
        )
        if not np.all(valid_frame):
            sel = sel[valid_frame]
        n = int(sel.shape[0])
        if n == 0:
            raise ValueError(f"Empty valid slice [{t0_s}, {t1_s}] after HMD/pause filtering in {slimebin_path}")

        t_abs = (np.asarray(sel["nano_time"], dtype=np.int64) - t0_ns).astype(np.float64) * 1e-9
        t_sec = np.ascontiguousarray(t_abs - float(t0_s), dtype=np.float64)
        flags = np.ascontiguousarray(sel["flags"], dtype=np.uint32)

        hmd_pos = np.ascontiguousarray(sel["native"]["pos"][:, 0, :], dtype=np.float64)
        hmd_rot = _norm_xyzw_to_wxyz(sel["native"]["rot"][:, 0, :])

        has_l = np.ascontiguousarray((flags & np.uint32(HR_FLAG_L_HAND_CONN)) != 0, dtype=np.bool_)
        has_r = np.ascontiguousarray((flags & np.uint32(HR_FLAG_R_HAND_CONN)) != 0, dtype=np.bool_)
        hand_pos_l = np.ascontiguousarray(sel["native"]["pos"][:, 1, :], dtype=np.float64)
        hand_pos_r = np.ascontiguousarray(sel["native"]["pos"][:, 2, :], dtype=np.float64)
        hand_pos_l[~has_l] = 0.0
        hand_pos_r[~has_r] = 0.0
        hand_rot_l = _norm_xyzw_to_wxyz(sel["native"]["rot"][:, 1, :])
        hand_rot_r = _norm_xyzw_to_wxyz(sel["native"]["rot"][:, 2, :])

        k_slots = MAX_BODY_SLOTS
        q_raw = np.zeros((n, k_slots, 4), dtype=np.float64)
        q_raw[..., 0] = 1.0
        q_raw[:, :9, :] = _norm_xyzw_to_wxyz(sel["imu"]["raw_rot"])

        a_raw = np.zeros((n, k_slots, 3), dtype=np.float64)
        a_raw[:, :9, :] = np.asarray(sel["imu"]["lin_acc"], dtype=np.float64)
        bad_a = ~np.isfinite(a_raw)
        if np.any(bad_a):
            a_raw[bad_a] = 0.0

        ages = np.asarray(sel["imu"]["age_ms"], dtype=np.float64)
        conn_ps = np.zeros((n, k_slots), dtype=np.bool_)
        fresh_ps = np.zeros((n, k_slots), dtype=np.bool_)
        for j in range(9):
            cj = (flags & np.uint32(1 << (HR_FLAG_IMU_CONN_BASE + j))) != 0
            conn_ps[:, j] = cj
            fresh_ps[:, j] = cj & (ages[:, j] > -0.5) & (ages[:, j] <= 100.0)

        bits = (1 << np.arange(k_slots, dtype=np.int32))[None, :]
        conn_mask = np.ascontiguousarray(np.sum(conn_ps.astype(np.int32) * bits, axis=1), dtype=np.int32)
        fresh_mask = np.ascontiguousarray(np.sum(fresh_ps.astype(np.int32) * bits, axis=1), dtype=np.int32)

    any_l = bool(np.any(has_l))
    any_r = bool(np.any(has_r))
    return CaptureInput(
        n_frames=n,
        k_slots=k_slots,
        t_sec=t_sec,
        hmd_pos=hmd_pos,
        hmd_rot=hmd_rot,
        conn_mask=conn_mask,
        fresh_mask=fresh_mask,
        conn_per_slot=None,
        fresh_per_slot=None,
        q_raw=q_raw,
        a_raw=a_raw,
        has_hand_l=has_l if any_l else None,
        hand_pos_l=hand_pos_l if any_l else None,
        has_hand_rot_l=has_l.copy() if any_l else None,
        hand_rot_l=hand_rot_l if any_l else None,
        hand_need_reset_l=np.ones(n, dtype=np.bool_) if any_l else None,
        has_hand_r=has_r if any_r else None,
        hand_pos_r=hand_pos_r if any_r else None,
        has_hand_rot_r=has_r.copy() if any_r else None,
        hand_rot_r=hand_rot_r if any_r else None,
        hand_need_reset_r=np.ones(n, dtype=np.bool_) if any_r else None,
        slot_mapping=np.arange(k_slots, dtype=np.int32),
        is_imu=np.ones(k_slots, dtype=np.bool_),
        has_acceleration=np.ones(k_slots, dtype=np.bool_),
        quat_order="wxyz",
    )


def _solve_one_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """Run UnifiedCalibrationSolver (cold RAW_DEFAULT) on one capture window."""
    t_wall0 = time.perf_counter()
    path = Path(str(job["path"]))
    t0 = float(job["t0"])
    t1 = float(job["t1"])

    cap = load_slimebin_capture_input(path, t0, t1, stride=1)
    cfg = SolveConfig(
        fixed_bone_lengths=False,
        initial_bone_lengths_m=RAW_DEFAULT_BONES_13.copy(),
        prior_status=ProportionsStatus.RAW_DEFAULT,
        y_floor_hint_m=0.0,
        enable_o24_polarity_check=True,
        enable_role_verification=True,
        enable_drift_splines=True,
        compute_strap_warm_start=True,
    )
    res = UnifiedCalibrationSolver.solve(cap, cfg)
    elapsed_s = time.perf_counter() - t_wall0

    bones_cm = {BONE_KEYS_13[i]: _r(float(res.bone_lengths_m[i]) * 100.0, 3) for i in range(NUM_BONES)}
    bones_cm["torsoTotal"] = _r(
        bones_cm["upperChestLength"] + bones_cm["chestLength"] + bones_cm["waistLength"],
        3,
    )
    bones_cm["spinePlusHip"] = _r(bones_cm["torsoTotal"] + bones_cm["hipLength"], 3)
    bones_cm["legsTotal"] = _r(bones_cm["upperLegLength"] + bones_cm["lowerLegLength"], 3)
    bones_cm["armsTotal"] = _r(bones_cm["upperArmLength"] + bones_cm["lowerArmLength"], 3)
    bones_cm["eyeHeight"] = _r(float(res.eye_height_m) * 100.0, 3)

    gamma_map = {BONE_KEYS_13[i]: _r(float(res.bone_gamma[i]), 3) for i in range(NUM_BONES)}
    sigma_cm = {BONE_KEYS_13[i]: _r(float(res.bone_sigma_m[i]) * 100.0, 3) for i in range(NUM_BONES)}

    pol_faults = [
        {
            "slot": SLOT_NAMES[int(f.slot)] if 0 <= int(f.slot) < len(SLOT_NAMES) else str(int(f.slot)),
            "label": str(f.label),
            "votes": int(f.votes),
            "r2": _r(float(f.r2), 3),
        }
        for f in res.accel_polarity_faults
    ]

    return {
        "user": str(job["user"]),
        "label": str(job["label"]),
        "file": path.name,
        "t0": t0,
        "t1": t1,
        "n_frames": int(cap.n_frames),
        "elapsed_s": _r(elapsed_s, 3),
        "solved": bool(res.solved),
        "message": str(res.message),
        "bones_cm": bones_cm,
        "bone_gamma": gamma_map,
        "bone_sigma_cm": sigma_cm,
        "eye_height_cm": _r(float(res.eye_height_m) * 100.0, 3),
        "full_height_cm": _r(float(res.estimated_full_height_m) * 100.0, 3),
        "hmd_stand_y_cm": _r(float(res.hmd_stand_y_m) * 100.0, 3),
        "raw_floor_offset_cm": _r(float(res.raw_floor_offset_m) * 100.0, 3),
        "y_floor_cm": _r(float(res.y_floor_m) * 100.0, 3),
        "z_floor": _r(float(res.z_floor), 3),
        "floor_mismatch_detected": bool(res.floor_mismatch_detected),
        "floor_branch": str(res.floor_branch),
        "arms_solved": bool(res.arms_solved),
        "arm_rms_cm": _r(float(res.arm_rms_cm), 3),
        "chi2_per_dof": _r(float(res.chi2_per_dof), 4),
        "polarity_faults": pol_faults,
        "swap_candidates": [str(s) for s in res.swap_candidates],
    }


def _canonical_bone_cm(profile: Mapping[str, Any], key: str) -> float:
    """Return canonical bone metric in cm from an etalon/user_proportions.json user entry."""
    bo = profile["boneOffsets"]
    if key == "eyeHeight":
        derived = profile.get("derived_m") or {}
        if "eyeHeightFromOffsets" in derived:
            return float(derived["eyeHeightFromOffsets"]) * 100.0
        return (
            float(bo["neckLength"])
            + float(bo["upperChestLength"])
            + float(bo["chestLength"])
            + float(bo["waistLength"])
            + float(bo["hipLength"])
            + float(bo["upperLegLength"])
            + float(bo["lowerLegLength"])
        ) * 100.0
    if key == "torsoTotal":
        return (float(bo["upperChestLength"]) + float(bo["chestLength"]) + float(bo["waistLength"])) * 100.0
    if key == "legsTotal":
        return (float(bo["upperLegLength"]) + float(bo["lowerLegLength"])) * 100.0
    if key == "armsTotal":
        return (float(bo["upperArmLength"]) + float(bo["lowerArmLength"])) * 100.0
    return float(bo[key]) * 100.0


def _extract_capture_bone_cm(cap_res: Mapping[str, Any], key: str) -> float | None:
    bones = cap_res.get("bones_cm") or {}
    if key == "eyeHeight":
        val = cap_res.get("eye_height_cm", bones.get("eyeHeight"))
        return None if val is None else float(val)
    if key == "torsoTotal":
        if "torsoTotal" in bones:
            return float(bones["torsoTotal"])
        if all(k in bones for k in ("upperChestLength", "chestLength", "waistLength")):
            return float(bones["upperChestLength"]) + float(bones["chestLength"]) + float(bones["waistLength"])
        return None
    if key in bones:
        return float(bones[key])
    return None


def _summarize_bone_values(values_cm: Sequence[float], canonical_cm: float) -> dict[str, Any]:
    n = len(values_cm)
    if n == 0:
        return {
            "n": 0,
            "canonical_cm": _r(canonical_cm, 3),
            "mean_cm": None,
            "median_cm": None,
            "std_cm": None,
            "cv_pct": None,
            "min_cm": None,
            "max_cm": None,
            "median_dev_cm": None,
            "max_abs_dev_cm": None,
        }
    arr = np.asarray(values_cm, dtype=np.float64)
    mean_v = float(np.mean(arr))
    med_v = float(np.median(arr))
    std_v = float(np.std(arr, ddof=1)) if n >= 2 else 0.0
    cv_v = (100.0 * std_v / abs(mean_v)) if (n >= 2 and abs(mean_v) > 1e-6) else 0.0
    max_abs_dev = float(np.max(np.abs(arr - canonical_cm)))
    return {
        "n": n,
        "canonical_cm": _r(canonical_cm, 3),
        "mean_cm": _r(mean_v, 3),
        "median_cm": _r(med_v, 3),
        "std_cm": _r(std_v, 3),
        "cv_pct": _r(cv_v, 3),
        "min_cm": _r(float(np.min(arr)), 3),
        "max_cm": _r(float(np.max(arr)), 3),
        "median_dev_cm": _r(med_v - canonical_cm, 3),
        "max_abs_dev_cm": _r(max_abs_dev, 3),
    }


def _normalize_polarity_map(faults: Sequence[Mapping[str, Any]] | Mapping[str, str] | None) -> dict[str, str]:
    if faults is None:
        return {}
    if isinstance(faults, Mapping):
        return {str(k): str(v) for k, v in faults.items()}
    out: dict[str, str] = {}
    for item in faults:
        out[str(item["slot"])] = str(item["label"])
    return out


def evaluate_user_consistency(
    user: str,
    canonical_user_profile: Mapping[str, Any],
    capture_results: Sequence[Mapping[str, Any]],
    *,
    skipped_optional: Sequence[str] = (),
    missing_required: Sequence[str] = (),
    spec: UserConsistencySpec | None = None,
) -> dict[str, Any]:
    """Evaluate per-user proportions consistency, floor flags, and O_24 polarity.

    Pure function suitable for both CLI verification and fast unit testing on
    synthetic good vs regressed capture pools.
    """
    eff_spec = USER_CONSISTENCY_SPECS.get(user) if spec is None else spec
    if eff_spec is None:
        raise KeyError(f"Unknown user consistency specification: {user!r}")

    skipped_list = [str(x) for x in skipped_optional]
    missing_list = [str(x) for x in missing_required]
    n_caps = len(capture_results)

    if missing_list:
        failures = [f"{user}: missing required capture(s): {', '.join(missing_list)}"]
        return {
            "user": user,
            "status": "FAIL",
            "passed": False,
            "n_captures": n_caps,
            "n_solved": 0,
            "skipped_optional": skipped_list,
            "missing_required": missing_list,
            "bones": {},
            "floor_mismatch": {"passed": False, "failures": []},
            "polarity": {"passed": False, "failures": []},
            "failures": failures,
        }

    if n_caps == 0:
        if skipped_list:
            return {
                "user": user,
                "status": "SKIPPED_MISSING_OPTIONAL_DATA",
                "passed": True,
                "n_captures": 0,
                "n_solved": 0,
                "skipped_optional": skipped_list,
                "missing_required": [],
                "bones": {},
                "floor_mismatch": {
                    "expected_rate": eff_spec.expected_floor_mismatch_rate,
                    "observed_count": 0,
                    "total": 0,
                    "observed_rate": None,
                    "raw_floor_offset_cm_values": [],
                    "passed": True,
                    "failures": [],
                },
                "polarity": {
                    "expected_faults": dict(eff_spec.expected_polarity_faults),
                    "exact_match_count": 0,
                    "total": 0,
                    "per_capture": {},
                    "passed": True,
                    "failures": [],
                },
                "failures": [],
            }
        return {
            "user": user,
            "status": "FAIL",
            "passed": False,
            "n_captures": 0,
            "n_solved": 0,
            "skipped_optional": [],
            "missing_required": [],
            "bones": {},
            "floor_mismatch": {"passed": False, "failures": [f"{user}: zero captures evaluated"]},
            "polarity": {"passed": False, "failures": []},
            "failures": [f"{user}: zero captures evaluated"],
        }

    failures: list[str] = []

    # 1. Solve completion and 9T arm solve checks
    solved_caps = [r for r in capture_results if bool(r.get("solved", False))]
    n_solved = len(solved_caps)
    if n_solved != n_caps:
        unsolved = [str(r.get("label", "?")) for r in capture_results if not bool(r.get("solved", False))]
        failures.append(f"{user}: unsolved capture(s) ({n_solved}/{n_caps}): {', '.join(unsolved)}")

    if eff_spec.require_arms_solved:
        no_arms = [str(r.get("label", "?")) for r in solved_caps if not bool(r.get("arms_solved", False))]
        if no_arms:
            failures.append(f"{user}: arms_solved=False on 9T capture(s): {', '.join(no_arms)}")

    # 2. Per-bone cross-capture consistency vs canonical etalon/user_proportions.json
    bones_report: dict[str, dict[str, Any]] = {}
    for bone_key, lim in eff_spec.bone_limits.items():
        canon_cm = _canonical_bone_cm(canonical_user_profile, bone_key)
        vals: list[float] = []
        for r in solved_caps:
            v = _extract_capture_bone_cm(r, bone_key)
            if v is not None and math.isfinite(v):
                vals.append(v)
        st = _summarize_bone_values(vals, canon_cm)
        b_fails: list[str] = []
        if len(vals) != len(solved_caps) or len(vals) == 0:
            b_fails.append(f"{user}.{bone_key}: missing solved values ({len(vals)}/{len(solved_caps)})")
        else:
            if lim.max_cv_pct is not None and st["cv_pct"] is not None and float(st["cv_pct"]) > lim.max_cv_pct:
                b_fails.append(
                    f"{user}.{bone_key}: CV={st['cv_pct']:.2f}% > {lim.max_cv_pct:.2f}% "
                    f"(std={st['std_cm']:.2f} cm, range={st['min_cm']:.2f}..{st['max_cm']:.2f} cm)"
                )
            if st["max_abs_dev_cm"] is not None and float(st["max_abs_dev_cm"]) > lim.max_abs_dev_cm:
                b_fails.append(
                    f"{user}.{bone_key}: max_abs_dev={st['max_abs_dev_cm']:.2f} cm > {lim.max_abs_dev_cm:.2f} cm "
                    f"(canonical={st['canonical_cm']:.2f} cm, range={st['min_cm']:.2f}..{st['max_cm']:.2f} cm)"
                )
            if st["median_dev_cm"] is not None and abs(float(st["median_dev_cm"])) > lim.max_median_abs_dev_cm:
                b_fails.append(
                    f"{user}.{bone_key}: |median_dev|={abs(float(st['median_dev_cm'])):.2f} cm > "
                    f"{lim.max_median_abs_dev_cm:.2f} cm (median={st['median_cm']:.2f} vs canonical={st['canonical_cm']:.2f} cm)"
                )
        st["limits"] = {
            "max_cv_pct": lim.max_cv_pct,
            "max_abs_dev_cm": lim.max_abs_dev_cm,
            "max_median_abs_dev_cm": lim.max_median_abs_dev_cm,
        }
        st["passed"] = not b_fails
        st["failures"] = b_fails
        bones_report[bone_key] = st
        failures.extend(b_fails)

    # 3. Floor-mismatch flag classification
    fl_fails: list[str] = []
    mis_flags = [bool(r.get("floor_mismatch_detected", False)) for r in capture_results]
    raw_fl_vals = [_r(float(r.get("raw_floor_offset_cm", 0.0)), 3) for r in capture_results]
    mis_cnt = sum(1 for f in mis_flags if f)
    mis_rate = mis_cnt / float(n_caps)
    if eff_spec.expected_floor_mismatch_rate == 0.0 and mis_cnt > 0:
        bad_lbls = [
            f"{r.get('label', '?')}({float(r.get('raw_floor_offset_cm', 0.0)):+.2f} cm)"
            for r, f in zip(capture_results, mis_flags)
            if f
        ]
        fl_fails.append(f"{user}: floor_mismatch FP ({mis_cnt}/{n_caps}): {', '.join(bad_lbls)}")
    elif eff_spec.expected_floor_mismatch_rate == 1.0 and mis_cnt < n_caps:
        bad_lbls = [
            f"{r.get('label', '?')}({float(r.get('raw_floor_offset_cm', 0.0)):+.2f} cm)"
            for r, f in zip(capture_results, mis_flags)
            if not f
        ]
        fl_fails.append(f"{user}: floor_mismatch FN ({mis_cnt}/{n_caps} detected): {', '.join(bad_lbls)}")
    if eff_spec.min_raw_floor_offset_cm is not None:
        low_fl = [
            f"{r.get('label', '?')}({float(r.get('raw_floor_offset_cm', 0.0)):+.2f} cm)"
            for r in capture_results
            if float(r.get("raw_floor_offset_cm", 0.0)) < eff_spec.min_raw_floor_offset_cm
        ]
        if low_fl:
            fl_fails.append(
                f"{user}: raw_floor_offset_cm < {eff_spec.min_raw_floor_offset_cm:.1f} cm on {', '.join(low_fl)}"
            )
    floor_report = {
        "expected_rate": eff_spec.expected_floor_mismatch_rate,
        "observed_count": mis_cnt,
        "total": n_caps,
        "observed_rate": _r(mis_rate, 4),
        "raw_floor_offset_cm_values": raw_fl_vals,
        "passed": not fl_fails,
        "failures": fl_fails,
    }
    failures.extend(fl_fails)

    # 4. O_24 accelerometer polarity detection
    pol_fails: list[str] = []
    expected_pol = dict(eff_spec.expected_polarity_faults)
    per_cap_pol: dict[str, dict[str, str]] = {}
    exact_matches = 0
    for r in capture_results:
        lbl = str(r.get("label", "?"))
        got = _normalize_polarity_map(r.get("polarity_faults"))
        per_cap_pol[lbl] = got
        if got == expected_pol:
            exact_matches += 1
        else:
            pol_fails.append(f"{user}.{lbl}: polarity={got} != expected={expected_pol}")
    pol_report = {
        "expected_faults": expected_pol,
        "exact_match_count": exact_matches,
        "total": n_caps,
        "per_capture": per_cap_pol,
        "passed": not pol_fails,
        "failures": pol_fails,
    }
    failures.extend(pol_fails)

    passed = not failures
    return {
        "user": user,
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "n_captures": n_caps,
        "n_solved": n_solved,
        "skipped_optional": skipped_list,
        "missing_required": [],
        "bones": bones_report,
        "floor_mismatch": floor_report,
        "polarity": pol_report,
        "failures": failures,
    }


def build_draft_proportions(
    etalon: Mapping[str, Any],
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a refreshed etalon-compatible draft JSON from measured pool medians."""
    draft = copy.deepcopy(dict(etalon))
    draft["generated_at"] = time.strftime("%Y-%m-%d")
    users_out = draft.get("users", {})
    rep_users = report.get("users", {})

    for user, u_rep in rep_users.items():
        if user not in users_out or u_rep.get("n_solved", 0) <= 0:
            continue
        u_entry = users_out[user]
        bo = u_entry["boneOffsets"]
        caps = [r for r in u_rep.get("captures", []) if bool(r.get("solved", False))]
        if not caps:
            continue
        high_obs = set((u_entry.get("bone_provenance") or {}).get("solved_high_obs", ()))
        for bkey in BONE_KEYS_13:
            if bkey not in high_obs:
                continue
            vals = [float(c["bones_cm"][bkey]) / 100.0 for c in caps if bkey in (c.get("bones_cm") or {})]
            if vals:
                bo[bkey] = _r(float(np.median(vals)), 4)

        torso = float(bo["upperChestLength"]) + float(bo["chestLength"]) + float(bo["waistLength"])
        spine_hip = torso + float(bo["hipLength"])
        legs = float(bo["upperLegLength"]) + float(bo["lowerLegLength"])
        arms = float(bo["upperArmLength"]) + float(bo["lowerArmLength"])
        eye_from_off = float(bo["neckLength"]) + spine_hip + legs
        derived = u_entry.setdefault("derived_m", {})
        derived["eyeHeightFromOffsets"] = _r(eye_from_off, 4)
        derived["estimatedFullHeight"] = _r(eye_from_off / EYE_TO_FULL_RATIO, 4)
        derived["torsoTotal"] = _r(torso, 4)
        derived["spinePlusHip"] = _r(spine_hip, 4)
        derived["legsTotal"] = _r(legs, 4)
        derived["armsTotal"] = _r(arms, 4)
        eye_vals = [float(c["eye_height_cm"]) / 100.0 for c in caps if "eye_height_cm" in c]
        if eye_vals and "solvedEyeHeightMedian" in derived:
            derived["solvedEyeHeightMedian"] = _r(float(np.median(eye_vals)), 4)

    return draft


def _warm_jit_once() -> None:
    """Warm lightweight Numba helpers once in parent process before spawning workers."""
    r0 = np.eye(3, dtype=np.float64).ravel()
    out_sb = np.empty(9, dtype=np.float64)
    out_st = np.empty(9, dtype=np.float64)
    compute_stand_canonical_mount(r0, 0.1, -0.2, 0.05, 0.01, -0.01, out_sb, out_st)


def run_proportions_check(
    *,
    users: Sequence[str] = ("nikki", "user1", "user2"),
    etalon_path: Path | None = None,
    repo_root: Path | None = None,
    max_workers: int | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run parallel multi-user proportions consistency verification."""
    t_wall0 = time.perf_counter()
    etalon = load_etalon_proportions(etalon_path)
    sessions_dir, users_dir = resolve_session_roots(repo_root)

    etalon_users = etalon.get("users", {})
    selected_users = list(users)
    for u in selected_users:
        if u not in etalon_users:
            raise ValueError(f"User {u!r} not found in etalon/user_proportions.json")

    all_jobs: list[dict[str, Any]] = []
    user_meta: dict[str, dict[str, Any]] = {}
    for u in selected_users:
        jobs, skip_opt, miss_req, anchors = resolve_user_pool_jobs(u, etalon_users[u], sessions_dir, users_dir)
        user_meta[u] = {
            "n_jobs": len(jobs),
            "skipped_optional": skip_opt,
            "missing_required": miss_req,
            "manual_anchors": anchors,
        }
        all_jobs.extend(jobs)

    auto_cap = default_worker_count()
    if max_workers is not None:
        eff_workers = max(1, min(int(max_workers), auto_cap, max(1, len(all_jobs))))
    elif os.environ.get("PYTEST_XDIST_WORKER"):
        eff_workers = 1
    else:
        eff_workers = max(1, min(auto_cap, max(1, len(all_jobs))))

    if not quiet:
        print(
            f"check_user_proportions: users={','.join(selected_users)} "
            f"jobs={len(all_jobs)} workers={eff_workers} "
            f"sessions_highrate={'OK' if sessions_dir else 'MISSING'} "
            f"sessions_users={'OK' if users_dir else 'ABSENT (optional)'}",
            flush=True,
        )

    raw_results: list[dict[str, Any]] = []
    if all_jobs:
        _warm_jit_once()
        if eff_workers > 1 and len(all_jobs) > 1:
            pool_kw: dict[str, Any] = {
                "max_workers": eff_workers,
                "mp_context": multiprocessing.get_context("spawn"),
                "initializer": _worker_init,
            }
            if "max_tasks_per_child" in inspect.signature(ProcessPoolExecutor).parameters:
                pool_kw["max_tasks_per_child"] = 2
            with ProcessPoolExecutor(**pool_kw) as ex:
                futs = [ex.submit(_solve_one_job, job) for job in all_jobs]
                raw_results = [f.result() for f in futs]
            gc.collect()
        else:
            _worker_init()
            raw_results = [_solve_one_job(job) for job in all_jobs]

    by_user: dict[str, list[dict[str, Any]]] = {u: [] for u in selected_users}
    for r in raw_results:
        by_user[str(r["user"])].append(r)

    user_reports: dict[str, dict[str, Any]] = {}
    overall_passed = True
    for u in selected_users:
        meta = user_meta[u]
        ev = evaluate_user_consistency(
            u,
            etalon_users[u],
            by_user[u],
            skipped_optional=meta["skipped_optional"],
            missing_required=meta["missing_required"],
        )
        ev["manual_anchors"] = meta["manual_anchors"]
        ev["captures"] = by_user[u]
        user_reports[u] = ev
        if not ev["passed"]:
            overall_passed = False

    wall_s = time.perf_counter() - t_wall0
    return {
        "schema_version": 1,
        "etalon_path": str((ETALON_PROPORTIONS_PATH if etalon_path is None else Path(etalon_path)).name),
        "sessions_highrate_present": sessions_dir is not None,
        "sessions_users_present": users_dir is not None,
        "workers": eff_workers,
        "total_jobs": len(all_jobs),
        "wall_s": _r(wall_s, 3),
        "passed": overall_passed,
        "users": user_reports,
    }


def format_report_text(report: Mapping[str, Any]) -> str:
    """Format a compact pure-ASCII verification table for terminal output."""
    lines: list[str] = []
    lines.append(
        f"USER PROPORTIONS CONSISTENCY: {'PASS' if report['passed'] else 'FAIL'} "
        f"(jobs={report['total_jobs']}, workers={report['workers']}, wall={report['wall_s']:.2f}s)"
    )

    for user, urep in report["users"].items():
        status = urep["status"]
        skip_note = ""
        if urep.get("skipped_optional"):
            skip_note = f" [skipped optional sessions_users: {', '.join(urep['skipped_optional'])}]"
        lines.append("")
        lines.append(f"=== {user} ({status}, solved={urep['n_solved']}/{urep['n_captures']}){skip_note} ===")
        if status == "SKIPPED_MISSING_OPTIONAL_DATA":
            lines.append("  Skipped gracefully: optional sessions_users/ captures not present on disk.")
            continue

        fl = urep["floor_mismatch"]
        pol = urep["polarity"]
        lines.append(
            f"  Floor mismatch: {fl['observed_count']}/{fl['total']} "
            f"(expected rate={fl['expected_rate']:.0%}, raw_cm={fl['raw_floor_offset_cm_values']}) "
            f"[{'PASS' if fl['passed'] else 'FAIL'}]"
        )
        lines.append(
            f"  O_24 polarity : {pol['exact_match_count']}/{pol['total']} exact "
            f"(expected={pol['expected_faults']}) [{'PASS' if pol['passed'] else 'FAIL'}]"
        )

        hdr = f"  {'BONE':16s} {'N':>2s} {'CANON':>7s} {'MEDIAN':>7s} {'STD':>6s} {'CV%':>6s} {'MAXDEV':>7s} {'STATUS':>6s}"
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        for bkey, bst in urep["bones"].items():
            med_s = f"{bst['median_cm']:7.2f}" if bst["median_cm"] is not None else "    n/a"
            std_s = f"{bst['std_cm']:6.2f}" if bst["std_cm"] is not None else "   n/a"
            cv_s = f"{bst['cv_pct']:6.2f}" if bst["cv_pct"] is not None else "   n/a"
            dev_s = f"{bst['max_abs_dev_cm']:7.2f}" if bst["max_abs_dev_cm"] is not None else "    n/a"
            st_s = "PASS" if bst["passed"] else "FAIL"
            lines.append(
                f"  {bkey:16s} {bst['n']:2d} {bst['canonical_cm']:7.2f} {med_s} {std_s} {cv_s} {dev_s} {st_s:>6s}"
            )

        if urep["failures"]:
            lines.append("  Failures:")
            for msg in urep["failures"]:
                lines.append(f"    - {msg}")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_user_proportions.py",
        description="Verify per-user proportions consistency against etalon/user_proportions.json.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Return exit code 0 on pass and 1 on any consistency failure.",
    )
    parser.add_argument(
        "--user",
        choices=("all", "nikki", "user1", "user2"),
        default="all",
        help="User profile(s) to check (default: all).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum parallel solver workers (capped by hardware headroom).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write full pure-ASCII JSON report.",
    )
    parser.add_argument(
        "--emit-draft",
        type=str,
        default=None,
        help="Optional path to emit a refreshed canonical user_proportions draft JSON.",
    )
    parser.add_argument(
        "--etalon",
        type=str,
        default=None,
        help="Optional override path to user_proportions.json.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress banner (still prints summary table).",
    )
    args = parser.parse_args(argv)

    users = ("nikki", "user1", "user2") if args.user == "all" else (args.user,)
    etalon_p = Path(args.etalon) if args.etalon else None
    report = run_proportions_check(
        users=users,
        etalon_path=etalon_p,
        max_workers=args.max_workers,
        quiet=bool(args.quiet),
    )

    print(format_report_text(report), flush=True)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    if args.emit_draft:
        etalon = load_etalon_proportions(etalon_p)
        draft = build_draft_proportions(etalon, report)
        draft_p = Path(args.emit_draft)
        draft_p.parent.mkdir(parents=True, exist_ok=True)
        draft_p.write_text(json.dumps(draft, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    if args.verify:
        return 0 if report["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
