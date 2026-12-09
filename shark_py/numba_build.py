"""Two-phase parallel Numba cache builder for shark_py (``python -m shark_py build``).

Phase 1 (1 process):
    Warms fast shared leaf modules (``math_quat``, ``ik_math``, ``bone``, ``tracker``,
    ``human_skeleton``, ``hmd_recenter_guard``, ``session_shift_detector``,
    ``live_swap_monitor``, ``slimebin_feeder``, ``arm_acquisition``, ``tiny_ori``,
    and ``analytical_smooth_spine.compute_raw_deltas_rad_njit``) so Phase 2 child
    processes never race on shared leaf ``.nbi``/``.nbc`` files on Windows.

Phase 2 (parallel disjoint child processes with DAG wave for ``replay_loop``):
    Compiles disjoint targets concurrently under single-threaded BLAS/Numba env:
      - ``seam_otpe``        : OTPE @cfunc seam + replay boundary njit helpers
      - ``seam_ahr``         : AHR @cfunc seam + infer/speculative-5Hz njit helpers
      - ``seam_seated``      : Seated/Lying Drift @cfunc seam + SVF feed helper
      - ``seam_k9``          : High-Disturbance K9 @cfunc seam
      - ``seam_om``          : Online Mounting @cfunc seam
      - ``bgref``            : BgRef ingest @cfunc seam + window solver (sequential in
                               ONE worker to prevent same-file Windows cache races)
      - ``calib_map``        : Wave-3 ``calib_unified_map_kernels.box_lm_step``
      - ``leaf_stay_aligned``: StayAligned leaf (prerequisite of ``replay_loop``, runs in parallel)
      - ``leaf_leg_tweaks``  : LegTweaks leaf (prerequisite of ``replay_loop``, runs in parallel)
      - ``leaf_spine``       : AnalyticalSmoothSpine leaf (prerequisite of ``replay_loop``, runs in parallel)
      - ``replay_loop``      : Decoupled ``replay_loop_kernel.step_chunk_njit`` (starts as soon
                               as its 3 replay leaf prerequisites finish)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from typing import Any, Sequence

from shark_py.numba_cache import (
    current_opt_profile,
    default_pkg_root,
    default_replay_warm_targets,
    expected_nbi_path,
    is_replay_cache_warm,
    prune_cache,
    resolve_cache_root,
)

_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)

REPLAY_PHASE2_TARGETS: tuple[str, ...] = (
    "seam_otpe",
    "seam_ahr",
    "seam_seated",
    "seam_k9",
    "seam_om",
    "bgref",
    "replay_loop",
)

ALL_PHASE2_TARGETS: tuple[str, ...] = REPLAY_PHASE2_TARGETS + ("calib_map",)

_REPLAY_LOOP_PREREQS: tuple[str, ...] = (
    "leaf_stay_aligned",
    "leaf_leg_tweaks",
    "leaf_spine",
)

_TARGET_PRESETS: dict[str, tuple[str, ...]] = {
    "all": ALL_PHASE2_TARGETS,
    "replay": REPLAY_PHASE2_TARGETS,
    "bgref": ("bgref",),
    "calib": ("calib_map",),
}

_VALID_WORKERS = frozenset(("phase1_leaves", *_REPLAY_LOOP_PREREQS, *ALL_PHASE2_TARGETS))


def resolve_targets(raw: str = "all", *, with_calib: bool = False) -> tuple[str, ...]:
    """Parse ``--targets`` preset or comma-separated worker names into ordered unique targets."""
    tokens = [t.strip().lower() for t in str(raw or "all").split(",") if t.strip()]
    if not tokens:
        tokens = ["all"]
    out: list[str] = []
    for tok in tokens:
        if tok in _TARGET_PRESETS:
            for item in _TARGET_PRESETS[tok]:
                if item not in out:
                    out.append(item)
        elif tok in ALL_PHASE2_TARGETS:
            if tok not in out:
                out.append(tok)
        elif tok == "seam_bg_ingest":
            if "bgref" not in out:
                out.append("bgref")
        elif tok == "replay_loop_kernel":
            if "replay_loop" not in out:
                out.append("replay_loop")
        else:
            valid = ", ".join(sorted(set(_TARGET_PRESETS) | set(ALL_PHASE2_TARGETS)))
            raise ValueError(f"Unknown build target {tok!r} (valid: {valid})")
    if with_calib and "calib_map" not in out:
        out.append("calib_map")
    return tuple(out)


BUILD_WORKER_GB = 5.0
MIN_FREE_RAM_GB = 8.0


def compute_worker_count(
    n_targets: int,
    *,
    workers: int | None = None,
    free_cores: int = 1,
) -> int:
    """Compute safe Phase-2 worker count honoring free-core and >= 8 GB RAM headroom (5.0 GB/worker)."""
    if n_targets <= 0:
        return 1
    fc = max(0, int(free_cores))
    n_logical = max(1, int(os.cpu_count() or 2))
    mach = platform.machine().lower()
    is_x86 = any(tok in mach for tok in ("amd64", "x86_64", "i386", "i686", "x86"))
    threads_per_core = 2 if (is_x86 and n_logical >= 4) else 1
    cpu_cap = max(1, n_logical - fc * threads_per_core)

    ram_cap = cpu_cap
    try:
        import psutil  # type: ignore

        avail_gb = float(psutil.virtual_memory().available) / (1024.0 ** 3)
        headroom_gb = max(0.0, avail_gb - MIN_FREE_RAM_GB)
        ram_cap = max(1, int(headroom_gb // BUILD_WORKER_GB)) if avail_gb > MIN_FREE_RAM_GB else 1
    except Exception:
        pass

    safe_cap = max(1, min(cpu_cap, ram_cap))
    if workers is not None:
        return max(1, min(int(workers), safe_cap, n_targets))
    return max(1, min(safe_cap, n_targets))


def _worker_env(*, opt: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for k in _THREAD_ENV_KEYS:
        env[k] = "1"
    if opt is not None and str(opt).strip() != "":
        env["NUMBA_OPT"] = str(opt).strip()
    pkg_parent = str(default_pkg_root().parent)
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
    if pkg_parent not in parts:
        env["PYTHONPATH"] = pkg_parent + (os.pathsep + existing_pp if existing_pp else "")
    return env


def _make_dummy_slimebin_arrays() -> Any:
    import numpy as np
    from shark_py.io.slimebin_feeder import (
        N_IMU,
        N_NATIVE,
        SB_I64_F_END,
        SB_I64_F_START,
        SB_I64_LAYOUT,
        SB_I64_LEN,
        SB_I64_N_FRAMES,
        SB_I64_N_RESETS,
        SB_I64_SEG_RC_BASE,
        SB_I64_SEG_RC_LEN,
        SB_I64_T0_NS,
        SlimebinArrays,
    )

    n = 2
    nano_time = np.array([1_000_000_000_000, 1_000_005_000_000], dtype=np.int64)
    wall_ms = np.array([0, 5], dtype=np.int64)
    flags = np.zeros(n, dtype=np.uint32)
    rc = np.zeros(n, dtype=np.int32)
    nat_pos = np.zeros((n, N_NATIVE, 3), dtype=np.float32)
    nat_rot = np.zeros((n, N_NATIVE, 4), dtype=np.float32)
    nat_rot[:, :, 0] = 1.0
    nat_age = np.zeros((n, N_NATIVE), dtype=np.float32)
    imu_raw_q = np.zeros((n, N_IMU, 4), dtype=np.float32)
    imu_raw_q[:, :, 0] = 1.0
    imu_adj_q = np.zeros((n, N_IMU, 4), dtype=np.float32)
    imu_adj_q[:, :, 0] = 1.0
    imu_acc = np.zeros((n, N_IMU, 3), dtype=np.float32)
    imu_age = np.zeros((n, N_IMU), dtype=np.float32)
    seg_psi_cos = np.ones((1, N_IMU), dtype=np.float64)
    seg_psi_sin = np.zeros((1, N_IMU), dtype=np.float64)
    rc_reset_type = np.zeros(1, dtype=np.int32)
    empty_i32 = np.empty(0, dtype=np.int32)
    use_rmo = np.zeros(1, dtype=np.uint8)
    rmo_rc = np.array([-1], dtype=np.int64)
    rmo_l = np.zeros((N_IMU, 4), dtype=np.float64)
    rmo_r = np.zeros((N_IMU, 4), dtype=np.float64)
    rmo_l[:, 0] = 1.0
    rmo_r[:, 0] = 1.0
    has_hl = np.zeros(1, dtype=np.uint8)
    has_hr = np.zeros(1, dtype=np.uint8)
    meta_i64 = np.zeros(SB_I64_LEN, dtype=np.int64)
    meta_i64[SB_I64_N_FRAMES] = n
    meta_i64[SB_I64_T0_NS] = int(nano_time[0])
    meta_i64[SB_I64_SEG_RC_BASE] = 0
    meta_i64[SB_I64_SEG_RC_LEN] = 1
    meta_i64[SB_I64_N_RESETS] = 0
    meta_i64[SB_I64_F_START] = 0
    meta_i64[SB_I64_F_END] = n
    meta_i64[SB_I64_LAYOUT] = 9
    return SlimebinArrays(
        nano_time, wall_ms, flags, rc,
        nat_pos, nat_rot, nat_age,
        imu_raw_q, imu_adj_q, imu_acc, imu_age,
        seg_psi_cos, seg_psi_sin, rc_reset_type,
        empty_i32, empty_i32, empty_i32, empty_i32,
        use_rmo, rmo_rc, rmo_l, rmo_r,
        has_hl, has_hr, meta_i64,
    )


def _make_minimal_skeleton(*, with_leg_tweaks: bool = False) -> Any:
    from shark_py.slimevr.human_skeleton import HumanSkeleton
    from shark_py.slimevr.leg_tweaks import LegTweaks, LegTweaksConfig
    from shark_py.slimevr.tracker import Tracker, TrackerDataType, TrackerPosition, TrackerStatus

    pos_map = {
        n: TrackerPosition[n]
        for n in (
            "HEAD", "LEFT_HAND", "RIGHT_HAND",
            "HIP", "WAIST", "CHEST",
            "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG",
            "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG",
            "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM",
        )
    }

    def _mk(num: int, name: str, role: str, *, has_pos: bool, is_hmd: bool) -> Tracker:
        is_imu = (not is_hmd) and (not has_pos)
        return Tracker(
            id=num, name=name, position=pos_map[role], status=TrackerStatus.OK,
            has_rot=True, has_pos=has_pos, has_acc=is_imu, is_imu=is_imu,
            allow_reset=False, allow_mounting=False, is_hmd=is_hmd,
            data_type=TrackerDataType.ROTATION,
        )

    trackers = [
        _mk(0, "HEAD", "HEAD", has_pos=True, is_hmd=True),
        _mk(10, "LEFT_HAND", "LEFT_HAND", has_pos=True, is_hmd=False),
        _mk(11, "RIGHT_HAND", "RIGHT_HAND", has_pos=True, is_hmd=False),
    ]
    for j, role in enumerate((
        "HIP", "WAIST", "CHEST",
        "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG",
        "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG",
        "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM",
    )):
        trackers.append(_mk(1 + j, f"SKEL_{role}", role, has_pos=False, is_hmd=False))
    skel = HumanSkeleton(trackers)
    if with_leg_tweaks:
        skel.leg_tweaks = LegTweaks(skel, LegTweaksConfig())
        skel.leg_tweaks.update_config()
    else:
        skel.leg_tweaks = None
    return skel


def _make_raw_pipeline_bundle() -> Any:
    """Build a PipelineBundle using pure-NumPy state factories (zero JIT calls in seamed modules)."""
    from shark_py.shark.analytical_smooth_spine import make_spine_state
    from shark_py.shark.auto_heading_recovery import make_ahr_state
    from shark_py.shark.bg_reference_estimator import make_bgref_state
    from shark_py.shark.front_end_signal_bus import make_front_end_bus_state
    from shark_py.shark.high_disturbance_filter import make_k9_state
    from shark_py.shark.hmd_recenter_guard import make_hmd_recenter_state
    from shark_py.shark.ik_heading_manager import PipelineBundle
    from shark_py.shark.live_swap_monitor import make_live_swap_state
    from shark_py.shark.online_mounting import make_om_state
    from shark_py.shark.otpe import make_otpe_state
    from shark_py.shark.posture_and_standing import make_posture_state
    from shark_py.shark.seated_lying_drift import make_seated_drift_state
    from shark_py.shark.session_shift_detector import make_shift_detector_state
    from shark_py.shark.tracker_accel_polarity import make_accel_polarity_state
    from shark_py.slimevr.human_skeleton import make_skeleton_state
    from shark_py.slimevr.leg_tweaks import make_leg_tweaks_state
    from shark_py.slimevr.stay_aligned import make_stay_aligned_state
    from shark_py.slimevr.tracker import make_tracker_soa

    return PipelineBundle(
        make_tracker_soa(),
        make_skeleton_state(),
        make_stay_aligned_state(),
        make_leg_tweaks_state(),
        make_otpe_state(),
        make_seated_drift_state(),
        make_ahr_state(),
        make_k9_state(),
        make_om_state(),
        make_spine_state(),
        make_hmd_recenter_state(),
        make_accel_polarity_state(enabled=False),
        make_shift_detector_state(),
        make_live_swap_state(),
        make_bgref_state(),
        make_front_end_bus_state(),
        make_posture_state(),
    )


def _warm_phase1_leaves() -> dict[str, Any]:
    """Phase 1 (single process): warm fast shared leaf @njit modules before Phase 2 fan-out."""
    import numpy as np
    from shark_py.io import slimebin_feeder as sf
    from shark_py.shark import (
        analytical_smooth_spine as sp_mod,
        arm_acquisition as aa_mod,
        bg_reference_estimator as bg_mod,
        front_end_signal_bus as feb_mod,
        hmd_recenter_guard as hrg_mod,
        ik_math as im,
        live_swap_monitor as sw_mod,
        posture_and_standing as ps_mod,
        session_shift_detector as sh_mod,
        tiny_ori as to_mod,
    )
    from shark_py.slimevr import (
        bone as bone_mod,
        math_quat as mq,
        tracker as trk_mod,
    )

    # 1. math_quat leaf primitives
    mq.f32(1.0)
    mq.clamp(0.5, 0.0, 1.0)
    mq.wrap_rad(0.5)
    mq.wrap_deg(190.0)
    mq.qmul_s(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    mq.qconj_s(1.0, 0.0, 0.0, 0.0)
    mq.qinv_s(1.0, 0.0, 0.0, 0.0)
    mq.qnorm_s(1.0, 0.0, 0.0, 0.0)
    mq.qrot_s(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    mq.qrot_y_s(0.1)
    mq.qpow_s(1.0, 0.0, 0.0, 0.0, 0.5)
    mq.qtwin_nearest_s(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    mq.qinterp_r_s(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5)
    mq.qlerp_r_s(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5)
    mq.qangle_r_s(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    mq.qfrom_to_s(0.0, 1.0, 0.0, 0.0, 1.0, 0.0)
    m9 = np.eye(3, dtype=np.float64).ravel().copy()
    mq.qto_mat3_s(1.0, 0.0, 0.0, 0.0, m9, 0)
    mq.mat3_to_euler_s(0, m9, 0)

    # 2. ik_math shared FP64 linear algebra / SO(3) leaf primitives
    im.wrap_deg(190.0)
    im.wrap_rad(4.0)
    im.is_finite_xyz(0.0, 1.0, 0.0)
    im.is_finite_quat(1.0, 0.0, 0.0, 0.0)
    im.quat_to_mat3_wxyz(1.0, 0.0, 0.0, 0.0, m9, 0)
    im.mat3_to_quat_wxyz(m9, 0)
    im.hmd_yaw_rad(1.0, 0.0, 0.0, 0.0)
    im.hmd_yaw_rad_from_mat3(m9, 0)
    im.vertical_yaw_rad_from_mat3(m9, 0)
    im.vertical_yaw_deg_from_mat3(m9, 0)
    v3 = np.zeros(3, dtype=np.float64)
    im.safe_so3_log_vec(m9, 0, v3)
    im.rot_y_mat3(0.1, m9, 0)
    im.so3_exp(0.01, 0.02, 0.03, m9, 0)
    im.so3_log(m9, 0, v3, 0)
    spd = np.eye(3, dtype=np.float64).ravel()
    rhs = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    l_buf = np.zeros(9, dtype=np.float64)
    x_buf = np.zeros(3, dtype=np.float64)
    im.solve_spd_cholesky(3, spd, rhs, x_buf, l_buf, 1e-12, False)
    im.solve_from_cholesky_in_place(3, l_buf, rhs, x_buf)
    evals = np.zeros(3, dtype=np.float64)
    evecs = np.zeros(9, dtype=np.float64)
    a_work = np.eye(3, dtype=np.float64).ravel()
    im.cyclic_jacobi_symmetric(3, spd, 0, evals, a_work, evecs, True, 20)
    im.svd_2x2_scatter(1.0, 0.0, 1.0)
    xs = np.array([1.0, 0.0], dtype=np.float64)
    ys = np.array([0.0, 1.0], dtype=np.float64)
    im.huber_2d_yaw_align(xs, ys, xs, ys, 2, np.array([0, 1], dtype=np.int32), np.ones(2, dtype=np.float64), 0.5, 6, 0.25, None)

    # 3. tracker + bone + human_skeleton (without leg_tweaks/stay_aligned so Phase 1 stays fast)
    trk_mod.apply_o24_vec3(0, 0.0, 1.0, 0.0)
    skel = _make_minimal_skeleton(with_leg_tweaks=False)
    trk_mod.tracker_get_right_mount_rot_s_njit(skel.trk_soa, 0)
    trk_mod.tracker_get_right_mount_rot_njit(skel.trk_soa, 0, np.zeros(4, dtype=np.float64))
    bone_mod.set_bone_rot_njit(skel.state.bone_local_rot, skel.state.bone_rot_offset, 0, 1.0, 0.0, 0.0, 0.0)
    skel.update_pose(1_000_000_000)

    # 4. analytical_smooth_spine + front_end_signal_bus + posture_and_standing leaf helpers
    r9 = np.eye(3, dtype=np.float64).ravel().copy()
    r27 = np.tile(r9, 3)
    sp_mod.compute_raw_deltas_rad_njit(r9, r27, np.zeros(4, dtype=np.float64))
    feb_st = feb_mod.make_front_end_bus_state()
    feb_mod.front_end_bus_set_head_neck_njit(feb_st, 0.10, 0.10)
    feb_mod.front_end_bus_step_direct_njit(
        feb_st, 0.005, np.zeros(27, dtype=np.float64), np.tile(r9, 9),
        True, 0.0, 1.6, 0.0, True, 1.0, 0.0, 0.0, 0.0, True,
        True, np.zeros(9, dtype=np.float64), 0.0,
        True, 50.0, np.full(9, 50.0, dtype=np.float64),
        True, True, True, 0,
    )
    feb_mod.front_end_bus_reset_continuity_njit(feb_st)
    ps_st = ps_mod.make_posture_state()
    ps_mod.posture_set_expected_eye_h_njit(ps_st, 1.60)
    ps_mod.posture_step_from_r_adj_njit(
        ps_st, 0.005, 0.0, 1.6, 0.0, True, 1.0, 0.0, 0.0, 0.0, True,
        np.tile(r9, 9), True, False,
    )
    ps_mod.posture_on_pause_or_recenter_njit(ps_st)

    # 5. hmd_recenter_guard, session_shift_detector, live_swap_monitor
    hrg_st = hrg_mod.make_hmd_recenter_state()
    hrg_mod.hrg_update_njit(
        hrg_st, True, np.array([0.0, 1.6, 0.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        False, np.zeros(3, dtype=np.float64),
        np.zeros(9, dtype=np.int32), np.zeros((9, 4), dtype=np.float64), 0, 1_000_000_000,
    )
    sh_st = sh_mod.make_shift_detector_state()
    sh_mod.shift_reset_session_njit(sh_st)
    sh_mod.shift_reset_full_njit(sh_st)
    sh_mod.shift_reset_mounting_njit(sh_st)
    sh_mod.shift_reset_yaw_njit(sh_st)
    sh_mod.shift_reset_recenter_njit(sh_st)
    sw_st = sw_mod.make_live_swap_state()
    sw_mod.live_swap_snapshot_njit(sw_st, 0.0, 0.0, 400, 0.0)

    # 6. slimebin_feeder compiled loaders/extractors (shared between replay_loop and seam_ahr)
    sb = _make_dummy_slimebin_arrays()
    out = sf.allocate_live_pose_out(1, enabled=True)
    cos9 = np.ones(9, dtype=np.float64)
    sin9 = np.zeros(9, dtype=np.float64)
    sf.lookup_seg_psi_njit(sb, 0, cos9, sin9)
    sf.norm_wxyz_f32_s(np.float32(1.0), np.float32(0.0), np.float32(0.0), np.float32(0.0))
    sf.mul_quat_wxyz3_s(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    sf.tick_ns_s(True, 0.0, 1_000_000_000, 0)
    sf.extract_dump_bones_row_njit(
        skel.state.bone_head, skel.state.bone_tail, skel.state.bone_global_rot,
        skel.state.bone_rot_offset, sf.DUMP_BONE_IDX, out.bones, 0,
    )
    sf.extract_computed_leg_pos_row_njit(
        skel.state.comp_pos, skel.state.bone_tail, sf.COMPUTED_LEG_FALLBACK_IDX, out.computed_leg_pos, 0,
    )
    raw_u8 = np.zeros((2, sf.SLIMEHR1_RECORD_BYTES), dtype=np.uint8)
    raw_u8_ro = raw_u8.copy()
    raw_u8_ro.flags.writeable = False
    for u8_buf in (raw_u8, raw_u8_ro):
        sf._extract_hr1_arrays_njit(
            u8_buf.view(np.int64), u8_buf.view(np.uint32), u8_buf.view(np.int32), u8_buf.view(np.float32),
            sb.nano_time, sb.wall_ms, sb.flags, sb.rc,
            sb.nat_pos, sb.nat_rot, sb.nat_age, sb.imu_raw_q, sb.imu_adj_q, sb.imu_acc, sb.imu_age,
        )
    q_xyzw = np.zeros((2, 9, 4), dtype=np.float32)
    q_xyzw[:, :, 3] = 1.0
    sf._seg_psi_njit(q_xyzw, q_xyzw, 0, 2, 1)
    sf._compute_true_fix_deg(q_xyzw[0], q_xyzw[0])
    recs_rw = np.zeros(2, dtype=sf.SLIMEHR1_REC_DTYPE)
    recs_rw["imu"]["raw_rot"][:, :, 3] = 1.0
    recs_rw["imu"]["adj_rot"][:, :, 3] = 1.0
    recs_ro = recs_rw.copy()
    recs_ro.flags.writeable = False
    for rbuf in (recs_rw, recs_ro):
        sf._seg_psi_njit(rbuf["imu"]["raw_rot"], rbuf["imu"]["adj_rot"], 0, 2, 1)

    # 7. tiny_ori leaf kernels (float32, matching live inference)
    x_to = np.zeros((1, 4, 12, 8), dtype=np.float32)
    w_to = np.ones(8, dtype=np.float32)
    b_to = np.zeros(8, dtype=np.float32)
    to_mod._silu_ip(x_to.copy())
    to_mod._ln_act(x_to, w_to, b_to, 1e-5, True)
    to_mod._ln_act(x_to, w_to, b_to, 1e-5, False)
    to_mod._im2col(x_to, 3, 1, 1)

    # 8. arm_acquisition leaf kernels (pure make_bgref_state; zero bgref JIT calls)
    bg_st = bg_mod.make_bgref_state()
    aa_mod.heading_consumer_yaw(bg_st, np.zeros(6, dtype=np.int64), np.zeros(9, dtype=np.float64))
    w_c, _cen, ids_c, used_c = aa_mod._collect(bg_st, 0, 1, 0, 0.25, 0.25, 0.16, 0.06)
    aa_mod._length_scores(
        bg_st.arena_trk_a,
        ids_c,
        used_c,
        0.25,
        np.array([0.0, 1.0], dtype=np.float64),
        np.array([0.25], dtype=np.float64),
        w_c,
        w_c,
    )

    return {"target": "phase1_leaves", "ok": True}


def _warm_leaf_stay_aligned() -> dict[str, Any]:
    from shark_py.slimevr import stay_aligned as sa_mod

    skel = _make_minimal_skeleton(with_leg_tweaks=False)
    sa_st = sa_mod.make_stay_aligned_state()
    sa_mod.stay_aligned_step_njit(sa_st, skel.trk_soa, skel.state, 0, 0.005)
    return {"target": "leaf_stay_aligned", "ok": True}


def _warm_leaf_leg_tweaks() -> dict[str, Any]:
    from shark_py.slimevr import leg_tweaks as lt_mod

    skel = _make_minimal_skeleton(with_leg_tweaks=True)
    skel.update_pose(1_000_000_000)
    lt_mod.leg_tweaks_clear_ring_njit(skel.leg_tweaks.state)
    lt_mod.leg_tweaks_reset_buffer_njit(skel.leg_tweaks.state)
    lt_mod.leg_tweaks_reset_floor_njit(skel.leg_tweaks.state)
    return {"target": "leaf_leg_tweaks", "ok": True}


def _warm_leaf_spine() -> dict[str, Any]:
    from shark_py.shark import analytical_smooth_spine as sp_mod

    skel = _make_minimal_skeleton(with_leg_tweaks=False)
    sp_obj = sp_mod.AnalyticalSmoothSpine(skel)
    sp_obj.update(1_000_000_000)
    return {"target": "leaf_spine", "ok": True}


def _warm_seam_otpe() -> dict[str, Any]:
    import numpy as np
    from shark_py.shark import otpe

    addr = int(otpe.get_otpe_cfunc_addr())
    st = otpe.make_otpe_state()
    otpe.otpe_get_expected_eye_height_njit(st)
    otpe.otpe_copy_heading_snapshot_njit(st, np.zeros((9, 6), dtype=np.float64), np.zeros(3, dtype=np.float64))
    otpe.otpe_copy_online_strap_snapshot_njit(st, np.zeros(54, dtype=np.float64))
    otpe.otpe_get_online_strap_version_njit(st)
    otpe.otpe_is_torso_leg_all_green_njit(st)
    otpe.otpe_set_head_neck_offsets_njit(st, 0.1, 0.1)
    otpe.otpe_set_active_topology_njit(st, True, True, True)
    slot_has = np.zeros(9, dtype=np.bool_)
    slot_mnt = np.zeros((9, 4), dtype=np.float64)
    slot_mnt[:, 0] = 1.0
    otpe.otpe_capture_mount_rot_fix_njit(st, slot_has, slot_mnt)
    otpe.otpe_reset_mounting_or_full_njit(
        st, True, np.zeros(21, dtype=np.float64), True, True, True, True, slot_has, slot_mnt,
    )
    otpe.otpe_reset_yaw_njit(st, 1.5)
    return {"target": "seam_otpe", "addr": addr, "ok": addr != 0}


def _warm_seam_seated() -> dict[str, Any]:
    import numpy as np
    from shark_py.shark import seated_lying_drift as sd

    addr = int(sd.get_sd_cfunc_addr())
    st = sd.make_seated_drift_state()
    sd.seated_drift_feed_svf_njit(
        st,
        np.zeros(9, dtype=np.float64),
        np.zeros(9, dtype=np.bool_),
        np.zeros(9, dtype=np.float64),
        0.0, 180.0, False, False, False, 0,
    )
    sd.seated_drift_reset_full_njit(st)
    sd.seated_drift_reset_transient_njit(st, True)
    return {"target": "seam_seated", "addr": addr, "ok": addr != 0}


def _warm_seam_ahr() -> dict[str, Any]:
    import numpy as np
    from shark_py.shark import auto_heading_recovery as ahr
    from shark_py.shark import ik_heading_manager as ikm

    addr = int(ahr.get_ahr_cfunc_addr())
    st = ahr.make_ahr_state()
    ws_q = np.zeros(ahr.RING_5HZ_CAP * 36, dtype=np.float32)
    ws_v = np.zeros(ahr.RING_5HZ_CAP * 21, dtype=np.float32)
    ws_meta = np.zeros(ahr.AHR_META_LEN, dtype=np.int64)
    ahr.ahr_prepare_infer_njit(st, 1.60, True, ws_q, ws_v, ws_meta)
    ahr.ahr_finish_infer_njit(
        st,
        np.zeros((9, 6), dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        False,
        np.zeros(9, dtype=np.float64),
        np.zeros(9, dtype=np.float64),
        np.zeros(9, dtype=np.bool_),
        np.full(8, 90.0, dtype=np.float64),
        90.0,
        np.ones(9, dtype=np.bool_),
        ws_q, ws_v, 0, 0, 1.0, 0.0, 0.0, 0.0,
    )
    ahr.ahr_bump_eq_epoch_njit(st)
    ahr.ahr_reset_full_njit(st)
    ahr.ahr_reset_yaw_njit(st)
    ahr.ahr_reset_mounting_njit(st, True)
    ikm._compute_ah_state_code_njit(st)
    sb = _make_dummy_slimebin_arrays()
    ikm.build_speculative_5hz_njit(
        sb, 0, 1, 1, 0, False, False, False,
        st.ring_q5.copy(), st.ring_v5.copy(), 0, 0, 0, ws_q, ws_v,
    )
    return {"target": "seam_ahr", "addr": addr, "ok": addr != 0}


def _warm_seam_k9() -> dict[str, Any]:
    from shark_py.shark import high_disturbance_filter as k9

    addr = int(k9.get_k9_cfunc_addr())
    st = k9.make_k9_state()
    k9.k9_reset_full_njit(st)
    k9.k9_reset_yaw_or_recenter_njit(st)
    k9.k9_reset_mounting_njit(st, True)
    return {"target": "seam_k9", "addr": addr, "ok": addr != 0}


def _warm_seam_om() -> dict[str, Any]:
    from shark_py.shark import online_mounting as om

    addr = int(om.get_om_cfunc_addr())
    st = om.make_om_state()
    om.om_reset_full_njit(st)
    om.om_reset_yaw_njit(st, True)
    om.om_reset_mounting_njit(st)
    return {"target": "seam_om", "addr": addr, "ok": addr != 0}


def _warm_bgref() -> dict[str, Any]:
    import numpy as np
    from shark_py.shark import bg_reference_estimator as bg

    # Sequential inside ONE worker so bg_reference_estimator.py helpers never race on Windows.
    addr = int(bg.get_bg_ingest_cfunc_addr())
    st = bg.make_bgref_state()
    bg.bgref_set_frozen_online_strap_njit(st, np.zeros(54, dtype=np.float64), 0)
    bg.bgref_snapshot_for_solve_njit(st, 1_000_000_000, 0.5, -1, -1)
    bg.bgref_solve_window_njit(st)
    bg.bgref_advance_publish_njit(st, 1_000_000_000)
    bg.bgref_invalidate_pending_njit(st)
    return {"target": "bgref", "addr": addr, "ok": addr != 0}


def _warm_replay_loop() -> dict[str, Any]:
    import numpy as np
    from shark_py.io.slimebin_feeder import allocate_live_pose_out
    from shark_py.shark.replay_loop_kernel import (
        CFG_F_LEN,
        CFG_I_LEN,
        RUN_F_LEN,
        RUN_I_LEN,
        TRACE_F64_COLS,
        TRACE_I64_COLS,
        step_chunk_njit,
    )
    from shark_py.shark.seam_abi import N_SEAMS, SeamRuntime

    b = _make_raw_pipeline_bundle()
    # Dummy zero addresses are never dereferenced when f_start == f_end == 0,
    # allowing step_chunk_njit to compile concurrently with all 6 @cfunc workers.
    rt = SeamRuntime(b, [0] * N_SEAMS)
    sb = _make_dummy_slimebin_arrays()
    out = allocate_live_pose_out(0, enabled=False)
    cfg_i64 = np.zeros(CFG_I_LEN, dtype=np.int64)
    cfg_f64 = np.zeros(CFG_F_LEN, dtype=np.float64)
    run_i64 = np.zeros(RUN_I_LEN, dtype=np.int64)
    run_f64 = np.zeros(RUN_F_LEN, dtype=np.float64)
    trace_f64 = np.zeros((0, TRACE_F64_COLS), dtype=np.float64)
    trace_i64 = np.zeros((0, TRACE_I64_COLS), dtype=np.int64)
    dec_id = np.zeros(6, dtype=np.int64)
    dec_yaw = np.zeros(9, dtype=np.float64)
    evt, f_evt = step_chunk_njit(
        b.trk, b.skel, b.sa, b.lt, b.otpe, b.sd, b.ahr, b.k9, b.om, b.sp, b.hrg, b.sh, b.sw, b.bg,
        b.feb, b.ps, b.ap,
        sb, out, 0, 0, 1, cfg_i64, cfg_f64, run_i64, run_f64, trace_f64, trace_i64,
        dec_id, dec_yaw, rt.addrs, rt.ptrs,
    )
    return {"target": "replay_loop", "evt": int(evt), "f_evt": int(f_evt), "ok": True}


def _warm_calib_map() -> dict[str, Any]:
    import numpy as np
    from shark_py.shark.calib_unified_map_kernels import (
        FrozenWeights,
        MapData,
        MapLayout,
        MapPriors,
        MapProblem,
        box_lm_step,
    )
    from shark_py.shark.calib_unified_types import BIT_PRIOR, STAGE_ALL, TridiagVarPro

    k = 1
    p_dim = 20
    n_data = 0
    n_tot = 32
    n_knots = 1
    n_free_k = 0
    empty_f = np.zeros(0, dtype=np.float64)
    tvp = TridiagVarPro(
        m=0, lam=empty_f, sqrt_lam=empty_f, kap=empty_f, sqrt_kap=empty_f,
        off=empty_f, inv_d=empty_f, cp=empty_f,
    )
    lay = MapLayout(
        k=k, p_dim=p_dim, n_data=n_data, n_tot=n_tot, n_knots=n_knots,
        n_free_k=n_free_k, n_drift_slots=0, n_svf_edges=0, n_arms=0,
        m_h=0, m_l=0, m_s=0,
        solve_bones=False, has_waist=False, enable_drift=False,
        has_leg_l=False, has_leg_r=False, has_foot_l=False, has_foot_r=False,
        has_hip_width_r5=False,
        idx_floor=13, idx_psi0=14, idx_w6t=15, idx_arm_ksta=-1,
        phi_start=16, dy_start=17, dxz_start=18, u_edges_start=20, drift_start=20,
        r1_start=0, r1_len=0, r236_start=0, r236_len=0, r4_start=0, r4_len=0, r5_start=0, r5_len=0,
        active_slots=np.array([0], dtype=np.int32),
        slot_pos=np.full(11, -1, dtype=np.int32),
        drift_slot_index=np.array([-1], dtype=np.int32),
        param_mask=np.full(p_dim, BIT_PRIOR, dtype=np.int32),
        is_arm_param=np.zeros(p_dim, dtype=np.bool_),
        svf_edge_p=np.zeros(0, dtype=np.int32),
        svf_edge_c=np.zeros(0, dtype=np.int32),
        svf_edge_is_arm=np.zeros(0, dtype=np.bool_),
        arm_svf_slot_mask=0,
        has_hmd_arm_svf_edge=False,
        block_starts=np.array([0, 0, 0, 0, 0], dtype=np.int32),
        block_lens=np.array([0, 0, 0, 0, n_tot], dtype=np.int32),
        block_bits=np.array([1, 2, 4, 8, BIT_PRIOR], dtype=np.int32),
    )
    dat = MapData(
        head_w=empty_f,
        p_hmd_head=np.zeros((0, 3), dtype=np.float64),
        r_hmd_head=np.zeros((0, 3, 3), dtype=np.float64),
        head_ep_offsets=np.zeros(1, dtype=np.int32),
        head_ep_indices=np.zeros(0, dtype=np.int32),
        has_rt_head=np.zeros(11, dtype=np.bool_),
        rt_head=np.zeros((11, 0, 3, 3), dtype=np.float64),
        b_h=np.zeros((0, 0), dtype=np.float64),
        lower_t=empty_f,
        sqrt_lower_w=empty_f,
        sqrt_w_sp_l=empty_f,
        sqrt_w_sp_r=empty_f,
        r3_weight_common=empty_f,
        r3_frac_l=empty_f,
        p_hmd_lower=np.zeros((0, 3), dtype=np.float64),
        r_hmd_lower=np.zeros((0, 3, 3), dtype=np.float64),
        has_rt_lower=np.zeros(11, dtype=np.bool_),
        rt_lower=np.zeros((11, 0, 3, 3), dtype=np.float64),
        has_w_lower=np.zeros(11, dtype=np.bool_),
        w_lower=np.zeros((11, 0, 3), dtype=np.float64),
        lower_damper_gain=empty_f,
        b_l=np.zeros((0, 0), dtype=np.float64),
        foot_l=tvp,
        foot_r=tvp,
        arm_offsets=np.zeros(1, dtype=np.int32),
        arm_slots=np.zeros(0, dtype=np.int32),
        arm_signs=empty_f,
        arm_uses_wrist=np.zeros(0, dtype=np.bool_),
        arm_p_hmd=np.zeros((0, 3), dtype=np.float64),
        arm_r_hmd=np.zeros((0, 3, 3), dtype=np.float64),
        arm_p_hand=np.zeros((0, 3), dtype=np.float64),
        arm_rt_ch=np.zeros((0, 3, 3), dtype=np.float64),
        arm_rt_ua=np.zeros((0, 3, 3), dtype=np.float64),
        arm_has_hip=np.zeros(0, dtype=np.bool_),
        arm_has_wa=np.zeros(0, dtype=np.bool_),
        arm_rt_hip=np.zeros((0, 3, 3), dtype=np.float64),
        arm_rt_wa=np.zeros((0, 3, 3), dtype=np.float64),
        arm_damper_gain=empty_f,
        arm_b=np.zeros((0, 0), dtype=np.float64),
        arm_sqrt_w=empty_f,
        inv_sig_arm_dist=empty_f,
        inv_sig_arm_orth=empty_f,
        inv_sig_arm_fwd=empty_f,
        hand_offset_y=0.0,
        hand_offset_z=0.0,
        a_hmd_svf=np.zeros((0, 3), dtype=np.float64),
        k_hmd_svf=np.zeros((0, 3, 3), dtype=np.float64),
        has_a_svf=np.zeros(11, dtype=np.bool_),
        a_svf=np.zeros((11, 0, 3), dtype=np.float64),
        has_kt_svf=np.zeros(11, dtype=np.bool_),
        kt_svf=np.zeros((11, 0, 3, 3), dtype=np.float64),
        b_s=np.zeros((0, 0), dtype=np.float64),
        sw_s=empty_f,
    )
    pri = MapPriors(
        fixed_bone_lengths=True,
        use_calibrated_fixed_ratios=False,
        has_fixed_bones_ref=False,
        fixed_bones_ref=np.full(13, 0.2, dtype=np.float64),
        bones_fixed_vec=np.full(13, 0.2, dtype=np.float64),
        fixed_height_ref=1.7,
        l_head_ref=0.1,
        sig_head=0.02,
        calibrated_w_sh_m=0.36,
        y_ref_kin=1.6,
        psi_body0_init=0.0,
        phi_init=np.zeros(11, dtype=np.float64),
        sig_dy_arr=np.ones(k, dtype=np.float64),
        sig_dx_arr=np.ones(k, dtype=np.float64),
        sig_dz_arr=np.ones(k, dtype=np.float64),
        knot_t=np.zeros(n_knots, dtype=np.float64),
        free_cols=np.zeros(0, dtype=np.int32),
        drift_knot_dt=empty_f,
        drift_is_break=np.zeros(0, dtype=np.bool_),
        drift_inv_sig_bias=1.0,
        drift_inv_q_bi=1.0,
        drift_inv_sig_jump=1.0,
        r8_use_pseudo_huber=False,
        r8_pseudo_huber_d=1.0,
        torso_dy_coh_pairs=np.zeros((0, 2), dtype=np.int32),
        leg_dy_coh_slots=np.zeros(0, dtype=np.int32),
        n_torso_twist_pairs=0,
        has_chest_sag_roll=False,
        n_spine_copl_slots=0,
        inv_copl_sig=1.0,
        twist_norm_inv=1.0,
        sag_roll_norm_inv=1.0,
        copl_norm_inv=np.ones(2, dtype=np.float64),
        first_splice_break_map=-1.0,
        u_edge_prior=empty_f,
        lb=np.full(p_dim, -1.0, dtype=np.float64),
        ub=np.full(p_dim, 1.0, dtype=np.float64),
    )
    fw = FrozenWeights(
        r3_roll_scale=empty_f,
        sw_kn=np.zeros((2, 0), dtype=np.float64),
        inv_sig_r6z=np.zeros((2, 0), dtype=np.float64),
        inv_sig_r6tw=np.zeros((2, 0), dtype=np.float64),
        sw_ank=np.zeros((2, 0), dtype=np.float64),
        arm_w_bend=empty_f,
        p_c7_head=np.zeros((0, 3), dtype=np.float64),
    )
    prob = MapProblem(lay, dat, pri)
    x = np.zeros(p_dim, dtype=np.float64)
    r0 = np.zeros(n_tot, dtype=np.float64)
    jac = np.zeros((p_dim, n_tot), dtype=np.float64)
    hess = np.zeros((p_dim, p_dim), dtype=np.float64)
    status, _f0, _lam = box_lm_step(
        prob, fw, x, empty_f, False, 1.0, 1e-6, 1e-6, STAGE_ALL, 0.0, 1e-3, r0, jac, hess,
    )
    return {"target": "calib_map", "status": int(status), "ok": True}


_WORKER_DISPATCH = {
    "phase1_leaves": _warm_phase1_leaves,
    "leaf_stay_aligned": _warm_leaf_stay_aligned,
    "leaf_leg_tweaks": _warm_leaf_leg_tweaks,
    "leaf_spine": _warm_leaf_spine,
    "seam_otpe": _warm_seam_otpe,
    "seam_ahr": _warm_seam_ahr,
    "seam_seated": _warm_seam_seated,
    "seam_k9": _warm_seam_k9,
    "seam_om": _warm_seam_om,
    "bgref": _warm_bgref,
    "replay_loop": _warm_replay_loop,
    "calib_map": _warm_calib_map,
}


def _run_single_worker_subprocess(target: str, env: dict[str, str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    cmd = [sys.executable, "-m", "shark_py.numba_build", "--worker", target]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    elapsed_s = time.perf_counter() - t0
    info: dict[str, Any] = {
        "target": target,
        "returncode": int(proc.returncode),
        "elapsed_s": round(elapsed_s, 3),
        "ok": proc.returncode == 0,
    }
    if proc.returncode != 0:
        info["stderr"] = (proc.stderr or proc.stdout or "").strip()[-2000:]
    else:
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if lines:
            try:
                parsed = json.loads(lines[-1])
                if isinstance(parsed, dict):
                    info["detail"] = parsed
            except json.JSONDecodeError:
                pass
    return info


def collect_cache_stats(cache_root: Path | None = None) -> dict[str, Any]:
    root = resolve_cache_root() if cache_root is None else cache_root.resolve()
    nbi_count = 0
    nbc_count = 0
    total_bytes = 0
    step_chunk_nbc_bytes = 0
    if root.is_dir():
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf == ".nbi":
                nbi_count += 1
                total_bytes += int(p.stat().st_size)
            elif suf == ".nbc":
                nbc_count += 1
                sz = int(p.stat().st_size)
                total_bytes += sz
                if "step_chunk_njit" in p.name:
                    step_chunk_nbc_bytes += sz
    return {
        "cache_root": str(root),
        "nbi_count": nbi_count,
        "nbc_count": nbc_count,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024.0 * 1024.0), 3),
        "step_chunk_nbc_bytes": step_chunk_nbc_bytes,
        "step_chunk_nbc_mib": round(step_chunk_nbc_bytes / (1024.0 * 1024.0), 3),
    }


def check_cache_status(*, opt: str | None = None) -> dict[str, Any]:
    pkg_root = default_pkg_root()
    cache_root = resolve_cache_root(pkg_root)
    opt_prof = current_opt_profile(opt=opt) if opt is not None else current_opt_profile()
    entries: list[dict[str, Any]] = []
    all_warm = True
    for rel_py, qualname in default_replay_warm_targets(pkg_root):
        nbi = expected_nbi_path(
            rel_py, qualname, pkg_root=pkg_root, cache_root=cache_root,
            opt_profile=opt_prof, force_refresh=True,
        )
        ok = bool(nbi is not None and nbi.is_file() and nbi.stat().st_size > 0)
        if not ok:
            all_warm = False
        entries.append({
            "rel_py": rel_py,
            "qualname": qualname,
            "warm": ok,
            "nbi": str(nbi) if nbi is not None else None,
        })
    return {
        "warm": all_warm and is_replay_cache_warm(pkg_root, cache_root=cache_root, opt_profile=opt_prof),
        "opt_profile": opt_prof,
        "cache_root": str(cache_root),
        "entries": entries,
        "stats": collect_cache_stats(cache_root),
    }


def run_build(
    *,
    targets: str = "all",
    with_calib: bool = False,
    workers: int | None = None,
    free_cores: int = 1,
    opt: str | None = None,
    prune_gb: float | None = None,
    check_only: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute strict 2-phase parallel Numba cache build and return structured report."""
    if check_only:
        status = check_cache_status(opt=opt)
        if verbose:
            state = "WARM" if status["warm"] else "COLD"
            print(
                f"SHARK_BUILD_CHECK {state} | opt={status['opt_profile']} | "
                f"cache={status['cache_root']} | "
                f"files={status['stats']['nbi_count']} nbi + {status['stats']['nbc_count']} nbc "
                f"({status['stats']['total_mib']:.2f} MiB)",
                flush=True,
            )
            for e in status["entries"]:
                print(f"  [{'HIT' if e['warm'] else 'MISS'}] {e['rel_py']}::{e['qualname']}", flush=True)
        return {"ok": bool(status["warm"]), "check_only": True, **status}

    t_total0 = time.perf_counter()
    selected = resolve_targets(targets, with_calib=with_calib)
    want_replay_loop = "replay_loop" in selected
    wave2a_jobs: list[str] = [t for t in selected if t != "replay_loop"]
    if want_replay_loop:
        wave2a_jobs.extend(_REPLAY_LOOP_PREREQS)
    n_workers = compute_worker_count(len(wave2a_jobs), workers=workers, free_cores=free_cores)
    env = _worker_env(opt=opt)
    opt_prof = current_opt_profile(opt=opt) if opt is not None else current_opt_profile()
    cache_root = resolve_cache_root()

    if verbose:
        print(
            f"SHARK_BUILD START | targets={','.join(selected)} | workers={n_workers} "
            f"(free_cores={free_cores}) | opt={opt_prof} | cache={cache_root}",
            flush=True,
        )

    # Phase 1: single process warming fast shared leaf modules to eliminate Windows .nbi/.nbc races.
    p1 = _run_single_worker_subprocess("phase1_leaves", env)
    if verbose:
        print(
            f"  [Phase 1] {'OK' if p1['ok'] else 'FAIL'} phase1_leaves: {p1['elapsed_s']:.2f}s",
            flush=True,
        )
    if not p1["ok"]:
        if verbose and p1.get("stderr"):
            print(p1["stderr"], file=sys.stderr, flush=True)
        return {
            "ok": False,
            "opt_profile": opt_prof,
            "cache_root": str(cache_root),
            "workers": n_workers,
            "phase1": p1,
            "phase2": {},
            "phase2_wall_s": 0.0,
            "total_wall_s": round(time.perf_counter() - t_total0, 3),
        }

    # Phase 2: disjoint parallel workers; replay_loop launches as soon as its 3 leaf prereqs finish.
    t_p20 = time.perf_counter()
    p2_results: dict[str, dict[str, Any]] = {}
    prereqs_done = 0
    prereqs_ok = True
    replay_submitted = False

    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="SharkBuildP2") as pool:
        pending: dict[Future[dict[str, Any]], str] = {
            pool.submit(_run_single_worker_subprocess, tgt, env): tgt for tgt in wave2a_jobs
        }
        while pending:
            done_set, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
            for fut in done_set:
                pending.pop(fut)
                res = fut.result()
                tgt = res["target"]
                p2_results[tgt] = res
                if verbose:
                    tag = "OK" if res["ok"] else "FAIL"
                    print(f"  [Phase 2] {tag:<4s} {tgt:<18s}: {res['elapsed_s']:6.2f}s", flush=True)
                    if not res["ok"] and res.get("stderr"):
                        print(res["stderr"], file=sys.stderr, flush=True)
                if tgt in _REPLAY_LOOP_PREREQS:
                    prereqs_done += 1
                    if not res["ok"]:
                        prereqs_ok = False
                    if want_replay_loop and (not replay_submitted) and prereqs_done == len(_REPLAY_LOOP_PREREQS):
                        replay_submitted = True
                        if prereqs_ok:
                            pending[pool.submit(_run_single_worker_subprocess, "replay_loop", env)] = "replay_loop"
                        else:
                            p2_results["replay_loop"] = {
                                "target": "replay_loop",
                                "returncode": 1,
                                "elapsed_s": 0.0,
                                "ok": False,
                                "stderr": "Skipped because a replay leaf prerequisite failed.",
                            }

    p2_wall_s = time.perf_counter() - t_p20
    ordered_keys = list(wave2a_jobs) + (["replay_loop"] if want_replay_loop else [])
    ordered_p2 = {t: p2_results[t] for t in ordered_keys if t in p2_results}
    all_ok = all(r["ok"] for r in ordered_p2.values())

    prune_stats = None
    if all_ok and prune_gb is not None and float(prune_gb) >= 0.0:
        max_bytes = int(float(prune_gb) * (1024 ** 3))
        prune_stats = prune_cache(cache_root, max_bytes=max_bytes)

    total_wall_s = time.perf_counter() - t_total0
    stats = collect_cache_stats(cache_root)
    warm_ok = is_replay_cache_warm(cache_root=cache_root, opt_profile=opt_prof, force_refresh=True)

    if verbose:
        status_str = "PASS" if all_ok else "FAIL"
        print(
            f"SHARK_BUILD {status_str} | phase1={p1['elapsed_s']:.2f}s | phase2={p2_wall_s:.2f}s | "
            f"total={total_wall_s:.2f}s | warm={warm_ok} | "
            f"cache={stats['nbi_count']} nbi + {stats['nbc_count']} nbc ({stats['total_mib']:.2f} MiB, "
            f"step_chunk_njit={stats['step_chunk_nbc_mib']:.2f} MiB)",
            flush=True,
        )

    return {
        "ok": all_ok,
        "opt_profile": opt_prof,
        "cache_root": str(cache_root),
        "workers": n_workers,
        "free_cores": int(free_cores),
        "targets": list(selected),
        "phase1": p1,
        "phase2": ordered_p2,
        "phase2_wall_s": round(p2_wall_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "replay_warm": warm_ok,
        "cache_stats": stats,
        "prune_stats": prune_stats,
    }


def _run_worker_cli(target: str) -> int:
    for k in _THREAD_ENV_KEYS:
        os.environ[k] = "1"
    fn = _WORKER_DISPATCH.get(target)
    if fn is None:
        print(f"Unknown build worker target: {target}", file=sys.stderr, flush=True)
        return 2
    t0 = time.perf_counter()
    res = fn()
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(res, sort_keys=True), flush=True)
    return 0 if res.get("ok", False) else 1


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m shark_py.numba_build", description="SHARK 2-phase parallel Numba cache builder.")
    p.add_argument("--worker", default=None, choices=sorted(_VALID_WORKERS), help=argparse.SUPPRESS)
    p.add_argument("--targets", default="all", help="Target preset (all, replay, bgref, calib) or comma-separated worker names.")
    p.add_argument("--with-calib", action="store_true", help="Ensure calib_map (box_lm_step) is included in build targets.")
    p.add_argument("--workers", type=int, default=None, help="Explicit max Phase-2 parallel workers (capped by headroom).")
    p.add_argument("--free-cores", type=int, default=1, help="Physical CPU cores kept free (default: 1).")
    p.add_argument("--opt", choices=("0", "1", "2", "3"), default=None, help="Override NUMBA_OPT level for this build.")
    p.add_argument("--prune-gb", type=float, default=None, help="Optional LRU cache cap in GiB after successful build.")
    p.add_argument("--check-only", action="store_true", help="Check whether replay cache targets are warm without compiling.")
    p.add_argument("--json", action="store_true", help="Print full JSON build report.")
    ns = p.parse_args(list(sys.argv[1:] if argv is None else argv))

    if ns.worker is not None:
        return _run_worker_cli(ns.worker)

    rep = run_build(
        targets=ns.targets,
        with_calib=bool(ns.with_calib),
        workers=ns.workers,
        free_cores=int(ns.free_cores),
        opt=ns.opt,
        prune_gb=ns.prune_gb,
        check_only=bool(ns.check_only),
        verbose=not bool(ns.json),
    )
    if ns.json:
        print(json.dumps(rep, indent=2), flush=True)
    return 0 if rep.get("ok", False) else 1


__all__ = [
    "ALL_PHASE2_TARGETS",
    "REPLAY_PHASE2_TARGETS",
    "check_cache_status",
    "collect_cache_stats",
    "compute_worker_count",
    "main",
    "resolve_targets",
    "run_build",
]

if __name__ == "__main__":
    raise SystemExit(main())
