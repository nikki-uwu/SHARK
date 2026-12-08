"""Unit tests for coarse @cfunc C-ABI seams, GC safety, AST DAG isolation, and schema parity."""
from __future__ import annotations

import ast
import gc
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from shark_py.io.replay_runner import ReplayIkHeadingManager, make_replay_tracker
from shark_py.numba_build import (
    ALL_PHASE2_TARGETS,
    REPLAY_PHASE2_TARGETS,
    compute_worker_count,
    resolve_targets,
)
from shark_py.numba_cache import _mod_name_from_rel, default_pkg_root
from shark_py.shark import (
    auto_heading_recovery as ahr_mod,
    bg_reference_estimator as bg_mod,
    high_disturbance_filter as k9_mod,
    online_mounting as om_mod,
    otpe as otpe_mod,
    seated_lying_drift as sd_mod,
)
from shark_py.shark.ik_heading_manager import build_pipeline_bundle
from shark_py.shark.seam_abi import (
    AHR_STATE_SPEC,
    BG_STATE_SPEC,
    K9_STATE_SPEC,
    N_SEAMS,
    OM_STATE_SPEC,
    OTPE_STATE_SPEC,
    SD_STATE_SPEC,
    SEAM_CONSTANT_CHECKS,
    SeamRuntime,
    pack_namedtuple_ptrs,
    validate_array_ptr,
    verify_module_constants,
)
from shark_py.slimevr.human_skeleton import HumanSkeleton


def _make_live_bundle() -> Any:
    imu_names = (
        "HIP", "WAIST", "CHEST",
        "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG",
        "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG",
        "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM",
    )
    trackers = [
        make_replay_tracker(0, "HEAD", "HEAD", has_position=True, allow_reset=False, is_hmd=True),
        make_replay_tracker(10, "LEFT_HAND", "LEFT_HAND", has_position=True, allow_reset=False, is_hmd=False),
        make_replay_tracker(11, "RIGHT_HAND", "RIGHT_HAND", has_position=True, allow_reset=False, is_hmd=False),
    ]
    for j, role in enumerate(imu_names):
        trackers.append(
            make_replay_tracker(1 + j, f"SKEL_{role}", role, has_position=False, allow_reset=False, is_hmd=False)
        )
    skel = HumanSkeleton(trackers)
    mgr = ReplayIkHeadingManager(skel)
    return build_pipeline_bundle(skel, mgr)


def _compute_ast_import_closure(pkg_root: Path, start_mod: str) -> set[str]:
    """Build the exact module import closure used by SharkTransitiveCacheLocator."""
    known_files: dict[str, Path] = {}
    is_pkg_map: dict[str, bool] = {}
    sources: dict[str, bytes] = {}
    for p in sorted(pkg_root.rglob("*.py")):
        rel = p.relative_to(pkg_root)
        if "__pycache__" in rel.parts:
            continue
        mod_name, is_pkg = _mod_name_from_rel(rel)
        known_files[mod_name] = p.resolve()
        is_pkg_map[mod_name] = is_pkg
        sources[mod_name] = p.read_bytes()

    deps: dict[str, set[str]] = {m: set() for m in known_files}
    for mod_name, raw in sources.items():
        tree = ast.parse(raw.decode("utf-8", errors="replace"), filename=str(known_files[mod_name]))
        mod_parts = mod_name.split(".")
        cur_pkg_parts = mod_parts if is_pkg_map[mod_name] else mod_parts[:-1]
        cur_deps = deps[mod_name]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = alias.name
                    if target in known_files:
                        cur_deps.add(target)
                    elif target.startswith("shark_py."):
                        parts = target.split(".")
                        for k in range(len(parts) - 1, 0, -1):
                            cand = ".".join(parts[:k])
                            if cand in known_files:
                                cur_deps.add(cand)
                                break
            elif isinstance(node, ast.ImportFrom):
                level = int(node.level or 0)
                if level == 0:
                    base = node.module or ""
                else:
                    drop = level - 1
                    if drop > len(cur_pkg_parts):
                        continue
                    prefix = cur_pkg_parts[: len(cur_pkg_parts) - drop]
                    base = ".".join(prefix + node.module.split(".")) if node.module else ".".join(prefix)
                if not base:
                    continue
                matched_sub = False
                for alias in node.names:
                    if alias.name == "*":
                        if base in known_files:
                            cur_deps.add(base)
                        continue
                    sub_mod = f"{base}.{alias.name}"
                    if sub_mod in known_files:
                        cur_deps.add(sub_mod)
                        matched_sub = True
                    elif base in known_files:
                        cur_deps.add(base)
                if not matched_sub and base in known_files and not node.names:
                    cur_deps.add(base)

    assert start_mod in known_files, f"Module not found under {pkg_root}: {start_mod}"
    visited: set[str] = {start_mod}
    stack = [start_mod]
    while stack:
        cur = stack.pop()
        for nxt in deps.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return visited


def test_seam_runtime_strong_refs_and_array_validation() -> None:
    """Invariant: SeamRuntime pins strong refs to PipelineBundle/backing arrays and rejects bad ABI buffers.
    Tier: Tier 1 (pure in-memory validation, parallel-safe, zero LLVM compile).
    Budget: 1 thread, < 128 MB RAM.
    """
    bundle = _make_live_bundle()
    dummy_addrs = [100 + i for i in range(N_SEAMS)]
    rt = SeamRuntime(bundle, dummy_addrs)

    # Strong reference retention: SeamRuntime keeps bundle and backing ndarrays alive across GC.
    assert rt.bundle is bundle
    assert rt._refs[0] is bundle
    arr_ref = weakref.ref(bundle.otpe.u_hat)
    assert int(rt.ptrs.otpe[bundle.otpe._fields.index("u_hat")]) == int(bundle.otpe.u_hat.ctypes.data)
    del bundle
    gc.collect()
    assert arr_ref() is not None, "SeamRuntime failed to keep strong reference to backing ndarray"

    # Reject wrong address count.
    with pytest.raises(ValueError, match="Expected"):
        SeamRuntime(rt.bundle, [1, 2, 3])

    # Reject non-contiguous, wrong-dtype, wrong-shape, and non-ndarray inputs.
    good = np.zeros((9, 6), dtype=np.float64)
    assert validate_array_ptr(good, name="good", exp_shape=(9, 6), exp_dtype="float64") == int(good.ctypes.data)

    non_contig_slice = np.zeros((18, 6), dtype=np.float64)[::2, :]
    assert not non_contig_slice.flags.c_contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        validate_array_ptr(non_contig_slice, name="slice", exp_shape=(9, 6), exp_dtype="float64")

    f_order = np.asfortranarray(good)
    assert not f_order.flags.c_contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        validate_array_ptr(f_order, name="fortran", exp_shape=(9, 6), exp_dtype="float64")

    wrong_dtype = np.zeros((9, 6), dtype=np.float32)
    with pytest.raises(ValueError, match="dtype"):
        validate_array_ptr(wrong_dtype, name="dtype", exp_shape=(9, 6), exp_dtype="float64")

    wrong_shape = np.zeros((8, 6), dtype=np.float64)
    with pytest.raises(ValueError, match="shape"):
        validate_array_ptr(wrong_shape, name="shape", exp_shape=(9, 6), exp_dtype="float64")

    with pytest.raises(TypeError, match="numpy.ndarray"):
        validate_array_ptr([[0.0] * 6 for _ in range(9)], name="list", exp_shape=(9, 6), exp_dtype="float64")

    # End-to-end SeamRuntime rejection when a single field in a NamedTuple is non-contiguous/wrong-dtype/wrong-shape.
    bad_otpe_contig = rt.bundle.otpe._replace(u_hat=non_contig_slice)
    with pytest.raises(ValueError, match="C-contiguous"):
        SeamRuntime(rt.bundle._replace(otpe=bad_otpe_contig), dummy_addrs)

    bad_otpe_dtype = rt.bundle.otpe._replace(u_hat=wrong_dtype)
    with pytest.raises(ValueError, match="dtype"):
        SeamRuntime(rt.bundle._replace(otpe=bad_otpe_dtype), dummy_addrs)

    bad_otpe_shape = rt.bundle.otpe._replace(u_hat=wrong_shape)
    with pytest.raises(ValueError, match="shape"):
        SeamRuntime(rt.bundle._replace(otpe=bad_otpe_shape), dummy_addrs)


def test_replay_loop_kernel_zero_ast_dependency_on_seamed_modules() -> None:
    """Invariant: replay_loop_kernel.py has zero AST import dependency on all 6 seamed modules + arm_acquisition + ik_heading_manager.
    Tier: Tier 1 (pure AST inspection, parallel-safe, zero LLVM compile).
    Budget: 1 thread, < 64 MB RAM.
    """
    pkg_root = default_pkg_root()
    closure = _compute_ast_import_closure(pkg_root, "shark_py.shark.replay_loop_kernel")
    forbidden = {
        "shark_py.shark.otpe",
        "shark_py.shark.seated_lying_drift",
        "shark_py.shark.auto_heading_recovery",
        "shark_py.shark.high_disturbance_filter",
        "shark_py.shark.online_mounting",
        "shark_py.shark.bg_reference_estimator",
        "shark_py.shark.arm_acquisition",
        "shark_py.shark.ik_heading_manager",
    }
    overlap = sorted(closure & forbidden)
    assert overlap == [], f"replay_loop_kernel AST closure leaked forbidden modules: {overlap}"

    # seam_abi.py itself must remain a pure leaf with zero shark_py imports.
    seam_closure = _compute_ast_import_closure(pkg_root, "shark_py.shark.seam_abi")
    assert seam_closure == {"shark_py.shark.seam_abi"}, f"seam_abi.py must be a pure leaf, got: {sorted(seam_closure)}"


def test_seam_constants_and_state_specs_match_live_modules() -> None:
    """Invariant: All mirrored constants (91) and all 314 array specs in seam_abi.py match live modules and NamedTuples.
    Tier: Tier 1 (pure in-memory schema verification, parallel-safe, zero LLVM compile).
    Budget: 1 thread, < 128 MB RAM.
    """
    module_map = {
        "otpe": otpe_mod,
        "auto_heading_recovery": ahr_mod,
        "seated_lying_drift": sd_mod,
        "high_disturbance_filter": k9_mod,
        "online_mounting": om_mod,
        "bg_reference_estimator": bg_mod,
    }
    total_const = sum(len(pairs) for pairs in SEAM_CONSTANT_CHECKS.values())
    assert total_const == 91, f"Expected 91 mirrored seam constants, got {total_const}"
    verify_module_constants(module_map)

    # Confirm mismatch detection works.
    class _BadMod:
        EB_GREEN = -999

    bad_map = dict(module_map)
    bad_map["otpe"] = _BadMod
    with pytest.raises(AssertionError, match="Seam constant mismatch"):
        verify_module_constants(bad_map)

    bundle = _make_live_bundle()
    specs = (
        ("otpe", bundle.otpe, OTPE_STATE_SPEC, 57),
        ("sd", bundle.sd, SD_STATE_SPEC, 23),
        ("ahr", bundle.ahr, AHR_STATE_SPEC, 50),
        ("k9", bundle.k9, K9_STATE_SPEC, 49),
        ("om", bundle.om, OM_STATE_SPEC, 45),
        ("bg", bundle.bg, BG_STATE_SPEC, 90),
    )
    total_fields = 0
    for name, state, spec, exp_count in specs:
        assert len(spec) == exp_count, f"{name}: spec length {len(spec)} != {exp_count}"
        assert len(state._fields) == exp_count, f"{name}: NamedTuple fields {len(state._fields)} != {exp_count}"
        ptrs, refs = pack_namedtuple_ptrs(state, spec)
        assert ptrs.size == exp_count and len(refs) == exp_count
        assert np.all(ptrs != 0)
        total_fields += exp_count
    assert total_fields == 314, f"Expected 314 total seamed NamedTuple fields, got {total_fields}"


def test_numba_build_target_resolution_and_headroom() -> None:
    """Invariant: numba_build target presets and headroom worker capping behave deterministically.
    Tier: Tier 1 (pure Python logic, parallel-safe).
    Budget: 1 thread, < 32 MB RAM.
    """
    assert resolve_targets("all") == ALL_PHASE2_TARGETS
    assert resolve_targets("replay") == REPLAY_PHASE2_TARGETS
    assert resolve_targets("replay", with_calib=True) == ALL_PHASE2_TARGETS
    assert resolve_targets("bgref") == ("bgref",)
    assert resolve_targets("calib") == ("calib_map",)
    assert resolve_targets("seam_otpe,replay_loop,seam_otpe") == ("seam_otpe", "replay_loop")
    with pytest.raises(ValueError, match="Unknown build target"):
        resolve_targets("nonexistent_target")
    w = compute_worker_count(len(ALL_PHASE2_TARGETS), free_cores=4)
    assert 1 <= w <= len(ALL_PHASE2_TARGETS)
    assert compute_worker_count(len(ALL_PHASE2_TARGETS), workers=2, free_cores=1) <= 2
