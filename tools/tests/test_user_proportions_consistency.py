"""Tier 1 proportions consistency & canonical etalon regression suite.

Invariants tested:
  1. Canonical ``etalon/user_proportions.json`` schema, pure ASCII (0 bytes > 127),
     zero PII / zero host drive paths, physically valid human bone ranges, exact
     derived-sum identities (torsoTotal, spinePlusHip, legsTotal, armsTotal,
     eyeHeightFromOffsets, estimatedFullHeight), and canonical anchors for
     ``nikki`` (9T zero-floor Clean-7), ``user1`` (6T HIP=Rz180 zero-floor Clean-3),
     and ``user2`` (6T Steam Frame +15.5 cm floor Deep-Squat-2 + 40.78 cm tape shin).
  2. Cross-platform capture window registry in ``tools/check_user_proportions.py``
     covers every ``source_pool`` entry using relative POSIX paths with valid
     time bounds and zero hardcoded drive letters.
  3. ``check_user_proportions.evaluate_user_consistency(...)`` passes clean
     synthetic pools for ``nikki``, ``user1``, and ``user2``, and immediately
     fails on +4 cm leg inflation, -3 cm leg collapse, high cross-capture CV%,
     floor-mismatch FP/FN, O_24 polarity misses or contagion, unsolved captures,
     missing 9T arm solves, or missing required captures, while handling missing
     optional ``sessions_users/`` pools gracefully as SKIPPED_MISSING_OPTIONAL_DATA.
  4. Real multi-capture consistency (``@pytest.mark.slow``): runs
     ``UnifiedCalibrationSolver`` via ``tools/check_user_proportions.py`` in
     parallel across ``nikki`` Clean-7 (6/6 core ``sessions_highrate/`` plus
     optional staged capture) and optional ``user1`` Clean-3 / ``user2``
     Deep-Squat-2 when ``sessions_users/`` is present on disk, asserting every
     bone CV%, max deviation, floor-mismatch rate, and O_24 polarity invariant.

Tier: Tier 1 (parallel-safe, zero shared mutable state; fast unit tests run in
      < 0.5 s under ``--tier fast``; slow multi-capture test parallelizes
      internally via ProcessPoolExecutor and collects deterministically by index).
Headroom budget:
  - Fast tests: 1 core, < 128 MB RAM, < 0.5 s wall time.
  - Slow multi-capture test: <= default_worker_count() workers, leaving >= 1
    physical core and >= 8 GB RAM free with all *_NUM_THREADS=1.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import check_user_proportions as cup  # noqa: E402

_EXPECTED_BONE_KEYS_21: frozenset[str] = frozenset(
    {
        "headShift",
        "neckLength",
        "upperChestLength",
        "chestLength",
        "chestOffset",
        "waistLength",
        "hipLength",
        "hipOffset",
        "hipsWidth",
        "upperLegLength",
        "lowerLegLength",
        "footLength",
        "footShift",
        "skeletonOffset",
        "shouldersDistance",
        "shouldersWidth",
        "upperArmLength",
        "lowerArmLength",
        "handDistanceY",
        "handDistanceZ",
        "elbowOffset",
    }
)

_BONE_PHYSICAL_BOUNDS_M: dict[str, tuple[float, float]] = {
    "headShift": (0.06, 0.20),
    "neckLength": (0.04, 0.16),
    "upperChestLength": (0.12, 0.28),
    "chestLength": (0.12, 0.28),
    "waistLength": (0.12, 0.30),
    "hipLength": (0.02, 0.08),
    "hipsWidth": (0.18, 0.36),
    "upperLegLength": (0.28, 0.56),
    "lowerLegLength": (0.28, 0.58),
    "shouldersDistance": (0.04, 0.18),
    "shouldersWidth": (0.24, 0.50),
    "upperArmLength": (0.20, 0.42),
    "lowerArmLength": (0.18, 0.40),
}

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_drive_path", re.compile(r"[A-Za-z]:\\")),
    ("users_home_path", re.compile(r"(?i)(/home/|/users/|C:/Users/)")),
    ("mac_address", re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b")),
    ("ipv4_address", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)


def _make_synthetic_capture(
    user: str,
    label: str,
    profile: dict[str, Any],
    *,
    overrides_cm: dict[str, float] | None = None,
    solved: bool = True,
    arms_solved: bool | None = None,
    floor_mismatch: bool | None = None,
    raw_floor_offset_cm: float | None = None,
    polarity_faults: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    bo = profile["boneOffsets"]
    bones_cm = {k: float(bo[k]) * 100.0 for k in cup.BONE_KEYS_13}
    if overrides_cm:
        for k, v in overrides_cm.items():
            if k != "eyeHeight":
                bones_cm[k] = float(v)
    bones_cm["torsoTotal"] = bones_cm["upperChestLength"] + bones_cm["chestLength"] + bones_cm["waistLength"]
    bones_cm["spinePlusHip"] = bones_cm["torsoTotal"] + bones_cm["hipLength"]
    bones_cm["legsTotal"] = bones_cm["upperLegLength"] + bones_cm["lowerLegLength"]
    bones_cm["armsTotal"] = bones_cm["upperArmLength"] + bones_cm["lowerArmLength"]
    eye_cm = (
        float(overrides_cm["eyeHeight"])
        if (overrides_cm and "eyeHeight" in overrides_cm)
        else float(profile["derived_m"]["eyeHeightFromOffsets"]) * 100.0
    )
    bones_cm["eyeHeight"] = eye_cm

    spec = cup.USER_CONSISTENCY_SPECS[user]
    if arms_solved is None:
        arms_solved = spec.require_arms_solved
    if floor_mismatch is None:
        floor_mismatch = spec.expected_floor_mismatch_rate >= 0.5
    if raw_floor_offset_cm is None:
        raw_floor_offset_cm = 17.5 if floor_mismatch else -1.5
    if polarity_faults is None:
        polarity_faults = [
            {"slot": slot, "label": lbl, "votes": 4, "r2": 0.91}
            for slot, lbl in spec.expected_polarity_faults.items()
        ]

    return {
        "user": user,
        "label": label,
        "solved": solved,
        "arms_solved": arms_solved,
        "bones_cm": bones_cm,
        "eye_height_cm": eye_cm,
        "raw_floor_offset_cm": raw_floor_offset_cm,
        "floor_mismatch_detected": floor_mismatch,
        "polarity_faults": polarity_faults,
    }


def _make_clean_pool(user: str, profile: dict[str, Any], n: int = 3) -> list[dict[str, Any]]:
    deltas = [0.0, 0.25, -0.25, 0.15, -0.15, 0.10, -0.10]
    pool: list[dict[str, Any]] = []
    for i in range(n):
        d = deltas[i % len(deltas)]
        bo = profile["boneOffsets"]
        ov = {
            "upperLegLength": float(bo["upperLegLength"]) * 100.0 + d,
            "lowerLegLength": float(bo["lowerLegLength"]) * 100.0 - 0.5 * d,
            "eyeHeight": float(profile["derived_m"]["eyeHeightFromOffsets"]) * 100.0 + 0.5 * d,
        }
        pool.append(_make_synthetic_capture(user, f"{user}_syn_{i}", profile, overrides_cm=ov))
    return pool


# ---------------------------------------------------------------------------
# Fast Tier-1 tests (< 0.5 s in --tier fast)
# ---------------------------------------------------------------------------


def test_etalon_user_proportions_schema_ascii_and_zero_pii() -> None:
    path = cup.ETALON_PROPORTIONS_PATH
    assert path.is_file(), f"Missing canonical proportions file: {path}"
    raw = path.read_bytes()
    non_ascii = [i for i, b in enumerate(raw) if b > 127]
    assert non_ascii == [], f"Non-ASCII bytes in {path}: count={len(non_ascii)}, first={non_ascii[:5]}"

    text = raw.decode("ascii")
    for name, pat in _PII_PATTERNS:
        m = pat.search(text)
        assert m is None, f"Forbidden PII/path pattern {name!r} matched in {path}: {m.group(0)!r}"

    data = json.loads(text)
    assert data["schema_version"] == 1
    assert data["units"] == "meters"
    assert set(data["users"].keys()) == {"nikki", "user1", "user2"}


def test_etalon_user_proportions_physical_ranges_and_invariants() -> None:
    data = cup.load_etalon_proportions()
    users = data["users"]

    for uname, profile in users.items():
        bo = profile["boneOffsets"]
        assert set(bo.keys()) == _EXPECTED_BONE_KEYS_21, f"{uname}: boneOffsets key mismatch"
        for k, val in bo.items():
            assert isinstance(val, (int, float)) and math.isfinite(float(val)), f"{uname}.{k} not finite"

        for bkey, (lo, hi) in _BONE_PHYSICAL_BOUNDS_M.items():
            v = float(bo[bkey])
            assert lo <= v <= hi, f"{uname}.{bkey}={v} outside [{lo}, {hi}] m"

        assert abs(float(bo["upperChestLength"]) - float(bo["chestLength"])) < 1e-6
        assert abs(float(bo["footLength"]) - 0.05) < 1e-6
        assert abs(float(bo["footShift"]) - (-0.05)) < 1e-6

        torso = float(bo["upperChestLength"]) + float(bo["chestLength"]) + float(bo["waistLength"])
        spine_hip = torso + float(bo["hipLength"])
        legs = float(bo["upperLegLength"]) + float(bo["lowerLegLength"])
        arms = float(bo["upperArmLength"]) + float(bo["lowerArmLength"])
        eye = float(bo["neckLength"]) + spine_hip + legs
        full_h = eye / 0.936

        derived = profile["derived_m"]
        assert abs(float(derived["torsoTotal"]) - torso) <= 1e-3
        assert abs(float(derived["spinePlusHip"]) - spine_hip) <= 1e-3
        assert abs(float(derived["legsTotal"]) - legs) <= 1e-3
        assert abs(float(derived["armsTotal"]) - arms) <= 1e-3
        assert abs(float(derived["eyeHeightFromOffsets"]) - eye) <= 1e-3
        assert abs(float(derived["estimatedFullHeight"]) - full_h) <= 1e-3
        assert 1.30 <= eye <= 2.15, f"{uname}: implausible eyeHeight={eye}"

    # Per-user canonical invariants
    assert users["nikki"]["topology"] == "9T_with_controllers"
    assert float(users["nikki"]["typical_floor_offset_m"]) == pytest.approx(0.0, abs=1e-6)
    assert len(users["nikki"]["source_pool"]) == 7

    assert "Rz180" in users["user1"]["topology"]
    assert float(users["user1"]["typical_floor_offset_m"]) == pytest.approx(0.0, abs=1e-6)
    assert len(users["user1"]["source_pool"]) == 3

    assert float(users["user2"]["typical_floor_offset_m"]) >= 0.14
    assert float(users["user2"]["boneOffsets"]["lowerLegLength"]) == pytest.approx(0.4078, abs=1e-4)
    assert "user2_meta_tape_shin" in users["user2"]["source_pool"]


def test_window_registry_covers_all_etalon_source_pools() -> None:
    data = cup.load_etalon_proportions()
    for uname, profile in data["users"].items():
        pool = profile["source_pool"]
        assert len(pool) >= 2, f"{uname}: source_pool too small"
        for label in pool:
            if label in cup.MANUAL_ANCHOR_LABELS:
                continue
            assert label in cup.CAPTURE_WINDOW_REGISTRY, f"{uname}: unregistered source_pool label {label!r}"
            spec = cup.CAPTURE_WINDOW_REGISTRY[label]
            assert spec.root_kind in ("sessions_highrate", "sessions_users")
            assert "\\" not in spec.rel_path and ":" not in spec.rel_path
            assert not spec.rel_path.startswith("/")
            assert 0.0 <= spec.t0 < spec.t1


def test_evaluate_consistency_good_pools_pass() -> None:
    data = cup.load_etalon_proportions()
    for user, n_caps in (("nikki", 7), ("user1", 3), ("user2", 2)):
        profile = data["users"][user]
        pool = _make_clean_pool(user, profile, n=n_caps)
        res = cup.evaluate_user_consistency(user, profile, pool)
        assert res["status"] == "PASS", f"{user} failed unexpectedly: {res['failures']}"
        assert res["passed"] is True
        assert res["failures"] == []
        assert res["floor_mismatch"]["passed"] is True
        assert res["polarity"]["passed"] is True
        if user == "nikki":
            assert "upperArmLength" in res["bones"] and "lowerArmLength" in res["bones"]
        else:
            assert "upperArmLength" not in res["bones"]


def test_evaluate_consistency_catches_leg_inflation_and_collapse() -> None:
    data = cup.load_etalon_proportions()
    nikki = data["users"]["nikki"]
    ll_canon_cm = float(nikki["boneOffsets"]["lowerLegLength"]) * 100.0
    ul_canon_cm = float(nikki["boneOffsets"]["upperLegLength"]) * 100.0

    # +4 cm lower-leg inflation on one capture must fail immediately
    pool_inflated = _make_clean_pool("nikki", nikki, n=4)
    pool_inflated[0]["bones_cm"]["lowerLegLength"] = ll_canon_cm + 4.0
    res_inf = cup.evaluate_user_consistency("nikki", nikki, pool_inflated)
    assert res_inf["passed"] is False
    assert res_inf["bones"]["lowerLegLength"]["passed"] is False
    assert any("lowerLegLength" in f for f in res_inf["failures"])

    # -3 cm upper-leg collapse must fail immediately
    pool_collapsed = _make_clean_pool("nikki", nikki, n=4)
    for item in pool_collapsed:
        item["bones_cm"]["upperLegLength"] = ul_canon_cm - 3.0
    res_col = cup.evaluate_user_consistency("nikki", nikki, pool_collapsed)
    assert res_col["passed"] is False
    assert res_col["bones"]["upperLegLength"]["passed"] is False
    assert any("upperLegLength" in f for f in res_col["failures"])


def test_evaluate_consistency_catches_high_cv_scatter() -> None:
    data = cup.load_etalon_proportions()
    u1 = data["users"]["user1"]
    ul_cm = float(u1["boneOffsets"]["upperLegLength"]) * 100.0

    # Zero-mean oscillation (+2.1, -2.1, 0.0 cm) keeps max_abs_dev <= 2.5 cm
    # while pushing CV% (~4.88%) well above the 3.0% limit.
    pool = _make_clean_pool("user1", u1, n=3)
    pool[0]["bones_cm"]["upperLegLength"] = ul_cm + 2.1
    pool[1]["bones_cm"]["upperLegLength"] = ul_cm - 2.1
    pool[2]["bones_cm"]["upperLegLength"] = ul_cm
    res = cup.evaluate_user_consistency("user1", u1, pool)
    assert res["passed"] is False
    assert res["bones"]["upperLegLength"]["cv_pct"] > 3.0
    assert any("CV=" in f and "upperLegLength" in f for f in res["failures"])


def test_evaluate_consistency_catches_floor_mismatch_fp_and_fn() -> None:
    data = cup.load_etalon_proportions()

    # False positive on nikki (0 FP required)
    nikki = data["users"]["nikki"]
    pool_n = _make_clean_pool("nikki", nikki, n=3)
    pool_n[1]["floor_mismatch_detected"] = True
    pool_n[1]["raw_floor_offset_cm"] = -12.4
    res_n = cup.evaluate_user_consistency("nikki", nikki, pool_n)
    assert res_n["passed"] is False
    assert res_n["floor_mismatch"]["passed"] is False
    assert any("floor_mismatch FP" in f for f in res_n["failures"])

    # False negative on user2 (100% TP required)
    u2 = data["users"]["user2"]
    pool_u2 = _make_clean_pool("user2", u2, n=2)
    pool_u2[0]["floor_mismatch_detected"] = False
    res_u2 = cup.evaluate_user_consistency("user2", u2, pool_u2)
    assert res_u2["passed"] is False
    assert res_u2["floor_mismatch"]["passed"] is False
    assert any("floor_mismatch FN" in f for f in res_u2["failures"])


def test_evaluate_consistency_catches_polarity_and_solve_regressions() -> None:
    data = cup.load_etalon_proportions()

    # Missing HIP=Rz180 on user1
    u1 = data["users"]["user1"]
    pool_miss = _make_clean_pool("user1", u1, n=3)
    pool_miss[2]["polarity_faults"] = []
    res_miss = cup.evaluate_user_consistency("user1", u1, pool_miss)
    assert res_miss["passed"] is False
    assert res_miss["polarity"]["passed"] is False

    # Neighbor contagion (CHEST=Rz180 alongside HIP=Rz180) on user1
    pool_cont = _make_clean_pool("user1", u1, n=3)
    pool_cont[0]["polarity_faults"].append({"slot": "CHEST", "label": "Rz180", "votes": 2, "r2": 0.4})
    res_cont = cup.evaluate_user_consistency("user1", u1, pool_cont)
    assert res_cont["passed"] is False
    assert res_cont["polarity"]["passed"] is False

    # False positive polarity fault on nikki
    nikki = data["users"]["nikki"]
    pool_fp = _make_clean_pool("nikki", nikki, n=3)
    pool_fp[0]["polarity_faults"] = [{"slot": "HIP", "label": "Rz180", "votes": 3, "r2": 0.6}]
    res_fp = cup.evaluate_user_consistency("nikki", nikki, pool_fp)
    assert res_fp["passed"] is False
    assert res_fp["polarity"]["passed"] is False

    # Unsolved arms on 9T nikki
    pool_no_arm = _make_clean_pool("nikki", nikki, n=3)
    pool_no_arm[1]["arms_solved"] = False
    res_na = cup.evaluate_user_consistency("nikki", nikki, pool_no_arm)
    assert res_na["passed"] is False
    assert any("arms_solved=False" in f for f in res_na["failures"])


def test_evaluate_consistency_handles_missing_optional_vs_required_data() -> None:
    data = cup.load_etalon_proportions()
    u1 = data["users"]["user1"]
    res_opt = cup.evaluate_user_consistency(
        "user1",
        u1,
        [],
        skipped_optional=("u1_054027_01_cal", "u1_060210_01_cal", "u1_063513_01_cal"),
    )
    assert res_opt["status"] == "SKIPPED_MISSING_OPTIONAL_DATA"
    assert res_opt["passed"] is True

    nikki = data["users"]["nikki"]
    res_req = cup.evaluate_user_consistency(
        "nikki",
        nikki,
        [],
        missing_required=("034031_calib (rec_2026-11-26_034031.slimebin)",),
    )
    assert res_req["status"] == "FAIL"
    assert res_req["passed"] is False


def test_build_draft_proportions_pure_ascii_and_non_mutating() -> None:
    etalon = cup.load_etalon_proportions()
    snap = copy.deepcopy(etalon)
    nikki = etalon["users"]["nikki"]
    pool = _make_clean_pool("nikki", nikki, n=3)
    ev = cup.evaluate_user_consistency("nikki", nikki, pool)
    ev["captures"] = pool
    report = {"users": {"nikki": ev}}

    draft = cup.build_draft_proportions(etalon, report)
    assert etalon == snap, "build_draft_proportions must not mutate input etalon dict"
    encoded = json.dumps(draft, indent=2, ensure_ascii=True).encode("ascii")
    assert all(b <= 127 for b in encoded)
    # Unobservable hipLength stays preserved at canonical 0.04 m
    assert draft["users"]["nikki"]["boneOffsets"]["hipLength"] == pytest.approx(0.04, abs=1e-6)


# ---------------------------------------------------------------------------
# Slow Tier-1 real multi-capture consistency test
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_real_multi_capture_user_proportions_consistency() -> None:
    sessions_dir, users_dir = cup.resolve_session_roots()
    if sessions_dir is None:
        pytest.skip("sessions_highrate/ not present on disk")

    mw = 1 if os.environ.get("PYTEST_XDIST_WORKER") else None
    report = cup.run_proportions_check(users=("nikki", "user1", "user2"), max_workers=mw, quiet=True)
    assert report["passed"] is True, cup.format_report_text(report)

    nikki_rep = report["users"]["nikki"]
    expected_nikki_n = 7 if users_dir is not None else 6
    assert nikki_rep["status"] == "PASS"
    assert nikki_rep["n_solved"] == expected_nikki_n
    assert nikki_rep["floor_mismatch"]["observed_count"] == 0
    assert nikki_rep["polarity"]["exact_match_count"] == expected_nikki_n

    for opt_user, expected_n in (("user1", 3), ("user2", 2)):
        urep = report["users"][opt_user]
        if users_dir is not None:
            assert urep["status"] == "PASS", f"{opt_user} failed: {urep['failures']}"
            assert urep["n_solved"] == expected_n
        else:
            assert urep["status"] == "SKIPPED_MISSING_OPTIONAL_DATA"
            assert urep["passed"] is True
