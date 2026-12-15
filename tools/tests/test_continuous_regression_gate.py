"""Tier 1 historical-escape and continuous regression gate unit tests.

Invariant:
  The continuous curve evaluation, timeline artifact separation, and diff-gate
  pipeline catches every historical escape class deterministically without
  masking pre-mount/xfer segments or silencing regressions behind signed
  averages or hard arm-sigma cliffs:
    1. 062454-style xfer_* pre-mount silent arm starvation (sigma_yaw=9.5 deg,
       +17..+36 deg staircase, arm_pub_l=0/86, +6.5 cm 3D hand closure excess).
    2. 232252-style multi-second >10 deg excursions, symmetric +15/-15 deg
       cancellation immunity, and <0.5 s dip bridging inside plateaus.
    3. Slow linear divergence from t=0 in Equalize @ 0.0 s (+4.0 deg/min).
    4. Dead-flat post-reset plateau (>10 deg error for >=30 s with <1 deg slew).
    5. Artifact separation (all-slot & per-slot exclude_clean_curve scoping,
       <=10% exclude budget unless long_pause_justified=True).
    6. 4-tier +-1.0 deg noise floor, continuous time-series diff windows, and
       honest TRADE_OFF classification (slower t_lock_s + tighter steady MAE).
    7. Direct 3D hand closure G1 bit-identical optical freeze immunity.
    8. Promoted etalon/timelines/*.timeline.json & etalon/narrations/*.md
       schema, round-trip, pure-ASCII, and scratch-token hygiene checks.
    9. tools/gate_and_pr_check.py --diff-gate list-vs-dict parity, nested
       corpus_kpis[k]["value"] regression, continuous_curve regression flag,
       and ref_algo_hash mismatch enforcement.
    10. Pre-existing ARM_STARVATION self-diff invariance (UNCHANGED, 0
       regressions) and unobservable / zero-drift arm non-false-alarm gating
       (yaw_usable_s >= 30.0 AND (mae_deg >= 3.0 or excess_mae_cm >= 2.0)).
Tier:
  Tier 1 (parallel-safe, pure NumPy/stdlib synthetic fixtures + read-only
  etalon/ validation, zero .slimebin/.ref.npz disk dependencies, zero shared
  mutable state).
Headroom budget:
  1 thread, < 64 MB RAM, < 3.0 s total runtime.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import continuous_curve_eval as cce  # noqa: E402
import gate_and_pr_check as gpc  # noqa: E402
import run_ref_spike_gate as rsg  # noqa: E402
import timeline_labels as tl_mod  # noqa: E402

_SCRATCH_TOKEN = "to" + "_" + "delete"


def _make_moving_hands_and_elbows(
    t_s: np.ndarray,
    *,
    l_excess_m: float = 0.0,
    r_excess_m: float = 0.0,
    d_eff_m: float = 0.28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth non-frozen 3D HMD/hand trajectories and 16-bone tail arrays."""
    n = int(len(t_s))
    phase = 2.0 * np.pi * 0.4 * t_s

    native_pos = np.zeros((n, 3, 3), dtype=np.float64)
    # HMD (slot 0)
    native_pos[:, 0, 0] = 0.02 * np.sin(phase)
    native_pos[:, 0, 1] = 1.65
    native_pos[:, 0, 2] = 0.02 * np.cos(phase)
    # Left hand controller (slot 1)
    native_pos[:, 1, 0] = -0.25 + 0.06 * np.sin(phase)
    native_pos[:, 1, 1] = 1.05 + 0.04 * np.cos(phase)
    native_pos[:, 1, 2] = 0.30 + 0.03 * np.sin(0.7 * phase)
    # Right hand controller (slot 2)
    native_pos[:, 2, 0] = 0.25 + 0.06 * np.cos(phase)
    native_pos[:, 2, 1] = 1.05 + 0.04 * np.sin(phase)
    native_pos[:, 2, 2] = 0.30 + 0.03 * np.cos(0.7 * phase)

    ref_tail = np.zeros((n, 16, 3), dtype=np.float64)
    live_tail = np.zeros((n, 16, 3), dtype=np.float64)
    # BONE_NAMES[12] = L_UPPER_ARM tail (left elbow), [13] = R_UPPER_ARM tail (right elbow)
    ref_tail[:, 12, :] = native_pos[:, 1, :] + np.array([0.0, d_eff_m, 0.0], dtype=np.float64)
    ref_tail[:, 13, :] = native_pos[:, 2, :] + np.array([0.0, d_eff_m, 0.0], dtype=np.float64)
    live_tail[:, 12, :] = native_pos[:, 1, :] + np.array([0.0, d_eff_m + l_excess_m, 0.0], dtype=np.float64)
    live_tail[:, 13, :] = native_pos[:, 2, :] + np.array([0.0, d_eff_m + r_excess_m, 0.0], dtype=np.float64)
    return native_pos, ref_tail, live_tail


def _make_synthetic_ref_live(
    dur_s: float = 120.0,
    fs: float = 50.0,
    *,
    mount_src: str = "explicit_mount",
    sigma_yaw_default: float = 2.0,
    l_excess_m: float = 0.0,
    r_excess_m: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """Construct minimal deterministic 9T synthetic ref + live dicts."""
    n = int(round(dur_s * fs))
    t_s = np.arange(n, dtype=np.float64) / float(fs)
    dt_s = cce._compute_dt(t_s)
    native_pos, ref_tail, live_tail = _make_moving_hands_and_elbows(
        t_s, l_excess_m=l_excess_m, r_excess_m=r_excess_m,
    )

    ref: dict[str, Any] = {
        "n_frames": n,
        "t_s": t_s,
        "rc": np.zeros(n, dtype=np.int32),
        "mode_6t": False,
        "slot_present": np.ones(9, dtype=bool),
        "fresh": np.ones((n, 9), dtype=bool),
        "bad_global": np.zeros(n, dtype=bool),
        "pause_tracking": np.zeros(n, dtype=bool),
        "native_connected": np.ones((n, 3), dtype=bool),
        "native_age_ms": np.full((n, 3), 5.0, dtype=np.float64),
        "obs_yaw": np.ones((n, 9), dtype=np.float64),
        "obs_mount": np.ones((n, 9), dtype=np.float64),
        "obs_pose": np.ones((n, 9), dtype=np.float64),
        "obs_strap": np.ones((n, 9), dtype=np.float64),
        "sigma_yaw_deg": np.full((n, 9), float(sigma_yaw_default), dtype=np.float64),
        "yaw_drift_deg": np.zeros((n, 9), dtype=np.float64),
        "segment_boundaries": [{"s0": 0, "s1": n, "mount_src": mount_src}],
        "native_pos": native_pos,
        "bone_tail_pos": ref_tail,
    }
    live: dict[str, Any] = {
        "n_frames": n,
        "frame_idx": np.arange(n, dtype=np.int64),
        "layout": 9,
        "applied_yaw_deg": np.zeros((n, 9), dtype=np.float64),
        "tail_pos": live_tail,
        "has_v2": False,
    }
    return ref, live, t_s, dt_s


def _make_valid_timeline(
    duration_s: float = 100.0,
    artifact_windows: list[dict[str, Any]] | None = None,
    *,
    long_pause_justified: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "recording": "rec_synth_test.slimebin",
        "user": "nikki",
        "topology": "9T",
        "duration_s": float(duration_s),
        "long_pause_justified": bool(long_pause_justified),
        "artifact_windows": list(artifact_windows or []),
        "ground_truth_windows": [],
        "segments": [
            {"id": "seg_all", "t0_s": 0.0, "t1_s": float(duration_s), "label": "active_walk"},
        ],
    }


def test_escape1_xfer_premount_silent_arm_starvation() -> None:
    """Escape #1: 062454-style xfer_* pre-mount silent arm starvation is caught."""
    assert cce._timeline_labels is not None

    ref_starved, live_starved, t_s, _ = _make_synthetic_ref_live(
        dur_s=120.0, fs=50.0, mount_src="xfer_rc7", l_excess_m=0.065,
    )
    ref_starved["sigma_yaw_deg"][:, 7] = 9.5  # Above legacy 6.0 deg cliff

    # +17..+36 deg staircase on L_UA (slot 7)
    l_err = np.zeros_like(t_s)
    l_err[(t_s >= 20.0) & (t_s < 50.0)] = 17.0
    l_err[(t_s >= 50.0) & (t_s < 85.0)] = 26.5
    l_err[t_s >= 85.0] = 36.0
    live_starved["applied_yaw_deg"][:, 7] = l_err

    status_starved = {
        "bg_ref_publish_counts": {
            "solves_completed": 86,
            "pub_seq_count": 86,
            "body_pub": 68,
            "arm_pub_l": 0,
            "arm_pub_r": 55,
        }
    }

    ref_healthy, live_healthy, _, _ = _make_synthetic_ref_live(
        dur_s=120.0, fs=50.0, mount_src="xfer_rc7", l_excess_m=0.0,
    )
    ref_healthy["sigma_yaw_deg"][:, 7] = 9.5
    status_healthy = {
        "bg_ref_publish_counts": {
            "solves_completed": 86,
            "pub_seq_count": 86,
            "body_pub": 68,
            "arm_pub_l": 52,
            "arm_pub_r": 55,
        }
    }

    starved_cc = cce.evaluate_continuous_curves(
        ref_starved, live_starved, "rec_synth_062454.slimebin",
        mode="normal", status_json=status_starved, timeline=None,
    )
    healthy_cc = cce.evaluate_continuous_curves(
        ref_healthy, live_healthy, "rec_synth_062454.slimebin",
        mode="normal", status_json=status_healthy, timeline=None,
    )

    # Pre-mount xfer_rc7 is tracked transparently yet NEVER masks out L_UA.
    assert starved_cc["frame_aligned_frac"] == pytest.approx(0.0, abs=1e-9)
    l_yaw = starved_cc["per_slot_yaw"]["L_UA"]
    assert l_yaw["n_valid"] > 0
    assert l_yaw["usable_s"] > 60.0
    assert l_yaw["mae_deg"] > 15.0

    # Sustained >10 deg staircase caught in 10s tier.
    l_excs = [e for e in starved_cc["excursions_gt10"] if e["slot"] == "L_UA" and e["classification"] == "clean"]
    assert len(l_excs) >= 1
    assert any(e["tier"] == "10s" and e["peak_abs_deg"] >= 35.9 for e in l_excs)

    # Silent BgRef arm starvation flagged explicitly on L_UA (and not R_UA).
    assert starved_cc["bg_pub_health"]["arm_starvation_slots"] == ["L_UA"]
    assert starved_cc["summary"]["arm_starvation_slots"] == ["L_UA"]
    assert any("ARM_STARVATION:L_UA" in f for f in starved_cc["bg_pub_health"]["flags"])

    # Direct 3D elbow-to-hand closure measures +6.5 cm excess on L_UA.
    hc_l = starved_cc["hand_closure_3d"]["L_UA"]
    assert hc_l["excess_mae_cm"] > 5.0
    assert hc_l["excess_mae_cm"] == pytest.approx(6.5, abs=0.1)
    assert hc_l["dur_excess_gt_5cm_s"] > 60.0

    # Diff against healthy baseline reports REGRESSED with explicit flags.
    diff = cce.diff_continuous_curve_reports(starved_cc, healthy_cc)
    assert diff["verdict"] == "REGRESSED"
    assert diff["has_regression"] is True
    assert diff["per_slot"]["L_UA"]["status"] == "REGRESSED"
    l_flags = [fl for fl in diff["flags"] if fl["slot"] == "L_UA"]
    assert len(l_flags) == 1
    reason = l_flags[0]["reason"]
    assert "ARM_STARVATION" in reason
    assert "hand_closure_excess" in reason
    assert "delta_mae" in reason
    assert "clean_excursion_ge5s" in reason


def test_escape2_symmetric_overshoot_and_dip_bridging() -> None:
    """Escape #2: Symmetric +15/-15 deg overshoots cannot cancel; <0.5 s dips bridge."""
    fs = 50.0
    n = int(60.0 * fs)
    t_s = np.arange(n, dtype=np.float64) / fs
    dt_s = cce._compute_dt(t_s)
    valid = np.ones(n, dtype=bool)

    # +15 deg for 8 s followed by -15 deg for 8 s (rest 0 deg).
    err = np.zeros(n, dtype=np.float64)
    err[(t_s >= 10.0) & (t_s < 18.0)] = 15.0
    err[(t_s >= 30.0) & (t_s < 38.0)] = -15.0

    metrics = cce.compute_continuous_slot_metrics(t_s, dt_s, err, valid)
    assert abs(metrics["signed_mean_deg"]) < 0.2
    assert metrics["area_abs_deg_s"] == pytest.approx(240.0, abs=1.0)
    assert metrics["mae_deg"] == pytest.approx(4.0, abs=0.05)

    excs = cce.detect_sustained_excursions(
        t_s, err, valid, threshold_deg=10.0, min_dur_s=2.0, max_gap_s=0.5, slot_idx=1,
    )
    assert len(excs) == 2
    excs_sorted = sorted(excs, key=lambda e: e["t0_s"])
    assert excs_sorted[0]["tier"] == "5s"
    assert excs_sorted[0]["t0_s"] == pytest.approx(10.0, abs=0.05)
    assert excs_sorted[0]["t1_s"] == pytest.approx(17.98, abs=0.05)
    assert excs_sorted[0]["peak_abs_deg"] == pytest.approx(15.0, abs=0.05)
    assert excs_sorted[0]["signed_mean_deg"] == pytest.approx(15.0, abs=0.05)

    assert excs_sorted[1]["tier"] == "5s"
    assert excs_sorted[1]["t0_s"] == pytest.approx(30.0, abs=0.05)
    assert excs_sorted[1]["t1_s"] == pytest.approx(37.98, abs=0.05)
    assert excs_sorted[1]["peak_abs_deg"] == pytest.approx(15.0, abs=0.05)
    assert excs_sorted[1]["signed_mean_deg"] == pytest.approx(-15.0, abs=0.05)

    # Brief <0.5 s dip inside a 12 s >10 deg plateau bridges into 1 continuous 10s-tier excursion.
    err_dip = np.zeros(n, dtype=np.float64)
    err_dip[(t_s >= 10.0) & (t_s <= 22.0)] = 14.0
    err_dip[(t_s >= 15.5) & (t_s < 15.8)] = 4.0  # 0.30 s dip (< 0.5 s max_gap_s)
    bridged = cce.detect_sustained_excursions(
        t_s, err_dip, valid, threshold_deg=10.0, min_dur_s=2.0, max_gap_s=0.5, slot_idx=2,
    )
    assert len(bridged) == 1
    assert bridged[0]["tier"] == "10s"
    assert bridged[0]["t0_s"] == pytest.approx(10.0, abs=0.05)
    assert bridged[0]["t1_s"] == pytest.approx(22.0, abs=0.05)
    assert bridged[0]["dur_s"] >= 11.9

    # Contrast: a >=0.5 s dip (0.7 s) splits into 2 separate excursions.
    err_split = np.zeros(n, dtype=np.float64)
    err_split[(t_s >= 10.0) & (t_s <= 22.0)] = 14.0
    err_split[(t_s >= 15.5) & (t_s < 16.2)] = 4.0  # 0.70 s dip (>= 0.5 s)
    split_excs = cce.detect_sustained_excursions(
        t_s, err_split, valid, threshold_deg=10.0, min_dur_s=2.0, max_gap_s=0.5, slot_idx=2,
    )
    assert len(split_excs) == 2


def test_escape3_slow_linear_divergence_equalize_t0() -> None:
    """Escape #3: Slow 180 s 0->+12 deg (+4.0 deg/min) ramp in Equalize @ 0.0 s is caught."""
    ref_cand, live_cand, t_s, _ = _make_synthetic_ref_live(dur_s=180.0, fs=50.0)
    ref_base, live_base, _, _ = _make_synthetic_ref_live(dur_s=180.0, fs=50.0)

    # Linear +4.0 deg/min ramp on HIP (slot 0) from t=0 to t=180 s (0 -> +12.0 deg).
    live_cand["applied_yaw_deg"][:, 0] = (12.0 / 180.0) * t_s

    cand_cc = cce.evaluate_continuous_curves(
        ref_cand, live_cand, "rec_synth_user1_ramp.slimebin", mode="equalize_0s", timeline=None,
    )
    base_cc = cce.evaluate_continuous_curves(
        ref_base, live_base, "rec_synth_user1_ramp.slimebin", mode="equalize_0s", timeline=None,
    )

    hip = cand_cc["per_slot_yaw"]["HIP"]
    assert hip["drift_slope_deg_per_min"] == pytest.approx(4.0, abs=0.05)
    assert hip["max_seg_drift_slope_deg_per_min"] == pytest.approx(4.0, abs=0.05)

    hip_excs = [e for e in cand_cc["excursions_gt10"] if e["slot"] == "HIP" and e["classification"] == "clean"]
    assert len(hip_excs) == 1
    assert hip_excs[0]["tier"] == "10s"
    assert hip_excs[0]["t0_s"] == pytest.approx(150.0, abs=0.2)
    assert hip_excs[0]["dur_s"] >= 29.5

    diff = cce.diff_continuous_curve_reports(cand_cc, base_cc)
    assert diff["verdict"] == "REGRESSED"
    assert diff["has_regression"] is True
    assert diff["per_slot"]["HIP"]["status"] == "REGRESSED"
    hip_flag = next(fl for fl in diff["flags"] if fl["slot"] == "HIP")
    assert "delta_drift_slope" in hip_flag["reason"]


def test_escape4_dead_flat_post_reset_plateau() -> None:
    """Escape #4: Reset at t=20 s followed by 45 s flat +18 deg error flags dead_flat_plateau."""
    ref_flat, live_flat, t_s, dt_s = _make_synthetic_ref_live(dur_s=100.0, fs=50.0)
    ref_ok, live_ok, _, _ = _make_synthetic_ref_live(dur_s=100.0, fs=50.0)

    rc = np.zeros(len(t_s), dtype=np.int32)
    rc[t_s >= 20.0] = 1
    ref_flat["rc"] = rc.copy()
    ref_ok["rc"] = rc.copy()

    # Post-reset yaw drift is -18 deg so applied=0 -> error = +18 deg.
    ref_flat["yaw_drift_deg"][t_s >= 20.0, 2] = -18.0
    ref_ok["yaw_drift_deg"][t_s >= 20.0, 2] = -18.0

    # Dead-flat candidate: applied_yaw changes < 0.2 deg peak-to-peak during 45 s [20..65 s], then stays flat.
    app_flat = np.zeros_like(t_s)
    m_post = t_s >= 20.0
    app_flat[m_post] = 0.08 * np.sin(0.2 * (t_s[m_post] - 20.0))
    live_flat["applied_yaw_deg"][:, 2] = app_flat

    # Healthy baseline: slews smoothly to -18 deg within 4 s after reset.
    app_ok = np.zeros_like(t_s)
    m_ramp = (t_s >= 20.0) & (t_s < 24.0)
    app_ok[m_ramp] = -18.0 * ((t_s[m_ramp] - 20.0) / 4.0)
    app_ok[t_s >= 24.0] = -18.0
    live_ok["applied_yaw_deg"][:, 2] = app_ok

    # Direct compute_post_reset_convergence check on CHEST (slot 2).
    err_flat = cce._wrap_deg(live_flat["applied_yaw_deg"][:, 2] - ref_flat["yaw_drift_deg"][:, 2])
    valid = np.ones(len(t_s), dtype=bool)
    conv_flat = cce.compute_post_reset_convergence(
        t_s, dt_s, rc, err_flat, live_flat["applied_yaw_deg"][:, 2], valid, slot_idx=2, timeline=None,
    )
    assert len(conv_flat) == 1
    assert conv_flat[0]["dead_flat_plateau"] is True
    assert conv_flat[0]["applied_change_60s_deg"] < 0.2
    assert conv_flat[0]["initial_err_deg"] == pytest.approx(18.0, abs=0.25)

    # Full evaluate_continuous_curves + diff check.
    flat_cc = cce.evaluate_continuous_curves(
        ref_flat, live_flat, "rec_synth_deadflat.slimebin", mode="normal", timeline=None,
    )
    ok_cc = cce.evaluate_continuous_curves(
        ref_ok, live_ok, "rec_synth_deadflat.slimebin", mode="normal", timeline=None,
    )
    assert flat_cc["summary"]["n_dead_flat_plateaus"] == 1
    assert ok_cc["summary"]["n_dead_flat_plateaus"] == 0
    assert ok_cc["post_reset_convergence"]["CHEST"][0]["t_lock_s"] is not None
    assert ok_cc["post_reset_convergence"]["CHEST"][0]["t_lock_s"] < 6.0

    diff = cce.diff_continuous_curve_reports(flat_cc, ok_cc)
    assert diff["verdict"] == "REGRESSED"
    assert diff["has_regression"] is True
    assert diff["per_slot"]["CHEST"]["status"] == "REGRESSED"
    ch_flag = next(fl for fl in diff["flags"] if fl["slot"] == "CHEST")
    assert "new_dead_flat_plateau" in ch_flag["reason"]


def test_artifact_separation_per_slot_scoping_and_budget() -> None:
    """Artifact separation: all-slot vs per-slot exclude_clean_curve and <=10% budget."""
    # 5a: +50 deg 4 s intentional sideways reset (slots="all") cleanly excluded.
    ref_all, live_all, t_s, _ = _make_synthetic_ref_live(dur_s=100.0, fs=50.0)
    live_all["applied_yaw_deg"][(t_s >= 40.0) & (t_s <= 44.0), :] = 50.0
    tl_all = _make_valid_timeline(
        duration_s=100.0,
        artifact_windows=[{
            "id": "rst_sideways",
            "t0_s": 40.0,
            "t1_s": 44.0,
            "slots": "all",
            "policy": "exclude_clean_curve",
            "kind": "intentional_sideways_reset",
        }],
    )
    assert tl_mod.validate_timeline_doc(tl_all) == []
    cc_all = cce.evaluate_continuous_curves(
        ref_all, live_all, "rec_synth_art_all.slimebin", mode="normal", timeline=tl_all,
    )
    for sname in cce.SLOT_NAMES:
        assert cc_all["per_slot_yaw"][sname]["mae_deg"] == pytest.approx(0.0, abs=1e-9)
    assert cc_all["excursions_gt10"] == []
    assert cc_all["artifact_excluded_s"] == pytest.approx(4.02, abs=0.1)

    # 5b: CHEST-only exclude_clean_curve excludes CHEST while simultaneous L_UA spike is STILL caught.
    ref_slot, live_slot, t_s2, _ = _make_synthetic_ref_live(dur_s=120.0, fs=50.0)
    win = (t_s2 >= 50.0) & (t_s2 <= 60.0)
    live_slot["applied_yaw_deg"][win, 2] = 20.0  # CHEST
    live_slot["applied_yaw_deg"][win, 7] = 20.0  # L_UA
    tl_chest = _make_valid_timeline(
        duration_s=120.0,
        artifact_windows=[{
            "id": "chest_tap",
            "t0_s": 50.0,
            "t1_s": 60.0,
            "slots": ["CHEST"],
            "policy": "exclude_clean_curve",
            "kind": "tracker_tap",
        }],
    )
    assert tl_mod.validate_timeline_doc(tl_chest) == []
    cc_slot = cce.evaluate_continuous_curves(
        ref_slot, live_slot, "rec_synth_art_slot.slimebin", mode="normal", timeline=tl_chest,
    )
    assert cc_slot["per_slot_yaw"]["CHEST"]["mae_deg"] == pytest.approx(0.0, abs=1e-9)
    assert cc_slot["per_slot_yaw"]["CHEST"]["artifact_excluded_s"] == pytest.approx(10.02, abs=0.1)
    assert not any(e["slot"] == "CHEST" for e in cc_slot["excursions_gt10"])

    assert cc_slot["per_slot_yaw"]["L_UA"]["artifact_excluded_s"] == pytest.approx(0.0, abs=1e-9)
    assert cc_slot["per_slot_yaw"]["L_UA"]["mae_deg"] > 1.5
    lua_excs = [e for e in cc_slot["excursions_gt10"] if e["slot"] == "L_UA" and e["classification"] == "clean"]
    assert len(lua_excs) == 1
    assert lua_excs[0]["tier"] == "10s"
    assert lua_excs[0]["peak_abs_deg"] == pytest.approx(20.0, abs=0.1)

    # 5c: validate_timeline_doc rejects >10% all-slot clean-exclude budget unless long_pause_justified=True.
    pause_win = [{
        "id": "pause_15s",
        "t0_s": 20.0,
        "t1_s": 35.0,
        "slots": "all",
        "policy": "exclude_clean_curve",
        "kind": "pause_tracking_gap",
    }]
    tl_over = _make_valid_timeline(duration_s=100.0, artifact_windows=pause_win, long_pause_justified=False)
    errs_over = tl_mod.validate_timeline_doc(tl_over)
    assert any("max_exclude_frac" in e for e in errs_over)

    tl_justified = _make_valid_timeline(duration_s=100.0, artifact_windows=pause_win, long_pause_justified=True)
    assert tl_mod.validate_timeline_doc(tl_justified) == []

    # Non-pause >10% exclusion must still fail even when long_pause_justified=True.
    non_pause_win = [{
        "id": "ctrl_loss_15s",
        "t0_s": 20.0,
        "t1_s": 35.0,
        "slots": "all",
        "policy": "exclude_clean_curve",
        "kind": "controller_loss",
    }]
    tl_bad_nonpause = _make_valid_timeline(duration_s=100.0, artifact_windows=non_pause_win, long_pause_justified=True)
    assert any("max_exclude_frac" in e for e in tl_mod.validate_timeline_doc(tl_bad_nonpause))


def test_noise_floor_time_series_diff_and_tradeoff_reporting() -> None:
    """4-tier +-1.0 deg noise floor, exact [t0..t1] diff windows, and TRADE_OFF status."""
    # 6a: +-0.7 deg noise -> UNCHANGED
    ref_b, live_b, t_s, _ = _make_synthetic_ref_live(dur_s=100.0, fs=50.0)
    ref_n, live_n, _, _ = _make_synthetic_ref_live(dur_s=100.0, fs=50.0)
    live_n["applied_yaw_deg"][:, 2] = 0.7 * np.sin(2.0 * np.pi * 0.25 * t_s)

    base_cc = cce.evaluate_continuous_curves(ref_b, live_b, "rec_synth_nf.slimebin", mode="normal", timeline=None)
    noise_cc = cce.evaluate_continuous_curves(ref_n, live_n, "rec_synth_nf.slimebin", mode="normal", timeline=None)
    diff_noise = cce.diff_continuous_curve_reports(noise_cc, base_cc)
    assert diff_noise["verdict"] == "UNCHANGED"
    assert diff_noise["has_regression"] is False
    assert diff_noise["flags"] == []

    # 6b: +2.5 deg sustained worsening on [30..80 s] -> REGRESSED + exact [t0..t1] window
    ref_w, live_w, _, _ = _make_synthetic_ref_live(dur_s=100.0, fs=50.0)
    live_w["applied_yaw_deg"][(t_s >= 30.0) & (t_s <= 80.0), 2] = 2.5
    worse_cc = cce.evaluate_continuous_curves(ref_w, live_w, "rec_synth_nf.slimebin", mode="normal", timeline=None)
    diff_worse = cce.diff_continuous_curve_reports(worse_cc, base_cc)
    assert diff_worse["verdict"] == "REGRESSED"
    assert diff_worse["has_regression"] is True
    assert diff_worse["per_slot"]["CHEST"]["status"] == "REGRESSED"

    ts_wins = cce.diff_continuous_time_series(
        t_s,
        live_w["applied_yaw_deg"][:, 2],
        live_b["applied_yaw_deg"][:, 2],
        np.ones(len(t_s), dtype=bool),
        slot_idx=2,
        timeline=None,
    )
    assert len(ts_wins) == 1
    assert ts_wins[0]["t0_s"] == pytest.approx(30.0, abs=0.05)
    assert ts_wins[0]["t1_s"] == pytest.approx(80.0, abs=0.05)
    assert ts_wins[0]["mean_delta_deg"] == pytest.approx(2.5, abs=0.05)
    assert ts_wins[0]["peak_delta_deg"] == pytest.approx(2.5, abs=0.05)
    assert ts_wins[0]["classification"] == "clean"

    # 6c: +15 s slower post-reset t_lock_s paired with -2.0 deg tighter steady MAE -> TRADE_OFF
    ref_tb, live_tb, t_tr, _ = _make_synthetic_ref_live(dur_s=450.0, fs=20.0)
    ref_tc, live_tc, _, _ = _make_synthetic_ref_live(dur_s=450.0, fs=20.0)
    rc_tr = np.zeros(len(t_tr), dtype=np.int32)
    rc_tr[t_tr >= 20.0] = 1
    ref_tb["rc"] = rc_tr.copy()
    ref_tc["rc"] = rc_tr.copy()

    # Baseline: steady 4.0 deg, locks 3 s after reset (t=23 s).
    err_tb = np.full(len(t_tr), 4.0, dtype=np.float64)
    err_tb[(t_tr >= 20.0) & (t_tr < 23.0)] = 7.0
    live_tb["applied_yaw_deg"][:, 3] = err_tb

    # Candidate: tighter steady 1.5 deg (delta_mae ~ -2.35 deg), but locks 18 s after reset (+15 s slower).
    # 18 s / 450 s = 4.0% < 5% so p95 stays at steady 1.5 deg and never triggers >10 deg excursion.
    err_tc = np.full(len(t_tr), 1.5, dtype=np.float64)
    err_tc[(t_tr >= 20.0) & (t_tr < 38.0)] = 5.8
    live_tc["applied_yaw_deg"][:, 3] = err_tc

    tb_cc = cce.evaluate_continuous_curves(ref_tb, live_tb, "rec_synth_tradeoff.slimebin", mode="normal", timeline=None)
    tc_cc = cce.evaluate_continuous_curves(ref_tc, live_tc, "rec_synth_tradeoff.slimebin", mode="normal", timeline=None)
    diff_tr = cce.diff_continuous_curve_reports(tc_cc, tb_cc)
    assert diff_tr["verdict"] == "TRADE_OFF"
    assert diff_tr["has_regression"] is False
    assert diff_tr["per_slot"]["L_TH"]["status"] == "TRADE_OFF"
    assert diff_tr["per_slot"]["L_TH"]["delta_t_lock_s"] == pytest.approx(15.0, abs=0.2)
    assert diff_tr["per_slot"]["L_TH"]["delta_mae_deg"] < -2.0
    assert any(fl["slot"] == "L_TH" and fl["status"] == "TRADE_OFF" for fl in diff_tr["flags"])


def test_hand_closure_3d_g1_optical_freeze_immunity() -> None:
    """Direct 3D hand closure masks out 10 s G1 bit-identical optical freezes."""
    fs = 50.0
    n = int(40.0 * fs)
    t_s = np.arange(n, dtype=np.float64) / fs
    dt_s = cce._compute_dt(t_s)
    native_pos, ref_tail, live_tail = _make_moving_hands_and_elbows(t_s, l_excess_m=0.0, r_excess_m=0.0)
    native_conn = np.ones((n, 3), dtype=bool)
    valid = np.ones(n, dtype=bool)

    # Inject a 10 s bit-identical optical freeze on L_HAND [15..25 s] while live arm moves +30 cm.
    m_frz = (t_s >= 15.0) & (t_s < 25.0)
    i_frz0 = int(np.flatnonzero(m_frz)[0])
    native_pos_frz = native_pos.copy()
    native_pos_frz[m_frz, 1, :] = native_pos_frz[i_frz0, 1, :]
    live_tail_frz = live_tail.copy()
    live_tail_frz[m_frz, 12, :] = native_pos_frz[i_frz0, 1, :] + np.array([0.0, 0.58, 0.0], dtype=np.float64)
    ref_tail_frz = ref_tail.copy()
    ref_tail_frz[m_frz, 12, :] = native_pos_frz[i_frz0, 1, :] + np.array([0.0, 0.28, 0.0], dtype=np.float64)

    hc = cce.compute_hand_closure_3d(
        t_s, dt_s,
        live_tail_frz[:, [12, 13], :],
        ref_tail_frz[:, [12, 13], :],
        native_pos_frz,
        native_conn,
        valid,
        valid,
    )
    assert hc["L_UA"]["freeze_s"] >= 9.5
    assert hc["L_UA"]["usable_s"] == pytest.approx(30.0, abs=0.5)
    assert abs(hc["L_UA"]["excess_mae_cm"]) < 0.05
    assert hc["L_UA"]["dur_excess_gt_5cm_s"] == pytest.approx(0.0, abs=1e-9)

    # Control: when hand is genuinely moving (not frozen) and live deviates +30 cm, excess IS caught.
    live_tail_real = live_tail.copy()
    live_tail_real[m_frz, 12, :] = native_pos[m_frz, 1, :] + np.array([0.0, 0.58, 0.0], dtype=np.float64)
    hc_real = cce.compute_hand_closure_3d(
        t_s, dt_s,
        live_tail_real[:, [12, 13], :],
        ref_tail[:, [12, 13], :],
        native_pos,
        native_conn,
        valid,
        valid,
    )
    assert hc_real["L_UA"]["freeze_s"] == pytest.approx(0.0, abs=1e-9)
    assert hc_real["L_UA"]["excess_mae_cm"] > 5.0
    assert hc_real["L_UA"]["dur_excess_gt_5cm_s"] >= 9.5


def test_promoted_etalon_timelines_and_narrations_valid() -> None:
    """Validate all promoted etalon/timelines/*.timeline.json and etalon/narrations/*.md."""
    tl_dir = REPO_ROOT / "etalon" / "timelines"
    tl_files = sorted(tl_dir.glob("*.timeline.json"))
    assert len(tl_files) >= 14, f"Expected >= 14 promoted timelines, found {len(tl_files)}"

    for fp in tl_files:
        raw = fp.read_bytes()
        non_ascii = [i for i, b in enumerate(raw) if b > 127]
        assert not non_ascii, f"{fp.name} has {len(non_ascii)} non-ASCII byte(s)"
        text = raw.decode("utf-8")
        assert _SCRATCH_TOKEN not in text.lower(), f"{fp.name} contains scratch path token"

        doc = json.loads(text)
        errs = tl_mod.validate_timeline_doc(doc)
        assert errs == [], f"{fp.name} failed validate_timeline_doc: {errs}"

        loaded = tl_mod.load_recording_timeline(doc["recording"])
        assert loaded is not None, f"load_recording_timeline returned None for {doc['recording']}"
        assert loaded["schema_version"] == 2
        assert loaded["recording"] == doc["recording"]
        errs_rt = tl_mod.validate_timeline_doc(loaded)
        assert errs_rt == [], f"{fp.name} failed round-trip validate_timeline_doc: {errs_rt}"

    narr_dir = REPO_ROOT / "etalon" / "narrations"
    narr_files = sorted(narr_dir.glob("*.md"))
    assert len(narr_files) >= 2, f"Expected promoted narrations in {narr_dir}"
    for fp in narr_files:
        raw = fp.read_bytes()
        non_ascii = [i for i, b in enumerate(raw) if b > 127]
        assert not non_ascii, f"{fp.name} has {len(non_ascii)} non-ASCII byte(s)"
        text = raw.decode("utf-8")
        assert _SCRATCH_TOKEN not in text.lower(), f"{fp.name} contains scratch path token"


def test_gate_and_pr_check_diff_gate_regressions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify gate_and_pr_check.run_diff_gate across list/dict, nested KPIs, cc flags, and ref hash."""
    # Direct _num helper check for nested {"value": x} vs scalar vs bool.
    assert gpc._num({"value": 12.5}) == 12.5
    assert gpc._num(3.25) == 3.25
    assert gpc._num(True) is None

    # Build a clean baseline continuous_curve report and a regressed one.
    ref_ok, live_ok, t_s, _ = _make_synthetic_ref_live(dur_s=90.0, fs=20.0)
    ref_bad, live_bad, _, _ = _make_synthetic_ref_live(dur_s=90.0, fs=20.0, l_excess_m=0.065)
    live_bad["applied_yaw_deg"][t_s >= 15.0, 7] = 22.0
    cc_ok = cce.evaluate_continuous_curves(
        ref_ok, live_ok, "rec_gate_a.slimebin", mode="normal",
        status_json={"bg_ref_publish_counts": {"solves_completed": 20, "pub_seq_count": 20, "body_pub": 18, "arm_pub_l": 14, "arm_pub_r": 14}},
        timeline=None,
    )
    cc_bad = cce.evaluate_continuous_curves(
        ref_bad, live_bad, "rec_gate_a.slimebin", mode="normal",
        status_json={"bg_ref_publish_counts": {"solves_completed": 20, "pub_seq_count": 20, "body_pub": 18, "arm_pub_l": 0, "arm_pub_r": 14}},
        timeline=None,
    )

    rec_name = "rec_gate_a.slimebin"
    base_doc = {
        "schema_version": 2,
        "ref_algo_hash": "abc123def4567890",
        "slimevr_git": {"short": "base1234"},
        "corpus_kpis": {
            "kpi1_e_yaw_causal_p95_deg": {"kpi": "KPI-1", "unit": "deg", "value": 4.2},
        },
        "recordings": {
            rec_name: {
                "recording": rec_name,
                "server_version": "base1234",
                "kpis": {"kpi1_e_yaw_causal_p95_deg": 4.2},
                "continuous_curve": cc_ok,
            },
        },
    }
    base_p = tmp_path / "base.json"
    base_p.write_text(json.dumps(base_doc), encoding="utf-8")

    # (a) List-format candidate vs dict-format baseline exact match -> rc == 0.
    cand_a = {
        "schema_version": 2,
        "ref_algo_hash": "abc123def4567890",
        "slimevr_git": {"short": "cand1234"},
        "corpus_kpis": {
            "kpi1_e_yaw_causal_p95_deg": {"kpi": "KPI-1", "unit": "deg", "value": 4.2},
        },
        "recordings": [
            {
                "recording": rec_name,
                "server_version": "cand1234",
                "kpis": {"kpi1_e_yaw_causal_p95_deg": 4.2},
                "continuous_curve": cc_ok,
            },
        ],
    }
    cand_a_p = tmp_path / "cand_a.json"
    cand_a_p.write_text(json.dumps(cand_a), encoding="utf-8")
    rc_a = gpc.run_diff_gate(cand_a_p, base_p, top_k=10)
    out_a = capsys.readouterr().out
    assert rc_a == 0
    assert "common=1 missing=0" in out_a
    assert "0.000000 EXACT MATCH" in out_a
    assert "Diff Gate Verdict: PASS" in out_a

    # (b) Real nested corpus_kpis[k]["value"] + recording KPI regression -> rc == 1.
    cand_b = json.loads(json.dumps(cand_a))
    cand_b["corpus_kpis"]["kpi1_e_yaw_causal_p95_deg"]["value"] = 12.8
    cand_b["recordings"][0]["kpis"]["kpi1_e_yaw_causal_p95_deg"] = 12.8
    cand_b_p = tmp_path / "cand_b.json"
    cand_b_p.write_text(json.dumps(cand_b), encoding="utf-8")
    rc_b = gpc.run_diff_gate(cand_b_p, base_p, top_k=10)
    out_b = capsys.readouterr().out
    assert rc_b == 1
    assert "corpus_kpi_diffs=1" in out_b
    assert "kpi1_e_yaw_causal_p95_deg" in out_b
    assert "Diff Gate Verdict: FAIL" in out_b

    # (c) Continuous-curve regression flag even when legacy KPIs match -> rc == 1.
    cand_c = json.loads(json.dumps(cand_a))
    cand_c["recordings"][0]["continuous_curve"] = cc_bad
    cand_c_p = tmp_path / "cand_c.json"
    cand_c_p.write_text(json.dumps(cand_c), encoding="utf-8")
    rc_c = gpc.run_diff_gate(cand_c_p, base_p, top_k=10)
    out_c = capsys.readouterr().out
    assert rc_c == 1
    assert "Continuous Curve Diff:" in out_c
    assert "[REGRESSED]" in out_c
    assert "L_UA" in out_c
    assert "Diff Gate Verdict: FAIL" in out_c

    # (d) ref_algo_hash mismatch even when all metrics match -> rc == 1.
    cand_d = json.loads(json.dumps(cand_a))
    cand_d["ref_algo_hash"] = "deadbeef00009999"
    cand_d_p = tmp_path / "cand_d.json"
    cand_d_p.write_text(json.dumps(cand_d), encoding="utf-8")
    rc_d = gpc.run_diff_gate(cand_d_p, base_p, top_k=10)
    out_d = capsys.readouterr().out
    assert rc_d == 1
    assert "ref_algo_hash mismatch" in out_d
    assert "Diff Gate Verdict: FAIL" in out_d


def test_arm_starvation_self_diff_and_observability_error_gating() -> None:
    """Self-diff with pre-existing ARM_STARVATION stays UNCHANGED; unobs/zero-drift arms do not false-alarm."""
    status_zero_pub = {
        "bg_ref_publish_counts": {
            "solves_completed": 51,
            "pub_seq_count": 51,
            "body_pub": 45,
            "arm_pub_l": 0,
            "arm_pub_r": 0,
        }
    }

    # (a) Unobservable straight-hanging controller arm (yaw_usable_s == 0, hc_u ~ 100 s) -> NO ARM_STARVATION.
    ref_unobs, live_unobs, _, _ = _make_synthetic_ref_live(dur_s=100.0, fs=20.0, l_excess_m=0.04)
    ref_unobs["obs_yaw"][:, 7] = 0.0  # L_UA unobservable in yaw despite connected controller
    ref_unobs["obs_yaw"][:, 8] = 0.0  # R_UA unobservable in yaw
    cc_unobs = cce.evaluate_continuous_curves(
        ref_unobs, live_unobs, "rec_synth_unobs_arm.slimebin",
        mode="normal", status_json=status_zero_pub, timeline=None,
    )
    assert cc_unobs["per_slot_yaw"]["L_UA"]["usable_s"] == pytest.approx(0.0, abs=1e-9)
    assert cc_unobs["hand_closure_3d"]["L_UA"]["usable_s"] > 90.0
    assert cc_unobs["bg_pub_health"]["arm_starvation_slots"] == []
    assert cc_unobs["summary"]["arm_starvation_slots"] == []

    # (b) Observable zero-drift arm (yaw_usable_s ~ 100 s, mae = 0.3 deg, hc_excess = 0.1 cm) -> NO ARM_STARVATION.
    ref_zd, live_zd, _, _ = _make_synthetic_ref_live(dur_s=100.0, fs=20.0, l_excess_m=0.001, r_excess_m=0.001)
    live_zd["applied_yaw_deg"][:, 7] = 0.3
    live_zd["applied_yaw_deg"][:, 8] = 0.2
    cc_zd = cce.evaluate_continuous_curves(
        ref_zd, live_zd, "rec_synth_zerodrift_arm.slimebin",
        mode="equalize_0s", status_json=status_zero_pub, timeline=None,
    )
    assert cc_zd["per_slot_yaw"]["L_UA"]["usable_s"] > 90.0
    assert cc_zd["per_slot_yaw"]["L_UA"]["mae_deg"] == pytest.approx(0.3, abs=0.05)
    assert cc_zd["hand_closure_3d"]["L_UA"]["excess_mae_cm"] == pytest.approx(0.1, abs=0.05)
    assert cc_zd["bg_pub_health"]["arm_starvation_slots"] == []

    # (c) Observable drifted starved arm (yaw_usable_s ~ 100 s, mae = 12 deg, arm_pub = 0) -> FLAGS ARM_STARVATION.
    ref_dr, live_dr, _, _ = _make_synthetic_ref_live(dur_s=100.0, fs=20.0, l_excess_m=0.002, r_excess_m=0.0)
    live_dr["applied_yaw_deg"][:, 7] = 12.0  # Drifted L_UA (even with small hc excess, mae >= 3.0 triggers)
    live_dr["applied_yaw_deg"][:, 8] = 0.25  # Zero-drift R_UA stays clean
    cc_dr = cce.evaluate_continuous_curves(
        ref_dr, live_dr, "rec_synth_starved_arm.slimebin",
        mode="equalize_0s", status_json=status_zero_pub, timeline=None,
    )
    assert cc_dr["bg_pub_health"]["arm_starvation_slots"] == ["L_UA"]
    assert cc_dr["summary"]["arm_starvation_slots"] == ["L_UA"]

    # (d) Self-diff of a report carrying a pre-existing ARM_STARVATION slot returns UNCHANGED (0 regressions).
    self_diff = cce.diff_continuous_curve_reports(cc_dr, cc_dr)
    assert self_diff["verdict"] == "UNCHANGED"
    assert self_diff["has_regression"] is False
    assert self_diff["counts"]["REGRESSED"] == 0
    assert self_diff["per_slot"]["L_UA"]["status"] == "UNCHANGED"
    assert self_diff["flags"] == []

    # (e) Regression from healthy baseline (arm_pub_l = 40/51) to >50% pub drop (10/51) + worsening MAE still flags ARM_PUB_DROP.
    ref_hb, live_hb, _, _ = _make_synthetic_ref_live(dur_s=100.0, fs=20.0)
    live_hb["applied_yaw_deg"][:, 7] = 1.0
    cc_hb = cce.evaluate_continuous_curves(
        ref_hb, live_hb, "rec_synth_pubdrop.slimebin",
        mode="normal",
        status_json={"bg_ref_publish_counts": {"solves_completed": 51, "pub_seq_count": 51, "body_pub": 45, "arm_pub_l": 40, "arm_pub_r": 40}},
        timeline=None,
    )
    ref_pd, live_pd, _, _ = _make_synthetic_ref_live(dur_s=100.0, fs=20.0)
    live_pd["applied_yaw_deg"][:, 7] = 1.8  # +0.8 deg > 0.5 deg worsening (< 1.0 deg MAE noise floor)
    cc_pd = cce.evaluate_continuous_curves(
        ref_pd, live_pd, "rec_synth_pubdrop.slimebin",
        mode="normal",
        status_json={"bg_ref_publish_counts": {"solves_completed": 51, "pub_seq_count": 51, "body_pub": 45, "arm_pub_l": 10, "arm_pub_r": 40}},
        timeline=None,
    )
    diff_pd = cce.diff_continuous_curve_reports(cc_pd, cc_hb)
    assert diff_pd["verdict"] == "REGRESSED"
    assert diff_pd["has_regression"] is True
    assert diff_pd["per_slot"]["L_UA"]["status"] == "REGRESSED"
    assert any("ARM_PUB_DROP" in r for r in diff_pd["per_slot"]["L_UA"]["reasons"])


# ---------------------------------------------------------------------------
# 11. PR-Review Hardening Regression Tests (Circular S^1, Cross-Reset Slope,
#     Matched t_lock, 6T Seed Mask, Coverage Collapse, Corpus-Only Gate,
#     Per-Slot Exclude Budget & Boolean long_pause_justified)
# ---------------------------------------------------------------------------


def test_circular_branch_cut_metrics_and_unwrapped_slope() -> None:
    """Circular S^1 metrics and OLS drift slope stay exact across +-180 deg branch cut."""
    # (a) Symmetric +-179 deg oscillation around +-180 deg: circular mean = +-180, std = 1.0 deg.
    n = 200
    t_s = np.linspace(0.0, 20.0, n, dtype=np.float64)
    dt_s = np.full(n, 0.1, dtype=np.float64)
    err_osc = np.where((np.arange(n) % 2) == 0, 179.0, -179.0)
    valid = np.ones(n, dtype=bool)
    m_osc = cce.compute_continuous_slot_metrics(t_s, dt_s, err_osc, valid, circular=True)
    assert abs(abs(m_osc["signed_mean_deg"]) - 180.0) < 1e-6
    assert m_osc["std_deg"] == pytest.approx(1.0, abs=1e-6)

    excs = cce.detect_sustained_excursions(t_s, err_osc, valid, threshold_deg=10.0, min_dur_s=2.0)
    assert len(excs) == 1
    assert abs(abs(excs[0]["signed_mean_deg"]) - 180.0) < 1e-6

    # (b) Linear +20 deg/min ramp crossing +170 -> +180 -> -170 -> -160 over 90 s (30 deg total).
    t_r = np.linspace(0.0, 90.0, 901, dtype=np.float64)
    dt_r = np.full(t_r.size, 0.1, dtype=np.float64)
    err_unwrapped = 170.0 + (20.0 / 60.0) * t_r
    err_wrapped = ((err_unwrapped + 180.0) % 360.0) - 180.0
    m_ramp = cce.compute_continuous_slot_metrics(
        t_r, dt_r, err_wrapped, np.ones(t_r.size, dtype=bool), rc=np.zeros(t_r.size, dtype=np.int32), circular=True
    )
    assert m_ramp["drift_slope_deg_per_min"] == pytest.approx(20.0, abs=0.05)
    assert m_ramp["max_seg_drift_slope_deg_per_min"] == pytest.approx(20.0, abs=0.05)

    # (c) diff_continuous_time_series wraps raw angles before |ec| - |eb|.
    t_d = np.linspace(0.0, 10.0, 101, dtype=np.float64)
    # 359 deg wraps to -1 deg (|e| = 1 deg), 185 deg wraps to -175 deg (|e| = 175 deg).
    ec_raw = np.full(t_d.size, 359.0, dtype=np.float64)
    eb_raw = np.full(t_d.size, 1.0, dtype=np.float64)
    wins = cce.diff_continuous_time_series(t_d, ec_raw, eb_raw, np.ones(t_d.size, dtype=bool), slot_idx=0)
    assert wins == []


def test_cross_reset_short_flat_segments_return_none_slope() -> None:
    """Short <45 s flat segments separated by rc resets must NOT fall back to cross-reset global slope."""
    fs = 10.0
    t_s = np.arange(0, 900, dtype=np.float64) / fs  # 90 s total across 3 x 30 s segments
    dt_s = np.full(t_s.size, 1.0 / fs, dtype=np.float64)
    rc = np.zeros(t_s.size, dtype=np.int32)
    err = np.zeros(t_s.size, dtype=np.float64)
    rc[300:600] = 1
    err[300:600] = 10.0
    rc[600:] = 2
    err[600:] = 20.0
    valid = np.ones(t_s.size, dtype=bool)

    m = cce.compute_continuous_slot_metrics(t_s, dt_s, err, valid, rc=rc, circular=True)
    # Global OLS across the step jumps would be ~16.9 dpm, but each segment is flat and <45 s.
    assert m["drift_slope_deg_per_min"] is not None
    assert abs(m["drift_slope_deg_per_min"]) > 10.0
    assert m["max_seg_drift_slope_deg_per_min"] is None

    # Without rc breaks, single 90 s segment still computes max_seg_drift_slope_deg_per_min.
    m_single = cce.compute_continuous_slot_metrics(
        t_s, dt_s, np.zeros_like(err), valid, rc=np.zeros_like(rc), circular=True
    )
    assert m_single["max_seg_drift_slope_deg_per_min"] == pytest.approx(0.0, abs=1e-6)


def test_post_reset_matched_t_lock_standalone_and_lost_lock() -> None:
    """Matched post-reset t_lock_s flags standalone +15 s slowdown and lost-lock (None) as REGRESSED."""
    def _mk_cc(mae: float, p95: float, pr_events: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "recording": "rec_synth_tlock.slimebin",
            "mode": "normal",
            "per_slot_yaw": {
                "HIP": {
                    "usable_s": 120.0,
                    "mae_deg": mae,
                    "p95_abs_deg": p95,
                    "dur_gt_10deg_s": 0.0,
                    "max_seg_drift_slope_deg_per_min": 0.1,
                }
            },
            "excursions_gt10": [],
            "post_reset_convergence": {"HIP": pr_events},
            "hand_closure_3d": {},
            "bg_pub_health": {"available": False},
        }

    base = _mk_cc(2.0, 4.0, [{"rc_new": 1, "reset_t_s": 50.0, "t_lock_s": 5.0, "dead_flat_plateau": False}])

    # (a) Standalone +15 s slowdown (5.0 -> 20.0 s) with unchanged MAE/p95 -> REGRESSED.
    cand_slow = _mk_cc(2.0, 4.0, [{"rc_new": 1, "reset_t_s": 50.2, "t_lock_s": 20.0, "dead_flat_plateau": False}])
    d_slow = cce.diff_continuous_curve_reports(cand_slow, base)
    assert d_slow["verdict"] == "REGRESSED"
    assert d_slow["has_regression"] is True
    assert d_slow["per_slot"]["HIP"]["status"] == "REGRESSED"
    assert any("post_reset_t_lock_s" in r for r in d_slow["per_slot"]["HIP"]["reasons"])

    # (b) Lost lock (5.0 -> None) on matched reset -> REGRESSED (post_reset_lock_lost).
    cand_lost = _mk_cc(2.0, 4.0, [{"rc_new": 1, "reset_t_s": 50.0, "t_lock_s": None, "dead_flat_plateau": False}])
    d_lost = cce.diff_continuous_curve_reports(cand_lost, base)
    assert d_lost["verdict"] == "REGRESSED"
    assert d_lost["has_regression"] is True
    assert any("post_reset_lock_lost" in r for r in d_lost["per_slot"]["HIP"]["reasons"])

    # (c) +8 s slowdown paired with improved p95 (-2.5 deg) -> TRADE_OFF.
    cand_trd = _mk_cc(1.8, 1.5, [{"rc_new": 1, "reset_t_s": 50.0, "t_lock_s": 13.0, "dead_flat_plateau": False}])
    d_trd = cce.diff_continuous_curve_reports(cand_trd, base)
    assert d_trd["verdict"] == "TRADE_OFF"
    assert d_trd["has_regression"] is False
    assert d_trd["per_slot"]["HIP"]["status"] == "TRADE_OFF"


def test_build_equalize_seed_layout_6_masks_slot_present() -> None:
    """build_equalize_seed_from_ref(..., layout=6) masks slots 1, 7, 8 even when ref has slot_present."""
    n = 20
    t_s = np.linspace(0.0, 2.0, n, dtype=np.float64)
    rot90 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    L_mount = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    L_mount[:, [1, 7, 8], :, :] = rot90
    raw_rot = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    adj_rot = raw_rot.copy()
    slot_present_orig = np.ones(9, dtype=bool)
    ref = {
        "t_s": t_s,
        "rc": np.zeros(n, dtype=np.int32),
        "slot_present": slot_present_orig,
        "yaw_drift_deg": np.zeros((n, 9), dtype=np.float64),
        "sigma_yaw_deg": np.full((n, 9), 1.5, dtype=np.float64),
        "u_hat": np.zeros((n, 9, 6), dtype=np.float64),
        "m_ref_deg": np.zeros((n, 9), dtype=np.float64),
        "psi_seg_rad": np.zeros((n, 9), dtype=np.float64),
        "L_mount_ref": L_mount,
        "imu_raw_rot": raw_rot,
        "imu_adj_rot": adj_rot,
        "imu_connected": np.ones((n, 9), dtype=bool),
        "stand_hmd_y": 1.60,
    }

    seed = cce.build_equalize_seed_from_ref(ref, t_start_s=0.0, layout=6)
    assert np.all(slot_present_orig), "ref['slot_present'] must not be mutated in place"
    assert seed["layout"] == 6
    assert seed["use_raw_mount_override"] is False
    # Verify non-identity active slot still triggers override while 6T masked slots stay identity.
    L_mount[:, 0, :, :] = rot90
    seed2 = cce.build_equalize_seed_from_ref(ref, t_start_s=0.0, layout=6)
    assert seed2["use_raw_mount_override"] is True
    q_right = seed2["raw_mount_right_xyzw"]
    for k_absent in (1, 7, 8):
        assert q_right[k_absent] == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-6)


def test_coverage_collapse_flags_regressed() -> None:
    """Dropping usable_s from >=30 s to 0.0 s flags REGRESSED (coverage_collapse)."""
    base = {
        "recording": "rec_cov.slimebin",
        "mode": "normal",
        "per_slot_yaw": {
            "CHEST": {
                "usable_s": 120.0,
                "mae_deg": 2.0,
                "p95_abs_deg": 4.0,
                "dur_gt_10deg_s": 0.0,
                "max_seg_drift_slope_deg_per_min": 0.2,
            }
        },
        "excursions_gt10": [],
        "post_reset_convergence": {"CHEST": []},
        "hand_closure_3d": {},
        "bg_pub_health": {"available": False},
    }
    cand = {
        "recording": "rec_cov.slimebin",
        "mode": "normal",
        "per_slot_yaw": {
            "CHEST": {
                "usable_s": 0.0,
                "mae_deg": None,
                "p95_abs_deg": None,
                "dur_gt_10deg_s": 0.0,
                "max_seg_drift_slope_deg_per_min": None,
            }
        },
        "excursions_gt10": [],
        "post_reset_convergence": {"CHEST": []},
        "hand_closure_3d": {},
        "bg_pub_health": {"available": False},
    }
    d = cce.diff_continuous_curve_reports(cand, base)
    assert d["verdict"] == "REGRESSED"
    assert d["has_regression"] is True
    assert d["per_slot"]["CHEST"]["status"] == "REGRESSED"
    assert any("coverage_collapse" in r for r in d["per_slot"]["CHEST"]["reasons"])


def test_gate_and_pr_check_corpus_only_regression_fails(tmp_path: Path) -> None:
    """gate_and_pr_check --diff-gate fails (rc=1) on corpus_kpis-only regression and nested eq0 regression."""
    base_doc = {
        "ref_algo_hash": "abc123",
        "corpus_kpis": {"kpi1_e_yaw_causal_p95_deg": {"value": 5.0}},
        "recordings": {},
    }
    cand_bad = {
        "ref_algo_hash": "abc123",
        "corpus_kpis": {"kpi1_e_yaw_causal_p95_deg": {"value": 15.0}},
        "recordings": {},
    }
    base_p = tmp_path / "base_corp.json"
    cand_p = tmp_path / "cand_corp.json"
    base_p.write_text(json.dumps(base_doc), encoding="ascii")
    cand_p.write_text(json.dumps(cand_bad), encoding="ascii")

    assert gpc.run_diff_gate(base_p, base_p, top_k=5) == 0
    assert gpc.run_diff_gate(cand_p, base_p, top_k=5) == 1

    # Nested eq0 regression inside a --mode both payload also fails (rc=1).
    both_base = {
        "ref_algo_hash": "abc123",
        "corpus_kpis": {"kpi1_e_yaw_causal_p95_deg": {"value": 5.0}},
        "recordings": {},
        "eq0": {
            "ref_algo_hash": "abc123",
            "corpus_kpis": {"kpi1_e_yaw_causal_p95_deg": {"value": 4.0}},
            "recordings": {},
        },
    }
    both_cand = {
        "ref_algo_hash": "abc123",
        "corpus_kpis": {"kpi1_e_yaw_causal_p95_deg": {"value": 5.0}},
        "recordings": {},
        "eq0": {
            "ref_algo_hash": "abc123",
            "corpus_kpis": {"kpi1_e_yaw_causal_p95_deg": {"value": 12.0}},
            "recordings": {},
        },
    }
    bb_p = tmp_path / "both_base.json"
    bc_p = tmp_path / "both_cand.json"
    bb_p.write_text(json.dumps(both_base), encoding="ascii")
    bc_p.write_text(json.dumps(both_cand), encoding="ascii")
    assert gpc.run_diff_gate(bc_p, bb_p, top_k=5) == 1


def test_timeline_labels_per_slot_budget_and_non_bool_long_pause() -> None:
    """timeline_labels rejects >10% per-slot/6T exclude_clean_curve and non-bool long_pause_justified."""
    base_doc: dict[str, Any] = {
        "schema_version": 2,
        "recording": "rec_test_budget.slimebin",
        "user": "user1",
        "topology": "6T",
        "duration_s": 100.0,
        "artifact_windows": [
            {
                "id": "six_t_excl",
                "kind": "rf_dropout",
                "policy": "exclude_clean_curve",
                "t0_s": 10.0,
                "t1_s": 25.0,
                "slots": [0, 2, 3, 4, 5, 6],
            }
        ],
        "ground_truth_windows": [],
        "segments": [],
    }
    assert tl_mod.compute_exclude_budget_frac(base_doc) == pytest.approx(0.15, abs=1e-6)
    errs_6t = tl_mod.validate_timeline_doc(base_doc, max_exclude_frac=0.10)
    assert any("exceeds max_exclude_frac" in e for e in errs_6t)

    # Single-slot 15% exclusion also trips >10% budget.
    single_slot_doc = dict(base_doc)
    single_slot_doc["artifact_windows"] = [
        {
            "id": "arm_excl",
            "kind": "controller_loss",
            "policy": "exclude_clean_curve",
            "t0_s": 0.0,
            "t1_s": 15.0,
            "slots": ["L_UA"],
        }
    ]
    assert tl_mod.compute_exclude_budget_frac(single_slot_doc) == pytest.approx(0.15, abs=1e-6)
    assert any("exceeds max_exclude_frac" in e for e in tl_mod.validate_timeline_doc(single_slot_doc, max_exclude_frac=0.10))

    # Non-boolean long_pause_justified="false" must fail validation AND not act as justified True.
    bad_bool_doc = {
        "schema_version": 2,
        "recording": "rec_test_bool.slimebin",
        "user": "nikki",
        "topology": "9T",
        "duration_s": 100.0,
        "long_pause_justified": "false",
        "artifact_windows": [
            {
                "id": "pause_1",
                "kind": "pause_tracking_gap",
                "policy": "exclude_clean_curve",
                "t0_s": 0.0,
                "t1_s": 25.0,
                "slots": "all",
            }
        ],
        "ground_truth_windows": [],
        "segments": [],
    }
    assert tl_mod.compute_exclude_budget_frac(bad_bool_doc) == pytest.approx(0.25, abs=1e-6)
    errs_bool = tl_mod.validate_timeline_doc(bad_bool_doc, max_exclude_frac=0.10)
    assert any("long_pause_justified must be a boolean" in e for e in errs_bool)
    assert any("exceeds max_exclude_frac" in e for e in errs_bool)


def test_run_ref_spike_gate_diff_baseline_eq0_unwraps_both_payload(tmp_path: Path) -> None:
    """Offline --candidate-json --diff-baseline-eq0 unwraps base['eq0'] even when base has top-level recordings."""
    rec_name = "rec_synth_both_eq0.slimebin"

    def _mk_cc(mae_deg: float) -> dict[str, Any]:
        return {
            "recording": rec_name,
            "mode": "equalize_0s",
            "per_slot_yaw": {
                "CHEST": {
                    "usable_s": 120.0,
                    "mae_deg": mae_deg,
                    "p95_abs_deg": mae_deg + 1.0,
                    "dur_gt_10deg_s": 0.0,
                    "max_seg_drift_slope_deg_per_min": 0.1,
                }
            },
            "excursions_gt10": [],
            "post_reset_convergence": {"CHEST": []},
            "hand_closure_3d": {},
            "bg_pub_health": {"available": False},
        }

    def _mk_mode_payload(kpi1_val: float, mae_deg: float) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "verdict": "CLEAN",
            "recordings": {
                rec_name: {
                    "recording": rec_name,
                    "kpis": {
                        "kpi1_e_yaw_causal_p95_deg": kpi1_val,
                        "kpi11_nan_count": 0.0,
                        "kpi11_max_live_stretch_mm": 0.0,
                        "kpi11_max_ref_stretch_mm": 0.0,
                    },
                    "continuous_curve": _mk_cc(mae_deg),
                }
            },
        }

    # --mode both payload: top-level 'recordings' holds normal (2.0 deg), nested 'eq0' holds eq0 (14.0 deg).
    both_base = _mk_mode_payload(kpi1_val=2.0, mae_deg=0.5)
    both_base["eq0"] = _mk_mode_payload(kpi1_val=14.0, mae_deg=6.0)

    # Candidate with identical eq0 (14.0 deg, MAE 6.0) but different normal (3.5 deg, MAE 1.0).
    both_cand = _mk_mode_payload(kpi1_val=3.5, mae_deg=1.0)
    both_cand["eq0"] = _mk_mode_payload(kpi1_val=14.0, mae_deg=6.0)

    both_base_p = tmp_path / "both_base.json"
    both_cand_p = tmp_path / "both_cand.json"
    diff_both_p = tmp_path / "diff_both_eq0.json"
    both_base_p.write_text(json.dumps(both_base), encoding="ascii")
    both_cand_p.write_text(json.dumps(both_cand), encoding="ascii")

    rc_both = rsg.main([
        "--candidate-json", str(both_cand_p),
        "--diff-baseline-eq0", str(both_base_p),
        "--diff-json-out", str(diff_both_p),
    ])
    assert rc_both == 0
    rep_both = json.loads(diff_both_p.read_text(encoding="utf-8"))
    assert rep_both["verdict"] == "UNCHANGED"
    assert rep_both["has_regression"] is False
    assert rep_both["counts"]["REGRESSED"] == 0
    assert rep_both["continuous_curve_diff"]["has_regression"] is False
    kpi1_row = next(r for r in rep_both["rows"] if r["key"] == "kpi1_e_yaw_causal_p95_deg")
    assert kpi1_row["baseline"] == pytest.approx(14.0, abs=1e-12)
    assert kpi1_row["candidate"] == pytest.approx(14.0, abs=1e-12)
    assert kpi1_row["delta"] == pytest.approx(0.0, abs=1e-12)

    # Standalone eq0 baseline (no nested 'eq0' key) remains supported.
    standalone_eq0_p = tmp_path / "standalone_eq0.json"
    diff_standalone_p = tmp_path / "diff_standalone_eq0.json"
    standalone_eq0_p.write_text(json.dumps(both_base["eq0"]), encoding="ascii")
    rc_standalone = rsg.main([
        "--candidate-json", str(both_cand_p),
        "--diff-baseline-eq0", str(standalone_eq0_p),
        "--diff-json-out", str(diff_standalone_p),
    ])
    assert rc_standalone == 0
    rep_standalone = json.loads(diff_standalone_p.read_text(encoding="utf-8"))
    assert rep_standalone["verdict"] == "UNCHANGED"
    assert rep_standalone["has_regression"] is False

    # Genuine eq0 regression inside a --mode both candidate still fails (rc == 1).
    both_reg = _mk_mode_payload(kpi1_val=2.0, mae_deg=0.5)
    both_reg["eq0"] = _mk_mode_payload(kpi1_val=28.0, mae_deg=12.0)
    both_reg_p = tmp_path / "both_reg.json"
    diff_reg_p = tmp_path / "diff_reg_eq0.json"
    both_reg_p.write_text(json.dumps(both_reg), encoding="ascii")
    rc_reg = rsg.main([
        "--candidate-json", str(both_reg_p),
        "--diff-baseline-eq0", str(both_base_p),
        "--diff-json-out", str(diff_reg_p),
    ])
    assert rc_reg == 1
    rep_reg = json.loads(diff_reg_p.read_text(encoding="utf-8"))
    assert rep_reg["verdict"] == "REGRESSED"
    assert rep_reg["has_regression"] is True


def test_equalize_seed_canonical_bone_offsets_parity(tmp_path: Path) -> None:
    """Invariant: build_equalize_seed_from_ref, plot_ref_seeded_divergence.extract_ref_seed, and
    shark_replay_viewer._load_or_extract_ref_seed emit bit-identical bone_offsets from both
    __meta_json__["bo"] and top-level ref["bo"] (filtering non-finite/bool entries), and
    gracefully omit bone_offsets when absent.
    Tier: Tier 1 (parallel-safe, isolated tmp_path, zero external captures).
    Budget: 1 thread, < 64 MB RAM, < 1.0 s.
    """
    import plot_ref_seeded_divergence as prsd
    import shark_replay_viewer as srv

    n = 200
    t_s = np.arange(n, dtype=np.float64) * 0.01
    rc = np.zeros(n, dtype=np.int32)
    yaw_drift = np.zeros((n, 9), dtype=np.float64)
    sigma_yaw = np.full((n, 9), 1.5, dtype=np.float64)
    u_hat = np.zeros((n, 9, 6), dtype=np.float64)
    u_ch_vec = np.tile(np.array([0.0, 0.42, -0.08], dtype=np.float64), (n, 1))
    m_ref_deg = np.zeros((n, 9), dtype=np.float64)
    psi_seg_rad = np.zeros((n, 9), dtype=np.float64)
    is_upright = np.ones(n, dtype=bool)
    native_pos = np.zeros((n, 3, 3), dtype=np.float32)
    native_pos[:, 0, 1] = 1.65
    seg_id = np.zeros(n, dtype=np.int32)

    raw_bo = {
        "shouldersWidth": 0.332,
        "upperArmLength": 0.278,
        "upperLegLength": 0.418,
        "badBool": True,
        "badNan": float("nan"),
        "badInf": float("inf"),
        "badStr": "0.5",
        "": 0.1,
    }
    expected_bo = {
        "shouldersWidth": 0.332,
        "upperArmLength": 0.278,
        "upperLegLength": 0.418,
    }

    # 1. Top-level ref["bo"] (selective-load shape used by run_ref_spike_gate.py)
    ref_top: dict[str, Any] = {
        "t_s": t_s,
        "rc": rc,
        "yaw_drift_deg": yaw_drift,
        "sigma_yaw_deg": sigma_yaw,
        "u_hat": u_hat,
        "u_ch_vec": u_ch_vec,
        "m_ref_deg": m_ref_deg,
        "psi_seg_rad": psi_seg_rad,
        "is_upright_obs": is_upright,
        "native_pos": native_pos,
        "seg_id": seg_id,
        "stand_hmd_y": 1.65,
        "mode_6t": False,
        "bo": raw_bo,
        "proportions_source": "canonical_user:nikki",
    }
    seed_top = cce.build_equalize_seed_from_ref(ref_top, f_start=0, duration_s=1.5)
    assert seed_top["bone_offsets"] == expected_bo
    assert seed_top["seed_proportions_source"] == "canonical_user:nikki"

    # 2. __meta_json__["bo"] (Viewer & plot_ref_seeded_divergence .ref.npz shape)
    meta_with_bo = {
        "stand_hmd_y": 1.65,
        "mode_6t": False,
        "segment_boundaries": [],
        "bo": {
            "shouldersWidth": 0.332,
            "upperArmLength": 0.278,
            "upperLegLength": 0.418,
            "badBool": False,
            "badStr": "oops",
        },
        "proportions_source": "canonical_user:nikki",
    }
    ref_npz_path = tmp_path / "canon_bo.ref.npz"
    np.savez(
        ref_npz_path,
        __meta_json__=np.array(json.dumps(meta_with_bo)),
        t_s=t_s,
        rc=rc,
        yaw_drift_deg=yaw_drift,
        sigma_yaw_deg=sigma_yaw,
        u_hat=u_hat,
        u_ch_vec=u_ch_vec,
        m_ref_deg=m_ref_deg,
        psi_seg_rad=psi_seg_rad,
        is_upright_obs=is_upright,
        native_pos=native_pos,
        seg_id=seg_id,
    )
    with np.load(ref_npz_path, allow_pickle=False) as zf:
        seed_cce = cce.build_equalize_seed_from_ref(zf, f_start=0, duration_s=1.5)
        seed_prsd = prsd.extract_ref_seed(zf, 0, 1.5)

    srv._clear_ref_seed_cache()
    try:
        seed_viewer = srv._load_or_extract_ref_seed(ref_npz_path, 0.0, 1.5)["seed"]
    finally:
        srv._clear_ref_seed_cache()

    assert seed_cce["bone_offsets"] == expected_bo
    assert seed_prsd["bone_offsets"] == expected_bo
    assert seed_viewer["bone_offsets"] == expected_bo
    assert seed_cce == seed_prsd == seed_viewer

    # 3. Absent bo -> bone_offsets gracefully omitted
    ref_no_bo = {k: v for k, v in ref_top.items() if k not in ("bo", "proportions_source")}
    seed_no_bo = cce.build_equalize_seed_from_ref(ref_no_bo, f_start=0, duration_s=1.5)
    assert "bone_offsets" not in seed_no_bo
    assert "seed_proportions_source" not in seed_no_bo


def test_valid_vs_scored_lying_denominators_and_posture_hand_closure() -> None:
    """Invariant: On 60 s lying (obs_yaw=0, is_lying=True) + 60 s upright (obs_yaw=1, is_lying=False),
    per_slot_yaw reports valid_s ~ 120 s, usable_s ~ 60 s, unobserved_valid_s ~ 60 s,
    lying_valid_s ~ 60 s, lying_scored_s == 0.0; hand_closure_3d["L_UA"]["by_posture"]
    separates lying vs non_lying cleanly with shared d_eff_cm; excursions_gt10 emits
    valid_dur_s <= dur_s.
    Tier: Tier 1 (parallel-safe, pure in-memory NumPy, zero external files).
    Budget: 1 thread, < 64 MB RAM, < 1.0 s.
    """
    ref, live, t_s, _ = _make_synthetic_ref_live(dur_s=120.0, fs=50.0, l_excess_m=0.0, r_excess_m=0.0)
    n = int(len(t_s))
    lying = t_s < 60.0
    ref["is_lying"] = lying.copy()
    ref["propped_lying_mask"] = np.zeros(n, dtype=bool)
    ref["obs_yaw"][lying, :] = 0.0
    ref["obs_yaw"][~lying, :] = 1.0

    # Different 3D hand closure excess in lying (+6.0 cm) vs non-lying (+1.0 cm) on L_UA.
    native_pos = ref["native_pos"]
    d_eff_m = 0.28
    live["tail_pos"][lying, 12, :] = native_pos[lying, 1, :] + np.array([0.0, d_eff_m + 0.06, 0.0])
    live["tail_pos"][~lying, 12, :] = native_pos[~lying, 1, :] + np.array([0.0, d_eff_m + 0.01, 0.0])

    # Inject a 12 s >10 deg excursion during upright half with a brief 0.2 s invalid gap inside.
    exc_m = (t_s >= 70.0) & (t_s <= 82.0)
    live["applied_yaw_deg"][exc_m, 2] = 15.0
    gap_m = (t_s >= 75.0) & (t_s < 75.2)
    ref["fresh"][gap_m, 2] = False

    rep = cce.evaluate_continuous_curves(ref, live, "rec_synth_lying_denom.slimebin", mode="normal")
    ch = rep["per_slot_yaw"]["CHEST"]
    assert ch["valid_s"] == pytest.approx(119.8, abs=0.2)
    assert ch["usable_s"] == pytest.approx(59.8, abs=0.2)
    assert ch["unobserved_valid_s"] == pytest.approx(60.0, abs=0.2)
    assert ch["lying_valid_s"] == pytest.approx(60.0, abs=0.2)
    assert ch["lying_scored_s"] == pytest.approx(0.0, abs=1e-6)

    hc_l = rep["hand_closure_3d"]["L_UA"]
    assert hc_l["d_eff_cm"] == pytest.approx(28.0, abs=0.05)
    bp = hc_l["by_posture"]
    assert bp["lying"]["usable_s"] == pytest.approx(60.0, abs=0.2)
    assert bp["non_lying"]["usable_s"] == pytest.approx(60.0, abs=0.2)
    assert bp["lying"]["excess_mae_cm"] == pytest.approx(6.0, abs=0.05)
    assert bp["non_lying"]["excess_mae_cm"] == pytest.approx(1.0, abs=0.05)

    ch_excs = [e for e in rep["excursions_gt10"] if e["slot"] == "CHEST"]
    assert len(ch_excs) == 1
    assert 0.0 < ch_excs[0]["valid_dur_s"] <= ch_excs[0]["dur_s"]
    assert ch_excs[0]["valid_dur_s"] < ch_excs[0]["dur_s"]


def test_lying_arm_pub_counts_isolated_from_upright_starvation() -> None:
    """Invariant: bg_pub_health surfaces lying_arm_pub_seq_count, lying_arm_pub_l, lying_arm_pub_r
    (defaulting to 0 on legacy status JSONs) while keeping ARM_STARVATION strictly gated on
    upright arm_pub_l / arm_pub_r.
    Tier: Tier 1 (parallel-safe, pure in-memory synthetic inputs).
    Budget: 1 thread, < 32 MB RAM, < 0.5 s.
    """
    active = np.ones(9, dtype=bool)
    per_slot = {
        "L_UA": {"usable_s": 120.0, "mae_deg": 8.0},
        "R_UA": {"usable_s": 120.0, "mae_deg": 8.0},
    }
    hand_closure = {
        "L_UA": {"usable_s": 90.0, "excess_mae_cm": 4.0},
        "R_UA": {"usable_s": 90.0, "excess_mae_cm": 4.0},
    }

    # Legacy status JSON without lying_arm_pub_* keys defaults cleanly to 0.
    legacy_status = {
        "bg_ref_publish_counts": {
            "solves_completed": 10,
            "pub_seq_count": 8,
            "body_pub": 8,
            "arm_pub_l": 4,
            "arm_pub_r": 3,
        }
    }
    h_leg = cce._evaluate_bg_pub_health(
        legacy_status, active_slot_mask=active, per_slot_yaw=per_slot, hand_closure=hand_closure,
    )
    assert h_leg["lying_arm_pub_seq_count"] == 0
    assert h_leg["lying_arm_pub_l"] == 0
    assert h_leg["lying_arm_pub_r"] == 0
    assert h_leg["arm_starvation_slots"] == []

    # Lying-arm publications > 0 must NOT silence upright ARM_STARVATION when arm_pub_l == 0.
    lying_only_status = {
        "bg_ref_publish_counts": {
            "solves_completed": 10,
            "pub_seq_count": 8,
            "body_pub": 8,
            "arm_pub_l": 0,
            "arm_pub_r": 5,
            "lying_arm_pub_seq_count": 6,
            "lying_arm_pub_l": 6,
            "lying_arm_pub_r": 2,
        }
    }
    h_ly = cce._evaluate_bg_pub_health(
        lying_only_status, active_slot_mask=active, per_slot_yaw=per_slot, hand_closure=hand_closure,
    )
    assert h_ly["lying_arm_pub_seq_count"] == 6
    assert h_ly["lying_arm_pub_l"] == 6
    assert h_ly["lying_arm_pub_r"] == 2
    assert h_ly["arm_starvation_slots"] == ["L_UA"]

    # Missing status_json defaults all lying_arm_pub_* keys to 0.
    h_none = cce._evaluate_bg_pub_health(
        None, active_slot_mask=active, per_slot_yaw=per_slot, hand_closure=hand_closure,
    )
    assert h_none["lying_arm_pub_seq_count"] == 0
    assert h_none["lying_arm_pub_l"] == 0
    assert h_none["lying_arm_pub_r"] == 0


def test_post_reset_entry_exit_and_counterfactual_hold_mae() -> None:
    """Invariant: compute_post_reset_convergence reports exact entry_signed_err_deg,
    exit_signed_err_deg, delta_err_from_entry_deg, valid_s, and hold_mae_60s_deg (verifying
    constant-applied-yaw trace has hold_mae_60s_deg == mae_60s_deg and over-correcting trace
    has hold_mae_60s_deg < mae_60s_deg).
    Tier: Tier 1 (parallel-safe, pure in-memory NumPy).
    Budget: 1 thread, < 32 MB RAM, < 0.5 s.
    """
    fs = 50.0
    n = int(100 * fs)
    t_s = np.arange(n, dtype=np.float64) / fs
    dt_s = cce._compute_dt(t_s)
    rc = np.zeros(n, dtype=np.int32)
    rc[t_s >= 10.0] = 1
    valid_base = np.ones(n, dtype=bool)
    scored = np.ones(n, dtype=bool)
    # Mark [10, 20) s unobserved (valid_base=True, scored=False) to verify valid_s > usable_s.
    scored[(t_s >= 10.0) & (t_s < 20.0)] = False

    # Case A: constant applied yaw (+5 deg), ref yaw drifts linearly from +1 -> +7 deg over [20, 70] s.
    ref_yaw_a = np.zeros(n, dtype=np.float64)
    m_post = t_s >= 10.0
    ref_yaw_a[m_post] = 1.0 + (t_s[m_post] - 20.0) * (6.0 / 50.0)
    app_a = np.full(n, 5.0, dtype=np.float64)
    err_a = cce._wrap_deg(app_a - ref_yaw_a)

    res_a = cce.compute_post_reset_convergence(
        t_s, dt_s, rc, err_a, app_a, scored, slot_idx=2, valid_base_mask=valid_base,
    )
    assert len(res_a) == 1
    ev_a = res_a[0]
    assert ev_a["valid_s"] == pytest.approx(ev_a["usable_s"] + 10.0, abs=0.1)
    assert ev_a["entry_signed_err_deg"] == pytest.approx(4.0, abs=0.05)
    assert ev_a["exit_signed_err_deg"] == pytest.approx(-2.0, abs=0.05)
    assert ev_a["delta_err_from_entry_deg"] == pytest.approx(-6.0, abs=0.05)
    assert ev_a["hold_mae_60s_deg"] == pytest.approx(ev_a["mae_60s_deg"], abs=1e-3)

    # Case B: ref yaw stays 0, live starts at 0 and over-corrects linearly to +20 deg over [20, 70] s.
    ref_yaw_b = np.zeros(n, dtype=np.float64)
    app_b = np.zeros(n, dtype=np.float64)
    m_ramp = (t_s >= 20.0) & (t_s <= 70.0)
    app_b[m_ramp] = (t_s[m_ramp] - 20.0) * (20.0 / 50.0)
    app_b[t_s > 70.0] = 20.0
    err_b = cce._wrap_deg(app_b - ref_yaw_b)

    res_b = cce.compute_post_reset_convergence(
        t_s, dt_s, rc, err_b, app_b, scored, slot_idx=2, valid_base_mask=valid_base,
    )
    assert len(res_b) == 1
    ev_b = res_b[0]
    assert ev_b["entry_signed_err_deg"] == pytest.approx(0.0, abs=0.05)
    assert ev_b["exit_signed_err_deg"] == pytest.approx(20.0, abs=0.05)
    assert ev_b["delta_err_from_entry_deg"] == pytest.approx(20.0, abs=0.05)
    assert ev_b["hold_mae_60s_deg"] == pytest.approx(0.0, abs=1e-3)
    assert ev_b["hold_mae_60s_deg"] < ev_b["mae_60s_deg"]


def test_eq0_seed_proportions_mismatch_fails_fast() -> None:
    """Invariant: diff_against_baseline and gate_and_pr_check._eval_single_gate_pair flag
    seed_proportions_mismatch=True / has_regression=True when diffing ref_canonical Eq0 against
    legacy meta_legacy or absent-key Eq0, while leaving matched pairs and Normal/synthetic
    payloads unaffected.
    Tier: Tier 1 (parallel-safe, pure in-memory dicts).
    Budget: 1 thread, < 32 MB RAM, < 0.5 s.
    """
    rec_name = "rec_synth_eq0_guard.slimebin"

    def _mk_payload(*, mode: str, seed_props: str | None) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema_version": 2,
            "mode": mode,
            "ref_algo_hash": "abc123def456",
            "recordings": {
                rec_name: {
                    "recording": rec_name,
                    "replay_mode": "eq0" if "eq0" in mode else "normal",
                    "kpis": {
                        "kpi1_e_yaw_causal_p95_deg": 5.0,
                        "kpi11_nan_count": 0.0,
                    },
                }
            },
        }
        if seed_props is not None:
            doc["eq0_seed_proportions"] = seed_props
        return doc

    base_legacy_absent = _mk_payload(mode="all_sessions_eq0", seed_props=None)
    base_legacy_explicit = _mk_payload(mode="all_sessions_eq0", seed_props="meta_legacy")
    cand_canonical = _mk_payload(mode="all_sessions_eq0", seed_props="ref_canonical")
    base_canonical = _mk_payload(mode="all_sessions_eq0", seed_props="ref_canonical")
    norm_a = _mk_payload(mode="all_sessions", seed_props=None)
    norm_b = _mk_payload(mode="all_sessions", seed_props=None)

    # 1. Mismatch: ref_canonical candidate vs legacy absent-key Eq0 baseline -> FAIL FAST
    d_mis1 = rsg.diff_against_baseline(base_legacy_absent, cand_canonical)
    assert d_mis1["seed_proportions_mismatch"] is True
    assert d_mis1["has_regression"] is True
    assert d_mis1["verdict"] == "REGRESSED"
    assert d_mis1["baseline_eq0_seed_proportions"] == "meta_legacy"
    assert d_mis1["candidate_eq0_seed_proportions"] == "ref_canonical"
    assert "ERROR: eq0_seed_proportions mismatch" in rsg.format_baseline_diff_table(d_mis1)
    assert gpc._eval_single_gate_pair(
        cand_canonical, base_legacy_absent, "eq0_mismatch_absent", 5,
        rsg.diff_against_baseline, rsg._infer_kpi_spec, rsg._metric_worsening, cce.diff_continuous_curve_reports,
    ) is True

    # 2. Mismatch: ref_canonical candidate vs explicit meta_legacy Eq0 baseline -> FAIL FAST
    d_mis2 = rsg.diff_against_baseline(base_legacy_explicit, cand_canonical)
    assert d_mis2["seed_proportions_mismatch"] is True
    assert d_mis2["has_regression"] is True
    assert gpc._eval_single_gate_pair(
        cand_canonical, base_legacy_explicit, "eq0_mismatch_explicit", 5,
        rsg.diff_against_baseline, rsg._infer_kpi_spec, rsg._metric_worsening, cce.diff_continuous_curve_reports,
    ) is True

    # 3. Matched: ref_canonical vs ref_canonical -> PASS
    d_ok = rsg.diff_against_baseline(base_canonical, cand_canonical)
    assert d_ok["seed_proportions_mismatch"] is False
    assert d_ok["has_regression"] is False
    assert d_ok["verdict"] == "UNCHANGED"
    assert gpc._eval_single_gate_pair(
        cand_canonical, base_canonical, "eq0_matched", 5,
        rsg.diff_against_baseline, rsg._infer_kpi_spec, rsg._metric_worsening, cce.diff_continuous_curve_reports,
    ) is False

    # 4. Both absent (legacy-vs-legacy / synthetic tests) & Normal payloads -> PASS
    d_leg = rsg.diff_against_baseline(base_legacy_absent, base_legacy_absent)
    assert d_leg["seed_proportions_mismatch"] is False
    assert d_leg["has_regression"] is False
    d_norm = rsg.diff_against_baseline(norm_a, norm_b)
    assert d_norm["seed_proportions_mismatch"] is False
    assert d_norm["has_regression"] is False




