"""Targeted Tier-1 regression tests for the offline reference pause-gap fix.

Invariant tested:
  1. `interpolate_stale_vec` uses shape-preserving `PchipInterpolator` so a long
     (500 s) `pause_tracking` gap between valid 160 Hz frames produces zero
     monotone overshoot (remains strictly bounded by endpoint HMD heights),
     preventing the `3.08 m` `CubicSpline` ballooning observed in `134932 rc=3`.
  2. `classify_posture` masks `ok_g = ~prep["bad_global"]` when computing
     `stand_hmd_y` (both primary upright percentile and fallback branch), so
     paused/stale/frozen frames can never poison `stand_hmd_y` or zero out
     `is_upright_obs` on real standing frames.
  3. `_stitch_stage2` masks `~bad_global` when updating session `sh_y` / `ref_sy`,
     so an all-paused segment cannot overwrite session `stand_hmd_y`.

Tier: Tier 1 (pure logic, parallel-safe, zero shared mutable state, < 1 s).
Headroom budget: 1 core, < 100 MB RAM.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import forensic_reconstruct as fr  # noqa: E402
import offline_pose_reconstructor as opr  # noqa: E402


class TestRefPauseGapFix(unittest.TestCase):
    def test_interpolate_stale_vec_zero_overshoot_across_500s_pause_gap(self) -> None:
        dt = 1.0 / 160.0
        n_pre = 640     # 4.0 s pre-pause
        n_gap = 80000   # 500.0 s pause_tracking gap
        n_post = 640    # 4.0 s post-unpause
        n = n_pre + n_gap + n_post
        t = np.arange(n, dtype=np.float64) * dt

        V = np.zeros((n, 3), dtype=np.float64)
        V[:, 1] = 1.62
        # Slight upward slope entering the 500 s pause gap (reproduces 134932 rc=3 trigger).
        V[n_pre - 5:n_pre, 1] = np.linspace(1.4235, 1.4245, 5)
        V[n_pre:n_pre + n_gap, 1] = 0.0  # stale/paused payload
        V[n_pre + n_gap:, 1] = 1.61

        valid = np.ones(n, dtype=bool)
        valid[n_pre:n_pre + n_gap] = False

        out = opr.interpolate_stale_vec(t, V, valid)
        self.assertTrue(np.all(np.isfinite(out)))
        # Exact preservation on valid frames
        np.testing.assert_allclose(out[valid], V[valid], atol=0.0, rtol=0.0)
        # Strict monotone bound across the 500 s gap (no CubicSpline ballooning > 1.62 m)
        gap_y = out[~valid, 1]
        self.assertGreaterEqual(float(np.min(gap_y)), 1.4245 - 1e-9)
        self.assertLessEqual(float(np.max(gap_y)), 1.61 + 1e-9)

    def test_classify_posture_ignores_bad_global_frames_in_stand_hmd_y(self) -> None:
        n_valid = 100
        n_paused = 400
        n = n_valid + n_paused

        r_zp4 = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        ph = np.zeros((n, 3), dtype=np.float64)
        ph[:n_valid, 1] = 1.62
        # Deliberately corrupted high HMD Y during paused frames (simulates bad gap)
        ph[n_valid:, 1] = 3.05

        bad_global = np.zeros(n, dtype=bool)
        bad_global[n_valid:] = True

        prep = {
            "r_zp4": r_zp4,
            "ph": ph,
            "n": n,
            "a_f": np.zeros((n, 9, 3), dtype=np.float64),
            "bad_global": bad_global,
        }
        pst = fr.classify_posture(prep)
        self.assertAlmostEqual(float(pst["stand_hmd_y"][0]), 1.62, places=6)
        self.assertTrue(np.all(pst["is_upright_obs"][:n_valid]))

    def test_classify_posture_fallback_uses_ok_global_when_fewer_than_20_upright(self) -> None:
        n_valid = 10
        n_paused = 200
        n = n_valid + n_paused

        # Seated/bent valid frames (upright_leg count < 20) + corrupted paused frames
        r_zp4 = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        r_zp4[:n_valid, 3, 1, 1] = 0.20  # bent thigh on valid frames
        r_zp4[:n_valid, 4, 1, 1] = 0.20
        ph = np.zeros((n, 3), dtype=np.float64)
        ph[:n_valid, 1] = 1.35
        ph[n_valid:, 1] = 2.95

        bad_global = np.zeros(n, dtype=bool)
        bad_global[n_valid:] = True

        prep = {
            "r_zp4": r_zp4,
            "ph": ph,
            "n": n,
            "a_f": np.zeros((n, 9, 3), dtype=np.float64),
            "bad_global": bad_global,
        }
        pst = fr.classify_posture(prep)
        self.assertAlmostEqual(float(pst["stand_hmd_y"][0]), 1.35, places=6)

    def test_classify_posture_all_paused_segment_does_not_crash(self) -> None:
        n = 50
        r_zp4 = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        ph = np.full((n, 3), 1.50, dtype=np.float64)
        prep = {
            "r_zp4": r_zp4,
            "ph": ph,
            "n": n,
            "a_f": np.zeros((n, 9, 3), dtype=np.float64),
            "bad_global": np.ones(n, dtype=bool),
        }
        pst = fr.classify_posture(prep)
        self.assertAlmostEqual(float(pst["stand_hmd_y"][0]), 1.50, places=6)

    def test_stitch_stage2_preserves_stand_hmd_y_across_all_paused_segment(self) -> None:
        n_seg = 100
        n = 2 * n_seg
        fs = 50.0
        t = np.arange(n, dtype=np.float64) / fs
        dt = np.full(n, 1.0 / fs, dtype=np.float64)
        rc = np.zeros(n, dtype=np.int32)
        rc[n_seg:] = 1
        rc_jump = np.zeros(n, dtype=bool)
        rc_jump[n_seg] = True

        ph = np.zeros((n, 3), dtype=np.float64)
        ph[:n_seg, 1] = 1.62
        ph[n_seg:, 1] = 2.95  # Corrupted HMD Y on all-paused segment 1
        bad_global = np.zeros(n, dtype=bool)
        bad_global[n_seg:] = True

        rh = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
        r_id = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        q_id = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 9, 4)).copy()
        a_zero = np.zeros((n, 9, 3), dtype=np.float64)
        nat_p = np.zeros((n, 3, 3), dtype=np.float32)
        nat_p[:, 0] = ph.astype(np.float32)
        nat_q = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 3, 4)).copy()
        nat_c = np.zeros((n, 3), dtype=bool)
        nat_c[:, 0] = True

        rc_segments = []
        for seg_i, (s0, s1) in enumerate(((0, n_seg), (n_seg, n))):
            rc_segments.append({
                "seg_idx": seg_i,
                "s0": s0,
                "s1": s1,
                "rc": seg_i,
                "reset_type": "start" if seg_i == 0 else "yaw",
                "t_mid": float(np.median(t[s0:s1])),
                "psi_native": np.zeros(9, dtype=np.float64),
                "L_native": np.broadcast_to(np.eye(3), (9, 3, 3)).copy(),
                "fit_err_deg": np.zeros(9, dtype=np.float64),
                "active_err_max": 0.0,
                "up_count": n_seg,
                "n_nontrivial_mount": 9,
                "bad_mount_slots": [],
                "is_explicit_mount": False,
                "is_native_prior": True,
                "L_mount": np.broadcast_to(np.eye(3), (9, 3, 3)).copy(),
                "psi": np.zeros(9, dtype=np.float64),
                "mount_conf": np.ones(9, dtype=bool),
                "mount_src": f"native_prior_rc{seg_i}",
            })

        sess = {
            "raw": {
                "n_frames": n,
                "t_s": t.copy(),
                "flags": np.zeros(n, dtype=np.uint32),
                "pause_tracking": bad_global.copy(),
                "native_pos": nat_p,
                "native_rot": nat_q,
                "native_connected": nat_c,
                "native_age_ms": np.zeros((n, 3), dtype=np.float32),
                "imu_raw_rot": q_id.copy(),
                "imu_adj_rot": q_id.copy(),
                "imu_lin_acc": a_zero.astype(np.float32),
                "imu_connected": np.ones((n, 9), dtype=bool),
                "imu_age_ms": np.zeros((n, 9), dtype=np.float32),
                "pre_pos": np.zeros((n, 12, 3), dtype=np.float32),
                "post_pos": np.zeros((n, 12, 3), dtype=np.float32),
                "pip_deltas": np.zeros((n, 4, 3), dtype=np.float32),
                "resets": [],
                "meta": {"boneOffsets": dict(opr.DEFAULT_FULL_OFFSETS), "finished": True},
            },
            "path": "synthetic_paused_seg.slimebin",
            "rec_id": "synthetic_paused_seg.slimebin",
            "n": n,
            "t": t,
            "t_abs": t.copy(),
            "dt": dt,
            "fs_hz": fs,
            "fs_scale": fs / 25.0,
            "rc": rc,
            "rc_jump": rc_jump,
            "gap_jump": np.zeros(n, dtype=bool),
            "bad_global": bad_global,
            "hmd_frozen": np.zeros(n, dtype=bool),
            "fresh_raw": np.ones((n, 9), dtype=bool),
            "slot_present": np.ones(9, dtype=bool),
            "mode_6t": False,
            "bo": dict(opr.DEFAULT_FULL_OFFSETS),
            "proportions_source": "meta",
            "ph": ph,
            "rh": rh,
            "r_raw": r_id.copy(),
            "r_adj": r_id.copy(),
            "R_meas_0": r_id.copy(),
            "a_w_0": a_zero.copy(),
            "L_mount": r_id.copy(),
            "psi": np.zeros((n, 9), dtype=np.float64),
            "mount_conf": np.ones((n, 9), dtype=bool),
            "global_stand_hmd_y": 1.62,
            "rc_segments": rc_segments,
            "accel_polarity_faults": {},
        }
        ref = opr.reconstruct_reference(sess, detect_strap_shifts=False, verbose=False, attachment_events=[])
        self.assertAlmostEqual(float(ref["stand_hmd_y"]), 1.62, places=4)
        self.assertTrue(bool(np.all(ref["is_upright_obs"][:n_seg])))


if __name__ == "__main__":
    unittest.main()
