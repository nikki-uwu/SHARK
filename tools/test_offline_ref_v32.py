"""Unit & synthetic regression test suite for Offline Reference v3.2 (`ref_v3_2`).

Covers all 4 bundled ref_v3_2 fixes using self-contained synthetic fixtures and optional curated captures:
  - Fix 1: Pathological lowerLegLength/upperLegLength rails preserving short-user proportions.
  - Fix 2: M <= 1 (<= 0.75 s) reset spans & < 30-frame strap-shift tail sanitization / SO(3) contiguity.
  - Fix 3A: Torso-IMU yaw-tracked batch mounting & Phase 36 two-evidence StandLock neck-glance immunity.
  - Fix 3B: Anatomical flexion-polarity sanity checks (thighs + torso) & 180-deg flip detection.
  - Fix 4: Stage 0 O_24 sensor-frame accel-polarity detection & iterative sparse peeling (zero contagion).
"""
from __future__ import annotations

import math
import sys
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from forensic_reconstruct import (  # noqa: E402
    O24_MAT_BY_NAME,
    O24_MATS,
    O24_NAMES,
    SHORT_NAMES,
    apply_accel_polarity_corrections,
    detect_accel_polarity_faults,
    geodesic_deg,
    q_to_mat,
    reconstruct_span,
    rot_y_mat,
    wrap_deg,
    wrap_rad,
)
import offline_pose_reconstructor as opr  # noqa: E402
from read_highrate_rec import load_slimebin  # noqa: E402


def _rot_x(rad: float | np.ndarray) -> np.ndarray:
    c = np.cos(rad)
    s = np.sin(rad)
    out = np.zeros(np.shape(c) + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0
    out[..., 1, 1] = c
    out[..., 1, 2] = -s
    out[..., 2, 1] = s
    out[..., 2, 2] = c
    return out


def _rot_z(rad: float | np.ndarray) -> np.ndarray:
    c = np.cos(rad)
    s = np.sin(rad)
    out = np.zeros(np.shape(c) + (3, 3), dtype=np.float64)
    out[..., 0, 0] = c
    out[..., 0, 1] = -s
    out[..., 1, 0] = s
    out[..., 1, 1] = c
    out[..., 2, 2] = 1.0
    return out


def _build_synthetic_session(
    n_frames: int = 240,
    fs: float = 100.0,
    rc_breaks: tuple[int, ...] = (120, 155),
) -> dict:
    """Build a minimal valid in-memory calibrated session for short-span & strap-split tests."""
    t = np.arange(n_frames, dtype=np.float64) / fs
    dt = np.full(n_frames, 1.0 / fs, dtype=np.float64)
    rc = np.zeros(n_frames, dtype=np.int32)
    for b in rc_breaks:
        rc[b:] += 1
    rc_jump = np.zeros(n_frames, dtype=bool)
    rc_jump[1:] = rc[1:] != rc[:-1]

    ph = np.zeros((n_frames, 3), dtype=np.float64)
    ph[:, 1] = 1.55
    rh = np.broadcast_to(np.eye(3, dtype=np.float64), (n_frames, 3, 3)).copy()
    r_id = np.broadcast_to(np.eye(3, dtype=np.float64), (n_frames, 9, 3, 3)).copy()
    a_zero = np.zeros((n_frames, 9, 3), dtype=np.float64)
    q_id = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n_frames, 9, 4)).copy()
    nat_q = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n_frames, 3, 4)).copy()
    nat_p = np.zeros((n_frames, 3, 3), dtype=np.float32)
    nat_p[:, 0, 1] = 1.55
    nat_c = np.zeros((n_frames, 3), dtype=bool)
    nat_c[:, 0] = True
    nat_age = np.zeros((n_frames, 3), dtype=np.float32)

    starts = [0] + list(rc_breaks)
    ends = list(rc_breaks) + [n_frames]
    rc_segments = []
    for seg_i, (s0, s1) in enumerate(zip(starts, ends)):
        rc_segments.append({
            "seg_idx": seg_i,
            "s0": int(s0),
            "s1": int(s1),
            "rc": int(rc[s0]),
            "reset_type": "start" if seg_i == 0 else "yaw",
            "t_mid": float(np.median(t[s0:s1])),
            "psi_native": np.zeros(9, dtype=np.float64),
            "L_native": np.broadcast_to(np.eye(3), (9, 3, 3)).copy(),
            "fit_err_deg": np.zeros(9, dtype=np.float64),
            "active_err_max": 0.0,
            "up_count": int(s1 - s0),
            "n_nontrivial_mount": 9,
            "bad_mount_slots": [],
            "is_explicit_mount": False,
            "is_native_prior": True,
            "L_mount": np.broadcast_to(np.eye(3), (9, 3, 3)).copy(),
            "psi": np.zeros(9, dtype=np.float64),
            "mount_conf": np.ones(9, dtype=bool),
            "mount_src": f"native_prior_rc{int(rc[s0])}",
        })

    raw = {
        "n_frames": n_frames,
        "t_s": t.copy(),
        "flags": np.zeros(n_frames, dtype=np.uint32),
        "pause_tracking": np.zeros(n_frames, dtype=bool),
        "native_pos": nat_p,
        "native_rot": nat_q,
        "native_connected": nat_c,
        "native_age_ms": nat_age,
        "imu_raw_rot": q_id.copy(),
        "imu_adj_rot": q_id.copy(),
        "imu_lin_acc": a_zero.astype(np.float32),
        "imu_connected": np.ones((n_frames, 9), dtype=bool),
        "imu_age_ms": np.zeros((n_frames, 9), dtype=np.float32),
        "pre_pos": np.zeros((n_frames, 12, 3), dtype=np.float32),
        "post_pos": np.zeros((n_frames, 12, 3), dtype=np.float32),
        "pip_deltas": np.zeros((n_frames, 4, 3), dtype=np.float32),
        "resets": [],
        "meta": {"boneOffsets": dict(opr.DEFAULT_FULL_OFFSETS), "finished": True},
    }
    return {
        "raw": raw,
        "path": "synthetic_test.slimebin",
        "rec_id": "synthetic_test.slimebin",
        "n": n_frames,
        "t": t,
        "t_abs": t.copy(),
        "dt": dt,
        "fs_hz": fs,
        "fs_scale": fs / 25.0,
        "rc": rc,
        "rc_jump": rc_jump,
        "gap_jump": np.zeros(n_frames, dtype=bool),
        "bad_global": np.zeros(n_frames, dtype=bool),
        "hmd_frozen": np.zeros(n_frames, dtype=bool),
        "fresh_raw": np.ones((n_frames, 9), dtype=bool),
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
        "psi": np.zeros((n_frames, 9), dtype=np.float64),
        "mount_conf": np.ones((n_frames, 9), dtype=bool),
        "global_stand_hmd_y": 1.55,
        "rc_segments": rc_segments,
        "accel_polarity_faults": {},
    }


class TestOfflineRefV32(unittest.TestCase):
    def test_version_and_meta_keys(self) -> None:
        self.assertEqual(opr.REF_ALGO_VERSION, "ref_v4_3")
        self.assertIn("attachment_diagnostics", opr._JSON_META_KEYS)
        self.assertIn("accel_polarity_faults", opr._JSON_META_KEYS)
        self.assertEqual(len(O24_MATS), 24)
        self.assertEqual(O24_NAMES[0], "I")
        for M in O24_MATS:
            self.assertAlmostEqual(float(np.linalg.det(M)), 1.0, places=9)
            np.testing.assert_allclose(M.T @ M, np.eye(3), atol=1e-9)

    def test_bug1_bone_offset_rails(self) -> None:
        ph = np.zeros((100, 3), dtype=np.float64)
        ph[:, 1] = 1.50

        # Short-stature user (lowerLegLength = 0.36..0.41 m) MUST stay "meta"
        for lleg, uleg, hw in ((0.3600, 0.3320, 0.212), (0.3713, 0.3296, 0.223), (0.4078, 0.3922, 0.223)):
            bo_in = dict(opr.DEFAULT_FULL_OFFSETS)
            bo_in["lowerLegLength"] = lleg
            bo_in["upperLegLength"] = uleg
            bo_in["hipsWidth"] = hw
            bo_out, src = opr._resolve_bone_offsets({"boneOffsets": bo_in, "finished": True}, ph)
            self.assertEqual(src, "meta")
            self.assertAlmostEqual(bo_out["lowerLegLength"], lleg, places=6)
            self.assertAlmostEqual(bo_out["upperLegLength"], uleg, places=6)

        # Pathological cases MUST still rail cleanly
        pathological_cases = [
            ({"lowerLegLength": 0.20}, True),
            ({"upperLegLength": 0.18}, True),
            ({"upperLegLength": 0.54}, True),
            ({"hipsWidth": 0.16}, True),
            ({"lowerLegLength": 0.50}, False),
        ]
        for overrides, fin in pathological_cases:
            bo_in = dict(opr.DEFAULT_FULL_OFFSETS)
            bo_in.update(overrides)
            _, src = opr._resolve_bone_offsets({"boneOffsets": bo_in, "finished": fin}, ph)
            self.assertEqual(src, "meta_railed_fallback_hmd", msg=f"Failed to rail {overrides}, fin={fin}")

    def test_bug2_short_m1_span_and_strap_tail_contiguity(self) -> None:
        # 1. Direct M == 1 (<= 0.75 s) and ultra-short (5-frame) reconstruct_span
        for n_sub in (5, 35, 70):
            sess = _build_synthetic_session(n_frames=n_sub, fs=100.0, rc_breaks=())
            prep = opr._build_prep_slice(sess, 0, n_sub)
            rec = reconstruct_span(prep, anchor_start=True, use_cal_debias=False)
            self.assertEqual(len(rec["t_g"]), 1)
            self.assertTrue(np.all(np.isfinite(rec["theta_smooth_deg"])))
            self.assertTrue(np.all(np.isfinite(rec["sigma_smooth_deg"])))
            self.assertTrue(np.all(np.isfinite(rec["Q_adapt"])))

        # 2. _sanitize_strap_splits drops < 30-frame head, tail, and interior slivers
        raw_splits = [
            {"frame_local": 10, "kind": "u_hat_shift", "score": 5.0},
            {"frame_local": 80, "kind": "u_hat_shift", "score": 6.0},
            {"frame_local": 95, "kind": "u_hat_shift", "score": 5.5},
            {"frame_local": 185, "kind": "u_hat_shift", "score": 5.2},
        ]
        kept = opr._sanitize_strap_splits(raw_splits, seg_len=200, min_span_frames=30)
        self.assertEqual([sp["frame_local"] for sp in kept], [80])

        # Only a tail sliver -> empty list (falls through to rc_only)
        only_tail = [{"frame_local": 190, "kind": "u_hat_shift", "score": 5.0}]
        self.assertEqual(opr._sanitize_strap_splits(only_tail, seg_len=200, min_span_frames=30), [])

        # 3. End-to-end reconstruct_reference with an M == 1 reset span (35 frames = 0.35 s)
        #    AND a mocked < 30-frame tail strap-shift split
        sess = _build_synthetic_session(n_frames=260, fs=100.0, rc_breaks=(120, 155))
        fake_splits_calls = []

        def _fake_detect(prep_rc, rec_rc, slot_present, mode_6t):
            n_rc = int(prep_rc["n"])
            fake_splits_calls.append(n_rc)
            if n_rc >= 100:
                return [
                    {"frame_local": 50, "kind": "u_hat_shift", "score": 6.0},
                    {"frame_local": n_rc - 12, "kind": "u_hat_shift", "score": 5.0},  # < 30 tail sliver!
                ]
            return []

        with mock.patch.object(opr, "_detect_strap_shift_splits", side_effect=_fake_detect):
            ref = opr.reconstruct_reference(sess, detect_strap_shifts=True, verbose=False)

        # V4.1 bypasses the legacy global 9-tracker Stage 1 strap-split guillotine
        self.assertEqual(len(fake_splits_calls), 0)
        R_al = ref["R_meas_aligned"]
        self.assertEqual(R_al.shape, (260, 9, 3, 3))
        self.assertTrue(np.all(np.isfinite(R_al)))
        frob = np.sqrt(np.sum(R_al * R_al, axis=(-2, -1)))
        self.assertGreater(float(np.min(frob)), 1.72)
        dets = np.linalg.det(R_al)
        self.assertGreater(float(np.min(dets)), 0.999)
        self.assertLess(float(ref["max_bone_stretch_mm"]), 1e-6)
        # Verify contiguous sub-span coverage of [0, 260)
        sbs = ref["segment_boundaries"]
        self.assertEqual(sbs[0]["s0"], 0)
        self.assertEqual(sbs[-1]["s1"], 260)
        for i in range(1, len(sbs)):
            self.assertEqual(sbs[i]["s0"], sbs[i - 1]["s1"])

    def test_bug3a_batch_mount_neck_glance_and_floor_invariance(self) -> None:
        fs = 50.0
        dur = 14.0
        n = int(dur * fs)
        t = np.arange(n, dtype=np.float64) / fs

        # True mounting offsets per sensor (non-trivial yaw + pitch)
        true_yaw_world = math.radians(25.0)
        true_mount_yaws_deg = [35.0, -20.0, 50.0, -70.0, 80.0, 110.0, -130.0, 0.0, 0.0]
        L_true = np.array([rot_y_mat(math.radians(a)) for a in true_mount_yaws_deg], dtype=np.float64)
        psi_true = np.array([wrap_rad(true_yaw_world - math.radians(a)) for a in true_mount_yaws_deg], dtype=np.float64)

        # Squat profile during t in [3.5, 6.5] s while body faces true_yaw_world
        sq = np.where((t >= 3.5) & (t <= 6.5), np.sin(math.pi * (t - 3.5) / 3.0) ** 2, 0.0)

        # HMD glances +40 deg sideways during squat AND +35 deg stationary UI glance during [7.5, 11.5] s
        # while torso NEVER turns!
        hmd_glance = np.zeros(n, dtype=np.float64)
        m_sq_gl = (t >= 3.0) & (t <= 6.8)
        hmd_glance[m_sq_gl] = math.radians(40.0) * np.sin(math.pi * (t[m_sq_gl] - 3.0) / 3.8)
        m_ui = (t >= 7.5) & (t <= 11.5)
        hmd_glance[m_ui] = math.radians(35.0)
        hmd_yaw = true_yaw_world + hmd_glance

        # Build ground-truth body rotations R_true(t, k) -> R_raw = Ry(-psi_true) @ R_true @ L_true^T
        r_hmd = rot_y_mat(hmd_yaw)
        r_raw = np.zeros((n, 9, 3, 3), dtype=np.float64)
        for k in range(9):
            if k in (0, 1, 2):
                # Torso bends forward (-X rotation tilts +Y toward -Z)
                pitch_k = -math.radians(35.0) * sq
            elif k in (3, 4):
                # Thigh knee moves forward (+X rotation tilts +Y toward +Z)
                pitch_k = +math.radians(55.0) * sq
            elif k in (5, 6):
                # Shin tilts forward (-X rotation tilts +Y toward -Z)
                pitch_k = -math.radians(28.0) * sq
            else:
                pitch_k = np.zeros(n, dtype=np.float64)
            R_body_k = rot_y_mat(true_yaw_world) @ _rot_x(pitch_k)
            r_raw[:, k] = np.einsum("ij,tjk,kl->til", rot_y_mat(-psi_true[k]), R_body_k, L_true[k].T)

        conn = np.zeros((n, 9), dtype=bool)
        conn[:, :7] = True

        # Test across nominal floor (0.0 m) AND shifted Guardian floor (+0.60 m, -0.15 m)
        for floor_shift in (0.0, -0.15, +0.60):
            ph = np.zeros((n, 3), dtype=np.float64)
            ph[:, 1] = 1.50 + floor_shift - 0.35 * sq
            mnt = opr.solve_batch_mount_offline(
                t, ph, r_hmd, r_raw, conn, expected_body_h=1.50
            )
            wy_err = abs(float(wrap_deg(math.degrees(mnt["world_yaw_stand_rad"] - true_yaw_world))))
            self.assertLess(wy_err, 1.0, msg=f"world_yaw_stand_rad corrupted by neck glance (shift={floor_shift}): err={wy_err:.2f} deg")
            for k in range(7):
                self.assertTrue(bool(mnt["conf"][k]), msg=f"Slot {SHORT_NAMES[k]} not confident (shift={floor_shift})")
                # Check reconstructed pose matches R_body_k at standing and deep squat
                R_rec = np.einsum("ij,tjk,kl->til", rot_y_mat(mnt["psi"][k]), r_raw[:, k], mnt["L_mount"][k])
                pitch_k = (-math.radians(35.0) if k < 3 else (+math.radians(55.0) if k < 5 else -math.radians(28.0))) * sq
                R_gt = rot_y_mat(true_yaw_world) @ _rot_x(pitch_k)
                err_max = float(np.max(geodesic_deg(R_rec, R_gt)))
                self.assertLess(err_max, 1.0, msg=f"Slot {SHORT_NAMES[k]} pose err={err_max:.2f} deg (shift={floor_shift})")

    def test_bug3b_flexion_polarity_sanity(self) -> None:
        n = 120
        slot_present = np.ones(9, dtype=bool)
        cn_s = np.ones((n, 9), dtype=bool)
        ph_s = np.zeros((n, 3), dtype=np.float64)
        ph_s[:, 1] = 1.60
        rh_s = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
        ra_s = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()

        # Healthy squat on frames 20..80 (thighs tilt +X so +Y leans toward +Z -> v_own_z > 0)
        # + forward bend on frames 20..80 (torso tilts -X so +Y leans toward -Z -> v_own_z < 0)
        ph_s[20:80, 1] = 1.35
        for k in (3, 4):
            ra_s[20:80, k] = _rot_x(math.radians(45.0))
        for k in (0, 1, 2):
            ra_s[20:80, k] = _rot_x(-math.radians(40.0))

        self.assertEqual(opr._check_segment_flexion_polarity(ra_s, cn_s, ph_s, rh_s, slot_present, 1.60), [])

        # Flip L_TH and R_TH 180 deg in mounting (keeps standing yaw forward, reverses flexion to -X)
        ra_flip_th = ra_s.copy()
        for k in (3, 4):
            ra_flip_th[20:80, k] = _rot_x(-math.radians(45.0))
        self.assertEqual(opr._check_segment_flexion_polarity(ra_flip_th, cn_s, ph_s, rh_s, slot_present, 1.60), [3, 4])

        # Flip HIP and WAIST 180 deg in mounting on standing forward bend (thighs upright > 0.50)
        ra_flip_tor = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        ra_flip_tor[20:80, 0] = _rot_x(+math.radians(40.0))
        ra_flip_tor[20:80, 1] = _rot_x(+math.radians(40.0))
        ra_flip_tor[20:80, 2] = _rot_x(-math.radians(40.0))
        self.assertEqual(opr._check_segment_flexion_polarity(ra_flip_tor, cn_s, ph_s, rh_s, slot_present, 1.60), [0, 1])

        # Turn HMD 180 deg away from torso -> dot(hmd_fwd, bone_fwd) < 0 -> MUST NOT false-flag torso
        rh_away = np.broadcast_to(rot_y_mat(math.pi), (n, 3, 3)).copy()
        self.assertEqual(opr._check_segment_flexion_polarity(ra_flip_tor, cn_s, ph_s, rh_away, slot_present, 1.60), [])

    def test_bug3b_flipfix_preserves_healthy_slots(self) -> None:
        from scipy.spatial.transform import Rotation

        n = 160
        fs = 100.0
        t_s = np.arange(n, dtype=np.float64) / fs
        active_slots = [0, 2, 3, 4, 5, 6]
        conn = np.zeros((n, 9), dtype=np.uint8)
        for k in active_slots:
            conn[:, k] = 1
        age_ms = np.zeros((n, 9), dtype=np.float32)

        ph = np.zeros((n, 3), dtype=np.float64)
        ph[:, 1] = 1.60
        ph[60:120, 1] = 1.30
        rh = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()

        # Ground-truth body rotations during upright stand + gentle sway + squat;
        # gentle pitch/roll excitation makes (psi, L_native) uniquely identifiable on all 6 slots,
        # while thighs are intentionally 180-deg inverted in r_adj during squat frames 60..120.
        R_adj_true = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        sway_x = np.radians(12.0) * np.sin(2.0 * math.pi * 0.7 * t_s)
        sway_z = np.radians(10.0) * np.cos(2.0 * math.pi * 0.5 * t_s)
        R_sway = _rot_x(sway_x) @ _rot_z(sway_z)
        for k in (0, 2, 5, 6):
            R_adj_true[60:140, k] = R_sway[60:140]
        R_adj_true[60:120, 3] = _rot_x(-math.radians(45.0))  # inverted L_TH
        R_adj_true[60:120, 4] = _rot_x(-math.radians(45.0))  # inverted R_TH

        # Distinct non-trivial native mounting L_native and psi_native per active slot
        L_nat_true = np.broadcast_to(np.eye(3, dtype=np.float64), (9, 3, 3)).copy()
        psi_nat_true = np.zeros(9, dtype=np.float64)
        R_raw = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        for idx_k, k in enumerate(active_slots):
            psi_k = math.radians(-80.0 + 33.0 * idx_k)
            L_k = _rot_x(math.radians(30.0)) @ rot_y_mat(math.radians(25.0 + 20.0 * idx_k))
            psi_nat_true[k] = psi_k
            L_nat_true[k] = L_k
            # R_adj = rot_y(psi_k) @ R_raw @ L_k  =>  R_raw = rot_y(-psi_k) @ R_adj @ L_k.T
            R_raw[:, k] = np.einsum("ij,njm,ml->nil", rot_y_mat(-psi_k), R_adj_true[:, k], L_k.T)

        q_raw = np.zeros((n, 9, 4), dtype=np.float32)
        q_adj = np.zeros((n, 9, 4), dtype=np.float32)
        for k in range(9):
            q_raw[:, k] = Rotation.from_matrix(R_raw[:, k]).as_quat().astype(np.float32)
            q_adj[:, k] = Rotation.from_matrix(R_adj_true[:, k]).as_quat().astype(np.float32)
        nat_pos = np.zeros((n, 3, 3), dtype=np.float32)
        nat_pos[:, 0] = ph.astype(np.float32)
        nat_rot = np.zeros((n, 3, 4), dtype=np.float32)
        nat_rot[:, :, 3] = 1.0
        nat_rot[:, 0] = Rotation.from_matrix(rh).as_quat().astype(np.float32)
        nat_conn = np.zeros((n, 3), dtype=np.uint8)
        nat_conn[:, 0] = 1

        fake_bin = {
            "n_frames": n,
            "t_s": t_s,
            "reset_counter": np.zeros(n, dtype=np.int32),
            "imu_connected": conn,
            "imu_age_ms": age_ms,
            "native_pos": nat_pos,
            "native_rot": nat_rot,
            "native_connected": nat_conn,
            "native_age_ms": np.zeros((n, 3), dtype=np.float32),
            "pause_tracking": np.zeros(n, dtype=np.uint8),
            "imu_raw_rot": q_raw,
            "imu_adj_rot": q_adj,
            "imu_lin_acc": np.zeros((n, 9, 3), dtype=np.float32),
            "meta": {"boneOffsets": dict(opr.DEFAULT_FULL_OFFSETS), "finished": True},
            "resets": [],
        }

        # Mock batch_mount: corrupts healthy L_SH/R_SH by +-90 deg with conf=True,
        # solves flagged L_TH cleanly (conf=True), and leaves flagged R_TH unconfident (conf=False).
        L_bm = L_nat_true.copy()
        psi_bm = psi_nat_true.copy()
        L_bm[5] = L_nat_true[5] @ rot_y_mat(-math.pi / 2.0)
        psi_bm[5] = float(wrap_rad(psi_nat_true[5] + math.pi / 2.0))
        L_bm[6] = L_nat_true[6] @ rot_y_mat(+math.pi / 2.0)
        psi_bm[6] = float(wrap_rad(psi_nat_true[6] - math.pi / 2.0))
        L_bm[3] = L_nat_true[3] @ rot_y_mat(math.pi)
        psi_bm[3] = float(wrap_rad(psi_nat_true[3] + math.pi))
        conf_bm = np.zeros(9, dtype=bool)
        for k in (0, 2, 3, 5, 6):
            conf_bm[k] = True
        fake_mnt = {
            "psi": psi_bm,
            "L_mount": L_bm,
            "conf": conf_bm,
            "peaks": np.full(9, 40.0),
            "plans": np.full(9, 10.0),
            "hy_stand_rad": 0.0,
            "world_yaw_stand_rad": 0.0,
        }

        with (
            mock.patch.object(opr, "load_slimebin", return_value=fake_bin),
            mock.patch.object(opr, "detect_accel_polarity_faults", return_value={}),
            mock.patch.object(opr, "solve_batch_mount_offline", return_value=fake_mnt),
        ):
            sess = opr.load_calibrated_session("synthetic_flipfix.slimebin")

        sm = sess["rc_segments"][0]
        self.assertEqual(sm["bad_mount_slots"], [3, 4])
        self.assertTrue(sm["mount_src"].startswith("batch_mount_flipfix(6/6)"))
        # Unflagged healthy slots MUST keep native mounting (not +-90 deg dance corruption)
        for k in (0, 2, 5, 6):
            self.assertLess(float(geodesic_deg(sm["L_mount"][k][None], L_nat_true[k][None])[0]), 0.1)
            self.assertLess(abs(float(wrap_deg(math.degrees(sm["psi"][k] - psi_nat_true[k])))), 0.1)
        # Flagged thighs MUST both be flipped 180 deg (L_TH via mnt, R_TH via rot_y(pi) fallback)
        for k in (3, 4):
            L_exp = L_nat_true[k] @ rot_y_mat(math.pi)
            psi_exp = float(wrap_rad(psi_nat_true[k] + math.pi))
            self.assertLess(float(geodesic_deg(sm["L_mount"][k][None], L_exp[None])[0]), 0.1)
            self.assertLess(abs(float(wrap_deg(math.degrees(sm["psi"][k] - psi_exp)))), 0.1)
        # Resulting R_meas_0 must pass anatomical flexion polarity cleanly
        self.assertEqual(
            opr._check_segment_flexion_polarity(
                sess["R_meas_0"], conn.astype(bool), sess["ph"], sess["rh"], sess["slot_present"], 1.60
            ),
            [],
        )

    def test_bug4_stage0_o24_synthetic_and_real_injection(self) -> None:
        # Part A: Pure synthetic rigid-body excitation (always runs, zero external file dependency)
        fs = 100.0
        n = 3000  # 30 s
        t = np.arange(n, dtype=np.float64) / fs
        # Rich 3D harmonic translation + gentle pitch/roll/yaw body motion
        px = 0.22 * np.sin(2.0 * math.pi * 0.75 * t) + 0.08 * np.cos(2.0 * math.pi * 1.3 * t)
        py = 1.55 + 0.14 * np.sin(2.0 * math.pi * 1.1 * t)
        pz = 0.20 * np.cos(2.0 * math.pi * 0.85 * t) + 0.07 * np.sin(2.0 * math.pi * 1.45 * t)
        ph = np.stack([px, py, pz], axis=-1)
        ax = -(2.0 * math.pi * 0.75) ** 2 * 0.22 * np.sin(2.0 * math.pi * 0.75 * t) - (2.0 * math.pi * 1.3) ** 2 * 0.08 * np.cos(2.0 * math.pi * 1.3 * t)
        ay = -(2.0 * math.pi * 1.1) ** 2 * 0.14 * np.sin(2.0 * math.pi * 1.1 * t)
        az = -(2.0 * math.pi * 0.85) ** 2 * 0.20 * np.cos(2.0 * math.pi * 0.85 * t) - (2.0 * math.pi * 1.45) ** 2 * 0.07 * np.sin(2.0 * math.pi * 1.45 * t)
        a_world = np.stack([ax, ay, az], axis=-1)

        rh = rot_y_mat(0.25 * np.sin(2.0 * math.pi * 0.2 * t))
        # Give each of 6 active trackers a distinct static mounting yaw + slow pitch/roll oscillation
        active_slots = [0, 2, 3, 4, 5, 6]
        slot_present = np.zeros(9, dtype=bool)
        slot_present[active_slots] = True
        r_raw = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        a_raw_clean = np.zeros((n, 9, 3), dtype=np.float64)
        for idx_k, k in enumerate(active_slots):
            psi_k = math.radians(-120.0 + 47.0 * idx_k)
            pitch_k = 0.35 * np.sin(2.0 * math.pi * (0.3 + 0.05 * idx_k) * t)
            roll_k = 0.25 * np.cos(2.0 * math.pi * (0.25 + 0.04 * idx_k) * t)
            # Mount PCB vertically (chip +Z outward, chip +Y up -> R_z(180) flips vertical & X!)
            r_raw[:, k] = np.einsum("ij,tjk,tkl->til", rot_y_mat(-psi_k), _rot_x(pitch_k), _rot_z(roll_k))
            a_raw_clean[:, k] = np.einsum("ij,tj->ti", rot_y_mat(-psi_k), a_world)

        rc = np.zeros(n, dtype=np.int32)
        fresh = np.broadcast_to(slot_present, (n, 9)).copy()
        bad_g = np.zeros(n, dtype=bool)
        bo = {"headShift": 0.0, "neckLength": 0.0}

        # Clean synthetic clip -> empty faults {}
        flt_clean = detect_accel_polarity_faults(t, ph, rh, r_raw, a_raw_clean, rc, fresh, bad_g, slot_present, bo=bo)
        self.assertEqual(flt_clean, {})

        # Inject Rz180 on HIP only -> detect ONLY HIP: Rz180, zero neighbor contagion, exact inverse recovery
        a_inj_hip = apply_accel_polarity_corrections(a_raw_clean, r_raw, {"HIP": {"slot": 0, "op": "Rz180"}})
        flt_hip = detect_accel_polarity_faults(t, ph, rh, r_raw, a_inj_hip, rc, fresh, bad_g, slot_present, bo=bo)
        self.assertEqual(list(flt_hip.keys()), ["HIP"])
        self.assertEqual(flt_hip["HIP"]["op"], "Rz180")
        a_rec = apply_accel_polarity_corrections(a_inj_hip, r_raw, flt_hip)
        np.testing.assert_allclose(a_rec, a_raw_clean, atol=1e-12)

        # Part B: Real healthy curated capture injection (034031) if present on disk
        clip_path = PROJ_ROOT / "sessions_highrate" / "rec_2026-11-26_034031.slimebin"
        if clip_path.is_file():
            d = load_slimebin(clip_path)
            t_r = d["t_s"].astype(np.float64) - float(d["t_s"][0])
            rc_r = d["reset_counter"].astype(np.int32)
            cn_r = d["imu_connected"].astype(bool)
            age_r = d["imu_age_ms"].astype(np.float64)
            fr_r = cn_r & (age_r >= -0.5) & (age_r <= 50.0)
            sp_r = np.sum(cn_r, axis=0) > 0
            ph_r = d["native_pos"][:, 0].astype(np.float64)
            rh_r = q_to_mat(d["native_rot"][:, 0])
            rr_r = q_to_mat(d["imu_raw_rot"])
            ar_r = d["imu_lin_acc"].astype(np.float64)
            pause_r = d["pause_tracking"].astype(bool)
            nc0 = d["native_connected"][:, 0].astype(bool)
            na0 = d["native_age_ms"][:, 0].astype(np.float64)
            bg_r = pause_r | (~nc0) | (na0 < -0.5) | (na0 > 50.0)
            bo_r = dict(opr.DEFAULT_FULL_OFFSETS)

            # 1. Clean 034031 -> {} (all I)
            self.assertEqual(
                detect_accel_polarity_faults(t_r, ph_r, rh_r, rr_r, ar_r, rc_r, fr_r, bg_r, sp_r, bo=bo_r),
                {},
            )
            # 2. Inject HIP Rz180 on 034031 -> ONLY HIP (WAIST stays I!)
            ar_hip = apply_accel_polarity_corrections(ar_r, rr_r, {"HIP": {"slot": 0, "op": "Rz180"}})
            f_hip = detect_accel_polarity_faults(t_r, ph_r, rh_r, rr_r, ar_hip, rc_r, fr_r, bg_r, sp_r, bo=bo_r)
            self.assertEqual(list(f_hip.keys()), ["HIP"])
            self.assertEqual(f_hip["HIP"]["op"], "Rz180")

            # 3. Inject CHEST Rz180 on 034031 -> ONLY CHEST (WAIST stays I!)
            ar_ch = apply_accel_polarity_corrections(ar_r, rr_r, {"CHEST": {"slot": 2, "op": "Rz180"}})
            f_ch = detect_accel_polarity_faults(t_r, ph_r, rh_r, rr_r, ar_ch, rc_r, fr_r, bg_r, sp_r, bo=bo_r)
            self.assertEqual(list(f_ch.keys()), ["CHEST"])
            self.assertEqual(f_ch["CHEST"]["op"], "Rz180")

    def test_bug3a_batch_mount_duplicate_timestamps_ns_lt_3(self) -> None:
        n = 40
        ph = np.zeros((n, 3), dtype=np.float64)
        ph[:, 1] = 1.55
        r_hmd = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
        r_raw = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        conn = np.ones((n, 9), dtype=bool)

        # >= 50% duplicate timestamps -> median(diff(t)) == 0 -> step == 200 >= n -> ns == 1 < 3
        t_dup = np.zeros(n, dtype=np.float64)
        t_dup[25:] = np.arange(1, n - 24, dtype=np.float64) * 0.01
        # Also test ultra-high rate yielding ns == 2 < 3 (step == 20)
        t_hi = np.arange(n, dtype=np.float64) * 1e-3

        for t_case in (t_dup, t_hi):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                res = opr.solve_batch_mount_offline(t_case, ph, r_hmd, r_raw, conn, expected_body_h=1.55)
            self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])
            np.testing.assert_allclose(res["psi"], np.zeros(9), atol=1e-12)
            np.testing.assert_allclose(res["L_mount"], np.broadcast_to(np.eye(3), (9, 3, 3)), atol=1e-12)
            self.assertFalse(bool(np.any(res["conf"])))
            np.testing.assert_allclose(res["peaks"], np.zeros(9), atol=1e-12)
            np.testing.assert_allclose(res["plans"], np.zeros(9), atol=1e-12)
            self.assertEqual(res["hy_stand_rad"], 0.0)
            self.assertEqual(res["world_yaw_stand_rad"], 0.0)

    def test_bug4_o24_nan_stale_frame_resilience(self) -> None:
        fs = 100.0
        n = 3000  # 30 s
        t = np.arange(n, dtype=np.float64) / fs
        px = 0.22 * np.sin(2.0 * math.pi * 0.75 * t) + 0.08 * np.cos(2.0 * math.pi * 1.3 * t)
        py = 1.55 + 0.14 * np.sin(2.0 * math.pi * 1.1 * t)
        pz = 0.20 * np.cos(2.0 * math.pi * 0.85 * t) + 0.07 * np.sin(2.0 * math.pi * 1.45 * t)
        ph_clean = np.stack([px, py, pz], axis=-1)
        ax = -(2.0 * math.pi * 0.75) ** 2 * 0.22 * np.sin(2.0 * math.pi * 0.75 * t) - (2.0 * math.pi * 1.3) ** 2 * 0.08 * np.cos(2.0 * math.pi * 1.3 * t)
        ay = -(2.0 * math.pi * 1.1) ** 2 * 0.14 * np.sin(2.0 * math.pi * 1.1 * t)
        az = -(2.0 * math.pi * 0.85) ** 2 * 0.20 * np.cos(2.0 * math.pi * 0.85 * t) - (2.0 * math.pi * 1.45) ** 2 * 0.07 * np.sin(2.0 * math.pi * 1.45 * t)
        a_world = np.stack([ax, ay, az], axis=-1)

        rh_clean = rot_y_mat(0.25 * np.sin(2.0 * math.pi * 0.2 * t))
        active_slots = [0, 2, 3, 4, 5, 6]
        slot_present = np.zeros(9, dtype=bool)
        slot_present[active_slots] = True
        r_raw_clean = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        a_raw_clean = np.zeros((n, 9, 3), dtype=np.float64)
        for idx_k, k in enumerate(active_slots):
            psi_k = math.radians(-120.0 + 47.0 * idx_k)
            pitch_k = 0.35 * np.sin(2.0 * math.pi * (0.3 + 0.05 * idx_k) * t)
            roll_k = 0.25 * np.cos(2.0 * math.pi * (0.25 + 0.04 * idx_k) * t)
            r_raw_clean[:, k] = np.einsum("ij,tjk,tkl->til", rot_y_mat(-psi_k), _rot_x(pitch_k), _rot_z(roll_k))
            a_raw_clean[:, k] = np.einsum("ij,tj->ti", rot_y_mat(-psi_k), a_world)

        rc = np.zeros(n, dtype=np.int32)
        bo = {"headShift": 0.0, "neckLength": 0.0}

        # Inject HIP: Rz180, then poison stale (fresh=False) & bad_global frames of R_SH (slot 6)
        # AND HMD + HIP stale frames inside the padded window with NaN / +-Inf.
        a_inj = apply_accel_polarity_corrections(a_raw_clean, r_raw_clean, {"HIP": {"slot": 0, "op": "Rz180"}})
        r_inj = r_raw_clean.copy()
        ph_inj = ph_clean.copy()
        rh_inj = rh_clean.copy()
        fresh = np.broadcast_to(slot_present, (n, 9)).copy()
        bad_g = np.zeros(n, dtype=bool)

        # 1. Stale R_SH frames with NaN/Inf across scan & padded window
        fresh[300:360, 6] = False
        a_inj[300:360, 6] = np.nan
        r_inj[300:360, 6] = np.inf
        fresh[1400:1460, 6] = False
        a_inj[1400:1460, 6] = -np.inf
        r_inj[1400:1460, 6] = np.nan

        # 2. bad_global frames with NaN/Inf on HMD + R_SH inside window
        bad_g[900:925] = True
        ph_inj[900:925] = np.nan
        rh_inj[900:925] = np.inf
        a_inj[900:925, 6] = np.nan
        r_inj[900:925, 6] = -np.inf

        # 3. Stale HIP frames inside padded window with NaN/Inf
        fresh[1100:1115, 0] = False
        a_inj[1100:1115, 0] = np.nan
        r_inj[1100:1115, 0] = np.inf

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            flt = detect_accel_polarity_faults(t, ph_inj, rh_inj, r_inj, a_inj, rc, fresh, bad_g, slot_present, bo=bo)
        self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])
        self.assertEqual(list(flt.keys()), ["HIP"])
        self.assertEqual(flt["HIP"]["op"], "Rz180")

        # 4. Completely dead/all-NaN R_SH across the entire clip -> still detects exact HIP: Rz180
        a_dead = a_inj.copy()
        r_dead = r_inj.copy()
        fr_dead = fresh.copy()
        fr_dead[:, 6] = False
        a_dead[:, 6] = np.nan
        r_dead[:, 6] = np.nan
        with warnings.catch_warnings(record=True) as caught_dead:
            warnings.simplefilter("always", RuntimeWarning)
            flt_dead = detect_accel_polarity_faults(
                t, ph_inj, rh_inj, r_dead, a_dead, rc, fr_dead, bad_g, slot_present, bo=bo
            )
        self.assertEqual([w for w in caught_dead if issubclass(w.category, RuntimeWarning)], [])
        self.assertEqual(list(flt_dead.keys()), ["HIP"])
        self.assertEqual(flt_dead["HIP"]["op"], "Rz180")

        # 5. Clean (no Rz180) with identical NaN/Inf stale & bad_global poisoning -> {}
        a_clean_poison = a_raw_clean.copy()
        a_clean_poison[300:360, 6] = np.nan
        a_clean_poison[1400:1460, 6] = np.inf
        a_clean_poison[900:925, 6] = np.nan
        a_clean_poison[1100:1115, 0] = np.nan
        flt_clean = detect_accel_polarity_faults(
            t, ph_inj, rh_inj, r_inj, a_clean_poison, rc, fresh, bad_g, slot_present, bo=bo
        )
        self.assertEqual(flt_clean, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
