"""Tier 1 unit & synthetic regression suite for Offline Reference v4.3 (`ref_v4_3`).

Invariants tested:
  1. Full-3D software-reset invariance: synthetic Full (slouch tilt + yaw), Yaw,
     Mounting, and Proportions resets produce ~0.00 deg 1-frame discontinuity in
     Pitch, Roll, Twist, and Yaw, match Strip-All-Resets equivalence (`<= 1e-5 deg`),
     and satisfy exact algebraic export roundtrip (`<= 1e-5 deg`).
  2. Canonical per-user proportions (`etalon/user_proportions.json`): exact lookup
     for `nikki`, `user1`, `user2` (by path/stem and `meta.userId`), unknown/synthetic
     fallback to `.meta.json` / HMD, `use_meta_bo_strict=True` bypass, and CRLF==LF
     `_source_hash()` parity + 1-byte invalidation on `user_proportions.json`.
  3. Unmounted/inverted pre-mount `rc=0` exclusion from gravity-upright `L_base` while
     keeping `fit_torso_tilt=False` (zero straight-stick S-spine tilt absorption).
  4. `#4` Empirical-Bayes Hill leg flash shrinkage (strong shrinkage on sparse leg
     bouts vs unshrunk recovery on active leg bouts) + `6T` absent-arm
     `yaw_drift_deg == 0.0` and `m_ref_deg == 0.0`.
  5. `compare_live_vs_reference.py` `KPI-11` `liveMaxStretch`: returns `0.000 mm` when
     live's rigid `.meta.json` bone lengths differ by `65 mm` from canonical
     `ref["bone_expected_lens"]`, while still catching genuine `5.0 mm` live bone
     stretch (both localized spike and 50/50 step).

Tier: Tier 1 (pure logic / isolated `tmp_path` I/O, parallel-safe, zero shared state).
Headroom budget: 1 core, < 256 MB RAM, < 5 s wall time.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import struct
import sys
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from numpy.lib import format as npfmt
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import compare_live_vs_reference as clvr  # noqa: E402
import offline_attachment as oa  # noqa: E402
import offline_pose_reconstructor as opr  # noqa: E402
import ref_cache_lookup as rcl  # noqa: E402
import run_ref_spike_gate as rrsg  # noqa: E402
from forensic_reconstruct import geodesic_deg, rot_y_mat  # noqa: E402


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


def _build_continuous_slimebin(
    *,
    n: int = 800,
    fs: float = 50.0,
    with_resets: bool = True,
    mode_6t: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Build a synthetic continuous-motion slimebin dict with optional 4 software resets."""
    t_s = np.arange(n, dtype=np.float64) / fs
    active_slots = [0, 2, 3, 4, 5, 6] if mode_6t else list(range(9))

    # Smooth upright + gentle bend + horizontal translation motion (100% continuous physically)
    px = 0.16 * np.sin(2.0 * math.pi * 0.45 * t_s)
    pz = 0.14 * np.cos(2.0 * math.pi * 0.35 * t_s)
    py = 1.60 - 0.06 * (np.sin(2.0 * math.pi * 0.25 * t_s) ** 2)
    ph = np.stack([px, py, pz], axis=-1)
    ax = -(2.0 * math.pi * 0.45) ** 2 * px
    az = -(2.0 * math.pi * 0.35) ** 2 * pz
    ay = np.zeros(n, dtype=np.float64)
    a_world = np.stack([ax, ay, az], axis=-1)

    body_yaw = 0.12 * np.sin(2.0 * math.pi * 0.15 * t_s)
    rh = rot_y_mat(body_yaw)

    # True physical PCB-to-bone mounting L_true and raw yaw psi_true
    L_true = np.broadcast_to(np.eye(3, dtype=np.float64), (9, 3, 3)).copy()
    psi_true = np.zeros(9, dtype=np.float64)
    r_body_true = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    r_raw = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    a_raw = np.zeros((n, 9, 3), dtype=np.float64)

    for idx_k, k in enumerate(active_slots):
        psi_k = math.radians(-50.0 + 23.0 * idx_k)
        L_k = _rot_x(math.radians(8.0 * ((-1) ** idx_k))) @ rot_y_mat(math.radians(30.0 + 17.0 * idx_k))
        psi_true[k] = psi_k
        L_true[k] = L_k
        pitch_k = math.radians(10.0) * np.sin(2.0 * math.pi * (0.25 + 0.02 * idx_k) * t_s)
        roll_k = math.radians(6.0) * np.cos(2.0 * math.pi * (0.20 + 0.02 * idx_k) * t_s)
        r_body_true[:, k] = rot_y_mat(body_yaw) @ _rot_x(pitch_k) @ _rot_z(roll_k)
        r_raw[:, k] = np.einsum("ij,njm,ml->nil", rot_y_mat(-psi_k), r_body_true[:, k], L_k.T)
        a_raw[:, k] = np.einsum("ij,nj->ni", rot_y_mat(-psi_k), a_world)

    # Software-reset live gauges (r_adj changes at resets; raw IMU physics stays continuous!)
    rc = np.zeros(n, dtype=np.int32)
    resets: list[dict] = []
    r_adj = r_body_true.copy()

    if with_resets:
        # Four software resets: Full (slouch+yaw), Yaw, Mounting (twist+tilt), Proportion
        cuts = [
            (200, 1, "full", "TapDetection", 18.0, 5.0, -3.0, 0.0),
            (400, 2, "yaw", "TapDetection", -22.0, 0.0, 0.0, 0.0),
            (550, 3, "mounting", "AutoMount", 0.0, 2.5, -2.0, 11.0),
            (675, 4, "proportion", "PhysicsProportionsV2", 0.0, 0.0, 0.0, 0.0),
        ]
        for idx_cut, rc_new, rtype, rsrc, dy_deg, dp_deg, dr_deg, dm_deg in cuts:
            if idx_cut >= n:
                continue
            rc[idx_cut:] = rc_new
            resets.append({
                "resetCounter": rc_new,
                "type": rtype,
                "source": rsrc,
                "t_s": float(t_s[idx_cut]),
            })
            dL = _rot_x(math.radians(dp_deg)) @ _rot_z(math.radians(dr_deg)) @ rot_y_mat(math.radians(dm_deg))
            dPsi = rot_y_mat(math.radians(dy_deg))
            for k in active_slots:
                r_adj[idx_cut:, k] = np.einsum("ij,njm,ml->nil", dPsi, r_adj[idx_cut:, k], dL)

    q_raw = np.zeros((n, 9, 4), dtype=np.float32)
    q_adj = np.zeros((n, 9, 4), dtype=np.float32)
    q_raw[:, :, 3] = 1.0
    q_adj[:, :, 3] = 1.0
    for k in active_slots:
        q_raw[:, k] = Rotation.from_matrix(r_raw[:, k]).as_quat().astype(np.float32)
        q_adj[:, k] = Rotation.from_matrix(r_adj[:, k]).as_quat().astype(np.float32)

    conn = np.zeros((n, 9), dtype=np.uint8)
    for k in active_slots:
        conn[:, k] = 1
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
        "flags": np.zeros(n, dtype=np.uint32),
        "reset_counter": rc,
        "imu_connected": conn,
        "imu_age_ms": np.zeros((n, 9), dtype=np.float32),
        "native_pos": nat_pos,
        "native_rot": nat_rot,
        "native_connected": nat_conn,
        "native_age_ms": np.zeros((n, 3), dtype=np.float32),
        "pause_tracking": np.zeros(n, dtype=np.uint8),
        "imu_raw_rot": q_raw,
        "imu_adj_rot": q_adj,
        "imu_lin_acc": a_raw.astype(np.float32),
        "pre_pos": np.zeros((n, 12, 3), dtype=np.float32),
        "post_pos": np.zeros((n, 12, 3), dtype=np.float32),
        "pip_deltas": np.zeros((n, 4, 3), dtype=np.float32),
        "meta": {"boneOffsets": dict(opr.DEFAULT_FULL_OFFSETS), "finished": True},
        "resets": resets,
    }
    return fake_bin, psi_true, L_true


def test_full_3d_software_reset_invariance_and_strip_equivalence() -> None:
    """Full/Yaw/Mounting/Proportions resets yield ~0 deg jumps, match stripped gauge, and roundtrip algebraically."""
    fake_rst, _, _ = _build_continuous_slimebin(n=800, fs=50.0, with_resets=True, mode_6t=False)
    with (
        mock.patch.object(opr, "load_slimebin", return_value=fake_rst),
        mock.patch.object(opr, "detect_accel_polarity_faults", return_value={}),
    ):
        sess_rst = opr.load_calibrated_session("synthetic_resets.slimebin")
    ref_rst = opr.reconstruct_reference(sess_rst, detect_strap_shifts=False, verbose=False, attachment_events=[])

    assert ref_rst["ref_algo_version"] == opr.REF_ALGO_VERSION
    assert float(ref_rst["max_bone_stretch_mm"]) < 1e-6
    assert np.all(np.isfinite(ref_rst["R_imu_ref"]))
    assert np.all(np.isfinite(ref_rst["L_mount_ref"]))

    # 1. Zero 1-frame Pitch/Roll/Twist/Yaw step across all 4 software resets
    reset_frames = (200, 400, 550, 675)
    for fi in reset_frames:
        l_step = float(np.max(geodesic_deg(ref_rst["L_mount_ref"][fi - 1], ref_rst["L_mount_ref"][fi])))
        assert l_step < 0.05, f"L_mount_ref discontinuity at reset frame {fi}: {l_step:.4f} deg"

    t_insp = ref_rst["insp_t_s"]
    for t_cut in (4.0, 8.0, 11.0, 13.5):
        j = int(np.searchsorted(t_insp, t_cut))
        if 1 <= j < len(t_insp):
            # Pitch, Roll, Twist (all 3 axes of insp_p2_mount_deg) must have ~0 deg jump across reset
            dm = np.abs(ref_rst["insp_p2_mount_deg"][j] - ref_rst["insp_p2_mount_deg"][j - 1])
            assert float(np.max(dm)) < 0.05, f"insp_p2_mount_deg jumped {float(np.max(dm)):.4f} deg at t={t_cut}"

    # 2. Strip-All-Resets equivalence under the same base gauge (psi_base, L_base)
    fake_strip, _, _ = _build_continuous_slimebin(n=800, fs=50.0, with_resets=False, mode_6t=False)
    with (
        mock.patch.object(opr, "load_slimebin", return_value=fake_strip),
        mock.patch.object(opr, "detect_accel_polarity_faults", return_value={}),
    ):
        sess_strip = opr.load_calibrated_session("synthetic_stripped.slimebin")
    # Pin stripped session to the exact same base gauge (psi_base, L_base) as sess_rst
    sess_strip["psi"] = sess_rst["psi"].copy()
    sess_strip["L_mount"] = sess_rst["L_mount"].copy()
    sess_strip["R_meas_0"] = sess_rst["R_meas_0"].copy()
    sess_strip["a_w_0"] = sess_rst["a_w_0"].copy()
    ref_strip = opr.reconstruct_reference(sess_strip, detect_strap_shifts=False, verbose=False, attachment_events=[])

    max_r_diff = float(np.max(geodesic_deg(ref_rst["R_imu_ref"], ref_strip["R_imu_ref"])))
    max_l_diff = float(np.max(geodesic_deg(ref_rst["L_mount_ref"], ref_strip["L_mount_ref"])))
    assert max_r_diff < 1e-5, f"Strip-all-resets R_imu_ref mismatch: {max_r_diff:.6f} deg"
    assert max_l_diff < 1e-5, f"Strip-all-resets L_mount_ref mismatch: {max_l_diff:.6f} deg"

    # 3. Exact algebraic export roundtrip:
    #    Ry(yaw_drift_deg) @ Ry(psi_seg_rad) @ R_raw @ pcb_local_rot @ Ry(-m_ref_deg) == R_meas_aligned
    r_raw_f = sess_rst["r_raw"]
    for k in range(9):
        R_rt = np.einsum(
            "fij,fjk,fkl,flm,fmn->fin",
            rot_y_mat(np.radians(ref_rst["yaw_drift_deg"][:, k])),
            rot_y_mat(ref_rst["psi_seg_rad"][:, k]),
            r_raw_f[:, k],
            ref_rst["pcb_local_rot"][:, k],
            rot_y_mat(-np.radians(ref_rst["m_ref_deg"][:, k])),
        )
        rt_err = float(np.max(geodesic_deg(R_rt, ref_rst["R_meas_aligned"][:, k])))
        assert rt_err < 1e-4, f"Algebraic export roundtrip failed on slot {k}: {rt_err:.6f} deg"


def test_canonical_user_proportions_precedence_and_source_hash(tmp_path: Path) -> None:
    """user_proportions.json resolves nikki/user1/user2, respects strict bypass/fallback, and hashes CRLF==LF."""
    known = opr._load_canonical_user_proportions()
    assert set(("nikki", "user1", "user2")).issubset(set(known.keys()))
    for uid in ("nikki", "user1", "user2"):
        assert set(known[uid].keys()) == set(opr.DEFAULT_FULL_OFFSETS.keys())
        assert all(math.isfinite(v) for v in known[uid].values())

    ph = np.zeros((60, 3), dtype=np.float64)
    ph[:, 1] = 1.62
    custom_bo = dict(opr.DEFAULT_FULL_OFFSETS)
    custom_bo["lowerLegLength"] = 0.445
    meta_ok = {"boneOffsets": custom_bo, "finished": True}

    # Path/stem lookup for nikki, user1, user2
    bo_n, src_n = opr._resolve_bone_offsets(meta_ok, ph, bin_path=Path("sessions_highrate/rec_2026-11-30_023041.slimebin"))
    assert src_n == "canonical_user:nikki" and abs(bo_n["lowerLegLength"] - known["nikki"]["lowerLegLength"]) < 1e-9

    bo_u1, src_u1 = opr._resolve_bone_offsets(meta_ok, ph, bin_path=Path("friends/user1_2026-12-02_060210-03.slimebin"))
    assert src_u1 == "canonical_user:user1" and abs(bo_u1["hipsWidth"] - known["user1"]["hipsWidth"]) < 1e-9

    bo_u2, src_u2 = opr._resolve_bone_offsets(meta_ok, ph, bin_path=Path("friends/user2/user2_2026-12-01_235908.slimebin"))
    assert src_u2 == "canonical_user:user2" and abs(bo_u2["lowerLegLength"] - known["user2"]["lowerLegLength"]) < 1e-9

    # meta.userId lookup even when path is generic
    bo_mid, src_mid = opr._resolve_bone_offsets({"userId": "user1", **meta_ok}, ph, bin_path=Path("tmp/generic.slimebin"))
    assert src_mid == "canonical_user:user1" and abs(bo_mid["upperLegLength"] - known["user1"]["upperLegLength"]) < 1e-9

    # Unknown / synthetic fallback to meta or HMD
    bo_syn, src_syn = opr._resolve_bone_offsets(meta_ok, ph, bin_path=None)
    assert src_syn == "meta" and abs(bo_syn["lowerLegLength"] - 0.445) < 1e-9

    bo_unk, src_unk = opr._resolve_bone_offsets(None, ph, bin_path=Path("tmp/synthetic_unknown.slimebin"))
    assert src_unk == "hmd_height_scaled_default" and bo_unk["lowerLegLength"] > 0.25

    # use_meta_bo_strict=True bypasses canonical user table
    bo_str, src_str = opr._resolve_bone_offsets(
        meta_ok, ph, use_meta_bo_strict=True, bin_path=Path("sessions_highrate/rec_2026-11-30_023041.slimebin")
    )
    assert src_str == "meta" and abs(bo_str["lowerLegLength"] - 0.445) < 1e-9

    # _source_hash() CRLF == LF parity + 1-byte invalidation on user_proportions.json
    lf_root, crlf_root = tmp_path / "lf", tmp_path / "crlf"
    for r in (lf_root, crlf_root):
        (r / "tools").mkdir(parents=True)
        (r / "etalon").mkdir(parents=True)
    for fname in opr._REF_HASH_SOURCE_FILES:
        norm = opr._normalize_source_bytes((_TOOLS_DIR / fname).read_bytes())
        (lf_root / "tools" / fname).write_bytes(norm)
        (crlf_root / "tools" / fname).write_bytes(norm.replace(b"\n", b"\r\n"))
    upath = _REPO_ROOT / "etalon" / "user_proportions.json"
    unorm = opr._normalize_source_bytes(upath.read_bytes())
    (lf_root / "etalon" / "user_proportions.json").write_bytes(unorm)
    (crlf_root / "etalon" / "user_proportions.json").write_bytes(unorm.replace(b"\n", b"\r\n"))

    h_lf = opr._source_hash(lf_root / "tools")
    h_crlf = opr._source_hash(crlf_root / "tools")
    assert h_lf == h_crlf == opr.compute_ref_algo_hash()

    # 1-byte edit to user_proportions.json MUST invalidate hash immediately
    (crlf_root / "etalon" / "user_proportions.json").write_bytes(unorm + b"\n")
    assert opr._source_hash(crlf_root / "tools") != h_lf


def test_unmounted_pre_mount_rc0_excluded_from_l_base_and_fit_torso_tilt_false() -> None:
    """Inverted unmounted rc=0 is excluded from L_base pool; fit_torso_tilt stays False by default."""
    # Verify fit_torso_tilt=False default in offline_attachment.recover_attachments
    sig = inspect.signature(oa.recover_attachments)
    assert sig.parameters["fit_torso_tilt"].default is False

    # Build a 3-segment session where rc=0 is unmounted/inverted (r_adj == r_raw, upside-down),
    # rc=1 is an explicit upright mounting reset, and rc=2 is a second explicit mount with small 2 deg slouch.
    n = 450
    fs = 50.0
    t_s = np.arange(n, dtype=np.float64) / fs
    active_slots = [0, 2, 3, 4, 5, 6]
    rc = np.zeros(n, dtype=np.int32)
    rc[150:300] = 1
    rc[300:] = 2

    ph = np.zeros((n, 3), dtype=np.float64)
    ph[:, 1] = 1.60
    rh = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()

    # Gentle pitch/roll excitation across all segments so (psi, L_native) is identifiable
    sway_x = np.radians(10.0) * np.sin(2.0 * math.pi * 0.6 * t_s)
    sway_z = np.radians(8.0) * np.cos(2.0 * math.pi * 0.5 * t_s)
    R_body = _rot_x(sway_x) @ _rot_z(sway_z)

    L_true = np.broadcast_to(np.eye(3, dtype=np.float64), (9, 3, 3)).copy()
    psi_true = np.zeros(9, dtype=np.float64)
    r_raw = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    r_adj = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()

    # Invert raw PCB 180 deg around Z (upside down sensor) so unmounted r_adj = r_raw is upside-down!
    L_inv = _rot_z(math.pi)
    L_slouch = _rot_x(math.radians(2.0))
    for idx_k, k in enumerate(active_slots):
        psi_k = math.radians(-40.0 + 25.0 * idx_k)
        L_k = L_inv @ rot_y_mat(math.radians(20.0 * idx_k))
        psi_true[k] = psi_k
        L_true[k] = L_k
        r_raw[:, k] = np.einsum("ij,njm,ml->nil", rot_y_mat(-psi_k), R_body, L_k.T)
        # rc=0 unmounted: r_adj == r_raw (upside-down, L_native == I -> inverted!)
        r_adj[:150, k] = r_raw[:150, k]
        # rc=1 explicit upright mount: exact R_body
        r_adj[150:300, k] = R_body[150:300]
        # rc=2 explicit mount with tiny 2 deg pitch slouch
        r_adj[300:, k] = np.einsum("nij,jk->nik", R_body[300:], L_slouch)

    q_raw = np.zeros((n, 9, 4), dtype=np.float32)
    q_adj = np.zeros((n, 9, 4), dtype=np.float32)
    q_raw[:, :, 3] = 1.0
    q_adj[:, :, 3] = 1.0
    for k in active_slots:
        q_raw[:, k] = Rotation.from_matrix(r_raw[:, k]).as_quat().astype(np.float32)
        q_adj[:, k] = Rotation.from_matrix(r_adj[:, k]).as_quat().astype(np.float32)

    conn = np.zeros((n, 9), dtype=np.uint8)
    for k in active_slots:
        conn[:, k] = 1
    nat_pos = np.zeros((n, 3, 3), dtype=np.float32)
    nat_pos[:, 0] = ph.astype(np.float32)
    nat_rot = np.zeros((n, 3, 4), dtype=np.float32)
    nat_rot[:, :, 3] = 1.0
    nat_conn = np.zeros((n, 3), dtype=np.uint8)
    nat_conn[:, 0] = 1

    fake_bin = {
        "n_frames": n,
        "t_s": t_s,
        "flags": np.zeros(n, dtype=np.uint32),
        "reset_counter": rc,
        "imu_connected": conn,
        "imu_age_ms": np.zeros((n, 9), dtype=np.float32),
        "native_pos": nat_pos,
        "native_rot": nat_rot,
        "native_connected": nat_conn,
        "native_age_ms": np.zeros((n, 3), dtype=np.float32),
        "pause_tracking": np.zeros(n, dtype=np.uint8),
        "imu_raw_rot": q_raw,
        "imu_adj_rot": q_adj,
        "imu_lin_acc": np.zeros((n, 9, 3), dtype=np.float32),
        "pre_pos": np.zeros((n, 12, 3), dtype=np.float32),
        "post_pos": np.zeros((n, 12, 3), dtype=np.float32),
        "pip_deltas": np.zeros((n, 4, 3), dtype=np.float32),
        "meta": {"boneOffsets": dict(opr.DEFAULT_FULL_OFFSETS), "finished": True},
        "resets": [
            {"resetCounter": 1, "type": "mounting", "source": "AutoMount", "t_s": 3.0},
            {"resetCounter": 2, "type": "full", "source": "TapDetection", "t_s": 6.0},
        ],
    }

    with (
        mock.patch.object(opr, "load_slimebin", return_value=fake_bin),
        mock.patch.object(opr, "detect_accel_polarity_faults", return_value={}),
    ):
        sess = opr.load_calibrated_session("synthetic_unmounted_rc0.slimebin")

    # rc=0 must NOT be selected as anchor, and L_base must match upright L_true (within ~2 deg), NOT inverted I!
    assert "rc0" not in str(sess["anchor_mount_src"])
    for k in active_slots:
        up_base = sess["L_mount"][0, k, :, 1]
        up_true = L_true[k, :, 1]
        up_err_deg = math.degrees(math.acos(float(np.clip(np.dot(up_base, up_true), -1.0, 1.0))))
        assert up_err_deg < 2.5, f"Inverted rc=0 contaminated L_base up-axis on slot {k}: {up_err_deg:.2f} deg"

    # End-to-end reconstruct_reference with fit_torso_tilt=False keeps torso L_mount_ref tilt == L_base tilt
    ref = opr.reconstruct_reference(sess, detect_strap_shifts=False, verbose=False, attachment_events=[])
    for k in (0, 2):
        up_ref = ref["L_mount_ref"][:, k, :, 1]
        up_base = sess["L_mount"][:, k, :, 1]
        dots = np.clip(np.sum(up_ref * up_base, axis=-1), -1.0, 1.0)
        max_tilt_drift = float(np.max(np.degrees(np.arccos(dots))))
        assert max_tilt_drift < 1e-4, f"Torso slot {k} absorbed S-spine tilt: {max_tilt_drift:.4f} deg"


def test_empirical_bayes_hill_leg_shrinkage_and_6t_absent_arms_zero() -> None:
    """#4 Hill shrinkage damps sparse leg flashes strongly while keeping active bouts unshrunk; 6T arms stay 0.0."""
    fs = 50.0
    n_sub = 1000  # 20 s
    t_rel = np.arange(n_sub, dtype=np.float64) / fs
    ts = t_rel.copy()
    dts = np.full(n_sub, 1.0 / fs, dtype=np.float64)

    # Case 1: Sparse leg bout (only 2 frames @ 50 Hz = 0.04 s, e_bout ~ 0.04 << 0.40) with noisy +12 deg flash
    Q_sparse = np.zeros(n_sub, dtype=np.float64)
    m_sparse = np.zeros(n_sub, dtype=np.float64)
    Q_sparse[400:402] = 0.90
    m_sparse[400:402] = 12.0
    m_out_sp, q_acc_sp = opr._fit_rts_mount_track(
        t_rel, ts, dts, Q_sparse, m_sparse, is_leg=True, handling_windows=[], l_mount_cuts=[]
    )
    assert float(np.max(np.abs(m_out_sp))) < 0.25, f"Sparse leg flash not shrunk: {float(np.max(np.abs(m_out_sp))):.3f} deg"
    assert float(np.max(q_acc_sp)) < 0.01, f"Sparse leg q_acc not attenuated: {float(np.max(q_acc_sp)):.4f}"

    # Case 2: Active leg bouts (10 seconds of strong excitation across 10 x 1 s bins, e_bout = 2.50 >> 0.40)
    Q_act = np.zeros(n_sub, dtype=np.float64)
    m_act = np.zeros(n_sub, dtype=np.float64)
    Q_act[200:700] = 0.95
    m_act[200:700] = 12.0
    m_out_act, q_acc_act = opr._fit_rts_mount_track(
        t_rel, ts, dts, Q_act, m_act, is_leg=True, handling_windows=[], l_mount_cuts=[]
    )
    assert abs(float(np.median(m_out_act[200:700])) - 12.0) < 0.25, (
        f"Active leg bout over-shrunk: {float(np.median(m_out_act[200:700])):.3f} deg"
    )
    assert float(np.max(q_acc_act)) > 0.90

    # Case 3: 6T absent arms (slots 7, 8) have exact 0.0 yaw_drift_deg and m_ref_deg
    fake_6t, _, _ = _build_continuous_slimebin(n=400, fs=50.0, with_resets=True, mode_6t=True)
    with (
        mock.patch.object(opr, "load_slimebin", return_value=fake_6t),
        mock.patch.object(opr, "detect_accel_polarity_faults", return_value={}),
    ):
        sess_6t = opr.load_calibrated_session("synthetic_6t.slimebin")
    ref_6t = opr.reconstruct_reference(sess_6t, detect_strap_shifts=False, verbose=False, attachment_events=[])
    assert bool(ref_6t["mode_6t"]) is True
    assert not bool(ref_6t["slot_present"][7]) and not bool(ref_6t["slot_present"][8])
    np.testing.assert_array_equal(ref_6t["yaw_drift_deg"][:, 7:9], 0.0)
    np.testing.assert_array_equal(ref_6t["m_ref_deg"][:, 7:9], 0.0)


def _make_minimal_compare_pair(
    *,
    n: int = 80,
    ref_bone_len: float = 0.460,
    live_bone_len: float = 0.395,
) -> tuple[dict, dict]:
    """Construct a minimal valid (ref, live) pair for compare_live_and_reference stretch checks."""
    t_s = np.arange(n, dtype=np.float64) * 0.02
    dt = np.full(n, 0.02, dtype=np.float64)
    eye18 = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 18, 3, 3)).copy()
    eye9 = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    q_id18 = np.zeros((n, 18, 4), dtype=np.float64)
    q_id18[:, :, 3] = 1.0

    ref_head = np.zeros((n, 18, 3), dtype=np.float64)
    ref_tail = np.zeros((n, 18, 3), dtype=np.float64)
    ref_tail[:, :16, 1] = ref_bone_len
    ref_lens = np.full(16, ref_bone_len, dtype=np.float64)

    live_head = np.zeros((n, 18, 3), dtype=np.float64)
    live_tail = np.zeros((n, 18, 3), dtype=np.float64)
    live_tail[:, :16, 1] = live_bone_len

    ref = {
        "rec_id": "synthetic_stretch.slimebin",
        "ref_algo_hash": "0" * 64,
        "proportions_source": "canonical_user:nikki",
        "mode_6t": False,
        "n_frames": n,
        "t_s": t_s,
        "dt": dt,
        "rc": np.zeros(n, dtype=np.int32),
        "bad_global": np.zeros(n, dtype=bool),
        "pause_tracking": np.zeros(n, dtype=bool),
        "is_upright_obs": np.ones(n, dtype=bool),
        "is_sit_chair": np.zeros(n, dtype=bool),
        "is_kneel": np.zeros(n, dtype=bool),
        "is_lying": np.zeros(n, dtype=bool),
        "slot_present": np.ones(9, dtype=bool),
        "fresh_raw": np.ones((n, 9), dtype=bool),
        "fresh": np.ones((n, 9), dtype=bool),
        "imu_age_ms": np.zeros((n, 9), dtype=np.float64),
        "native_connected": np.ones((n, 3), dtype=bool),
        "native_pos": np.zeros((n, 3, 3), dtype=np.float64),
        "native_rot": np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (n, 3, 4)).copy(),
        "obs_yaw": np.ones((n, 9), dtype=np.float64),
        "obs_pose": np.ones((n, 9), dtype=np.float64),
        "obs_mount": np.ones((n, 9), dtype=np.float64),
        "obs_strap": np.ones((n, 9), dtype=np.float64),
        "dcs_w": np.ones((n, 9), dtype=np.float64),
        "sigma_yaw_deg": np.full((n, 9), 2.0, dtype=np.float64),
        "yaw_drift_deg": np.zeros((n, 9), dtype=np.float64),
        "m_ref_deg": np.zeros((n, 9), dtype=np.float64),
        "u_hat": np.zeros((n, 9, 6), dtype=np.float64),
        "R_body": eye9.copy(),
        "R_meas_aligned": eye9.copy(),
        "bone_head_pos": ref_head,
        "bone_tail_pos": ref_tail,
        "bone_rot": eye18.copy(),
        "bone_vel": np.zeros((n, 18, 3), dtype=np.float64),
        "bone_ang_vel_deg_s": np.zeros((n, 18, 3), dtype=np.float64),
        "bone_expected_lens": ref_lens,
        "y_floor_m": 0.0,
        "segment_boundaries": [{"s0": 0, "s1": n, "rc": 0, "reset_type": "start", "mount_src": "native_prior_rc0"}],
        "slip_events": [],
        "strap_shift_events": [],
        "bump_events": [],
    }
    live = {
        "n_frames": n,
        "frame_idx": np.arange(n, dtype=np.int64),
        "layout": 9,
        "stride": 1,
        "version": 2,
        "has_v2": False,
        "engine": "java",
        "t_s": t_s.copy(),
        "head_pos": live_head,
        "tail_pos": live_tail,
        "quat_xyzw": q_id18,
        "applied_yaw_deg": np.zeros((n, 9), dtype=np.float64),
        "target_yaw_deg": np.zeros((n, 9), dtype=np.float64),
        "ah_state_code": np.zeros(n, dtype=np.int32),
        "live_flags": np.zeros(n, dtype=np.uint32),
        "floor_gain": np.zeros(n, dtype=np.float64),
    }
    return ref, live


def test_compare_live_vs_reference_live_max_stretch_cross_bo_and_real_stretch() -> None:
    """liveMaxStretch is 0.000 mm across 65 mm canonical-vs-meta bo diff, and catches real 5.0 mm stretch."""
    # Case A: Rigid live (.meta.json = 0.395 m) vs canonical ref (0.460 m, 65.0 mm bo delta) -> 0.000 mm stretch!
    ref, live = _make_minimal_compare_pair(n=80, ref_bone_len=0.460, live_bone_len=0.395)
    res_rigid = clvr.compare_live_and_reference(ref, live, gate_mode=True)
    sf_rigid = res_rigid["stretch_and_floor"]
    pd_rigid = res_rigid["kpis"]["pillar_d"]
    assert sf_rigid["live_max_stretch_mm"] == 0.0
    assert sf_rigid["live_internal_stretch_mm"] == 0.0
    assert pd_rigid["max_stretch_mm"] == 0.0
    assert pd_rigid["live_internal_stretch_mm"] == 0.0
    assert sf_rigid["ref_max_stretch_mm"] == 0.0
    assert abs(sf_rigid["live_vs_ref_bo_delta_mm"] - 65.0) < 1e-6

    # Case B: Genuine 5.0 mm live bone stretch on 1 frame of bone 3 -> caught at exact 5.000 mm!
    ref_b, live_b = _make_minimal_compare_pair(n=80, ref_bone_len=0.460, live_bone_len=0.395)
    live_b["tail_pos"][40, 3, 1] += 0.005  # +5.0 mm stretch
    res_spike = clvr.compare_live_and_reference(ref_b, live_b, gate_mode=True)
    sf_spike = res_spike["stretch_and_floor"]
    pd_spike = res_spike["kpis"]["pillar_d"]
    assert abs(sf_spike["live_max_stretch_mm"] - 5.0) < 1e-6
    assert abs(pd_spike["max_stretch_mm"] - 5.0) < 1e-6
    assert abs(pd_spike["live_internal_stretch_mm"] - 5.0) < 1e-6

    # Case C: Genuine 5.0 mm 50/50 step stretch on bone 2 -> caught well above 0.01 mm in both metrics!
    ref_c, live_c = _make_minimal_compare_pair(n=80, ref_bone_len=0.460, live_bone_len=0.395)
    live_c["tail_pos"][40:, 2, 1] += 0.005  # +5.0 mm step stretch across second half
    res_step = clvr.compare_live_and_reference(ref_c, live_c, gate_mode=True)
    assert res_step["stretch_and_floor"]["live_max_stretch_mm"] >= 2.499
    assert abs(res_step["kpis"]["pillar_d"]["live_internal_stretch_mm"] - 5.0) < 1e-6


def test_identify_recording_user_ignores_os_home_ancestors_and_bool_offsets(tmp_path: Path) -> None:
    """_identify_recording_user never matches /home/nikki or C:/Users/nikki ancestors; bools rejected."""
    known = opr._load_canonical_user_proportions()

    # Non-user paths under /home/nikki/, C:/Users/nikki/, and /home/user1/ MUST resolve to None
    for non_user_path in (
        "/home/nikki/Inverse Kinematic Heading Recovery/sessions_users/user3/u3_test.slimebin",
        "/home/nikki/Inverse Kinematic Heading Recovery/scratch_dir/synthetic_unknown.slimebin",
        "C:/Users/nikki/Desktop/friend_test.slimebin",
        "C:/Users/nikki/friend_test.slimebin",
        "/home/user1/work/synthetic_unknown.slimebin",
        "/home/user1/synthetic_unknown.slimebin",
    ):
        assert opr._identify_recording_user(non_user_path, None, known) is None, non_user_path

    # Same check when PROJ_ROOT is /home/nikki/Inverse Kinematic Heading Recovery (Spark layout)
    with mock.patch.object(opr, "PROJ_ROOT", Path("/home/nikki/Inverse Kinematic Heading Recovery")):
        assert (
            opr._identify_recording_user(
                "/home/nikki/Inverse Kinematic Heading Recovery/sessions_users/user3/u3_test.slimebin",
                None,
                known,
            )
            is None
        )
        assert (
            opr._identify_recording_user(
                "/home/nikki/Inverse Kinematic Heading Recovery/scratch_dir/synthetic_unknown.slimebin",
                None,
                known,
            )
            is None
        )
        assert (
            opr._identify_recording_user(
                "/home/nikki/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-30_023041.slimebin",
                None,
                known,
            )
            == "nikki"
        )
        assert (
            opr._identify_recording_user(
                "/home/nikki/Inverse Kinematic Heading Recovery/sessions_users/user1_extra/foo.slimebin",
                None,
                known,
            )
            == "user1"
        )
        assert (
            opr._identify_recording_user(
                "/home/nikki/Inverse Kinematic Heading Recovery/sessions_users/user2_extra/foo.slimebin",
                None,
                known,
            )
            == "user2"
        )
        assert (
            opr._identify_recording_user(
                "/home/nikki/Inverse Kinematic Heading Recovery/sessions_users/nikki_2h_staged/rec_050129.slimebin",
                None,
                known,
            )
            == "nikki"
        )
        assert (
            opr._identify_recording_user(
                "/home/nikki/Inverse Kinematic Heading Recovery/staging/backups/rec_001619_staged_for_promotion/sessions_highrate/rec_2026-12-02_001619.slimebin",
                None,
                known,
            )
            == "nikki"
        )

    # Known repo-relative and local paths resolve cleanly
    assert opr._identify_recording_user("sessions_highrate/rec_2026-11-30_023041.slimebin", None, known) == "nikki"
    assert opr._identify_recording_user("sessions_users/user1/foo.slimebin", None, known) == "user1"
    assert opr._identify_recording_user("sessions_users/user2/foo.slimebin", None, known) == "user2"

    # Boolean values in boneOffsets must be rejected (not coerced to 1.0 / 0.0)
    ph = np.zeros((60, 3), dtype=np.float64)
    ph[:, 1] = 1.62
    bad_meta = {"boneOffsets": {**opr.DEFAULT_FULL_OFFSETS, "lowerLegLength": True, "chestOffset": False}, "finished": True}
    bo_clean, src_clean = opr._resolve_bone_offsets(bad_meta, ph, use_meta_bo_strict=True)
    assert src_clean == "meta"
    assert abs(bo_clean["lowerLegLength"] - opr.DEFAULT_FULL_OFFSETS["lowerLegLength"]) < 1e-9

    bad_up = tmp_path / "bad_user_props.json"
    bad_up.write_text(
        json.dumps({"users": {"nikki": {"boneOffsets": {**opr.DEFAULT_FULL_OFFSETS, "hipsWidth": True}}}}),
        encoding="utf-8",
    )
    loaded_bad = opr._load_canonical_user_proportions(bad_up)
    assert abs(loaded_bad["nikki"]["hipsWidth"] - opr.DEFAULT_FULL_OFFSETS["hipsWidth"]) < 1e-9


def test_6t_hip_physical_reboot_loosens_mirrored_waist_q_base() -> None:
    """In 6T mode, a physical HIP(0) reboot loosens both Q_base[idx_br, 0, 0] and mirrored WAIST(1)."""
    n = 600
    fs = 50.0
    t_br = 6.0  # frame 300 in 12 s clip

    def _capture_q_adapt(mode_6t: bool) -> tuple[np.ndarray, np.ndarray]:
        fake_bin, _, _ = _build_continuous_slimebin(n=n, fs=fs, with_resets=False, mode_6t=mode_6t)
        with (
            mock.patch.object(opr, "load_slimebin", return_value=fake_bin),
            mock.patch.object(opr, "detect_accel_polarity_faults", return_value={}),
        ):
            sess = opr.load_calibrated_session("synthetic_reboot.slimebin")
        prep = opr._build_prep_slice(sess, 0, n, include_com=False)
        L_id = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        captured: dict[str, np.ndarray] = {}
        orig_fn = opr._detect_relative_slip_events

        def _spy(t_g, t0_abs, mu_fp, L_fp, mu_bp, L_bp, th_loc, obs_loc, Q_adapt, **kw):
            captured["t_g"] = t_g.copy()
            captured["Q_pre"] = Q_adapt.copy()
            return orig_fn(t_g, t0_abs, mu_fp, L_fp, mu_bp, L_bp, th_loc, obs_loc, Q_adapt, **kw)

        with mock.patch.object(opr, "_detect_relative_slip_events", side_effect=_spy):
            opr._reconstruct_span_pass2(
                prep,
                L_id,
                L_id,
                np.ones((n, 9), dtype=np.float64),
                anchor_start=False,
                start_prior_sigma_deg=120.0,
                phys_imu_breaks_by_k={0: [t_br]},
            )
        return captured["t_g"], captured["Q_pre"]

    t_g_6t, q_6t = _capture_q_adapt(mode_6t=True)
    idx_6t = int(np.clip(np.searchsorted(t_g_6t, t_br) - 1, 0, len(t_g_6t) - 2))
    br_var = (45.0 * math.pi / 180.0) ** 2
    assert q_6t[idx_6t, 0, 0] >= br_var - 1e-12
    assert q_6t[idx_6t, 1, 1] >= br_var - 1e-12, "6T mirrored WAIST(1) must also loosen on HIP(0) reboot"

    t_g_9t, q_9t = _capture_q_adapt(mode_6t=False)
    idx_9t = int(np.clip(np.searchsorted(t_g_9t, t_br) - 1, 0, len(t_g_9t) - 2))
    assert q_9t[idx_9t, 0, 0] >= br_var - 1e-12
    assert q_9t[idx_9t, 1, 1] < (10.0 * math.pi / 180.0) ** 2, "9T physical WAIST(1) must NOT loosen on HIP(0) reboot"


def test_arm_hmm_physical_reboot_loosens_and_splits_interpolation() -> None:
    """Stage 4 arm HMM decouples across phys_imu_breaks_by_k[arm_k] and never smears np.interp across the break."""
    K = opr._ARM_HMM_K_GRID
    phis = np.radians(np.linspace(-180.0, 180.0, K, endpoint=False))
    t_b = np.array([4.0, 12.0, 20.0, 28.0, 36.0], dtype=np.float64)

    def _peak_ll(center_deg: float, sig_deg: float = 10.0) -> np.ndarray:
        d = opr.wrap_rad(phis - math.radians(center_deg))
        return -0.5 * (d / math.radians(sig_deg)) ** 2

    # Realistic 10-deg/bin arm observations with a +35 deg physical arm reboot at t=16.0 s
    ll = np.vstack([
        _peak_ll(0.0, 10.0),
        _peak_ll(0.0, 10.0),
        _peak_ll(35.0, 10.0),
        _peak_ll(35.0, 10.0),
        _peak_ll(35.0, 10.0),
    ])
    w_eff = np.full(5, 4.0, dtype=np.float64)
    seg_bins = [{
        "t_b": t_b,
        "t_glob_b": t_b.copy(),
        "ll": ll,
        "w_eff": w_eff,
        "calibration": False,
    }]

    # 1. Direct HMM: with break at 16.0 s, pre-break locks to 0 deg and post-break locks to +35 deg
    res_br = opr._run_arm_hmm_chain_1d(seg_bins, [], [], False, phis, phys_breaks_by_seg=[[16.0]])
    th_br_deg = np.degrees(res_br[0]["th_sm"])
    assert float(np.max(np.abs(opr.wrap_deg(th_br_deg[:2] - 0.0)))) < 1.0
    assert float(np.max(np.abs(opr.wrap_deg(th_br_deg[2:] - 35.0)))) < 1.0

    # Without the physical break, tight q_arm=0.30 deg/sqrt(s) drags pre/post bins together (> 10 deg error)
    res_no = opr._run_arm_hmm_chain_1d(seg_bins, [], [], False, phis)
    th_no_deg = np.degrees(res_no[0]["th_sm"])
    err_no = max(
        float(np.max(np.abs(opr.wrap_deg(th_no_deg[:2] - 0.0)))),
        float(np.max(np.abs(opr.wrap_deg(th_no_deg[2:] - 35.0)))),
    )
    assert err_no > 10.0

    # Also verify large +120 deg reboot locks cleanly with phys_breaks_by_seg
    ll_120 = np.vstack([
        _peak_ll(0.0, 5.0),
        _peak_ll(0.0, 5.0),
        _peak_ll(120.0, 5.0),
        _peak_ll(120.0, 5.0),
        _peak_ll(120.0, 5.0),
    ])
    seg_bins_120 = [{**seg_bins[0], "ll": ll_120}]
    res_120 = opr._run_arm_hmm_chain_1d(seg_bins_120, [], [], False, phis, phys_breaks_by_seg=[[16.0]])
    th_120_deg = np.degrees(res_120[0]["th_sm"])
    assert float(np.max(np.abs(opr.wrap_deg(th_120_deg[:2] - 0.0)))) < 1.0
    assert float(np.max(np.abs(opr.wrap_deg(th_120_deg[2:] - 120.0)))) < 1.0

    # 2. Full _solve_arm_controller_yaw_chains interpolation split: zero linear smearing across t=16.0 s
    n = 400
    t_all = np.linspace(0.0, 39.9, n, dtype=np.float64)
    dt_all = np.full(n, 0.1, dtype=np.float64)
    eye9 = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    nat_conn = np.zeros((n, 3), dtype=bool)
    nat_conn[:, 0:2] = True
    sess = {
        "slot_present": np.array([True, True, True, True, True, True, True, True, False], dtype=bool),
        "raw": {
            "native_connected": nat_conn,
            "pause_tracking": np.zeros(n, dtype=bool),
        },
        "bo": dict(opr.DEFAULT_FULL_OFFSETS),
        "t": t_all,
        "dt": dt_all,
        "fresh_raw": np.ones((n, 9), dtype=bool),
        "bad_global": np.zeros(n, dtype=bool),
        "psi": np.zeros((n, 9), dtype=np.float64),
        "L_mount": eye9.copy(),
        "R_meas_0": eye9.copy(),
        "a_w_0": np.zeros((n, 9, 3), dtype=np.float64),
        "phys_imu_breaks_by_k": {7: [16.0]},
    }
    sub_spans = [{"s0": 0, "s1": n, "reset_type": "start", "split_kind": "continuous", "mount_src": "native_prior_rc0"}]
    R_al = eye9.copy()
    aw_al = np.zeros((n, 9, 3), dtype=np.float64)
    yaw_out = np.zeros((n, 9), dtype=np.float64)
    sig_out = np.full((n, 9), 45.0, dtype=np.float64)
    obs_y = np.zeros((n, 9), dtype=np.float64)
    u_hat = np.zeros((n, 9, 6), dtype=np.float64)
    fake_geom = {"s0": 0, "s1": n, "arms": {7: {}, 8: {}}}
    fake_sch = {
        "alpha_loc": np.ones(5, dtype=np.float64),
        "w_raw": w_eff.copy(),
        "I_pp": np.full(5, 100.0, dtype=np.float64),
        "I_pd": np.zeros(5, dtype=np.float64),
        "I_dd": np.full(5, 100.0, dtype=np.float64),
    }

    with (
        mock.patch.object(opr, "_prepare_arm_span_geometry", return_value=fake_geom),
        mock.patch.object(opr, "_estimate_arm_chain_d_eff", return_value=0.35),
        mock.patch.object(
            opr,
            "_build_arm_bin_logliks",
            return_value=(t_b, ll_120.copy(), w_eff.copy(), np.full(5, 20, dtype=np.int32), np.arange(n), fake_sch),
        ),
    ):
        opr._solve_arm_controller_yaw_chains(
            sess,
            sub_spans,
            [[0]],
            R_al,
            aw_al,
            yaw_out,
            sig_out,
            obs_y,
            u_hat,
            np.ones(n, dtype=bool),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=bool),
        )

    i_pre = int(np.searchsorted(t_all, 15.8))
    i_post = int(np.searchsorted(t_all, 16.2))
    assert abs(float(opr.wrap_deg(yaw_out[i_pre, 7] - 0.0))) < 1.0, (
        f"Pre-break frame smeared across arm reboot: {yaw_out[i_pre, 7]:.2f} deg"
    )
    assert abs(float(opr.wrap_deg(yaw_out[i_post, 7] - 120.0))) < 1.0, (
        f"Post-break frame smeared across arm reboot: {yaw_out[i_post, 7]:.2f} deg"
    )


def test_disconnected_nan_quaternions_svd_guard() -> None:
    """Disconnected NaN quaternions never crash extract_mount_and_psi / _xfer_mount_from / load_calibrated_session."""
    fake_bin, _, _ = _build_continuous_slimebin(n=500, fs=50.0, with_resets=True, mode_6t=True)
    # Absent 6T slots (1, 7, 8) are 100% disconnected with NaN quaternions
    for k_abs in (1, 7, 8):
        fake_bin["imu_connected"][:, k_abs] = 0
        fake_bin["imu_raw_rot"][:, k_abs, :] = np.nan
        fake_bin["imu_adj_rot"][:, k_abs, :] = np.nan
    # Active slot 5 drops out with NaN quaternions across frames 0..80 (in rc=0) and 210..260 (in rc=1)
    fake_bin["imu_connected"][:80, 5] = 0
    fake_bin["imu_raw_rot"][:80, 5, :] = np.nan
    fake_bin["imu_adj_rot"][:80, 5, :] = np.nan
    fake_bin["imu_connected"][210:260, 5] = 0
    fake_bin["imu_raw_rot"][210:260, 5, :] = np.nan
    fake_bin["imu_adj_rot"][210:260, 5, :] = np.nan
    # Make rc=0 have too few upright frames so _xfer_mount_from executes on rc=0 with NaN rows in slot 5
    fake_bin["imu_adj_rot"][:200, 0, :] = np.array([0.70710678, 0.0, 0.0, 0.70710678], dtype=np.float32)

    rr = opr.q_to_mat(fake_bin["imu_raw_rot"])
    ra = opr.q_to_mat(fake_bin["imu_adj_rot"])
    cn = fake_bin["imu_connected"].astype(bool)
    psi_d, L_d, err_d = opr.extract_mount_and_psi(rr, ra, valid_mask=cn)
    assert np.all(np.isfinite(psi_d)) and np.all(np.isfinite(L_d)) and np.all(np.isfinite(err_d))
    for k_abs in (1, 7, 8):
        np.testing.assert_allclose(L_d[k_abs], np.eye(3), atol=1e-12)
        assert psi_d[k_abs] == 0.0

    with (
        mock.patch.object(opr, "load_slimebin", return_value=fake_bin),
        mock.patch.object(opr, "detect_accel_polarity_faults", return_value={}),
    ):
        sess = opr.load_calibrated_session("synthetic_nan_disc.slimebin")
    assert np.all(np.isfinite(sess["R_meas_0"]))
    assert np.all(np.isfinite(sess["L_mount"]))
    assert np.all(np.isfinite(sess["psi"]))


def test_compare_and_spike_gate_nan_safe_single_and_all_nan_bone_columns() -> None:
    """Single-NaN and all-NaN bone columns stay finite 0.0 mm in compare_live_vs_reference & run_ref_spike_gate."""
    ref, live = _make_minimal_compare_pair(n=80, ref_bone_len=0.460, live_bone_len=0.460)
    # Inject single NaN on bone 3 AND an entire all-NaN column on bone 5
    live["tail_pos"][15, 3, :] = np.nan
    live["tail_pos"][:, 5, :] = np.nan

    res, shared = clvr.compare_live_and_reference(ref, live, gate_mode=True, return_shared=True)
    sf = res["stretch_and_floor"]
    pd = res["kpis"]["pillar_d"]
    assert sf["live_max_stretch_mm"] == 0.0
    assert sf["live_internal_stretch_mm"] == 0.0
    assert sf["live_vs_ref_bo_delta_mm"] == 0.0
    assert pd["max_stretch_mm"] == 0.0
    assert pd["live_internal_stretch_mm"] == 0.0
    assert pd["nans"] > 0

    inv_shared = rrsg.scan_whole_frame_invariants(ref, live, events=[], shared=shared)
    assert inv_shared["live_internal_stretch_mm"] == 0.0
    assert inv_shared["live_nan_count"] > 0

    inv_standalone = rrsg.scan_whole_frame_invariants(ref, live, events=[], shared=None)
    assert inv_standalone["live_internal_stretch_mm"] == 0.0
    assert inv_standalone["live_nan_count"] > 0
    assert rrsg.KPI_SPECS["kpi11_live_vs_ref_stretch_mm"]["label"] == "Live max stretch dev"


def test_ref_cache_lookup_user1_user2_subdir_resolution_on_ref_v4_3(tmp_path: Path) -> None:
    """ref_cache_lookup resolves user1/user2 cache subdirs on current ref version across mtime_ns jitter."""
    cur_hash = opr.compute_ref_algo_hash()
    assert opr.REF_ALGO_VERSION == "ref_v5"

    for uid, stem in (("user1", "user1_2026-12-02_060210-03"), ("user2", "user2_2026-12-01_235908")):
        bin_p = tmp_path / "sessions_users" / uid / f"{stem}.slimebin"
        bin_p.parent.mkdir(parents=True, exist_ok=True)
        n_frames = 40
        hdr = struct.pack("<8sIIIQQ", b"SLIMEHR1", 1, 776, 0, 0, 0)
        recs = bytearray()
        for i in range(n_frames):
            recs.extend(struct.pack("<qqIi", i * 5_000_000, i * 5_000_000, 0, 0))
            recs.extend(b"\x00" * (776 - 24))
        bin_p.write_bytes(hdr + bytes(recs))
        meta_p = bin_p.with_suffix(".meta.json")
        meta_p.write_text(json.dumps({"userId": uid, "finished": True}), encoding="utf-8")

        sub_cache = tmp_path / "ref_cache" / uid
        ref_path = sub_cache / opr.REF_ALGO_VERSION / cur_hash / "deadbeef0123456789ab" / f"{stem}.ref.npz"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        sig = rcl.compute_input_signature(bin_p)
        csig = rcl.compute_input_content_sig(bin_p)
        sig["bin_mtime_ns"] += 5_000_000_000  # simulate cross-machine mtime difference
        meta_blob = {
            "ref_algo_version": opr.REF_ALGO_VERSION,
            "input_sig": sig,
            "input_content_sig": csig,
            "attachment_events": [],
            "detect_strap_shifts": True,
            "use_meta_bo_strict": False,
            "n_frames": n_frames,
            "dur_s": (n_frames - 1) * 0.005,
        }
        with zipfile.ZipFile(ref_path, "w", compression=zipfile.ZIP_STORED) as zf:
            with zf.open("__ref_algo_hash__.npy", "w") as f:
                npfmt.write_array(f, np.array(cur_hash), allow_pickle=False)
            with zf.open("__meta_json__.npy", "w") as f:
                npfmt.write_array(f, np.array(json.dumps(meta_blob)), allow_pickle=False)

        hit = rcl.resolve_existing_reference_cache_path(bin_p, sub_cache)
        assert hit == ref_path, f"Expected {opr.REF_ALGO_VERSION} hit for {uid} subdir, got {hit}"

        # 1-byte edit to meta.json must strictly invalidate the hit
        meta_p.write_text(json.dumps({"userId": uid, "finished": False}), encoding="utf-8")
        assert rcl.resolve_existing_reference_cache_path(bin_p, sub_cache) is None
