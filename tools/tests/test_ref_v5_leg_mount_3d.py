"""Tier 1 unit & synthetic regression suite for Offline Reference v5 (`ref_v5`).

Exact invariants tested:
  1. Zero-flexion hold (`Signal B2 NO-GO`): a 10 deg thigh/shin tilt with zero
     knee flexion holds exact 0.000000 deg (`obs_leg == 0.0`, `m_leg_deg == 0.0`,
     and `max|M - I| == 0.0`).
  2. Full 3D leg mounting recovery & trap immunity:
     a. Vector `w_rel` knee hinge + bilateral calm upright standing recovers a
        synthetic -9.0 deg right-thigh mounting roll (even under asymmetric shin
        wobble that biases scalar Seel EIV) while keeping `M` exact `SO(3)` and
        uncorrupted left leg near 0 deg.
     b. Single-leg contrapposto stance immunity: bilateral standing gate rejects
        asymmetric one-legged standing (`+6 deg` planted tilt while opposite knee
        is bent `22 deg`) with zero contrapposto roll bias.
     c. Screw-home tibial rotation immunity: coupled internal/external tibial
        rotation `gamma = 0.15 * phi` does NOT leak into common-mode thigh/shin
        roll.
  3. Mid-session physical strap-spin loosening & proportions cross-check exclusion:
     a. Explicit handling-window and automatic raw-board mid-session spin
        loosening in `offline_leg_mount_3d.py` tracks a +75 deg right-thigh spin
        cleanly while leaving the non-spun shin and opposite leg unperturbed.
     b. 3D-mount-invariant strap-spin detection and calibration-slice exclusion
        in `offline_proportions_crosscheck.py` catches a +70 deg mid-session
        thigh spin with zero false triggers on clean controls and excludes every
        harvested slice from spanning the spin window.
  4. `ref_v5` version, hash & cache lookup contract + repo hygiene:
     `REF_ALGO_VERSION == "ref_v5"`, `"offline_leg_mount_3d.py"` included in
     `_REF_HASH_SOURCE_FILES`, deterministic CRLF/LF-invariant 64-hex hash
     distinct from `ref_v4_4`/`ref_v4_3`, 1-byte sensitivity to
     `offline_leg_mount_3d.py`, `ref_cache_lookup.py` resolution rejecting stale
     `ref_v4_4` and resolving `ref_v5`, pure ASCII (`0` bytes > 127), zero
     `to_delete/` references, and `"torch" not in sys.modules`.

Execution tier & hardware headroom budget:
  - Tier 1 parallel-safe (`pytest -n auto --dist loadgroup`; zero shared mutable
    state, no markers, deterministic synthetic kinematics only).
  - CPU/RAM headroom budget: honors all 6 `*_NUM_THREADS=1` env vars, runs on
    lightweight 50 Hz synthetic arrays (< 100 MB peak RSS, < 5 s wall time).
"""
from __future__ import annotations

import ast
import json
import math
import os
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any
from unittest import mock

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import numpy as np
import pytest
import numpy.lib.format as npfmt
from scipy.spatial.transform import Rotation

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import offline_leg_mount_3d as olm3d  # noqa: E402
import offline_pose_reconstructor as opr  # noqa: E402
import offline_proportions_crosscheck as opc  # noqa: E402
import ref_cache_lookup as rcl  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight Synthetic Kinematics Builders
# ---------------------------------------------------------------------------

def _rx(rad: np.ndarray | float) -> np.ndarray:
    a = np.asarray(rad, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0
    R[..., 1, 1] = c
    R[..., 1, 2] = -s
    R[..., 2, 1] = s
    R[..., 2, 2] = c
    return R


def _ry(rad: np.ndarray | float) -> np.ndarray:
    a = np.asarray(rad, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3), dtype=np.float64)
    R[..., 0, 0] = c
    R[..., 0, 2] = s
    R[..., 1, 1] = 1.0
    R[..., 2, 0] = -s
    R[..., 2, 2] = c
    return R


def _rz(rad: np.ndarray | float) -> np.ndarray:
    a = np.asarray(rad, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3), dtype=np.float64)
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return R


def _make_leg_session(
    dur_s: float = 60.0,
    fs_hz: float = 50.0,
    *,
    R_true: np.ndarray | None = None,
    M_err: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Build a minimal synthetic session dict compatible with `solve_leg_mounting_3d`."""
    n = int(round(dur_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) / fs_hz
    dt = np.full(n, 1.0 / fs_hz, dtype=np.float64)

    if R_true is None:
        R_true = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    if M_err is None:
        M_err = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()

    R_aligned = np.einsum("nkij,nkjl->nkil", R_true, M_err)
    L_mount = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    R_raw = np.einsum("nkij,nklj->nkil", R_aligned, L_mount)

    sess: dict[str, Any] = {
        "n": n,
        "t": t,
        "dt": dt,
        "fs_hz": fs_hz,
        "fresh_raw": np.ones((n, 9), dtype=bool),
        "bad_global": np.zeros(n, dtype=bool),
        "slot_present": np.ones(9, dtype=bool),
        "rc": np.zeros(n, dtype=np.int32),
        "rc_segments": [{"s0": 0, "s1": n, "rc": 0, "reset_type": "start"}],
        "L_mount": L_mount,
        "r_raw": R_raw,
        "R_raw": R_raw,
        "R_meas_0": R_aligned.copy(),
        "raw": {
            "pause_tracking": np.zeros(n, dtype=bool),
        },
    }
    post_dead = np.zeros(n, dtype=bool)
    return sess, R_aligned, post_dead


def _walking_leg_trajectories(
    t: np.ndarray,
    walk_mask: np.ndarray,
    *,
    screw_home_ratio: float = 0.0,
    amp_deg: float = 42.0,
    freq_hz: float = 0.85,
) -> np.ndarray:
    """Generate clean alternating left/right walking leg rotations R_true (N, 9, 3, 3)."""
    n = len(t)
    R_true = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()

    # Smooth envelope so walk transitions never create artificial velocity spikes
    env = walk_mask.astype(np.float64)
    # 0.5 s boxcar smoothing of envelope
    win = max(1, int(round(0.5 / max(float(t[1] - t[0]), 1e-4))))
    if win > 1:
        ker = np.ones(win, dtype=np.float64) / win
        env = np.convolve(env, ker, mode="same")

    phase = 2.0 * np.pi * freq_hz * t
    # Left leg (3, 5) and Right leg (4, 6) out of phase
    th_pitch_l = np.radians(16.0) * np.sin(phase) * env
    phi_l = np.radians(amp_deg) * (0.5 * (1.0 - np.cos(phase))) * env
    th_pitch_r = np.radians(16.0) * np.sin(phase + np.pi) * env
    phi_r = np.radians(amp_deg) * (0.5 * (1.0 - np.cos(phase + np.pi))) * env

    R_lth = _rx(th_pitch_l)
    R_rth = _rx(th_pitch_r)
    R_lsh = np.einsum("nij,njk->nik", R_lth, _rx(-phi_l))
    R_rsh = np.einsum("nij,njk->nik", R_rth, _rx(-phi_r))

    if screw_home_ratio != 0.0:
        R_lsh = np.einsum("nij,njk->nik", R_lsh, _ry(screw_home_ratio * phi_l))
        R_rsh = np.einsum("nij,njk->nik", R_rsh, _ry(-screw_home_ratio * phi_r))

    R_true[:, 3] = R_lth
    R_true[:, 4] = R_rth
    R_true[:, 5] = R_lsh
    R_true[:, 6] = R_rsh
    return R_true


def _write_fake_slimebin(path: Path, n_frames: int = 40) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = struct.pack("<8sIIIQQ", b"SLIMEHR1", 1, 776, 0, 0, 0)
    recs = bytearray()
    for i in range(n_frames):
        recs.extend(struct.pack("<qqIi", i * 5_000_000, i * 5_000_000, 0, 0))
        recs.extend(b"\x00" * (776 - 24))
    path.write_bytes(hdr + bytes(recs))
    meta_p = path.with_suffix(".meta.json")
    meta_p.write_text(json.dumps({"userId": "nikki", "finished": True}), encoding="utf-8")
    return path


def _write_minimal_ref_npz(ref_path: Path, bin_p: Path, algo_ver: str, algo_hash: str) -> None:
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    sig = rcl.compute_input_signature(bin_p)
    csig = rcl.compute_input_content_sig(bin_p)
    sig["bin_mtime_ns"] += 3_000_000_000  # cross-machine mtime_ns jitter
    meta_blob = {
        "ref_algo_version": algo_ver,
        "input_sig": sig,
        "input_content_sig": csig,
        "attachment_events": [],
        "detect_strap_shifts": True,
        "use_meta_bo_strict": False,
        "n_frames": 40,
        "dur_s": 0.195,
    }
    with zipfile.ZipFile(ref_path, "w", compression=zipfile.ZIP_STORED) as zf:
        with zf.open("__ref_algo_hash__.npy", "w") as f:
            npfmt.write_array(f, np.array(algo_hash), allow_pickle=False)
        with zf.open("__meta_json__.npy", "w") as f:
            npfmt.write_array(f, np.array(json.dumps(meta_blob)), allow_pickle=False)


# ---------------------------------------------------------------------------
# Invariant 1: Zero-Flexion 10 deg Tilt Holds Exact 0.000000 deg
# ---------------------------------------------------------------------------

def test_zero_flexion_10deg_tilt_holds_exact_identity() -> None:
    """Zero-flexion 10 deg tilt must hold exact M = I (`max|M - I| == 0.0`, `obs_mount == 0.0`)."""
    dur_s = 30.0
    fs_hz = 50.0
    n = int(round(dur_s * fs_hz)) + 1
    M_err = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    # Inject 10 deg roll tilt on R_TH and -10 deg pitch tilt on L_TH with zero flexion
    M_err[:, 4] = _rz(np.radians(-10.0))
    M_err[:, 3] = _rx(np.radians(-10.0))
    M_err[:, 6] = _rz(np.radians(4.0))

    sess, R_aligned, post_dead = _make_leg_session(dur_s=dur_s, fs_hz=fs_hz, M_err=M_err)
    M_leg, m_leg_deg, obs_leg, shift_events, diag = olm3d.solve_leg_mounting_3d(
        sess,
        R_aligned,
        post_dead,
        detect_strap_shifts=True,
    )

    assert float(np.max(np.abs(obs_leg))) == 0.0, f"Expected exact 0 obs_mount, got {np.max(np.abs(obs_leg))}"
    assert float(np.max(np.abs(m_leg_deg))) == 0.0, f"Expected exact 0 twist, got {np.max(np.abs(m_leg_deg))}"
    eye_diff = float(np.max(np.abs(M_leg - np.eye(3, dtype=np.float64))))
    assert eye_diff == 0.0, f"Expected exact M == I, got max|M - I| = {eye_diff:.3e}"
    assert shift_events == []
    assert diag["left"]["iters"] == 0 and diag["right"]["iters"] == 0


# ---------------------------------------------------------------------------
# Invariant 2: -9 deg Roll Recovery, Contrapposto Immunity & Screw-Home Immunity
# ---------------------------------------------------------------------------

def test_vector_hinge_and_bilateral_standing_recovers_neg9deg_roll_with_shin_wobble() -> None:
    """Vector w_rel hinge + bilateral standing recovers -9 deg R_TH roll cleanly under shin wobble."""
    dur_s = 60.0
    fs_hz = 50.0
    n = int(round(dur_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) / fs_hz
    walk_mask = (t >= 15.0) & (t <= 45.0)
    R_true = _walking_leg_trajectories(t, walk_mask, amp_deg=44.0, freq_hz=0.85)

    # Inject true -9.0 deg roll error on R_TH and asymmetric 5 Hz shin wobble on R_SH
    # (asymmetric shin wobble inflates ||w_sh|| > ||w_th|| and biases scalar Seel EIV)
    M_err = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    M_err[:, 4] = _rz(np.radians(-9.0))
    rng = np.random.default_rng(20261218)
    wob_rsh = np.radians(1.2) * np.sin(2.0 * np.pi * 5.2 * t) * walk_mask
    wob_vec = np.column_stack([wob_rsh, 0.3 * wob_rsh, 0.6 * wob_rsh]) + rng.normal(0.0, np.radians(0.15), (n, 3))
    M_err[:, 6] = olm3d._so3_exp(wob_vec * walk_mask[:, None])

    sess, R_aligned, post_dead = _make_leg_session(dur_s=dur_s, fs_hz=fs_hz, R_true=R_true, M_err=M_err)
    M_leg, m_leg_deg, obs_leg, _, diag = olm3d.solve_leg_mounting_3d(
        sess,
        R_aligned,
        post_dead,
        detect_strap_shifts=False,
    )

    # 1. Exact SO(3) integrity everywhere
    ortho_err = float(np.max(np.abs(np.einsum("nkji,nkjl->nkil", M_leg, M_leg) - np.eye(3))))
    det_min = float(np.min(np.linalg.det(M_leg)))
    assert ortho_err < 1e-10 and det_min > 0.999999

    # 2. Observability is active (no ref_v4_4 starvation!)
    assert float(np.mean(obs_leg[:, 1])) > 0.25, f"R_TH obs_mount starved: {np.mean(obs_leg[:, 1]):.4f}"
    assert float(np.mean(obs_leg[:, 3])) > 0.25, f"R_SH obs_mount starved: {np.mean(obs_leg[:, 3]):.4f}"

    # 3. Right thigh recovers +9 deg roll correction (residual standing roll < 1.0 deg)
    R_corr_rth = np.einsum("nij,njk->nik", R_aligned[:, 4], M_leg[:, 4])
    R_corr_rsh = np.einsum("nij,njk->nik", R_aligned[:, 6], M_leg[:, 6])
    stand_idx = (t < 12.0) | (t > 48.0)
    rth_eul = Rotation.from_matrix(R_corr_rth[stand_idx]).as_euler("YXZ", degrees=True)
    rsh_eul = Rotation.from_matrix(R_corr_rsh[stand_idx]).as_euler("YXZ", degrees=True)
    rth_roll_res = float(np.median(rth_eul[:, 2]))
    rsh_roll_res = float(np.median(rsh_eul[:, 2]))
    assert abs(rth_roll_res) < 1.0, f"R_TH residual standing roll too large: {rth_roll_res:.2f} deg"
    assert abs(rsh_roll_res) < 1.0, f"R_SH residual standing roll too large: {rsh_roll_res:.2f} deg"
    assert abs(rth_roll_res - rsh_roll_res) < 0.75, f"R_TH-R_SH diff roll residual: {rth_roll_res - rsh_roll_res:.2f}"

    # 4. Uncorrupted left leg stays clean near 0 deg
    lth_eul = Rotation.from_matrix(M_leg[:, 3]).as_euler("YXZ", degrees=True)
    lsh_eul = Rotation.from_matrix(M_leg[:, 5]).as_euler("YXZ", degrees=True)
    assert float(np.max(np.abs(lth_eul[:, 2]))) < 1.0
    assert float(np.max(np.abs(lsh_eul[:, 2]))) < 1.0
    assert float(np.max(np.abs(m_leg_deg[:, 0]))) < 1.0
    assert diag["right"]["stand_s"] > 20.0


def test_bilateral_standing_gate_rejects_single_leg_contrapposto_bias() -> None:
    """Single-leg contrapposto (+6 deg tilt with opposite knee bent 22 deg) must not bias roll."""
    dur_s = 60.0
    fs_hz = 50.0
    n = int(round(dur_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) / fs_hz

    walk_mask = (t >= 18.0) & (t <= 42.0)
    R_true = _walking_leg_trajectories(t, walk_mask, amp_deg=42.0, freq_hz=0.85)

    # During all non-walk intervals, pose single-leg contrapposto:
    # Right leg planted straight with +6 deg hip-drop roll, Left knee bent 22 deg resting
    contra = ~walk_mask
    R_true[contra, 4] = _rz(np.radians(6.0))
    R_true[contra, 6] = _rz(np.radians(6.0))
    R_true[contra, 3] = _rx(np.radians(10.0))
    R_true[contra, 5] = _rx(np.radians(-12.0))  # 22 deg left knee flexion -> fails bilateral gate

    sess, R_aligned, post_dead = _make_leg_session(dur_s=dur_s, fs_hz=fs_hz, R_true=R_true)
    M_leg, _, _, _, diag = olm3d.solve_leg_mounting_3d(
        sess,
        R_aligned,
        post_dead,
        detect_strap_shifts=False,
    )

    # Bilateral gate must reject contrapposto standing frames (zero planted-leg bias)
    assert float(diag["right"]["stand_s"]) < 0.5, f"Contrapposto leaked into stand_s: {diag['right']['stand_s']:.2f}"
    rth_roll = Rotation.from_matrix(M_leg[:, 4]).as_euler("YXZ", degrees=True)[:, 2]
    rsh_roll = Rotation.from_matrix(M_leg[:, 6]).as_euler("YXZ", degrees=True)[:, 2]
    assert float(np.max(np.abs(rth_roll))) < 0.8, f"Contrapposto biased R_TH roll: {np.max(np.abs(rth_roll)):.2f} deg"
    assert float(np.max(np.abs(rsh_roll))) < 0.8, f"Contrapposto biased R_SH roll: {np.max(np.abs(rsh_roll)):.2f} deg"


def test_screw_home_tibial_rotation_zero_leakage_into_common_mode_roll() -> None:
    """Coupled biological tibial screw-home rotation (0.15 * phi) must not leak into common-mode roll."""
    dur_s = 50.0
    fs_hz = 50.0
    n = int(round(dur_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) / fs_hz

    # Pure walking flexion across whole clip (no standing frames -> isolates Obs A2 + Obs B)
    walk_mask = np.ones(n, dtype=bool)
    R_true = _walking_leg_trajectories(
        t,
        walk_mask,
        screw_home_ratio=0.15,  # ~6.3 deg tibial twist at 42 deg flexion (~4x biological 1.5 deg)
        amp_deg=42.0,
        freq_hz=0.85,
    )

    sess, R_aligned, post_dead = _make_leg_session(dur_s=dur_s, fs_hz=fs_hz, R_true=R_true)
    M_leg, _, obs_leg, _, _ = olm3d.solve_leg_mounting_3d(
        sess,
        R_aligned,
        post_dead,
        detect_strap_shifts=False,
    )

    assert float(np.mean(obs_leg[:, 0])) > 0.35 and float(np.mean(obs_leg[:, 1])) > 0.35
    for th, sh in ((3, 5), (4, 6)):
        roll_th = Rotation.from_matrix(M_leg[:, th]).as_euler("YXZ", degrees=True)[:, 2]
        roll_sh = Rotation.from_matrix(M_leg[:, sh]).as_euler("YXZ", degrees=True)[:, 2]
        common_mode = 0.5 * (roll_th + roll_sh)
        # Differential projection in Obs A2/B prevents 1/(1 - cos(phi)) common-mode roll blowup
        # (unprojected 6.3 deg screw-home would blow up > 15 deg; asymmetric th/sh identity prior keeps < 0.5 deg)
        assert float(np.max(np.abs(common_mode))) < 0.5, (
            f"Screw-home leaked into common-mode roll ({th},{sh}): {np.max(np.abs(common_mode)):.2f} deg"
        )
        assert float(np.max(np.abs(roll_th))) < 1.2
        assert float(np.max(np.abs(roll_sh))) < 1.2


# ---------------------------------------------------------------------------
# Invariant 3: Mid-Session Spin Loosening & Proportions Cross-Check Exclusion
# ---------------------------------------------------------------------------

def test_mid_session_spin_loosening_tracks_right_thigh_only() -> None:
    """Mid-session +75 deg right-thigh spin loosens ONLY R_TH across the changepoint."""
    dur_s = 70.0
    fs_hz = 50.0
    n = int(round(dur_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) / fs_hz

    walk_mask = ((t >= 3.0) & (t <= 30.0)) | ((t >= 40.0) & (t <= 67.0))
    R_true = _walking_leg_trajectories(t, walk_mask, amp_deg=44.0, freq_hz=0.85)

    # Smooth physical +75 deg axial spin of R_TH strap over [33.0, 36.0] s
    spin_frac = np.clip((t - 33.0) / 3.0, 0.0, 1.0)
    spin_rad = np.radians(75.0) * spin_frac
    M_err = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    M_err[:, 4] = _ry(spin_rad)

    sess, R_aligned, post_dead = _make_leg_session(dur_s=dur_s, fs_hz=fs_hz, R_true=R_true, M_err=M_err)
    att_events = [{"tracker": "R_TH", "start_s": 32.5, "end_s": 36.5}]

    M_leg, m_leg_deg, obs_leg, _, _ = olm3d.solve_leg_mounting_3d(
        sess,
        R_aligned,
        post_dead,
        attachment_events=att_events,
        detect_strap_shifts=True,
    )

    pre = (t >= 6.0) & (t <= 28.0)
    post = (t >= 42.0) & (t <= 64.0)

    # Pre-spin R_TH stays near 0 deg; post-spin R_TH tracks +75 deg (M_rth = Ry(-75 deg))
    pre_rth = float(np.median(m_leg_deg[pre, 1]))
    post_rth = float(np.median(m_leg_deg[post, 1]))
    assert abs(pre_rth) < 2.0, f"Pre-spin R_TH twist drifted: {pre_rth:.2f} deg"
    assert abs(post_rth - 75.0) < 3.0, f"Post-spin R_TH twist missed +75 deg: {post_rth:.2f} deg"

    # Non-spun R_SH, L_TH, L_SH stay cleanly unperturbed
    assert float(np.max(np.abs(m_leg_deg[post, 3]))) < 2.0, "Non-spun R_SH perturbed by R_TH spin"
    assert float(np.max(np.abs(m_leg_deg[post, 0]))) < 2.0, "Non-spun L_TH perturbed by R_TH spin"
    assert float(np.max(np.abs(m_leg_deg[post, 2]))) < 2.0, "Non-spun L_SH perturbed by R_TH spin"
    # Handling window masks obs_leg to 0 during physical touch
    in_touch = (t >= 32.6) & (t <= 36.4)
    assert float(np.max(obs_leg[in_touch, 1])) == 0.0
    assert float(np.mean(obs_leg[post, 1])) > 0.30


def _make_synthetic_proportions_rec(
    dur_s: float = 120.0,
    fs_hz: float = 50.0,
    *,
    inject_spin: bool = False,
) -> dict[str, Any]:
    """Build synthetic rec_data with deep squats in [10..38 s] and [78..106 s], optional R_TH spin at [55..58 s]."""
    n = int(round(dur_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) / fs_hz

    # Three deep upright squats in each window (drop 0.48 m, chest pitch 35 deg, thigh pitch 65 deg)
    squat_centers = (14.0, 22.0, 30.0, 82.0, 90.0, 98.0)
    s_env = np.zeros(n, dtype=np.float64)
    for tc in squat_centers:
        u = np.clip((t - (tc - 2.0)) / 4.0, 0.0, 1.0)
        pulse = np.sin(np.pi * u) ** 2
        pulse[(t < tc - 2.0) | (t > tc + 2.0)] = 0.0
        s_env = np.maximum(s_env, pulse)

    native_pos = np.zeros((n, 3, 3), dtype=np.float64)
    native_pos[:, 0, 1] = 1.62 - 0.48 * s_env  # HMD height
    native_pos[:, 1] = np.column_stack([-0.25 * np.ones(n), 1.05 - 0.35 * s_env, -0.25 * np.ones(n)])
    native_pos[:, 2] = np.column_stack([0.25 * np.ones(n), 1.05 - 0.35 * s_env, -0.25 * np.ones(n)])

    native_rot = np.zeros((n, 3, 4), dtype=np.float64)
    native_rot[:, :, 3] = 1.0  # identity xyzw
    native_connected = np.ones((n, 3), dtype=bool)

    imu_R = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    imu_R[:, 0] = _rx(np.radians(22.0) * s_env)  # HIP
    imu_R[:, 1] = _rx(np.radians(28.0) * s_env)  # WAIST
    imu_R[:, 2] = _rx(np.radians(36.0) * s_env)  # CHEST
    imu_R[:, 3] = _rx(np.radians(65.0) * s_env)  # L_TH
    imu_R[:, 4] = _rx(np.radians(65.0) * s_env)  # R_TH
    imu_R[:, 5] = _rx(np.radians(-22.0) * s_env)  # L_SH
    imu_R[:, 6] = _rx(np.radians(-22.0) * s_env)  # R_SH

    if inject_spin:
        # Sharp +70 deg R_TH strap spin in world yaw over [55.0, 58.0] s (while upright calm)
        spin_frac = np.clip((t - 55.0) / 3.0, 0.0, 1.0)
        imu_R[:, 4] = np.einsum("nij,njk->nik", _ry(np.radians(70.0) * spin_frac), imu_R[:, 4])

    imu_q = np.zeros((n, 9, 4), dtype=np.float64)
    for k in range(9):
        imu_q[:, k] = Rotation.from_matrix(imu_R[:, k]).as_quat()

    return {
        "t_s": t,
        "native_pos": native_pos,
        "native_rot": native_rot,
        "native_connected": native_connected,
        "imu_raw_rot": imu_q,
        "imu_connected": np.ones((n, 9), dtype=bool),
        "pause_tracking": np.zeros(n, dtype=bool),
    }


def test_proportions_crosscheck_detects_and_excludes_strap_spin_with_zero_false_alarms() -> None:
    """offline_proportions_crosscheck catches a +70 deg R_TH spin, excludes it from slices, and has 0 false triggers."""
    rec_clean = _make_synthetic_proportions_rec(inject_spin=False)
    harv_clean = opc.harvest_calibration_slices(rec_clean, auto_detect_strap_spins=True)
    assert harv_clean["detected_strap_spins"] == [], f"False spin alarm on clean clip: {harv_clean['detected_strap_spins']}"
    assert harv_clean["excitation_ok"] is True and len(harv_clean["slices"]) >= 1

    rec_spin = _make_synthetic_proportions_rec(inject_spin=True)
    harv_spin = opc.harvest_calibration_slices(rec_spin, auto_detect_strap_spins=True)
    spins = harv_spin["detected_strap_spins"]
    assert len(spins) >= 1, "Failed to detect synthetic +70 deg R_TH strap spin"
    rth_spins = [ev for ev in spins if ev["kind"] == "yaw_spin_R_TH-R_SH"]
    assert len(rth_spins) >= 1, f"Expected yaw_spin_R_TH-R_SH, got {spins}"
    assert max(float(ev["step_deg"]) for ev in rth_spins) >= 55.0
    assert harv_spin["excitation_ok"] is True and len(harv_spin["slices"]) >= 1

    # No harvested calibration slice may overlap the physical spin interval [55.0, 58.0] s
    for sl in harv_spin["slices"]:
        st0, st1 = float(sl["t0"]), float(sl["t1"])
        assert not (st0 < 58.0 and st1 > 55.0), f"Harvested slice [{st0:.1f}, {st1:.1f}] spans strap spin [55, 58] s"


# ---------------------------------------------------------------------------
# Invariant 4: REF_ALGO_VERSION, Hash Stability/Sensitivity, Cache Lookup & Hygiene
# ---------------------------------------------------------------------------

def test_ref_v5_version_hash_sensitivity_and_cache_lookup_contract(tmp_path: Path) -> None:
    """REF_ALGO_VERSION == ref_v5, LF/CRLF-safe hash tracks offline_leg_mount_3d.py, lookup resolves ref_v5."""
    assert opr.REF_ALGO_VERSION == "ref_v5"
    assert "offline_leg_mount_3d.py" in opr._REF_HASH_SOURCE_FILES
    for req_file in (
        "offline_pose_reconstructor.py",
        "arm_hmm_v4_4.py",
        "offline_attachment.py",
        "offline_knee_attachment.py",
        "offline_leg_mount_3d.py",
    ):
        assert req_file in opr._REF_HASH_SOURCE_FILES

    h_cur = opr.compute_ref_algo_hash()
    assert len(h_cur) == 64 and all(c in "0123456789abcdef" for c in h_cur)
    assert h_cur == opr.compute_ref_algo_hash() == opr._source_hash()
    assert not h_cur.startswith("03ee2324bf19"), "ref_v5 hash must be distinct from ref_v4_4"
    assert not h_cur.startswith("224af55e7e3f"), "ref_v5 hash must be distinct from ref_v4_3"

    # LF vs CRLF byte invariance across every hashed source file + etalon/user_proportions.json
    lf_tools = tmp_path / "lf" / "tools"
    crlf_tools = tmp_path / "crlf" / "tools"
    lf_tools.mkdir(parents=True)
    crlf_tools.mkdir(parents=True)
    for fname in opr._REF_HASH_SOURCE_FILES:
        norm = opr._normalize_source_bytes((TOOLS_DIR / fname).read_bytes())
        (lf_tools / fname).write_bytes(norm)
        (crlf_tools / fname).write_bytes(norm.replace(b"\n", b"\r\n"))
    upath = REPO_ROOT / "etalon" / "user_proportions.json"
    if upath.is_file():
        unorm = opr._normalize_source_bytes(upath.read_bytes())
        for root_dir, payload in ((lf_tools.parent, unorm), (crlf_tools.parent, unorm.replace(b"\n", b"\r\n"))):
            (root_dir / "etalon").mkdir(parents=True, exist_ok=True)
            (root_dir / "etalon" / "user_proportions.json").write_bytes(payload)

    assert opr._source_hash(lf_tools) == opr._source_hash(crlf_tools) == h_cur

    # 1-byte edit to offline_leg_mount_3d.py MUST change _source_hash()
    leg_copy = lf_tools / "offline_leg_mount_3d.py"
    leg_copy.write_bytes(leg_copy.read_bytes() + b"\n# sensitivity edit\n")
    assert opr._source_hash(lf_tools) != h_cur

    # ref_cache_lookup rejects stale ref_v4_4 and resolves ref_v5 cleanly (even under mtime_ns jitter)
    bin_p = _write_fake_slimebin(tmp_path / "rec_2026-12-18_000001.slimebin")
    cache_dir = tmp_path / "ref_cache"
    exp = opr.reference_cache_path(bin_p, cache_dir)
    assert exp.parent.parent.name == h_cur and exp.parent.parent.parent.name == "ref_v5"

    v44_fake = cache_dir / "ref_v4_4" / ("03ee2324bf19" + "0" * 52) / "aaaaaaaaaaaaaaaaaaaa" / (bin_p.stem + ".ref.npz")
    _write_minimal_ref_npz(v44_fake, bin_p, "ref_v4_4", "03ee2324bf19" + "0" * 52)
    assert rcl.resolve_existing_reference_cache_path(bin_p, cache_dir) is None

    v5_file = cache_dir / "ref_v5" / h_cur / "bbbbbbbbbbbbbbbbbbbb" / (bin_p.stem + ".ref.npz")
    _write_minimal_ref_npz(v5_file, bin_p, "ref_v5", h_cur)
    assert rcl.resolve_existing_reference_cache_path(bin_p, cache_dir) == v5_file


def test_ref_v5_promoted_files_pure_ascii_no_to_delete_and_no_torch() -> None:
    """All promoted/modified ref_v5 files are pure ASCII, free of to_delete/ imports, and do not import torch."""
    assert "torch" not in sys.modules
    paths = (
        TOOLS_DIR / "offline_leg_mount_3d.py",
        TOOLS_DIR / "offline_proportions_crosscheck.py",
        TOOLS_DIR / "offline_attachment.py",
        TOOLS_DIR / "offline_pose_reconstructor.py",
        Path(__file__).resolve(),
    )
    for p in paths:
        raw = p.read_bytes()
        bad = [b for b in raw if b > 127]
        assert not bad, f"Non-ASCII byte(s) found in {p}: {bad[:5]}"
    for p in (
        TOOLS_DIR / "offline_leg_mount_3d.py",
        TOOLS_DIR / "offline_proportions_crosscheck.py",
        TOOLS_DIR / "offline_attachment.py",
    ):
        txt = p.read_text(encoding="ascii")
        assert "to_delete" not in txt, f"Found scratch to_delete reference in production file {p}"
    # Verify zero AST imports or non-docstring code literals referencing to_delete in all 4 production modules
    for p in (
        TOOLS_DIR / "offline_leg_mount_3d.py",
        TOOLS_DIR / "offline_proportions_crosscheck.py",
        TOOLS_DIR / "offline_attachment.py",
        TOOLS_DIR / "offline_pose_reconstructor.py",
    ):
        tree = ast.parse(p.read_text(encoding="ascii"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "to_delete" not in alias.name, f"Scratch import in {p}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "to_delete" not in mod, f"Scratch import in {p}: {mod}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Skip module docstring check on offline_pose_reconstructor ("zero `to_delete/` imports")
                if node is getattr(tree.body[0], "value", None):
                    continue
                assert "to_delete" not in node.value, f"Scratch path literal in {p}: {node.value!r}"


# ---------------------------------------------------------------------------
# Post-Review Hardening & End-to-End Integration Tests
# ---------------------------------------------------------------------------

def test_end_to_end_reconstruct_reference_neg9deg_rth_roll_and_roundtrip(tmp_path: Path) -> None:
    """End-to-end reconstruct_reference recovers -9 deg R_TH roll across P1/P2 with 0 mm stretch and 0 torso tilt."""
    dur_s = 28.0
    fs = 50.0
    n = int(round(dur_s * fs))
    t_s = np.arange(n, dtype=np.float64) / fs

    # Bilateral calm standing on [0..6 s] and [22..28 s], clean walking flexion on [6..22 s]
    walk_mask = (t_s >= 6.0) & (t_s <= 22.0)
    R_true = _walking_leg_trajectories(t_s, walk_mask, amp_deg=42.0, freq_hz=0.85)
    # Include gentle 3 mm natural HMD sway so standing is never flagged as frozen HMD
    ph = np.column_stack([
        0.003 * np.sin(2.0 * math.pi * 0.31 * t_s) + 0.04 * np.sin(2.0 * math.pi * 0.45 * t_s) * walk_mask,
        1.60 + 0.002 * np.cos(2.0 * math.pi * 0.23 * t_s),
        0.003 * np.cos(2.0 * math.pi * 0.29 * t_s) + 0.04 * np.cos(2.0 * math.pi * 0.45 * t_s) * walk_mask,
    ])
    rh = _ry(0.01 * np.sin(2.0 * math.pi * 0.17 * t_s))

    # Realistic non-trivial PCB-to-bone mounting L_true so load_calibrated_session keeps native prior,
    # with -9.0 deg roll error baked into R_TH mounting gauge (R_adj[:, 4] = R_true[:, 4] @ Rz(-9 deg))
    env = np.convolve(walk_mask.astype(np.float64), np.ones(25, dtype=np.float64) / 25.0, mode="same")
    for k in (0, 1, 2, 7, 8):
        R_true[:, k] = (
            _rx(np.radians(4.0) * np.sin(2.0 * math.pi * 0.42 * t_s) * env)
            @ _rz(np.radians(3.0) * np.cos(2.0 * math.pi * 0.37 * t_s) * env)
        )
    R_adj = R_true.copy()
    R_adj[:, 4] = np.einsum("nij,jk->nik", R_true[:, 4], _rz(np.radians(-9.0)))
    # Compute physically consistent linear accelerations from FK bone centers (Newton's 2nd law)
    bo = dict(opr.DEFAULT_FULL_OFFSETS)
    fk_true = opr.build_full_skeleton_fk(ph, rh, R_true, bo, np.zeros((n, 8, 6), dtype=np.float64), r_spine=None)
    # Map each IMU slot 0..8 to its FK bone center (head_pos/tail_pos midpoint)
    # BONE_NAMES: 5=HIP, 4=WAIST, 3=CHEST, 6=L_THIGH, 7=R_THIGH, 8=L_SHIN, 9=R_SHIN, 12=L_UA, 13=R_UA
    fk_slot_idx = (5, 4, 3, 6, 7, 8, 9, 12, 13)
    dt_s = 1.0 / fs
    a_raw = np.zeros((n, 9, 3), dtype=np.float32)
    R_raw = np.empty_like(R_true)
    for k in range(9):
        psi_k = math.radians(-50.0 + 23.0 * k)
        L_k = _rx(np.radians(14.0 * ((-1) ** k))) @ _ry(np.radians(35.0 + 19.0 * k))
        R_raw[:, k] = np.einsum("ij,njm,lm->nil", _ry(-psi_k), R_true[:, k], L_k)
        b_idx = fk_slot_idx[k]
        p_mid = 0.5 * (fk_true["head_pos"][:, b_idx] + fk_true["tail_pos"][:, b_idx])
        v_mid = np.gradient(p_mid, dt_s, axis=0)
        a_w = np.gradient(v_mid, dt_s, axis=0)
        a_raw[:, k] = np.einsum("ij,nj->ni", _ry(-psi_k), a_w).astype(np.float32)

    q_raw = np.zeros((n, 9, 4), dtype=np.float32)
    q_adj = np.zeros((n, 9, 4), dtype=np.float32)
    for k in range(9):
        q_raw[:, k] = Rotation.from_matrix(R_raw[:, k]).as_quat().astype(np.float32)
        q_adj[:, k] = Rotation.from_matrix(R_adj[:, k]).as_quat().astype(np.float32)

    nat_pos = np.zeros((n, 3, 3), dtype=np.float32)
    nat_pos[:, 0] = ph.astype(np.float32)
    nat_rot = np.zeros((n, 3, 4), dtype=np.float32)
    nat_rot[:, :, 3] = 1.0
    nat_rot[:, 0] = Rotation.from_matrix(rh).as_quat().astype(np.float32)
    nat_conn = np.zeros((n, 3), dtype=np.uint8)
    nat_conn[:, 0] = 1

    fake_raw = {
        "n_frames": n,
        "t_s": t_s,
        "flags": np.zeros(n, dtype=np.uint32),
        "reset_counter": np.zeros(n, dtype=np.int32),
        "pause_tracking": np.zeros(n, dtype=np.uint8),
        "native_pos": nat_pos,
        "native_rot": nat_rot,
        "native_connected": nat_conn,
        "native_age_ms": np.zeros((n, 3), dtype=np.float32),
        "imu_raw_rot": q_raw,
        "imu_adj_rot": q_adj,
        "imu_lin_acc": a_raw,
        "imu_connected": np.ones((n, 9), dtype=np.uint8),
        "imu_age_ms": np.zeros((n, 9), dtype=np.float32),
        "pre_pos": np.zeros((n, 12, 3), dtype=np.float32),
        "post_pos": np.zeros((n, 12, 3), dtype=np.float32),
        "pip_deltas": np.zeros((n, 4, 3), dtype=np.float32),
        "meta": {"boneOffsets": dict(opr.DEFAULT_FULL_OFFSETS), "finished": True},
        "resets": [],
        "source_path": str(tmp_path / "synthetic_v5_e2e.slimebin"),
    }

    with (
        mock.patch.object(opr, "load_slimebin", return_value=fake_raw),
        mock.patch.object(opr, "detect_accel_polarity_faults", return_value={}),
    ):
        sess = opr.load_calibrated_session(fake_raw["source_path"])

    ref = opr.reconstruct_reference(sess, detect_strap_shifts=False, verbose=False, attachment_events=[])

    assert ref["ref_algo_version"] == "ref_v5"
    assert float(ref["max_bone_stretch_mm"]) < 1e-6
    assert np.all(np.isfinite(ref["R_imu_ref"]))
    assert np.all(np.isfinite(ref["L_mount_ref"]))
    assert np.all(np.isfinite(ref["R_meas_aligned"]))

    # The supported result must survive attachment recovery and export.
    # Both standing intervals and all software-aligned board mappings
    # are checked in the physical chart, including nontrivial board yaw.
    for held in (t_s < 4.5, t_s > 23.5):
        seq = ref["L_mount_ref"][held, 3:7]
        assert np.all(seq == seq[0])
    yaw = opr.rot_y_mat(ref["psi_seg_rad"][:, 3:7] + np.radians(ref["yaw_drift_deg"][:, 3:7]))
    mapped = yaw @ sess["r_raw"][:, 3:7] @ ref["L_mount_ref"][:, 3:7]
    np.testing.assert_allclose(mapped, ref["R_meas_aligned"][:, 3:7], atol=1e-6)

    # Both Pass 1 and Pass 2 recover +9 deg R_TH roll correction in Reference Inspector
    p1_rth_roll = float(np.median(ref["insp_p1_mount_deg"][:, 4, 2]))
    p2_rth_roll = float(np.median(ref["insp_p2_mount_deg"][:, 4, 2]))
    assert abs(p1_rth_roll - 9.0) < 1.5, f"Pass 1 R_TH roll missed +9 deg: {p1_rth_roll:.2f}"
    assert abs(p2_rth_roll - 9.0) < 1.5, f"Pass 2 R_TH roll missed +9 deg: {p2_rth_roll:.2f}"
    assert float(np.mean(ref["obs_mount"][:, 4])) > 0.25

    # Final standing R_TH orientation is straightened near 0 deg roll
    stand_idx = (t_s < 4.5) | (t_s > 23.5)
    rth_stand_roll = float(np.median(Rotation.from_matrix(ref["R_imu_ref"][stand_idx, 4]).as_euler("YXZ", degrees=True)[:, 2]))
    assert abs(rth_stand_roll) < 1.5, f"Final standing R_TH roll residual too large: {rth_stand_roll:.2f}"

    # Torso pitch/roll (0..2) stays locked at exact 0.0 deg (fit_torso_tilt=False)
    torso_pr_max = float(np.max(np.abs(ref["insp_p2_mount_deg"][:, :3, 1:])))
    assert torso_pr_max < 1e-3, f"Torso pitch/roll leaked: {torso_pr_max:.4f} deg"

    # Full .ref.npz save + load roundtrip preserves ref_v5 payload
    bin_file = _write_fake_slimebin(tmp_path / "synthetic_v5_e2e.slimebin")
    npz_path = tmp_path / "synthetic_v5_e2e.ref.npz"
    opr._save_reference_npz(npz_path, ref, bin_file, strict_bo=False)
    loaded = opr._try_load_reference_npz(
        npz_path,
        bin_file,
        expected_hash=opr.compute_ref_algo_hash(),
        strict_bo=False,
        detect_strap_shifts=False,
    )
    assert loaded is not None
    assert loaded["ref_algo_version"] == "ref_v5"
    np.testing.assert_allclose(loaded["R_imu_ref"], ref["R_imu_ref"], atol=1e-5)
    np.testing.assert_allclose(loaded["L_mount_ref"], ref["L_mount_ref"], atol=1e-5)


def test_blind_mid_session_spin_loosening_without_attachment_events() -> None:
    """Blind detect_strap_shifts=True (attachment_events=None) detects and loosens a +75 deg R_TH spin."""
    dur_s = 70.0
    fs_hz = 50.0
    n = int(round(dur_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) / fs_hz

    walk_mask = ((t >= 3.0) & (t <= 30.0)) | ((t >= 40.0) & (t <= 67.0))
    R_true = _walking_leg_trajectories(t, walk_mask, amp_deg=44.0, freq_hz=0.85)

    # Physical +75 deg axial spin of R_TH strap over [33.0, 35.0] s (NO manual attachment_events!)
    spin_frac = np.clip((t - 33.0) / 2.0, 0.0, 1.0)
    spin_rad = np.radians(75.0) * spin_frac
    M_err = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    M_err[:, 4] = _ry(spin_rad)

    sess, R_aligned, post_dead = _make_leg_session(dur_s=dur_s, fs_hz=fs_hz, R_true=R_true, M_err=M_err)
    _, m_leg_deg, _, shift_events, diag = olm3d.solve_leg_mounting_3d(
        sess,
        R_aligned,
        post_dead,
        attachment_events=None,
        detect_strap_shifts=True,
    )

    assert len(diag["knee_spin_events"]) >= 1, "Blind infer_knee_twists failed to detect +75 deg R_TH spin"
    assert len(shift_events) >= 1
    pre = (t >= 6.0) & (t <= 28.0)
    post = (t >= 42.0) & (t <= 64.0)
    assert abs(float(np.median(m_leg_deg[pre, 1]))) < 2.5
    assert abs(float(np.median(m_leg_deg[post, 1])) - 75.0) < 4.0
    # Non-spun shin & opposite leg remain unperturbed
    assert float(np.max(np.abs(m_leg_deg[post, 3]))) < 2.0
    assert float(np.max(np.abs(m_leg_deg[post, 0]))) < 2.0
    assert float(np.max(np.abs(m_leg_deg[post, 2]))) < 2.0


def test_nan_frames_so3_log_pi_tridiag_fallback_and_110deg_global_basin() -> None:
    """Verify _so3_log near pi, singular/NaN tridiag fallback, NaN-frame safety, and +110 deg global basin."""
    # 1. _so3_log exact near pi (must NOT collapse to 0!)
    for ax in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.8, 0.0]):
        v = np.asarray(ax, dtype=np.float64)
        for ang in (math.pi - 2e-3, math.pi):
            R_pi = olm3d._so3_exp(v * ang)
            w_log = olm3d._so3_log(R_pi)
            assert abs(float(np.linalg.norm(w_log)) - ang) < 1e-9, f"_so3_log collapsed near pi: {w_log}"
            np.testing.assert_allclose(olm3d._so3_exp(w_log), R_pi, atol=1e-9)

    # 2. _solve_block_tridiag_6 fails safe with zeros on NaN or singular blocks
    diag_nan = np.full((3, 6, 6), np.nan)
    off_z = np.zeros((2, 6, 6))
    rhs_1 = np.ones((3, 6))
    np.testing.assert_array_equal(olm3d._solve_block_tridiag_6(diag_nan, off_z, rhs_1), np.zeros((3, 6)))
    diag_sing = np.zeros((3, 6, 6))
    np.testing.assert_array_equal(olm3d._solve_block_tridiag_6(diag_sing, off_z, rhs_1), np.zeros((3, 6)))

    # 3. NaN rotations/weights on invalid frames never contaminate output
    dur_s = 50.0
    fs_hz = 50.0
    n = int(round(dur_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) / fs_hz
    walk_mask = (t >= 12.0) & (t <= 38.0)
    R_true = _walking_leg_trajectories(t, walk_mask, amp_deg=44.0, freq_hz=0.85)
    M_err = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    M_err[:, 4] = _rz(np.radians(-9.0))
    sess, R_aligned, post_dead = _make_leg_session(dur_s=dur_s, fs_hz=fs_hz, R_true=R_true, M_err=M_err)
    # Inject NaNs on invalid/bad frames (must never trigger 0.0 * NaN!)
    R_aligned[200:240, 4] = np.nan
    R_aligned[600:615, 0] = np.nan
    sess["fresh_raw"][200:240, 4] = False
    sess["bad_global"][600:615] = True
    w_dcs = np.ones((n, 9), dtype=np.float64)
    w_dcs[200:240, 4] = np.nan
    M_leg, m_leg_deg, obs_leg, _, _ = olm3d.solve_leg_mounting_3d(
        sess, R_aligned, post_dead, w_dcs=w_dcs, detect_strap_shifts=False
    )
    assert np.all(np.isfinite(M_leg)) and np.all(np.isfinite(m_leg_deg)) and np.all(np.isfinite(obs_leg))
    stand_ok = ((t < 8.0) | (t > 42.0)) & sess["fresh_raw"][:, 4] & (~sess["bad_global"])
    rth_roll_res = float(
        np.median(
            Rotation.from_matrix(np.einsum("nij,njk->nik", R_aligned[stand_ok, 4], M_leg[stand_ok, 4])).as_euler(
                "YXZ", degrees=True
            )[:, 2]
        )
    )
    assert abs(rth_roll_res) < 1.2, f"NaN invalid frames corrupted R_TH recovery: {rth_roll_res:.2f} deg"

    # 4. +110 deg initial twist converges globally to +110 deg (NOT antipodal -70 deg basin!)
    M_err_110 = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    M_err_110[:, 4] = _ry(np.radians(110.0))
    sess110, R_al_110, pd_110 = _make_leg_session(dur_s=dur_s, fs_hz=fs_hz, R_true=R_true, M_err=M_err_110)
    _, m_deg_110, _, _, _ = olm3d.solve_leg_mounting_3d(sess110, R_al_110, pd_110, detect_strap_shifts=False)
    rth_tw_110 = float(np.median(m_deg_110[:, 1]))
    assert abs(rth_tw_110 - 110.0) < 3.0, f"+110 deg twist fell into wrong basin: got {rth_tw_110:.2f} deg"


def test_proportions_crosscheck_aggregate_mode_a_and_mode_b_contracts() -> None:
    """Test Mode A verify/mismatch/bad-floor, Mode B recovery/fallback, 6T arm skip, and hipLength conservation."""
    canon = {
        "eyeHeightCm": 161.5,
        "boneOffsets": {
            "headShift": 0.11,
            "neckLength": 0.08,
            "upperChestLength": 0.16,
            "chestLength": 0.18,
            "waistLength": 0.24,
            "hipLength": 0.04,
            "hipsWidth": 0.26,
            "upperLegLength": 0.42,
            "lowerLegLength": 0.495,
            "shouldersDistance": 0.10,
            "shouldersWidth": 0.34,
            "upperArmLength": 0.31,
            "lowerArmLength": 0.26,
        },
    }

    def _mk_slice(
        *,
        ul_cm: float = 42.1,
        ll_cm: float = 49.4,
        eye_cm: float = 161.6,
        floor_off: float = -0.3,
        z_floor: float = 0.2,
        floor_mis: bool = False,
        hip_cm: float = 6.0,
        waist_cm: float = 22.0,
        hip_gamma: float = 0.01,
        arm_solved: bool = True,
    ) -> dict[str, Any]:
        return {
            "label": "s1",
            "t0": 0.0,
            "t1": 60.0,
            "solved": True,
            "eye_height_cm": eye_cm,
            "floor_mismatch_detected": floor_mis,
            "raw_floor_offset_cm": floor_off,
            "z_floor": z_floor,
            "arm_rms_cm": 1.4 if arm_solved else 0.0,
            "arm_frames": 400 if arm_solved else 0,
            "bones_cm": {
                "headShift": 11.0,
                "neckLength": 8.0,
                "upperChestLength": 16.0,
                "chestLength": 18.0,
                "waistLength": waist_cm,
                "hipLength": hip_cm,
                "torsoTotal": 16.0 + 18.0 + waist_cm,
                "upperLegLength": ul_cm,
                "lowerLegLength": ll_cm,
                "hipsWidth": 26.0,
                "shouldersDistance": 10.0,
                "shouldersWidth": 34.0,
                "upperArmLength": 31.1,
                "lowerArmLength": 26.1,
            },
            "bone_gamma": {
                "headShift": 0.4,
                "neckLength": 0.4,
                "upperChestLength": 0.5,
                "chestLength": 0.5,
                "waistLength": 0.5,
                "hipLength": hip_gamma,
                "upperLegLength": 0.85,
                "lowerLegLength": 0.85,
                "hipsWidth": 0.6,
                "upperArmLength": 0.7 if arm_solved else 0.0,
                "lowerArmLength": 0.7 if arm_solved else 0.0,
            },
            "bone_sigma_cm": {"upperArmLength": 0.8, "lowerArmLength": 0.8},
            "polarity_faults": [],
        }

    harv_9t = {"has_9t_arms": True, "has_hands": True, "h_stand_m": 1.62, "slices": [{"t0": 0.0, "t1": 60.0}]}
    harv_6t = {"has_9t_arms": False, "has_hands": False, "h_stand_m": 1.62, "slices": [{"t0": 0.0, "t1": 60.0}]}

    # 1. Mode A VERIFIED_MATCH + Mode B RECOVERED_OK + hipLength conservation (waist+hip = 28 cm -> 24 + 4 cm)
    ev_ok = opc.aggregate_and_evaluate(harv_9t, [_mk_slice()], meta=None, canonical_profile=canon)
    assert ev_ok["mode_a"]["verdict"] == "VERIFIED_MATCH"
    assert ev_ok["mode_b"]["status"] == "RECOVERED_OK"
    bo_ok = ev_ok["mode_b"]["boneOffsets"]
    assert abs(bo_ok["hipLength"] - 0.04) < 1e-6
    assert abs((bo_ok["waistLength"] + bo_ok["hipLength"]) - 0.28) < 1e-4

    # 2. Mode A wrong-user mismatch flagged
    ev_mis = opc.aggregate_and_evaluate(
        harv_9t, [_mk_slice(ul_cm=48.0, ll_cm=55.0, eye_cm=173.0)], meta=None, canonical_profile=canon
    )
    assert ev_mis["mode_a"]["verdict"] == "MISMATCH_OR_BAD_FLOOR_FLAGGED"

    # 3. Mode A bad-floor flagged & Mode B RECOVERED_FLOOR_FREE even when bones match
    ev_flr = opc.aggregate_and_evaluate(
        harv_9t, [_mk_slice(floor_off=22.0, z_floor=4.5, floor_mis=True)], meta=None, canonical_profile=canon
    )
    assert ev_flr["mode_a"]["verdict"] == "MISMATCH_OR_BAD_FLOOR_FLAGGED"
    assert ev_flr["mode_a"]["floor_mismatch"] is True
    assert ev_flr["mode_b"]["status"] == "RECOVERED_FLOOR_FREE"

    # 4. 6T arm skipping in Mode A & meta arm preservation in Mode B
    meta_6t = {"boneOffsets": {"upperArmLength": 0.295, "lowerArmLength": 0.245, "upperLegLength": 0.42}}
    ev_6t = opc.aggregate_and_evaluate(
        harv_6t, [_mk_slice(arm_solved=False)], meta=meta_6t, canonical_profile=canon
    )
    assert ev_6t["mode_a"]["verdict"] == "VERIFIED_MATCH"
    assert ev_6t["mode_a"]["per_bone_cm"]["upperArmLength"]["status"] == "SKIPPED_NO_ARM_SOLVE"
    assert abs(ev_6t["mode_b"]["boneOffsets"]["upperArmLength"] - 0.295) < 1e-4

    # 5. Low-excitation Mode A skip & Mode B meta/default fallback
    ev_low_meta = opc.aggregate_and_evaluate(harv_9t, [], meta=meta_6t, canonical_profile=canon)
    assert ev_low_meta["mode_a"]["verdict"] == "LOW_EXCITATION_SKIP"
    assert ev_low_meta["mode_b"]["status"] == "FALLBACK_META_LOW_EXCITATION"
    ev_low_def = opc.aggregate_and_evaluate(harv_9t, [], meta=None, canonical_profile=canon)
    assert ev_low_def["mode_b"]["status"] == "FALLBACK_DEFAULT_LOW_EXCITATION"


def test_proportions_crosscheck_posture_rejections_spin_bracketing_and_fault_resilience() -> None:
    """Reject sit/kneel/lie/stairs, bracket in-bin spins, drop spin-bracketed bouts, and survive NaN/zero-quat."""
    fs = 50.0
    dur_s = 100.0
    n = int(round(dur_s * fs)) + 1
    t = np.arange(n, dtype=np.float64) / fs

    def _base_rec() -> tuple[dict[str, Any], np.ndarray]:
        native_pos = np.zeros((n, 3, 3), dtype=np.float64)
        native_pos[:, 0, 1] = 1.62
        native_pos[:, 1] = np.column_stack([-0.25 * np.ones(n), 1.05 * np.ones(n), -0.25 * np.ones(n)])
        native_pos[:, 2] = np.column_stack([0.25 * np.ones(n), 1.05 * np.ones(n), -0.25 * np.ones(n)])
        native_rot = np.zeros((n, 3, 4), dtype=np.float64)
        native_rot[:, :, 3] = 1.0
        imu_R = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
        rec = {
            "t_s": t,
            "native_pos": native_pos,
            "native_rot": native_rot,
            "native_connected": np.ones((n, 3), dtype=bool),
            "imu_connected": np.ones((n, 9), dtype=bool),
            "pause_tracking": np.zeros(n, dtype=bool),
        }
        return rec, imu_R

    def _finalize(rec: dict[str, Any], imu_R: np.ndarray) -> dict[str, Any]:
        q = np.zeros((n, 9, 4), dtype=np.float64)
        for k in range(9):
            q[:, k] = Rotation.from_matrix(imu_R[:, k]).as_quat()
        rec["imu_raw_rot"] = q
        return rec

    # 1. Posture rejections: sitting, kneeling, lying, and stairs/floor-drop must yield excitation_ok == False
    for mode in ("sit", "kneel", "lie", "stairs"):
        rec, imu_R = _base_rec()
        act = (t >= 20.0) & (t <= 60.0)
        if mode == "sit":
            rec["native_pos"][act, 0, 1] = 1.18
            imu_R[act, 3] = _rx(np.radians(88.0))
            imu_R[act, 4] = _rx(np.radians(88.0))
        elif mode == "kneel":
            rec["native_pos"][act, 0, 1] = 1.10
            imu_R[act, 5] = _rx(np.radians(-82.0))
            imu_R[act, 6] = _rx(np.radians(-82.0))
        elif mode == "lie":
            rec["native_pos"][act, 0, 1] = 0.45
            for k in (0, 1, 2, 3, 4, 5, 6):
                imu_R[act, k] = _rx(np.radians(102.0))
        elif mode == "stairs":
            rec["native_pos"][act, 0, 1] = 1.20  # 0.42 m drop with upright torso/legs -> stairs
        harv = opc.harvest_calibration_slices(_finalize(rec, imu_R), auto_detect_strap_spins=False)
        assert harv["excitation_ok"] is False, f"Posture {mode} was falsely accepted: {harv['slices']}"

    # 2. In-bin spin boundary [54.3, 56.3] s (inside one 3 s bin [54, 57)) must be bracketed & excluded
    rec_inbin = _make_synthetic_proportions_rec(inject_spin=False)
    tb = rec_inbin["t_s"]
    R_rth = Rotation.from_quat(rec_inbin["imu_raw_rot"][:, 4]).as_matrix()
    spin_inbin = np.radians(70.0) * np.clip((tb - 54.3) / 2.0, 0.0, 1.0)
    R_rth = np.einsum("nij,njk->nik", _ry(spin_inbin), R_rth)
    rec_inbin["imu_raw_rot"][:, 4] = Rotation.from_matrix(R_rth).as_quat()
    harv_inbin = opc.harvest_calibration_slices(rec_inbin, auto_detect_strap_spins=True)
    assert len(harv_inbin["detected_strap_spins"]) >= 1
    assert any(float(ev["t0"]) <= 54.3 and float(ev["t1"]) >= 56.3 for ev in harv_inbin["detected_strap_spins"]), (
        f"In-bin spin [54.3, 56.3] not fully bracketed: {harv_inbin['detected_strap_spins']}"
    )
    for sl in harv_inbin["slices"]:
        assert not (float(sl["t0"]) < 56.3 and float(sl["t1"]) > 54.3)

    # 3. Bracketed-spin _enclosing_clean drop: bout at [16..20 s] trapped between spins [10..12 s] & [24..26 s]
    rec_trap = _make_synthetic_proportions_rec(dur_s=40.0, inject_spin=False)
    harv_trap = opc.harvest_calibration_slices(
        rec_trap,
        exclude_intervals=[(10.0, 12.0), (24.0, 26.0), (28.0, 39.0)],
        auto_detect_strap_spins=False,
    )
    for sl in harv_trap["slices"]:
        assert not (float(sl["t0"]) < 12.0 and float(sl["t1"]) > 10.0)
        assert not (float(sl["t0"]) < 26.0 and float(sl["t1"]) > 24.0)

    # 4. Zero-quat & NaN-arm/HMD fault resilience (no crash, finite score, no min(1.0, NaN)==1.0 inflation)
    rec_fault = _make_synthetic_proportions_rec(inject_spin=False)
    rec_fault["imu_raw_rot"][50:70, 4] = 0.0  # zero-norm quat on core tracker
    rec_fault["native_pos"][80:90, 0] = np.nan  # NaN HMD position
    rec_fault["imu_raw_rot"][:, 7:9] = np.nan  # NaN arm IMUs throughout
    rec_fault["native_pos"][:, 1:3] = np.nan  # NaN hand controllers throughout
    harv_fault = opc.harvest_calibration_slices(rec_fault, auto_detect_strap_spins=True)
    assert harv_fault["excitation_ok"] is True and len(harv_fault["slices"]) >= 1
    for sl in harv_fault["slices"]:
        assert math.isfinite(float(sl["score"])) and float(sl["score"]) > 0.0
        assert float(sl["arm_ua_p90_deg"]) == 0.0
        assert float(sl["arm_hand_span_m"]) == 0.0


def test_proportions_crosscheck_guess_user_for_path_parity() -> None:
    """_guess_user_for_path matches _identify_recording_user: meta wins, repo-relative safe, no OS-home leaks."""
    assert opc._guess_user_for_path("sessions_highrate/rec_2026-12-18_083107.slimebin") == "nikki"
    assert opc._guess_user_for_path("sessions_users/user1/rec_foo.slimebin") == "user1"
    assert opc._guess_user_for_path("sessions_users/user2/rec_bar.slimebin") == "user2"
    assert opc._guess_user_for_path("arbitrary/user1_2026-12-02_060210.slimebin") == "user1"

    # meta["userId"] takes precedence over path
    assert opc._guess_user_for_path("external/rec_unknown.slimebin", meta={"userId": "user2"}) == "user2"

    # Never match OS home/user ancestors or bare external rec_* outside sessions_highrate/
    for non_user in (
        "/home/nikki/external/rec_2026-12-18_000001.slimebin",
        "C:/Users/nikki/Downloads/rec_2026-12-18_000001.slimebin",
        "/home/user1/tmp/sample.slimebin",
        "rec_2026-12-18_000001.slimebin",
        "external_captures/rec_2026-12-18_000001.slimebin",
    ):
        assert opc._guess_user_for_path(non_user) is None, f"False user match on {non_user}"



# Tier 1. Deterministic native-rate synthetic data. Each test uses one CPU
# thread and less than 0.5 GB including the Python interpreter and imports.


def test_joint_roll_holds_unsupported_bent_leg_and_null_directions() -> None:
    """A fixed bent knee, stale sample and software reset cannot spend a step."""
    fs = 150.0
    t = np.arange(int(fs * 90) + 1) / fs
    # The left knee stays still while the right continues flexing.
    R = np.broadcast_to(np.eye(3), (len(t), 9, 3, 3)).copy()
    phase = np.sin(2 * np.pi * t)
    for th, sh in ((3, 5), (4, 6)):
        active = ((t < 30) | (t > 60)) if th == 3 else np.ones(len(t), dtype=bool)
        elapsed = (np.minimum(t, 30) + np.maximum(t - 60, 0)) if th == 3 else t
        R[:, th] = _rx(np.radians(4 * phase * active)) @ _rz(np.radians(-elapsed / 12))
        R[:, sh] = _rx(np.radians(-30 - 9 * phase * active))
    sess, aligned, dead = _make_leg_session(90, fs, R_true=R)
    # Both faults fall between sampled timestamps during active flexion.
    stale = int(10 * fs) + 1
    reset = int(20 * fs) + 1
    sess["fresh_raw"][stale, 5] = False
    sess["rc"][reset:] += 1
    M = olm3d.solve_leg_mounting_3d(sess, aligned, dead, detect_strap_shifts=False)[0]
    gap = (t > 31) & (t < 59)
    for k in (3, 5):
        assert np.all(M[gap, k] == M[gap, k][0])
        assert np.all(M[stale - 1:stale + 2, k] == M[stale, k])
        assert np.all(M[reset - 1:reset + 2, k] == M[reset, k])
    assert np.max(np.abs(M[gap, 4] - M[gap, 4][0])) > 1e-3
    assert np.max(np.abs(M[-1, 3] - M[0, 3])) > 1e-3
    for th, sh in ((3, 5), (4, 6)):
        pair = M[:, [th, sh]]
        d = olm3d._so3_log(pair[:-1].transpose(0, 1, 3, 2) @ pair[1:])
        assert np.max(np.abs(d[:, :, 0])) < 1e-12
        assert np.max(np.abs(d[:, 0, 2] + d[:, 1, 2])) < 1e-12


def _handled_session(multi_axis: bool):
    fs = 150.0
    t = np.arange(int(80 * fs) + 1) / fs
    walk = ((t > 4) & (t < 30)) | ((t > 42) & (t < 75))
    R = _walking_leg_trajectories(t, walk, freq_hz=0.85)
    f = np.clip((t - 34) / 3, 0, 1)
    # A pure physical spin about the shaft of an obliquely attached board
    # is different from a remount with a second, transverse component.
    turn = _ry(np.radians(70 * f))
    if multi_axis:
        R[:, 4] = R[:, 4] @ _rz(np.radians(7 * f**2)) @ turn
    else:
        R[:, 4] = R[:, 4] @ turn @ _rz(np.radians(-6.0))
    return _make_leg_session(80, fs, R_true=R)


def test_pure_turn_does_not_authorize_transverse_motion_on_tilted_board() -> None:
    """The delivered shaft direction must remain fixed on a pure physical spin."""
    sess, aligned, dead = _handled_session(False)
    M, _, _, events, _ = olm3d.solve_leg_mounting_3d(sess, aligned, dead)
    assert len(events) == 1 and events[0]["tracker"] == 4
    active = (sess["t"] >= 32) & (sess["t"] <= 39)
    during = M[active, 4]
    assert np.max(np.abs(during[:, :, 1] - during[0, :, 1])) < 1e-12
    assert np.all(M[active, 6] == M[active, 6][0])
    turn = np.degrees(olm3d._so3_log(during[0].T @ during[-1]))
    assert abs(turn[1] + 70) < 3


def test_remount_may_change_differential_once_without_moving_pitch_or_mate() -> None:
    """A corroborated multi-axis turn keeps the mate and the YXZ pitch gauge."""
    sess, aligned, dead = _handled_session(True)
    M, _, _, events, _ = olm3d.solve_leg_mounting_3d(sess, aligned, dead)
    assert len(events) == 1 and events[0]["tracker"] == 4
    active = (sess["t"] >= 32) & (sess["t"] <= 39)
    during = M[active, 4]
    assert np.max(np.abs(during[:, 1, 2] - during[0, 1, 2])) < 1e-12
    assert np.all(M[active, 6] == M[active, 6][0])
    euler = Rotation.from_matrix(during[[0, -1]]).as_euler("YXZ", degrees=True)
    assert abs(euler[1, 2] - euler[0, 2] + 7) < 1.0
    assert abs(euler[1, 0] - euler[0, 0] + 70) < 3

    # An unobserved, labeled handling interval cannot trigger any rotation.
    marker = [dict(tracker="R_TH", start_s=32.0, end_s=39.0)]
    held, _, _, events, _ = olm3d.solve_leg_mounting_3d(
        sess, aligned, dead, attachment_events=marker, detect_strap_shifts=False
    )
    assert not events
    assert np.all(held[active, 4] == held[active, 4][0])


def test_native_invalid_rotation_is_safe_on_and_between_detector_samples() -> None:
    """Reject an invalid detector window, never step across a malformed sample."""
    for offset in (0, 1):
        sess, aligned, dead = _handled_session(True)
        i = int(35.6 * 150) + offset
        sess["r_raw"][i, 4] = np.nan
        aligned[i, 4] = 0.0
        M, _, _, events, _ = olm3d.solve_leg_mounting_3d(sess, aligned, dead)
        assert np.isfinite(M).all()
        assert all(not a <= sess["t"][i] <= b for a, b in (e["window"] for e in events))
        for k in (4, 6):
            assert np.all(M[i - 1:i + 2, k] == M[i, k])


def test_sample_trajectory_jacobians_cover_flexion_and_reattachment() -> None:
    """The fitted observation and endpoint sensitivities match their actual paths."""
    picks = np.array([0, 3])
    f = np.array([0.0, 0.21, 0.72, 0.0])
    start = _rx(np.array([0.08, -0.02])) @ _rz(np.array([0.14, 0.01]))
    for remount in (False, True):
        basis = np.zeros((2, 6, 3))
        if remount:
            basis[0, 1, 0] = olm3d.STEP_LOOSE_TW_RAD
            basis[0, 2, 1] = olm3d.STEP_LOOSE_PR_RAD
        else:
            basis[0, (1, 4), (0, 1)] = 0.1
            basis[0, (2, 5), 2] = [0.07, -0.07]
        u = basis @ np.array([0.63, -0.26, 0.13])
        path, T, F = olm3d._path(start, picks, f, u, basis)
        for direction in np.eye(9):
            eps = 1e-6
            opening = start @ olm3d._so3_exp(eps * direction[:6].reshape(2, 3))
            du = basis @ direction[6:]
            trial = olm3d._path(opening, picks, f, u + eps * du, basis)[0]
            d = [olm3d._so3_log(m.transpose(0, 2, 1) @ n) / eps for m, n in zip(path, trial)]
            observed = np.column_stack(d)
            np.testing.assert_allclose(observed[:-1], T[:-1] @ direction, atol=1e-7)
            np.testing.assert_allclose(observed[-1], F[0] @ direction, atol=1e-7)


def test_reduced_chain_matches_dense_elimination_with_zero_and_partial_rank() -> None:
    """Data after a gap informs the same state, with no free increment in the gap."""
    rng = np.random.default_rng(42)
    K = 5
    rows = rng.normal(size=(K, 15, 9))
    H = rows.transpose(0, 2, 1) @ rows
    g = rng.normal(size=(K, 9))
    F = np.tile(np.eye(6, 9), (K, 1, 1))
    F[0, (1, 4), (6, 7)] = 0.35
    F[0, (2, 5), 8] = [0.15, -0.15]
    F[2, 1, 6] = 0.8
    controls = rng.normal(size=(K, 3))
    x0, step = olm3d._chain_step(H.copy(), g.copy(), F, controls)
    A = np.eye(6 + K * 3)
    lhs, rhs = np.zeros_like(A), np.zeros(len(A))
    D = A[:6]
    for k in range(K):
        J = np.vstack((D, A[6 + 3*k:9 + 3*k]))
        lhs += J.T @ H[k] @ J
        rhs += J.T @ g[k]
        D = F[k] @ J
    lhs[6:, 6:] += np.eye(3 * K)
    rhs[6:] -= controls.ravel()
    np.testing.assert_allclose(np.r_[x0, step.ravel()], np.linalg.solve(lhs, rhs), atol=1e-12)



@pytest.mark.parametrize("fault", ("paused_walk", "dead_walk", "bad_spin", "reset", "stale", "pause"))
def test_handling_needs_valid_motion_witnesses_and_a_clean_transition(fault) -> None:
    """Duplicated observations or a marker cannot authorize an unusable turn."""
    sess, aligned, dead = _handled_session(True)
    t = sess["t"]
    active = (t >= 32) & (t <= 39)
    i = int(35.6 * 150) + 1
    if fault == "paused_walk":
        sess["raw"]["pause_tracking"][~active] = True
    elif fault == "dead_walk":
        dead[~active] = True
    elif fault == "bad_spin":
        sess["bad_global"][i] = True
    elif fault == "reset":
        sess["rc"][i:] += 1
        sess["rc_segments"].append(dict(s0=i))
    elif fault == "stale":
        sess["fresh_raw"][i, 4] = False
    else:
        sess["raw"]["pause_tracking"][i] = True
    M, _, _, events, _ = olm3d.solve_leg_mounting_3d(sess, aligned, dead)
    assert not events, fault
    for k in (4, 6):
        assert np.all(M[active, k] == M[active, k][0]), fault


@pytest.mark.parametrize("detect", (False, True))
def test_native_fault_with_spin_detector_disabled_holds_and_masks_confidence(detect) -> None:
    """Both the stencil and instantaneous validity include off-grid corruption."""
    sess, aligned, dead = _handled_session(False)
    samples = (1501, 1801, 2101)
    aligned[samples[0], 4] = 0.0
    aligned[samples[1], 4] *= -1.0
    sess["r_raw"][samples[2], 4] = np.nan
    M, _, confidence, _, _ = olm3d.solve_leg_mounting_3d(
        sess, aligned, dead, detect_strap_shifts=detect
    )
    for i in samples:
        assert confidence[i, 1] == 0
        for k in (4, 6):
            assert np.all(M[i - 1:i + 2, k] == M[i, k])


@pytest.mark.parametrize("amplitude, frequency", ((0.0, 0), (0.01, 0), (0.05, 8), (0.2, 2)))
def test_pure_turn_rejects_spurious_second_axis_from_rounding_and_wobble(amplitude, frequency) -> None:
    """High angular speed from vibration need not imply a changed tilt."""
    sess, aligned, dead = _handled_session(False)
    t = sess["t"]
    active = (t >= 32) & (t <= 39)
    if amplitude == 0.0:
        sess["r_raw"] = sess["r_raw"].astype(np.float32).astype(float)
        aligned = aligned.astype(np.float32).astype(float)
    for k, scale in ((4, 1.0), (6, 0.25)):
        signal = (np.sin(2 * np.pi * t * frequency) if frequency else
                  np.random.default_rng(k).normal(size=len(t)))
        shake = _rx(np.radians(amplitude * scale) * signal * active)
        sess["r_raw"][:, k] = shake @ sess["r_raw"][:, k]
        aligned[:, k] = shake @ aligned[:, k]
    M, _, _, events, _ = olm3d.solve_leg_mounting_3d(sess, aligned, dead)
    assert len(events) == 1
    axis = M[active, 4, :, 1]
    assert np.max(np.abs(axis - axis[0])) < 1e-12


def test_final_knee_fallback_and_anchors_are_anatomical() -> None:
    """A provisional tilt must not rotate a two-link fallback or alter PCB offsets."""
    bo = dict(opr.DEFAULT_FULL_OFFSETS)
    n = 4
    physical = np.broadcast_to(np.eye(3), (n, 9, 3, 3)).copy()
    physical[:, 3] = _rx(np.radians(21.0))
    physical[:, 5] = _rx(np.radians(-18.0))
    chart = physical.copy()
    chart[:, 3] = physical[:, 3] @ _rz(np.radians([0.0, -1.0, 3.0, 7.0]))
    chart[:, 5] = physical[:, 5] @ _ry(np.radians([0.0, 3.0, -3.0, 5.0]))
    D = chart[:, 3:7].swapaxes(-1, -2) @ physical[:, 3:7]
    hmd = np.tile([0.0, 1.72, 0.0], (n, 1))
    w = np.ones((n, 9))
    w[:, 3] = 0.01
    u = np.zeros((n, 9, 6))
    u[:, 2:4, 3:] = [0.020, bo["upperLegLength"] / 2, 0.044]
    u[:, 4:6, 3:] = [0.037, bo["lowerLegLength"] / 2, 0.031]
    expected = u.copy()
    for k in (3, 4, 5, 6):
        u[:, k - 1, 3:] = np.einsum("nij,nj->ni", D[:, k - 3], expected[:, k - 1, 3:])
    for levers in (u, expected):
        levers[:, 4:6, :3] = levers[:, 2:4, 3:]
        levers[:, 4:6, 1] -= bo["upperLegLength"]
    def fk(r, lever):
        return opr.build_full_skeleton_fk(hmd, physical[:, 0], r, bo, lever)["p_imu"]
    anchors = fk(chart, u)
    reference = fk(physical, expected)
    opr._bind_leg_coordinates(chart, anchors, u, bo, D)
    np.testing.assert_allclose(chart, physical, atol=1e-12)
    np.testing.assert_allclose(anchors, reference, atol=1e-12)
    np.testing.assert_allclose(u, expected, atol=1e-12)

    def prior(r, p, lever):
        return opr._solve_r_body_batch_per_span(
            r, physical[:, 0], hmd, p, w, bo,
            opr._tracker_local_offsets_arr(bo, lever), opr._compute_neutral_couplings_per_span(r, 0, n)
        )
    np.testing.assert_allclose(prior(chart, anchors, u), prior(physical, reference, expected), atol=1e-10)


def test_process_changes_only_on_observed_edges_with_supported_variance() -> None:
    """Two bouts supply a temporal baseline but no motion across the gap."""
    t = np.linspace(0.0, 10.0, 501)
    w = ((t < 2) | (t > 8)) * (0.02 / olm3d.TAU_EFF_S)
    no_spin = (([], np.zeros_like(w)), ([], np.zeros_like(w)))
    _, f, B, _, walk, _ = olm3d._process(t, t[[0, -1]], w, np.ones(500, bool), no_spin)
    assert not np.any(walk[(t[:-1] >= 2) & (t[:-1] < 8)])
    assert np.all(f[(t >= 2) & (t <= 8)] == f[100])
    variance_s = (B[0, 1, 0] / olm3d.Q_WALK_TW_RAD) ** 2
    assert 4.0 < variance_s <= 10.0 + 1e-12
    np.testing.assert_array_equal(B[:, 2], -B[:, 5])
    np.testing.assert_array_equal(B[:, [0, 3]], 0)



def test_sparse_flexion_cannot_grant_a_full_knot_of_variance() -> None:
    """Compare two isolated 20 ms edges with dense support over the same 10 s."""
    dt = np.full(500, 0.02)
    sparse = np.zeros_like(dt)
    sparse[[0, -1]] = 0.02
    # 40 ms directly measured plus 1/10 * 1/10 of the intervening time.
    expected = 0.04 + (10.0 - 0.04) * 0.1**2
    assert abs(olm3d._observed_duration(dt, sparse) - expected) < 1e-12
    assert abs(olm3d._observed_duration(dt, dt) - 10.0) < 1e-12
    assert olm3d._observed_duration(dt, np.zeros_like(dt)) == 0.0
    # Redistributing each isolated exposure in time does not create data.
    for rate in (50, 100, 200):
        h = np.full(10 * rate, 1 / rate)
        measured = np.zeros_like(h)
        count = rate // 50
        measured[:count] = measured[-count:] = 1 / rate
        assert abs(olm3d._observed_duration(h, measured) - expected) < 1e-12


def test_isolated_measurements_do_not_create_a_jump_at_knot_alignment() -> None:
    """A 12 deg twist between walks is not localized by two isolated frames."""
    fs = 50
    t = np.arange(100 * fs + 1) / fs
    for shift in (-0.2, 0.0, 0.2):
        time = t - shift
        keep = (time < 39.9) | (time > 50.2)
        for start in (40.005, 49.905):
            i = np.searchsorted(time, start)
            # Four clean samples admit one interval with both stencils.
            keep[i:i + 4] = True
        phase = np.sin(2 * np.pi * time)
        R = np.broadcast_to(np.eye(3), (len(t), 9, 3, 3)).copy()
        R[:, 3] = _rx(np.radians(4 * phase)) @ _ry(np.radians(np.where(time < 45, 0, -12)))
        R[:, 5] = _rx(np.radians(-30 - 9 * phase))
        sess, aligned, dead = _make_leg_session(100, fs, R_true=R)
        sess["fresh_raw"][~keep, 5] = False
        M = olm3d.solve_leg_mounting_3d(sess, aligned, dead, detect_strap_shifts=False)[0][:, 3]
        gap = (time > 40.2) & (time < 49.9)
        assert np.all(M[gap] == M[gap][0])
        step = np.degrees(olm3d._so3_log(M[:-1].transpose(0, 2, 1) @ M[1:]))
        # Isolated edges should not exceed the nominal one-sample walk scale.
        isolated = (time[:-1] >= 40) & (time[:-1] <= 50)
        bound = np.degrees(olm3d.Q_WALK_TW_RAD) / np.sqrt(fs)
        assert np.max(np.linalg.norm(step[isolated], axis=1)) <= bound
        assert np.degrees(olm3d._so3_log(M[0].T @ M[-1]))[1] > 6.0


def test_leg_anatomy_cannot_change_sensor_trust_or_upper_body_fallback() -> None:
    """A thigh crossing the upright selector must not relearn the torso or arms."""
    fs = 50
    n = 6 * fs
    t = np.arange(n) / fs
    bo = dict(opr.DEFAULT_FULL_OFFSETS)
    bend = np.sin(np.pi * t) > 0
    ph = np.tile([0.0, 1.68, 0.0], (n, 1))
    R = np.broadcast_to(np.eye(3), (n, 9, 3, 3)).copy()
    R[:, 2] = _rx(np.radians(9.0 * bend))
    R[:, 3] = _rx(np.radians(25.0 * bend))
    R[:, 7] = _rz(np.radians(60 + 10 * np.cos(np.pi * t)))
    aw = np.zeros((n, 9, 3))
    aw[:, 7, 0] = 9.0 * np.sin(2 * np.pi * 8 * t)
    u = np.zeros((n, 10, 6))
    u[:, 2:4, 4] = bo["upperLegLength"] / 2
    u[:, 4:6, 4] = bo["lowerLegLength"] / 2
    u[:, 4:6, 1] = -bo["upperLegLength"] / 2
    D = np.broadcast_to(np.eye(3), (n, 4, 3, 3)).copy()
    D[:, 0] = _rx(np.radians(2.0))
    def solve(change):
        return opr._run_stage7_dcs_core(
            ph, R[:, 0], R.copy(), aw, u.copy(), bo, np.ones((n, 9), dtype=bool),
            np.zeros(n, dtype=int), [dict(s0=0, s1=n)], t, t, ph, R[:, 0],
            dict(opr.DEFAULT_DCS_PARAMS), True, np.full(n, 1 / fs), leg_delta=change
        )
    changed = R.copy()
    changed[:, 3:7] = R[:, 3:7] @ D
    before = opr._compute_neutral_couplings_per_span(R, 0, n)
    after = opr._compute_neutral_couplings_per_span(changed, 0, n)
    assert np.max(np.abs(before[0, 2] - after[0, 2])) > 0.01
    base, trial = solve(None), solve(D)
    upper = [0, 1, 2, 7, 8]
    np.testing.assert_array_equal(base["w_dcs"], trial["w_dcs"])
    assert np.min(base["w_dcs"][:, 7]) < 0.5
    for key in ("R_body", "R_opt", "p_landed"):
        np.testing.assert_array_equal(base[key][:, upper], trial[key][:, upper])
    assert np.max(np.abs(base["R_opt"][:, 3] - trial["R_opt"][:, 3])) > 1e-3

def test_opening_gauge_is_invisible_to_dynamic_rows_and_matches_dense_chain() -> None:
    """Transport must not make the opening pitch and common roll observable."""
    rng = np.random.default_rng(180)
    K = 5
    basis = np.zeros((K, 6, 3))
    basis[:, (1, 4), (0, 1)] = 0.08
    basis[:, (2, 5), 2] = [0.06, -0.06]
    basis[2] = 0
    controls = rng.normal(size=(K, 3))
    u = np.einsum("nij,nj->ni", basis, controls)
    _, _, F = olm3d._path([np.eye(3)] * 2, np.arange(K), np.zeros(K), u, basis)
    G, augmented, opening = olm3d._split_opening_gauge(F)

    # Build the same weighted residuals twice. The direct dense system
    # differentiates from the opening pose and every individual control.
    # The chain only sees the local state and this knot's three controls.
    cols = np.eye(6 + K * 3)
    direct = cols[:6].copy()
    active = (np.eye(6) - G[0] @ G[0].T) @ direct
    H = np.zeros((K, 12, 12))
    g = np.zeros((K, 12))
    rows, target = [], []
    for k in range(K):
        J = rng.normal(size=(8, 6))
        J[:, [0, 3]] = 0
        J[:, 5] = -J[:, 2]
        r = rng.normal(size=len(J))
        H[k, :6, :6] = J.T @ J
        g[k, :6] = J.T @ r
        rows.append(J @ active)
        target.append(r)
        np.testing.assert_allclose(rows[-1][:, :6] @ G[0], 0, atol=1e-14)
        block = cols[6 + 3*k:9 + 3*k]
        if k == 0:
            # Isotropic zero opening prior isolates any gauge leak.
            H[k, :9, :9] += np.eye(9)
            rows.append(direct)
            target.append(np.zeros(6))
        direct = F[k] @ np.vstack((direct, block))
        active = F[k] @ np.vstack((active, block))
        if k + 1 < K:
            np.testing.assert_allclose(direct[:, :6] @ G[0], G[k + 1], atol=1e-14)
    rows.append(cols[6:])
    target.append(-controls.ravel())
    x, dc = olm3d._chain_step(H, g, augmented, controls, opening)
    dense = np.linalg.lstsq(np.vstack(rows), np.concatenate(target), rcond=None)[0]
    np.testing.assert_allclose(np.r_[x, dc.ravel()], dense, atol=1e-12)
    np.testing.assert_allclose(G[0].T @ x, 0, atol=1e-14)


@pytest.mark.parametrize("twist", [-5.0, 5.0])
def test_dynamic_hinge_cannot_invent_opening_pitch_without_stance(twist) -> None:
    """Changing Y/Z offsets must not create persistent sagittal knee flexion."""
    fs = 50
    duration = 270
    t = np.arange(duration * fs + 1) / fs
    # Both true mounts have zero YXZ pitch. The knee always bends between
    # 19 and 41 degrees, so no standing gravity observation is available.
    slow = np.sin(2 * np.pi * t / 450)
    y = np.radians(twist) * slow
    z = np.radians(2.0) * slow
    w = np.sin(2 * np.pi * 0.8 * t)
    phi = np.radians(30 + 11 * w)
    thigh = _rx(np.radians(6 * w))
    shin = thigh @ _rx(-phi)
    observed = np.broadcast_to(np.eye(3), (len(t), 9, 3, 3)).copy()
    observed[:, 4] = thigh @ (_ry(y) @ _rz(z)).swapaxes(-1, -2)
    observed[:, 6] = shin @ (_ry(-0.5 * y) @ _rz(-z)).swapaxes(-1, -2)
    sess, aligned, dead = _make_leg_session(duration, fs, R_true=observed)
    M, _, _, events, diag = olm3d.solve_leg_mounting_3d(sess, aligned, dead, detect_strap_shifts=False)
    assert not events and diag["right"]["stand_s"] == 0
    pitch = np.degrees(np.arcsin(-M[:, [4, 6], 1, 2]))
    # Expressing finite right-local Y/Z increments in YXZ can itself give
    # a second-order pitch of order |y z|. It cannot explain whole degrees.
    second_order = abs(twist) * np.radians(2.0)
    assert np.max(np.abs(pitch)) < second_order
    assert np.ptp(M[:, 4, 0, 2]) > np.radians(2.0)


# Tier 1. Overlapping same-leg dual-spin regression tests (parallel-safe, 1 CPU
# thread, < 0.5 GB peak RSS). Invariant: overlapping thigh and shin spin
# windows on the same leg own independent control columns (0, 1) vs (2, 3),
# preserve non-truncated `_turns` and per-side arc phases, keep exact YXZ
# pitch gauge and SO(3) validity, and leave non-overlapping/disjoint cases on
# the exact 3-column 1D-phase path.


def _assert_so3(mats: np.ndarray, atol: float = 1e-11) -> None:
    eye = np.broadcast_to(np.eye(3), mats.shape)
    np.testing.assert_allclose(mats.transpose(0, 2, 1) @ mats - eye, 0.0, atol=atol)
    np.testing.assert_allclose(np.linalg.det(mats), 1.0, atol=atol)


@pytest.mark.parametrize(
    "case,th_win,sh_win,left_leg",
    [
        ("partial_overlap", (30.0, 36.0), (33.0, 39.0), False),
        ("co_start_end", (30.0, 36.0), (30.0, 36.0), False),
        ("nested_shin_in_thigh", (29.0, 39.0), (32.0, 36.0), False),
        ("nested_thigh_in_shin", (32.0, 36.0), (29.0, 39.0), True),
    ],
)
def test_overlapping_same_leg_dual_remount_independent_columns_and_so3(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    th_win: tuple[float, float],
    sh_win: tuple[float, float],
    left_leg: bool,
) -> None:
    """Overlapping thigh+shin multi-axis remounts never collide or truncate."""
    fs = 150.0
    duration = 80
    t = np.arange(int(duration * fs) + 1) / fs
    t0 = min(th_win[0], sh_win[0]) - 2.0
    t1 = max(th_win[1], sh_win[1]) + 2.0
    walk = ((t > 4.0) & (t < t0)) | ((t > t1) & (t < 75.0))
    R = _walking_leg_trajectories(t, walk, freq_hz=0.85)
    th, sh = (3, 5) if left_leg else (4, 6)
    th_yaw, th_roll = 65.0, 7.0
    sh_yaw, sh_roll = -55.0, -5.0
    f_th = np.clip((t - th_win[0]) / (th_win[1] - th_win[0]), 0.0, 1.0)
    f_sh = np.clip((t - sh_win[0]) / (sh_win[1] - sh_win[0]), 0.0, 1.0)
    R[:, th] = R[:, th] @ _rz(np.radians(th_roll * f_th**2)) @ _ry(np.radians(th_yaw * f_th))
    R[:, sh] = R[:, sh] @ _rz(np.radians(sh_roll * f_sh**2)) @ _ry(np.radians(sh_yaw * f_sh))
    sess, aligned, dead = _make_leg_session(duration, fs, R_true=R)

    # Supply the two overlapping transition windows directly from the detector
    # hook (since simultaneous mate motion conservatively suppresses the raw
    # single-board detector) and bypass mate-speed damping on `_transverse_arc`
    # so both sides exercise the full multi-axis remount path end to end.
    def _dual_detector(_s, _a):
        delta = np.zeros((len(t), 9))
        delta[:, th] = -th_yaw * f_th
        delta[:, sh] = -sh_yaw * f_sh
        evs = [
            dict(
                tracker=th,
                start_s=float(th_win[0]),
                end_s=float(t[-1]),
                correction_deg=-th_yaw,
                observed_entry=[float(th_win[0]), float(th_win[1]), 0.0, 0.0],
                observed_exit=None,
            ),
            dict(
                tracker=sh,
                start_s=float(sh_win[0]),
                end_s=float(t[-1]),
                correction_deg=-sh_yaw,
                observed_entry=[float(sh_win[0]), float(sh_win[1]), 0.0, 0.0],
                observed_exit=None,
            ),
        ]
        return delta, evs

    monkeypatch.setattr(olm3d, "infer_knee_twists", _dual_detector)
    monkeypatch.setattr(olm3d, "_transverse_arc", lambda *_a, **_kw: 0.12)

    M, _, _, events, _ = olm3d.solve_leg_mounting_3d(sess, aligned, dead)
    _assert_so3(M[:, th])
    _assert_so3(M[:, sh])
    ev_trackers = sorted(e["tracker"] for e in events)
    assert ev_trackers == [th, sh], f"{case}: got events {ev_trackers}"

    spin_only = (t >= min(th_win[0], sh_win[0])) & (t <= max(th_win[1], sh_win[1]))
    drs = {}
    for k, exp_yaw, exp_roll in ((th, th_yaw, th_roll), (sh, sh_yaw, sh_roll)):
        during = M[spin_only, k]
        # Exact YXZ pitch invariance through the overlapping remount window.
        assert np.max(np.abs(during[:, 1, 2] - during[0, 1, 2])) < 1e-12, f"{case} slot {k}"
        euler = Rotation.from_matrix(during[[0, -1]]).as_euler("YXZ", degrees=True)
        yaw_diff = ((euler[1, 0] - euler[0, 0] + 180.0) % 360.0) - 180.0
        dr = euler[1, 2] - euler[0, 2]
        drs[k] = dr
        assert abs(yaw_diff + exp_yaw) < 1.0, f"{case} slot {k} yaw {yaw_diff:.2f} vs {-exp_yaw:.2f}"
        assert abs(dr + exp_roll) < 2.5, f"{case} slot {k} roll {dr:.2f} vs {-exp_roll:.2f}"
    # Differential roll is directly observable from the knee hinge.
    assert abs((drs[th] - drs[sh]) + (th_roll - sh_roll)) < 0.5, (
        f"{case} diff roll {drs[th] - drs[sh]:.2f} vs {-(th_roll - sh_roll):.2f}"
    )


def test_overlapping_dual_spin_mixed_with_disjoint_spin_and_jacobians() -> None:
    """Mixed overlap+disjoint keeps 4-col independence and exact Jacobians."""
    t = np.arange(0.0, 40.0 + 1e-9, 0.05)
    tk = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    w = np.where(((t >= 1.0) & (t <= 6.0)) | ((t >= 16.0) & (t <= 24.0)) | ((t >= 34.0) & (t <= 39.0)), 0.5, 0.0)
    interval_ok = (w[:-1] > 0) & (w[1:] > 0)
    ang_th = np.clip((t - 8.0) / 4.0, 0.0, 1.0) * np.radians(60.0)
    ang_sh = (
        np.clip((t - 10.0) / 4.0, 0.0, 1.0) * np.radians(-50.0)
        + np.clip((t - 26.0) / 4.0, 0.0, 1.0) * np.radians(40.0)
    )
    spins = (([(8.0, 12.0, 0.12)], ang_th), ([(10.0, 14.0, 0.12), (26.0, 30.0, 0.0)], ang_sh))
    picks, f, basis, warm, _, _ = olm3d._process(t, tk, w, interval_ok, spins)
    assert f.shape == (len(t), 2)
    assert basis.shape[2] == 4
    k_ov = int(np.searchsorted(picks, np.searchsorted(t, 8.0)))
    k_dj = int(np.searchsorted(picks, np.searchsorted(t, 26.0)))
    assert basis[k_ov, 1, 0] == olm3d.STEP_LOOSE_TW_RAD and basis[k_ov, 2, 1] == olm3d.STEP_LOOSE_PR_RAD
    assert basis[k_ov, 4, 2] == olm3d.STEP_LOOSE_TW_RAD and basis[k_ov, 5, 3] == olm3d.STEP_LOOSE_PR_RAD
    assert basis[k_dj, 4, 0] == olm3d.STEP_LOOSE_TW_RAD
    # Disjoint shin spin must still advance its own phase when overlap=True.
    i_dj, j_dj = picks[k_dj], picks[k_dj + 1]
    assert 0.25 < f[(i_dj + j_dj) // 2, 1] < 0.75
    assert np.all(f[i_dj:j_dj, 0] == 0.0)
    # Thigh finishes at t=12 while shin runs to t=14 inside merged cluster [8, 14].
    i_12 = int(np.searchsorted(t, 12.0))
    i_13 = int(np.searchsorted(t, 13.0))
    assert f[i_12, 0] == 1.0 and f[i_13, 0] == 1.0
    assert 0.5 < f[i_13, 1] < 1.0

    # Verify exact finite-difference Jacobians for 4-column dual remount.
    start = _rx(np.array([0.05, -0.03])) @ _rz(np.array([0.11, -0.08]))
    controls = np.zeros((len(picks), 4))
    controls[k_ov] = [0.2, -0.15, -0.3, 0.25]
    controls[k_dj] = [0.1, 0.0, 0.0, 0.0]
    u = warm + np.einsum("nij,nj->ni", basis, controls)
    (pt, ps), T, F = olm3d._path(start, picks, f, u, basis)
    _assert_so3(pt)
    _assert_so3(ps)
    samples = np.searchsorted(picks, np.arange(len(t)), side="right") - 1
    in_ov = samples == k_ov
    before_ov = samples < k_ov
    eps = 1e-6
    for col in range(4):
        dc = np.zeros_like(u)
        dc[k_ov, :] = basis[k_ov, :, col]
        (pt2, ps2), _, _ = olm3d._path(start, picks, f, u + eps * dc, basis)
        for side, p0, p1 in ((0, pt, pt2), (1, ps, ps2)):
            s = slice(3 * side, 3 * side + 3)
            obs = olm3d._so3_log(p0.transpose(0, 2, 1) @ p1) / eps
            np.testing.assert_allclose(obs[before_ov], 0.0, atol=1e-12)
            np.testing.assert_allclose(obs[in_ov], T[in_ov, s, 6 + col], atol=1e-6)
            np.testing.assert_allclose(obs[picks[k_ov + 1]], F[k_ov, s, 6 + col], atol=1e-6)

    # Touching / disjoint windows must stay on the exact 3-column 1D-phase path.
    spins_touch = (([(8.0, 12.0, 0.12)], ang_th), ([(12.0, 16.0, 0.12)], ang_sh))
    _, f_t, b_t, _, _, _ = olm3d._process(t, tk, w, interval_ok, spins_touch)
    assert f_t.ndim == 1 and b_t.shape[2] == 3


def test_overlapping_dual_remount_emits_both_turns_without_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_solve_one_leg_pair` emits non-truncated `_turns` for both sides."""
    fs = 150.0
    duration = 80
    t = np.arange(int(duration * fs) + 1) / fs
    walk = ((t > 4.0) & (t < 28.0)) | ((t > 42.0) & (t < 75.0))
    R = _walking_leg_trajectories(t, walk, freq_hz=0.85)
    f_th = np.clip((t - 30.0) / 6.0, 0.0, 1.0)
    f_sh = np.clip((t - 33.0) / 6.0, 0.0, 1.0)
    R[:, 4] = R[:, 4] @ _rz(np.radians(7.0 * f_th**2)) @ _ry(np.radians(65.0 * f_th))
    R[:, 6] = R[:, 6] @ _rz(np.radians(-5.0 * f_sh**2)) @ _ry(np.radians(-55.0 * f_sh))
    sess, aligned, dead = _make_leg_session(duration, fs, R_true=R)
    stride = max(1, int(round(float(sess["fs_hz"]) / 50.0)))
    idx50 = np.unique(np.r_[np.arange(0, len(t), stride), len(t) - 1])
    t50 = t[idx50]
    dt50 = np.add.reduceat(sess["dt"], idx50)
    ok = (~sess["bad_global"][idx50]) & (~sess["raw"]["pause_tracking"][idx50]) & (~dead[idx50])
    interval_ok = np.ones(len(t50) - 1, dtype=bool)
    interval_ok[(t50[:-1] < 40.0) & (t50[1:] > 29.0)] = False
    _, _, _, _, _, diag = olm3d._solve_one_leg_pair(
        t50=t50,
        dt50=dt50,
        R_hip=aligned[idx50, 0],
        R_ch=aligned[idx50, 2],
        R_th=aligned[idx50, 4],
        R_sh=aligned[idx50, 6],
        valid_th=ok,
        valid_sh=ok,
        fw_th=np.ones(len(t50)),
        fw_sh=np.ones(len(t50)),
        transitions_th=[(30.0, 36.0)],
        transitions_sh=[(33.0, 39.0)],
        init_twist_th_rad=-np.radians(65.0 * f_th[idx50]),
        init_twist_sh_rad=np.radians(55.0 * f_sh[idx50]),
        exclude_th=(t50 >= 30.0) & (t50 <= 36.0),
        exclude_sh=(t50 >= 33.0) & (t50 <= 39.0),
        interval_ok=interval_ok,
        spin_th=[(30.0, 36.0, 0.12)],
        spin_sh=[(33.0, 39.0, 0.12)],
    )
    turns = diag["_turns"]
    assert sorted(row[0] for row in turns) == [0, 1]
    assert turns[0][1] == turns[1][1] and turns[0][2] == turns[1][2]
    assert np.isclose(turns[0][3][-1], 1.0) and np.isclose(turns[1][3][-1], 1.0)
    assert np.isclose(turns[0][3][0], 0.0) and np.isclose(turns[1][3][0], 0.0)
