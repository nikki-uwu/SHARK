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

