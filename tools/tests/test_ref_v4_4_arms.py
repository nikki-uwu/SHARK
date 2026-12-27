"""Tier 1 unit & synthetic regression suite for Offline Reference v4.4 (`ref_v4_4`) arms.

Invariants tested:
  1. Version, hash & cache resolution: `REF_ALGO_VERSION == "ref_v4_4"`, `compute_ref_algo_hash()`
     is deterministic, CRLF/LF invariant, sensitive to 1-byte edits in `arm_hmm_v4_4.py`,
     distinct from `ref_v4_3`, and resolved cleanly by `ref_cache_lookup`.
  2. Chest-free 1.5 Hz zpSVF4 elbow-accel yaw recovery: recovers known upper-arm yaw drift
     accurately from upper-arm IMU + 6-DoF VR controller kinematics even when CHEST heading
     is severely corrupted.
  3. Zero-hardcoding 2-pass `r_el_ctrl` calibration: Pass A vertical-Y Cauchy IRLS is strictly
     invariant to arbitrary initial yaw errors and preserves L/R mirror symmetry; Pass B 3D
     Cauchy IRLS refines `r_el_ctrl` cleanly in 3D.
  4. High-G diffusion floor (`q_bin = hypot(0.30, 5.0 * ex1g_rms)`): exact `0.30 deg/sqrt(s)`
     for `|a_lin| <= 1g`, strictly monotonic lift above `1g`, finite/bounded under extreme G.
  5. Static-desk, parked-posture (`+-2.0 s` margin), and collinear (`sch_eff < 0.25`) gating:
     `obs_yaw == 0.0` and zero spurious yaw pull across stationary desk/couch gaps.
  6. No-controller (`0%` obs) and degenerate/NaN input safety: `0.0%` arm `obs_yaw`, `0` NaN/Inf,
     zero crash.
  7. Exact `0.000000 deg` body invariance (`slots 0..6`): calling `solve_arm_controller_yaw_chains_v44`
     leaves all body arrays on `slots 0..6` bit-identical.
  8. Pure ASCII (`0` bytes > 127) across `arm_hmm_v4_4.py`, `offline_pose_reconstructor.py`,
     `test_ref_v4_4_arms.py`, `sync_to_spark.py`, `RefSeededReplayRunner.java`, and `BACKLOG.md`.
  9. Review regression guards: Pass B `total_w_b == 0.0` does not fall back to Pass A;
     position-only controller streams (`native_rot=None` or zero-norm `hand_rot`) populate
     `v_hand_xz`/`v_hand_bin` for Ch1 recovery while keeping elbow-accel gated off; single
     `NaN` on `!bad_global` chest accel / HMD position never poisons `_win_sum`/`cumsum`;
     and `sync_to_spark.py --skip-jar` cleanly excludes `dist/slimevr.jar`.

Tier: Tier 1 (pure in-memory NumPy logic, parallel-safe, zero shared mutable state,
      zero writes to processing_cache/ref_cache/).
Headroom budget: 1 core, < 200 MB RAM, < 5 s wall time.
"""
from __future__ import annotations

import json
import math
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
from numpy.lib import format as npfmt

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import arm_hmm_v4_4 as ah44
import offline_pose_reconstructor as opr
import ref_cache_lookup as rcl
from forensic_reconstruct import NOMINAL_EDGE_U, rot_y_mat, wrap_deg


def _v44_helpers() -> dict:
    return {
        "GRIP_CTRL_M": opr._ARM_HMM_GRIP_CTRL_M,
        "K_GRID": opr._ARM_HMM_K_GRID,
        "SIGMA_D_MARG_M": opr._ARM_HMM_SIGMA_D_MARG_M,
        "prepare_arm_span_geometry": opr._prepare_arm_span_geometry,
        "estimate_arm_chain_d_eff": opr._estimate_arm_chain_d_eff,
        "build_arm_bin_logliks": opr._build_arm_bin_logliks,
        "detect_ctrl_optical_glitch_mask": opr._detect_ctrl_optical_glitch_mask,
        "detect_boundary_imu_breaks": opr._detect_boundary_imu_breaks,
        "logsumexp_1d": opr._logsumexp_1d,
        "circular_convolve_log": opr._circular_convolve_log,
        "make_wrapped_gaussian_kernel": opr._make_wrapped_gaussian_kernel,
    }


def _rot_xyz_mats(rx: np.ndarray, ry: np.ndarray, rz: np.ndarray) -> np.ndarray:
    """Build (N, 3, 3) SO(3) matrices R = Rz(rz) @ Ry(ry) @ Rx(rx)."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    R = np.empty((len(rx), 3, 3), dtype=np.float64)
    R[:, 0, 0] = cz * cy
    R[:, 0, 1] = cz * sy * sx - sz * cx
    R[:, 0, 2] = cz * sy * cx + sz * sx
    R[:, 1, 0] = sz * cy
    R[:, 1, 1] = sz * sy * sx + cz * cx
    R[:, 1, 2] = sz * sy * cx - cz * sx
    R[:, 2, 0] = -sy
    R[:, 2, 1] = cy * sx
    R[:, 2, 2] = cy * cx
    return R


def _mat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) SO(3) matrices to hemisphere-aligned (N, 4) xyzw quaternions."""
    n = len(R)
    q = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        m = R[i]
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = 2.0 * math.sqrt(tr + 1.0)
            q[i, 3] = 0.25 * s
            q[i, 0] = (m[2, 1] - m[1, 2]) / s
            q[i, 1] = (m[0, 2] - m[2, 0]) / s
            q[i, 2] = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            q[i, 3] = (m[2, 1] - m[1, 2]) / s
            q[i, 0] = 0.25 * s
            q[i, 1] = (m[0, 1] + m[1, 0]) / s
            q[i, 2] = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            q[i, 3] = (m[0, 2] - m[2, 0]) / s
            q[i, 0] = (m[0, 1] + m[1, 0]) / s
            q[i, 1] = 0.25 * s
            q[i, 2] = (m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            q[i, 3] = (m[1, 0] - m[0, 1]) / s
            q[i, 0] = (m[0, 2] + m[2, 0]) / s
            q[i, 1] = (m[1, 2] + m[2, 1]) / s
            q[i, 2] = 0.25 * s
    return ah44._hemi_align_q(q)


def _central_d2_uniform(x: np.ndarray, dt: float) -> np.ndarray:
    """Second time derivative on a uniform grid (exact for smooth sinusoids)."""
    out = np.zeros_like(x, dtype=np.float64)
    out[1:-1] = (x[2:] - 2.0 * x[1:-1] + x[:-2]) / (dt * dt)
    out[0] = out[1]
    out[-1] = out[-2]
    return out


def _build_v44_kinematic_session(
    dur_s: float = 36.0,
    fs: float = 100.0,
    true_phi_l_deg: float = 28.0,
    true_phi_r_deg: float = -34.0,
    chest_yaw_corrupt_deg: float = 0.0,
    r_el_ctrl_l: np.ndarray | None = None,
    r_el_ctrl_r: np.ndarray | None = None,
    static_mode: bool = False,
) -> tuple[dict, list[dict], dict[str, np.ndarray]]:
    """Build a physically self-consistent 9-slot session with exact elbow-accel kinematics."""
    n = int(round(dur_s * fs))
    dt = 1.0 / fs
    t = np.arange(n, dtype=np.float64) * dt
    bo = dict(opr.DEFAULT_FULL_OFFSETS)
    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    l_ua = bo["upperArmLength"]
    l_la = bo["lowerArmLength"]
    d_eff = l_la + opr._ARM_HMM_GRIP_CTRL_M

    if r_el_ctrl_l is None:
        r_el_ctrl_l = np.array([-0.035, 0.145, -0.285], dtype=np.float64)
    if r_el_ctrl_r is None:
        r_el_ctrl_r = np.array([+0.035, 0.145, -0.285], dtype=np.float64)

    eye3 = np.eye(3, dtype=np.float64)
    ph = np.zeros((n, 3), dtype=np.float64)
    ph[:, 1] = 1.65
    if not static_mode:
        # Smooth walking/sway HMD translation (~0.55 m/s) with zero chest yaw spin (wy_ch == 0)
        ph[:, 0] = 0.22 * np.sin(2.0 * math.pi * 0.42 * t)
        ph[:, 2] = 0.20 * np.cos(2.0 * math.pi * 0.37 * t)
        ph[:, 1] = 1.65 + 0.025 * np.sin(2.0 * math.pi * 0.84 * t)
    rh = np.broadcast_to(eye3, (n, 3, 3)).copy()
    p_nk = ph + bo["headShift"] * rh[:, :, 2] - bo["neckLength"] * rh[:, :, 1]

    R_meas_0 = np.broadcast_to(eye3, (n, 9, 3, 3)).copy()
    a_w_0 = np.zeros((n, 9, 3), dtype=np.float64)
    a_w_0[:, 2] = _central_d2_uniform(ph, dt)
    L_mount = np.broadcast_to(eye3, (n, 9, 3, 3)).copy()
    psi = np.zeros((n, 9), dtype=np.float64)

    nat_conn = np.ones((n, 3), dtype=bool)
    nat_pos = np.zeros((n, 3, 3), dtype=np.float64)
    nat_rot = np.zeros((n, 3, 4), dtype=np.float64)
    nat_pos[:, 0] = ph
    nat_rot[:, 0, 3] = 1.0

    u_hat = np.zeros((n, 9, 6), dtype=np.float64)
    for e_i in range(9):
        u_hat[:, e_i, :3] = NOMINAL_EDGE_U[e_i][0]
        u_hat[:, e_i, 3:] = NOMINAL_EDGE_U[e_i][1]

    for arm_k, nc_i, e_arm, sgn, phi_deg, r_vec in (
        (7, 1, 6, -1.0, true_phi_l_deg, r_el_ctrl_l),
        (8, 2, 7, +1.0, true_phi_r_deg, r_el_ctrl_r),
    ):
        u_c = np.array(NOMINAL_EDGE_U[e_arm][1], dtype=np.float64)
        u_el_imu = u_c + np.array([0.0, -l_ua, 0.0], dtype=np.float64)
        p_sh_true = p_nk + np.array([sgn * ws, -sd, 0.0], dtype=np.float64)

        if static_mode:
            rx = np.full(n, 0.35, dtype=np.float64)
            ry = np.full(n, 0.10 * sgn, dtype=np.float64)
            rz = np.full(n, 0.45 * sgn, dtype=np.float64)
            R_arm_true = _rot_xyz_mats(rx, ry, rz)
            R_ctrl_true = R_arm_true.copy()
        else:
            # Smooth 0.55..0.95 Hz 3D arm + controller motion inside 1.5 Hz zpSVF4 passband:
            # co-moving with slight forearm swing so rot_agr, lev_cancel, a3d_agr, h_share are high
            # and K_ctrl has strong 3D pitch/roll excitation for Pass A & Pass B r_el_ctrl ID.
            ph_off = 0.0 if arm_k == 7 else 0.65
            rx_a = 0.48 * np.sin(2.0 * math.pi * 0.62 * t + ph_off) + 0.22 * np.cos(2.0 * math.pi * 0.91 * t)
            ry_a = 0.55 * np.cos(2.0 * math.pi * 0.53 * t + ph_off)
            rz_a = sgn * (0.45 + 0.38 * np.sin(2.0 * math.pi * 0.71 * t + ph_off))
            R_arm_true = _rot_xyz_mats(rx_a, ry_a, rz_a)
            R_ctrl_true = _rot_xyz_mats(
                rx_a + 0.06 * np.sin(2.0 * math.pi * 0.45 * t),
                ry_a + 0.05 * np.cos(2.0 * math.pi * 0.39 * t),
                rz_a,
            )

        # True elbow position driven by rigid upper-arm down axis -R_arm_true[:, :, 1]
        p_el_true = p_sh_true - l_ua * R_arm_true[:, :, 1]
        # True IMU position: p_imu = p_el - R_arm_true @ u_el_imu
        p_imu_true = p_el_true - np.einsum("nij,j->ni", R_arm_true, u_el_imu)
        a_imu_true = _central_d2_uniform(p_imu_true, dt)

        # True controller position: p_ctrl = p_el - R_ctrl_true @ r_el_ctrl
        p_ctrl_true = p_el_true - np.einsum("nij,j->ni", R_ctrl_true, r_vec)

        # Inject yaw drift: R_meas = Ry(-phi) @ R_true, a_meas = Ry(-phi) @ a_true
        R_drift_inv = rot_y_mat(-math.radians(phi_deg))
        R_meas_0[:, arm_k] = np.einsum("ij,njk->nik", R_drift_inv, R_arm_true)
        a_w_0[:, arm_k] = np.einsum("ij,nj->ni", R_drift_inv, a_imu_true)
        nat_pos[:, nc_i] = p_ctrl_true
        nat_rot[:, nc_i] = _mat_to_quat_xyzw(R_ctrl_true)

    R_al = R_meas_0.copy()
    if abs(chest_yaw_corrupt_deg) > 1e-9:
        R_ch_bad = rot_y_mat(math.radians(chest_yaw_corrupt_deg))
        R_al[:, 2] = np.broadcast_to(R_ch_bad, (n, 3, 3)).copy()

    sess = {
        "n": n,
        "slot_present": np.ones(9, dtype=bool),
        "raw": {
            "native_connected": nat_conn,
            "native_pos": nat_pos,
            "native_rot": nat_rot,
            "pause_tracking": np.zeros(n, dtype=bool),
        },
        "bo": bo,
        "t": t,
        "dt": np.full(n, dt, dtype=np.float64),
        "ph": ph,
        "rh": rh,
        "fresh_raw": np.ones((n, 9), dtype=bool),
        "bad_global": np.zeros(n, dtype=bool),
        "psi": psi,
        "L_mount": L_mount,
        "R_meas_0": R_meas_0,
        "a_w_0": a_w_0,
    }
    sub_spans = [{
        "s0": 0,
        "s1": n,
        "reset_type": "start",
        "split_kind": "continuous",
        "mount_src": "native_prior_rc0",
    }]
    arrays = {
        "R_al": R_al,
        "aw_al": a_w_0.copy(),
        "yaw_out": np.zeros((n, 9), dtype=np.float64),
        "sig_out": np.full((n, 9), 45.0, dtype=np.float64),
        "obs_y": np.zeros((n, 9), dtype=np.float64),
        "obs_mnt": np.ones((n, 9), dtype=np.float64),
        "u_hat": u_hat,
        "post_up": np.ones(n, dtype=bool),
        "post_sit": np.zeros(n, dtype=bool),
        "post_kneel": np.zeros(n, dtype=bool),
        "post_lie": np.zeros(n, dtype=bool),
        "d_eff_out": np.full((n, 2), d_eff, dtype=np.float64),
    }
    return sess, sub_spans, arrays


def _write_fake_slimebin(path: Path, n_frames: int = 40) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = struct.pack("<8sIIIQQ", b"SLIMEHR1", 1, 776, 0, 0, 0)
    recs = bytearray()
    for i in range(n_frames):
        recs.extend(struct.pack("<qqIi", i * 5_000_000, i * 5_000_000, 0, 0))
        recs.extend(b"\x00" * (776 - 24))
    path.write_bytes(hdr + bytes(recs))
    path.with_suffix(".meta.json").write_text(json.dumps({"finished": True}), encoding="ascii")
    return path


def _write_minimal_ref_npz(ref_path: Path, bin_path: Path, algo_ver: str, algo_hash: str) -> None:
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    meta_blob = {
        "ref_algo_version": algo_ver,
        "input_sig": rcl.compute_input_signature(bin_path),
        "input_content_sig": rcl.compute_input_content_sig(bin_path),
        "attachment_events": [],
        "detect_strap_shifts": True,
        "use_meta_bo_strict": False,
        "n_frames": 40,
        "dur_s": 39 * 0.005,
    }
    with zipfile.ZipFile(ref_path, "w", compression=zipfile.ZIP_STORED) as zf:
        with zf.open("__ref_algo_hash__.npy", "w") as f:
            npfmt.write_array(f, np.array(algo_hash), allow_pickle=False)
        with zf.open("__meta_json__.npy", "w") as f:
            npfmt.write_array(f, np.array(json.dumps(meta_blob)), allow_pickle=False)


def test_ref_v4_4_version_hash_crlf_sensitivity_and_cache_lookup(tmp_path: Path) -> None:
    """REF_ALGO_VERSION == ref_v5, hash is CRLF-safe, tracks arm_hmm_v4_4.py, and distinct from ref_v4_3."""
    assert opr.REF_ALGO_VERSION == "ref_v5"
    assert "arm_hmm_v4_4.py" in opr._REF_HASH_SOURCE_FILES
    h_cur = opr.compute_ref_algo_hash()
    assert len(h_cur) == 64 and all(c in "0123456789abcdef" for c in h_cur)
    assert h_cur == opr.compute_ref_algo_hash() == opr._source_hash()
    assert not h_cur.startswith("224af55e7e3f"), "ref_v4_4 hash must be distinct from ref_v4_3"

    # Build LF and CRLF copies of every hashed source file + user_proportions.json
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

    # 1-byte edit to arm_hmm_v4_4.py MUST change _source_hash()
    arm_copy = lf_tools / "arm_hmm_v4_4.py"
    arm_copy.write_bytes(arm_copy.read_bytes() + b"\n# edit\n")
    assert opr._source_hash(lf_tools) != h_cur

    # ref_cache_lookup rejects ref_v4_3 and resolves ref_v4_4
    bin_p = _write_fake_slimebin(tmp_path / "rec_2026-12-17_000001.slimebin")
    cache_dir = tmp_path / "ref_cache"
    v43_fake = cache_dir / "ref_v4_3" / ("224af55e7e3f" + "0" * 52) / "aaaaaaaaaaaaaaaaaaaa" / (bin_p.stem + ".ref.npz")
    _write_minimal_ref_npz(v43_fake, bin_p, "ref_v4_3", "224af55e7e3f" + "0" * 52)
    assert rcl.resolve_existing_reference_cache_path(bin_p, cache_dir) is None

    cur_file = cache_dir / opr.REF_ALGO_VERSION / h_cur / "bbbbbbbbbbbbbbbbbbbb" / (bin_p.stem + ".ref.npz")
    _write_minimal_ref_npz(cur_file, bin_p, opr.REF_ALGO_VERSION, h_cur)
    assert rcl.resolve_existing_reference_cache_path(bin_p, cache_dir) == cur_file


def test_v44_elbow_accel_yaw_recovery_independent_of_chest_heading() -> None:
    """1.5 Hz elbow-accel cues accurately recover arm yaw even when CHEST heading is corrupted +45 deg."""
    true_l, true_r = 28.0, -34.0
    sess, sps, arr = _build_v44_kinematic_session(
        dur_s=36.0,
        fs=100.0,
        true_phi_l_deg=true_l,
        true_phi_r_deg=true_r,
        chest_yaw_corrupt_deg=45.0,
    )
    solved = ah44.solve_arm_controller_yaw_chains_v44(
        sess,
        sps,
        [[0]],
        arr["R_al"],
        arr["aw_al"],
        arr["yaw_out"],
        arr["sig_out"],
        arr["obs_y"],
        arr["u_hat"],
        arr["post_up"],
        arr["post_sit"],
        arr["post_kneel"],
        arr["post_lie"],
        _v44_helpers(),
        obs_mount_clean=arr["obs_mnt"],
        d_eff_out=arr["d_eff_out"],
    )
    assert bool(solved[0, 0]) and bool(solved[0, 1]), "Both arms must solve via 1.5 Hz elbow-accel cues"
    # Interior window [4..32 s] avoids zpSVF4 boundary transients
    sl = slice(400, 3200)
    err_l = float(np.median(np.abs(wrap_deg(arr["yaw_out"][sl, 7] - true_l))))
    err_r = float(np.median(np.abs(wrap_deg(arr["yaw_out"][sl, 8] - true_r))))
    assert err_l < 2.5, f"L_UA chest-free elbow-accel yaw error too large: {err_l:.2f} deg"
    assert err_r < 2.5, f"R_UA chest-free elbow-accel yaw error too large: {err_r:.2f} deg"
    assert float(np.mean(arr["obs_y"][sl, 7])) > 0.60
    assert float(np.mean(arr["obs_y"][sl, 8])) > 0.60
    assert np.all(arr["obs_mnt"][:, 7:9] == 0.0)


def test_v44_two_pass_r_el_ctrl_calibration_yaw_invariant_and_mirror_symmetric() -> None:
    """Pass A vertical-Y IRLS is strictly yaw-invariant and mirror-symmetric; Pass B refines in 3D."""
    r_true_l = np.array([-0.045, 0.165, -0.275], dtype=np.float64)
    r_true_r = np.array([+0.045, 0.165, -0.275], dtype=np.float64)
    r_pass_a_by_yaw: list[tuple[np.ndarray, np.ndarray]] = []
    r_pass_b_by_yaw: list[tuple[np.ndarray, np.ndarray]] = []

    for yaw_l, yaw_r in ((0.0, 0.0), (95.0, -140.0)):
        sess, sps, arr = _build_v44_kinematic_session(
            dur_s=28.0,
            fs=100.0,
            true_phi_l_deg=yaw_l,
            true_phi_r_deg=yaw_r,
            r_el_ctrl_l=r_true_l,
            r_el_ctrl_r=r_true_r,
        )
        bo = sess["bo"]
        ws, sd = 0.5 * bo["shouldersWidth"], bo["shouldersDistance"]
        l_ua, l_la = bo["upperArmLength"], bo["lowerArmLength"]
        d_eff_init = l_la + opr._ARM_HMM_GRIP_CTRL_M
        dead_all = arr["post_sit"] | arr["post_kneel"] | arr["post_lie"]
        sp_a = ah44._prepare_span_accel_v44(
            sess,
            sps[0],
            arr["R_al"][:, 2],
            arr["u_hat"],
            sess["raw"]["pause_tracking"],
            dead_all,
            bo,
            ws,
            sd,
            l_ua,
            d_eff_init,
            opr._detect_ctrl_optical_glitch_mask,
        )
        ra_l = ah44._estimate_r_el_ctrl_yaw_invariant([sp_a], 7, d_eff_init, l_la)
        ra_r = ah44._estimate_r_el_ctrl_yaw_invariant([sp_a], 8, d_eff_init, l_la)
        r_pass_a_by_yaw.append((ra_l, ra_r))

        tb = np.array([0.0, 28.0], dtype=np.float64)
        rb_l = ah44._refine_r_el_ctrl_3d([sp_a], [0], 7, ra_l, [np.full(2, math.radians(yaw_l))], [tb], l_la)
        rb_r = ah44._refine_r_el_ctrl_3d([sp_a], [0], 8, ra_r, [np.full(2, math.radians(yaw_r))], [tb], l_la)
        r_pass_b_by_yaw.append((rb_l, rb_r))

    # Pass A must be 100% invariant to initial yaw error (exact vertical-Y law)
    np.testing.assert_allclose(r_pass_a_by_yaw[0][0], r_pass_a_by_yaw[1][0], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(r_pass_a_by_yaw[0][1], r_pass_a_by_yaw[1][1], atol=1e-12, rtol=0.0)

    # Pass A recovers approximate 3D vector; Pass B 3D refinement tightens accuracy & mirror symmetry
    ra_l, ra_r = r_pass_a_by_yaw[1]
    rb_l, rb_r = r_pass_b_by_yaw[1]
    err_a_l = float(np.linalg.norm(ra_l - r_true_l))
    err_b_l = float(np.linalg.norm(rb_l - r_true_l))
    err_b_r = float(np.linalg.norm(rb_r - r_true_r))
    assert err_a_l < 0.035, f"Pass A r_el_ctrl L error too large: {err_a_l*100:.2f} cm"
    assert err_b_l < 0.015 and err_b_l <= err_a_l + 1e-4, f"Pass B L failed to refine: A={err_a_l:.4f} B={err_b_l:.4f}"
    assert err_b_r < 0.015, f"Pass B R error too large: {err_b_r*100:.2f} cm"
    # Mirror symmetry: x flips sign, y and z match closely
    assert rb_l[0] < -0.02 and rb_r[0] > 0.02
    assert abs(rb_l[0] + rb_r[0]) < 0.015
    assert abs(rb_l[1] - rb_r[1]) < 0.015
    assert abs(rb_l[2] - rb_r[2]) < 0.015


def test_v44_highg_diffusion_floor_monotonic_and_bounded() -> None:
    """High-G diffusion q_bin = hypot(0.30, 5.0 * ex1g_rms): exact 0.30 calm floor, monotonic lift, extreme-G safe."""
    assert ah44.compute_arm_highg_diffusion_deg_rt_s(0.0) == ah44._V44_Q_CALM_DEG_RT_S
    assert ah44.compute_arm_highg_diffusion_deg_rt_s(-0.5) == ah44._V44_Q_CALM_DEG_RT_S
    assert ah44.compute_arm_highg_diffusion_deg_rt_s(float("nan")) == ah44._V44_Q_CALM_DEG_RT_S
    assert ah44.compute_arm_highg_diffusion_deg_rt_s(float("inf")) == ah44._V44_Q_CALM_DEG_RT_S

    ex_vals = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0]
    q_vals = [ah44.compute_arm_highg_diffusion_deg_rt_s(x) for x in ex_vals]
    for x, q in zip(ex_vals, q_vals):
        assert abs(q - math.hypot(0.30, 5.0 * x)) < 1e-12
    assert all(q_vals[i] < q_vals[i + 1] for i in range(len(q_vals) - 1))

    # Verify in the actual 1D circular HMM: higher ex1g_bin widens transition kernel and stays finite at extreme G
    K = opr._ARM_HMM_K_GRID
    phis = np.radians(np.linspace(-180.0, 180.0, K, endpoint=False))
    M = 10
    t_b = np.arange(M, dtype=np.float64) * 4.0 + 2.0
    ll = np.zeros((M, K), dtype=np.float64)
    # Sharp observation at bin 0 (0 deg) and bin 9 (+35 deg) with unobserved gap in between
    sig_r = math.radians(3.0)
    ll[0] = -0.5 * (opr.wrap_rad(phis - 0.0) / sig_r) ** 2
    ll[-1] = -0.5 * (opr.wrap_rad(phis - math.radians(35.0)) / sig_r) ** 2
    w_eff = np.zeros(M, dtype=np.float64)
    w_eff[0] = 1.0
    w_eff[-1] = 1.0

    def _run_with_ex(ex_val: float) -> dict[str, np.ndarray]:
        sb = {
            "t_b": t_b,
            "t_glob_b": t_b,
            "ll": ll.copy(),
            "w_eff": w_eff.copy(),
            "ex1g_bin": np.full(M, ex_val, dtype=np.float64),
            "calibration": False,
        }
        return ah44._run_arm_hmm_chain_1d_v44(
            [sb], [], [], False, phis,
            opr._logsumexp_1d, opr._circular_convolve_log, opr._make_wrapped_gaussian_kernel,
        )[0]

    res_calm = _run_with_ex(0.0)
    res_highg = _run_with_ex(2.0)
    res_extreme = _run_with_ex(50.0)

    # Mid-gap uncertainty must lift strictly monotonically with high-G excess
    assert float(res_highg["sig_sm"][M // 2]) > float(res_calm["sig_sm"][M // 2]) + 3.0
    # Extreme-G must stay 100% finite and bounded <= 180 deg
    assert np.all(np.isfinite(res_extreme["th_sm"]))
    assert np.all(np.isfinite(res_extreme["sig_sm"]))
    assert float(np.max(res_extreme["sig_sm"])) <= 180.0


def test_v44_static_desk_parked_and_collinear_gating() -> None:
    """Static desk, parked posture (+-2.0 s margin), and collinear bins yield obs_yaw == 0 and zero pull."""
    # Case A: Active session with a seated dead zone [16..32 s] -> +-2.0 s margin [14..34 s] must have obs_yaw == 0
    sess, sps, arr = _build_v44_kinematic_session(dur_s=48.0, fs=100.0, true_phi_l_deg=20.0, true_phi_r_deg=-20.0)
    t = sess["t"]
    arr["post_sit"][(t >= 16.0) & (t <= 32.0)] = True
    arr["post_up"][(t >= 16.0) & (t <= 32.0)] = False

    ah44.solve_arm_controller_yaw_chains_v44(
        sess, sps, [[0]], arr["R_al"], arr["aw_al"], arr["yaw_out"], arr["sig_out"],
        arr["obs_y"], arr["u_hat"], arr["post_up"], arr["post_sit"], arr["post_kneel"], arr["post_lie"],
        _v44_helpers(), obs_mount_clean=arr["obs_mnt"], d_eff_out=arr["d_eff_out"],
    )
    pad_win = (t >= 14.05) & (t <= 33.95)
    assert np.all(arr["obs_y"][pad_win, 7] == 0.0), "L_UA obs_yaw leaked inside +-2.0 s seated margin"
    assert np.all(arr["obs_y"][pad_win, 8] == 0.0), "R_UA obs_yaw leaked inside +-2.0 s seated margin"
    # Active regions well outside the seated window still observe cleanly
    assert float(np.mean(arr["obs_y"][(t >= 3.0) & (t <= 11.0), 7])) > 0.5
    assert float(np.mean(arr["obs_y"][(t >= 37.0) & (t <= 45.0), 7])) > 0.5

    # Case B: Completely static desk / parked upright pose -> zero pull, obs_yaw == 0.0 everywhere
    sess_st, sps_st, arr_st = _build_v44_kinematic_session(
        dur_s=24.0, fs=100.0, true_phi_l_deg=25.0, true_phi_r_deg=-25.0, static_mode=True
    )
    solved_st = ah44.solve_arm_controller_yaw_chains_v44(
        sess_st, sps_st, [[0]], arr_st["R_al"], arr_st["aw_al"], arr_st["yaw_out"], arr_st["sig_out"],
        arr_st["obs_y"], arr_st["u_hat"], arr_st["post_up"], arr_st["post_sit"], arr_st["post_kneel"], arr_st["post_lie"],
        _v44_helpers(), obs_mount_clean=arr_st["obs_mnt"], d_eff_out=arr_st["d_eff_out"],
    )
    assert not bool(solved_st[0, 0]) and not bool(solved_st[0, 1]), "Static desk pose must not solve/pull arm yaw"
    assert np.all(arr_st["obs_y"][:, 7:9] == 0.0)
    assert np.all(arr_st["yaw_out"][:, 7:9] == 0.0)

    # Case C: Active moving body + moving hand with zero elbow-accel and collinear Ch1 (sch_eff < 0.25)
    # Must be gated out strictly by the sch_eff < 0.25 branch (obs_yaw == 0, zero pull).
    sess_col, sps_col, arr_col = _build_v44_kinematic_session(
        dur_s=24.0, fs=100.0, true_phi_l_deg=25.0, true_phi_r_deg=-25.0, static_mode=False
    )
    # Keep active HMD walking and hand velocity > 0.10 m/s, but zero out arm IMU accel so w_acc == 0
    # and spy/wrap build_arm_bin_logliks to return synthetic collinear sch_eff = 0.12 < 0.25 with non-zero Ch1 ll.
    sess_col["a_w_0"][:, 7:9] = 0.0
    helpers_col = _v44_helpers()
    real_build = helpers_col["build_arm_bin_logliks"]

    def _collinear_build(*args, **kwargs):
        tb, ll_b, w_b, nvb, idxv, sch_b = real_build(*args, **kwargs)
        ll_fake = np.zeros_like(ll_b)
        phis_g = np.radians(np.linspace(-180.0, 180.0, ll_b.shape[1], endpoint=False))
        ll_fake[:] = -0.5 * (opr.wrap_rad(phis_g - math.radians(30.0)) / math.radians(5.0)) ** 2
        sch_fake = dict(sch_b)
        sch_fake["sch_eff"] = np.full_like(sch_b["sch_eff"], 0.12)
        sch_fake["alpha_loc"] = np.ones_like(sch_b["alpha_loc"])
        sch_fake["w_raw"] = np.ones_like(sch_b["w_raw"])
        sch_fake["I_pp"] = np.full_like(sch_b["I_pp"], 100.0)
        sch_fake["I_dd"] = np.full_like(sch_b["I_dd"], 100.0)
        return tb, ll_fake, np.ones_like(w_b), nvb, idxv, sch_fake

    helpers_col["build_arm_bin_logliks"] = _collinear_build
    solved_col = ah44.solve_arm_controller_yaw_chains_v44(
        sess_col, sps_col, [[0]], arr_col["R_al"], arr_col["aw_al"], arr_col["yaw_out"], arr_col["sig_out"],
        arr_col["obs_y"], arr_col["u_hat"], arr_col["post_up"], arr_col["post_sit"],
        arr_col["post_kneel"], arr_col["post_lie"], helpers_col,
        obs_mount_clean=arr_col["obs_mnt"], d_eff_out=arr_col["d_eff_out"],
    )
    assert not bool(solved_col[0, 0]) and not bool(solved_col[0, 1]), "Collinear sch_eff < 0.25 must be gated out"
    assert np.all(arr_col["obs_y"][:, 7:9] == 0.0)
    assert np.all(arr_col["yaw_out"][:, 7:9] == 0.0)


def test_v44_no_controller_zero_obs_and_degenerate_inputs_safe() -> None:
    """No-controller sessions yield 0.0% arm obs_yaw, 0 NaN/Inf; empty/NaN degenerate inputs never crash."""
    sess, sps, arr = _build_v44_kinematic_session(dur_s=16.0, fs=100.0)
    sess["raw"]["native_connected"][:, 1:3] = False
    solved = ah44.solve_arm_controller_yaw_chains_v44(
        sess, sps, [[0]], arr["R_al"], arr["aw_al"], arr["yaw_out"], arr["sig_out"],
        arr["obs_y"], arr["u_hat"], arr["post_up"], arr["post_sit"], arr["post_kneel"], arr["post_lie"],
        _v44_helpers(), obs_mount_clean=arr["obs_mnt"], d_eff_out=arr["d_eff_out"],
    )
    assert not np.any(solved)
    assert np.all(arr["obs_y"][:, 7:9] == 0.0)
    for k in ("R_al", "aw_al", "yaw_out", "sig_out", "obs_y"):
        assert np.all(np.isfinite(arr[k]))

    # Empty sub_spans / empty chains
    solved_empty = ah44.solve_arm_controller_yaw_chains_v44(
        sess, [], [], arr["R_al"], arr["aw_al"], arr["yaw_out"], arr["sig_out"],
        arr["obs_y"], arr["u_hat"], arr["post_up"], arr["post_sit"], arr["post_kneel"], arr["post_lie"],
        _v44_helpers(),
    )
    assert solved_empty.shape == (0, 2)

    # NaN-corrupted arm IMU samples must stay finite and crash-free
    sess_nan, sps_nan, arr_nan = _build_v44_kinematic_session(dur_s=20.0, fs=100.0)
    sess_nan["a_w_0"][100:150, 7] = np.nan
    sess_nan["R_meas_0"][200:220, 8] = np.nan
    sess_nan["fresh_raw"][100:150, 7] = False
    sess_nan["fresh_raw"][200:220, 8] = False
    ah44.solve_arm_controller_yaw_chains_v44(
        sess_nan, sps_nan, [[0]], arr_nan["R_al"], arr_nan["aw_al"], arr_nan["yaw_out"], arr_nan["sig_out"],
        arr_nan["obs_y"], arr_nan["u_hat"], arr_nan["post_up"], arr_nan["post_sit"],
        arr_nan["post_kneel"], arr_nan["post_lie"], _v44_helpers(),
    )
    assert np.all(np.isfinite(arr_nan["yaw_out"]))
    assert np.all(np.isfinite(arr_nan["sig_out"]))
    assert np.all(np.isfinite(arr_nan["obs_y"]))


def test_v44_body_slots_0_to_6_exact_invariance() -> None:
    """Pass 2 Stage 4 solve_arm_controller_yaw_chains_v44 leaves body slots 0..6 bit-identical (0.000000 deg)."""
    sess, sps, arr = _build_v44_kinematic_session(dur_s=24.0, fs=100.0, true_phi_l_deg=22.0, true_phi_r_deg=-19.0)
    n = sess["n"]
    rng = np.random.default_rng(20261217)

    body_yaw = rng.uniform(-30.0, 30.0, size=(n, 7))
    body_sig = rng.uniform(2.0, 20.0, size=(n, 7))
    body_obs = rng.uniform(0.0, 1.0, size=(n, 7))
    body_mnt = rng.uniform(0.0, 1.0, size=(n, 7))
    body_aw = rng.normal(0.0, 1.2, size=(n, 7, 3))
    body_R = np.empty((n, 7, 3, 3), dtype=np.float64)
    for k in range(7):
        body_R[:, k] = rot_y_mat(np.radians(body_yaw[:, k]))

    arr["yaw_out"][:, :7] = body_yaw
    arr["sig_out"][:, :7] = body_sig
    arr["obs_y"][:, :7] = body_obs
    arr["obs_mnt"][:, :7] = body_mnt
    arr["aw_al"][:, :7] = body_aw
    arr["R_al"][:, :7] = body_R
    body_u_edges = arr["u_hat"][:, [0, 1, 2, 3, 4, 5, 8], :].copy()

    ah44.solve_arm_controller_yaw_chains_v44(
        sess, sps, [[0]], arr["R_al"], arr["aw_al"], arr["yaw_out"], arr["sig_out"],
        arr["obs_y"], arr["u_hat"], arr["post_up"], arr["post_sit"], arr["post_kneel"], arr["post_lie"],
        _v44_helpers(), obs_mount_clean=arr["obs_mnt"], d_eff_out=arr["d_eff_out"],
    )

    assert np.array_equal(arr["yaw_out"][:, :7], body_yaw)
    assert np.array_equal(arr["sig_out"][:, :7], body_sig)
    assert np.array_equal(arr["obs_y"][:, :7], body_obs)
    assert np.array_equal(arr["obs_mnt"][:, :7], body_mnt)
    assert np.array_equal(arr["aw_al"][:, :7], body_aw)
    assert np.array_equal(arr["R_al"][:, :7], body_R)
    assert np.array_equal(arr["u_hat"][:, [0, 1, 2, 3, 4, 5, 8], :], body_u_edges)


def test_v44_pass_b_total_w_zero_no_fallback_to_pass_a() -> None:
    """When Pass B unmasks all bins as collinear (total_w_b == 0.0), do NOT fall back to Pass A."""
    sess, sps, arr = _build_v44_kinematic_session(
        dur_s=24.0, fs=100.0, true_phi_l_deg=25.0, true_phi_r_deg=-25.0, static_mode=False
    )
    sess["a_w_0"][:, 7:9] = 0.0
    helpers = _v44_helpers()
    real_build = helpers["build_arm_bin_logliks"]
    call_counts = {"pass_a": 0, "pass_b": 0}

    def _pass_a_ok_pass_b_collinear(*args, **kwargs):
        tb, ll_b, w_b, nvb, idxv, sch_b = real_build(*args, **kwargs)
        phi_ref_bins = kwargs.get("phi_ref_bins")
        ll_fake = np.zeros_like(ll_b)
        phis_g = np.radians(np.linspace(-180.0, 180.0, ll_b.shape[1], endpoint=False))
        ll_fake[:] = -0.5 * (opr.wrap_rad(phis_g - math.radians(30.0)) / math.radians(5.0)) ** 2
        sch_fake = dict(sch_b)
        sch_fake["alpha_loc"] = np.ones_like(sch_b["alpha_loc"])
        sch_fake["w_raw"] = np.ones_like(sch_b["w_raw"])
        sch_fake["I_pp"] = np.full_like(sch_b["I_pp"], 100.0)
        sch_fake["I_dd"] = np.full_like(sch_b["I_dd"], 100.0)
        sch_fake["I_pd"] = np.zeros_like(sch_b["I_pd"])
        if phi_ref_bins is None:
            call_counts["pass_a"] += 1
            sch_fake["sch_eff"] = np.full_like(sch_b["sch_eff"], 0.80)
        else:
            call_counts["pass_b"] += 1
            sch_fake["sch_eff"] = np.full_like(sch_b["sch_eff"], 0.10)
        return tb, ll_fake, np.ones_like(w_b), nvb, idxv, sch_fake

    helpers["build_arm_bin_logliks"] = _pass_a_ok_pass_b_collinear
    solved = ah44.solve_arm_controller_yaw_chains_v44(
        sess, sps, [[0]], arr["R_al"], arr["aw_al"], arr["yaw_out"], arr["sig_out"],
        arr["obs_y"], arr["u_hat"], arr["post_up"], arr["post_sit"],
        arr["post_kneel"], arr["post_lie"], helpers,
        obs_mount_clean=arr["obs_mnt"], d_eff_out=arr["d_eff_out"],
    )
    assert call_counts["pass_a"] == 2 and call_counts["pass_b"] == 2
    assert not bool(solved[0, 0]) and not bool(solved[0, 1]), "Pass B total_w_b == 0 must NOT fall back to Pass A"
    assert np.all(arr["obs_y"][:, 7:9] == 0.0)
    assert np.all(arr["yaw_out"][:, 7:9] == 0.0)


def test_v44_position_only_controller_populates_v_hand_bin_and_ch1_recovers() -> None:
    """Position-only streams (native_rot=None or zero-norm hand_rot) populate v_hand_bin and recover via Ch1."""
    true_l, true_r = 24.0, -26.0

    def _build_ch1_rich_session() -> tuple[dict, list[dict], dict[str, np.ndarray]]:
        sess, sps, arr = _build_v44_kinematic_session(
            dur_s=44.0, fs=100.0, true_phi_l_deg=true_l, true_phi_r_deg=true_r, chest_yaw_corrupt_deg=0.0
        )
        t = sess["t"]
        bo = sess["bo"]
        ws, sd = 0.5 * bo["shouldersWidth"], bo["shouldersDistance"]
        l_ua, l_la = bo["upperArmLength"], bo["lowerArmLength"]
        d_eff = l_la + opr._ARM_HMM_GRIP_CTRL_M
        p_nk = sess["ph"] + bo["headShift"] * sess["rh"][:, :, 2] - bo["neckLength"] * sess["rh"][:, :, 1]
        for arm_k, nc_i, sgn, phi_deg in ((7, 1, -1.0, true_l), (8, 2, +1.0, true_r)):
            ph_off = 0.0 if arm_k == 7 else 0.9
            # Raised, varying upper-arm pose + independent multi-azimuth forearm swing
            # so Ch1 forearm-sphere geometry has strong non-collinear sch_eff > 0.40 and v_hand ~ 0.5 m/s.
            rx_a = 0.70 + 0.35 * np.sin(2.0 * math.pi * 0.31 * t + ph_off)
            ry_a = 0.65 * np.cos(2.0 * math.pi * 0.23 * t + ph_off)
            rz_a = sgn * (0.75 + 0.35 * np.sin(2.0 * math.pi * 0.29 * t + ph_off))
            R_arm_true = _rot_xyz_mats(rx_a, ry_a, rz_a)
            p_sh = p_nk + np.array([sgn * ws, -sd, 0.0], dtype=np.float64)
            p_el = p_sh - l_ua * R_arm_true[:, :, 1]
            # Forearm unit vector sweeping across azimuth & elevation around bent elbow (~90 deg)
            az = 1.4 * np.sin(2.0 * math.pi * 0.43 * t + ph_off)
            el = 0.45 * np.cos(2.0 * math.pi * 0.37 * t + ph_off)
            u_fa = np.stack([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)], axis=-1)
            p_hand = p_el + d_eff * u_fa
            R_drift_inv = rot_y_mat(-math.radians(phi_deg))
            sess["R_meas_0"][:, arm_k] = np.einsum("ij,njk->nik", R_drift_inv, R_arm_true)
            arr["R_al"][:, arm_k] = sess["R_meas_0"][:, arm_k].copy()
            sess["a_w_0"][:, arm_k] = 0.0
            arr["aw_al"][:, arm_k] = 0.0
            sess["raw"]["native_pos"][:, nc_i] = p_hand
        return sess, sps, arr

    sess_full, sps_full, arr_full = _build_ch1_rich_session()
    bo = sess_full["bo"]
    ws, sd = 0.5 * bo["shouldersWidth"], bo["shouldersDistance"]
    l_ua, l_la = bo["upperArmLength"], bo["lowerArmLength"]
    d_eff_init = l_la + opr._ARM_HMM_GRIP_CTRL_M
    dead_all = arr_full["post_sit"] | arr_full["post_kneel"] | arr_full["post_lie"]

    # Reference full-6DoF span accel for bit-exact parity check when hand_rot IS valid
    sp_a_full = ah44._prepare_span_accel_v44(
        sess_full, sps_full[0], arr_full["R_al"][:, 2], arr_full["u_hat"],
        sess_full["raw"]["pause_tracking"], dead_all, bo, ws, sd, l_ua, d_eff_init,
        opr._detect_ctrl_optical_glitch_mask,
    )
    for arm_k in (7, 8):
        ad_full = sp_a_full["arms"][arm_k]
        assert ad_full["valid"] is True
        assert np.array_equal(ad_full["valid_pos"], ad_full["valid_opt"])

    K = opr._ARM_HMM_K_GRID
    phis = np.radians(np.linspace(-180.0, 180.0, K, endpoint=False))
    t_edges = np.linspace(0.0, float(sess_full["t"][-1]), 8)

    for mode in ("rot_none", "rot_zero"):
        sess, sps, arr = _build_ch1_rich_session()
        if mode == "rot_none":
            sess["raw"]["native_rot"] = None
        else:
            sess["raw"]["native_rot"][:, 1:3, :] = 0.0

        sp_a = ah44._prepare_span_accel_v44(
            sess, sps[0], arr["R_al"][:, 2], arr["u_hat"],
            sess["raw"]["pause_tracking"], dead_all, bo, ws, sd, l_ua, d_eff_init,
            opr._detect_ctrl_optical_glitch_mask,
        )
        for arm_k in (7, 8):
            ad = sp_a["arms"][arm_k]
            assert ad["valid"] is False, f"{mode}: elbow-accel must stay gated off without valid hand_rot"
            assert "valid_pos" in ad and int(np.sum(ad["valid_pos"])) > 2000
            assert np.array_equal(ad["v_hand_xz"], sp_a_full["arms"][arm_k]["v_hand_xz"])
            acc_b = ah44._build_accel_bin_logliks_v44(
                sp_a, arm_k, np.array([0.0, 0.14, -0.28]), t_edges, phis
            )
            assert np.all(acc_b["w_acc"] == 0.0), f"{mode}: w_acc must be 0 without hand_rot"
            assert float(np.mean(acc_b["v_hand_bin"])) > 0.35, f"{mode}: v_hand_bin must reflect ~0.5 m/s hand motion"

        solved = ah44.solve_arm_controller_yaw_chains_v44(
            sess, sps, [[0]], arr["R_al"], arr["aw_al"], arr["yaw_out"], arr["sig_out"],
            arr["obs_y"], arr["u_hat"], arr["post_up"], arr["post_sit"],
            arr["post_kneel"], arr["post_lie"], _v44_helpers(),
            obs_mount_clean=arr["obs_mnt"], d_eff_out=arr["d_eff_out"],
        )
        assert bool(solved[0, 0]) and bool(solved[0, 1]), f"{mode}: Ch1 must solve both arms"
        sl = slice(400, 2400)
        err_l = float(np.median(np.abs(wrap_deg(arr["yaw_out"][sl, 7] - true_l))))
        err_r = float(np.median(np.abs(wrap_deg(arr["yaw_out"][sl, 8] - true_r))))
        assert err_l < 4.0, f"{mode}: L_UA Ch1 recovery error too large: {err_l:.2f} deg"
        assert err_r < 4.0, f"{mode}: R_UA Ch1 recovery error too large: {err_r:.2f} deg"
        assert float(np.mean(arr["obs_y"][sl, 7])) > 0.50
        assert float(np.mean(arr["obs_y"][sl, 8])) > 0.50


def test_v44_single_nan_chest_accel_and_hmd_pos_does_not_poison_cumsum() -> None:
    """Single NaN on !bad_global chest accel or HMD pos must be sanitized before _win_sum / cumsum."""
    true_l, true_r = 26.0, -29.0
    sess, sps, arr = _build_v44_kinematic_session(
        dur_s=28.0, fs=100.0, true_phi_l_deg=true_l, true_phi_r_deg=true_r, chest_yaw_corrupt_deg=0.0
    )
    # Single NaN on a !bad_global chest frame + stale chest spike (fresh_raw[:, 2] == False)
    sess["a_w_0"][500, 2] = np.nan
    sess["bad_global"][500] = False
    sess["fresh_raw"][500, 2] = True
    sess["a_w_0"][510, 2] = 1e6
    sess["fresh_raw"][510, 2] = False

    bo = sess["bo"]
    ws, sd = 0.5 * bo["shouldersWidth"], bo["shouldersDistance"]
    l_ua, l_la = bo["upperArmLength"], bo["lowerArmLength"]
    d_eff_init = l_la + opr._ARM_HMM_GRIP_CTRL_M
    dead_all = arr["post_sit"] | arr["post_kneel"] | arr["post_lie"]

    sp_a = ah44._prepare_span_accel_v44(
        sess, sps[0], arr["R_al"][:, 2], arr["u_hat"],
        sess["raw"]["pause_tracking"], dead_all, bo, ws, sd, l_ua, d_eff_init,
        opr._detect_ctrl_optical_glitch_mask,
    )
    assert np.all(np.isfinite(sp_a["a_ch_norm"]))
    assert sp_a["a_ch_norm"][500] == 0.0
    assert sp_a["a_ch_norm"][510] == 0.0

    K = opr._ARM_HMM_K_GRID
    phis = np.radians(np.linspace(-180.0, 180.0, K, endpoint=False))
    t_edges = np.linspace(0.0, float(sess["t"][-1]), 8)
    acc_b = ah44._build_accel_bin_logliks_v44(
        sp_a, 7, np.array([-0.035, 0.145, -0.285]), t_edges, phis
    )
    assert np.all(np.isfinite(acc_b["a_ch_bin"]))
    assert np.all(np.isfinite(acc_b["w_acc"]))
    assert np.all(np.isfinite(acc_b["ll_acc"]))
    # Bins strictly after frame 500 (t > 5.0 s, bins 2..6) must remain healthy (cumsum not poisoned!)
    assert float(np.sum(acc_b["w_acc"][2:])) > 2.0

    solved = ah44.solve_arm_controller_yaw_chains_v44(
        sess, sps, [[0]], arr["R_al"], arr["aw_al"], arr["yaw_out"], arr["sig_out"],
        arr["obs_y"], arr["u_hat"], arr["post_up"], arr["post_sit"],
        arr["post_kneel"], arr["post_lie"], _v44_helpers(),
        obs_mount_clean=arr["obs_mnt"], d_eff_out=arr["d_eff_out"],
    )
    assert bool(solved[0, 0]) and bool(solved[0, 1])
    for k in ("yaw_out", "sig_out", "obs_y", "R_al", "aw_al"):
        assert np.all(np.isfinite(arr[k])), f"Non-finite value in {k} after single chest NaN"
    sl = slice(400, 2400)
    assert float(np.median(np.abs(wrap_deg(arr["yaw_out"][sl, 7] - true_l)))) < 2.5
    assert float(np.median(np.abs(wrap_deg(arr["yaw_out"][sl, 8] - true_r)))) < 2.5
    assert float(np.mean(arr["obs_y"][sl, 7])) > 0.60

    # Also verify single NaN in ph (v_hmd_xz & phi_tri_deg sanitization before _win_sum)
    sess_ph, sps_ph, arr_ph = _build_v44_kinematic_session(dur_s=20.0, fs=100.0)
    sess_ph["ph"][600] = np.nan
    sess_ph["bad_global"][600] = False
    sp_a_ph = ah44._prepare_span_accel_v44(
        sess_ph, sps_ph[0], arr_ph["R_al"][:, 2], arr_ph["u_hat"],
        sess_ph["raw"]["pause_tracking"], arr_ph["post_sit"], bo, ws, sd, l_ua, d_eff_init,
        opr._detect_ctrl_optical_glitch_mask,
    )
    assert np.all(np.isfinite(sp_a_ph["v_hmd_xz"]))
    assert np.all(np.isfinite(sp_a_ph["arms"][7]["phi_tri_deg"]))
    acc_b_ph = ah44._build_accel_bin_logliks_v44(
        sp_a_ph, 7, np.array([-0.035, 0.145, -0.285]), np.linspace(0.0, 20.0, 6), phis
    )
    assert np.all(np.isfinite(acc_b_ph["v_hmd_bin"]))
    assert np.all(np.isfinite(acc_b_ph["w_acc"]))
    assert float(np.sum(acc_b_ph["w_acc"][2:])) > 1.0


def test_sync_to_spark_skip_jar_flag_and_manifest() -> None:
    """sync_to_spark.py exposes --skip-jar (default False) and omits dist/slimevr.jar when set."""
    import sync_to_spark as s2s

    args_def = s2s.parse_args(["--code-only", "--dry-run"])
    assert args_def.skip_jar is False
    args_skip = s2s.parse_args(["--code-only", "--skip-jar", "--dry-run"])
    assert args_skip.skip_jar is True

    items_skip = s2s.collect_local_manifest(include_full=False, skip_jar=True)
    assert "dist/slimevr.jar" not in items_skip
    assert any(k.startswith("tools/") for k in items_skip)

    if s2s.DEFAULT_JAR.is_file():
        items_def = s2s.collect_local_manifest(include_full=False, skip_jar=False)
        assert "dist/slimevr.jar" in items_def


def test_ref_v4_4_files_pure_ascii_and_no_fixb_hook() -> None:
    """All promoted/modified ref_v4_4 files are pure ASCII (0 bytes > 127) and FixB hook is absent."""
    paths = (
        TOOLS_DIR / "arm_hmm_v4_4.py",
        TOOLS_DIR / "offline_pose_reconstructor.py",
        Path(__file__).resolve(),
        TOOLS_DIR / "sync_to_spark.py",
        TOOLS_DIR / "RefSeededReplayRunner.java",
        REPO_ROOT / "BACKLOG.md",
    )
    for p in paths:
        raw = p.read_bytes()
        bad = [b for b in raw if b > 127]
        assert not bad, f"Non-ASCII byte(s) found in {p}: {bad[:5]}"

    runner_src = (TOOLS_DIR / "RefSeededReplayRunner.java").read_text(encoding="ascii")
    assert "seedCalibratedArmCh2" not in runner_src, "Uncommitted FixB hook must stay removed"
    assert "seedStrapsFromPostMountReference" in runner_src, "Bug #2 Ry(-m) strap conversion must stay intact"


def test_v44_slimehr2_raw_openvr_plus_z_vs_slimehr1_minus_z_prior_and_recovery() -> None:
    """SLIMEHR2 (optical_openvr_active=True) selects +Z r_prior; SLIMEHR1 (False/absent) selects -Z."""
    d_eff = 0.40
    l_la = 0.285

    # Empty acc_spans triggers fallback directly to r_prior, exposing exact Z sign
    empty_span = [{"arms": {7: {"valid": False}, 8: {"valid": False}}}]
    r_m = ah44._estimate_r_el_ctrl_yaw_invariant(empty_span, 7, d_eff, l_la, ctrl_z_sign=-1.0)
    r_p = ah44._estimate_r_el_ctrl_yaw_invariant(empty_span, 7, d_eff, l_la, ctrl_z_sign=+1.0)
    assert r_m[2] < -0.30 and r_p[2] > +0.30
    assert abs(r_m[2] + r_p[2]) < 1e-12
    assert abs(r_m[1] - r_p[1]) < 1e-12

    # End-to-end synthetic check: rotate controller frame by Ry(180) (RAW OpenVR +Z)
    # and mark optical_openvr_active=True; Pass A + Pass B must recover true arm yaw cleanly.
    true_l, true_r = -18.0, -11.0
    sess, sps, arr = _build_v44_kinematic_session(
        dur_s=26.0, fs=100.0, true_phi_l_deg=true_l, true_phi_r_deg=true_r, chest_yaw_corrupt_deg=0.0
    )
    # Right-multiply native_rot[:, 1:3] by Ry(180): [x, y, z, w] -> [-z, w, x, -y]
    q_hh = sess["raw"]["native_rot"][:, 1:3].copy()
    q_raw = np.empty_like(q_hh)
    q_raw[..., 0] = -q_hh[..., 2]
    q_raw[..., 1] = q_hh[..., 3]
    q_raw[..., 2] = q_hh[..., 0]
    q_raw[..., 3] = -q_hh[..., 1]
    sess["raw"]["native_rot"][:, 1:3] = q_raw
    sess["raw"]["optical_openvr_active"] = np.ones((len(sess["t"]), 3), dtype=bool)

    solved = ah44.solve_arm_controller_yaw_chains_v44(
        sess, sps, [[0]], arr["R_al"], arr["aw_al"], arr["yaw_out"], arr["sig_out"],
        arr["obs_y"], arr["u_hat"], arr["post_up"], arr["post_sit"],
        arr["post_kneel"], arr["post_lie"], _v44_helpers(),
        obs_mount_clean=arr["obs_mnt"], d_eff_out=arr["d_eff_out"],
    )
    assert bool(solved[0, 0]) and bool(solved[0, 1])
    sl = slice(400, 2200)
    err_l = float(np.median(np.abs(wrap_deg(arr["yaw_out"][sl, 7] - true_l))))
    err_r = float(np.median(np.abs(wrap_deg(arr["yaw_out"][sl, 8] - true_r))))
    assert err_l < 2.5, f"SLIMEHR2 L_UA yaw recovery failed: med_err={err_l:.2f} deg"
    assert err_r < 2.5, f"SLIMEHR2 R_UA yaw recovery failed: med_err={err_r:.2f} deg"
