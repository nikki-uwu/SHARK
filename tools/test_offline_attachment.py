"""Known-geometry checks for the native offline attachment and neck residual."""

import numpy as np
from scipy.spatial.transform import Rotation
import offline_attachment as att
import offline_pose_reconstructor as off
from forensic_reconstruct import EDGES, rot_y_mat


def test_endpoint_jacobian():
    rng = np.random.default_rng(350)
    state = rng.normal(size=6) * 0.1
    K = rng.normal(size=(20, 3, 3))
    L = Rotation.random(20, random_state=rng).as_matrix()
    a = rng.normal(size=(20, 3))
    args = (2, np.array([-0.18, 0.13, 0]), K, a, L, {2: np.arange(6)})
    _, J = att._endpoint(state, *args)
    for i in range(6):
        step = np.eye(6)[i] * 1.0e-6
        hi = att._endpoint(state + step, *args)[0]
        lo = att._endpoint(state - step, *args)[0]
        np.testing.assert_allclose((hi - lo) / 2.0e-6, J[:, :, i], atol=2.0e-9)


def test_optical_neck_residual_geometry():
    # A rocking rigid chest, an offset IMU, and the optical neck give three
    # independently constructed world-space point trajectories.
    t = np.arange(3601) / 180.0
    bo = off.DEFAULT_FULL_OFFSETS
    ang = 0.45 * np.sin(2 * np.pi * 0.7 * t) + 0.18 * np.cos(2 * np.pi * 1.1 * t)
    R = Rotation.from_rotvec(ang[:, None] * np.array([1.0, 0.0, 0.0])).as_matrix()
    origin = np.c_[0.13 * np.sin(3 * t), 0.08 * np.cos(t), -0.11 * np.sin(1.7 * t)]
    board = np.array([0.032, -0.051, 0.083])
    neck = np.array([0.0, bo["upperChestLength"], 0.0])
    waist = np.array([0.0, -bo["chestLength"], 0.0])
    pb = origin + R @ board
    pn = origin + R @ neck
    from forensic_reconstruct import central_d2_nonuniform

    n = len(t)
    aw = np.zeros((n, 9, 3))
    aw[:, 2] = central_d2_nonuniform(pb, t)
    mats = np.broadcast_to(R[:, None], (n, 9, 3, 3)).copy()
    u = np.zeros((n, 9, 6))
    u[:, 1, 3:] = waist - board
    fresh = np.ones((n, 9), bool)
    edge, *_ = off._compute_dcs_accel_and_wobble(aw, mats, pn, t, u, bo, fresh)
    # Construct an otherwise identical residual with the historical reflected
    # vector. Only the optical-neck lever changes.
    legacy_u = u.copy()
    legacy_u[:, 1, 3:] *= -1
    legacy, *_ = off._compute_dcs_accel_and_wobble(aw, mats, pn, t, legacy_u, bo, fresh)
    mid = slice(360, -360)
    correct = float(np.sqrt(np.mean(edge[mid, 9] ** 2)))
    reflected = float(np.sqrt(np.mean(legacy[mid, 9] ** 2)))
    print("neck residual RMS m/s2, physical and reflected", correct, reflected)
    assert correct < 0.004 and reflected > 0.2


def _attachment_rig(software_up_deg=0.0, physical_up_deg=0.0):
    # Repeated physically possible instantaneous states of an articulated rig.
    # Preserve the fixed bone joints when deriving each child's PCB acceleration.
    rng = np.random.default_rng(137)
    n = 160
    tk = np.arange(8) * 10.0
    layout, d = att._field_layout(np.ones(9, bool))
    anchors, nom = att._anatomy(off.DEFAULT_FULL_OFFSETS)
    center = np.zeros((len(tk), d))
    for k, c in layout.items():
        center[:, c[:3]] = nom[k]
    truth = center.copy()
    c = layout[2]
    truth[:, c[3]] = np.radians(7.0)
    truth[:, c[4]] = np.radians(8.0)
    truth[4:, c[1]] -= 0.08
    truth[4:, c[4]] += np.radians(physical_up_deg)
    Ks = []
    As = []
    Ls = []
    Hs = []

    def skew(u):
        return np.cross(u[:, None, :], np.broadcast_to(np.eye(3), (len(u), 3, 3))).transpose(0, 2, 1)

    for j in range(len(tk)):
        L = np.broadcast_to(np.eye(3), (n, 9, 3, 3)).copy()
        if j >= 4 and software_up_deg:
            L[:, 2] = Rotation.from_rotvec([np.radians(software_up_deg), 0.0, 0.0]).as_matrix()
        K = np.zeros_like(L)
        ac = np.zeros((n, 9, 3))
        for k in range(9):
            R = Rotation.random(n, random_state=rng).as_matrix()
            om = skew(rng.normal(size=(n, 3)) * 2.5)
            K[:, k] = R @ (skew(rng.normal(size=(n, 3)) * 9.0) + om @ om)
        ac[:, 0] = rng.normal(size=(n, 3))

        def lever(k, D):
            cols = layout[k]
            S = np.eye(3)
            if k < 3:
                pitch, roll = truth[j, cols[4:]]
                S = (
                    Rotation.from_rotvec([pitch, 0.0, 0.0]).as_matrix()
                    @ Rotation.from_rotvec([0.0, 0.0, roll]).as_matrix()
                )
            return truth[j, cols[:3]] + S @ D

        for e, p, k, _ in EDGES[:8]:
            ac[:, k] = ac[:, p] + K[:, p] @ lever(p, anchors[e, 0]) - K[:, k] @ lever(k, anchors[e, 1])
        neck = ac[:, 2] + K[:, 2] @ lever(2, anchors[9, 0])
        for k in range(9):
            H = rot_y_mat(-truth[j, layout[k][3]])
            K[:, k] = H @ K[:, k]
            ac[:, k] = ac[:, k] @ H.T
        ac += rng.normal(0, 0.012, size=ac.shape)
        Ks.append(K)
        As.append(ac)
        Ls.append(L)
        Hs.append(neck)
    nn = len(tk) * n
    f = np.arange(nn)
    samples = (
        f,
        np.concatenate(Ks),
        np.concatenate(As),
        np.concatenate(Ls),
        np.ones((nn, 9), bool),
        np.full(nn, 10 / n),
        np.concatenate(Hs),
    )
    blocks = att._data_blocks(samples, np.repeat(tk, n), tk, anchors, layout, False)
    prior = np.ones_like(center) * 6
    link = np.ones((len(tk) - 1, d)) * 5000.0
    att._loosen(link, tk, [dict(start_s=30, end_s=40, tracker="CHEST")], layout)
    center[4:, c[4]] = np.radians(software_up_deg)
    fit, _, _, _, trace = att._fit(center, blocks, layout, center, prior, link)
    jump = 100 * (fit[:4, c[1]].mean() - fit[4:, c[1]].mean())
    pitch = np.degrees([fit[:4, c[4]].mean(), fit[4:, c[4]].mean()])
    heading = np.degrees(fit[:, c[3]].mean())
    print(
        "rig software-up/physical-up, chest travel cm, absolute pitch before/after, room yaw",
        software_up_deg,
        physical_up_deg,
        jump,
        pitch,
        heading,
        trace,
    )
    assert abs(jump - 8) < 0.2 and abs(heading - 7) < 0.3
    np.testing.assert_allclose(pitch, [8.0, 8.0 + physical_up_deg], atol=0.3)
    assert np.all(np.diff(trace["objective"]) <= 1e-8) and trace["stop"] == "objective_and_step"
    return pitch


def test_joint_translation_tilt_and_heading():
    _attachment_rig()


def test_calibration_coordinates_versus_physical_rotation():
    # The same reported +12 degree calibration-axis change. Only the second
    # recording receives a physical shift in the independent acceleration model.
    fixed = _attachment_rig(software_up_deg=12.0, physical_up_deg=0.0)
    changed = _attachment_rig(software_up_deg=12.0, physical_up_deg=12.0)
    assert abs(np.diff(fixed)[0]) < 0.2
    assert np.diff(changed)[0] > 11.7
    # Verify a noncommuting gauge factorization as well.
    anchor = Rotation.from_euler("ZYX", [33.0, 80.0, -27.0], degrees=True).as_matrix()
    ab = np.radians([[8.0, -14.0], [-12.0, 9.0]])
    Y = rot_y_mat(np.radians([-87.0, 56.0]))
    known = anchor @ att._native_tilt(ab) @ Y
    decoded, gauge = att._split_mount(anchor, known)
    np.testing.assert_allclose(decoded, ab, atol=1.0e-12)
    np.testing.assert_allclose(gauge, Y, atol=1.0e-12)


def test_trusted_annotation_identity_and_override():
    import hashlib
    import json
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from unittest.mock import patch

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        f = root / "example.slimebin"
        f.write_bytes(b"right recording")
        annotation = dict(tracker="CHEST", start_s=1.0, end_s=2.0)
        rows = [dict(**annotation, recording_sha256=hashlib.sha256(f.read_bytes()).hexdigest())]
        (root / "example_attachment_events.json").write_text(json.dumps(rows))
        with patch.object(att, "ANNOTATION_DIR", root):
            assert att.resolve_attachment_events(f) == [annotation]
            assert att.resolve_attachment_events(f, []) == []
            assert off.reference_cache_path(f) != off.reference_cache_path(f, attachment_events=[])
            assert off.reference_cache_path(f) == off.reference_cache_path(f, attachment_events=rows)
            f.write_bytes(b"wrong recording reusing name")
            assert att.resolve_attachment_events(f) == []


def test_local_twist_versus_shared_body_turn():
    from offline_knee_attachment import infer_knee_twists

    t = np.arange(0.0, 92.0, 1.0 / 100.0)
    n = len(t)
    I = np.broadcast_to(np.eye(3), (n, 9, 3, 3)).copy()
    phase = np.clip((t - 23.5) / 0.8, 0, 1) - np.clip((t - 63.5) / 0.8, 0, 1)
    bend = np.radians(38 + 21 * np.sin(2 * np.pi * 0.65 * t))
    x = np.zeros((n, 3))
    x[:, 0] = bend
    shin = Rotation.from_rotvec(x).as_matrix()
    # A real whole-body turn must preserve the relative knee's local hinge axis.
    room = rot_y_mat(np.radians(65 * phase))
    mats = I.copy()
    mats[:, 3] = mats[:, 4] = room
    mats[:, 5] = mats[:, 6] = room @ shin

    def solve(R):
        sess = dict(
            t=t,
            fs_hz=100.0,
            slot_present=np.ones(9, bool),
            rc_segments=[dict(s0=0)],
            fresh_raw=np.ones((n, 9), bool),
            bad_global=np.zeros(n, bool),
            L_mount=I,
            r_raw=R,
        )
        return infer_knee_twists(sess, R)

    _, none = solve(mats)
    assert not none
    # Hold the paired sensors in their original world frame, rotate only one
    # thigh PCB on the strap, then put it back again. No handling label enters.
    mats[:, 3] = mats[:, 4] = np.eye(3)
    mats[:, 5] = mats[:, 6] = shin
    mats[:, 4] = rot_y_mat(-np.radians(65 * phase))
    delta, events = solve(mats)
    assert len(events) == 1 and events[0]["tracker"] == 4
    np.testing.assert_allclose(np.median(delta[(t > 30) & (t < 55), 4]), 65.0, atol=0.4)
    np.testing.assert_allclose(delta[(t < 18) | (t > 75), 4], 0.0, atol=1.0e-6)
    print("independent local spin and common-body control", events[0]["correction_deg"], len(none))


def _make_v41_dynamic_session(
    dur_s=24.0,
    fs=100.0,
    chest_yaw_err_deg=7.0,
    arm_scapula_bias_deg=22.0,
    chest_tilt_deg=8.0,
    yaw_reset_s=None,
    yaw_reset_delta_deg=20.0,
    motion_scale=1.0,
):
    """Build a self-consistent 9-tracker synthetic session for V4.1 Stage 5, Pass 2, and inspector tests."""
    rng = np.random.default_rng(4101)
    n = int(round(dur_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    dt = np.full(n, 1.0 / fs, dtype=np.float64)
    bo = dict(off.DEFAULT_FULL_OFFSETS)
    anchors, nominal = att._anatomy(bo)

    rc = np.zeros(n, dtype=np.int32)
    psi_arr = np.zeros((n, 9), dtype=np.float64)
    rc_breaks = []
    if yaw_reset_s is not None:
        i_rst = int(round(yaw_reset_s * fs))
        rc[i_rst:] = 1
        psi_arr[i_rst:, :] = np.radians(yaw_reset_delta_deg)
        rc_breaks = [i_rst]
    rc_jump = np.zeros(n, dtype=bool)
    rc_jump[1:] = rc[1:] != rc[:-1]

    # Smooth 3D hip translation + walking-band oscillations so all joints are excited
    p_hip = np.column_stack([
        motion_scale * (0.18 * np.sin(2.0 * np.pi * 0.65 * t) + 0.06 * np.cos(2.0 * np.pi * 1.15 * t)),
        0.95 + motion_scale * 0.04 * np.sin(2.0 * np.pi * 1.30 * t),
        motion_scale * (0.16 * np.cos(2.0 * np.pi * 0.55 * t) + 0.05 * np.sin(2.0 * np.pi * 1.05 * t)),
    ])

    R_true = np.zeros((n, 9, 3, 3), dtype=np.float64)
    for k in range(9):
        f1 = 0.55 + 0.07 * k
        f2 = 0.85 + 0.05 * k
        f3 = 0.40 + 0.06 * k
        ax = 0.22 * np.sin(2.0 * np.pi * f1 * t + 0.3 * k)
        ay = 0.25 * np.cos(2.0 * np.pi * f2 * t + 0.5 * k)
        az = 0.18 * np.sin(2.0 * np.pi * f3 * t + 0.7 * k)
        R_true[:, k] = Rotation.from_euler("YXZ", np.column_stack([ay, ax, az])).as_matrix()

    # Exact rigid-body FK positions for each bone origin and PCB point
    p_orig = np.zeros((n, 9, 3), dtype=np.float64)
    p_orig[:, 0] = p_hip
    for e, p, c, _ in EDGES[:8]:
        p_orig[:, c] = (
            p_orig[:, p]
            + np.einsum("nij,j->ni", R_true[:, p], anchors[e, 0])
            - np.einsum("nij,j->ni", R_true[:, c], anchors[e, 1])
        )
    p_neck = p_orig[:, 2] + np.einsum("nij,j->ni", R_true[:, 2], anchors[9, 0])
    rh = R_true[:, 2].copy()
    ph = p_neck - bo["headShift"] * rh[:, :, 2] + bo["neckLength"] * rh[:, :, 1]

    # PCB world positions & exact world accelerations
    from forensic_reconstruct import central_d2_nonuniform
    p_pcb = np.zeros((n, 9, 3), dtype=np.float64)
    a_true = np.zeros((n, 9, 3), dtype=np.float64)
    for k in range(9):
        p_pcb[:, k] = p_orig[:, k] - np.einsum("nij,j->ni", R_true[:, k], nominal[k])
        a_true[:, k] = central_d2_nonuniform(p_pcb[:, k], t)

    # Inject true physical chest tilt and yaw errors into R_meas_0 / a_w_0
    L_mount = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    R_meas_0 = R_true.copy()
    a_w_0 = a_true.copy()
    # Apply physical chest pitch tilt so Stage 5 recovers it
    if chest_tilt_deg != 0.0:
        S_tilt = Rotation.from_rotvec([np.radians(chest_tilt_deg), 0.0, 0.0]).as_matrix()
        # Observed bone frame R_meas_0 has S_tilt^T error relative to true bone frame
        R_meas_0[:, 2] = R_true[:, 2] @ S_tilt.T
    # Inject chest world yaw offset (so Stage 2/5 must recover +chest_yaw_err_deg)
    if chest_yaw_err_deg != 0.0:
        H_err = rot_y_mat(-np.radians(chest_yaw_err_deg))
        R_meas_0[:, 2] = H_err @ R_meas_0[:, 2]
        a_w_0[:, 2] = (H_err @ a_w_0[:, 2, :, None])[..., 0]
    # Inject scapular rigid-shoulder yaw bias into arms' world acceleration
    if arm_scapula_bias_deg != 0.0:
        H_arm = rot_y_mat(-np.radians(arm_scapula_bias_deg))
        for k in (7, 8):
            R_meas_0[:, k] = H_arm @ R_meas_0[:, k]
            a_w_0[:, k] = (H_arm @ a_w_0[:, k, :, None])[..., 0]
    # Apply yaw-reset jump into segment 1 (R_meas_0 jumps by -Delta_hw while psi jumps by +Delta_hw)
    if yaw_reset_s is not None:
        i_rst = int(round(yaw_reset_s * fs))
        H_rst = rot_y_mat(np.radians(yaw_reset_delta_deg))
        R_meas_0[i_rst:] = np.einsum("ij,nkjl->nkil", H_rst, R_meas_0[i_rst:])
        a_w_0[i_rst:] = np.einsum("ij,nkj->nki", H_rst, a_w_0[i_rst:])

    r_raw = np.einsum("nkij,nkjl->nkil", rot_y_mat(-psi_arr), R_meas_0)
    a_raw = np.einsum("nkij,nkj->nki", rot_y_mat(-psi_arr), a_w_0)

    q_raw = np.zeros((n, 9, 4), dtype=np.float32)
    for k in range(9):
        q_raw[:, k] = Rotation.from_matrix(r_raw[:, k]).as_quat().astype(np.float32)
    nat_p = np.zeros((n, 3, 3), dtype=np.float32)
    nat_p[:, 0] = ph.astype(np.float32)
    nat_q = np.zeros((n, 3, 4), dtype=np.float32)
    nat_q[:, :, 3] = 1.0
    nat_q[:, 0] = Rotation.from_matrix(rh).as_quat().astype(np.float32)
    nat_c = np.zeros((n, 3), dtype=bool)
    nat_c[:, 0] = True

    starts = [0] + rc_breaks
    ends = rc_breaks + [n]
    rc_segments = []
    for seg_i, (s0, s1) in enumerate(zip(starts, ends)):
        rc_segments.append({
            "seg_idx": seg_i,
            "s0": int(s0),
            "s1": int(s1),
            "rc": int(rc[s0]),
            "reset_type": "start" if seg_i == 0 else "yaw",
            "t_mid": float(np.median(t[s0:s1])),
            "psi_native": psi_arr[s0].copy(),
            "L_native": L_mount[s0].copy(),
            "fit_err_deg": np.zeros(9, dtype=np.float64),
            "active_err_max": 0.0,
            "up_count": int(s1 - s0),
            "n_nontrivial_mount": 9,
            "bad_mount_slots": [],
            "is_explicit_mount": False,
            "is_native_prior": True,
            "L_mount": L_mount[s0].copy(),
            "psi": psi_arr[s0].copy(),
            "mount_conf": np.ones(9, dtype=bool),
            "mount_src": f"native_prior_rc{int(rc[s0])}",
        })

    raw = {
        "n_frames": n,
        "t_s": t.copy(),
        "flags": np.zeros(n, dtype=np.uint32),
        "pause_tracking": np.zeros(n, dtype=bool),
        "native_pos": nat_p,
        "native_rot": nat_q,
        "native_connected": nat_c,
        "native_age_ms": np.zeros((n, 3), dtype=np.float32),
        "imu_raw_rot": q_raw,
        "imu_adj_rot": q_raw.copy(),
        "imu_lin_acc": a_raw.astype(np.float32),
        "imu_connected": np.ones((n, 9), dtype=bool),
        "imu_age_ms": np.zeros((n, 9), dtype=np.float32),
        "pre_pos": np.zeros((n, 12, 3), dtype=np.float32),
        "post_pos": np.zeros((n, 12, 3), dtype=np.float32),
        "pip_deltas": np.zeros((n, 4, 3), dtype=np.float32),
        "resets": [],
        "meta": {"boneOffsets": bo, "finished": True},
    }
    _ = rng
    return {
        "raw": raw,
        "path": "synthetic_v41.slimebin",
        "rec_id": "synthetic_v41.slimebin",
        "n": n,
        "t": t,
        "t_abs": t.copy(),
        "dt": dt,
        "fs_hz": fs,
        "fs_scale": fs / 25.0,
        "rc": rc,
        "rc_jump": rc_jump,
        "gap_jump": np.zeros(n, dtype=bool),
        "bad_global": np.zeros(n, dtype=bool),
        "hmd_frozen": np.zeros(n, dtype=bool),
        "fresh_raw": np.ones((n, 9), dtype=bool),
        "slot_present": np.ones(9, dtype=bool),
        "mode_6t": False,
        "bo": bo,
        "proportions_source": "meta",
        "ph": ph,
        "rh": rh,
        "r_raw": r_raw,
        "r_adj": R_meas_0.copy(),
        "R_meas_0": R_meas_0,
        "a_w_0": a_w_0,
        "L_mount": L_mount,
        "psi": psi_arr,
        "mount_conf": np.ones((n, 9), dtype=bool),
        "global_stand_hmd_y": float(np.percentile(ph[:, 1], 95)),
        "rc_segments": rc_segments,
        "accel_polarity_faults": {},
    }


def test_v41_stage5_arm_lock_and_body_sigma_update():
    sess = _make_v41_dynamic_session(
        dur_s=24.0, fs=100.0, chest_yaw_err_deg=7.0, arm_scapula_bias_deg=22.0, chest_tilt_deg=0.0
    )
    n = sess["n"]
    prep = off._build_prep_slice(sess, 0, n)
    spans = [{"s0": 0, "s1": n, "rc": 0, "split_kind": "rc_only", "prep": prep}]

    yaw_deg = np.zeros((n, 9), dtype=np.float64)
    yaw_deg[:, 7] = -11.5
    yaw_deg[:, 8] = 14.25
    sigma_deg = np.full((n, 9), 25.0, dtype=np.float64)
    sigma_deg[:, 7] = 6.5
    sigma_deg[:, 8] = 8.2
    m_apply = np.zeros((n, 9), dtype=np.float64)
    aligned = sess["R_meas_0"].copy()
    aw = sess["a_w_0"].copy()
    u = np.zeros((n, 9, 6), dtype=np.float64)
    u_ch = np.zeros((n, 3), dtype=np.float64)
    obs_strap = np.zeros((n, 9), dtype=np.float64)
    pcb_to_prox = np.full((n, 9, 3), np.nan, dtype=np.float64)

    aligned_arms_before = aligned[:, 7:9].copy()
    aw_arms_before = aw[:, 7:9].copy()
    yaw_arms_before = yaw_deg[:, 7:9].copy()
    sig_arms_before = sigma_deg[:, 7:9].copy()

    diag, _ = att.recover_attachments(
        sess, spans, yaw_deg, sigma_deg, m_apply, aligned, aw, u, u_ch, obs_strap,
        attachment_events=[], detect_changes=False, pcb_to_prox=pcb_to_prox,
    )

    # 1. Arm extra_world MUST be locked strictly to 0.0 (zero rigid-shoulder yaw pull)
    np.testing.assert_array_equal(yaw_deg[:, 7:9], yaw_arms_before)
    np.testing.assert_array_equal(aligned[:, 7:9], aligned_arms_before)
    np.testing.assert_array_equal(aw[:, 7:9], aw_arms_before)
    np.testing.assert_array_equal(sigma_deg[:, 7:9], sig_arms_before)
    ep_trk = diag["epochs"][0]["trackers"]
    for nm in ("LEFT_UPPER_ARM", "RIGHT_UPPER_ARM"):
        np.testing.assert_allclose(ep_trk[nm]["room_yaw_refinement_deg"], 0.0, atol=0.0)

    # 2. Body slot (CHEST) yaw refined toward +7 deg AND sigma_yaw_deg honestly updated below 25 deg
    chest_yaw_med = float(np.median(yaw_deg[200:-200, 2]))
    chest_sig_med = float(np.median(sigma_deg[200:-200, 2]))
    assert abs(chest_yaw_med - 7.0) < 1.0, f"Expected CHEST yaw ~7 deg, got {chest_yaw_med}"
    assert chest_sig_med < 10.0, f"Expected CHEST sigma_yaw_deg updated below 10 deg, got {chest_sig_med}"
    assert np.all(np.isfinite(pcb_to_prox))

    # 3. Dead-zone control (zero motion): sigma_deg must NOT shrink fictitiously from prior repetition
    sess_dead = _make_v41_dynamic_session(dur_s=24.0, fs=100.0, chest_yaw_err_deg=0.0, arm_scapula_bias_deg=0.0, chest_tilt_deg=0.0)
    sess_dead["R_meas_0"][:] = np.eye(3)
    sess_dead["a_w_0"][:] = 0.0
    sess_dead["ph"][:] = [0.0, 1.55, 0.0]
    sess_dead["rh"][:] = np.eye(3)
    prep_dead = off._build_prep_slice(sess_dead, 0, n)
    spans_dead = [{"s0": 0, "s1": n, "rc": 0, "split_kind": "rc_only", "prep": prep_dead}]
    yaw_dead = np.zeros((n, 9), dtype=np.float64)
    sig_dead = np.full((n, 9), 35.0, dtype=np.float64)
    att.recover_attachments(
        sess_dead, spans_dead, yaw_dead, sig_dead, m_apply,
        sess_dead["R_meas_0"].copy(), sess_dead["a_w_0"].copy(),
        np.zeros((n, 9, 6)), np.zeros((n, 3)), np.zeros((n, 9)),
        attachment_events=[], detect_changes=False,
    )
    np.testing.assert_allclose(sig_dead[:, :7], 35.0, atol=0.5)


def test_v41_arm_hmm_q_and_schur_marginalization():
    assert abs(off._ARM_HMM_Q_DEG_RT_S - 0.30) < 1e-12
    phis = np.radians(np.linspace(-180.0, 180.0, off._ARM_HMM_K_GRID, endpoint=False))
    cos_g, sin_g = np.cos(phis), np.sin(phis)
    l_ua = 0.317
    d_eff = 0.389

    # 1. Verify _run_arm_hmm_chain_1d has zero motion-inflated diffusion / 35 deg intra-segment slip bloat
    t_b = np.arange(0.0, 80.0, 8.0) + 4.0
    ll_synth = np.zeros((len(t_b), len(phis)), dtype=np.float64)
    ll_synth[0] = -0.5 * (off.wrap_rad(phis - np.radians(15.0)) / np.radians(4.0)) ** 2
    ll_synth[0] -= np.max(ll_synth[0])
    sb_still = [dict(t_b=t_b, t_glob_b=t_b, ll=ll_synth, w_eff=np.ones(len(t_b)), calibration=False, physical_motion=np.zeros(len(t_b)))]
    sb_fast = [dict(t_b=t_b, t_glob_b=t_b, ll=ll_synth, w_eff=np.ones(len(t_b)), calibration=False, physical_motion=np.full(len(t_b), 300.0))]
    res_still = off._run_arm_hmm_chain_1d(sb_still, [], [], False, phis)[0]
    res_fast = off._run_arm_hmm_chain_1d(sb_fast, [], [], False, phis)[0]
    np.testing.assert_allclose(res_still["th_sm"], res_fast["th_sm"], atol=1e-12)
    np.testing.assert_allclose(res_still["sig_sm"], res_fast["sig_sm"], atol=1e-12)
    # Check sigma growth over 72 s matches pure q_arm=0.30 deg/sqrt(s): sqrt(4^2 + 0.30^2 * 72) ~ 4.74 deg
    assert res_still["sig_sm"][-1] < 6.0

    # 2. Construct narrow-cone collinear cross-chest vs diverse swinging arm data
    def _build_arm_data(dur_s, diverse, true_phi_deg, d_bias_m):
        fs = 25.0
        n = int(round(dur_s * fs))
        t_sub = np.arange(n, dtype=np.float64) / fs
        if diverse:
            # Arm swings broadly across azimuths and tilts so dd/dphi changes sign
            az = np.radians(110.0 * np.sin(2.0 * np.pi * 0.28 * t_sub))
            tilt_rad = np.radians(52.0 + 18.0 * np.cos(2.0 * np.pi * 0.19 * t_sub))
            h_az = az + np.radians(85.0 * np.cos(2.0 * np.pi * 0.37 * t_sub))
        else:
            # Narrow standing cross-chest cone: constant sign of dd/dphi and steep leverage
            az = np.radians(-35.0 + 3.0 * np.sin(2.0 * np.pi * 0.30 * t_sub))
            tilt_rad = np.radians(28.0 + 2.0 * np.cos(2.0 * np.pi * 0.25 * t_sub))
            h_az = np.radians(45.0 + 3.0 * np.sin(2.0 * np.pi * 0.22 * t_sub))

        # True upper-arm vector u_true = Ry(true_phi) @ u_meas
        u_true = np.column_stack([
            np.sin(tilt_rad) * np.sin(az),
            -np.cos(tilt_rad),
            np.sin(tilt_rad) * np.cos(az),
        ])
        d_true = d_eff + d_bias_m
        # Hand placed at exact distance d_true from true elbow along bent-elbow direction
        fa_dir = np.column_stack([
            np.sin(h_az) * 0.85,
            np.full(n, 0.35),
            np.cos(h_az) * 0.85,
        ])
        fa_dir /= np.linalg.norm(fa_dir, axis=-1, keepdims=True)
        h_rel = l_ua * u_true + d_true * fa_dir
        u_meas = (rot_y_mat(-np.radians(true_phi_deg)) @ u_true[:, :, None])[..., 0]
        A = h_rel[:, 0] * u_meas[:, 0] + h_rel[:, 2] * u_meas[:, 2]
        B = h_rel[:, 0] * u_meas[:, 2] - h_rel[:, 2] * u_meas[:, 0]
        C = np.sum(h_rel * h_rel, axis=-1) + l_ua * l_ua - 2.0 * l_ua * (h_rel[:, 1] * u_meas[:, 1])
        R_amp = np.hypot(A, B)
        return {
            "valid": True,
            "t_sub": t_sub,
            "idx_h": np.arange(n, dtype=np.int64),
            "t_h": t_sub,
            "tilt": np.degrees(tilt_rad),
            "d_shH": np.linalg.norm(h_rel, axis=-1),
            "ok_spd": np.ones(n, dtype=bool),
            "A": A,
            "B": B,
            "C": C,
            "d_min": np.sqrt(np.maximum(1e-12, C - 2.0 * l_ua * R_amp)),
            "d_max": np.sqrt(np.maximum(1e-12, C + 2.0 * l_ua * R_amp)),
        }

    ad_col = _build_arm_data(120.0, diverse=False, true_phi_deg=12.0, d_bias_m=-0.025)
    ad_div = _build_arm_data(120.0, diverse=True, true_phi_deg=12.0, d_bias_m=0.0)
    _, ll_col, w_col, _, _, sch_col = off._build_arm_bin_logliks(ad_col, l_ua, d_eff, cos_g, sin_g, return_schur=True)
    _, ll_div, w_div, _, _, sch_div = off._build_arm_bin_logliks(ad_div, l_ua, d_eff, cos_g, sin_g, return_schur=True)

    mean_sch_col = float(np.mean(sch_col["sch_eff"][sch_col["w_raw"] > 0]))
    mean_sch_div = float(np.mean(sch_div["sch_eff"][sch_div["w_raw"] > 0]))
    mean_alpha_col = float(np.mean(sch_col["alpha"][sch_col["w_raw"] > 0]))
    mean_alpha_div = float(np.mean(sch_div["alpha"][sch_div["w_raw"] > 0]))
    assert mean_sch_col < 0.05, f"Expected collinear sch < 0.05, got {mean_sch_col}"
    assert mean_sch_div > 0.50, f"Expected diverse sch > 0.50, got {mean_sch_div}"
    assert mean_alpha_col < 0.15, f"Expected collinear alpha < 0.15, got {mean_alpha_col}"
    assert mean_alpha_div > 0.70, f"Expected diverse alpha > 0.70, got {mean_alpha_div}"
    assert mean_alpha_div > 4.0 * mean_alpha_col

    # 3. Long diverse vs long collinear (400 s = 50 bins): diverse MUST keep g_scale == 1.0 and
    #    sharp posterior (sig < 10 deg), while long collinear MUST be capped by global Schur.
    ad_div_long = _build_arm_data(400.0, diverse=True, true_phi_deg=12.0, d_bias_m=0.0)
    ad_col_long = _build_arm_data(400.0, diverse=False, true_phi_deg=12.0, d_bias_m=-0.025)
    t_dl, ll_dl, w_dl, _, _, sch_dl = off._build_arm_bin_logliks(ad_div_long, l_ua, d_eff, cos_g, sin_g, return_schur=True)
    _, _, _, _, _, sch_cl = off._build_arm_bin_logliks(ad_col_long, l_ua, d_eff, cos_g, sin_g, return_schur=True)
    assert sch_dl["g_scale"] >= 1.0, f"Long diverse session double-shrunk: g_scale={sch_dl['g_scale']}"
    assert float(np.mean(sch_dl["alpha"][sch_dl["w_raw"] > 0])) > 0.70
    assert sch_cl["g_scale"] < 0.35, f"Long collinear session not globally capped: g_scale={sch_cl['g_scale']}"
    assert float(np.mean(sch_cl["alpha"][sch_cl["w_raw"] > 0])) < 0.08
    sm_dl = off._run_arm_hmm_chain_1d(
        [dict(t_b=t_dl, t_glob_b=t_dl, ll=ll_dl, w_eff=w_dl, calibration=False)],
        [], [], False, phis,
    )[0]
    assert float(np.median(sm_dl["sig_sm"])) < 10.0, f"Long diverse sigma too wide: {float(np.median(sm_dl['sig_sm'])):.2f}"

    # 4. Mixed bout (80 s biased narrow-cone + 40 s diverse unbiased): diverse bout cherry-picks true yaw
    _, ll_col_loc, w_col_loc, _, _, _ = off._build_arm_bin_logliks(
        ad_col, l_ua, d_eff, cos_g, sin_g, apply_chain_schur=False, return_schur=True
    )
    _, ll_div_loc, w_div_loc, _, _, _ = off._build_arm_bin_logliks(
        ad_div, l_ua, d_eff, cos_g, sin_g, apply_chain_schur=False, return_schur=True
    )
    ll_mix = np.vstack([ll_col_loc[:10], ll_div_loc[:5]])
    w_mix = np.concatenate([w_col_loc[:10], w_div_loc[:5]])
    t_mix = np.arange(len(ll_mix), dtype=np.float64) * 8.0 + 4.0
    sm_mix = off._run_arm_hmm_chain_1d(
        [dict(t_b=t_mix, t_glob_b=t_mix, ll=ll_mix, w_eff=w_mix, calibration=False)],
        [], [], False, phis,
    )[0]
    err_deg = np.abs(off.wrap_deg(np.degrees(sm_mix["th_sm"]) - 12.0))
    assert float(np.max(err_deg)) < 3.0, f"Biased collinear bout pulled arm HMM: max err {float(np.max(err_deg)):.2f} deg"


def test_v41_pass2_outer_feedback_loop_and_inspector_npz_roundtrip():
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    sess = _make_v41_dynamic_session(
        dur_s=24.0,
        fs=100.0,
        chest_yaw_err_deg=6.0,
        arm_scapula_bias_deg=20.0,
        chest_tilt_deg=8.0,
        yaw_reset_s=12.0,
        yaw_reset_delta_deg=20.0,
    )
    ref = off.reconstruct_reference(sess, detect_strap_shifts=False, verbose=False, attachment_events=[])

    # Core V4.1+ invariants
    assert ref["ref_algo_version"] == off.REF_ALGO_VERSION
    assert float(ref["max_bone_stretch_mm"]) < 1e-4
    np.testing.assert_array_equal(ref["obs_mount"][:, 7:9], 0.0)
    assert np.all(np.isfinite(ref["R_meas_aligned"]))
    assert np.all(np.isfinite(ref["R_imu_ref"]))
    assert float(np.min(np.linalg.det(ref["R_imu_ref"]))) > 0.999

    # Inspector keys, shapes, dtypes
    t_insp = ref["insp_t_s"]
    assert t_insp.dtype == np.float32 and t_insp.ndim == 1 and len(t_insp) >= 10
    assert np.all(np.diff(t_insp) > 0.0)
    assert ref["insp_reset_t_s"].dtype == np.float32
    assert len(ref["insp_reset_t_s"]) == 1
    assert abs(float(ref["insp_reset_t_s"][0]) - 12.0) < 0.05

    t_len = len(t_insp)
    for k3 in ("insp_p1_pos_cm", "insp_p2_pos_cm", "insp_p1_mount_deg", "insp_p2_mount_deg"):
        arr = ref[k3]
        assert arr.dtype == np.float32 and arr.shape == (t_len, 9, 3), f"Bad {k3}: {arr.dtype} {arr.shape}"
    for k2 in ("insp_p1_yaw_deg", "insp_p2_yaw_deg", "insp_p1_edge_err", "insp_p2_edge_err"):
        arr = ref[k2]
        assert arr.dtype == np.float32 and arr.shape == (t_len, 9), f"Bad {k2}: {arr.dtype} {arr.shape}"

    # Verify continuous unwrapped yaw across the +20 deg pure yaw reset at t=12.0 s
    i_rst_insp = int(np.searchsorted(t_insp, 12.0))
    if 1 <= i_rst_insp < t_len - 1:
        step_hip = abs(float(ref["insp_p2_yaw_deg"][i_rst_insp + 1, 0] - ref["insp_p2_yaw_deg"][i_rst_insp - 1, 0]))
        assert step_hip < 5.0, f"Sawtooth jump at pure yaw reset: {step_hip:.2f} deg"

    # Verify Pass 2 non-degradation on body acceleration edges 0..6
    p1_med = float(np.nanmedian(ref["insp_p1_edge_err"][:, :7]))
    p2_med = float(np.nanmedian(ref["insp_p2_edge_err"][:, :7]))
    assert np.isfinite(p1_med) and np.isfinite(p2_med)
    assert p2_med <= p1_med + 0.15, f"Pass 2 degraded body edge residual: p1={p1_med:.3f} -> p2={p2_med:.3f}"

    # Verify insp_summary_json locked schema
    summ = json.loads(ref["insp_summary_json"])
    assert summ["version"] == 1
    assert summ["ref_algo_version"] == off.REF_ALGO_VERSION
    assert summ["has_pass2"] is True
    assert summ["bone_names"] == ["Hip", "Waist", "Chest", "L_Thigh", "R_Thigh", "L_Shin", "R_Shin", "L_Arm", "R_Arm"]
    assert summ["edge_names"] == [
        "Neck (HMD-CH)", "CH-WA", "WA-HIP", "HIP-LTH", "HIP-RTH",
        "LTH-LSH", "RTH-RSH", "L_UA Hand Reach", "R_UA Hand Reach",
    ]
    assert summ["edge_units"] == ["m/s^2", "m/s^2", "m/s^2", "m/s^2", "m/s^2", "m/s^2", "m/s^2", "cm", "cm"]
    assert summ["bone_incident_edges"] == [[2, 3, 4], [1, 2], [0, 1], [3, 5], [4, 6], [5], [6], [7], [8]]
    assert len(summ["edges"]) == 9 and len(summ["bones"]) == 9
    for ed in summ["edges"]:
        for key in ("idx", "name", "unit", "p1_mean", "p1_p95", "p2_mean", "p2_p95", "delta_mean"):
            assert key in ed
    for bn in summ["bones"]:
        for key in (
            "idx", "name", "p1_edge_mean", "p2_edge_mean", "p1_edge_p95", "p2_edge_p95",
            "edge_unit", "max_pos_shift_cm", "max_mount_shift_deg",
            "p1_p2_yaw_rms_deg", "p1_p2_yaw_max_deg", "present",
        ):
            assert key in bn

    # Verify .ref.npz save / load roundtrip (both direct np.load and _try_load_reference_npz)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        fake_bin = root / "synthetic_v41.slimebin"
        fake_bin.write_bytes(b"synthetic_v41")
        cache_file = root / "synthetic_v41.ref.npz"
        off._save_reference_npz(cache_file, ref, fake_bin, strict_bo=False)
        with np.load(cache_file, allow_pickle=False) as z:
            for k in (
                "insp_t_s", "insp_reset_t_s", "insp_p1_pos_cm", "insp_p2_pos_cm",
                "insp_p1_mount_deg", "insp_p2_mount_deg", "insp_p1_yaw_deg", "insp_p2_yaw_deg",
                "insp_p1_edge_err", "insp_p2_edge_err", "insp_summary_json",
            ):
                assert k in z, f"Missing {k} in saved .ref.npz"
            assert json.loads(str(z["insp_summary_json"].item())) == summ
        reloaded = off._try_load_reference_npz(
            cache_file, fake_bin, ref["ref_algo_hash"], strict_bo=False, events=[], detect_strap_shifts=False
        )
        assert reloaded is not None
        assert reloaded["insp_summary_json"] == ref["insp_summary_json"]
        np.testing.assert_array_equal(reloaded["insp_t_s"], ref["insp_t_s"])
        np.testing.assert_allclose(reloaded["insp_p2_edge_err"], ref["insp_p2_edge_err"], equal_nan=True)


def test_v41_proportion_reset_continuity():
    """Software 'proportion' (geometry_reset) reset must produce zero cliff in pos, mount, or yaw."""
    sess = _make_v41_dynamic_session(
        dur_s=24.0,
        fs=100.0,
        chest_yaw_err_deg=6.0,
        arm_scapula_bias_deg=15.0,
        chest_tilt_deg=8.0,
        yaw_reset_s=12.0,
        yaw_reset_delta_deg=0.0,
    )
    # Mirror rec_2026-11-26_231106 R1: PhysicsProportionsV2 mounting reset with per-tracker dpsi
    # and continuous physical r_raw (L_0 unchanged across rc=0 -> rc=1).
    i_rst = int(round(12.0 * sess["fs_hz"]))
    dpsi_deg = np.array([-0.5, -3.9, -0.5, -4.5, -3.5, -2.2, -7.4, -0.8, -1.5], dtype=np.float64)
    dpsi_rad = np.radians(dpsi_deg)
    sess["psi"][i_rst:, :] = dpsi_rad[None, :]
    H_per_k = rot_y_mat(dpsi_rad)
    sess["R_meas_0"][i_rst:] = np.einsum("kij,nkjl->nkil", H_per_k, sess["R_meas_0"][i_rst:])
    sess["a_w_0"][i_rst:] = np.einsum("kij,nkj->nki", H_per_k, sess["a_w_0"][i_rst:])
    # Recompute r_raw = Ry(-psi) @ R_meas_0 so physical r_raw stays continuous across R1
    sess["r_raw"] = np.einsum("nkij,nkjl->nkil", rot_y_mat(-sess["psi"]), sess["R_meas_0"])
    sess["rc_segments"][0]["mount_src"] = "xfer_rc1"
    sess["rc_segments"][1]["reset_type"] = "mounting"
    sess["rc_segments"][1]["reset_source"] = "PhysicsProportionsV2"
    sess["rc_segments"][1]["geometry_reset"] = True
    sess["rc_segments"][1]["is_explicit_mount"] = True
    sess["rc_segments"][1]["mount_src"] = "explicit_mounting_rc1"
    sess["rc_segments"][1]["psi"] = dpsi_rad.copy()
    sess["rc_segments"][1]["psi_native"] = dpsi_rad.copy()
    sess["raw"]["resets"] = [
        {"resetCounter": 1, "type": "mounting", "source": "PhysicsProportionsV2"}
    ]

    ref = off.reconstruct_reference(sess, detect_strap_shifts=True, verbose=False, attachment_events=[])

    # Single continuous Stage 5 epoch (no proportion epoch wall)
    assert len(ref["attachment_diagnostics"]["epochs"]) == 1

    # Zero cliff across R1 = 12.0 s in pos_cm, mount_deg, and unwrapped yaw_deg
    t_insp = ref["insp_t_s"]
    i_r = int(np.searchsorted(t_insp, 12.0))
    assert 1 <= i_r < len(t_insp) - 1
    pos_step = np.nanmax(np.abs(ref["insp_p2_pos_cm"][i_r + 1] - ref["insp_p2_pos_cm"][i_r - 1]))
    mnt_step = np.nanmax(np.abs(ref["insp_p2_mount_deg"][i_r + 1] - ref["insp_p2_mount_deg"][i_r - 1]))
    yaw_step = np.nanmax(np.abs(ref["insp_p2_yaw_deg"][i_r + 1] - ref["insp_p2_yaw_deg"][i_r - 1]))
    assert float(pos_step) < 0.8, f"Position cliff at proportion reset: {float(pos_step):.3f} cm"
    assert float(mnt_step) < 1.0, f"Mount cliff at proportion reset: {float(mnt_step):.3f} deg"
    assert float(yaw_step) < 1.5, f"Yaw cliff at proportion reset: {float(yaw_step):.3f} deg"

    # Verify per-tracker IMU disconnect/reboot isolation: only disconnected tracker breaks
    breaks_clean = off._detect_boundary_imu_breaks(sess, i_rst - 1, i_rst)
    assert not bool(np.any(breaks_clean))
    sess["r_raw"][i_rst:, 4] = rot_y_mat(np.radians(40.0)) @ sess["r_raw"][i_rst:, 4]
    breaks_one = off._detect_boundary_imu_breaks(sess, i_rst - 1, i_rst)
    assert bool(breaks_one[4]) and not bool(np.any(np.delete(breaks_one, 4)))


def test_v41_single_tracker_handling_never_severs_arms_or_legs():
    """Handling one tracker (CHEST) must never trigger a global 9-tracker cut or blow up arm yaw."""
    from unittest.mock import patch

    sess = _make_v41_dynamic_session(
        dur_s=28.0,
        fs=100.0,
        chest_yaw_err_deg=5.0,
        arm_scapula_bias_deg=0.0,
        chest_tilt_deg=4.0,
    )
    n = sess["n"]
    t = sess["t"]
    bo = sess["bo"]
    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    l_ua = bo["upperArmLength"]
    d_eff = bo["lowerArmLength"] + off._ARM_HMM_GRIP_CTRL_M
    p_nk = sess["ph"] + bo["headShift"] * sess["rh"][:, :, 2] - bo["neckLength"] * sess["rh"][:, :, 1]
    # Reconstruct true chest frame (undoing injected 5 deg yaw err & 4 deg pitch tilt) for exact synthetic shoulder
    S_ch_tilt = Rotation.from_rotvec([np.radians(4.0), 0.0, 0.0]).as_matrix()
    R_ch_true = np.einsum("ij,njk,kl->nil", rot_y_mat(np.radians(5.0)), sess["R_meas_0"][:, 2], S_ch_tilt)
    # Drive diverse bent-arm trajectories with active controllers so Stage 4 Arm HMM solves both arms
    for arm_k, nc_i, sgn in ((7, 1, -1.0), (8, 2, +1.0)):
        az = np.radians(95.0 * np.sin(2.0 * np.pi * 0.25 * t + 0.4 * arm_k))
        tilt = np.radians(52.0 + 16.0 * np.cos(2.0 * np.pi * 0.18 * t))
        R_arm_true = rot_y_mat(az) @ Rotation.from_rotvec(
            np.column_stack([tilt, np.zeros(n), np.zeros(n)])
        ).as_matrix()
        # Inject constant +12 deg arm yaw offset so Stage 4 must hold it smoothly across t=11..13 s
        H_err = rot_y_mat(-np.radians(12.0))
        sess["R_meas_0"][:, arm_k] = H_err @ R_arm_true
        sess["r_raw"][:, arm_k] = sess["R_meas_0"][:, arm_k].copy()
        p_sh = p_nk + np.einsum("fij,j->fi", R_ch_true, [sgn * ws, -sd, 0.0])
        p_el = p_sh + l_ua * (-R_arm_true[:, :, 1])
        fa_az = az + np.radians(80.0 * np.cos(2.0 * np.pi * 0.31 * t))
        fa_dir = np.column_stack([0.85 * np.sin(fa_az), np.full(n, 0.35), 0.85 * np.cos(fa_az)])
        fa_dir /= np.linalg.norm(fa_dir, axis=-1, keepdims=True)
        sess["raw"]["native_pos"][:, nc_i] = (p_el + d_eff * fa_dir).astype(np.float32)
        sess["raw"]["native_connected"][:, nc_i] = True

    events = [{"tracker": "CHEST", "start_s": 11.0, "end_s": 13.0}]
    legacy_calls = []

    def _boom(*args, **kwargs):
        legacy_calls.append(1)
        return [{"frame_local": 1000, "kind": "u_hat_shift", "score": 9.0}]

    with patch.object(off, "_detect_strap_shift_splits", side_effect=_boom):
        ref = off.reconstruct_reference(
            sess, detect_strap_shifts=True, verbose=False, attachment_events=events
        )

    assert len(legacy_calls) == 0, "V4.1 must not invoke legacy global _detect_strap_shift_splits"
    assert len(ref["segment_boundaries"]) == 1

    # Verify arms (7, 8) and legs (3..6) have zero jump across CHEST handling window [10.5, 13.5]
    win = (t >= 10.5) & (t <= 13.5)
    for k in (3, 4, 5, 6, 7, 8):
        dy = np.abs(off.wrap_deg(np.diff(ref["yaw_drift_deg"][win, k])))
        assert float(np.max(dy)) < 2.0, f"Tracker {k} yaw jumped during CHEST handling: {float(np.max(dy)):.2f} deg"
    for k_arm in (7, 8):
        sig_win = ref["sigma_yaw_deg"][win, k_arm]
        assert float(np.ptp(sig_win)) < 0.5, f"Arm {k_arm} sigma jumped during CHEST handling: ptp={float(np.ptp(sig_win)):.2f}"
        assert float(np.max(sig_win)) < 25.0, f"Arm {k_arm} sigma blew up during CHEST handling: {float(np.max(sig_win)):.2f}"
        yaw_arm_med = float(np.median(ref["yaw_drift_deg"][win, k_arm]))
        assert abs(float(off.wrap_deg(yaw_arm_med - 12.0))) < 1.5, f"Arm {k_arm} yaw drifted from +12 deg: {yaw_arm_med:.2f}"
    t_insp = ref["insp_t_s"]
    w_insp = (t_insp >= 10.5) & (t_insp <= 13.5)
    for k in (3, 4, 5, 6, 7, 8):
        dpos = np.max(np.abs(np.diff(ref["insp_p2_pos_cm"][w_insp, k], axis=0)))
        assert float(dpos) < 0.5, f"Untouched tracker {k} pos jumped during CHEST handling: {float(dpos):.3f} cm"


def test_v41_stage3_smooth_per_tracker_handling_twist_and_uch_sign():
    """Stage 3 must ramp axial Twist smoothly across a tracker's handling window while untouched slots stay flat."""
    fs = 100.0
    t_rel = np.arange(0.0, 60.0, 1.0 / fs, dtype=np.float64)
    t_obs_pre = np.arange(2.0, 18.0, 0.20)
    t_obs_post = np.arange(32.0, 56.0, 0.20)
    t_obs = np.concatenate([t_obs_pre, t_obs_post]).tolist()
    m_chest = np.concatenate([
        np.full(len(t_obs_pre), np.radians(2.0)),
        np.full(len(t_obs_post), np.radians(-8.0)),
    ]).tolist()
    m_hip = np.full(len(t_obs), np.radians(3.0)).tolist()
    s_obs = np.full(len(t_obs), np.radians(2.0)).tolist()

    # Handled tracker (CHEST) has [20.0, 30.0] handling window -> smooth cosine ramp
    m_ch, _, _, _, _, _, _ = off._fit_handling_aware_mount_track(
        t_rel, t_obs, m_chest, s_obs, [], [], [], [], [], [],
        is_torso=True, obs_win_step=0.20, db_deg=0.0, max_clamp_deg=30.0,
        detect_twist=True, handling_windows=[(20.0, 30.0)], l_mount_cuts=[],
    )
    # Untouched tracker (HIP) has no handling window -> completely flat across [0, 60]
    m_hp, _, _, _, _, _, _ = off._fit_handling_aware_mount_track(
        t_rel, t_obs, m_hip, s_obs, [], [], [], [], [], [],
        is_torso=True, obs_win_step=0.20, db_deg=0.0, max_clamp_deg=30.0,
        detect_twist=True, handling_windows=[], l_mount_cuts=[],
    )

    np.testing.assert_allclose(m_ch[t_rel <= 20.0], 2.0, atol=1e-6)
    np.testing.assert_allclose(m_ch[t_rel >= 30.0], -8.0, atol=1e-6)
    mid_idx = int(np.argmin(np.abs(t_rel - 25.0)))
    assert abs(float(m_ch[mid_idx]) - (-3.0)) < 0.05
    assert float(np.max(np.abs(np.diff(m_ch)))) < 0.05, "Step cliff in handled tracker Twist"
    assert float(np.max(np.diff(m_ch[(t_rel >= 20.0) & (t_rel <= 30.0)]))) <= 1e-12
    np.testing.assert_allclose(m_hp, 3.0, atol=1e-6)
    assert float(np.ptp(m_hp)) < 1e-9

    # Verify u_ch_vec sign consistency (+u_hat[:, 1, 3:] + [0, upperChestLength + chestLength, 0])
    sess = _make_v41_dynamic_session(dur_s=12.0, fs=100.0, chest_yaw_err_deg=0.0, arm_scapula_bias_deg=0.0, chest_tilt_deg=0.0)
    ref = off.reconstruct_reference(sess, detect_strap_shifts=False, verbose=False, attachment_events=[])
    expected_u_ch = ref["u_hat"][:, 1, 3:].copy()
    expected_u_ch[:, 1] += sess["bo"]["upperChestLength"] + sess["bo"]["chestLength"]
    np.testing.assert_allclose(ref["u_ch_vec"], expected_u_ch, atol=1e-9)


def test_v41_pass2_stage2_preserves_lbase_wdcs_without_stage5_u_override():
    """Fix A: Pass 2 Stage 2 uses L_base_p2 + w_dcs and solves its own regularized solve_strap_u."""
    sess = _make_v41_dynamic_session(
        dur_s=24.0,
        fs=100.0,
        chest_yaw_err_deg=6.0,
        arm_scapula_bias_deg=0.0,
        chest_tilt_deg=8.0,
        motion_scale=0.35,
    )
    n = sess["n"]
    t = sess["t"]
    # Build Pass 2 frame L_base_p2 carrying the exact +8 deg chest pitch tilt
    L_0 = sess["L_mount"].copy()
    L_base_p2 = L_0.copy()
    S_tilt = Rotation.from_rotvec([np.radians(8.0), 0.0, 0.0]).as_matrix()
    L_base_p2[:, 2] = L_0[:, 2] @ S_tilt
    R_meas_p2 = np.einsum("fkij,fkjl->fkil", sess["R_meas_0"], np.einsum("fkji,fkjl->fkil", L_0, L_base_p2))

    prep_1 = off._build_prep_slice(sess, 0, n)
    tau4 = 1.0 / (2.0 * np.pi * 4.0)
    z_but = 0.7071067811865476
    prep_p2 = dict(prep_1)
    prep_p2["r_adj"] = R_meas_p2
    prep_p2["r_zp4"] = off.project_so3(
        off.zp_filtfilt_exact(R_meas_p2.reshape(n, 81), t, tau4, zeta=z_but, gap_reset_s=0.15).reshape(n, 9, 3, 3)
    )

    # Inject a corrupted wobble burst on CHEST during t in [10, 12] s and mask it with w_dcs = 0.0
    prep_wob = dict(prep_p2)
    a_f_wob = prep_p2["a_f"].copy()
    wob_mask = (t >= 10.0) & (t <= 12.0)
    H_bad = rot_y_mat(np.radians(60.0))
    a_f_wob[wob_mask, 2] = (H_bad @ a_f_wob[wob_mask, 2, :, None])[..., 0]
    prep_wob["a_f"] = a_f_wob
    w_dcs = np.ones((n, 9), dtype=np.float64)
    w_dcs[wob_mask, 2] = 0.0

    rec_p2 = off._reconstruct_span_pass2(
        prep_wob, L_0, L_base_p2, w_dcs, anchor_start=False, start_prior_sigma_deg=120.0
    )
    assert "u_full" in rec_p2 and "u_ch" in rec_p2 and "u_eigs" in rec_p2
    assert int(np.sum(rec_p2["win_active"])) >= 20
    # Chest yaw recovers +6 deg accurately despite the 60 deg wobble burst (rejected by w_dcs)
    ch_yaw_med = float(np.median(rec_p2["theta_smooth_deg"][:, 2]))
    assert abs(ch_yaw_med - 6.0) < 1.5, f"Pass 2 Stage 2 CHEST yaw drifted: {ch_yaw_med:.2f} deg"

    # Full pipeline check: distorting Stage 5's rigid upperChestLength by +12 cm must NOT inject
    # a Pass 2 chest yaw hump via Stage 5's rigid u_ch_vec override.
    sess_bow = _make_v41_dynamic_session(
        dur_s=24.0,
        fs=100.0,
        chest_yaw_err_deg=5.0,
        arm_scapula_bias_deg=0.0,
        chest_tilt_deg=6.0,
        motion_scale=0.35,
    )
    sess_bow["bo"]["upperChestLength"] += 0.12
    ref_bow = off.reconstruct_reference(sess_bow, detect_strap_shifts=False, verbose=False, attachment_events=[])
    dy_ch = np.abs(ref_bow["insp_p2_yaw_deg"][:, 2] - ref_bow["insp_p1_yaw_deg"][:, 2])
    assert float(np.nanmax(dy_ch)) < 2.0, f"Pass 2 CHEST bow hump from rigid u_ch override: max {float(np.nanmax(dy_ch)):.2f} deg"


def test_v41_stage5_sigma_dead_zone_honesty():
    """Fix B: Distant active excitation must NEVER shrink sigma_yaw_deg in an unobservable dead zone."""
    dur_s = 80.0
    fs = 50.0
    sess = _make_v41_dynamic_session(
        dur_s=dur_s, fs=fs, chest_yaw_err_deg=7.0, arm_scapula_bias_deg=0.0, chest_tilt_deg=0.0
    )
    n = sess["n"]
    t = sess["t"]
    # Smoothly ramp motion down over [35, 40] s and hold completely stationary for t >= 40 s
    i_hold = int(round(40.0 * fs))
    R_hold = sess["R_meas_0"][i_hold].copy()
    ph_hold = sess["ph"][i_hold].copy()
    rh_hold = sess["rh"][i_hold].copy()
    sess["R_meas_0"][i_hold:] = R_hold[None, :, :, :]
    sess["r_raw"][i_hold:] = sess["r_raw"][i_hold][None, :, :, :]
    sess["a_w_0"][i_hold:] = 0.0
    sess["ph"][i_hold:] = ph_hold[None, :]
    sess["rh"][i_hold:] = rh_hold[None, :, :]

    prep = off._build_prep_slice(sess, 0, n)
    spans = [{"s0": 0, "s1": n, "rc": 0, "split_kind": "rc_only", "prep": prep}]
    yaw_deg = np.zeros((n, 9), dtype=np.float64)
    sigma_deg = np.full((n, 9), 45.0, dtype=np.float64)
    m_apply = np.zeros((n, 9), dtype=np.float64)

    att.recover_attachments(
        sess,
        spans,
        yaw_deg,
        sigma_deg,
        m_apply,
        sess["R_meas_0"].copy(),
        sess["a_w_0"].copy(),
        np.zeros((n, 9, 6)),
        np.zeros((n, 3)),
        np.zeros((n, 9)),
        attachment_events=[],
        detect_changes=False,
    )

    act_win = (t >= 5.0) & (t <= 30.0)
    dead_win = t >= 55.0
    # Active half tightens honestly below 10 deg
    assert float(np.median(sigma_deg[act_win, 2])) < 10.0, (
        f"Active half CHEST sigma failed to tighten: {float(np.median(sigma_deg[act_win, 2])):.2f} deg"
    )
    # Dead-zone half preserves Stage 2's honest 45 deg uncertainty verbatim across all body slots 0..6
    np.testing.assert_allclose(sigma_deg[dead_win, :7], 45.0, atol=0.5)


def test_l_mount_step_yaw_deg_tilt_invariance():
    """Invariant: _l_mount_step_yaw_deg(L_pre, L_post) recovers exact bone-local yaw Delta
    invariant to arbitrary 0..170 deg tilts (< 1e-10 deg) and returns 0.0 at 180 deg singularity.
    Tier 1 (parallel-safe, zero shared mutable state); headroom: 1 thread, < 5 MB RAM.
    """
    rng = np.random.default_rng(4201)
    tilts = (0.0, 2.02, 15.0, 45.0, 90.0, 135.0, 170.0)
    yaws = (-170.0, -60.0, -3.28, 0.0, 12.5, 95.0, 170.0)
    azimuths = (0.0, 0.7, 1.9, 3.8)
    for tilt_deg in tilts:
        for yaw_deg in yaws:
            for az in azimuths:
                L_pre = Rotation.random(random_state=rng).as_matrix()
                axis = np.array([np.cos(az), 0.0, np.sin(az)], dtype=np.float64)
                T_tilt = Rotation.from_rotvec(np.radians(tilt_deg) * axis).as_matrix()
                R_yaw = rot_y_mat(np.radians(yaw_deg))
                for dL in (T_tilt @ R_yaw, R_yaw @ T_tilt):
                    got = off._l_mount_step_yaw_deg(L_pre, L_pre @ dL)
                    err = abs(float(off.wrap_deg(got - yaw_deg)))
                    assert err < 1e-10, f"tilt={tilt_deg}, yaw={yaw_deg}: got={got}, err={err}"

    # 180 deg horizontal-axis tilt flip singularity guard -> returns strictly 0.0
    for yaw_deg in (-45.0, 0.0, 30.0, 120.0):
        L_pre = Rotation.random(random_state=rng).as_matrix()
        T_180 = Rotation.from_rotvec([np.pi, 0.0, 0.0]).as_matrix()
        got = off._l_mount_step_yaw_deg(L_pre, L_pre @ T_180 @ rot_y_mat(np.radians(yaw_deg)))
        assert got == 0.0, f"180 deg singularity guard failed for yaw={yaw_deg}: got={got}"


def test_rts_unified_gauge_transport_and_handling():
    """Invariant: _fit_rts_mount_track with algebraic L_0 transport preserves continuous L_ref
    yaw (0.000 deg step) across software resets + silent tails, ramps smoothly across physical
    handling windows, avoids clamping m_phys on large -60 deg resets, and keeps unobserved
    trackers strictly 0.000 deg.
    Tier 1 (parallel-safe, zero shared mutable state); headroom: 1 thread, < 10 MB RAM.
    """
    fs_full = 100.0
    t_rel = np.arange(0.0, 60.0, 1.0 / fs_full, dtype=np.float64)
    idx_50 = np.arange(0, len(t_rel), 2)
    ts = t_rel[idx_50]
    dts = np.full(len(ts), 0.02, dtype=np.float64)
    n_sub = len(t_rel)
    ns = len(ts)

    # 1. Sideways FULL reset (tilt=2.02 deg, yaw=-3.28 deg) at t=40 s + silent tail [40, 60 s]
    i_rst_full = int(round(40.0 * fs_full))
    L_pre = Rotation.from_euler("YXZ", [14.0, -5.0, 3.0], degrees=True).as_matrix()
    T_tilt = Rotation.from_rotvec(np.radians(2.02) * np.array([0.6, 0.0, 0.8])).as_matrix()
    L_post = L_pre @ T_tilt @ rot_y_mat(np.radians(-3.28))
    L_0 = np.broadcast_to(L_pre, (n_sub, 3, 3)).copy()
    L_0[i_rst_full:] = L_post
    dy_step = off._l_mount_step_yaw_deg(L_pre, L_post)
    assert abs(dy_step - (-3.28)) < 1e-10
    cum_full = np.zeros(n_sub, dtype=np.float64)
    cum_full[i_rst_full:] = dy_step
    cum_50 = cum_full[idx_50]

    Q_k = np.where((ts >= 5.0) & (ts <= 35.0), 0.90, 0.0)
    m_k = np.where((ts >= 5.0) & (ts <= 35.0), -3.18, 0.0)
    m_out, _ = off._fit_rts_mount_track(
        t_rel, ts, dts, Q_k, m_k, is_leg=False,
        handling_windows=[], l_mount_cuts=[],
        cum_yaw_full=cum_full, cum_yaw_50=cum_50,
    )
    L_ref = np.einsum("fij,fjk->fik", L_0, rot_y_mat(-np.radians(m_out)))
    dLref_y = abs(off._l_mount_step_yaw_deg(L_ref[i_rst_full - 1], L_ref[i_rst_full]))
    assert dLref_y < 1e-9, f"Expected 0.000 deg L_ref yaw jump across R5, got {dLref_y}"
    np.testing.assert_allclose(m_out[:i_rst_full], -3.18, atol=1e-4)
    np.testing.assert_allclose(m_out[i_rst_full:], -3.18 - 3.28, atol=1e-4)

    # 2. Physical handling [20, 24 s] (+4 -> +11 deg) + later -25 deg mounting reset at t=40 s
    cum_full_2 = np.zeros(n_sub, dtype=np.float64)
    cum_full_2[i_rst_full:] = -25.0
    cum_50_2 = cum_full_2[idx_50]
    Q_2 = np.where(((ts >= 4.0) & (ts <= 18.0)) | ((ts >= 26.0) & (ts <= 38.0)) | ((ts >= 42.0) & (ts <= 56.0)), 0.90, 0.0)
    m_2 = np.zeros(ns, dtype=np.float64)
    m_2[ts < 20.0] = 4.0
    m_2[(ts >= 24.0) & (ts < 40.0)] = 11.0
    m_2[ts >= 40.0] = 11.0 - 25.0  # -14.0 deg in post-reset frame
    m_out_2, _ = off._fit_rts_mount_track(
        t_rel, ts, dts, Q_2, m_2, is_leg=False,
        handling_windows=[(20.0, 24.0)], l_mount_cuts=[],
        cum_yaw_full=cum_full_2, cum_yaw_50=cum_50_2,
    )
    np.testing.assert_allclose(m_out_2[t_rel <= 20.0], 4.0, atol=1e-3)
    np.testing.assert_allclose(m_out_2[(t_rel >= 24.0) & (t_rel < 40.0)], 11.0, atol=1e-3)
    np.testing.assert_allclose(m_out_2[t_rel >= 40.0], -14.0, atol=1e-3)
    mid_h = int(np.argmin(np.abs(t_rel - 22.0)))
    assert abs(float(m_out_2[mid_h]) - 7.5) < 0.05
    L_0_2 = np.broadcast_to(np.eye(3), (n_sub, 3, 3)).copy()
    L_0_2[i_rst_full:] = rot_y_mat(np.radians(-25.0))
    L_ref_2 = np.einsum("fij,fjk->fik", L_0_2, rot_y_mat(-np.radians(m_out_2)))
    assert abs(off._l_mount_step_yaw_deg(L_ref_2[i_rst_full - 1], L_ref_2[i_rst_full])) < 1e-9

    # 3. Large -60 deg reset at t=30 s (post-reset m_obs=+2 deg -> m_phys=+62 deg > 30 deg clamp):
    #    must NOT clamp m_phys to +30 deg (which would corrupt post-reset m_out to -30 deg)
    i_rst_30 = int(round(30.0 * fs_full))
    cum_full_3 = np.zeros(n_sub, dtype=np.float64)
    cum_full_3[i_rst_30:] = -60.0
    cum_50_3 = cum_full_3[idx_50]
    Q_3 = np.where((ts >= 35.0) & (ts <= 55.0), 0.90, 0.0)
    m_3 = np.where((ts >= 35.0) & (ts <= 55.0), 2.0, 0.0)
    m_out_3, _ = off._fit_rts_mount_track(
        t_rel, ts, dts, Q_3, m_3, is_leg=False,
        handling_windows=[], l_mount_cuts=[],
        max_clamp_deg=30.0,
        cum_yaw_full=cum_full_3, cum_yaw_50=cum_50_3,
    )
    np.testing.assert_allclose(m_out_3[i_rst_30:], 2.0, atol=1e-4)

    # 4. Unobserved tracker across -60 deg reset MUST stay strictly 0.000 deg
    m_out_4, _ = off._fit_rts_mount_track(
        t_rel, ts, dts, np.zeros(ns, dtype=np.float64), np.zeros(ns, dtype=np.float64),
        is_leg=False, handling_windows=[], l_mount_cuts=[],
        cum_yaw_full=cum_full_3, cum_yaw_50=cum_50_3,
    )
    np.testing.assert_array_equal(m_out_4, 0.0)


def test_offline_relative_slip_detector_common_mode_vs_single():
    """Invariant: _detect_relative_slip_events rejects common-mode body yaw swings (0 slips in
    6T and 9T), flags ONLY the single slipped tracker with 0 collateral triggers, and never
    emits a phantom WAIST slip in 6T mode.
    Tier 1 (parallel-safe, zero shared mutable state); headroom: 1 thread, < 5 MB RAM.
    """
    from forensic_reconstruct import DEG2RAD, _detect_relative_slip_events

    step_s = 0.5
    half_w = 2.0
    t_g = np.arange(0.25, 60.0, step_s, dtype=np.float64)
    M = len(t_g)
    i_step = int(np.argmin(np.abs(t_g - 30.0)))
    q_act_var = (0.70 * DEG2RAD) ** 2
    obs_local = np.ones((M, 9), dtype=bool)
    # Realistic coupled factor-graph precision: moderate room anchor + strong parent-child edges
    # so P[k,k] + P[p,p] - 2*P[k,p] tests the cross-covariance cancellation of common-mode uncertainty.
    L_base = np.eye(9, dtype=np.float64) * 50.0
    L_base[2, 2] += 100.0
    for p_e, c_e in ((0, 1), (1, 2), (0, 2), (0, 3), (0, 4), (3, 5), (4, 6)):
        L_base[p_e, p_e] += 300.0
        L_base[c_e, c_e] += 300.0
        L_base[p_e, c_e] -= 300.0
        L_base[c_e, p_e] -= 300.0
    L_const = np.broadcast_to(L_base, (M, 9, 9)).copy()

    # 1. Common-mode -12 deg swing across all trackers -> 0 slips in both 6T and 9T
    for mode_6t in (False, True):
        th_deg = np.zeros((M, 9), dtype=np.float64)
        th_deg[i_step:, :] = -12.0
        th_rad = np.radians(th_deg)
        Q_adapt = np.zeros((M - 1, 9, 9), dtype=np.float64)
        _, _, slips = _detect_relative_slip_events(
            t_g, 0.0, th_rad, L_const, th_rad, L_const, th_rad, obs_local, Q_adapt,
            half_w=half_w, step_s=step_s, q_act_var=q_act_var, mode_6t=mode_6t,
        )
        assert len(slips) == 0, f"Common-mode swing falsely flagged in mode_6t={mode_6t}: {slips}"
        np.testing.assert_array_equal(Q_adapt, 0.0)

    # 2. Single-tracker +18 deg slip -> flags ONLY that tracker, 0 collateral triggers
    cases = [
        (False, 0),
        (False, 1),
        (False, 2),
        (False, 4),
        (False, 5),
        (True, 0),
        (True, 2),
        (True, 4),
        (True, 5),
    ]
    for mode_6t, k_slip in cases:
        th_deg = np.zeros((M, 9), dtype=np.float64)
        # Add simultaneous -12 deg common-mode swing PLUS +18 deg single-tracker slip
        th_deg[i_step:, :] = -12.0
        th_deg[i_step:, k_slip] += 18.0
        if mode_6t:
            # Mirror slot 0 onto slot 1 as 6T prep does; WAIST must still never emit a slip
            th_deg[:, 1] = th_deg[:, 0]
        th_rad = np.radians(th_deg)
        Q_adapt = np.zeros((M - 1, 9, 9), dtype=np.float64)
        _, _, slips = _detect_relative_slip_events(
            t_g, 0.0, th_rad, L_const, th_rad, L_const, th_rad, obs_local, Q_adapt,
            half_w=half_w, step_s=step_s, q_act_var=q_act_var, mode_6t=mode_6t,
        )
        assert len(slips) == 1, f"mode_6t={mode_6t}, k={k_slip}: expected 1 slip, got {slips}"
        ev = slips[0]
        assert ev["tracker_idx"] == k_slip
        assert abs(ev["t_s"] - 30.0) <= 2.5
        assert abs(ev["delta_fb_deg"] - 18.0) < 0.5
        for k_other in range(9):
            if k_other != k_slip:
                np.testing.assert_array_equal(Q_adapt[:, k_other, k_other], 0.0)
        assert float(np.sum(Q_adapt[:, k_slip, k_slip])) > 0.0

    # 3. 6T phantom WAIST check: even if slot 1 jumps alone by +25 deg, 6T skips k == 1
    th_deg_w = np.zeros((M, 9), dtype=np.float64)
    th_deg_w[i_step:, 1] = 25.0
    th_rad_w = np.radians(th_deg_w)
    Q_adapt_w = np.zeros((M - 1, 9, 9), dtype=np.float64)
    _, _, slips_w = _detect_relative_slip_events(
        t_g, 0.0, th_rad_w, L_const, th_rad_w, L_const, th_rad_w, obs_local, Q_adapt_w,
        half_w=half_w, step_s=step_s, q_act_var=q_act_var, mode_6t=True,
    )
    assert len(slips_w) == 0, f"6T emitted phantom WAIST slip: {slips_w}"


if __name__ == "__main__":
    test_endpoint_jacobian()
    test_optical_neck_residual_geometry()
    test_joint_translation_tilt_and_heading()
    test_calibration_coordinates_versus_physical_rotation()
    test_trusted_annotation_identity_and_override()
    test_local_twist_versus_shared_body_turn()
    test_v41_stage5_arm_lock_and_body_sigma_update()
    test_v41_arm_hmm_q_and_schur_marginalization()
    test_v41_pass2_outer_feedback_loop_and_inspector_npz_roundtrip()
    test_v41_proportion_reset_continuity()
    test_v41_single_tracker_handling_never_severs_arms_or_legs()
    test_v41_stage3_smooth_per_tracker_handling_twist_and_uch_sign()
    test_v41_pass2_stage2_preserves_lbase_wdcs_without_stage5_u_override()
    test_v41_stage5_sigma_dead_zone_honesty()
    test_l_mount_step_yaw_deg_tilt_invariance()
    test_rts_unified_gauge_transport_and_handling()
    test_offline_relative_slip_detector_common_mode_vs_single()
    print("All physical, V4.1 feedback, arm Schur, continuity, and cache regression checks passed.")
