"""Tier 1, parallel-safe. One core and <64 MiB fixture storage per case.

Malformed paired IMU samples must not enter calibration. A missing HIP
constraint can only be bridged under a supported smooth-strap model.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import offline_attachment as oa
from offline_pose_reconstructor import _validated_imu_streams


def _imu():
    t = np.arange(8) * 0.006
    rot = np.zeros((8, 2, 4))
    rot[:, :, 3] = 1.0
    data = dict(imu_raw_rot=rot, imu_adj_rot=rot.copy(), imu_lin_acc=np.ones((8, 2, 3)))
    conn = np.ones((8, 2), dtype=bool)
    return data, t, conn, conn.copy()


@pytest.mark.parametrize("scale", [0.0, 1.331454, 0.64, np.nan, np.inf])
def test_bad_quaternion_excludes_pair_without_touching_raw_telemetry(scale):
    d, t, conn, fresh = _imu()
    d["imu_raw_rot"][3:5, 0] = [scale, 0, 0, 0]
    d["imu_adj_rot"][3:5, 0] = [1, 0, 0, 0]
    d["imu_lin_acc"][3:5, 0] = [380, 0, 0]
    d["imu_raw_rot"][3:5, 1, 3] = -1.0015
    with np.errstate(all="raise"):
        raw, adj, acc, usable, live = _validated_imu_streams(d, t, conn, fresh)
    expected = fresh.copy()
    expected[3:5, 0] = False
    np.testing.assert_array_equal(live, expected)
    np.testing.assert_array_equal(usable, expected)
    np.testing.assert_allclose(raw, np.broadcast_to(np.eye(3), raw.shape))
    np.testing.assert_allclose(adj, raw)
    np.testing.assert_allclose(acc, 1.0)
    assert d["imu_lin_acc"][3, 0, 0] == 380 and fresh.all() and conn.all()
    np.testing.assert_equal(d["imu_raw_rot"][3, 0, 0], scale)


def test_absent_slots_and_unrecoverable_packets():
    d, t, conn, fresh = _imu()
    d["imu_raw_rot"][:, 1] = 0.0
    conn[:, 1] = fresh[:, 1] = False
    _, _, _, usable, live = _validated_imu_streams(d, t, conn, fresh)
    assert not usable[:, 1].any() and not live[:, 1].any()
    d["imu_raw_rot"][1:, 0] = 0
    with pytest.raises(ValueError, match="slot 0"):
        _validated_imu_streams(d, t, conn, fresh)


def _gap(scale=1):
    tk = np.array([0., 10., 20., 30.]) * scale
    t = np.arange(0., tk[-1], 0.01)
    pcb = np.zeros((4, 3))
    pcb[:, 2] = [0.10, 0.08, 0.081, 0.112]
    sigma = np.full((4, 3), 0.003)
    local = np.full((4, 3), 0.01)
    local[1:3, 2] = 0.15
    return t, tk, np.ones_like(t, bool), pcb, local, sigma


def test_bridged_knots_use_time_and_random_walk_uncertainty():
    t, tk, zeros, pcb, local, sigma = _gap()
    waist = dict(tracker="WAIST", start_s=1., end_s=2.)
    filled = oa._bridge_quiet_hip(t, tk, zeros, pcb, local, sigma, [waist], [])
    np.testing.assert_array_equal(filled, [False, True, True, False])
    np.testing.assert_allclose(pcb[:, 2], [0.10, 0.104, 0.108, 0.112])
    np.testing.assert_allclose(sigma[1:3]**2, 0.003**2 + (20. / 3.) * 0.0012**2)
    np.testing.assert_allclose(sigma[[0, 3]], 0.003)
    np.testing.assert_allclose(local[1:3, 2], 0.15)


@pytest.mark.parametrize("reason", [
    "known_move", "edge_touch", "break", "free_walk", "shift",
    "open", "supported", "short_burst", "half",
])
def test_no_bridge_without_supported_anchors_and_fresh_zero_majority(reason):
    t, tk, zeros, pcb, local, sigma = _gap(20 if reason == "free_walk" else 1)
    events, breaks = [], []
    if reason == "known_move":
        events = [dict(tracker="HIP", start_s=13., end_s=14.)]
    elif reason == "edge_touch":
        events = [dict(tracker="HIP", start_s=30., end_s=32.)]
    elif reason == "break":
        breaks = [11.]
    elif reason == "shift":
        pcb[-1, 2] = 0.15
    elif reason == "open":
        local[0, 0] = 0.2
    elif reason == "supported":
        local[:] = 0.001
    elif reason == "short_burst":
        t = np.r_[np.arange(0., 12., 0.001), np.arange(12., 30., 0.02)]
        zeros = t < 12.
    elif reason == "half":
        zeros = t < 15.
    before = pcb.copy()
    filled = oa._bridge_quiet_hip(t, tk, zeros, pcb, local, sigma, events, breaks)
    assert not filled.any()
    np.testing.assert_array_equal(pcb, before)
    np.testing.assert_allclose(sigma, 0.003)



@pytest.mark.parametrize("mode_6t", [False, True])
def test_inferred_hip_changes_reported_levers_only(monkeypatch, mode_6t):
    """An inferred HIP board must not feed back into the pose or other endpoints."""
    import offline_pose_reconstructor as off
    from test_ref_v4_3_continuity import _build_continuous_slimebin

    raw, _, _ = _build_continuous_slimebin(n=1200, fs=50.0, with_resets=False, mode_6t=mode_6t)
    monkeypatch.setattr(off, "load_slimebin", lambda path: raw)
    monkeypatch.setattr(off, "detect_accel_polarity_faults", lambda *a, **kw: {})

    def run(displacement):
        def known_hip_change(t, tk, zero_support, pcb, local_sigma, sigma, events, breaks):
            filled = np.zeros(len(tk), dtype=bool)
            if displacement:
                filled[1:-1] = True
                pcb[filled, 2] += displacement
            return filled

        monkeypatch.setattr(oa, "_bridge_quiet_hip", known_hip_change)
        sess = off.load_calibrated_session("synthetic_hip.slimebin")
        return off.reconstruct_reference(sess, detect_strap_shifts=False, verbose=False, attachment_events=[])

    original = run(0.0)
    inferred = run(0.01)
    for key in ("R_body", "R_imu_ref", "dcs_w", "r_acc", "bone_tail_pos", "L_mount_ref"):
        np.testing.assert_array_equal(inferred[key], original[key])
    assert inferred["attachment_diagnostics"]["hip_lever_pose_and_residual_source"] == "unbridged_fit"
    tk = inferred["attachment_diagnostics"]["epochs"][0]["times_s"]
    expected_norm = np.interp(inferred["t_s"], tk, [0.0] + [0.01] * (len(tk) - 2) + [0.0])
    delta = inferred["u_hat"] - original["u_hat"]
    for e, parent, child, _ in oa.EDGES:
        for j, slot in enumerate((parent, child)):
            change = delta[:, e, j * 3:j * 3 + 3]
            expected = expected_norm if slot == 0 or (mode_6t and slot == 1) else 0.0
            np.testing.assert_allclose(np.linalg.norm(change, axis=1), expected, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(
        inferred["p_imu_ref"][:, 0] - original["p_imu_ref"][:, 0], axis=1
    ), expected_norm, atol=1e-10)

