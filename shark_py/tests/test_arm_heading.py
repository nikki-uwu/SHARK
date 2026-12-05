"""Regression tests for per-arm heading anchors and optical observation lifetimes."""
import json

import numpy as np
import pytest

from shark_py.io.slimebin_feeder import SLIMEHR1_REC_DTYPE
from shark_py.shark.arm_track import ArmTrack
from shark_py.shark.shared_donor import SharedDonorObservations


EPOCH = (7, 2, 3, 4)


def observation(identity, start, end, change, *, available=None):
    return {
        "unique_id": (identity,),
        "epoch": EPOCH,
        "start_s": start,
        "end_s": end,
        "available_s": end if available is None else available,
        "signed_required_delta_deg": change,
        "variance_deg2": 1e-7,
    }


def test_delayed_anchor_uses_only_change_after_its_source_time():
    track = ArmTrack()
    track.reset(EPOCH, 0)
    # The long observation spans both sides of the anchor.
    assert track.observe(observation(1, 0, 20, 8), 20) == "accepted"
    assert track.absolute(EPOCH, 1, 10, 22, 31, 5) == "accepted"
    assert track.estimate(22, True)["target"] == pytest.approx(35, abs=1e-5)

    # A late observation resolves the early part as +1, leaving +7 after t=10.
    early = observation(2, 0, 10, 1, available=23)
    assert track.observe(early, 22) == "time"
    assert track.observe(early, 23) == "accepted"
    assert track.observe(early, 24) == "duplicate"
    assert track.estimate(24, True)["target"] == pytest.approx(38, abs=1e-5)


def test_gap_update_and_rebase_use_the_accepted_level():
    track = ArmTrack()
    track.reset(EPOCH, 0)
    assert track.absolute(EPOCH, 1, 5, 20, 28, 5) == "accepted"
    track.start_gap(30, 8)  # The actuator is still 20 degrees behind its target.
    assert track.estimate(32, False) is None
    assert track.observe(observation(1, 30, 38, -3), 38) == "accepted"
    result = track.estimate(38, False)
    assert result["unfinished_at_entry"] == pytest.approx(20)
    assert result["post_gap_change"] == pytest.approx(-3, abs=1e-5)
    assert result["target"] == pytest.approx(25, abs=1e-5)

    assert track.absolute(EPOCH, 2, 36, 39, 20, 4) == "accepted"
    assert track.absolute(EPOCH, 1, 5, 40, 28, 5) == "obsolete"
    assert track.estimate(40, True)["target"] == pytest.approx(19.25, abs=1e-5)
    track.reset((8, 2, 4, 4), 41)
    assert track.observe(observation(2, 41, 50, 8), 50) == "epoch"
    assert track.estimate(50, True) is None


def test_repeated_donor_cannot_reapply_a_pre_anchor_change():
    track = ArmTrack()
    track.reset(EPOCH, 0)

    def visit(block, end, change, replaces):
        record = observation(block, 2, end, change)
        record["source"] = "optical_ray_recurrence"
        record["quality"] = {
            "source_block": 1, "target_block": block, "replaces_target_block": replaces,
        }
        return record

    assert track.observe(visit(2, 15, 9, None), 16) == "accepted"
    assert track.absolute(EPOCH, 3, 18, 24, 40, 4) == "accepted"
    assert track.observe(visit(3, 30, 9, 2), 31) == "accepted"
    assert track.observe(visit(4, 29, 100, 2), 32) == "obsolete_family"
    assert track.observe(visit(5, 35, 100, 2), 36) == "orphan_replacement"
    assert track.estimate(36, True)["target"] == pytest.approx(40, abs=1e-5)


def test_evicted_donor_heads_are_removed_per_arm():
    records = np.zeros(1, dtype=SLIMEHR1_REC_DTYPE)
    observer = SharedDonorObservations(records, {})
    observer.bank[0].append({"block": 99, "rc": 1})
    observer.donor_heads[0].update({0: 1, 99: 100})
    observer.donor_heads[1][0] = 1

    # Block 99 is too recent for another observation, but still in the feature bank.
    result, _ = observer.choose({"block": 101, "rc": 1}, 0)
    assert result is None
    assert observer.donor_heads == [{99: 100}, {0: 1}]


@pytest.mark.parametrize("arm_length,enabled", [(0.30, True), ("unknown", False)])
def test_replay_observer_uses_complete_records(tmp_path, monkeypatch, arm_length, enabled):
    from shark_py.io import replay_runner
    from shark_py.tests.test_e2e_parity import _write_synthetic_slimebin

    path = tmp_path / "capture.slimebin"
    _write_synthetic_slimebin(path, n_frames=8, reset_at_frame=None)
    with path.open("ab") as recording:
        recording.write(b"partial")
    bones = {
        "headShift": 0.1, "neckLength": 0.1, "shouldersWidth": 0.4,
        "shouldersDistance": 0.1, "upperArmLength": arm_length, "lowerArmLength": 0.27,
    }
    path.with_suffix(".meta.json").write_text(json.dumps({"boneOffsets": bones}))
    loaded = []
    observed = []
    load = replay_runner.load_slimebin
    create = replay_runner.RelativeArmObservations

    def capture_records(*args, **kwargs):
        recording = load(*args, **kwargs)
        loaded.append(recording.records)
        return recording

    def capture_observer(records, offsets):
        assert records is loaded[0]
        observed.append(len(records))
        return create(records, offsets)

    monkeypatch.setattr(replay_runner, "load_slimebin", capture_records)
    monkeypatch.setattr(replay_runner, "RelativeArmObservations", capture_observer)
    result = replay_runner.run_etalon_replay(
        replay_runner.EtalonReplayConfig(path, num_threads=1, profile_stages=False)
    )
    assert result["n_frames_replayed"] == 8
    assert observed == ([8] if enabled else [])



@pytest.mark.parametrize("chest_turn,arm_turn,expected", [(0, 0, 0), (12, 0, 0), (0, 12, -12)])
def test_optical_revisit_distinguishes_chest_and_arm_yaw(chest_turn, arm_turn, expected):
    from scipy.spatial.transform import Rotation
    from shark_py.shark.optical_ray import OpticalRaySharedObservations

    # Two visits to the same optical hand path, 32 seconds apart.
    times = np.arange(45) / 5
    records = np.zeros(len(times), dtype=SLIMEHR1_REC_DTYPE)
    records["flags"] = (1 << 12) | (1 << 14) | (1 << 17) | (1 << 23)
    records["native"]["rot"][..., 3] = 1
    records["imu"]["adj_rot"][..., 3] = 1
    records["native"]["pos"][:, 0] = [0, 1.65, 0]
    records["native"]["pos"][:, 2] = [0.25, 1.35, 0.45]
    records["native"]["pos"][:, 2, 0] += 0.005 * times
    arm_rotation = Rotation.from_euler("x", 45, degrees=True)
    records["imu"]["adj_rot"][:, 8] = arm_rotation.as_quat()
    bones = {
        "headShift": 0.10, "neckLength": 0.10, "shouldersWidth": 0.40,
        "shouldersDistance": 0.10, "upperArmLength": 0.30, "lowerArmLength": 0.27,
    }
    observer = OpticalRaySharedObservations(records, bones)
    earlier = observer.features(records, times, np.zeros(len(times)), 0)[1]
    observer.bank[1].append(earlier)
    second = records.copy()
    second["imu"]["adj_rot"][:, 2] = Rotation.from_euler("y", chest_turn, degrees=True).as_quat()
    second["imu"]["adj_rot"][:, 8] = (Rotation.from_euler("y", arm_turn, degrees=True) * arm_rotation).as_quat()
    later = observer.features(second, times + 32, np.zeros(len(times)), 4)[1]
    witness, _ = observer.choose(later, 1)
    assert witness is not None
    assert witness["signed_required_delta_deg"] == pytest.approx(expected, abs=1e-4)
