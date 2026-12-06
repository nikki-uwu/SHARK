"""Unit tests for Guard B first-acquisition arm hold (shark_py.shark.arm_acquisition)."""
import math

import numpy as np

from shark_py.shark import arm_acquisition as aa
from shark_py.shark import bg_reference_estimator as bgref


def _make_bg():
    return bgref.make_bgref_state()


def _prefers_holding_synthetic(ideal_deg: float, n_bins: int) -> bool:
    bg = _make_bg()
    length = 0.30
    forearm = 0.27
    radius = forearm + 0.095
    b = -0.18
    c = radius * radius + 2.0 * length * b * math.sin(math.radians(ideal_deg))
    n_samples = 5
    for i in range(n_samples):
        off = i * bgref.ARM_PACK_STRIDE
        bg.arena_trk_a[off + 1] = 0.0
        bg.arena_trk_a[off + 2] = b
        bg.arena_trk_a[off + 3] = c
        bg.arena_trk_a[off + 4] = 45.0
        bg.arena_trk_a[off + 5] = 0.40
        bg.arena_trk_a[off + 6] = 0.0
        bg.arena_trk_a[off + 7] = 0.0
        bg.arena_trk_a[off + 8] = 0.0
        bg.arena_trk_a[off + 9] = 0.0
        bg.arena_trk_a[off + 10] = radius - 0.06
        bg.arena_trk_a[off + 11] = radius + 0.06
    bg.arena_trk_b[0] = 1.0
    bg.arena_trk_b[bgref.ARM_CH_COL1_OFF + 1] = 1.0
    bg.arena_seg_i32[2, 0] = 1
    for j in range(n_bins):
        off = bgref.HMM_BIN_META_OFF + j * bgref.HMM_BIN_META_STRIDE
        bg.arena_grid_obs[off + bgref.BM_SEG] = 0.0
        bg.arena_grid_obs[off + bgref.BM_WEFF] = 1.0
        bg.arena_grid_obs[off + bgref.BM_Q0] = 0.0
        bg.arena_grid_obs[off + bgref.BM_Q1] = float(n_samples)
    bones = np.zeros(13, dtype=np.float64)
    bones[bgref.BONE_UARM_LEN] = length
    bones[bgref.BONE_LARM_LEN] = forearm
    bones[bgref.BONE_SH_W] = 0.30
    bones[bgref.BONE_SH_DIST] = 0.05
    return aa._prefers_current(bg, 1, 0, n_bins, 0.0, 11.0, radius, bones)


def test_prefers_current_requires_repeated_evidence_favoring_held_heading():
    assert not _prefers_holding_synthetic(0.0, 1)
    assert _prefers_holding_synthetic(0.0, 5)
    assert not _prefers_holding_synthetic(11.0, 5)


def test_heading_consumer_yaw_validates_publication_and_epochs():
    bg = _make_bg()
    bg.pub_u8[bgref.BG_PU_VALID] = 1
    bg.pub_i64[bgref.BG_PI_SOLVE_SEQ] = 12
    bg.pub_i64[bgref.BG_PI_RC] = 3
    bg.pub_i64[bgref.BG_PI_MOUNT_EPOCH] = 4
    bg.ingest_i64[bgref.BG_I_CURRENT_RC] = 3
    bg.ingest_i64[bgref.BG_I_CURRENT_MOUNT_EPOCH] = 4
    bg.ingest_i64[bgref.BG_I_SOLVE_EPOCH] = 5
    bg.ingest_i64[bgref.BG_I_RECENTER_EPOCH] = 6
    bg.pub_psi[:] = 0.0
    bg.pub_psi[8] = 11.11

    alt = bg.pub_psi.copy()
    alt[8] = 0.25
    identity = np.array([1, 12, 3, 4, 5, 6], dtype=np.int64)

    out = aa.heading_consumer_yaw(bg, identity, alt)
    assert float(out[8]) == 0.25

    # Epoch bump immediately reverts to raw bg.pub_psi.
    bg.ingest_i64[bgref.BG_I_SOLVE_EPOCH] = 7
    out_stale = aa.heading_consumer_yaw(bg, identity, alt)
    assert float(out_stale[8]) == 11.11


def test_arm_acquisition_publish_keeps_raw_pub_psi_intact():
    bg = _make_bg()
    bg.pub_u8[bgref.BG_PU_VALID] = 1
    bg.pub_i64[bgref.BG_PI_SOLVE_SEQ] = 9
    bg.pub_i64[bgref.BG_PI_RC] = 1
    bg.pub_i64[bgref.BG_PI_MOUNT_EPOCH] = 2
    bg.pend_i64[bgref.BG_DI_SOLVE_SEQ] = 9
    bg.pend_i64[bgref.BG_DI_RC] = 1
    bg.pend_i64[bgref.BG_DI_MOUNT_EPOCH] = 2
    bg.pend_i64[bgref.BG_DI_SOLVE_EPOCH] = 5
    bg.pend_i64[bgref.BG_DI_RECENTER_EPOCH] = 0
    bg.pub_psi[:] = 0.0
    bg.pub_psi[8] = 11.11

    guard = aa.ArmAcquisition()
    key = (9, 1, 2, 5, 0)
    guard._pending = (key, 8, 0.25)
    guard.publish(bg)

    assert float(bg.pub_psi[8]) == 11.11
    assert int(guard.identity[0]) == 1
    assert tuple(int(x) for x in guard.identity[1:6]) == key
    assert float(guard.yaw[8]) == 0.25

    # An unheld publication marks the epoch acquired and clears the override.
    guard._pending = (key, -1, 0.0)
    guard.publish(bg)
    assert int(guard.identity[0]) == 0
    assert guard._acquired_epoch == (1, 2, 5, 0)
