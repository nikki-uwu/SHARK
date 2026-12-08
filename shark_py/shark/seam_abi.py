"""Pure-leaf C-ABI seam contract and GC-safe pointer tables for SHARK 200 Hz modules.

This module intentionally imports ZERO other ``shark_py`` modules so
``SharkTransitiveCacheLocator`` keeps ``replay_loop_kernel.py`` completely
decoupled from the six compiled ``@cfunc`` seam modules:
  1. ``otpe``
  2. ``seated_lying_drift``
  3. ``auto_heading_recovery``
  4. ``high_disturbance_filter``
  5. ``online_mounting``
  6. ``bg_reference_estimator`` (ingest/reset/snapshot hooks)
"""
from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic

# Unified 3-pointer C ABI: int64(int64* ptrs, int64* iargs, float64* fargs)
SIG_SEAM = types.int64(
    types.CPointer(types.int64),
    types.CPointer(types.int64),
    types.CPointer(types.float64),
)

# Seam table slots inside seam_addrs[N_SEAMS]
SEAM_OTPE: int = 0
SEAM_SD: int = 1
SEAM_AHR: int = 2
SEAM_K9: int = 3
SEAM_OM: int = 4
SEAM_BG_INGEST: int = 5
N_SEAMS: int = 6

# Scratch argument array lengths per replay instance
SEAM_IARGS_LEN: int = 32
SEAM_FARGS_LEN: int = 32

# Op-codes per seam
OTPE_OP_STEP_DIRECT: int = 1
OTPE_OP_APPLY_BGREF: int = 2
OTPE_OP_RESET_YAW: int = 3

SD_OP_STEP: int = 1

AHR_OP_INGEST_PRE: int = 1
AHR_OP_INGEST_POST: int = 2
AHR_OP_STEP_BG_FUSION: int = 3
AHR_OP_APPLY_DOWNSTREAM: int = 4
AHR_OP_ON_RECENTER: int = 5
AHR_OP_COMB_TGT_9: int = 6

K9_OP_STEP: int = 1
K9_OP_CLEAR_DAMPED: int = 2
K9_OP_ON_RECENTER: int = 3

OM_OP_SYNC_AND_INGEST: int = 1
OM_OP_APPLY_BGREF: int = 2
OM_OP_APPLY_DOWNSTREAM: int = 3
OM_OP_PAUSE: int = 4
OM_OP_COPY_SC7: int = 5

BG_OP_INGEST_WXYZ: int = 1
BG_OP_ON_RECENTER: int = 2
BG_OP_REQ_REANCHOR: int = 3
BG_OP_SET_STAB_PAUSE: int = 4
BG_OP_SIM_T: int = 5

# Shared skeleton/tracker array dimensions validated at SeamRuntime creation
SEAM_MIN_TRK_SLOTS: int = 12
SEAM_SL_HEAD: int = 9
SEAM_SL_LH: int = 10
SEAM_SL_RH: int = 11
SEAM_N_BONES: int = 65
SEAM_N_OFFSETS: int = 21

# ---------------------------------------------------------------------------
# Array-index constants mirrored for zero-import replay_loop_kernel.py reads
# Verified against live module definitions by validate_seam_constants()
# ---------------------------------------------------------------------------

# otpe.py
ABI_OT_EB_GREEN: int = 0
ABI_OT_EB_VER: int = 1
ABI_OT_EB_SLIP: int = 4
ABI_OT_EF_SNAP_MEIG: int = 14
ABI_OT_F_OMG: int = 14
ABI_OT_I_UMASK: int = 1
ABI_OT_I_SVFV: int = 6
ABI_OT_I_COMV: int = 7
ABI_OT_I_LOCKG: int = 13
ABI_OT_U_EN: int = 0
ABI_OT_U_CLEAN: int = 2
ABI_OT_U_W: int = 3
ABI_OT_U_LA: int = 4
ABI_OT_U_RA: int = 5

# auto_heading_recovery.py
ABI_AHR_B_FRESH: int = 5
ABI_AHR_B_PRES: int = 6
ABI_AHR_B_SD_FRESH: int = 7
ABI_AHR_F_UPF: int = 10
ABI_AHR_F_DT: int = 20
ABI_AHR_FL_CONT: int = 1
ABI_AHR_FL_RUN_SD: int = 2
ABI_AHR_FL_IN_SD: int = 4
ABI_AHR_FL_OPT_CHG: int = 8
ABI_AHR_FL_DO5: int = 16
ABI_AHR_I_RC: int = 0
ABI_AHR_I_R5N: int = 3
ABI_AHR_I_L25: int = 12
ABI_AHR_SD_QX: int = 0
ABI_AHR_SD_QY: int = 1
ABI_AHR_SD_QZ: int = 2
ABI_AHR_SD_QW: int = 3
ABI_AHR_SD_ACC: int = 4
ABI_AHR_SD_YAW: int = 5
ABI_AHR_SD_UPY: int = 6
ABI_AHR_SD_CUR: int = 7
ABI_AHR_SD_DELTA: int = 8
ABI_AHR_U_EN: int = 0
ABI_AHR_U_SD_EN: int = 1
ABI_AHR_U_PCAL: int = 6
ABI_AHR_U_PTRK: int = 7
ABI_AHR_U_OFF_H: int = 16
ABI_AHR_U_SVF_OK: int = 21
ABI_AHR_U_NET: int = 26
ABI_AHR_U_COUP_SVF: int = 27
ABI_AHR_U_COUP_CAL: int = 28
ABI_AHR_U_COUP_PP: int = 29
ABI_AHR_U_COUP_SG: int = 30
ABI_AHR_MIN_5HZ: int = 100
ABI_AHR_DT5: float = 0.2
ABI_AHR_UP_MIN: float = 0.45

# seated_lying_drift.py
ABI_SD_U_EN: int = 0
ABI_SD_U_PUB_ACTIVE: int = 7
ABI_SD_U_PUB_COUNT: int = 8
ABI_SD_GI_OPT: int = 8
ABI_SD_SF_EST: int = 14
ABI_SD_SF_APP: int = 15

# high_disturbance_filter.py
ABI_K9_U_EN: int = 0
ABI_K9_U_PCAL: int = 1
ABI_K9_U_ACT: int = 3
ABI_K9_I_DMPC: int = 2
ABI_K9_F_PLIE: int = 3
ABI_K9_F_MINW: int = 5
ABI_K9_F_IMU_DT: int = 7
ABI_K9_SF_PRES: int = 0
ABI_K9_SF_SEND: int = 1
ABI_K9_SF_OPT: int = 2
ABI_K9_SF_EXT6: int = 3
ABI_K9_SF_NR: int = 4
ABI_K9_SF_AT: int = 5
ABI_K9_SF_HDISP: int = 6
ABI_K9_B_QACT: int = 6
ABI_K9_B_DAMP: int = 7
ABI_K9_N_DF: int = 5
ABI_K9_N_DM: int = 6

# online_mounting.py
ABI_OM_DT_MIN: float = 0.019
ABI_OM_U_EN: int = 0
ABI_OM_GI_HAS_ST: int = 2
ABI_OM_GF_LAST: int = 2
ABI_OM_SI_OPT: int = 3
ABI_OM_SF_YAW_COMP: int = 13

# bg_reference_estimator.py
ABI_BG_PU_VALID: int = 0
ABI_BG_PI_SEQ: int = 0
ABI_BG_PI_RC: int = 1
ABI_BG_PI_MEP: int = 2
ABI_BG_PI_ARM: int = 3
ABI_BG_PF_TPUB: int = 0
ABI_BG_PF_TSOL: int = 1
ABI_BG_PF_WEND: int = 2
ABI_BG_I_SOLVE_EPOCH: int = 3
ABI_BG_I_CURRENT_RC: int = 4
ABI_BG_I_CURRENT_MOUNT_EPOCH: int = 5
ABI_BG_I_RECENTER_EPOCH: int = 19

SEAM_CONSTANT_CHECKS: dict[str, tuple[tuple[str, Any], ...]] = {
    "otpe": (
        ("EB_GREEN", ABI_OT_EB_GREEN),
        ("EB_VER", ABI_OT_EB_VER),
        ("EB_SLIP", ABI_OT_EB_SLIP),
        ("EF_SNAP_MEIG", ABI_OT_EF_SNAP_MEIG),
        ("F_HMD_INST_OMEGA", ABI_OT_F_OMG),
        ("I_USABLE_MASK", ABI_OT_I_UMASK),
        ("I_SVF_VALID", ABI_OT_I_SVFV),
        ("I_COM_VALID", ABI_OT_I_COMV),
        ("I_LOCKED_GREEN", ABI_OT_I_LOCKG),
        ("U_ENABLED", ABI_OT_U_EN),
        ("U_HAS_CLEAN_RESET", ABI_OT_U_CLEAN),
        ("U_HAS_WAIST", ABI_OT_U_W),
        ("U_HAS_LEFT_ARM", ABI_OT_U_LA),
        ("U_HAS_RIGHT_ARM", ABI_OT_U_RA),
    ),
    "auto_heading_recovery": (
        ("AHR_B_FRESH_IN9", ABI_AHR_B_FRESH),
        ("AHR_B_PRES9", ABI_AHR_B_PRES),
        ("AHR_B_SD_FRESH", ABI_AHR_B_SD_FRESH),
        ("AHR_F_LAST_UP_FRAC", ABI_AHR_F_UPF),
        ("AHR_F_INGEST_DT_S", ABI_AHR_F_DT),
        ("AHR_INGEST_CONTINUE", ABI_AHR_FL_CONT),
        ("AHR_INGEST_RUN_SEATED", ABI_AHR_FL_RUN_SD),
        ("AHR_INGEST_IN_SEATED", ABI_AHR_FL_IN_SD),
        ("AHR_INGEST_OPT_CHG", ABI_AHR_FL_OPT_CHG),
        ("AHR_INGEST_DO5", ABI_AHR_FL_DO5),
        ("AHR_I_CURRENT_RC", ABI_AHR_I_RC),
        ("AHR_I_RING5_N", ABI_AHR_I_R5N),
        ("AHR_I_LAST_25HZ_NS", ABI_AHR_I_L25),
        ("AHR_SD_QX", ABI_AHR_SD_QX),
        ("AHR_SD_QY", ABI_AHR_SD_QY),
        ("AHR_SD_QZ", ABI_AHR_SD_QZ),
        ("AHR_SD_QW", ABI_AHR_SD_QW),
        ("AHR_SD_ACC", ABI_AHR_SD_ACC),
        ("AHR_SD_YAW", ABI_AHR_SD_YAW),
        ("AHR_SD_UPY", ABI_AHR_SD_UPY),
        ("AHR_SD_CUR", ABI_AHR_SD_CUR),
        ("AHR_SD_DELTA", ABI_AHR_SD_DELTA),
        ("AHR_U_ENABLED", ABI_AHR_U_EN),
        ("AHR_U_SEATED_DRIFT_ENABLED", ABI_AHR_U_SD_EN),
        ("AHR_U_PAUSED_CALIB", ABI_AHR_U_PCAL),
        ("AHR_U_PAUSED_TRACK", ABI_AHR_U_PTRK),
        ("AHR_U_LAST_HMD_OFF_HEAD", ABI_AHR_U_OFF_H),
        ("AHR_U_LAST_SVF_BAND_OK", ABI_AHR_U_SVF_OK),
        ("AHR_U_HAS_NET", ABI_AHR_U_NET),
        ("AHR_U_COUP_SVF_BAND_OK", ABI_AHR_U_COUP_SVF),
        ("AHR_U_COUP_CAL_LOCKED", ABI_AHR_U_COUP_CAL),
        ("AHR_U_COUP_PAUSED_POSTURE", ABI_AHR_U_COUP_PP),
        ("AHR_U_COUP_SIDEWAYS_GAZE", ABI_AHR_U_COUP_SG),
        ("MIN_5HZ_FRAMES", ABI_AHR_MIN_5HZ),
        ("SAMPLE_DT_5", ABI_AHR_DT5),
        ("UPRIGHT_FRAC_MIN", ABI_AHR_UP_MIN),
    ),
    "seated_lying_drift": (
        ("SD_U8_ENABLED", ABI_SD_U_EN),
        ("SD_U8_PUBLISHED_ACTIVE", ABI_SD_U_PUB_ACTIVE),
        ("SD_U8_PUBLISHED_COUNT", ABI_SD_U_PUB_COUNT),
        ("SD_GI_OPT_MASK", ABI_SD_GI_OPT),
        ("SD_SF_PUBLISHED_EST_DPM", ABI_SD_SF_EST),
        ("SD_SF_PUBLISHED_APPLIED_DEG", ABI_SD_SF_APP),
    ),
    "high_disturbance_filter": (
        ("K9_U_ENABLED", ABI_K9_U_EN),
        ("K9_U_PAUSED_CAL", ABI_K9_U_PCAL),
        ("K9_U_ACTIVE", ABI_K9_U_ACT),
        ("K9_I_DAMPED_COUNT", ABI_K9_I_DMPC),
        ("K9_F_PLIE", ABI_K9_F_PLIE),
        ("K9_F_MINW", ABI_K9_F_MINW),
        ("K9_F_IMU_DT", ABI_K9_F_IMU_DT),
        ("K9_SF_PRESENT", ABI_K9_SF_PRES),
        ("K9_SF_SEND", ABI_K9_SF_SEND),
        ("K9_SF_OPT", ABI_K9_SF_OPT),
        ("K9_SF_EXT6", ABI_K9_SF_EXT6),
        ("K9_SF_NEED_RST", ABI_K9_SF_NR),
        ("K9_SF_ACC_TRUST", ABI_K9_SF_AT),
        ("K9_SF_HAS_DISP", ABI_K9_SF_HDISP),
        ("B_QACT", ABI_K9_B_QACT),
        ("B_DAMP", ABI_K9_B_DAMP),
        ("N_DF", ABI_K9_N_DF),
        ("N_DM", ABI_K9_N_DM),
    ),
    "online_mounting": (
        ("DT_STEP_MIN_S", ABI_OM_DT_MIN),
        ("OM_U8_ENABLED", ABI_OM_U_EN),
        ("OM_GI_HAS_ST", ABI_OM_GI_HAS_ST),
        ("OM_GF_LAST_ST", ABI_OM_GF_LAST),
        ("OM_SI_OPT", ABI_OM_SI_OPT),
        ("OM_SF_YAW_COMP", ABI_OM_SF_YAW_COMP),
    ),
    "bg_reference_estimator": (
        ("BG_PU_VALID", ABI_BG_PU_VALID),
        ("BG_PI_SOLVE_SEQ", ABI_BG_PI_SEQ),
        ("BG_PI_RC", ABI_BG_PI_RC),
        ("BG_PI_MOUNT_EPOCH", ABI_BG_PI_MEP),
        ("BG_PI_ARM_MASK", ABI_BG_PI_ARM),
        ("BG_PF_T_PUB_SEC", ABI_BG_PF_TPUB),
        ("BG_PF_T_SOLVE_SEC", ABI_BG_PF_TSOL),
        ("BG_PF_WINDOW_END_T_SEC", ABI_BG_PF_WEND),
        ("BG_I_SOLVE_EPOCH", ABI_BG_I_SOLVE_EPOCH),
        ("BG_I_CURRENT_RC", ABI_BG_I_CURRENT_RC),
        ("BG_I_CURRENT_MOUNT_EPOCH", ABI_BG_I_CURRENT_MOUNT_EPOCH),
        ("BG_I_RECENTER_EPOCH", ABI_BG_I_RECENTER_EPOCH),
    ),
}

# ---------------------------------------------------------------------------
# Exact field specs (name, shape, dtype_name) for all 6 seamed NamedTuples
# ---------------------------------------------------------------------------

StateFieldSpec = tuple[str, tuple[int, ...], str]

OTPE_STATE_SPEC: tuple[StateFieldSpec, ...] = (
    ("f64", (21,), "float64"),
    ("i64", (26,), "int64"),
    ("u8", (9,), "uint8"),
    ("a_f", (27,), "float64"),
    ("k_f", (81,), "float64"),
    ("ah_f", (3,), "float64"),
    ("r_adj", (81,), "float64"),
    ("p_hmd", (3,), "float64"),
    ("a_com_ch", (3,), "float64"),
    ("ah_com", (3,), "float64"),
    ("k_com_ch", (9,), "float64"),
    ("svf", (6, 108), "float64"),
    ("ph_svf", (6, 3), "float64"),
    ("com", (8, 15), "float64"),
    ("slot_f", (5, 9), "float64"),
    ("slot_b", (4, 9), "bool"),
    ("age_scr", (9,), "float64"),
    ("q_ktk", (9, 9), "float64"),
    ("sig_k", (9, 9), "float64"),
    ("gram", (9, 36), "float64"),
    ("rhs", (9, 6), "float64"),
    ("u_nominal", (9, 6), "float64"),
    ("u_minimax", (9, 6), "float64"),
    ("u_prior", (9, 6), "float64"),
    ("u_online_hat", (9, 6), "float64"),
    ("u_hat", (9, 6), "float64"),
    ("u_arm_online", (2, 6), "float64"),
    ("u_arm", (2, 6), "float64"),
    ("arm_gr", (2, 43), "float64"),
    ("edge_f", (15, 9), "float64"),
    ("edge_min_eig", (9,), "float64"),
    ("edge_b", (6, 9), "bool"),
    ("slip_bad", (9,), "int32"),
    ("b_stats", (9, 5, 16), "float64"),
    ("yaw_al", (9, 6), "float64"),
    ("bg_f", (9, 55), "float64"),
    ("bg_b", (9, 3), "bool"),
    ("gram_ch", (9,), "float64"),
    ("rhs_ch", (3,), "float64"),
    ("u_ch_prior", (3,), "float64"),
    ("u_ch_hat", (3,), "float64"),
    ("snap_e", (9, 6), "float64"),
    ("snap_ch", (3,), "float64"),
    ("last_mnt_q4", (9, 4), "float64"),
    ("has_mnt", (9,), "bool"),
    ("mnt_dm9", (9, 9), "float64"),
    ("mnt_ddeg", (9,), "float64"),
    ("mnt_dok", (9,), "bool"),
    ("hist_t", (16,), "float64"),
    ("hist_u", (16, 9, 6), "float64"),
    ("hmd_anc", (7,), "float64"),
    ("prev_omg", (4,), "float64"),
    ("bones", (8,), "float64"),
    ("scratch", (54,), "float64"),
    ("m4a_has_pending", (6,), "bool"),
    ("m4a_pending_t1", (6,), "float64"),
    ("m4a_pending_dv", (6, 6), "float64"),
)
# Tail pointer slots for OTPE
OTPE_PTR_BG_PUB_ME: int = 57
OTPE_PTR_BG_PUB_U_BG: int = 58
OTPE_PTR_BG_PUB_G_BG: int = 59
OTPE_PTR_BG_PUB_EDGE_B: int = 60
OTPE_PTR_BG_PUB_RHS_BG: int = 61
OTPE_PTR_BG_PUB_U_WIN_BG: int = 62
OTPE_PTR_FEB_F64: int = 63
OTPE_PTR_FEB_I64: int = 64
OTPE_PTR_FEB_AF: int = 65
OTPE_PTR_FEB_KF: int = 66
OTPE_PTR_FEB_AHF: int = 67
OTPE_PTR_FEB_PNECK: int = 68
OTPE_PTR_FEB_SUSABLE: int = 69
OTPE_PTR_FEB_SFRESH: int = 70
OTPE_PTR_PS_F64: int = 71
OTPE_PTR_PS_I64: int = 72
OTPE_PTR_PS_U8: int = 73
OTPE_PTR_DYN_AWORLD: int = 74
OTPE_PTR_DYN_RADJ: int = 75
OTPE_PTR_DYN_AGE9: int = 76
OTPE_PTR_DYN_MAXAGE9: int = 77
OTPE_PTRS_LEN: int = 78

SD_STATE_SPEC: tuple[StateFieldSpec, ...] = (
    ("rls", (9, 4, 25), "float64"),
    ("cx", (9, 2, 5), "float64"),
    ("cov", (9, 9), "float64"),
    ("sf", (9, 16), "float64"),
    ("si", (9, 15), "int64"),
    ("sv", (9, 18), "float64"),
    ("gf", (6,), "float64"),
    ("gi", (9,), "int64"),
    ("hip", (150,), "float64"),
    ("hip_fr", (125,), "bool"),
    ("blk_g", (9, 125, 3), "float64"),
    ("stft", (9, 1500), "float64"),
    ("fft_re", (2048,), "float64"),
    ("fft_im", (2048,), "float64"),
    ("cos_tbl", (1024,), "float64"),
    ("sin_tbl", (1024,), "float64"),
    ("bit_rev", (2048,), "int32"),
    ("hann", (1500,), "float64"),
    ("stft_seg", (1500,), "float64"),
    ("stft_win", (1500,), "float64"),
    ("a_prior", (25,), "float64"),
    ("rc_scr", (9,), "float64"),
    ("u8", (9,), "uint8"),
)
SD_PTR_AHR_SCRATCH_SD: int = 23
SD_PTR_AHR_B9: int = 24
SD_PTRS_LEN: int = 25

AHR_STATE_SPEC: tuple[StateFieldSpec, ...] = (
    ("ring_q5", (600, 36), "float32"),
    ("ring_v5", (600, 21), "float32"),
    ("ring5_fidx", (600,), "int64"),
    ("prev_5hz_q", (36,), "float32"),
    ("prev_5hz_hmd", (3,), "float64"),
    ("ring_af", (750, 27), "float64"),
    ("ring_kf", (750, 81), "float64"),
    ("ring_fwd", (750, 4), "float64"),
    ("ring_ahf", (750, 3), "float64"),
    ("ring_acom", (750, 3), "float64"),
    ("ring_kcom", (750, 9), "float64"),
    ("ring_ahcom", (750, 3), "float64"),
    ("ring_up", (750,), "bool"),
    ("ring_wh", (750,), "float64"),
    ("ring_com_ok", (750,), "bool"),
    ("ring_sm", (750,), "int32"),
    ("online_deg", (9,), "float64"),
    ("applied_deg", (9,), "float64"),
    ("applied_rad", (9,), "float64"),
    ("target_deg", (9,), "float64"),
    ("ctrl_target_deg", (9,), "float64"),
    ("comb_tgt_deg", (9,), "float64"),
    ("bg_delta", (9,), "float64"),
    ("bg_delta_tgt", (9,), "float64"),
    ("last_step", (9,), "float64"),
    ("cal_edge_yaw", (9,), "float64"),
    ("cal_edge_info", (9,), "float64"),
    ("ori_obs", (9,), "float64"),
    ("svf_obs", (9,), "float64"),
    ("svf_ni", (9,), "float64"),
    ("svf_tni", (9,), "float64"),
    ("veto_clk", (9,), "float64"),
    ("cached_rad", (9,), "float64"),
    ("w", (9,), "float64"),
    ("y", (9,), "float64"),
    ("down_w7", (7,), "float64"),
    ("down_y7", (7,), "float64"),
    ("stand_st", (16,), "float64"),
    ("b9", (8, 9), "bool"),
    ("arm_ctrl_anchored", (2,), "bool"),
    ("bg_vectors", (6, 9), "float64"),
    ("bg_matrices", (7, 9, 9), "float64"),
    ("scratch_sd", (9, 9), "float64"),
    ("phys_q9", (9, 4), "float64"),
    ("raw_q9", (9, 4), "float64"),
    ("acc9", (9, 3), "float64"),
    ("nat_pq", (3, 7), "float64"),
    ("f64", (21,), "float64"),
    ("i64", (25,), "int64"),
    ("u8", (32,), "uint8"),
)
AHR_PTR_OTPE_RADJ: int = 50
AHR_PTR_OTPE_AF: int = 51
AHR_PTR_OTPE_KF: int = 52
AHR_PTR_OTPE_AHF: int = 53
AHR_PTR_OTPE_ACOM: int = 54
AHR_PTR_OTPE_KCOM: int = 55
AHR_PTR_OTPE_AHCOM: int = 56
AHR_PTR_BG_PUB_OBS: int = 57
AHR_PTR_BG_PUB_SIG: int = 58
AHR_PTR_BG_PUB_ME: int = 59
AHR_PTR_BG_PUB_LSP: int = 60
AHR_PTR_SKEL_LROT: int = 61
AHR_PTR_PS_F64: int = 62
AHR_PTR_PS_I64: int = 63
AHR_PTR_PS_U8: int = 64
AHR_PTR_DYN_YAW_FOR_HDG: int = 65
AHR_PTRS_LEN: int = 66

K9_STATE_SPEC: tuple[StateFieldSpec, ...] = (
    ("props12", (12,), "float64"),
    ("ue", (9, 6), "float64"),
    ("hmd_v", (3, 9), "float64"),
    ("icnt", (9,), "int32"),
    ("ien", (9, 4, 2), "int32"),
    ("iu", (9, 4, 3), "float64"),
    ("caw", (27,), "float64"),
    ("rmat", (4, 81), "float64"),
    ("qbuf", (3, 9, 4), "float64"),
    ("eff_q", (9, 4), "float64"),
    ("weights", (9,), "float64"),
    ("age2", (2, 9), "float64"),
    ("c2_f", (6, 249), "float64"),
    ("c2_m", (7, 4), "float64"),
    ("s4_f", (8, 111), "float64"),
    ("s4_m", (3, 4), "float64"),
    ("lp_f", (2, 242), "float64"),
    ("lp_t0", (10,), "float64"),
    ("li_f", (2, 54), "float64"),
    ("li_t0", (2,), "float64"),
    ("sm_t", (50, 512), "float64"),
    ("sm_v", (50, 512), "float64"),
    ("sm_idx", (50, 3), "int32"),
    ("sm_out", (50,), "float64"),
    ("pk_cur", (2, 9), "float64"),
    ("dob_v", (12, 27), "float64"),
    ("ns", (11, 9), "float64"),
    ("nb", (8, 9), "bool"),
    ("oke", (10,), "bool"),
    ("pvc7", (2, 3), "float64"),
    ("f64", (8,), "float64"),
    ("i64", (4,), "int64"),
    ("u8", (14,), "uint8"),
    ("in_q", (2, 9, 4), "float64"),
    ("in_acc", (27,), "float64"),
    ("in_f9", (3, 9), "float64"),
    ("in_flags", (7, 9), "bool"),
    ("in_last_ns", (9,), "int64"),
    ("in_est_u", (9, 6), "float64"),
    ("in_head", (11,), "float64"),
    ("om_wy", (2, 7), "float64"),
    ("work1", (2, 1), "float64"),
    ("work3", (3, 3), "float64"),
    ("work5", (2, 5), "float64"),
    ("work9", (12, 9), "float64"),
    ("work10", (7, 10), "float64"),
    ("work27", (15, 27), "float64"),
    ("work30", (2, 30), "float64"),
    ("work81", (5, 81), "float64"),
)
K9_PTR_TRK_POS: int = 49
K9_PTR_TRK_ROT: int = 50
K9_PTR_OTPE_UHAT: int = 51
K9_PTR_SKEL_OFFSETS: int = 52
K9_PTR_SKEL_LROT: int = 53
K9_PTR_SKEL_ROFF: int = 54
K9_PTRS_LEN: int = 55

OM_STATE_SPEC: tuple[StateFieldSpec, ...] = (
    ("sf", (7, 17), "float64"),
    ("si", (7, 5), "int8"),
    ("gf", (22,), "float64"),
    ("gi", (18,), "int64"),
    ("cf", (8,), "int8"),
    ("offsets_deg", (7,), "float64"),
    ("u8", (2,), "uint8"),
    ("ah_yaw", (9,), "float64"),
    ("ah_svf", (9,), "float64"),
    ("ah_info", (9,), "float64"),
    ("k9_dist", (9,), "bool"),
    ("str_ed", (9,), "bool"),
    ("prev_ri", (7, 9), "float64"),
    ("cur_ri", (7, 9), "float64"),
    ("cur_rh", (9,), "float64"),
    ("hmd_anc_r", (9,), "float64"),
    ("om_ema", (7, 3), "float64"),
    ("svf_st", (4, 6), "float64"),
    ("svf_out", (2, 3), "float64"),
    ("lag_f", (64, 6), "float64"),
    ("wa_t", (160,), "float64"),
    ("wa_f", (160, 3, 3), "float64"),
    ("wa_v", (160, 3), "bool"),
    ("wtw_t", (128, 2), "float64"),
    ("wtw_r", (128, 3), "float64"),
    ("wtw_v", (128, 3), "bool"),
    ("wb_t", (192, 2), "float64"),
    ("wb_f", (192, 4, 9), "float64"),
    ("wb_omx", (192, 2), "float64"),
    ("wb_v", (192, 4), "bool"),
    ("tw_buf", (128,), "float64"),
    ("s_hp", (3,), "float64"),
    ("s_hr", (4,), "float64"),
    ("s_br", (36,), "float64"),
    ("s_ba", (27,), "float64"),
    ("s_bag", (9,), "float64"),
    ("s_bv", (9,), "bool"),
    ("s_opt", (7,), "int8"),
    ("s_acc_t", (7,), "int8"),
    ("s_max_age", (7,), "float64"),
    ("window_values", (3, 7), "float64"),
    ("window_ok", (2, 7), "bool"),
    ("tick_omega", (2, 7, 3), "float64"),
    ("tick_vectors", (9, 7), "float64"),
    ("tick_ok", (7,), "bool"),
)
OM_PTR_AHR_ONLINE: int = 45
OM_PTR_AHR_SVF_OBS: int = 46
OM_PTR_AHR_SVF_NI: int = 47
OM_PTR_BG_PUB_MOUNT: int = 48
OM_PTR_SKEL_LROT: int = 49
OM_PTR_SKEL_ROFF: int = 50
OM_PTR_K9_OM_WY: int = 51
OM_PTR_SKEL_OM_W7: int = 52
OM_PTR_SKEL_OM_Y7: int = 53
OM_PTR_PS_F64: int = 54
OM_PTR_PS_U8: int = 55
OM_PTRS_LEN: int = 56

BG_STATE_SPEC: tuple[StateFieldSpec, ...] = (
    ("ring_t", (16384,), "float64"),
    ("ring_q3", (442368,), "float32"),
    ("ring_acc", (442368,), "float32"),
    ("ring_hp", (49152,), "float32"),
    ("ring_hq", (49152,), "float32"),
    ("ring_hand", (98304,), "float32"),
    ("ring_rc", (16384,), "int32"),
    ("ring_flags", (16384,), "int32"),
    ("aa_buf", (3, 70), "float64"),
    ("aa_prev_q", (40,), "float64"),
    ("aa_c", (5,), "float64"),
    ("rst_i32", (3, 32), "int32"),
    ("rst_t_sec", (32,), "float64"),
    ("rst_f64", (2, 288), "float64"),
    ("ing_f64", (400,), "float64"),
    ("ingest_i64", (24,), "int64"),
    ("ingest_f64", (4,), "float64"),
    ("ingest_u8", (40,), "uint8"),
    ("input_fresh", (9,), "uint8"),
    ("input_quats", (9, 4), "float64"),
    ("input_acc", (9, 3), "float64"),
    ("snap_t", (16384,), "float64"),
    ("snap_q3", (442368,), "float32"),
    ("snap_acc", (442368,), "float32"),
    ("snap_hp", (49152,), "float32"),
    ("snap_hq", (49152,), "float32"),
    ("snap_hand", (98304,), "float32"),
    ("snap_rc", (16384,), "int32"),
    ("snap_flags", (16384,), "int32"),
    ("snap_rst_i32", (3, 32), "int32"),
    ("snap_rst_t", (32,), "float64"),
    ("snap_rst_f64", (2, 288), "float64"),
    ("arena_seg_flags", (15000,), "uint8"),
    ("arena_seg_upy7", (105000,), "int16"),
    ("arena_filt", (3, 15256), "float64"),
    ("arena_trk_a", (90000,), "float32"),
    ("arena_trk_b", (90000,), "float32"),
    ("arena_hmd_ahf", (22500,), "float32"),
    ("arena_grid_tg", (610,), "float64"),
    ("arena_grid_obs", (18300,), "float64"),
    ("arena_grid_locw", (6100,), "float64"),
    ("arena_grid_lf", (27450,), "float64"),
    ("arena_grid_vec64", (21960,), "float64"),
    ("arena_grid_diag32", (35380,), "float32"),
    ("arena_grid_byte", (12200,), "uint8"),
    ("arena_seg_i32", (7, 8), "int32"),
    ("arena_seg_bool", (2, 8), "bool"),
    ("arena_seg_f64", (3, 8), "float64"),
    ("arena_chain_f64", (2044,), "float64"),
    ("arena_strap_f64", (4, 378), "float64"),
    ("arena_work_f64", (1101,), "float64"),
    ("arena_work_i32", (12,), "int32"),
    ("arena_work_bool", (112,), "bool"),
    ("arena_arm_out_f32", (4,), "float32"),
    ("priors_f64", (347,), "float64"),
    ("priors_i32", (8,), "int32"),
    ("priors_bool", (72,), "bool"),
    ("solve_i64", (36,), "int64"),
    ("solve_f64", (16,), "float64"),
    ("solve_u8", (16,), "uint8"),
    ("pub_psi", (9,), "float64"),
    ("pub_obs", (9,), "int32"),
    ("pub_sig", (9,), "float64"),
    ("pub_me", (9,), "float64"),
    ("pub_lsp", (81,), "float64"),
    ("pub_u_bg", (9, 6), "float64"),
    ("pub_g_bg", (9, 36), "float64"),
    ("pub_rhs_bg", (9, 6), "float64"),
    ("pub_u_win_bg", (9, 6), "float64"),
    ("pub_edge_b", (3, 9), "bool"),
    ("pub_mount", (2, 7), "float64"),
    ("pub_arm_f32", (2, 2), "float32"),
    ("pub_i64", (9,), "int64"),
    ("pub_f64", (4,), "float64"),
    ("pub_u8", (8,), "uint8"),
    ("pend_psi", (9,), "float64"),
    ("pend_obs", (9,), "int32"),
    ("pend_sig", (9,), "float64"),
    ("pend_me", (9,), "float64"),
    ("pend_lsp", (81,), "float64"),
    ("pend_u_bg", (9, 6), "float64"),
    ("pend_g_bg", (9, 36), "float64"),
    ("pend_rhs_bg", (9, 6), "float64"),
    ("pend_u_win_bg", (9, 6), "float64"),
    ("pend_edge_b", (3, 9), "bool"),
    ("pend_mount", (2, 7), "float64"),
    ("pend_arm_f32", (2, 2), "float32"),
    ("pend_i64", (8,), "int64"),
    ("pend_f64", (4,), "float64"),
    ("pend_u8", (8,), "uint8"),
)
BG_PTR_TRK_POS: int = 90
BG_PTR_TRK_ROT: int = 91
BG_PTRS_LEN: int = 92


# ---------------------------------------------------------------------------
# Numba LLVM @intrinsic primitives (pure C-ABI, nogil, zero heap allocs)
# ---------------------------------------------------------------------------

@intrinsic
def int_to_voidptr(typingctx: Any, addr: Any) -> Any:
    """Convert an int64 raw memory address into a Numba voidptr for carray."""
    sig = types.voidptr(types.int64)

    def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
        return builder.inttoptr(args[0], ir.IntType(8).as_pointer())

    return sig, codegen


@intrinsic
def call_cfunc_seam(
    typingctx: Any,
    fn_addr: Any,
    ptrs_addr: Any,
    iargs_addr: Any,
    fargs_addr: Any,
) -> Any:
    """Invoke a compiled @cfunc(SIG_SEAM) directly via indirect LLVM C call."""
    sig = types.int64(types.int64, types.int64, types.int64, types.int64)

    def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
        i64 = ir.IntType(64)
        i64p = i64.as_pointer()
        f64p = ir.DoubleType().as_pointer()
        fn_ty = ir.FunctionType(i64, [i64p, i64p, f64p])
        fn_ptr = builder.inttoptr(args[0], fn_ty.as_pointer())
        return builder.call(
            fn_ptr,
            [
                builder.inttoptr(args[1], i64p),
                builder.inttoptr(args[2], i64p),
                builder.inttoptr(args[3], f64p),
            ],
        )

    return sig, codegen


# ---------------------------------------------------------------------------
# Strict pointer validation and GC-safe SeamRuntime container
# ---------------------------------------------------------------------------

def validate_array_ptr(
    arr: Any,
    *,
    name: str,
    exp_shape: tuple[int, ...],
    exp_dtype: str,
    min_rows: int = 0,
) -> int:
    """Validate that ``arr`` is a C-contiguous ndarray matching expected shape/dtype."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name}: expected numpy.ndarray, got {type(arr).__name__}")
    if not arr.flags.c_contiguous:
        raise ValueError(f"{name}: array must be C-contiguous (strides={arr.strides})")
    if arr.dtype.name != exp_dtype:
        raise ValueError(f"{name}: dtype {arr.dtype.name} != expected {exp_dtype}")
    if min_rows > 0:
        if arr.ndim != len(exp_shape) or arr.shape[0] < min_rows or arr.shape[1:] != exp_shape[1:]:
            raise ValueError(
                f"{name}: shape {arr.shape} does not satisfy (>={min_rows}, {exp_shape[1:]})"
            )
    elif arr.shape != exp_shape:
        raise ValueError(f"{name}: shape {arr.shape} != expected {exp_shape}")
    ptr = int(arr.ctypes.data)
    if ptr == 0:
        raise ValueError(f"{name}: null array data pointer")
    return ptr


def pack_namedtuple_ptrs(
    state: Any,
    spec: Sequence[StateFieldSpec],
    *,
    extra_arrays: Sequence[tuple[str, Any, tuple[int, ...], str, int]] = (),
    n_dynamic_tail: int = 0,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Validate every NamedTuple field + extra cross-state arrays and pack int64 pointers."""
    fields = getattr(state, "_fields", None)
    if fields is None:
        raise TypeError(f"{type(state).__name__}: expected NamedTuple with _fields")
    if len(fields) != len(spec):
        raise TypeError(f"{type(state).__name__}: field count {len(fields)} != spec {len(spec)}")
    total_len = len(spec) + len(extra_arrays) + int(n_dynamic_tail)
    ptrs = np.zeros(total_len, dtype=np.int64)
    refs: list[np.ndarray] = []
    cls_name = type(state).__name__
    for i, (exp_name, exp_shape, exp_dtype) in enumerate(spec):
        if fields[i] != exp_name:
            raise TypeError(f"{cls_name}[{i}]: field {fields[i]!r} != expected {exp_name!r}")
        arr = getattr(state, exp_name)
        ptrs[i] = validate_array_ptr(
            arr,
            name=f"{cls_name}.{exp_name}",
            exp_shape=exp_shape,
            exp_dtype=exp_dtype,
        )
        refs.append(arr)
    base = len(spec)
    for j, (ename, arr, exp_shape, exp_dtype, min_rows) in enumerate(extra_arrays):
        ptrs[base + j] = validate_array_ptr(
            arr,
            name=ename,
            exp_shape=exp_shape,
            exp_dtype=exp_dtype,
            min_rows=min_rows,
        )
        refs.append(arr)
    return ptrs, tuple(refs)


class SeamPtrs(NamedTuple):
    """Per-replay thread-local pointer tables and scalar argument scratch arrays."""
    otpe: np.ndarray
    sd: np.ndarray
    ahr: np.ndarray
    k9: np.ndarray
    om: np.ndarray
    bg: np.ndarray
    iargs: np.ndarray
    fargs: np.ndarray


class SeamRuntime:
    """GC-safe owner of compiled @cfunc addresses and validated raw pointer tables.

    Holds strong references to ``bundle`` and every validated backing ndarray
    for the full lifetime of the replay so raw pointers passed across the C ABI
    can never dangle or alias misaligned memory.
    """

    __slots__ = ("bundle", "addrs", "ptrs", "_refs")

    def __init__(self, bundle: Any, addrs: Sequence[int]) -> None:
        if len(addrs) != N_SEAMS:
            raise ValueError(f"Expected {N_SEAMS} seam addresses, got {len(addrs)}")
        addr_arr = np.asarray(addrs, dtype=np.int64)
        if addr_arr.shape != (N_SEAMS,) or not addr_arr.flags.c_contiguous:
            addr_arr = np.ascontiguousarray(addr_arr, dtype=np.int64)

        otpe_ptrs, otpe_refs = pack_namedtuple_ptrs(
            bundle.otpe,
            OTPE_STATE_SPEC,
            extra_arrays=(
                ("bg.pub_me", bundle.bg.pub_me, (9,), "float64", 0),
                ("bg.pub_u_bg", bundle.bg.pub_u_bg, (9, 6), "float64", 0),
                ("bg.pub_g_bg", bundle.bg.pub_g_bg, (9, 36), "float64", 0),
                ("bg.pub_edge_b", bundle.bg.pub_edge_b, (3, 9), "bool", 0),
                ("bg.pub_rhs_bg", bundle.bg.pub_rhs_bg, (9, 6), "float64", 0),
                ("bg.pub_u_win_bg", bundle.bg.pub_u_win_bg, (9, 6), "float64", 0),
                ("feb.f64", bundle.feb.f64, (16,), "float64", 0),
                ("feb.i64", bundle.feb.i64, (16,), "int64", 0),
                ("feb.a_f", bundle.feb.a_f, (27,), "float64", 0),
                ("feb.k_f", bundle.feb.k_f, (81,), "float64", 0),
                ("feb.ah_f", bundle.feb.ah_f, (3,), "float64", 0),
                ("feb.p_neck", bundle.feb.p_neck, (3,), "float64", 0),
                ("feb.slot_usable", bundle.feb.slot_usable, (9,), "bool", 0),
                ("feb.slot_fresh", bundle.feb.slot_fresh, (9,), "bool", 0),
                ("ps.f64", bundle.ps.f64, (16,), "float64", 0),
                ("ps.i64", bundle.ps.i64, (8,), "int64", 0),
                ("ps.u8", bundle.ps.u8, (12,), "uint8", 0),
            ),
            n_dynamic_tail=4,
        )
        assert otpe_ptrs.size == OTPE_PTRS_LEN

        sd_ptrs, sd_refs = pack_namedtuple_ptrs(
            bundle.sd,
            SD_STATE_SPEC,
            extra_arrays=(
                ("ahr.scratch_sd", bundle.ahr.scratch_sd, (9, 9), "float64", 0),
                ("ahr.b9", bundle.ahr.b9, (8, 9), "bool", 0),
            ),
        )
        assert sd_ptrs.size == SD_PTRS_LEN

        ahr_ptrs, ahr_refs = pack_namedtuple_ptrs(
            bundle.ahr,
            AHR_STATE_SPEC,
            extra_arrays=(
                ("otpe.r_adj", bundle.otpe.r_adj, (81,), "float64", 0),
                ("otpe.a_f", bundle.otpe.a_f, (27,), "float64", 0),
                ("otpe.k_f", bundle.otpe.k_f, (81,), "float64", 0),
                ("otpe.ah_f", bundle.otpe.ah_f, (3,), "float64", 0),
                ("otpe.a_com_ch", bundle.otpe.a_com_ch, (3,), "float64", 0),
                ("otpe.k_com_ch", bundle.otpe.k_com_ch, (9,), "float64", 0),
                ("otpe.ah_com", bundle.otpe.ah_com, (3,), "float64", 0),
                ("bg.pub_obs", bundle.bg.pub_obs, (9,), "int32", 0),
                ("bg.pub_sig", bundle.bg.pub_sig, (9,), "float64", 0),
                ("bg.pub_me", bundle.bg.pub_me, (9,), "float64", 0),
                ("bg.pub_lsp", bundle.bg.pub_lsp, (81,), "float64", 0),
                ("skel.bone_local_rot", bundle.skel.bone_local_rot, (SEAM_N_BONES, 4), "float64", 0),
                ("ps.f64", bundle.ps.f64, (16,), "float64", 0),
                ("ps.i64", bundle.ps.i64, (8,), "int64", 0),
                ("ps.u8", bundle.ps.u8, (12,), "uint8", 0),
            ),
            n_dynamic_tail=1,
        )
        assert ahr_ptrs.size == AHR_PTRS_LEN

        k9_ptrs, k9_refs = pack_namedtuple_ptrs(
            bundle.k9,
            K9_STATE_SPEC,
            extra_arrays=(
                ("trk.pos", bundle.trk.pos, (SEAM_MIN_TRK_SLOTS, 3), "float64", SEAM_MIN_TRK_SLOTS),
                ("trk.rot", bundle.trk.rot, (SEAM_MIN_TRK_SLOTS, 4), "float64", SEAM_MIN_TRK_SLOTS),
                ("otpe.u_hat", bundle.otpe.u_hat, (9, 6), "float64", 0),
                ("skel.offsets", bundle.skel.offsets, (SEAM_N_OFFSETS,), "float64", 0),
                ("skel.bone_local_rot", bundle.skel.bone_local_rot, (SEAM_N_BONES, 4), "float64", 0),
                ("skel.bone_rot_offset", bundle.skel.bone_rot_offset, (SEAM_N_BONES, 4), "float64", 0),
            ),
        )
        assert k9_ptrs.size == K9_PTRS_LEN

        om_ptrs, om_refs = pack_namedtuple_ptrs(
            bundle.om,
            OM_STATE_SPEC,
            extra_arrays=(
                ("ahr.online_deg", bundle.ahr.online_deg, (9,), "float64", 0),
                ("ahr.svf_obs", bundle.ahr.svf_obs, (9,), "float64", 0),
                ("ahr.svf_ni", bundle.ahr.svf_ni, (9,), "float64", 0),
                ("bg.pub_mount", bundle.bg.pub_mount, (2, 7), "float64", 0),
                ("skel.bone_local_rot", bundle.skel.bone_local_rot, (SEAM_N_BONES, 4), "float64", 0),
                ("skel.bone_rot_offset", bundle.skel.bone_rot_offset, (SEAM_N_BONES, 4), "float64", 0),
                ("k9.om_wy", bundle.k9.om_wy, (2, 7), "float64", 0),
                ("skel.om_w7", bundle.skel.om_w7, (7,), "float64", 0),
                ("skel.om_y7", bundle.skel.om_y7, (7,), "float64", 0),
                ("ps.f64", bundle.ps.f64, (16,), "float64", 0),
                ("ps.u8", bundle.ps.u8, (12,), "uint8", 0),
            ),
        )
        assert om_ptrs.size == OM_PTRS_LEN

        bg_ptrs, bg_refs = pack_namedtuple_ptrs(
            bundle.bg,
            BG_STATE_SPEC,
            extra_arrays=(
                ("trk.pos", bundle.trk.pos, (SEAM_MIN_TRK_SLOTS, 3), "float64", SEAM_MIN_TRK_SLOTS),
                ("trk.rot", bundle.trk.rot, (SEAM_MIN_TRK_SLOTS, 4), "float64", SEAM_MIN_TRK_SLOTS),
            ),
        )
        assert bg_ptrs.size == BG_PTRS_LEN

        iargs = np.zeros(SEAM_IARGS_LEN, dtype=np.int64)
        fargs = np.zeros(SEAM_FARGS_LEN, dtype=np.float64)

        self.bundle = bundle
        self.addrs = addr_arr
        self.ptrs = SeamPtrs(otpe_ptrs, sd_ptrs, ahr_ptrs, k9_ptrs, om_ptrs, bg_ptrs, iargs, fargs)
        self._refs = (
            bundle,
            otpe_refs,
            sd_refs,
            ahr_refs,
            k9_refs,
            om_refs,
            bg_refs,
        )


def verify_module_constants(module_map: dict[str, Any]) -> None:
    """Verify every mirrored index constant in seam_abi.py matches live modules."""
    for mod_key, pairs in SEAM_CONSTANT_CHECKS.items():
        mod = module_map.get(mod_key)
        if mod is None:
            raise KeyError(f"Missing module {mod_key!r} for seam constant verification")
        for attr_name, expected in pairs:
            actual = getattr(mod, attr_name)
            if actual != expected:
                raise AssertionError(
                    f"Seam constant mismatch: {mod_key}.{attr_name}={actual!r} != seam_abi {expected!r}"
                )


@njit(nogil=True, cache=True)
def heading_consumer_yaw(bg, identity: np.ndarray, alternate_yaw: np.ndarray) -> np.ndarray:
    """Match the native publication and epoch before handing AHR a separate vector."""
    if (
        identity[0]
        and bg.pub_u8[ABI_BG_PU_VALID]
        and bg.pub_i64[ABI_BG_PI_SEQ] == identity[1]
        and bg.pub_i64[ABI_BG_PI_RC] == identity[2]
        and bg.pub_i64[ABI_BG_PI_MEP] == identity[3]
        and bg.ingest_i64[ABI_BG_I_CURRENT_RC] == identity[2]
        and bg.ingest_i64[ABI_BG_I_CURRENT_MOUNT_EPOCH] == identity[3]
        and bg.ingest_i64[ABI_BG_I_SOLVE_EPOCH] == identity[4]
        and bg.ingest_i64[ABI_BG_I_RECENTER_EPOCH] == identity[5]
    ):
        return alternate_yaw
    return bg.pub_psi


__all__ = [
    "AHR_OP_APPLY_DOWNSTREAM", "AHR_OP_COMB_TGT_9", "AHR_OP_INGEST_POST", "AHR_OP_INGEST_PRE",
    "AHR_OP_ON_RECENTER", "AHR_OP_STEP_BG_FUSION", "AHR_PTR_PS_F64", "AHR_PTR_PS_I64", "AHR_PTR_PS_U8",
    "AHR_PTRS_LEN", "AHR_STATE_SPEC",
    "BG_OP_INGEST_WXYZ", "BG_OP_ON_RECENTER", "BG_OP_REQ_REANCHOR", "BG_OP_SET_STAB_PAUSE",
    "BG_OP_SIM_T", "BG_PTRS_LEN", "BG_STATE_SPEC",
    "K9_OP_CLEAR_DAMPED", "K9_OP_ON_RECENTER", "K9_OP_STEP", "K9_PTRS_LEN", "K9_STATE_SPEC",
    "N_SEAMS", "OM_OP_APPLY_BGREF", "OM_OP_APPLY_DOWNSTREAM", "OM_OP_COPY_SC7",
    "OM_OP_PAUSE", "OM_OP_SYNC_AND_INGEST", "OM_PTR_PS_F64", "OM_PTR_PS_U8", "OM_PTRS_LEN", "OM_STATE_SPEC",
    "OTPE_OP_APPLY_BGREF", "OTPE_OP_RESET_YAW", "OTPE_OP_STEP_DIRECT",
    "OTPE_PTR_FEB_AF", "OTPE_PTR_FEB_AHF", "OTPE_PTR_FEB_F64", "OTPE_PTR_FEB_I64",
    "OTPE_PTR_FEB_KF", "OTPE_PTR_FEB_PNECK", "OTPE_PTR_FEB_SFRESH", "OTPE_PTR_FEB_SUSABLE",
    "OTPE_PTR_PS_F64", "OTPE_PTR_PS_I64", "OTPE_PTR_PS_U8",
    "OTPE_PTR_DYN_MAXAGE9", "OTPE_PTRS_LEN", "OTPE_STATE_SPEC",
    "SD_OP_STEP", "SD_PTRS_LEN", "SD_STATE_SPEC",
    "SEAM_AHR", "SEAM_BG_INGEST", "SEAM_CONSTANT_CHECKS", "SEAM_FARGS_LEN", "SEAM_IARGS_LEN",
    "SEAM_K9", "SEAM_MIN_TRK_SLOTS", "SEAM_N_BONES", "SEAM_N_OFFSETS", "SEAM_OM", "SEAM_OTPE",
    "SEAM_SD", "SEAM_SL_HEAD", "SEAM_SL_LH", "SEAM_SL_RH", "SIG_SEAM",
    "SeamPtrs", "SeamRuntime", "call_cfunc_seam", "heading_consumer_yaw", "int_to_voidptr",
    "pack_namedtuple_ptrs", "validate_array_ptr", "verify_module_constants",
]
