"""Decoupled compiled 200 Hz replay frame loop calling the 6 @cfunc C-ABI seams.

This module intentionally imports ZERO symbols from the six seamed subsystems
(``otpe``, ``seated_lying_drift``, ``auto_heading_recovery``,
``high_disturbance_filter``, ``online_mounting``, ``bg_reference_estimator``)
or ``arm_acquisition``. Editing any of those six modules leaves this module's
transitive AST hash unchanged so ``step_chunk_njit`` hits disk cache in 0.0 s.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit as _njit

from shark_py.io.slimebin_feeder import (
    COMPUTED_LEG_FALLBACK_IDX as _LEG_FB_IDX,
    DUMP_BONE_IDX as _DUMP_BONE_IDX,
    HR_FLAG_HMD_CONN as _HR_HMD_CONN,
    HR_FLAG_IMU_CONN_BASE as _HR_IMU_BASE,
    HR_FLAG_L_HAND_CONN as _HR_LH_CONN,
    HR_FLAG_PAUSE_TRACKING as _HR_PAUSE,
    HR_FLAG_R_HAND_CONN as _HR_RH_CONN,
    LIVE_FLAG_EDGE_GREEN_BASE as _LF_EGREEN_BASE,
    LIVE_FLAG_EDGE_SLIP_BASE as _LF_ESLIP_BASE,
    LIVE_FLAG_HMD_LOST as _LF_HMD_LOST,
    LIVE_FLAG_LEG_TWEAKS_STANDING as _LF_LT_STAND,
    LIVE_FLAG_ONLINE_MOUNTING as _LF_OM,
    LIVE_FLAG_POSE_GUARD_ACTIVE as _LF_PG,
    LIVE_FLAG_RECENTER_STABILIZING as _LF_REC_STAB,
    LIVE_FLAG_SEATED_POSTURE as _LF_SEATED,
    LIVE_FLAG_SHIFT_DETECTED as _LF_SHIFT,
    LIVE_FLAG_SPINE_ACTIVE as _LF_SPINE,
    LIVE_FLAG_STRAP_ALL_GREEN as _LF_ALL_GREEN,
    LIVE_FLAG_STRAP_LOCKED_GREEN as _LF_LOCK_GREEN,
    LIVE_FLAG_SVF_BAND_OK as _LF_SVF_OK,
    LIVE_FLAG_SWAP_ACTIVE as _LF_SWAP,
    LivePoseOutArrays,
    OUT_F64_HD_MIN_W as _OF_HD_MIN_W,
    OUT_F64_LAST_T_S as _OF_LAST_T,
    OUT_F64_MAX_MOUNT_DEG as _OF_MAX_MNT,
    OUT_F64_MAX_STRETCH_MM as _OF_MAX_STR,
    OUT_F64_MAX_YAW_DEG as _OF_MAX_YAW,
    OUT_F64_T0_MAX_ERR_DEG as _OF_T0_ERR,
    OUT_F64_T_ALL_GREEN_S as _OF_T_GREEN,
    OUT_I64_GLITCH_HOLD_EVENTS as _OI_GLITCH,
    OUT_I64_HD_ACTIVE_TICKS as _OI_HD_ACT,
    OUT_I64_HD_DAMPED_TICKS as _OI_HD_DMP,
    OUT_I64_HMD_LOST_EVENTS as _OI_HMD_LOST,
    OUT_I64_LAST_NS as _OI_LAST_NS,
    OUT_I64_NAN_COUNT as _OI_NAN,
    OUT_I64_N_REPLAYED as _OI_REPLAYED,
    OUT_I64_N_SLIP_EVENTS as _OI_SLIPS,
    OUT_I64_N_WRITTEN as _OI_WRITTEN,
    OUT_I64_SD_ACTIVE_TICKS as _OI_SD_ACT,
    OUT_I64_SD_MAX_ACTIVE_COUNT as _OI_SD_MAX,
    OUT_I64_STALL_HOLD_EVENTS as _OI_STALL,
    OUT_U8_ENABLED as _OU_EN,
    OUT_U8_EVER_SHIFT as _OU_SHIFT,
    OUT_U8_PREV_SLIP_BASE as _OU_SLIP_BASE,
    SB_I64_T0_NS as _SB_T0_NS,
    SlimebinArrays,
    extract_computed_leg_pos_row_njit as _extract_legs_row_njit,
    extract_dump_bones_row_njit as _extract_bones_row_njit,
    lookup_seg_psi_njit as _lookup_seg_psi_njit,
    mul_quat_wxyz3_s as _mul_q3_s,
    norm_wxyz_f32_s as _norm_q_f32_s,
    tick_ns_s as _tick_ns_s,
)
from shark_py.shark.analytical_smooth_spine import (
    SP_BUF_FLOOR_GAIN as _SP_F_GAIN,
    SP_U8_ENABLED as _SP_U_EN,
    SP_U8_IS_ACTIVE as _SP_U_ACT,
    SP_U8_PAUSED_AUTO_BONE as _SP_U_PAUSED,
    SpineState,
    spine_hold_inactive_njit as _spine_hold_inactive_njit,
    spine_update_njit as _spine_update_njit,
)
from shark_py.shark.front_end_signal_bus import (
    FEB_I_HMD_USABLE as _FEB_I_HMD_USABLE,
    FEB_I_STEP_SEQ as _FEB_I_SEQ,
    FrontEndBusState,
    front_end_bus_reset_continuity_njit as _feb_reset_cont_njit,
    front_end_bus_set_head_neck_njit as _feb_set_hn_njit,
    front_end_bus_step_direct_njit as _feb_step_direct_njit,
)
from shark_py.shark.posture_and_standing import (
    PS_F_Y_STAND as _PS_F_Y_STAND,
    PS_I_STEP_SEQ as _PS_I_SEQ,
    PS_U_HMD_OFF_HEAD as _PS_U_OFF_H,
    PS_U_UPRIGHT_AHR as _PS_U_UPRIGHT_AHR,
    PS_U_Y_STAND_VALID as _PS_U_Y_VALID,
    PostureState,
    posture_on_pause_or_recenter_njit as _ps_pause_rec_njit,
    posture_set_expected_eye_h_njit as _ps_set_eye_njit,
    posture_step_from_r_adj_bus_njit as _ps_step_from_radj_bus_njit,
)
from shark_py.shark.hmd_recenter_guard import (
    HRG_F64_LAST_DYAW_RAD as _HRG_F_DYAW,
    HRG_F64_TOTAL_SHIFT_DEG as _HRG_F_TOT,
    HRG_U8_IS_HMD_LOST as _HRG_U_LOST,
    HRG_U8_IS_STABILIZING as _HRG_U_STAB,
    HmdRecenterState,
    RETURN_DEBOUNCE_S as _HRG_RET_DEB,
    hrg_update_njit as _hrg_update_njit,
)
from shark_py.shark.ik_math import (
    hmd_yaw_rad as _hmd_yaw_rad_s,
    vertical_yaw_rad_from_mat3 as _vert_yaw_m3_s,
)
from shark_py.shark.live_swap_monitor import (
    LiveSwapState,
    SW_I64_LAST_SKEL_NS as _SW_I_LAST,
    SW_I64_MIN_DT_NS as _SW_I_MINDT,
    SW_U8_ACTIVE_ALERT as _SW_U_ACT,
    live_swap_ingest_njit as _sw_ingest_njit,
)
from shark_py.shark.seam_abi import (
    ABI_AHR_B_FRESH as _AHR_B_FRESH,
    ABI_AHR_B_PRES as _AHR_B_PRES,
    ABI_AHR_F_DT as _AHR_F_DT,
    ABI_AHR_FL_CONT as _AHR_FL_CONT,
    ABI_AHR_FL_DO5 as _AHR_FL_DO5,
    ABI_AHR_FL_IN_SD as _AHR_FL_IN_SD,
    ABI_AHR_FL_OPT_CHG as _AHR_FL_OPT_CHG,
    ABI_AHR_FL_RUN_SD as _AHR_FL_RUN_SD,
    ABI_AHR_I_L25 as _AHR_I_L25,
    ABI_AHR_I_RC as _AHR_I_RC,
    ABI_AHR_U_COUP_CAL as _AHR_U_COUP_CAL,
    ABI_AHR_U_COUP_PP as _AHR_U_COUP_PP,
    ABI_AHR_U_COUP_SG as _AHR_U_COUP_SG,
    ABI_AHR_U_COUP_SVF as _AHR_U_COUP_SVF,
    ABI_AHR_U_EN as _AHR_U_EN,
    ABI_AHR_U_OFF_H as _AHR_U_OFF_H,
    ABI_AHR_U_PCAL as _AHR_U_PCAL,
    ABI_AHR_U_PTRK as _AHR_U_PTRK,
    ABI_AHR_U_SD_EN as _AHR_U_SD_EN,
    ABI_AHR_U_SVF_OK as _AHR_U_SVF_OK,
    ABI_BG_PF_TPUB as _BG_PF_TPUB,
    ABI_BG_PF_TSOL as _BG_PF_TSOL,
    ABI_BG_PF_WEND as _BG_PF_WEND,
    ABI_BG_PI_ARM as _BG_PI_ARM,
    ABI_BG_PI_MEP as _BG_PI_MEP,
    ABI_BG_PI_RC as _BG_PI_RC,
    ABI_BG_PI_SEQ as _BG_PI_SEQ,
    ABI_BG_PU_VALID as _BG_PU_VALID,
    ABI_K9_B_DAMP as _K9_B_DAMP,
    ABI_K9_B_QACT as _K9_B_QACT,
    ABI_K9_F_IMU_DT as _K9_F_IMU_DT,
    ABI_K9_F_MINW as _K9_F_MINW,
    ABI_K9_F_PLIE as _K9_F_PLIE,
    ABI_K9_I_DMPC as _K9_I_DMPC,
    ABI_K9_N_DF as _K9_N_DF,
    ABI_K9_N_DM as _K9_N_DM,
    ABI_K9_SF_AT as _K9_SF_AT,
    ABI_K9_SF_EXT6 as _K9_SF_EXT6,
    ABI_K9_SF_HDISP as _K9_SF_HDISP,
    ABI_K9_SF_NR as _K9_SF_NR,
    ABI_K9_SF_OPT as _K9_SF_OPT,
    ABI_K9_SF_PRES as _K9_SF_PRES,
    ABI_K9_SF_SEND as _K9_SF_SEND,
    ABI_K9_U_ACT as _K9_U_ACT,
    ABI_K9_U_EN as _K9_U_EN,
    ABI_K9_U_PCAL as _K9_U_PCAL,
    ABI_OM_DT_MIN as _OM_DT_MIN,
    ABI_OM_GF_LAST as _OM_GF_LAST,
    ABI_OM_GI_HAS_ST as _OM_GI_HAS_ST,
    ABI_OM_SF_YAW_COMP as _OM_SF_YAW_COMP,
    ABI_OM_SI_OPT as _OM_SI_OPT,
    ABI_OM_U_EN as _OM_U_EN,
    ABI_OT_EB_GREEN as _OT_EB_GREEN,
    ABI_OT_EB_SLIP as _OT_EB_SLIP,
    ABI_OT_EB_VER as _OT_EB_VER,
    ABI_OT_EF_SNAP_MEIG as _OT_EF_SNAP_MEIG,
    ABI_OT_F_OMG as _OT_F_OMG,
    ABI_OT_I_COMV as _OT_I_COMV,
    ABI_OT_I_LOCKG as _OT_I_LOCKG,
    ABI_OT_I_SVFV as _OT_I_SVFV,
    ABI_OT_I_UMASK as _OT_I_UMASK,
    ABI_OT_U_CLEAN as _OT_U_CLEAN,
    ABI_OT_U_EN as _OT_U_EN,
    ABI_OT_U_LA as _OT_U_LA,
    ABI_OT_U_RA as _OT_U_RA,
    ABI_OT_U_W as _OT_U_W,
    ABI_SD_GI_OPT as _SD_GI_OPT,
    ABI_SD_SF_APP as _SD_SF_APP,
    ABI_SD_SF_EST as _SD_SF_EST,
    ABI_SD_U_EN as _SD_U_EN,
    ABI_SD_U_PUB_ACTIVE as _SD_U_PUB_ACTIVE,
    ABI_SD_U_PUB_COUNT as _SD_U_PUB_COUNT,
    AHR_OP_APPLY_DOWNSTREAM as _AHR_OP_APPLY_DOWN,
    AHR_OP_COMB_TGT_9 as _AHR_OP_COMB_TGT_9,
    AHR_OP_INGEST_POST as _AHR_OP_INGEST_POST,
    AHR_OP_INGEST_PRE as _AHR_OP_INGEST_PRE,
    AHR_OP_ON_RECENTER as _AHR_OP_ON_RECENTER,
    AHR_OP_STEP_BG_FUSION as _AHR_OP_STEP_BG_FUSION,
    AHR_PTR_DYN_YAW_FOR_HDG as _AHR_P_YAW_HDG,
    BG_OP_INGEST_WXYZ as _BG_OP_INGEST_WXYZ,
    BG_OP_ON_RECENTER as _BG_OP_ON_RECENTER,
    BG_OP_REQ_REANCHOR as _BG_OP_REQ_REANCHOR,
    BG_OP_SET_STAB_PAUSE as _BG_OP_SET_STAB_PAUSE,
    BG_OP_SIM_T as _BG_OP_SIM_T,
    K9_OP_CLEAR_DAMPED as _K9_OP_CLEAR_DAMPED,
    K9_OP_ON_RECENTER as _K9_OP_ON_RECENTER,
    K9_OP_STEP as _K9_OP_STEP,
    OM_OP_APPLY_BGREF as _OM_OP_APPLY_BGREF,
    OM_OP_APPLY_DOWNSTREAM as _OM_OP_APPLY_DOWN,
    OM_OP_COPY_SC7 as _OM_OP_COPY_SC7,
    OM_OP_PAUSE as _OM_OP_PAUSE,
    OM_OP_SYNC_AND_INGEST as _OM_OP_SYNC_INGEST,
    OTPE_OP_APPLY_BGREF as _OTPE_OP_APPLY_BGREF,
    OTPE_OP_RESET_YAW as _OTPE_OP_RESET_YAW,
    OTPE_OP_STEP_DIRECT as _OTPE_OP_STEP_DIRECT,
    OTPE_PTR_DYN_AGE9 as _OTPE_P_AGE9,
    OTPE_PTR_DYN_AWORLD as _OTPE_P_AWORLD,
    OTPE_PTR_DYN_MAXAGE9 as _OTPE_P_MAXAGE9,
    OTPE_PTR_DYN_RADJ as _OTPE_P_RADJ,
    SD_OP_STEP as _SD_OP_STEP,
    SEAM_AHR as _SEAM_AHR,
    SEAM_BG_INGEST as _SEAM_BG,
    SEAM_K9 as _SEAM_K9,
    SEAM_OM as _SEAM_OM,
    SEAM_OTPE as _SEAM_OTPE,
    SEAM_SD as _SEAM_SD,
    SeamPtrs,
    call_cfunc_seam as _call_seam,
    heading_consumer_yaw as _heading_consumer_yaw_s,
)
from shark_py.shark.session_shift_detector import (
    SH_SF_LAST_SAMPLE_S as _SH_SF_LAST,
    SH_SI_DISMISSED as _SH_SI_DISM,
    SH_SI_HAS_LAST_SAMPLE as _SH_SI_HASL,
    SH_SI_SHIFT_DETECTED as _SH_SI_DET,
    SH_U8_ENABLED as _SH_U_EN,
    SH_U8_PAUSED as _SH_U_PAUSED,
    ShiftDetectorState,
    shift_flush_njit as _sh_flush_njit,
    shift_ingest_njit as _sh_ingest_njit,
    shift_reset_recenter_njit as _sh_reset_recenter_njit,
)
from shark_py.shark.tracker_accel_polarity import (
    AP_I64_LAST_NS as _AP_I64_LAST_NS,
    AP_SI_TRUSTED as _AP_SI_TRUSTED,
    AP_U8_ENABLED as _AP_U8_ENABLED,
    MIN_DT_NS as _AP_MIN_DT_NS,
    AccelPolarityState,
    accel_polarity_full_reset_njit as _ap_full_reset_njit,
    accel_polarity_pause_njit as _ap_pause_njit,
    accel_polarity_set_head_neck_njit as _ap_set_hn_njit,
    accel_polarity_step_with_bus_njit as _ap_step_with_bus_njit,
)
from shark_py.slimevr.bone import sync_upper_chest_arms_njit as _sync_uch_arms_core_njit
from shark_py.slimevr.human_skeleton import (
    I_N_HEAD_BONES as _SK_I_NHEAD,
    I_PRE_ARM_MASK as _SK_I_PRE_ARM,
    SkeletonState,
    U_ASSEMBLED_L_CTRL as _SK_U_LCTRL,
    U_ASSEMBLED_R_CTRL as _SK_U_RCTRL,
    U_PAUSE_TRACKING as _SK_U_PAUSE,
    U_PRE_SPINE_SAVED as _SK_U_PRE_SP,
    skel_apply_constraints_njit as _skel_apply_constraints_njit,
    skel_recompute_post_ah_raw_njit as _skel_recompute_post_ah_raw_njit,
    skel_update_bones_njit as _skel_update_bones_njit,
    skel_update_computed_njit as _skel_update_computed_njit,
    skel_update_transforms_njit as _skel_update_transforms_njit,
)
from shark_py.slimevr.leg_tweaks import (
    LT_F64_STANDING_BLEND as _LT_F_BLEND,
    LT_F64_STEP_DT_OVERRIDE as _LT_F_DT_OVR,
    LT_U8_HMD_OFF_HEAD as _LT_U_OFF_H,
    LT_U8_STANDING_ACTIVE as _LT_U_STAND,
    LegTweaksState,
    leg_tweaks_step_njit as _lt_step_njit,
)
from shark_py.slimevr.math_quat import (
    RAD_TO_DEG,
    qrot_s as _qrot_s,
    qto_mat3_s as _qto_mat3_s,
    wrap_deg as _wrap_deg_s,
)
from shark_py.slimevr.stay_aligned import (
    StayAlignedState,
    stay_aligned_step_njit as _sa_step_njit,
)
from shark_py.slimevr.tracker import (
    F_ACC as _TF_ACC,
    F_EXT6 as _TF_EXT6,
    F_IMU as _TF_IMU,
    F_NEED_RST as _TF_NEED_RST,
    F_POL_OK as _TF_POL_OK,
    F_POS as _TF_POS,
    F_ROT as _TF_ROT,
    F_SEND as _TF_SEND,
    SLOT_HEAD as _SL_HEAD,
    SLOT_L_HAND as _SL_LH,
    SLOT_R_HAND as _SL_RH,
    TrackerSoA,
    apply_o24_vec3 as _apply_o24_vec3,
    tracker_hard_packet_age_ms_njit as _trk_hard_age_ms,
    tracker_soft_packet_age_ms_njit as _trk_soft_age_ms,
)

EVT_DONE: int = 0
EVT_RESET: int = 1
EVT_AH_TINYORI: int = 2
EVT_BGREF_TRIGGER: int = 3
EVT_BGREF_APPLY: int = 4
EVT_SWAP_EVAL: int = 5
EVT_RECENTER_SYNC: int = 7
EVT_POLARITY_CHANGED: int = 8
EVT_PAUSE_CHANGE: int = 9

PHASE_START: int = 0
PHASE_POST_RECENTER_SYNC: int = 1
PHASE_POST_POLARITY_CHANGED: int = 2
PHASE_POST_BGREF_TRIGGER: int = 3
PHASE_POST_BGREF_APPLY: int = 4
PHASE_POST_SWAP_EVAL: int = 5
PHASE_POST_AH_INFER: int = 6

CFG_I_IS_6T: int = 0
CFG_I_ENFORCE_C: int = 1
CFG_I_LT_EN: int = 2
CFG_I_BG_EN: int = 3
CFG_I_DUMP_LV2: int = 4
CFG_I_TRACE_EN: int = 5
CFG_I_REF_SEEDED: int = 6
CFG_I_ASYNC_SWAP: int = 7
CFG_I_RUN_SA: int = 8
CFG_I_SKEL_HAS_LH: int = 10
CFG_I_SKEL_HAS_RH: int = 11
CFG_I_SHARK_EN: int = 12
CFG_I_LEN: int = 16

CFG_F_BG_STRIDE_S: int = 0
CFG_F_TR_T0: int = 1
CFG_F_TR_T1: int = 2
CFG_F_TR_STEP: int = 3
CFG_F_YAW_D_BASE: int = 4
CFG_F_LEN: int = 24

RUN_I_RESUME_PHASE: int = 0
RUN_I_PREV_RC: int = 1
RUN_I_PREV_NS: int = 2
RUN_I_BG_HAS_PENDING: int = 3
RUN_I_BG_PUBLISH_AT_NS: int = 4
RUN_I_BG_IN_FLIGHT: int = 5
RUN_I_OUT_IDX: int = 6
RUN_I_TR_COUNT: int = 7
RUN_I_TR_EMITTED: int = 8
RUN_I_FEED_CALLS: int = 9
RUN_I_OTPE_CALLS: int = 10
RUN_I_AH_INGEST_CALLS: int = 11
RUN_I_SKEL_CALLS: int = 12
RUN_I_SPINE_CALLS: int = 13
RUN_I_COMP_LT_CALLS: int = 14
RUN_I_REC_COUNT: int = 15
RUN_I_SLIP_COUNT: int = 16
RUN_I_CUR_STAB: int = 17
RUN_I_CUR_F: int = 18
RUN_I_CUR_RC: int = 19
RUN_I_CUR_NOW_NS: int = 20
RUN_I_CUR_FLAGS: int = 21
RUN_I_AH_STATE_CODE: int = 22
RUN_I_AH_SVF_BAND_OK: int = 23
RUN_I_TICK_FRESH_MASK: int = 24
RUN_I_PREV_PAUSE: int = 25
RUN_I_POL_CHANGED_MASK: int = 26
RUN_I_REC_FRAME_BASE: int = 32
RUN_I_SLIP_EDGE_BASE: int = 96
RUN_I_LOG_CAP: int = 64
RUN_I_LEN: int = 256

RUN_F_NEXT_INFER_S: int = 0
RUN_F_NEXT_BG_S: int = 1
RUN_F_NEXT_SWAP_S: int = 2
RUN_F_TR_LAST_T: int = 3
RUN_F_CUR_T_S: int = 4
RUN_F_CUR_DT_S: int = 5
RUN_F_CUR_HMD_AGE: int = 6
RUN_F_CUR_SDT_S: int = 7
RUN_F_COS_PSI_BASE: int = 8
RUN_F_SIN_PSI_BASE: int = 17
RUN_F_AWORLD_BASE: int = 32
RUN_F_RADJ_BASE: int = 64
RUN_F_AGE9_BASE: int = 145
RUN_F_REC_DATA_BASE: int = 160
RUN_F_SLIP_T_BASE: int = 352
RUN_F_EFF_YAW9_BASE: int = 416
RUN_F_EFF_YAW7_BASE: int = 425
RUN_F_OM_YC7_BASE: int = 432
RUN_F_TICK_AGE12_BASE: int = 440
RUN_F_MAX_AGE9_BASE: int = 452
RUN_F_LEN: int = 512

TRACE_F64_COLS: int = 39
TRACE_I64_COLS: int = 24

_CHK_BONES_6T = np.array((0, 2, 3, 5, 6, 7, 11, 12, 15, 16), dtype=np.int32)
_CHK_BONES_9T = np.array((0, 2, 3, 5, 6, 7, 11, 12, 15, 16, 25, 26), dtype=np.int32)
_EDGE_PAR9 = np.array((0, 1, 0, 0, 3, 4, 2, 2, 0), dtype=np.int32)
_EDGE_CHI9 = np.array((1, 2, 3, 4, 5, 6, 7, 8, 2), dtype=np.int32)
_SWAP_HARD_AGE_MS = np.full(9, 50.0, dtype=np.float64)


@_njit(nogil=True, cache=True)
def _edge_active_s(otpe, e: int) -> bool:
    if e <= 1:
        return otpe.u8[_OT_U_W] != 0
    if e <= 5:
        return True
    if e == 6:
        return otpe.u8[_OT_U_LA] != 0
    if e == 7:
        return otpe.u8[_OT_U_RA] != 0
    if e == 8:
        return otpe.u8[_OT_U_W] == 0
    return False


@_njit(nogil=True, cache=True)
def _otpe_exp_eye_s(otpe) -> float:
    b = otpe.bones
    v = b[3] + b[4] + b[0] + b[2] + b[1] + b[7] + 0.02
    if v < 1.10:
        return 1.10
    if v > 2.20:
        return 2.20
    return v


@_njit(nogil=True, cache=True)
def _k9_is_damped_s(k9, slot: int) -> bool:
    return (k9.u8[_K9_U_EN] != 0) and (k9.u8[_K9_U_PCAL] == 0) and 0 <= slot < 9 and bool(k9.nb[_K9_B_DAMP, slot])


@_njit(nogil=True, cache=True)
def _k9_is_disturbed_s(k9, slot: int) -> bool:
    return (
        (k9.u8[_K9_U_EN] != 0)
        and (k9.u8[_K9_U_PCAL] == 0)
        and 0 <= slot < 9
        and (
            bool(k9.nb[_K9_B_DAMP, slot])
            or bool(k9.nb[_K9_B_QACT, slot])
            or k9.weights[slot] < 0.85
            or max(k9.ns[_K9_N_DF, slot], k9.ns[_K9_N_DM, slot]) > 1.0
        )
    )


@_njit(nogil=True, cache=True)
def _fill_tick_fresh_njit(trk: TrackerSoA, now_ns: int, tick_age12: np.ndarray) -> int:
    """Compute per-tick packet ages (ms) and freshness bitmask once for all downstream steps."""
    fm = 0
    for j in range(9):
        tk = trk.last_ns[j]
        age = float(now_ns - tk) * 1e-6 if (tk > 0 and now_ns > tk) else 0.0
        tick_age12[j] = age
        if ((trk.flags[j] & np.uint8(_TF_SEND)) != 0) and (tk <= 0 or age <= 50.0):
            fm |= 1 << j
    htk = trk.last_ns[_SL_HEAD]
    hage = float(now_ns - htk) * 1e-6 if (htk > 0 and now_ns > htk) else 0.0
    tick_age12[9] = hage
    hfl = trk.flags[_SL_HEAD]
    h_ok = ((hfl & np.uint8(_TF_SEND)) != 0) and ((hfl & np.uint8(_TF_POS)) != 0) and ((hfl & np.uint8(_TF_ROT)) != 0)
    if h_ok:
        fm |= 1 << 9
        if htk <= 0 or hage <= 50.0:
            fm |= 1 << 10
        if htk <= 0 or hage <= 100.0:
            fm |= 1 << 11
    ltk = trk.last_ns[_SL_LH]
    lage = float(now_ns - ltk) * 1e-6 if (ltk > 0 and now_ns > ltk) else 0.0
    tick_age12[10] = lage
    lfl = trk.flags[_SL_LH]
    if ((lfl & np.uint8(_TF_SEND)) != 0) and ((lfl & np.uint8(_TF_POS)) != 0) and (ltk <= 0 or lage <= 50.0):
        fm |= 1 << 12
    rtk = trk.last_ns[_SL_RH]
    rage = float(now_ns - rtk) * 1e-6 if (rtk > 0 and now_ns > rtk) else 0.0
    tick_age12[11] = rage
    rfl = trk.flags[_SL_RH]
    if ((rfl & np.uint8(_TF_SEND)) != 0) and ((rfl & np.uint8(_TF_POS)) != 0) and (rtk <= 0 or rage <= 50.0):
        fm |= 1 << 13
    return fm


@_njit(nogil=True, cache=True)
def _sync_uch_arms_njit(skel: SkeletonState) -> None:
    pm = skel.pos_slot_map
    pres_mask = 0
    for tp in range(13, 21):
        if pm[tp] >= 0:
            pres_mask |= 1 << tp
    _sync_uch_arms_core_njit(
        skel.bone_local_rot, skel.bone_rot_offset, pres_mask,
        skel.u8[_SK_U_LCTRL] != 0, skel.u8[_SK_U_RCTRL] != 0,
    )


@_njit(nogil=True, cache=True)
def _feed_frame_njit(
    trk: TrackerSoA, ap: AccelPolarityState, sb: SlimebinArrays, f: int, now_ns: int, flags: np.uint32, rc: int,
    is_6t: bool, cos_psi: np.ndarray, sin_psi: np.ndarray,
    a_world: np.ndarray, r_adj: np.ndarray, age9: np.ndarray,
) -> float:
    disc_tick = now_ns - 1_000_000_000
    if disc_tick < 1:
        disc_tick = 1
    hc = (flags & np.uint32(_HR_HMD_CONN)) != np.uint32(0)
    trk.status[_SL_HEAD] = np.uint8(1 if hc else 0)
    if hc:
        trk.flags[_SL_HEAD] = trk.flags[_SL_HEAD] | np.uint8(_TF_SEND)
    else:
        trk.flags[_SL_HEAD] = trk.flags[_SL_HEAD] & np.uint8(~_TF_SEND & 0xFF)
    trk.pos[_SL_HEAD, 0] = np.float64(sb.nat_pos[f, 0, 0])
    trk.pos[_SL_HEAD, 1] = np.float64(sb.nat_pos[f, 0, 1])
    trk.pos[_SL_HEAD, 2] = np.float64(sb.nat_pos[f, 0, 2])
    hw, hx, hy, hz = _norm_q_f32_s(sb.nat_rot[f, 0, 0], sb.nat_rot[f, 0, 1], sb.nat_rot[f, 0, 2], sb.nat_rot[f, 0, 3])
    trk.raw_rot[_SL_HEAD, 0] = hw; trk.raw_rot[_SL_HEAD, 1] = hx; trk.raw_rot[_SL_HEAD, 2] = hy; trk.raw_rot[_SL_HEAD, 3] = hz
    trk.rot[_SL_HEAD, 0] = hw; trk.rot[_SL_HEAD, 1] = hx; trk.rot[_SL_HEAD, 2] = hy; trk.rot[_SL_HEAD, 3] = hz
    trk.phys_rot[_SL_HEAD, 0] = hw; trk.phys_rot[_SL_HEAD, 1] = hx; trk.phys_rot[_SL_HEAD, 2] = hy; trk.phys_rot[_SL_HEAD, 3] = hz
    ha_raw = np.float64(sb.nat_age[f, 0])
    trk.last_ns[_SL_HEAD] = _tick_ns_s(hc, ha_raw, now_ns, disc_tick)
    hmd_age = (ha_raw if ha_raw >= 0.0 else 0.0) if hc else 1e9
    trk.age_ms[_SL_HEAD] = hmd_age

    if sb.has_hand_l[0] != 0:
        lc = (flags & np.uint32(_HR_LH_CONN)) != np.uint32(0)
        trk.status[_SL_LH] = np.uint8(1 if lc else 0)
        base_h = trk.flags[_SL_LH] | np.uint8(_TF_POS | _TF_ROT)
        trk.flags[_SL_LH] = (base_h | np.uint8(_TF_SEND)) if lc else (base_h & np.uint8(~_TF_SEND & 0xFF))
        trk.pos[_SL_LH, 0] = np.float64(sb.nat_pos[f, 1, 0])
        trk.pos[_SL_LH, 1] = np.float64(sb.nat_pos[f, 1, 1])
        trk.pos[_SL_LH, 2] = np.float64(sb.nat_pos[f, 1, 2])
        lw, lx, ly, lz = _norm_q_f32_s(sb.nat_rot[f, 1, 0], sb.nat_rot[f, 1, 1], sb.nat_rot[f, 1, 2], sb.nat_rot[f, 1, 3])
        trk.raw_rot[_SL_LH, 0] = lw; trk.raw_rot[_SL_LH, 1] = lx; trk.raw_rot[_SL_LH, 2] = ly; trk.raw_rot[_SL_LH, 3] = lz
        trk.rot[_SL_LH, 0] = lw; trk.rot[_SL_LH, 1] = lx; trk.rot[_SL_LH, 2] = ly; trk.rot[_SL_LH, 3] = lz
        trk.phys_rot[_SL_LH, 0] = lw; trk.phys_rot[_SL_LH, 1] = lx; trk.phys_rot[_SL_LH, 2] = ly; trk.phys_rot[_SL_LH, 3] = lz
        la_raw = np.float64(sb.nat_age[f, 1])
        trk.last_ns[_SL_LH] = _tick_ns_s(lc, la_raw, now_ns, disc_tick)
        trk.age_ms[_SL_LH] = (la_raw if la_raw >= 0.0 else 0.0) if lc else 1e9

    if sb.has_hand_r[0] != 0:
        rc_h = (flags & np.uint32(_HR_RH_CONN)) != np.uint32(0)
        trk.status[_SL_RH] = np.uint8(1 if rc_h else 0)
        base_h = trk.flags[_SL_RH] | np.uint8(_TF_POS | _TF_ROT)
        trk.flags[_SL_RH] = (base_h | np.uint8(_TF_SEND)) if rc_h else (base_h & np.uint8(~_TF_SEND & 0xFF))
        trk.pos[_SL_RH, 0] = np.float64(sb.nat_pos[f, 2, 0])
        trk.pos[_SL_RH, 1] = np.float64(sb.nat_pos[f, 2, 1])
        trk.pos[_SL_RH, 2] = np.float64(sb.nat_pos[f, 2, 2])
        rw, rx, ry, rz = _norm_q_f32_s(sb.nat_rot[f, 2, 0], sb.nat_rot[f, 2, 1], sb.nat_rot[f, 2, 2], sb.nat_rot[f, 2, 3])
        trk.raw_rot[_SL_RH, 0] = rw; trk.raw_rot[_SL_RH, 1] = rx; trk.raw_rot[_SL_RH, 2] = ry; trk.raw_rot[_SL_RH, 3] = rz
        trk.rot[_SL_RH, 0] = rw; trk.rot[_SL_RH, 1] = rx; trk.rot[_SL_RH, 2] = ry; trk.rot[_SL_RH, 3] = rz
        trk.phys_rot[_SL_RH, 0] = rw; trk.phys_rot[_SL_RH, 1] = rx; trk.phys_rot[_SL_RH, 2] = ry; trk.phys_rot[_SL_RH, 3] = rz
        ra_raw = np.float64(sb.nat_age[f, 2])
        trk.last_ns[_SL_RH] = _tick_ns_s(rc_h, ra_raw, now_ns, disc_tick)
        trk.age_ms[_SL_RH] = (ra_raw if ra_raw >= 0.0 else 0.0) if rc_h else 1e9

    rmo_now = (sb.use_rmo[0] != 0) and (rc == sb.rmo_rc[0])
    ap_en = ap.u8[_AP_U8_ENABLED] != 0
    hip_c = (flags & (np.uint32(1) << np.uint32(_HR_IMU_BASE))) != np.uint32(0)
    waist_c = (not is_6t) and ((flags & (np.uint32(1) << np.uint32(_HR_IMU_BASE + 1))) != np.uint32(0))
    for j in range(9):
        ic = (flags & (np.uint32(1) << np.uint32(_HR_IMU_BASE + j))) != np.uint32(0)
        ia_raw = np.float64(sb.imu_age[f, j])
        ax = np.float64(sb.imu_acc[f, j, 0])
        ay = np.float64(sb.imu_acc[f, j, 1])
        az = np.float64(sb.imu_acc[f, j, 2])
        rw, rx, ry, rz = _norm_q_f32_s(sb.imu_raw_q[f, j, 0], sb.imu_raw_q[f, j, 1], sb.imu_raw_q[f, j, 2], sb.imu_raw_q[f, j, 3])
        ap_slot = 0 if (j == 1 and waist_c and (not hip_c)) else j
        if ap_en:
            pol_op = int(ap.pol_op[ap_slot])
            pol_ok = ap.si[ap_slot, _AP_SI_TRUSTED] != 0
        else:
            pol_op = 0
            pol_ok = True
        trk.pol_op[j] = np.int8(pol_op)
        if pol_op == 0:
            cax, cay, caz = ax, ay, az
        else:
            sx, sy, sz = _qrot_s(rw, -rx, -ry, -rz, ax, ay, az)
            sx, sy, sz = _apply_o24_vec3(pol_op, sx, sy, sz)
            cax, cay, caz = _qrot_s(rw, rx, ry, rz, sx, sy, sz)
        cp = cos_psi[j]
        sp_v = sin_psi[j]
        awx = cp * cax + sp_v * caz
        awy = cay
        awz = -sp_v * cax + cp * caz
        a_world[j * 3] = awx
        a_world[j * 3 + 1] = awy
        a_world[j * 3 + 2] = awz
        if rmo_now:
            qw, qx, qy, qz = _mul_q3_s(
                sb.rmo_l_wxyz[j, 0], sb.rmo_l_wxyz[j, 1], sb.rmo_l_wxyz[j, 2], sb.rmo_l_wxyz[j, 3],
                rw, rx, ry, rz,
                sb.rmo_r_wxyz[j, 0], sb.rmo_r_wxyz[j, 1], sb.rmo_r_wxyz[j, 2], sb.rmo_r_wxyz[j, 3],
            )
        else:
            qw, qx, qy, qz = _norm_q_f32_s(sb.imu_adj_q[f, j, 0], sb.imu_adj_q[f, j, 1], sb.imu_adj_q[f, j, 2], sb.imu_adj_q[f, j, 3])
        tk_ns = _tick_ns_s(ic, ia_raw, now_ns, disc_tick)
        act = (not is_6t) or (j != 1 and j != 7 and j != 8)
        age_val = (ia_raw if ia_raw >= 0.0 else 0.0) if ic else 1e9
        age9[j] = age_val if act else 0.0
        trk.status[j] = np.uint8(1 if ic else 0)
        fl_j = (trk.flags[j] | np.uint8(_TF_SEND)) if ic else (trk.flags[j] & np.uint8(~_TF_SEND & 0xFF))
        trk.flags[j] = (fl_j | np.uint8(_TF_POL_OK)) if pol_ok else (fl_j & np.uint8(~_TF_POL_OK & 0xFF))
        trk.raw_rot[j, 0] = qw; trk.raw_rot[j, 1] = qx; trk.raw_rot[j, 2] = qy; trk.raw_rot[j, 3] = qz
        trk.rot[j, 0] = qw; trk.rot[j, 1] = qx; trk.rot[j, 2] = qy; trk.rot[j, 3] = qz
        trk.phys_rot[j, 0] = qw; trk.phys_rot[j, 1] = qx; trk.phys_rot[j, 2] = qy; trk.phys_rot[j, 3] = qz
        trk.acc[j, 0] = awx; trk.acc[j, 1] = awy; trk.acc[j, 2] = awz
        trk.last_ns[j] = tk_ns
        trk.age_ms[j] = age_val
        trk.raw_body_rot[j, 0] = rw; trk.raw_body_rot[j, 1] = rx; trk.raw_body_rot[j, 2] = ry; trk.raw_body_rot[j, 3] = rz
        trk.raw_body_acc[j, 0] = ax; trk.raw_body_acc[j, 1] = ay; trk.raw_body_acc[j, 2] = az
        trk.raw_body_last_ns[j] = tk_ns
        trk.raw_body_flags[j] = np.uint8((_TF_SEND if ic else 0) | _TF_ROT | _TF_ACC | _TF_IMU | (_TF_POL_OK if pol_ok else 0))
        _qto_mat3_s(qw, qx, qy, qz, r_adj, j * 9)

    if is_6t:
        a_world[3] = a_world[0]; a_world[4] = a_world[1]; a_world[5] = a_world[2]
        age9[1] = age9[0]
        for k in range(21, 27):
            a_world[k] = 0.0
        age9[7] = 0.0; age9[8] = 0.0
        for m in range(9):
            r_adj[9 + m] = r_adj[m]
        for base in (63, 72):
            for m in range(9):
                r_adj[base + m] = 1.0 if (m == 0 or m == 4 or m == 8) else 0.0
    else:
        hip_l = (trk.flags[0] & np.uint8(_TF_SEND)) != 0
        waist_l = (trk.flags[1] & np.uint8(_TF_SEND)) != 0
        if hip_l and (not waist_l):
            a_world[3] = a_world[0]; a_world[4] = a_world[1]; a_world[5] = a_world[2]
            age9[1] = age9[0]
            for m in range(9):
                r_adj[9 + m] = r_adj[m]
        elif waist_l and (not hip_l):
            a_world[0] = a_world[3]; a_world[1] = a_world[4]; a_world[2] = a_world[5]
            age9[0] = age9[1]
            for m in range(9):
                r_adj[m] = r_adj[9 + m]
    return hmd_age


@_njit(nogil=True, cache=True)
def _step_hrg_njit(
    hrg: HmdRecenterState, trk: TrackerSoA, out: LivePoseOutArrays, f: int, now_ns: int, t_s: float,
    is_6t: bool, tick_fm: int, run_i64: np.ndarray, run_f64: np.ndarray,
) -> int:
    hmd_ok = (tick_fm & (1 << 11)) != 0
    n_cur = 0
    s_ids2 = hrg.s_ids[2]
    s_q4_2 = hrg.s_q4[2]
    for j in range(9):
        if is_6t and (j == 1 or j == 7 or j == 8):
            continue
        if (tick_fm & (1 << j)) != 0:
            s_ids2[n_cur] = 101 + j
            s_q4_2[n_cur, 0] = trk.raw_body_rot[j, 0]
            s_q4_2[n_cur, 1] = trk.raw_body_rot[j, 1]
            s_q4_2[n_cur, 2] = trk.raw_body_rot[j, 2]
            s_q4_2[n_cur, 3] = trk.raw_body_rot[j, 3]
            n_cur += 1
    p_now = trk.pos[_SL_HEAD] if hmd_ok else hrg.zero3
    q_now = trk.rot[_SL_HEAD] if hmd_ok else hrg.tmp_q
    ctrl_mask = 0
    if ((trk.flags[_SL_LH] & np.uint8(_TF_SEND)) != 0) and trk.age_ms[_SL_LH] <= 50.0:
        hrg.ctrl_pos[0, 0] = trk.pos[_SL_LH, 0]
        hrg.ctrl_pos[0, 1] = trk.pos[_SL_LH, 1]
        hrg.ctrl_pos[0, 2] = trk.pos[_SL_LH, 2]
        hrg.ctrl_rot[0, 0] = trk.rot[_SL_LH, 0]
        hrg.ctrl_rot[0, 1] = trk.rot[_SL_LH, 1]
        hrg.ctrl_rot[0, 2] = trk.rot[_SL_LH, 2]
        hrg.ctrl_rot[0, 3] = trk.rot[_SL_LH, 3]
        ctrl_mask |= 1
    if ((trk.flags[_SL_RH] & np.uint8(_TF_SEND)) != 0) and trk.age_ms[_SL_RH] <= 50.0:
        hrg.ctrl_pos[1, 0] = trk.pos[_SL_RH, 0]
        hrg.ctrl_pos[1, 1] = trk.pos[_SL_RH, 1]
        hrg.ctrl_pos[1, 2] = trk.pos[_SL_RH, 2]
        hrg.ctrl_rot[1, 0] = trk.rot[_SL_RH, 0]
        hrg.ctrl_rot[1, 1] = trk.rot[_SL_RH, 1]
        hrg.ctrl_rot[1, 2] = trk.rot[_SL_RH, 2]
        hrg.ctrl_rot[1, 3] = trk.rot[_SL_RH, 3]
        ctrl_mask |= 2
    rec_ev = int(_hrg_update_njit(hrg, hmd_ok, p_now, q_now, False, hrg.zero3, s_ids2, s_q4_2, n_cur, now_ns, ctrl_mask))
    if rec_ev == 2:
        out.out_i64[_OI_HMD_LOST] += 1
    elif rec_ev == 3:
        out.out_i64[_OI_STALL] += 1
    elif rec_ev == 4:
        out.out_i64[_OI_GLITCH] += 1
    if rec_ev == 1:
        rc_i = int(run_i64[RUN_I_REC_COUNT])
        if rc_i < RUN_I_LOG_CAP:
            run_i64[RUN_I_REC_FRAME_BASE + rc_i] = f
            ro = RUN_F_REC_DATA_BASE + rc_i * 3
            run_f64[ro] = t_s
            run_f64[ro + 1] = hrg.f64[_HRG_F_DYAW] * RAD_TO_DEG
            run_f64[ro + 2] = hrg.f64[_HRG_F_TOT]
            run_i64[RUN_I_REC_COUNT] = rc_i + 1
    return rec_ev


_AHR_U_HAS_WAIST: int = 2  # AHR_U_HAS_WAIST index (local constant to keep seam_abi.py untouched)


@_njit(nogil=True, cache=True)
def _step_ahr_ingest_njit(
    ahr, otpe, trk: TrackerSoA, sd, ps: PostureState, pause_trk: bool,
    now_ns: int, f: int, is_6t: bool, skel_has_lh: bool, skel_has_rh: bool,
    tick_fm: int, run_i64: np.ndarray, seam_addrs: np.ndarray, seam_ptrs: SeamPtrs,
    use_ps: bool,
) -> None:
    if ahr.u8[_AHR_U_EN] == 0 or ahr.u8[_AHR_U_PTRK] != 0 or pause_trk:
        ahr.u8[10] = 0
        ahr.u8[11] = 0
        ahr.i64[13] = 0
        ahr.i64[15] = 0
        return
    hip_l = (trk.flags[0] & np.uint8(_TF_SEND)) != 0
    waist_l = (not is_6t) and ((trk.flags[1] & np.uint8(_TF_SEND)) != 0)
    hw = hip_l and waist_l
    ps_non_up = (ps.u8[_PS_U_UPRIGHT_AHR] == 0) if use_ps else False
    if (not hw) and (not is_6t) and waist_l and (trk.last_ns[0] > 0) and (ahr.u8[_AHR_U_COUP_PP] != 0) and ps_non_up:
        hw = True
    pel_src = 0 if (hip_l or hw) else (1 if waist_l else 0)
    hl = (not is_6t) and ((trk.flags[7] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[7] & np.uint8(_TF_NEED_RST)) == 0)
    hr = (not is_6t) and ((trk.flags[8] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[8] & np.uint8(_TF_NEED_RST)) == 0)
    head_valid = (tick_fm & (1 << 10)) != 0
    if head_valid:
        ahr.nat_pq[0, 0] = trk.pos[_SL_HEAD, 0]
        ahr.nat_pq[0, 1] = trk.pos[_SL_HEAD, 1]
        ahr.nat_pq[0, 2] = trk.pos[_SL_HEAD, 2]
        ahr.nat_pq[0, 3] = trk.rot[_SL_HEAD, 0]
        ahr.nat_pq[0, 4] = trk.rot[_SL_HEAD, 1]
        ahr.nat_pq[0, 5] = trk.rot[_SL_HEAD, 2]
        ahr.nat_pq[0, 6] = trk.rot[_SL_HEAD, 3]
    opt_mask = 0
    any_rst = False
    for s in range(9):
        if (s == 7 and not hl) or (s == 8 and not hr):
            ahr.b9[_AHR_B_PRES, s] = False
            continue
        src = pel_src if (s == 0 or (s == 1 and not hw)) else s
        sfl = trk.flags[src]
        if (sfl & np.uint8(_TF_EXT6)) != 0:
            opt_mask |= 1 << s
        elif s < 7 and (s != 1 or hw) and ((sfl & np.uint8(_TF_SEND)) != 0) and ((sfl & np.uint8(_TF_NEED_RST)) != 0):
            any_rst = True
        ahr.b9[_AHR_B_PRES, s] = True
        ahr.raw_q9[s, 0] = trk.raw_rot[src, 0]; ahr.raw_q9[s, 1] = trk.raw_rot[src, 1]
        ahr.raw_q9[s, 2] = trk.raw_rot[src, 2]; ahr.raw_q9[s, 3] = trk.raw_rot[src, 3]
        ahr.phys_q9[s, 0] = trk.phys_rot[src, 0]; ahr.phys_q9[s, 1] = trk.phys_rot[src, 1]
        ahr.phys_q9[s, 2] = trk.phys_rot[src, 2]; ahr.phys_q9[s, 3] = trk.phys_rot[src, 3]
        ahr.acc9[s, 0] = trk.acc[src, 0]; ahr.acc9[s, 1] = trk.acc[src, 1]; ahr.acc9[s, 2] = trk.acc[src, 2]
        ahr.b9[_AHR_B_FRESH, s] = (tick_fm & (1 << src)) != 0
    ia = seam_ptrs.iargs
    fa = seam_ptrs.fargs
    bm_pre = (
        (1 if pause_trk else 0)
        | 2
        | (4 if hw else 0)
        | (8 if hl else 0)
        | (16 if hr else 0)
        | (32 if (otpe.u8[_OT_U_CLEAN] != 0) else 0)
        | (64 if any_rst else 0)
        | 128
        | (256 if head_valid else 0)
    )
    ia[0] = _AHR_OP_INGEST_PRE
    ia[1] = bm_pre
    ia[2] = opt_mask
    ia[3] = now_ns
    fl = int(_call_seam(seam_addrs[_SEAM_AHR], seam_ptrs.ahr.ctypes.data, ia.ctypes.data, fa.ctypes.data))
    if (fl & _AHR_FL_OPT_CHG) != 0:
        sd.gi[_SD_GI_OPT] = opt_mask
    if (fl & _AHR_FL_CONT) == 0:
        return
    sd.u8[_SD_U_EN] = np.uint8(1 if (ahr.u8[_AHR_U_EN] != 0 and ahr.u8[_AHR_U_SD_EN] != 0) else 0)
    if (fl & _AHR_FL_RUN_SD) != 0:
        ia[0] = _SD_OP_STEP
        ia[1] = 1 if ((fl & _AHR_FL_IN_SD) != 0) else 0
        ia[2] = 1 if (ahr.u8[_AHR_U_HAS_WAIST] != 0) else 0
        ia[3] = 1 if hl else 0
        ia[4] = 1 if hr else 0
        ia[5] = opt_mask
        fa[0] = ahr.f64[_AHR_F_DT]
        _call_seam(seam_addrs[_SEAM_SD], seam_ptrs.sd.ctypes.data, ia.ctypes.data, fa.ctypes.data)
    lh_pok = False; lh_rok = False; rh_pok = False; rh_rok = False
    if (fl & _AHR_FL_DO5) != 0:
        if skel_has_lh and ((tick_fm & (1 << 12)) != 0):
            lh_pok = True
            ahr.nat_pq[1, 0] = trk.pos[_SL_LH, 0]; ahr.nat_pq[1, 1] = trk.pos[_SL_LH, 1]; ahr.nat_pq[1, 2] = trk.pos[_SL_LH, 2]
            if (trk.flags[_SL_LH] & np.uint8(_TF_ROT)) != 0:
                lh_rok = True
                ahr.nat_pq[1, 3] = trk.rot[_SL_LH, 0]; ahr.nat_pq[1, 4] = trk.rot[_SL_LH, 1]
                ahr.nat_pq[1, 5] = trk.rot[_SL_LH, 2]; ahr.nat_pq[1, 6] = trk.rot[_SL_LH, 3]
        if skel_has_rh and ((tick_fm & (1 << 13)) != 0):
            rh_pok = True
            ahr.nat_pq[2, 0] = trk.pos[_SL_RH, 0]; ahr.nat_pq[2, 1] = trk.pos[_SL_RH, 1]; ahr.nat_pq[2, 2] = trk.pos[_SL_RH, 2]
            if (trk.flags[_SL_RH] & np.uint8(_TF_ROT)) != 0:
                rh_rok = True
                ahr.nat_pq[2, 3] = trk.rot[_SL_RH, 0]; ahr.nat_pq[2, 4] = trk.rot[_SL_RH, 1]
                ahr.nat_pq[2, 5] = trk.rot[_SL_RH, 2]; ahr.nat_pq[2, 6] = trk.rot[_SL_RH, 3]
    svf_v = otpe.i64[_OT_I_SVFV] != 0
    l25 = ahr.i64[_AHR_I_L25]
    do25 = svf_v and (l25 == 0 or (now_ns - l25) >= 39_000_000)
    untr = 0
    if do25:
        for s in range(9):
            if (s == 7 and not hl) or (s == 8 and not hr):
                continue
            src = pel_src if (s == 0 or (s == 1 and not hw)) else s
            if (trk.flags[src] & np.uint8(_TF_POL_OK)) == 0:
                untr |= 1 << s
    bm_post = (
        (1 if hw else 0)
        | (2 if hl else 0)
        | (4 if hr else 0)
        | (8 if lh_pok else 0)
        | (16 if lh_rok else 0)
        | (32 if rh_pok else 0)
        | (64 if rh_rok else 0)
        | (128 if svf_v else 0)
        | (256 if (otpe.i64[_OT_I_COMV] != 0) else 0)
        | (512 if use_ps else 0)
    )
    ia[0] = _AHR_OP_INGEST_POST
    ia[1] = fl
    ia[2] = bm_post
    ia[3] = int(otpe.i64[_OT_I_UMASK])
    ia[4] = untr
    ia[5] = now_ns
    ia[6] = f
    fa[0] = otpe.f64[_OT_F_OMG]
    fa[1] = _otpe_exp_eye_s(otpe)
    entered = int(_call_seam(seam_addrs[_SEAM_AHR], seam_ptrs.ahr.ctypes.data, ia.ctypes.data, fa.ctypes.data))
    if entered != 0:
        run_i64[RUN_I_AH_STATE_CODE] = ia[7]
        run_i64[RUN_I_AH_SVF_BAND_OK] = int(ahr.u8[_AHR_U_SVF_OK])


@_njit(nogil=True, cache=True)
def _step_om_ingest_njit(
    om, trk: TrackerSoA, otpe, k9, pause_trk: bool,
    ahr_flags: np.ndarray, now_ns: int, is_6t: bool,
    tick_age12: np.ndarray, tick_fm: int,
    seam_addrs: np.ndarray, seam_ptrs: SeamPtrs,
    use_ps: bool, ps_off_h: bool,
) -> None:
    if om.u8[_OM_U_EN] == 0:
        return
    ia = seam_ptrs.iargs
    fa = seam_ptrs.fargs
    if pause_trk:
        ia[0] = _OM_OP_PAUSE
        _call_seam(seam_addrs[_SEAM_OM], seam_ptrs.om.ctypes.data, ia.ctypes.data, fa.ctypes.data)
        return
    if (trk.flags[_SL_HEAD] & np.uint8(_TF_SEND)) == 0:
        return
    hip_l = (trk.flags[0] & np.uint8(_TF_SEND)) != 0
    waist_l = (not is_6t) and ((trk.flags[1] & np.uint8(_TF_SEND)) != 0)
    if (not hip_l) and (not waist_l):
        return
    hw = hip_l and waist_l
    pel_src = 0 if hip_l else 1
    for s in (2, 3, 4, 5, 6):
        if (trk.flags[s] & np.uint8(_TF_SEND)) == 0:
            return
    now_s = float(now_ns) * 1e-9
    if (not math.isfinite(now_s)) or (om.gi[_OM_GI_HAS_ST] != 0 and -0.5 <= (now_s - om.gf[_OM_GF_LAST]) < _OM_DT_MIN):
        return
    hv = (tick_fm & (1 << 10)) != 0
    om.s_hp[0] = trk.pos[_SL_HEAD, 0]; om.s_hp[1] = trk.pos[_SL_HEAD, 1]; om.s_hp[2] = trk.pos[_SL_HEAD, 2]
    om.s_hr[0] = trk.rot[_SL_HEAD, 1]; om.s_hr[1] = trk.rot[_SL_HEAD, 2]; om.s_hr[2] = trk.rot[_SL_HEAD, 3]; om.s_hr[3] = trk.rot[_SL_HEAD, 0]
    for s in range(7):
        if s == 1 and not hw:
            om.s_opt[1] = 0; om.s_acc_t[1] = 1; om.s_max_age[1] = 50.0
            om.s_bv[1] = False; om.s_bag[1] = 1e9
            om.s_br[4] = 0.0; om.s_br[5] = 0.0; om.s_br[6] = 0.0; om.s_br[7] = 1.0
            om.s_ba[3] = 0.0; om.s_ba[4] = 0.0; om.s_ba[5] = 0.0
            continue
        src = pel_src if s == 0 else s
        sfl = trk.flags[src]
        opt = (sfl & np.uint8(_TF_EXT6)) != 0
        acc_t = (not opt) and ((sfl & np.uint8(_TF_ACC)) != 0) and ((sfl & np.uint8(_TF_POL_OK)) != 0)
        om.s_opt[s] = np.int8(1 if opt else 0)
        om.s_acc_t[s] = np.int8(1 if acc_t else 0)
        om.s_max_age[s] = 50.0
        om.s_bag[s] = tick_age12[src]
        om.s_bv[s] = ((sfl & np.uint8(_TF_ROT)) != 0) and ((tick_fm & (1 << src)) != 0)
        om.s_br[s * 4] = trk.phys_rot[src, 1]; om.s_br[s * 4 + 1] = trk.phys_rot[src, 2]
        om.s_br[s * 4 + 2] = trk.phys_rot[src, 3]; om.s_br[s * 4 + 3] = trk.phys_rot[src, 0]
        if acc_t:
            om.s_ba[s * 3] = trk.acc[src, 0]; om.s_ba[s * 3 + 1] = trk.acc[src, 1]; om.s_ba[s * 3 + 2] = trk.acc[src, 2]
        else:
            om.s_ba[s * 3] = 0.0; om.s_ba[s * 3 + 1] = 0.0; om.s_ba[s * 3 + 2] = 0.0
    eh = _otpe_exp_eye_s(otpe)
    ah_on = (ahr_flags[_AHR_U_EN] != 0) and (ahr_flags[_AHR_U_PCAL] == 0)
    k9_on = (k9.u8[_K9_U_EN] != 0) and (k9.u8[_K9_U_PCAL] == 0)
    otpe_on = otpe.u8[_OT_U_EN] != 0
    for k in range(9):
        om.k9_dist[k] = _k9_is_disturbed_s(k9, k) if k9_on else False
        om.str_ed[k] = (k == 8 or _edge_active_s(otpe, k)) if otpe_on else False
    c_cal = False
    c_svf = False
    c_pp = False
    c_sg = False
    c_oh = ps_off_h if use_ps else ((ahr_flags[_AHR_U_OFF_H] != 0) if ah_on else False)
    if ah_on:
        c_cal = ahr_flags[_AHR_U_COUP_CAL] != 0
        c_svf = ahr_flags[_AHR_U_COUP_SVF] != 0
        c_pp = ahr_flags[_AHR_U_COUP_PP] != 0
        c_sg = ahr_flags[_AHR_U_COUP_SG] != 0
    k9_plie = k9.f64[_K9_F_PLIE] if k9_on else 0.0
    bm = (
        (1 if ah_on else 0)
        | (2 if c_cal else 0)
        | (4 if c_svf else 0)
        | (8 if c_pp else 0)
        | (16 if c_sg else 0)
        | (32 if c_oh else 0)
        | (64 if k9_on else 0)
        | (128 if otpe_on else 0)
        | (256 if hv else 0)
        | (512 if (not hw) else 0)
        | (1024 if use_ps else 0)
    )
    ia[0] = _OM_OP_SYNC_INGEST
    ia[1] = bm
    fa[0] = eh
    fa[1] = k9_plie
    fa[2] = now_s
    _call_seam(seam_addrs[_SEAM_OM], seam_ptrs.om.ctypes.data, ia.ctypes.data, fa.ctypes.data)


@_njit(nogil=True, cache=True)
def _step_bg_ingest_njit(
    trk: TrackerSoA, bg, pause_trk: bool, otpe_clean: bool, sb: SlimebinArrays,
    now_ns: int, is_6t: bool, tick_fm: int, seam_addrs: np.ndarray, seam_ptrs: SeamPtrs,
) -> None:
    hip_l = (trk.flags[0] & np.uint8(_TF_SEND)) != 0
    waist_l = (not is_6t) and ((trk.flags[1] & np.uint8(_TF_SEND)) != 0)
    hw = hip_l and waist_l
    pel_src = 0 if hip_l else (1 if waist_l else 0)
    hl = (not is_6t) and ((trk.flags[7] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[7] & np.uint8(_TF_NEED_RST)) == 0)
    hr = (not is_6t) and ((trk.flags[8] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[8] & np.uint8(_TF_NEED_RST)) == 0)
    fresh9 = bg.input_fresh
    pq9 = bg.input_quats
    aw9 = bg.input_acc
    opt_m = 0
    for s in range(9):
        if s == 0 or (s == 1 and not hw):
            src = pel_src
        elif (s == 7 and not hl) or (s == 8 and not hr):
            src = 2
        else:
            src = s
        sfl = trk.flags[src]
        if (s != 7 or hl) and (s != 8 or hr) and ((sfl & np.uint8(_TF_EXT6)) != 0):
            opt_m |= 1 << s
        pq9[s, 0] = trk.phys_rot[src, 0]; pq9[s, 1] = trk.phys_rot[src, 1]
        pq9[s, 2] = trk.phys_rot[src, 2]; pq9[s, 3] = trk.phys_rot[src, 3]
        aw9[s, 0] = trk.acc[src, 0]; aw9[s, 1] = trk.acc[src, 1]; aw9[s, 2] = trk.acc[src, 2]
        fresh9[s] = np.uint8(
            1 if (((sfl & np.uint8(_TF_ROT)) != 0) and ((sfl & np.uint8(_TF_POL_OK)) != 0) and ((tick_fm & (1 << src)) != 0)) else 0
        )
    nat_ok = (tick_fm & (1 << 10)) != 0
    lh_ok = (sb.has_hand_l[0] != 0) and ((tick_fm & (1 << 12)) != 0)
    rh_ok = (sb.has_hand_r[0] != 0) and ((tick_fm & (1 << 13)) != 0)
    ia = seam_ptrs.iargs
    fa = seam_ptrs.fargs
    bm = (
        (1 if nat_ok else 0)
        | (2 if lh_ok else 0)
        | (4 if rh_ok else 0)
        | (8 if (not hw) else 0)
        | (16 if hl else 0)
        | (32 if hr else 0)
        | (64 if pause_trk else 0)
        | (128 if otpe_clean else 0)
    )
    ia[0] = _BG_OP_INGEST_WXYZ
    ia[1] = now_ns
    ia[2] = opt_m
    ia[3] = bm
    _call_seam(seam_addrs[_SEAM_BG], seam_ptrs.bg.ctypes.data, ia.ctypes.data, fa.ctypes.data)


@_njit(nogil=True, cache=True)
def _step_shift_njit(
    sh: ShiftDetectorState, trk: TrackerSoA, pause_trk: bool, g_blk: bool, now_ns: int,
    is_6t: bool, tick_age12: np.ndarray, tick_fm: int,
) -> None:
    if sh.u8[_SH_U_EN] == 0 or sh.si[_SH_SI_DET] != 0 or sh.si[_SH_SI_DISM] != 0:
        return
    h_ok = (tick_fm & (1 << 9)) != 0
    if sh.u8[_SH_U_PAUSED] != 0 or pause_trk or g_blk or (not h_ok):
        _sh_flush_njit(sh)
        return
    h_age = tick_age12[9]
    if h_age > 100.0:
        _sh_flush_njit(sh)
        return
    now_s = float(now_ns) * 1e-9
    if sh.si[_SH_SI_HASL] != 0 and (-0.5 <= (now_s - sh.sf[_SH_SF_LAST]) < 0.019):
        return
    sh.hp[0] = trk.pos[_SL_HEAD, 0]; sh.hp[1] = trk.pos[_SL_HEAD, 1]; sh.hp[2] = trk.pos[_SL_HEAD, 2]
    sh.hr[0] = trk.rot[_SL_HEAD, 0]; sh.hr[1] = trk.rot[_SL_HEAD, 1]; sh.hr[2] = trk.rot[_SL_HEAD, 2]; sh.hr[3] = trk.rot[_SL_HEAD, 3]
    hw = (not is_6t) and ((trk.flags[0] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[1] & np.uint8(_TF_SEND)) != 0)
    for k in range(7):
        if k == 1 and not hw:
            sh.bv[1] = np.uint8(0); sh.ba[1] = 1e9
            continue
        sfl = trk.flags[k]
        if ((sfl & np.uint8(_TF_SEND)) == 0) or ((sfl & np.uint8(_TF_ROT)) == 0) or ((sfl & np.uint8(_TF_POL_OK)) == 0) or ((sfl & np.uint8(_TF_NEED_RST)) != 0) or ((sfl & np.uint8(_TF_EXT6)) != 0):
            sh.bv[k] = np.uint8(0); sh.ba[k] = 1e9
            continue
        age = tick_age12[k]
        if age > 100.0:
            sh.bv[k] = np.uint8(0); sh.ba[k] = 1e9
            continue
        sh.br[k, 0] = trk.phys_rot[k, 0]; sh.br[k, 1] = trk.phys_rot[k, 1]
        sh.br[k, 2] = trk.phys_rot[k, 2]; sh.br[k, 3] = trk.phys_rot[k, 3]
        sh.bv[k] = np.uint8(1); sh.ba[k] = age
    _sh_ingest_njit(sh, now_ns, sh.hp, sh.hr, True, h_age, sh.br, sh.bv, sh.ba, hw, False, False)


@_njit(nogil=True, cache=True)
def _swap_packet_quat_njit(raw: np.ndarray, out: np.ndarray) -> None:
    """The replay tracker packet rounds the normalization multiplier and product to Float."""
    w, x, y, z = np.float64(raw[0]), np.float64(raw[1]), np.float64(raw[2]), np.float64(raw[3])
    norm2 = x * x + y * y + z * z + w * w
    if norm2 <= 1e-12 or not math.isfinite(norm2):
        out[0], out[1], out[2], out[3] = 1.0, 0.0, 0.0, 0.0
        return
    inv = np.float32(1.0 / math.sqrt(norm2))
    for j in range(4):
        out[j] = raw[j] * inv


@_njit(nogil=True, cache=True)
def _step_swap_ingest_njit(
    sw: LiveSwapState, trk: TrackerSoA, sb: SlimebinArrays, frame: int, now_ns: int, is_6t: bool,
    async_swap: bool, tick_fm: int,
) -> None:
    last_sk = sw.i64[_SW_I_LAST]
    if last_sk != 0 and (now_ns - last_sk) < sw.i64[_SW_I_MINDT]:
        return
    if (tick_fm & (1 << 11)) == 0:
        return
    htk = trk.last_ns[_SL_HEAD]
    iv = sw.input_valid
    ip = sw.input_pol_ok
    _swap_packet_quat_njit(sb.nat_rot[frame, 0], sw.input_hmd_quat)
    quats = sw.sq.reshape((9, 4))
    accel = sw.sa.reshape((9, 3))
    mount_override = sb.use_rmo[0] != 0 and sb.rc[frame] == sb.rmo_rc[0]
    for k in range(9):
        iv[k] = 0
        ip[k] = 0
        if is_6t and (k == 1 or k == 7 or k == 8):
            continue
        sfl = trk.flags[k]
        if ((sfl & np.uint8(_TF_SEND)) != 0) and ((sfl & np.uint8(_TF_EXT6)) == 0) and ((sfl & np.uint8(_TF_IMU)) != 0) and ((sfl & np.uint8(_TF_ROT)) != 0) and ((sfl & np.uint8(_TF_ACC)) != 0):
            iv[k] = np.uint8(1)
            if (sfl & np.uint8(_TF_POL_OK)) != 0:
                ip[k] = np.uint8(1)
            if mount_override:
                for j in range(4):
                    quats[k, j] = np.float32(trk.raw_rot[k, j])
            else:
                _swap_packet_quat_njit(sb.imu_adj_q[frame, k], quats[k])
            for j in range(3):
                accel[k, j] = np.float32(trk.acc[k, j])
    hl = (sb.has_hand_l[0] != 0) and ((tick_fm & (1 << 12)) != 0)
    hr = (sb.has_hand_r[0] != 0) and ((tick_fm & (1 << 13)) != 0)
    _sw_ingest_njit(
        sw, now_ns, True, htk, trk.pos[_SL_HEAD], sw.input_hmd_quat,
        iv, ip, trk.last_ns, _SWAP_HARD_AGE_MS, quats, accel,
        hl, trk.pos[_SL_LH], hr, trk.pos[_SL_RH],
        not async_swap,
    )


@_njit(nogil=True, cache=True)
def _apply_heading_mount_njit(
    skel: SkeletonState, trk: TrackerSoA, seam_addrs: np.ndarray, seam_ptrs: SeamPtrs,
) -> tuple:
    pm = skel.pos_slot_map
    hi_sl = pm[6]; wa_sl = pm[5]
    hw = (hi_sl >= 0 and (trk.flags[hi_sl] & np.uint8(_TF_SEND)) != 0) and (wa_sl >= 0 and (trk.flags[wa_sl] & np.uint8(_TF_SEND)) != 0)
    ext_k = skel.toggles[2] != 0
    l_ctrl = skel.u8[_SK_U_LCTRL] != 0
    r_ctrl = skel.u8[_SK_U_RCTRL] != 0
    lua_s = pm[15]; rua_s = pm[16]
    lua_nr = ((trk.flags[lua_s] & np.uint8(_TF_NEED_RST)) != 0) if lua_s >= 0 else False
    rua_nr = ((trk.flags[rua_s] & np.uint8(_TF_NEED_RST)) != 0) if rua_s >= 0 else False
    bm_ah = (
        (0)
        | ((1 << 1) if hw else 0)
        | ((1 << 2) if pm[3] >= 0 else 0)
        | ((1 << 3) if pm[4] >= 0 else 0)
        | ((1 << 4) if pm[5] >= 0 else 0)
        | ((1 << 5) if pm[6] >= 0 else 0)
        | ((1 << 6) if pm[7] >= 0 else 0)
        | ((1 << 7) if pm[8] >= 0 else 0)
        | ((1 << 8) if pm[9] >= 0 else 0)
        | ((1 << 9) if pm[10] >= 0 else 0)
        | ((1 << 10) if pm[11] >= 0 else 0)
        | ((1 << 11) if pm[12] >= 0 else 0)
        | ((1 << 12) if ext_k else 0)
        | ((1 << 13) if lua_s >= 0 else 0)
        | ((1 << 14) if lua_nr else 0)
        | ((1 << 15) if l_ctrl else 0)
        | ((1 << 16) if pm[13] >= 0 else 0)
        | ((1 << 17) if pm[17] >= 0 else 0)
        | ((1 << 18) if rua_s >= 0 else 0)
        | ((1 << 19) if rua_nr else 0)
        | ((1 << 20) if r_ctrl else 0)
        | ((1 << 21) if pm[14] >= 0 else 0)
        | ((1 << 22) if pm[18] >= 0 else 0)
    )
    ia = seam_ptrs.iargs
    fa = seam_ptrs.fargs
    ia[0] = _AHR_OP_APPLY_DOWN
    ia[1] = bm_ah
    rc_ah = int(_call_seam(seam_addrs[_SEAM_AHR], seam_ptrs.ahr.ctypes.data, ia.ctypes.data, fa.ctypes.data))
    if rc_ah == 2:
        _sync_uch_arms_njit(skel)
    ah_ok = rc_ah > 0
    pres_m = 0
    opt_m = 0
    for tp in range(3, 21):
        sl = pm[tp]
        if sl >= 0:
            bit = 1 << tp
            pres_m |= bit
            if tp <= 10 and ((trk.flags[sl] & np.uint8(_TF_EXT6)) != 0):
                opt_m |= bit
    bm_om = (2 if ext_k else 0) | (4 if l_ctrl else 0) | (8 if r_ctrl else 0) | (16 if hw else 0) | 32
    ia[0] = _OM_OP_APPLY_DOWN
    ia[1] = bm_om
    ia[2] = pres_m
    ia[3] = opt_m
    om_ok = _call_seam(seam_addrs[_SEAM_OM], seam_ptrs.om.ctypes.data, ia.ctypes.data, fa.ctypes.data) != 0
    return ah_ok, om_ok, pres_m, ext_k, l_ctrl, r_ctrl


@_njit(nogil=True, cache=True)
def _step_k9_pose_njit(
    skel: SkeletonState, trk: TrackerSoA, k9, now_ns: int, stab: bool,
    pres_m: int, ext_k: bool, l_ctrl: bool, r_ctrl: bool, eff_live: bool, eff_yaw9: np.ndarray,
    edge8_green: bool, tick_fm: int, seam_addrs: np.ndarray, seam_ptrs: SeamPtrs,
) -> bool:
    pm = skel.pos_slot_map
    ia = seam_ptrs.iargs
    fa = seam_ptrs.fargs
    if not stab:
        ia[0] = _OM_OP_COPY_SC7
        ia[1] = 0
        om_m = int(_call_seam(seam_addrs[_SEAM_OM], seam_ptrs.om.ctypes.data, ia.ctypes.data, fa.ctypes.data))
        h_ok = (tick_fm & (1 << 9)) != 0
        h_fr = (tick_fm & (1 << 10)) != 0
        for s in range(9):
            sl = -1
            if s == 0:
                hi_s = pm[6]; wa_s = pm[5]
                hi_lv = hi_s if (hi_s >= 0 and (trk.flags[hi_s] & np.uint8(_TF_SEND)) != 0) else -1
                wa_lv = wa_s if (wa_s >= 0 and (trk.flags[wa_s] & np.uint8(_TF_SEND)) != 0) else -1
                sl = hi_lv if hi_lv >= 0 else (wa_lv if wa_lv >= 0 else (hi_s if hi_s >= 0 else wa_s))
            elif s == 1:
                hi_s = pm[6]; wa_s = pm[5]
                hi_lv = hi_s if (hi_s >= 0 and (trk.flags[hi_s] & np.uint8(_TF_SEND)) != 0) else -1
                wa_lv = wa_s if (wa_s >= 0 and (trk.flags[wa_s] & np.uint8(_TF_SEND)) != 0) else -1
                sl = wa_lv if (hi_lv >= 0 and wa_lv >= 0) else -1
            elif s == 2:
                sl = pm[4] if pm[4] >= 0 else pm[3]
            elif s == 3:
                sl = pm[7]
            elif s == 4:
                sl = pm[8]
            elif s == 5:
                sl = pm[9]
            elif s == 6:
                sl = pm[10]
            elif s == 7:
                sl = pm[15]
            else:
                sl = pm[16]
            if sl < 0:
                k9.in_flags[_K9_SF_PRES, s] = False
                k9.in_flags[_K9_SF_SEND, s] = False
                k9.in_flags[_K9_SF_OPT, s] = False
                k9.in_flags[_K9_SF_EXT6, s] = False
                k9.in_flags[_K9_SF_NR, s] = False
                k9.in_flags[_K9_SF_AT, s] = False
                k9.in_flags[_K9_SF_HDISP, s] = False
            else:
                sfl = trk.flags[sl]
                ext6 = (sfl & np.uint8(_TF_EXT6)) != 0
                k9.in_flags[_K9_SF_PRES, s] = True
                k9.in_flags[_K9_SF_SEND, s] = (sfl & np.uint8(_TF_SEND)) != 0
                k9.in_flags[_K9_SF_OPT, s] = ext6
                k9.in_flags[_K9_SF_EXT6, s] = ext6
                k9.in_flags[_K9_SF_NR, s] = (sfl & np.uint8(_TF_NEED_RST)) != 0
                k9.in_flags[_K9_SF_AT, s] = (sfl & np.uint8(_TF_POL_OK)) != 0
                k9.in_flags[_K9_SF_HDISP, s] = True
                k9.in_last_ns[s] = trk.last_ns[sl]
                k9.in_f9[0, s] = _trk_soft_age_ms(trk, sl)
                k9.in_f9[1, s] = _trk_hard_age_ms(trk, sl)
                k9.in_q[0, s, 0] = trk.phys_rot[sl, 0]; k9.in_q[0, s, 1] = trk.phys_rot[sl, 1]
                k9.in_q[0, s, 2] = trk.phys_rot[sl, 2]; k9.in_q[0, s, 3] = trk.phys_rot[sl, 3]
                k9.in_q[1, s, 0] = trk.rot[sl, 0]; k9.in_q[1, s, 1] = trk.rot[sl, 1]
                k9.in_q[1, s, 2] = trk.rot[sl, 2]; k9.in_q[1, s, 3] = trk.rot[sl, 3]
                k9.in_acc[s * 3] = trk.acc[sl, 0]; k9.in_acc[s * 3 + 1] = trk.acc[sl, 1]; k9.in_acc[s * 3 + 2] = trk.acc[sl, 2]
        imu_max_nom_dt = 0.0
        for s in range(7):
            if s == 1 and (not k9.in_flags[_K9_SF_PRES, 1]):
                continue
            if k9.in_flags[_K9_SF_SEND, s] and (not k9.in_flags[_K9_SF_OPT, s]):
                if s == 0:
                    hi_s = pm[6]; wa_s = pm[5]
                    hi_lv = hi_s if (hi_s >= 0 and (trk.flags[hi_s] & np.uint8(_TF_SEND)) != 0) else -1
                    wa_lv = wa_s if (wa_s >= 0 and (trk.flags[wa_s] & np.uint8(_TF_SEND)) != 0) else -1
                    sl_t = hi_lv if hi_lv >= 0 else (wa_lv if wa_lv >= 0 else (hi_s if hi_s >= 0 else wa_s))
                elif s == 1:
                    sl_t = pm[5]
                elif s == 2:
                    sl_t = pm[4] if pm[4] >= 0 else pm[3]
                else:
                    sl_t = pm[7 + (s - 3)]
                if sl_t >= 0:
                    ndt_s = trk.nom_dt_ms[sl_t] * 1e-3
                    if ndt_s > imu_max_nom_dt:
                        imu_max_nom_dt = ndt_s
        k9.f64[_K9_F_IMU_DT] = imu_max_nom_dt
        for s in range(9):
            k9.in_f9[2, s] = eff_yaw9[s]
        bm_k9 = (
            (2 if h_ok else 0)
            | (4 if h_fr else 0)
            | (8 if eff_live else 0)
            | 16
            | (32 if edge8_green else 0)
            | (64 if ext_k else 0)
            | (128 if l_ctrl else 0)
            | (256 if r_ctrl else 0)
        )
        ia[0] = _K9_OP_STEP
        ia[1] = now_ns
        ia[2] = bm_k9
        ia[3] = pres_m
        ia[4] = om_m
        _call_seam(seam_addrs[_SEAM_K9], seam_ptrs.k9.ctypes.data, ia.ctypes.data, fa.ctypes.data)
    elif k9.i64[_K9_I_DMPC] > 0 or k9.u8[_K9_U_ACT] != 0:
        ia[0] = _K9_OP_CLEAR_DAMPED
        _call_seam(seam_addrs[_SEAM_K9], seam_ptrs.k9.ctypes.data, ia.ctypes.data, fa.ctypes.data)
    return k9.i64[_K9_I_DMPC] > 0


@_njit(nogil=True, cache=True)
def _recompute_pose_njit(
    skel: SkeletonState, trk: TrackerSoA, ahr, k9,
    use_ah: bool, ah_live: bool, ah_ok: bool, om_ok: bool, damped: bool,
    eff_yaw9: np.ndarray, om_yc7: np.ndarray, om_yc_nz: bool,
    seam_addrs: np.ndarray, seam_ptrs: SeamPtrs,
) -> None:
    if ah_ok or om_ok or damped:
        k9_dm = 0
        if damped:
            for s in range(7):
                if _k9_is_damped_s(k9, s):
                    k9_dm |= 1 << s
        om_m2 = 0
        if om_ok:
            ia = seam_ptrs.iargs
            fa = seam_ptrs.fargs
            ia[0] = _OM_OP_COPY_SC7
            ia[1] = 1
            om_m2 = int(_call_seam(seam_addrs[_SEAM_OM], seam_ptrs.om.ctypes.data, ia.ctypes.data, fa.ctypes.data))
        pm = skel.pos_slot_map
        hi_sl = pm[6]; wa_sl = pm[5]
        hw = (hi_sl >= 0 and (trk.flags[hi_sl] & np.uint8(_TF_SEND)) != 0) and (wa_sl >= 0 and (trk.flags[wa_sl] & np.uint8(_TF_SEND)) != 0)
        same_ah = use_ah == ah_live
        for i in range(7):
            s = 0 if (i == 1 and not hw) else i
            if same_ah:
                rad = eff_yaw9[s]
            else:
                rad = ahr.applied_rad[s] if use_ah else 0.0
                yc = om_yc7[s]
                if yc != 0.0:
                    rad += yc
            if rad != 0.0:
                ahr.down_w7[i] = math.cos(0.5 * rad)
                ahr.down_y7[i] = math.sin(0.5 * rad)
            else:
                ahr.down_w7[i] = 1.0
                ahr.down_y7[i] = 0.0
        _skel_recompute_post_ah_raw_njit(
            skel, trk, use_ah or om_yc_nz, ahr.down_w7, ahr.down_y7, k9_dm, k9.eff_q, om_m2, skel.om_w7, skel.om_y7,
        )


@_njit(nogil=True, cache=True)
def _step_spine_pose_njit(
    skel: SkeletonState, trk: TrackerSoA, sp: SpineState, k9, now_ns: int, enforce_c: bool,
    is_lost: bool, off_head: bool, standing: float, eff_yaw9: np.ndarray, eff_rad7: np.ndarray,
    tick_fm: int, use_ps: bool, ps_y_stand: float, ps_y_valid: bool,
) -> None:
    if sp.u8[_SP_U_EN] == 0 or sp.u8[_SP_U_PAUSED] != 0:
        sp.u8[_SP_U_ACT] = np.uint8(0)
        return
    if is_lost:
        _spine_hold_inactive_njit(sp)
        return
    pm = skel.pos_slot_map
    hd_ok = (tick_fm & (1 << 9)) != 0
    hi_sl = int(pm[6])
    if hi_sl >= 0 and (int(trk.flags[hi_sl]) & _TF_SEND) == 0:
        hi_sl = -1
    wa_sl = int(pm[5])
    if wa_sl >= 0 and (int(trk.flags[wa_sl]) & _TF_SEND) == 0:
        wa_sl = -1
    ch_sl = int(pm[4])
    if ch_sl >= 0 and (int(trk.flags[ch_sl]) & _TF_SEND) == 0:
        ch_sl = -1
    uch_sl = int(pm[3])
    if uch_sl >= 0 and (int(trk.flags[uch_sl]) & _TF_SEND) == 0:
        uch_sl = -1
    nk_sl = int(pm[2])
    if nk_sl >= 0 and (int(trk.flags[nk_sl]) & _TF_SEND) == 0:
        nk_sl = -1
    pel_sl = hi_sl if hi_sl >= 0 else wa_sl
    w_eff_sl = wa_sl if wa_sl >= 0 else pel_sl
    ch_eff_sl = ch_sl if ch_sl >= 0 else uch_sl
    lth_sl = int(pm[7])
    if lth_sl >= 0 and (int(trk.flags[lth_sl]) & _TF_SEND) == 0:
        lth_sl = -1
    rth_sl = int(pm[8])
    if rth_sl >= 0 and (int(trk.flags[rth_sl]) & _TF_SEND) == 0:
        rth_sl = -1
    lsh_sl = int(pm[9])
    if lsh_sl >= 0 and (int(trk.flags[lsh_sl]) & _TF_SEND) == 0:
        lsh_sl = -1
    rsh_sl = int(pm[10])
    if rsh_sl >= 0 and (int(trk.flags[rsh_sl]) & _TF_SEND) == 0:
        rsh_sl = -1
    if (not hd_ok) or pel_sl < 0 or w_eff_sl < 0 or ch_eff_sl < 0 or lth_sl < 0 or rth_sl < 0 or lsh_sl < 0 or rsh_sl < 0:
        _spine_hold_inactive_njit(sp)
        return
    hw = (hi_sl >= 0) and (wa_sl >= 0)
    qb7 = sp.input_quats
    k9_dm = 0
    src_slots = (pel_sl, w_eff_sl, ch_eff_sl, lth_sl, rth_sl, lsh_sl, rsh_sl)
    for idx in range(7):
        sl = 0 if (idx == 1 and not hw) else idx
        src = src_slots[idx]
        if k9.u8[_K9_U_EN] != 0 and _k9_is_damped_s(k9, sl):
            k9_dm |= 1 << sl
        qb7[idx, 0] = trk.rot[src, 0]; qb7[idx, 1] = trk.rot[src, 1]
        qb7[idx, 2] = trk.rot[src, 2]; qb7[idx, 3] = trk.rot[src, 3]
        eff_rad7[idx] = eff_yaw9[sl]
    arm_m = (
        (1 if pm[19] >= 0 else 0)
        | (2 if pm[15] >= 0 else 0)
        | (4 if pm[13] >= 0 else 0)
        | (8 if pm[17] >= 0 else 0)
        | (16 if pm[20] >= 0 else 0)
        | (32 if pm[16] >= 0 else 0)
        | (64 if pm[14] >= 0 else 0)
        | (128 if pm[18] >= 0 else 0)
        | (256 if skel.u8[_SK_U_LCTRL] != 0 else 0)
        | (512 if skel.u8[_SK_U_RCTRL] != 0 else 0)
    )
    has_hip_t = hi_sl >= 0
    has_waist_t = wa_sl >= 0
    ded_nk = nk_sl >= 0
    ded_uc = (uch_sl >= 0) and (ch_sl >= 0)
    pre_sp_s = skel.u8[_SK_U_PRE_SP] != 0
    pre_arm_m = int(skel.i64[_SK_I_PRE_ARM])
    n_head_b = int(skel.i64[_SK_I_NHEAD])
    mod = _spine_update_njit(
        sp, now_ns, False, False, True,
        has_hip_t, has_waist_t, ded_nk, ded_uc,
        trk.pos[_SL_HEAD], trk.rot[_SL_HEAD], qb7, k9_dm, k9.eff_q, eff_rad7,
        off_head, standing,
        skel.bone_len, skel.bone_local_rot, skel.bone_rot_offset, skel.bone_global_rot,
        skel.bone_head, skel.bone_tail, skel.bone_local_pos,
        skel.bone_order, n_head_b, skel.bone_parent, skel.bone_attach,
        skel.pre_spine_rot, skel.pre_arm_rot, enforce_c,
        pre_sp_s, pre_arm_m, arm_m,
        use_ps, ps_y_stand, ps_y_valid,
    )
    if mod and enforce_c:
        skel.u8[_SK_U_PRE_SP] = np.uint8(0)
        skel.i64[_SK_I_PRE_ARM] = 0
        _skel_apply_constraints_njit(skel, False)


@_njit(nogil=True, cache=True)
def _summarize_motion_njit(
    om, k9, sd, out: LivePoseOutArrays, sh_now: bool,
) -> tuple:
    max_mnt = out.out_f64[_OF_MAX_MNT]
    om_max_now = 0.0
    for k in range(7):
        v = abs(om.offsets_deg[k])
        if math.isfinite(v):
            if v > max_mnt:
                max_mnt = v
            if v > om_max_now:
                om_max_now = v
    out.out_f64[_OF_MAX_MNT] = max_mnt
    if k9.u8[_K9_U_ACT] != 0:
        out.out_i64[_OI_HD_ACT] += 1
    mw = k9.f64[_K9_F_MINW]
    if math.isfinite(mw):
        if mw < out.out_f64[_OF_HD_MIN_W]:
            out.out_f64[_OF_HD_MIN_W] = mw
        if k9.i64[_K9_I_DMPC] > 0 and mw < 0.999:
            out.out_i64[_OI_HD_DMP] += 1
    sd_act = sd.u8[_SD_U_PUB_ACTIVE] != 0
    if sd_act:
        out.out_i64[_OI_SD_ACT] += 1
    sd_cnt = int(sd.u8[_SD_U_PUB_COUNT])
    if sd_cnt > out.out_i64[_OI_SD_MAX]:
        out.out_i64[_OI_SD_MAX] = sd_cnt
    if sh_now:
        out.out_u8[_OU_SHIFT] = np.uint8(1)
    return om_max_now, sd_act


@_njit(nogil=True, cache=True)
def _summarize_bones_njit(
    skel: SkeletonState, sp: SpineState, out: LivePoseOutArrays, is_6t: bool,
) -> None:
    chk = _CHK_BONES_6T if is_6t else _CHK_BONES_9T
    nan_add = 0
    max_str = out.out_f64[_OF_MAX_STR]
    for i in range(chk.size):
        bi = chk[i]
        hx = skel.bone_head[bi, 0]; hy = skel.bone_head[bi, 1]; hz = skel.bone_head[bi, 2]
        tx = skel.bone_tail[bi, 0]; ty = skel.bone_tail[bi, 1]; tz = skel.bone_tail[bi, 2]
        if math.isfinite(hx + hy + hz + tx + ty + tz):
            dx = tx - hx; dy = ty - hy; dz = tz - hz
            st_mm = abs(math.sqrt(dx * dx + dy * dy + dz * dz) - skel.bone_len[bi]) * 1000.0
            if st_mm > max_str:
                max_str = st_mm
        else:
            nan_add += 1
    for i in range(12):
        if not math.isfinite(np.float64(sp.deltas[i])):
            nan_add += 1
    out.out_i64[_OI_NAN] += nan_add
    out.out_f64[_OF_MAX_STR] = max_str


@_njit(nogil=True, cache=True)
def _summarize_edges_njit(
    otpe, out: LivePoseOutArrays, t_s: float, run_i64: np.ndarray, run_f64: np.ndarray,
) -> tuple:
    n_green = 0
    all_green = True
    any_ver = False
    for e in range(9):
        if _edge_active_s(otpe, e):
            gr = bool(otpe.edge_b[_OT_EB_GREEN, e])
            if gr:
                n_green += 1
            else:
                all_green = False
            if bool(otpe.edge_b[_OT_EB_VER, e]):
                any_ver = True
            sl = bool(otpe.edge_b[_OT_EB_SLIP, e])
            if sl and out.out_u8[_OU_SLIP_BASE + e] == 0:
                sc = int(run_i64[RUN_I_SLIP_COUNT])
                if sc < RUN_I_LOG_CAP:
                    run_i64[RUN_I_SLIP_EDGE_BASE + sc] = e
                    run_f64[RUN_F_SLIP_T_BASE + sc] = t_s
                    run_i64[RUN_I_SLIP_COUNT] = sc + 1
                out.out_i64[_OI_SLIPS] += 1
            out.out_u8[_OU_SLIP_BASE + e] = np.uint8(1 if sl else 0)
    if math.isnan(out.out_f64[_OF_T_GREEN]) and all_green and not any_ver:
        out.out_f64[_OF_T_GREEN] = t_s
    return n_green, all_green


@_njit(nogil=True, cache=True)
def _summarize_yaw_njit(
    ahr, out: LivePoseOutArrays, is_6t: bool, ref_seeded: bool, cfg_f64: np.ndarray,
) -> None:
    max_yaw = out.out_f64[_OF_MAX_YAW]
    for k in range(9):
        if is_6t and (k == 1 or k == 7 or k == 8):
            continue
        yv = abs(ahr.applied_deg[k])
        if yv > max_yaw:
            max_yaw = yv
    out.out_f64[_OF_MAX_YAW] = max_yaw
    if ref_seeded and out.out_i64[_OI_REPLAYED] == 1:
        t0e = 0.0
        for k in range(9):
            e_k = abs(_wrap_deg_s(ahr.applied_deg[k] - cfg_f64[CFG_F_YAW_D_BASE + k]))
            if e_k > t0e:
                t0e = e_k
        out.out_f64[_OF_T0_ERR] = t0e


@_njit(nogil=True, cache=True)
def _write_pose_njit(
    skel: SkeletonState, otpe, ahr, om_yc7: np.ndarray, out: LivePoseOutArrays, oi: int, f: int,
    rc: int, t_s: float, n_green: int, leg_blend: float, run_i64: np.ndarray,
    seam_addrs: np.ndarray, seam_ptrs: SeamPtrs,
    shark_en: bool = True,
) -> None:
    out.t_s[oi] = t_s
    out.frame_idx[oi] = np.int32(f)
    out.rc[oi] = np.int32(rc)
    _extract_bones_row_njit(skel.bone_head, skel.bone_tail, skel.bone_global_rot, skel.bone_rot_offset, _DUMP_BONE_IDX, out.bones, oi)
    _extract_legs_row_njit(skel.comp_pos, skel.bone_tail, _LEG_FB_IDX, out.computed_leg_pos, oi)
    ia = seam_ptrs.iargs
    fa = seam_ptrs.fargs
    if shark_en:
        ia[0] = _AHR_OP_COMB_TGT_9
        _call_seam(seam_addrs[_SEAM_AHR], seam_ptrs.ahr.ctypes.data, ia.ctypes.data, fa.ctypes.data)
    for k in range(9):
        app_deg = ahr.applied_deg[k]
        tgt_deg = fa[k] if shark_en else 0.0
        if shark_en and k < 7:
            yc = om_yc7[k]
            if yc != 0.0:
                yc_deg = yc * RAD_TO_DEG
                app_deg = _wrap_deg_s(app_deg + yc_deg)
                tgt_deg = _wrap_deg_s(tgt_deg + yc_deg)
        out.applied_yaw_deg[oi, k] = np.float32(app_deg)
        out.target_yaw_deg[oi, k] = np.float32(tgt_deg)
        out.edge_min_eig[oi, k] = np.float32(otpe.edge_f[_OT_EF_SNAP_MEIG, k] if (shark_en and _edge_active_s(otpe, k)) else 0.0)
        out.svf_node_info[oi, k] = np.float32(ahr.svf_ni[k] if shark_en else 0.0)
    for e in range(8):
        for c in range(6):
            out.u_hat_live[oi, e, c] = np.float32(otpe.u_hat[e, c])
    out.ah_state_code[oi] = np.int32(run_i64[RUN_I_AH_STATE_CODE])
    out.n_green[oi] = np.int32(n_green)
    out.leg_tweaks_blend[oi] = np.float32(leg_blend)


@_njit(nogil=True, cache=True)
def _write_motion_njit(
    om, k9, sd, sp: SpineState, out: LivePoseOutArrays, oi: int,
) -> None:
    for k in range(9):
        out.seated_applied_deg[oi, k] = np.float32(sd.sf[k, _SD_SF_APP])
        out.seated_est_dpm[oi, k] = np.float32(sd.sf[k, _SD_SF_EST])
        out.hd_weight[oi, k] = np.float32(k9.weights[k])
    for k in range(7):
        out.online_mount_deg[oi, k] = np.float32(om.offsets_deg[k])
    out.floor_gain[oi] = np.float32(sp.buf[_SP_F_GAIN])


@_njit(nogil=True, cache=True)
def _live_flags_njit(
    otpe, sp_active: bool, all_green: bool, stab: bool, lt_standing: bool, hmd_lost: bool,
    sd_act: bool, om_active: bool, k9_active: bool, sh_now: bool, swap_active: bool,
    run_i64: np.ndarray,
) -> np.uint32:
    lf = np.uint32(0)
    if sp_active:
        lf |= np.uint32(_LF_SPINE)
    if all_green:
        lf |= np.uint32(_LF_ALL_GREEN)
    if otpe.i64[_OT_I_LOCKG] != 0:
        lf |= np.uint32(_LF_LOCK_GREEN)
    for e in range(9):
        if bool(otpe.edge_b[_OT_EB_GREEN, e]):
            lf |= np.uint32(1) << np.uint32(_LF_EGREEN_BASE + e)
        if bool(otpe.edge_b[_OT_EB_SLIP, e]):
            lf |= np.uint32(1) << np.uint32(_LF_ESLIP_BASE + e)
    if run_i64[RUN_I_AH_SVF_BAND_OK] != 0:
        lf |= np.uint32(_LF_SVF_OK)
    if stab:
        lf |= np.uint32(_LF_REC_STAB)
    if lt_standing:
        lf |= np.uint32(_LF_LT_STAND)
    if hmd_lost:
        lf |= np.uint32(_LF_HMD_LOST)
    if sd_act:
        lf |= np.uint32(_LF_SEATED)
    if om_active:
        lf |= np.uint32(_LF_OM)
    if k9_active:
        lf |= np.uint32(_LF_PG)
    if sh_now:
        lf |= np.uint32(_LF_SHIFT)
    if swap_active:
        lf |= np.uint32(_LF_SWAP)
    return lf


@_njit(nogil=True, cache=True)
def _write_trace_njit(
    trk: TrackerSoA, ahr, otpe, k9, f: int, rc: int, t_s: float,
    bg_seq: int, cfg_f64: np.ndarray, run_i64: np.ndarray, run_f64: np.ndarray, trace_f64: np.ndarray,
    trace_i64: np.ndarray,
) -> None:
    tr_t0 = cfg_f64[CFG_F_TR_T0]; tr_t1 = cfg_f64[CFG_F_TR_T1]; tr_step = cfg_f64[CFG_F_TR_STEP]
    em = run_i64[RUN_I_TR_EMITTED] != 0
    if tr_t0 <= t_s <= tr_t1 and ((not em) or (t_s - run_f64[RUN_F_TR_LAST_T]) >= tr_step - 1e-6):
        ti = int(run_i64[RUN_I_TR_COUNT])
        if ti < trace_f64.shape[0]:
            hq = trk.rot[_SL_HEAD]
            trace_f64[ti, 0] = t_s
            trace_f64[ti, 1] = _hmd_yaw_rad_s(hq[0], hq[1], hq[2], hq[3]) * RAD_TO_DEG
            trace_f64[ti, 2] = trk.pos[_SL_HEAD, 1]
            r_adj = run_f64[RUN_F_RADJ_BASE : RUN_F_RADJ_BASE + 81]
            for k in range(9):
                trace_f64[ti, 3 + k] = _vert_yaw_m3_s(r_adj, k * 9) * RAD_TO_DEG
                trace_f64[ti, 12 + k] = ahr.applied_deg[k]
                trace_f64[ti, 21 + k] = ahr.online_deg[k]
                trace_f64[ti, 30 + k] = ahr.bg_delta[k]
            trace_i64[ti, 0] = f
            trace_i64[ti, 1] = rc
            trace_i64[ti, 2] = 1 if ahr.u8[_AHR_U_COUP_PP] != 0 else 0
            trace_i64[ti, 3] = 1 if ahr.u8[_AHR_U_COUP_SG] != 0 else 0
            trace_i64[ti, 4] = bg_seq
            trace_i64[ti, 5] = int(k9.i64[_K9_I_DMPC])
            for k in range(9):
                grn = 0
                for e in range(9):
                    if _edge_active_s(otpe, e) and ((k == 0 and _EDGE_PAR9[e] == 0) or (k > 0 and _EDGE_CHI9[e] == k)) and bool(otpe.edge_b[_OT_EB_GREEN, e]):
                        grn = 1
                        break
                trace_i64[ti, 6 + k] = grn
                trace_i64[ti, 15 + k] = 1 if _k9_is_disturbed_s(k9, k) else 0
            run_i64[RUN_I_TR_COUNT] = ti + 1
        run_f64[RUN_F_TR_LAST_T] = t_s
        run_i64[RUN_I_TR_EMITTED] = 1


@_njit(nogil=True, cache=True)
def step_chunk_njit(
    trk: TrackerSoA, skel: SkeletonState, sa: StayAlignedState, lt: LegTweaksState, otpe,
    sd, ahr, k9, om, sp: SpineState,
    hrg: HmdRecenterState, sh: ShiftDetectorState, sw: LiveSwapState, bg,
    feb: FrontEndBusState, ps: PostureState, ap: AccelPolarityState,
    sb: SlimebinArrays, out: LivePoseOutArrays, f_start: int, f_end: int, stride: int,
    cfg_i64: np.ndarray, cfg_f64: np.ndarray, run_i64: np.ndarray, run_f64: np.ndarray,
    trace_f64: np.ndarray, trace_i64: np.ndarray,
    decision_identity, decision_yaw,
    seam_addrs: np.ndarray, seam_ptrs: SeamPtrs,
) -> tuple[int, int]:
    """Compiled full-stack SHARK frame loop (Etalon, RefSeeded/Equalize, --trace-window)."""
    is_6t = cfg_i64[CFG_I_IS_6T] != 0
    enforce_c = cfg_i64[CFG_I_ENFORCE_C] != 0
    lt_en = cfg_i64[CFG_I_LT_EN] != 0
    bg_en = cfg_i64[CFG_I_BG_EN] != 0
    dump_lv2 = cfg_i64[CFG_I_DUMP_LV2] != 0
    trace_en = cfg_i64[CFG_I_TRACE_EN] != 0
    ref_seeded = cfg_i64[CFG_I_REF_SEEDED] != 0
    async_swap = cfg_i64[CFG_I_ASYNC_SWAP] != 0
    run_sa = cfg_i64[CFG_I_RUN_SA] != 0
    skel_has_lh = cfg_i64[CFG_I_SKEL_HAS_LH] != 0
    skel_has_rh = cfg_i64[CFG_I_SKEL_HAS_RH] != 0
    shark_en = cfg_i64[CFG_I_SHARK_EN] != 0
    bg_stride_s = cfg_f64[CFG_F_BG_STRIDE_S]
    t0_ns = sb.meta_i64[_SB_T0_NS]
    cos_psi = run_f64[RUN_F_COS_PSI_BASE : RUN_F_COS_PSI_BASE + 9]
    sin_psi = run_f64[RUN_F_SIN_PSI_BASE : RUN_F_SIN_PSI_BASE + 9]
    a_world = run_f64[RUN_F_AWORLD_BASE : RUN_F_AWORLD_BASE + 27]
    r_adj = run_f64[RUN_F_RADJ_BASE : RUN_F_RADJ_BASE + 81]
    age9 = run_f64[RUN_F_AGE9_BASE : RUN_F_AGE9_BASE + 9]
    eff_yaw9 = run_f64[RUN_F_EFF_YAW9_BASE : RUN_F_EFF_YAW9_BASE + 9]
    eff_rad7 = run_f64[RUN_F_EFF_YAW7_BASE : RUN_F_EFF_YAW7_BASE + 7]
    om_yc7 = run_f64[RUN_F_OM_YC7_BASE : RUN_F_OM_YC7_BASE + 7]
    tick_age12 = run_f64[RUN_F_TICK_AGE12_BASE : RUN_F_TICK_AGE12_BASE + 12]
    max_age9 = run_f64[RUN_F_MAX_AGE9_BASE : RUN_F_MAX_AGE9_BASE + 9]
    ia = seam_ptrs.iargs
    fa = seam_ptrs.fargs
    ap_q_raw = ap.live_qr
    ap_a_sens = ap.live_acc
    ap_q_wf = ap.live_qwf

    f = f_start
    while f < f_end:
        phase = int(run_i64[RUN_I_RESUME_PHASE])
        if phase == PHASE_START:
            now_ns = int(sb.nano_time[f])
            flags = sb.flags[f]
            rc = int(sb.rc[f])
            t_s = float(now_ns - t0_ns) * 1e-9
            replayed = int(out.out_i64[_OI_REPLAYED])
            if replayed == 0:
                run_i64[RUN_I_PREV_RC] = rc
                _lookup_seg_psi_njit(sb, rc, cos_psi, sin_psi)
                run_f64[RUN_F_NEXT_INFER_S] = t_s + 3.5
                run_f64[RUN_F_NEXT_BG_S] = t_s + bg_stride_s
                run_f64[RUN_F_NEXT_SWAP_S] = t_s + 5.0
                dt_s = 0.0
            else:
                if rc != int(run_i64[RUN_I_PREV_RC]):
                    return EVT_RESET, f
                dt_s = t_s - out.out_f64[_OF_LAST_T]
                if dt_s < 0.0:
                    dt_s = 0.0
            rec_pause = 1 if (int(flags) & _HR_PAUSE) != 0 else 0
            cur_skel_pause = 1 if (skel.u8[_SK_U_PAUSE] != 0) else 0
            if rec_pause != cur_skel_pause:
                run_i64[RUN_I_CUR_F] = f
                run_i64[RUN_I_CUR_RC] = rc
                run_i64[RUN_I_CUR_NOW_NS] = now_ns
                run_i64[RUN_I_CUR_FLAGS] = int(flags)
                run_f64[RUN_F_CUR_T_S] = t_s
                return EVT_PAUSE_CHANGE, f
            out.out_i64[_OI_REPLAYED] = replayed + 1
            out.out_f64[_OF_LAST_T] = t_s
            out.out_i64[_OI_LAST_NS] = now_ns
            run_i64[RUN_I_CUR_F] = f
            run_i64[RUN_I_CUR_RC] = rc
            run_i64[RUN_I_CUR_NOW_NS] = now_ns
            run_i64[RUN_I_CUR_FLAGS] = int(flags)
            run_f64[RUN_F_CUR_T_S] = t_s
            run_f64[RUN_F_CUR_DT_S] = dt_s
            if lt_en and 0.0 < dt_s < 0.25:
                lt.f64[_LT_F_DT_OVR] = np.float64(np.float32(dt_s))
            hmd_age = _feed_frame_njit(trk, ap, sb, f, now_ns, flags, rc, is_6t, cos_psi, sin_psi, a_world, r_adj, age9)
            tick_fm = _fill_tick_fresh_njit(trk, now_ns, tick_age12)
            run_i64[RUN_I_TICK_FRESH_MASK] = tick_fm
            run_f64[RUN_F_CUR_HMD_AGE] = hmd_age
            run_i64[RUN_I_FEED_CALLS] += 1
            if skel.u8[_SK_U_PAUSE] == 0:
                if run_sa:
                    _sa_step_njit(sa, trk, skel, 0, dt_s)
                was_stab = hrg.u8[_HRG_U_STAB] != 0
                rec_ev = _step_hrg_njit(hrg, trk, out, f, now_ns, t_s, is_6t, tick_fm, run_i64, run_f64)
                if shark_en:
                    if rec_ev == 1:
                        if bg_en and run_i64[RUN_I_BG_IN_FLIGHT] != 0:
                            run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_RECENTER_SYNC
                            return EVT_RECENTER_SYNC, f
                        _feb_reset_cont_njit(feb)
                        _ps_pause_rec_njit(ps)
                        _ap_full_reset_njit(ap)
                        ia[0] = _OTPE_OP_RESET_YAW; fa[0] = _HRG_RET_DEB
                        _call_seam(seam_addrs[_SEAM_OTPE], seam_ptrs.otpe.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                        ia[0] = _AHR_OP_ON_RECENTER
                        _call_seam(seam_addrs[_SEAM_AHR], seam_ptrs.ahr.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                        _sh_reset_recenter_njit(sh)
                        if bg_en:
                            ia[0] = _BG_OP_ON_RECENTER
                            _call_seam(seam_addrs[_SEAM_BG], seam_ptrs.bg.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                        ia[0] = _K9_OP_ON_RECENTER
                        _call_seam(seam_addrs[_SEAM_K9], seam_ptrs.k9.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                        ia[0] = _OM_OP_PAUSE
                        _call_seam(seam_addrs[_SEAM_OM], seam_ptrs.om.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                    elif rec_ev != 0 and not was_stab:
                        _feb_reset_cont_njit(feb)
                        _ps_pause_rec_njit(ps)
                        _ap_pause_njit(ap)
                        ia[0] = _OTPE_OP_RESET_YAW; fa[0] = _HRG_RET_DEB
                        _call_seam(seam_addrs[_SEAM_OTPE], seam_ptrs.otpe.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                        ia[0] = _K9_OP_ON_RECENTER
                        _call_seam(seam_addrs[_SEAM_K9], seam_ptrs.k9.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                        ia[0] = _OM_OP_PAUSE
                        _call_seam(seam_addrs[_SEAM_OM], seam_ptrs.om.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                    elif (hrg.u8[_HRG_U_STAB] != 0) and not was_stab:
                        _feb_reset_cont_njit(feb)
                        _ps_pause_rec_njit(ps)
                        _ap_pause_njit(ap)
                        ia[0] = _K9_OP_ON_RECENTER
                        _call_seam(seam_addrs[_SEAM_K9], seam_ptrs.k9.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                        ia[0] = _OM_OP_PAUSE
                        _call_seam(seam_addrs[_SEAM_OM], seam_ptrs.om.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                stab = hrg.u8[_HRG_U_STAB] != 0
            else:
                stab = False
            if shark_en and bg_en:
                ia[0] = _BG_OP_SET_STAB_PAUSE
                ia[1] = 1 if stab else 0
                ia[2] = 1 if (skel.u8[_SK_U_PAUSE] != 0) else 0
                _call_seam(seam_addrs[_SEAM_BG], seam_ptrs.bg.ctypes.data, ia.ctypes.data, fa.ctypes.data)
            run_i64[RUN_I_CUR_STAB] = 1 if stab else 0
        else:
            now_ns = int(run_i64[RUN_I_CUR_NOW_NS])
            rc = int(run_i64[RUN_I_CUR_RC])
            t_s = run_f64[RUN_F_CUR_T_S]
            dt_s = run_f64[RUN_F_CUR_DT_S]
            hmd_age = run_f64[RUN_F_CUR_HMD_AGE]
            tick_fm = int(run_i64[RUN_I_TICK_FRESH_MASK])

        if phase == PHASE_POST_RECENTER_SYNC:
            _feb_reset_cont_njit(feb)
            _ps_pause_rec_njit(ps)
            _ap_full_reset_njit(ap)
            ia[0] = _OTPE_OP_RESET_YAW; fa[0] = _HRG_RET_DEB
            _call_seam(seam_addrs[_SEAM_OTPE], seam_ptrs.otpe.ctypes.data, ia.ctypes.data, fa.ctypes.data)
            ia[0] = _AHR_OP_ON_RECENTER
            _call_seam(seam_addrs[_SEAM_AHR], seam_ptrs.ahr.ctypes.data, ia.ctypes.data, fa.ctypes.data)
            _sh_reset_recenter_njit(sh)
            if bg_en:
                ia[0] = _BG_OP_ON_RECENTER
                _call_seam(seam_addrs[_SEAM_BG], seam_ptrs.bg.ctypes.data, ia.ctypes.data, fa.ctypes.data)
            ia[0] = _K9_OP_ON_RECENTER
            _call_seam(seam_addrs[_SEAM_K9], seam_ptrs.k9.ctypes.data, ia.ctypes.data, fa.ctypes.data)
            ia[0] = _OM_OP_PAUSE
            _call_seam(seam_addrs[_SEAM_OM], seam_ptrs.om.ctypes.data, ia.ctypes.data, fa.ctypes.data)
            stab = hrg.u8[_HRG_U_STAB] != 0
            if bg_en:
                ia[0] = _BG_OP_SET_STAB_PAUSE
                ia[1] = 1 if stab else 0
                ia[2] = 1 if (skel.u8[_SK_U_PAUSE] != 0) else 0
                _call_seam(seam_addrs[_SEAM_BG], seam_ptrs.bg.ctypes.data, ia.ctypes.data, fa.ctypes.data)
            run_i64[RUN_I_CUR_STAB] = 1 if stab else 0
            phase = PHASE_START

        stab = run_i64[RUN_I_CUR_STAB] != 0

        if shark_en and phase <= PHASE_START:
            cur_pause = 1 if (skel.u8[_SK_U_PAUSE] != 0) else 0
            if cur_pause != int(run_i64[RUN_I_PREV_PAUSE]):
                _feb_reset_cont_njit(feb)
                _ps_pause_rec_njit(ps)
                _ap_pause_njit(ap)
                run_i64[RUN_I_PREV_PAUSE] = cur_pause
            if not stab:
                pns = int(run_i64[RUN_I_PREV_NS])
                sdt = 0.0 if pns == 0 else float(now_ns - pns) * 1e-9
                run_i64[RUN_I_PREV_NS] = now_ns
                run_f64[RUN_F_CUR_SDT_S] = sdt
                ph = trk.pos[_SL_HEAD]
                qh = trk.rot[_SL_HEAD]
                hip_l = (trk.flags[0] & np.uint8(_TF_SEND)) != 0
                waist_l = (not is_6t) and ((trk.flags[1] & np.uint8(_TF_SEND)) != 0)
                sep_w = hip_l and waist_l
                otpe.u8[_OT_U_W] = np.uint8(1 if sep_w else 0)
                for _k in range(9):
                    max_age9[_k] = _trk_hard_age_ms(trk, _k)
                hmd_max_age = _trk_hard_age_ms(trk, _SL_HEAD)
                hmd_fresh_ok = ((tick_fm & (1 << 9)) != 0) and (tick_age12[9] <= hmd_max_age)
                if cur_pause == 0:
                    pol_excl_mask = 0
                    if ap.u8[_AP_U8_ENABLED] != 0:
                        for _k in range(9):
                            if (trk.flags[_k] & np.uint8(_TF_POL_OK)) == 0:
                                pol_excl_mask |= 1 << _k
                        if is_6t or (hip_l and (not waist_l)):
                            if (pol_excl_mask & 1) != 0:
                                pol_excl_mask |= 2
                            else:
                                pol_excl_mask &= ~2
                        elif waist_l and (not hip_l):
                            if (pol_excl_mask & 2) != 0:
                                pol_excl_mask |= 1
                            else:
                                pol_excl_mask &= ~1
                    _feb_set_hn_njit(feb, otpe.bones[6], otpe.bones[7])
                    _feb_step_direct_njit(
                        feb, sdt, a_world, r_adj,
                        True, ph[0], ph[1], ph[2],
                        True, qh[0], qh[1], qh[2], qh[3],
                        hmd_fresh_ok, True, age9, hmd_age,
                        True, hmd_max_age, max_age9,
                        sep_w, otpe.u8[_OT_U_LA] != 0, otpe.u8[_OT_U_RA] != 0,
                        pol_excl_mask,
                    )
                    _ps_set_eye_njit(ps, _otpe_exp_eye_s(otpe))
                    _ps_step_from_radj_bus_njit(
                        ps, sdt, ph[0], ph[1], ph[2],
                        True, qh[0], qh[1], qh[2], qh[3],
                        hmd_fresh_ok, r_adj, sep_w,
                        feb.a_f, feb.ah_f, bool(feb.slot_usable[2]), feb.i64[_FEB_I_HMD_USABLE] != 0,
                    )
                    if ap.u8[_AP_U8_ENABLED] != 0:
                        ap_last = int(ap.i64[_AP_I64_LAST_NS])
                        if ap_last == 0 or now_ns < ap_last or (now_ns - ap_last) >= _AP_MIN_DT_NS:
                            _ap_set_hn_njit(ap, otpe.bones[6], otpe.bones[7])
                            ap_conn_m = 0
                            ap_fresh_m = 0
                            ap_wf_m = 0
                            for _j in range(9):
                                if _j == 0:
                                    _src = 0 if hip_l else (1 if waist_l else -1)
                                elif _j == 1:
                                    _src = 1 if sep_w else -1
                                elif is_6t and (_j == 7 or _j == 8):
                                    _src = -1
                                else:
                                    _src = _j if ((trk.flags[_j] & np.uint8(_TF_SEND)) != 0) else -1
                                if _src < 0:
                                    continue
                                _sfl = trk.flags[_src]
                                if ((_sfl & np.uint8(_TF_EXT6)) != 0) or ((_sfl & np.uint8(_TF_IMU)) == 0) or ((_sfl & np.uint8(_TF_ROT)) == 0) or ((_sfl & np.uint8(_TF_ACC)) == 0):
                                    continue
                                ap_conn_m |= 1 << _j
                                _tk_ns = trk.raw_body_last_ns[_src]
                                _age_ok = (_tk_ns <= 0) or (tick_age12[_src] <= max_age9[_src])
                                _rw = trk.raw_body_rot[_src, 0]
                                _rx = trk.raw_body_rot[_src, 1]
                                _ry = trk.raw_body_rot[_src, 2]
                                _rz = trk.raw_body_rot[_src, 3]
                                _qn2 = _rw * _rw + _rx * _rx + _ry * _ry + _rz * _rz
                                _ax = trk.raw_body_acc[_src, 0]
                                _ay = trk.raw_body_acc[_src, 1]
                                _az = trk.raw_body_acc[_src, 2]
                                if _age_ok and math.isfinite(_rw + _rx + _ry + _rz) and math.isfinite(_qn2) and _qn2 > 1e-24 and math.isfinite(_ax + _ay + _az):
                                    ap_q_raw[_j, 0] = _rw; ap_q_raw[_j, 1] = _rx; ap_q_raw[_j, 2] = _ry; ap_q_raw[_j, 3] = _rz
                                    _sx, _sy, _sz = _qrot_s(_rw, -_rx, -_ry, -_rz, _ax, _ay, _az)
                                    ap_a_sens[_j, 0] = _sx; ap_a_sens[_j, 1] = _sy; ap_a_sens[_j, 2] = _sz
                                    ap_fresh_m |= 1 << _j
                                    _psi_h = 0.5 * math.atan2(sin_psi[_src], cos_psi[_src])
                                    ap_q_wf[_j, 0] = math.cos(_psi_h)
                                    ap_q_wf[_j, 1] = 0.0
                                    ap_q_wf[_j, 2] = math.sin(_psi_h)
                                    ap_q_wf[_j, 3] = 0.0
                                    ap_wf_m |= 1 << _j
                            chg_m = int(_ap_step_with_bus_njit(ap, now_ns, feb, ap_q_raw, ap_a_sens, ap_fresh_m, ap_conn_m, ap_q_wf, True, ap_wf_m))
                            if chg_m != 0:
                                for _j in range(9):
                                    if (chg_m & (1 << _j)) == 0:
                                        continue
                                    _tj = 1 if (_j == 0 and waist_l and (not hip_l)) else _j
                                    _nop = int(ap.pol_op[_j])
                                    _nok = ap.si[_j, _AP_SI_TRUSTED] != 0
                                    trk.pol_op[_tj] = np.int8(_nop)
                                    trk.flags[_tj] = (trk.flags[_tj] | np.uint8(_TF_POL_OK)) if _nok else (trk.flags[_tj] & np.uint8(~_TF_POL_OK & 0xFF))
                                    trk.raw_body_flags[_tj] = (trk.raw_body_flags[_tj] | np.uint8(_TF_POL_OK)) if _nok else (trk.raw_body_flags[_tj] & np.uint8(~_TF_POL_OK & 0xFF))
                                    _ax = trk.raw_body_acc[_tj, 0]
                                    _ay = trk.raw_body_acc[_tj, 1]
                                    _az = trk.raw_body_acc[_tj, 2]
                                    if _nop == 0:
                                        _cax, _cay, _caz = _ax, _ay, _az
                                    else:
                                        _rw = trk.raw_body_rot[_tj, 0]
                                        _rx = trk.raw_body_rot[_tj, 1]
                                        _ry = trk.raw_body_rot[_tj, 2]
                                        _rz = trk.raw_body_rot[_tj, 3]
                                        _sx, _sy, _sz = _qrot_s(_rw, -_rx, -_ry, -_rz, _ax, _ay, _az)
                                        _sx, _sy, _sz = _apply_o24_vec3(_nop, _sx, _sy, _sz)
                                        _cax, _cay, _caz = _qrot_s(_rw, _rx, _ry, _rz, _sx, _sy, _sz)
                                    _cp = cos_psi[_tj]
                                    _sp = sin_psi[_tj]
                                    _awx = _cp * _cax + _sp * _caz
                                    _awy = _cay
                                    _awz = -_sp * _cax + _cp * _caz
                                    a_world[_tj * 3] = _awx
                                    a_world[_tj * 3 + 1] = _awy
                                    a_world[_tj * 3 + 2] = _awz
                                    trk.acc[_tj, 0] = _awx
                                    trk.acc[_tj, 1] = _awy
                                    trk.acc[_tj, 2] = _awz
                                    if _tj == 0 and (is_6t or (hip_l and (not waist_l))):
                                        a_world[3] = _awx; a_world[4] = _awy; a_world[5] = _awz
                                    elif _tj == 1 and (not is_6t) and waist_l and (not hip_l):
                                        a_world[0] = _awx; a_world[1] = _awy; a_world[2] = _awz
                                run_i64[RUN_I_POL_CHANGED_MASK] = chg_m
                                run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_POLARITY_CHANGED
                                return EVT_POLARITY_CHANGED, f

        if shark_en and phase <= PHASE_POST_POLARITY_CHANGED:
            if (not stab) and (skel.u8[_SK_U_PAUSE] == 0):
                sdt = run_f64[RUN_F_CUR_SDT_S]
                ph = trk.pos[_SL_HEAD]
                qh = trk.rot[_SL_HEAD]
                hmd_max_age = _trk_hard_age_ms(trk, _SL_HEAD)
                use_feb = feb.i64[_FEB_I_SEQ] > 0
                use_ps = ps.i64[_PS_I_SEQ] > 0
                seam_ptrs.otpe[_OTPE_P_AWORLD] = a_world.ctypes.data
                seam_ptrs.otpe[_OTPE_P_RADJ] = r_adj.ctypes.data
                seam_ptrs.otpe[_OTPE_P_AGE9] = age9.ctypes.data
                seam_ptrs.otpe[_OTPE_P_MAXAGE9] = max_age9.ctypes.data
                ps_off_h = (ps.u8[_PS_U_OFF_H] != 0) if use_ps else (ahr.u8[_AHR_U_OFF_H] != 0)
                k9_on_ot = (k9.u8[_K9_U_EN] != 0) and (k9.u8[_K9_U_PCAL] == 0)
                ext_e0_d = k9_on_ot and (
                    _k9_is_disturbed_s(k9, 0)
                    or _k9_is_disturbed_s(k9, 1)
                    or (k9.weights[0] < 0.95)
                    or (k9.weights[1] < 0.95)
                    or (k9.f64[_K9_F_PLIE] >= 0.15)
                )
                ia[0] = _OTPE_OP_STEP_DIRECT
                ia[1] = 1
                ia[2] = 1
                ia[3] = 1
                ia[4] = 1 if use_feb else 0
                ia[5] = 1 if use_ps else 0
                ia[6] = 1 if ps_off_h else 0
                ia[7] = 1 if ext_e0_d else 0
                fa[0] = sdt
                fa[1] = ph[0]; fa[2] = ph[1]; fa[3] = ph[2]
                fa[4] = qh[0]; fa[5] = qh[1]; fa[6] = qh[2]; fa[7] = qh[3]
                fa[8] = hmd_age
                fa[9] = hmd_max_age
                _call_seam(seam_addrs[_SEAM_OTPE], seam_ptrs.otpe.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                run_i64[RUN_I_OTPE_CALLS] += 1
                _step_ahr_ingest_njit(
                    ahr, otpe, trk, sd, ps, skel.u8[_SK_U_PAUSE] != 0, now_ns, f, is_6t, skel_has_lh,
                    skel_has_rh, tick_fm, run_i64, seam_addrs, seam_ptrs, use_ps,
                )
                run_i64[RUN_I_AH_INGEST_CALLS] += 1
                _step_om_ingest_njit(
                    om, trk, otpe, k9, skel.u8[_SK_U_PAUSE] != 0, ahr.u8, now_ns, is_6t,
                    tick_age12, tick_fm, seam_addrs, seam_ptrs, use_ps, ps_off_h,
                )
                if bg_en:
                    _step_bg_ingest_njit(
                        trk, bg, skel.u8[_SK_U_PAUSE] != 0, otpe.u8[_OT_U_CLEAN] != 0, sb, now_ns, is_6t,
                        tick_fm, seam_addrs, seam_ptrs,
                    )
                    if t_s >= run_f64[RUN_F_NEXT_BG_S]:
                        nb = run_f64[RUN_F_NEXT_BG_S]
                        while nb <= t_s:
                            nb += bg_stride_s
                        run_f64[RUN_F_NEXT_BG_S] = nb
                        run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_BGREF_TRIGGER
                        return EVT_BGREF_TRIGGER, f

        if shark_en and phase <= PHASE_POST_BGREF_TRIGGER:
            if (not stab) and (skel.u8[_SK_U_PAUSE] == 0) and bg_en:
                if run_i64[RUN_I_BG_HAS_PENDING] != 0 and now_ns >= int(run_i64[RUN_I_BG_PUBLISH_AT_NS]):
                    run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_BGREF_APPLY
                    return EVT_BGREF_APPLY, f

        if shark_en and phase <= PHASE_POST_BGREF_APPLY:
            if (not stab) and (skel.u8[_SK_U_PAUSE] == 0) and bg_en and bg.pub_u8[_BG_PU_VALID] != 0:
                ia[0] = _OTPE_OP_APPLY_BGREF
                ia[1] = 1
                ia[2] = int(bg.pub_i64[_BG_PI_MEP])
                ia[3] = int(bg.pub_i64[_BG_PI_SEQ])
                fa[0] = bg.pub_f64[_BG_PF_WEND]
                fa[1] = bg.pub_f64[_BG_PF_TSOL]
                reanc_m = int(_call_seam(seam_addrs[_SEAM_OTPE], seam_ptrs.otpe.ctypes.data, ia.ctypes.data, fa.ctypes.data))
                if reanc_m != 0:
                    ia[0] = _BG_OP_REQ_REANCHOR
                    ia[1] = reanc_m
                    _call_seam(seam_addrs[_SEAM_BG], seam_ptrs.bg.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                if dt_s > 0.0:
                    yaw_for_heading = bg.pub_psi
                    if decision_identity is not None and decision_yaw is not None:
                        yaw_for_heading = _heading_consumer_yaw_s(bg, decision_identity, decision_yaw)
                    ia[0] = _BG_OP_SIM_T
                    ia[1] = now_ns
                    _call_seam(seam_addrs[_SEAM_BG], seam_ptrs.bg.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                    bg_sim_t = fa[0]
                    seam_ptrs.ahr[_AHR_P_YAW_HDG] = yaw_for_heading.ctypes.data
                    ia[0] = _AHR_OP_STEP_BG_FUSION
                    ia[1] = 1
                    ia[2] = int(bg.pub_i64[_BG_PI_RC])
                    ia[3] = int(bg.pub_i64[_BG_PI_SEQ])
                    ia[4] = int(bg.pub_i64[_BG_PI_ARM])
                    ia[5] = int(ahr.i64[_AHR_I_RC])
                    fa[0] = bg.pub_f64[_BG_PF_TPUB]
                    fa[1] = bg_sim_t
                    fa[2] = dt_s
                    for e_me in range(9):
                        fa[3 + e_me] = (
                            otpe.edge_f[_OT_EF_SNAP_MEIG, e_me]
                            if (otpe.edge_b[_OT_EB_GREEN, e_me] and (not otpe.edge_b[_OT_EB_SLIP, e_me]))
                            else 0.0
                        )
                    has_om_yc = 0
                    om_en_bg = om.u8[_OM_U_EN] != 0
                    for _k in range(7):
                        _yck = om.sf[_k, _OM_SF_YAW_COMP] if (om_en_bg and om.si[_k, _OM_SI_OPT] == 0) else 0.0
                        if abs(_yck) > 1e-9:
                            fa[12 + _k] = _yck
                            has_om_yc = 1
                        else:
                            fa[12 + _k] = 0.0
                    ia[6] = has_om_yc
                    _call_seam(seam_addrs[_SEAM_AHR], seam_ptrs.ahr.ctypes.data, ia.ctypes.data, fa.ctypes.data)
                    ia[0] = _OM_OP_APPLY_BGREF
                    ia[1] = 3
                    ia[2] = int(bg.pub_i64[_BG_PI_MEP])
                    fa[0] = dt_s
                    _call_seam(seam_addrs[_SEAM_OM], seam_ptrs.om.ctypes.data, ia.ctypes.data, fa.ctypes.data)
            _step_shift_njit(sh, trk, skel.u8[_SK_U_PAUSE] != 0, stab or hrg.u8[_HRG_U_LOST] != 0, now_ns, is_6t, tick_age12, tick_fm)
            if (not stab) and (skel.u8[_SK_U_PAUSE] == 0):
                _step_swap_ingest_njit(sw, trk, sb, f, now_ns, is_6t, async_swap, tick_fm)
                if t_s >= run_f64[RUN_F_NEXT_SWAP_S]:
                    nsw = run_f64[RUN_F_NEXT_SWAP_S]
                    while nsw <= t_s:
                        nsw += 5.0
                    run_f64[RUN_F_NEXT_SWAP_S] = nsw
                    run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_SWAP_EVAL
                    return EVT_SWAP_EVAL, f

        if shark_en and phase <= PHASE_POST_SWAP_EVAL:
            if (skel.u8[_SK_U_PAUSE] == 0) and t_s >= run_f64[RUN_F_NEXT_INFER_S]:
                ni = run_f64[RUN_F_NEXT_INFER_S]
                while ni <= t_s:
                    ni += 3.5
                run_f64[RUN_F_NEXT_INFER_S] = ni
                run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_AH_INFER
                return EVT_AH_TINYORI, f

        pause_trk = skel.u8[_SK_U_PAUSE] != 0
        if not pause_trk:
            _skel_update_transforms_njit(skel, trk)
        if shark_en:
            ah_live = ahr.u8[_AHR_U_EN] != 0 and ahr.u8[_AHR_U_PCAL] == 0 and ahr.u8[_AHR_U_PTRK] == 0
            om_en = om.u8[_OM_U_EN] != 0
            om_yc_nz = False
            for s in range(9):
                v = ahr.applied_rad[s] if ah_live else 0.0
                if s < 7:
                    yc = 0.0
                    if om_en and om.si[s, _OM_SI_OPT] == 0:
                        raw_yc = om.sf[s, _OM_SF_YAW_COMP]
                        if abs(raw_yc) > 1e-5:
                            yc = raw_yc
                            v += yc
                            om_yc_nz = True
                    om_yc7[s] = yc
                eff_yaw9[s] = v
            if not pause_trk:
                ah_ok, om_ok, pres_m, ext_k, l_ctrl, r_ctrl = _apply_heading_mount_njit(skel, trk, seam_addrs, seam_ptrs)
                damped = False
                if k9.u8[_K9_U_EN] != 0:
                    damped = _step_k9_pose_njit(
                        skel, trk, k9, now_ns, stab, pres_m, ext_k, l_ctrl, r_ctrl,
                        ah_live or om_yc_nz, eff_yaw9, bool(otpe.edge_b[_OT_EB_GREEN, 8]),
                        tick_fm, seam_addrs, seam_ptrs,
                    )
                use_ah = ah_ok and ah_live
                _recompute_pose_njit(
                    skel, trk, ahr, k9, use_ah, ah_live, ah_ok, om_ok, damped,
                    eff_yaw9, om_yc7, om_yc_nz, seam_addrs, seam_ptrs,
                )

        if not pause_trk:
            _skel_update_bones_njit(skel)
        if enforce_c and not pause_trk:
            _skel_apply_constraints_njit(skel, False)
        run_i64[RUN_I_SKEL_CALLS] += 1
        off_h_u8 = ps.u8[_PS_U_OFF_H] if (ps.i64[_PS_I_SEQ] > 0) else ahr.u8[_AHR_U_OFF_H]
        if shark_en and not pause_trk:
            _step_spine_pose_njit(
                skel, trk, sp, k9, now_ns, enforce_c, stab or (hrg.u8[_HRG_U_LOST] != 0),
                off_h_u8 != 0, ahr.stand_st[0], eff_yaw9, eff_rad7, tick_fm,
                ps.i64[_PS_I_SEQ] > 0, ps.f64[_PS_F_Y_STAND], ps.u8[_PS_U_Y_VALID] != 0,
            )
            run_i64[RUN_I_SPINE_CALLS] += 1
        if not pause_trk:
            _skel_update_computed_njit(skel, now_ns)
        if lt_en and not pause_trk:
            lt.u8[_LT_U_OFF_H] = off_h_u8 if shark_en else np.uint8(0)
            _lt_step_njit(lt, skel, trk, 0.0)
        run_i64[RUN_I_COMP_LT_CALLS] += 1
        if shark_en:
            sh_now = sh.si[_SH_SI_DET] != 0
            om_max_now, sd_act = _summarize_motion_njit(om, k9, sd, out, sh_now)
            _summarize_bones_njit(skel, sp, out, is_6t)
            n_green, all_green = _summarize_edges_njit(otpe, out, t_s, run_i64, run_f64)
            _summarize_yaw_njit(ahr, out, is_6t, ref_seeded, cfg_f64)
        else:
            sh_now = False
            om_max_now = 0.0
            sd_act = False
            _summarize_bones_njit(skel, sp, out, is_6t)
            n_green = 0
            all_green = False
            _summarize_yaw_njit(ahr, out, is_6t, ref_seeded, cfg_f64)
        if dump_lv2 and out.out_u8[_OU_EN] != 0:
            oi = int(run_i64[RUN_I_OUT_IDX])
            _write_pose_njit(
                skel, otpe, ahr, om_yc7, out, oi, f, rc, t_s, n_green,
                lt.f64[_LT_F_BLEND] if lt_en else 0.0, run_i64,
                seam_addrs, seam_ptrs, shark_en,
            )
            _write_motion_njit(om, k9, sd, sp, out, oi)
            out.live_flags[oi] = _live_flags_njit(
                otpe, sp.u8[_SP_U_ACT] != 0, all_green, stab,
                lt_en and lt.u8[_LT_U_STAND] != 0, hrg.u8[_HRG_U_LOST] != 0, sd_act,
                om.u8[_OM_U_EN] != 0 and om_max_now > 0.05, k9.u8[_K9_U_ACT] != 0,
                sh_now, (not async_swap) and sw.u8[_SW_U_ACT] != 0, run_i64,
            )
            out.out_i64[_OI_WRITTEN] = oi + 1
            run_i64[RUN_I_OUT_IDX] = oi + 1
        if trace_en:
            bg_seq = int(bg.pub_i64[_BG_PI_SEQ]) if (bg_en and bg.pub_u8[_BG_PU_VALID] != 0) else 0
            _write_trace_njit(trk, ahr, otpe, k9, f, rc, t_s, bg_seq, cfg_f64, run_i64, run_f64, trace_f64, trace_i64)
        run_i64[RUN_I_RESUME_PHASE] = PHASE_START
        f += stride

    return EVT_DONE, f_end


__all__ = [
    "CFG_F_BG_STRIDE_S", "CFG_F_LEN", "CFG_F_TR_STEP", "CFG_F_TR_T0", "CFG_F_TR_T1", "CFG_F_YAW_D_BASE",
    "CFG_I_ASYNC_SWAP", "CFG_I_BG_EN", "CFG_I_DUMP_LV2", "CFG_I_ENFORCE_C", "CFG_I_IS_6T", "CFG_I_LEN",
    "CFG_I_LT_EN", "CFG_I_REF_SEEDED", "CFG_I_RUN_SA", "CFG_I_SHARK_EN", "CFG_I_SKEL_HAS_LH", "CFG_I_SKEL_HAS_RH", "CFG_I_TRACE_EN",
    "EVT_AH_TINYORI", "EVT_BGREF_APPLY", "EVT_BGREF_TRIGGER", "EVT_DONE",
    "EVT_PAUSE_CHANGE", "EVT_POLARITY_CHANGED", "EVT_RECENTER_SYNC", "EVT_RESET", "EVT_SWAP_EVAL",
    "PHASE_POST_AH_INFER", "PHASE_POST_BGREF_APPLY", "PHASE_POST_BGREF_TRIGGER",
    "PHASE_POST_POLARITY_CHANGED", "PHASE_POST_RECENTER_SYNC",
    "PHASE_POST_SWAP_EVAL", "PHASE_START",
    "RUN_F_AGE9_BASE", "RUN_F_AWORLD_BASE", "RUN_F_COS_PSI_BASE", "RUN_F_CUR_DT_S", "RUN_F_CUR_HMD_AGE",
    "RUN_F_CUR_SDT_S", "RUN_F_CUR_T_S", "RUN_F_LEN", "RUN_F_NEXT_BG_S", "RUN_F_NEXT_INFER_S", "RUN_F_NEXT_SWAP_S",
    "RUN_F_RADJ_BASE", "RUN_F_REC_DATA_BASE", "RUN_F_SIN_PSI_BASE", "RUN_F_SLIP_T_BASE", "RUN_F_TR_LAST_T",
    "RUN_I_AH_INGEST_CALLS", "RUN_I_AH_STATE_CODE", "RUN_I_AH_SVF_BAND_OK", "RUN_I_BG_HAS_PENDING",
    "RUN_I_BG_IN_FLIGHT", "RUN_I_BG_PUBLISH_AT_NS", "RUN_I_COMP_LT_CALLS", "RUN_I_CUR_F", "RUN_I_CUR_FLAGS",
    "RUN_I_CUR_NOW_NS", "RUN_I_CUR_RC", "RUN_I_CUR_STAB", "RUN_I_FEED_CALLS", "RUN_I_LEN", "RUN_I_LOG_CAP",
    "RUN_I_OTPE_CALLS", "RUN_I_OUT_IDX", "RUN_I_POL_CHANGED_MASK", "RUN_I_PREV_NS", "RUN_I_PREV_RC", "RUN_I_REC_COUNT",
    "RUN_I_REC_FRAME_BASE", "RUN_I_RESUME_PHASE", "RUN_I_SKEL_CALLS", "RUN_I_SLIP_COUNT", "RUN_I_SLIP_EDGE_BASE",
    "RUN_I_SPINE_CALLS", "RUN_I_TR_COUNT", "RUN_I_TR_EMITTED",
    "TRACE_F64_COLS", "TRACE_I64_COLS",
    "step_chunk_njit",
]
