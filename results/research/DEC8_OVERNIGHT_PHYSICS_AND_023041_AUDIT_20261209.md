# Dec 8-9 Continuous Physics Overhaul, Auto-Mount Strap Handoff & `023041` Full-Session Audit (2026-12-09)

Permanent research, root-cause forensics, and verification report covering the Dec 8-9, 2026 five-workstream overhaul in the canonical Python reference (`shark_py/`, branched off `1ae7c78`): capture audit and harness blind-spot closure, continuous chest observability (retiring all Dec 8 timers and posture classifiers), continuous arm physics and close-to-chest physical limits, Auto-Mount arm-drift hardening with cross-day strap persistence and `18.5 s` guided choreography, full 44-minute `rec_2026-11-30_023041` episode forensics and Viewer Equalize speedup, combined Windows + DGX Spark verification, and the complete falsified `NO-GO` ledger.

---

## 1. Executive Summary & Scope

Live VR sessions recorded on Dec 8, 2026 (`134932`, `141406`, `133451`, `140054`) alongside a deep visual audit of `rec_2026-11-30_023041` Equalized at `0.0 s` exposed five coupled defects across chest stability, upper-arm heading recovery, Auto-Mount strap persistence, leg orientation fallback, and post-reset mounting composition. Every single defect was traced to raw physical kinematics first and reproduced across the pre-existing `33`-recording library before modifying production math.

**Key Outcomes (Verified in Integrated `shark_py/` Before 1-to-1 Kotlin Port):**
- **Harness & Capture Audit:** Closed three harness blind spots (`calibrated_mounting_mode`, `include_hands=True` in `calib_eval`, and unlabeled/narrowly masked events), added cross-machine `.ref.npz` content-hash lookup (`31/33` Windows HITs), fixed an unbounded `CubicSpline` pause-gap overshoot in the offline reference (`134932` & `001316`), extracted `11` fast `2-5 min` regression slices, and authored `64` new event labels (`E898..E961`).
- **Continuous Chest Stability (Zero Timers, Zero Posture Classifiers):** Replaced all brittle Dec 8 timers and classifiers with four continuous observability laws (rotational-leverage `HMD -> CHEST` variance, symmetric `1.5 s` uprightness EMA, shared `OTPE`/`BgRef` strap certainty + live motion wake-up + `> 30 s` pause split, and `C^1` confidence-and-error slew). Stationary-glance chest error dropped **`-51.0%`** on `023041` and **`-27.8%`** on `134932`; head-roll chest sawtooth dropped **`-54.5%`** live (and **`-75%`** in the offline `ref_v4_2` research candidate).
- **Continuous Arm Physics & Physical Limits:** Blocked uncorroborated `TinyOri` pulls on cold arms (`141406` `0-7 min` `L_UA` p95 **`55.96 -> 11.53 deg`**), replaced mid-slew quiet-window stalls with timer-free state-space target persistence (`141406` post-tap `R_UA` p95 **`15.53 -> 4.58 deg`**), isolated a dedicated pure-Ch1 exiting prior to unfreeze Ch2 bent-elbow calibration with **`0 B` net `_Arena` growth**, preserved exact **`0.0000 / 0.0000 deg`** hold on `085001`, and confirmed the close-to-chest shoulder-protraction residual (`~6.3 deg` p50 on `134932 RC=1`) as a physical limit after falsifying `6` mitigation families.
- **Auto-Mount Arm Drift, Cross-Day Strap Persistence & `18.5 s` Choreography:** Cut sub-minute Auto-Mount arm-drift blowups to **`0 / 36`** real controller captures, fixed the cold-boot `R_right` wipe bug (**`0 / 160`** wipes, **`0.00 cm`** corruption vs `62.5-87.5%` wiped prior), added dispersion-calibrated `3.5-sigma` Bayesian Rao-score saved-strap verification (**`0%`** false alarms, **`100%`** shift detection), cut post-Auto-Mount `BgRef` lockout from **`60 s` to `0 s`** (`0.000000 deg` pre-mount bleed), and proved a 4-phase **`18.5 s`** routine locking `9/9` mounts + `8/8` straps with physical `missingMotionHints`.
- **Full `023041` 44-Minute Audit & Replay Viewer Speedup:** Cataloged all **`65` primary + `29` secondary episodes** (`0` uncovered `>= 2.0 deg` windows), proving all `3` bugs are corpus-wide. Blocking uncorroborated leg `TinyOri` fallback and fixing post-reset `om_yaw_comp` double-counting cut `023041 Eq@0s` 9-slot MAE **`-24.4%`** (`3.41 -> 2.578 deg`), post-R1 `L_TH` **`8.98 -> 2.262 deg`**, and leg-cross `L_SH` **`7.84 -> 0.459 deg`**. Viewer Equalize now runs Stock in parallel (**`21.4 s`**, bit-exact, `0 s` user wait), cutting combined warm Equalize to **`81.7 s`** with `~800 MB` lower peak RAM.
- **Safety, Footprint & Independent Review:** Full DGX Spark `31/31` scan (`6,540,344` frames, `11.49 hr`, `ref_v4_1`), `27/27` `120 Hz` CMU SIL, `20/20` + `15/15` `calib-eval`, and Windows flagships verified `0` NaNs, `0` unexplained lockups, `<= 0.000609 mm` bone stretch, `_Arena = 6,800,277 B` / total `6,815,238 <= 6,815,744 B` (`506 B` headroom, `0 B` net growth), and fresh `Model: "pro"` **`APPROVE (0 P0 / 0 P1 / 0 P2)`**.

---

## 2. Capture Audit & Harness Blind-Spot Closure

### 2.1 Why Earlier Benchmarks Missed All Six Dec 8 Artifacts and `023041` Regressions

A full cross-check across the `33` pre-existing recordings in `sessions_highrate/` established that **none** of the Dec 8 live artifacts or `023041` leg/reset/chest failures were unique to Dec 8 captures. Every failure class already existed in earlier recordings and was masked by three concrete harness blind spots:

1. **Uncalibrated Cold-Mode Replays (`calibrated_mounting_mode = False`, `warm_start = False`, Pause Bit `25` Ignored):**
   - Standard Etalon/Spark replays ran uncalibrated without warm-started straps or native `HR_FLAG_PAUSE_TRACKING` playback. Keeping raw upper-arm `SVF4` edges `E6/E7` active (`svf_node_info[7, 8] = 150..1500`) completely masked cold `TinyOri` arm fallback across all `33` captures.
   - Enabling `calibrated_mounting_mode = True` immediately zeroed `svf_node_info[7, 8] = 0.0` on **`100%` (`14 / 14` arms)** across tested captures (`001316`, `231822`, `232252`, `031059`, `062454`, `023041`, `075537`). Pre-Wave-3 captures only nudged `0.00..+1.93 deg`, whereas post-Wave-3 mounted arm poses (`141406`) crossed the `+44..+56 deg` `maskZfirm` regime - showing both the `TinyOri` arm guard and promoting `141406` are necessary.
2. **`calib_eval` Disabled Hand Controllers (`include_hands = False, hands_have_rot = False`):**
   - `shark_py/calib_eval.py` never exercised 6-DoF hand-controller Auto-Mount. Turning on `include_hands = True, hands_have_rot = True` across the `19` existing mounting slices immediately reproduced `140054`-class `endDriftRad` blowups on **`5 / 11` existing controller captures**: `001316_mount` (`R_UA = -14.3 deg`), `231106_calib2` (`R_UA = +13.6 deg`, `35x` body drift `0.39 deg`), `074153_calib` (`L_UA = -11.6 deg`), `034031_calib` (`R_UA = +6.1 deg`), and `001800_setup` (`R_UA = -5.3 deg`). It also exposed that `100%` of short `24-56 s` Auto-Mounts (`11 / 19` overall) left `3..8` of `8` straps below `strap_gamma = 0.65`.
3. **Unlabeled Captures & Narrow Scoring Masks in `etalon/`:**
   - Six of `33` captures (`074153`, `023041`, `225832`, `001800`, `231822`, `001316`) had zero rows in `etalon/events.csv`, hiding `5 / 6` corpus stationary-glance chest wrong-way pulls (including `023041 [536.4..567.5 s]`, an exact twin of `134932`: `hipObs = 0%`, `gaze = 44.3 deg`, `+4.4 deg` worse than raw).
   - `m_side_gaze` scored only *while* `|HMD - CHEST| > 25 deg`, missing the poisoned `BgRef` flush arriving `0.40 s` after returning gaze forward.
   - `raw_arm_diagnostics` was informational-only outside `KPI_SPECS`; `events.csv` contained `0` arm-contraction, `0` arm-slew-completion, and `0` `leg_cross` labels (`103` physical leg-cross windows existed across `17` captures, `46` overlapping zero events), plus only `9 / 71` `safety_kneel` and `4 / 42` `recovery_knee_raise` labels.

### 2.2 Recording Audit, Infrastructure Fixes & New Regression Coverage

Auditing the `10` recent field captures confirmed `10 / 10` valid `SLIMEHR1` v1 binary sizing (`32 + N * 776 B`), `0` frame drops, `0` NaNs, and `0` PII hits (`SHARK-HRR-v1`, `T1..T9`). SteamVR-disconnect metadata mismatch (`nativeDevices[].connected: false` despite `99.43%` connected binary frames from a final `24.86 s` disconnect) occurred exclusively on `rec_2026-12-08_141406`.

| Capture | Duration / Frames | Role & Disposition |
|---|---:|---|
| `autocalib_mounting_2026-12-08_133451` | `36.3 s` / `5,840` | Clean `< 60 s` controller Auto-Mount control (`+0.17 / -0.25 deg` baseline) |
| `autocalib_mounting_2026-12-08_140054` | `52.9 s` / `8,614` | Primary Auto-Mount arm-drift regression (reproduced `+15.35 / -30.00 deg` runaway) |
| `autocalib_setup_2026-12-06_225542` | `91.6 s` / `14,881` | Cold unmounted First-Time Setup (`SOLVED`, `eye = 155.95 cm`, `8/8` green) |
| `rec_2026-12-08_134932` | `23.38 m` / `228,072` | Stationary glances, asymmetric sitting, `501.1 s` native bit-25 pause, Reset 3 Auto-Mount |
| `rec_2026-12-08_141406` | `74.62 m` / `727,809` | Dancing/social session; sliced canonically into `7` 1-based slices `_-01.._-07` with reconciled `nativeDevices` |
| `rec_2026-12-07_003517` | `67.42 m` / `655,159` | Optional long capture (`0` resets/gaps; `3` isolated stuck-packet accel spikes `143-244 m/s^2`, `94 s` ctrl idle) |

**Three Permanent Harness & Infrastructure Closures:**
1. **Cross-Machine `.ref.npz` Lookup (`tools/ref_cache_lookup.py`):** Windows NTFS `100 ns` vs Linux ext4 `1 ns` `mtime_ns` rounding caused `27 / 33` false Windows cache misses against DGX Spark `ref_v4_1` caches. A 3-tier lookup (`input_sig` -> SHA-256 `input_content_sig` -> verified legacy fallback) wired across `offline_pose_reconstructor.py`, `shark_replay_viewer.py`, `run_ref_spike_gate.py`, `ik_diag_utils.py`, and `slice_slimebin.py` restored **`31 / 33` Windows HITs in `0.27 s`** (with `30 / 30` tests PASS and unchanged `3e948006` hash).
2. **Offline Reference Pause-Gap `CubicSpline` Fix (Candidate `ref_v4_2` Component):** `offline_pose_reconstructor.py` previously interpolated `134932`'s `501 s` pause gap using unbounded `CubicSpline`, driving `bone_head_pos y -> 3.0813 m` and `stand_hmd_y -> 2.6605 m` (`forensic_reconstruct.py:classify_posture` also lacked `~bad_global` masking), which collapsed `rc=3` upright observability to `0%` and zeroed `rc=0..2` `m_ref_deg`. Replacing `CubicSpline` with shape-preserving `PchipInterpolator` and masking `~bad_global` restored `134932` completely (`stand_hmd_y = 1.6266 m`, `rc=3` upright `100% / 90.5%`, `u_min_eig = 10.9..143.4`, `m_ref = 5.4..6.5 deg`, verified as hash `f93c89d8`), fixed a `-66.5 cm` `CubicSpline` freeze overshoot on `001316` (`0.00675 deg` max yaw diff), and passed `34 / 34` unit tests.
3. **Fast Regression Slices & `64` New Event Labels (`E898..E961`):** Extracted **`11` targeted `2-5 min` regression slices** (`41.70 min` total vs `74+ min` raw sessions: `reg_141406_cold_tinyori_arms`, `reg_141406_arm_slew_freeze`, `reg_141406_dancing_closechest`, `reg_134932_asym_sit_standup`, `reg_134932_closechest_sidegaze`, `reg_134932_unpause_groundtruth`, `reg_023041_sidegaze_chest`, `reg_023041_legcross_shin`, `reg_031059_arm_slew_stall`, `reg_232252_closechest_sit`, `reg_230708_asym_sit`) and authored **`64` collision-free event labels (`E898..E961`)** covering stationary glances, asymmetric sitting/stand-up, leg-crossing, arm contraction, cold `TinyOri` arm starts, and mid-slew stalls.

---

## 3. Continuous Chest Stability

### 3.1 Physical Diagnosis & Rejection of Dec 8 Timers/Classifiers

Inspecting `134932` and its pre-existing corpus twin `023041 [536..568 s]` revealed why chest heading drifted worse than a raw IMU during stationary sideways glances and stalled for `8-69 s` after stand-up or unpause:
- **Post-glance `BgRef` flush:** While standing still and turning the head, a `~3 cm` anatomical error in the estimated neck pivot generates horizontal neck-pivot acceleration while true body translation velocity is near zero (`v_neck ~ 0.03-0.08 m/s`). Because `BgRef` weighted `HMD -> CHEST` purely by raw acceleration energy and correlation without accounting for rotational-to-translational leverage, stationary glances looked like high-confidence chest observations (`sig_ch = 1.73-3.21 deg`, `obs = 1-2` on `134932` Solves `#32-38`). The poisoned target sat queued while `bg_gaze_act` held fusion out, then slewed into the chest `0.40 s` after the user looked forward again.
- **Stand-up & post-unpause stalls:** Exiting `PAUSED_POSTURE` waited `7.7-11.9 s` (`33.3 s` on `031059`) for a sluggish `30 s` upright boxcar (`ring_up`) to clear. After unpausing (`134932 @ 1281.26 s`), `BgRef` fusion stalled `53.75 s` (`bg_delta` silent `69.31 s`) because body fusion waited on `TinyOri`'s `20 s` `5 Hz` ring warmup (`MIN_5HZ_FRAMES`), ignored already-GREEN `OTPE` strap precision, and blended pre-pause and post-pause history across `> 30 s` pauses.

Following `nikki`'s engineering pushback, **every brittle Dec 8 Category-B patch was discarded**: zero asymmetric chair-sit classifier, zero `2 s` stand-up override timer, zero `0.08 m` hard stationary cutoff, zero `20 -> 5 s` `TinyOri` warmup hack, and zero `POST_SIT_BURST` / `POST_UNPAUSE_BURST` calendar timers.

### 3.2 Four Continuous Observability Pillars (`0 B` `_Arena` Growth, `seam_abi.py` Untouched)

1. **Continuous Rotational-Leverage & Translational-SNR Chest Variance (`shark_py/shark/bg_reference_estimator.py`):**
   - Reuses the already-allocated free tail `trkBufB[67500:90000]` (`COM_VNECK_OFF = 67_500`, `COM_WCH_OFF = 75_000`, `COM_GAZE_OFF = 82_500`; **`0 B` Arena growth**) to store `25 Hz` `v_neck`, `3.0 Hz` filtered chest rate `w_ch`, and `wrap_rad(hmd_yaw - chest_yaw)`.
   - Computes dimensionless rotational-to-translational leverage over each `4 s` grid window:
     `v_den = max(rms(v_neck), 0.030 m/s)` and `rho = (0.030 * wh_rms + 0.030 * wc_rms) / v_den`.
   - **Smooth `CoM` attenuation:** `wl = (2.0 * o_cm[1]) / (1.0 + (rho / 0.15)^2)` (solo `CoM` gated on `rho < 0.18`), suppressing rhythmic head-roll `2x` `d_com` sawtooth while preserving full walking `CoM` weight (`rho ~ 0.02-0.06`).
   - **Drift-aware gaze-coupled `ich_equiv`:** Computes `sin2_gaze = mean(sin^2(wrap_rad(gaze_j - ed)))` relative to the window's own chest drift `ed` (so `> 20 deg` real chest drift during straight walking is never misclassified as sideways gaze), `sig_rot_deg = 5.0 * (rho / 0.20)^3`, `eta = (0.100 * (1.0 + 2.0 * sin2_gaze)) / v_den`, `sig_trans_deg = 4.0 * eta^2`, and algebraic variance addition `ich_equiv = 1.0 / (1.0 / max(ei, 1e-6) + (rf^2 * (sig_rot_deg^2 + sig_trans_deg^2)) / 871.2)` with observability threshold `CH_OBS_MIN_EQUIV = 5.0`. On `134932` Solves `#32-38`, stationary glances drop cleanly from `sig_ch = 1.73-3.21 deg` (`obs = 1-2`) to `5.09-9.48 deg` (`obs = 0-1`), while walking (`v_den ~ 0.3-0.8 m/s`) retains `sig_sys ~ 0.1-0.4 deg`.
2. **Shared Strap Certainty, Motion-Gated Pre-Warmup Wake-Up & `> 30 s` Pause Split (`auto_heading_recovery.py`, `bg_reference_estimator.py`, `replay_loop_kernel.py`):**
   - Unifies strap certainty continuously as `eff_me = max(bg_me, ot_me)` (passing online `OTPE` `GREEN && !SLIP` precision through existing C-ABI `fa[3..11]`, preserving slip revocation and parent-child shin gating).
   - Decouples pre-warmup `BgRef` body fusion from `TinyOri`'s `20 s` ring strictly while `RING5_N < MIN_5HZ_FRAMES` using `_live_motion_ok_ring25_njit` (`>= 12` upright ticks in the last `2 s`, horizontal chest RMS accel in `[0.20, 1.50] m/s^2`), keeping warm motionless standing at `0.000 deg` HOLD (`095834` `5.293 -> 0.000 deg`, `230708` `1.253 -> 0.009 deg`, `232252` `4.164 -> 0.550 deg` in standalone chest tests).
   - Splits `BgRef` segments across `> 30.0 s` native `RFLAG_PAUSE` gaps (decaying persistent prior by `exp(-dt_pause / STRAP_PRIOR_TAU_S)` while guarding `g_exit` with `if seg_t0[s] < t_next:` against double decay), updates `LAST_HMD_OFF_HEAD` at `5 Hz` (preserving it across unpause), and blocks uncorroborated `TinyOri` from dragging room-anchor `CHEST` (`k == 2 && abs(base_room) < 1e-9 -> hold_yaw`).
3. **Symmetric `1.5 s` Uprightness EMA (`auto_heading_recovery.py`):**
   - Replaces the `30 s` `ring_up` boxcar with a single symmetric exponential moving average (`tau = 1.5 s`, `exp(-0.04 / 1.5)` over `150` ticks = `6 s`), cutting `134932` stand-up release from `7.70 -> 4.20 s` (`standup1`) and `9.41 -> 1.21 s` (`standup2`) while keeping `230708 [6010..6128 s]` stretched-leg sitting at **`100.0% PAUSED_POSTURE`** (`0.000 deg` AH pull).
4. **Smooth `C^1` Confidence-and-Error Slew (`auto_heading_recovery.py`):**
   - Retires `POST_SIT_BURST` and `POST_UNPAUSE_BURST` in favor of smooth `smoothstep` slew curves: `BgRef` `rate_k = 0.50 + 1.25 * conf_k * mag_k * z_k` (`[0.50, 1.75] deg/s`; `0.50 deg/s` whenever `err <= 4 deg`, `sig >= 5 deg`, `z <= 2`, or `gaze_act`), and online `MHE` `rate_i = 0.50 + 1.00 * conf_i * mag_i` (`[0.50, 1.50] deg/s`), with same-sign conservation handoff preventing double-stepping.

**Lifecycle Hardening Carried Together:** Wired native `.slimebin` `bit 25` (`HR_FLAG_PAUSE_TRACKING`) via `EVT_PAUSE_CHANGE` across `replay_loop_kernel.py` / `replay_runner.py` / `ik_heading_manager.py`, added `--pose-disagreement-guard` CLI flag, preserved `AHR_U_HAS_WAIST` during non-upright bed hip-dropouts with live `_is_upright` exit guard, flushed `LiveSwapMonitor` rings on pause and `> 5.0 s` gaps while keeping `SW_I64_START_NS` monotonic (`1T == 3T` parity), and shared `resolve_meta_hand_conn` for SteamVR-disconnect hand fallback.

**Measured Chest-Stability Impact:**
- **`134932` live-twin:** Stationary-glance `ch_app_swing` **`-27.8%`** (`2.956 -> 2.133 deg`), wrong-way pull **`-29.6%`** (`0.829 -> 0.584 deg`), post-unpause `bg_fusion_active` delay **`53.75 -> 0.25 s`**, `bg_delta` first move **`69.31 -> 4.05 s`**, `CHEST` within `2 deg` of converged **`48.73 -> 23.72 s`** (`2.1x` faster).
- **`023041` twins & head-roll captures:** `[536..568 s]` glance error **`-38.1%`** standalone (`4.643 -> 2.874 deg`) and **`-51.0%`** integrated (`2.274 deg`); `[1500..1720 s]` sawtooth p95 **`-48.1%`** standalone / **`-54.5%`** integrated (`4.563 -> 2.076 deg`); `095834` head-roll `bgd_ptp10s_p95` **`-61.8%`** (`1.597 -> 0.610 deg`); `031027` **`-36.9%`** (`1.827 -> 1.152 deg`).

---

## 4. Continuous Arm Physics & Physical Limits

### 4.1 Three Shipped Pure-Physics Arm Fixes (`0 / 30` Regressions, `0 B` Net `_Arena` Growth)

1. **Block Uncorroborated `TinyOri` Cold Arm Flares (`auto_heading_recovery.py`):**
   - Upper arms attach via 3-DOF ball-and-socket shoulders and can rest at arbitrary angles, so orientation-only `TinyOri` cannot separate real arm yaw drift from normal arm posture without `SVF4` acceleration corroboration.
   - In `_compute_ori_fallback_safe`, arm slots (`k >= 7`) unconditionally return `hold_yaw`; in `fuse_unified_factor_graph_njit`, uncorroborated arms (`k >= 7 and not sev[k]`) keep `zpw[k] = 1.0` and skip relative `HIP -> UA` `TinyOri` edges while corroborated arms fuse normally.
   - **Result:** Eliminated the `141406` `0-7 min` cold-start left-arm flare (**`55.96 -> 11.53 deg`** p95, elbow `15.00 -> 3.74 cm`) and cut `R_UA` p95 **`13.12 -> 4.71 deg`**.
2. **State-Space Continuous Arm Target Persistence & Confidence-Scaled Slew (`auto_heading_recovery.py`):**
   - Previously, any `15 s` `BgRef` window with `o7/o8 == 0` or quiet-torso `obs[2] == 0` halted an already-anchored arm mid-unwind (`141406_s07`, `031059` `48.6 s` stall, `234953` `70.2 s` stall).
   - Replaced fixed TTL timers (`90 s`) and stop cliffs (`0.25 deg`) with continuous gyro-random-walk diffusion (`AHR_F64_LEN = 25`: `TPUB`, `VAR0 = max(bg_sig, 3.5)^2`): while coasting, `var_diff = q_arm^2 * dt_coast` (`q_arm = 0.70 deg/sqrt(s)`), `w_pers = sh2 / (sh2 + var_diff)` (`sig_half = 12.0 deg`), smoothly surviving transient quiet-torso `bg_obs9[2] == 0` while `bg_sig9[2] <= 15.0 deg` and cancelling cleanly (`NaN`) on reset, pause, sit, recenter, HMD off-head, arm disconnect, optical 6-DoF arm, or lost/diverged chest (`sig_ch > 15.0 deg` or `|psi_ch - applied[2]| > 35.0 deg`).
   - Paired with `C^1` confidence-and-innovation arm slew (`0.50 -> 1.75 deg/s`, `c_sig` over `[4.5, 10.0] deg`, `c_z` over `[2.0, 5.0]`), cutting `141406_s07 R_UA` `< 5 deg` unwind by **`-20.7 s`** (`255.4 -> 234.7 s`) and improving `234953 L_UA / R_UA` (`-0.95 / -0.42 deg`) and `062454 R_UA` (`-0.62 deg`).
3. **Isolated Pure-Ch1 Exiting Prior for Ch2 Bent-Elbow Calibration (`bg_reference_estimator.py`, `arm_acquisition.py`):**
   - Cross-channel calibration of personal hanging-arm twist `m_ua_eff` (Ch2) requires confident raised Ch1 observations (`ARM_CH2_SIG_CAL_MAX_DEG = 8.0 deg`). Previously, Pass 1 hardcoded `use_ep = False` and required `ab_ch1 >= 2` inside a single `300 s` window, freezing `m_ua_eff` on `232252` (`m_n = 1.0`, Pass-1 sigma jumping `7.57 -> 15.36 deg`).
   - Adding a dedicated pure-Ch1 circular posterior (`WK_LOG_P_EXIT_ARM_CH1` + metadata, `+2,932 B` reclaimed verbatim from `_unused_pad: 17,392 -> 14,460 B` for **`0 B` net `_Arena` growth**) keeps Ch2 calibration strictly isolated from Ch2 emissions (`0` self-feedback forever), diffuses the pure-Ch1 prior across `ab_ch1 == 0` windows while gating `m_ua_eff` updates on `ab_ch1 >= 1`, clears on `FULL`/`MOUNTING_ONLY` resets, hot-plug, and majority-swap windows, and clones into Guard B.
   - Across `15` clips (`30` arms): **`0 / 30` MAE or p95 regressions**, `0.0000 deg` max `CHEST` delta, and exact **`0.0000 / 0.0000 deg`** max `|applied|` on `085001` (`cal=F` and `cal=T`).

### 4.2 Confirmed Close-to-Chest Shoulder-Protraction Limit (`134932 RC=1` & `232252`)

Raw-signal dissection of `134932 RC=1` (`t = 375.7..664.1 s`) established two distinct facts:
1. Triple-tapping the chest tracker (`|ch - h_R| = 14.4..16.7 cm`) baked a **real `-9.29 deg` yaw error** into `R_UA` at Reset 1 (not `0 deg`).
2. Holding hands close against the chest with a reclined thorax (`chest_pitch_fwd = -7.3 deg` vs `-1.6 deg` in `RC=0`) shortened real elbow-to-hand distance by `~3-4 cm` (`d_eh = 0.362-0.374 m` vs standing `d_eff = 0.3959 m`). Because the rigid-shoulder model uses one scalar `d_eff` per `300 s` window, that contraction shifted the circle-sphere intersection an extra `~5.5 deg` negative (`RC=1` median residual `~6.3 deg` / p95 `8.5 deg`).

**Six independent mitigation families were tested and falsified (`TIER 4 NO-GO`):**
1. **`contraction_pull` bin rejection (`3.5 cm / 2.5 cm / 1.5 mm`):** `kmv` drifted into the cosine trough `d_min` on healthy low-excitation bins, starving `141406_LUA` (`43/49` solves rejected, G8 `81 -> 0%`) and `031059_LUA` (`100 -> 0%`).
2. **Forward-protraction 3D shift:** Because `elbow -> hand` points forward (`+0.215 m`), shifting the shoulder forward shortened predicted distance and worsened `134932 RC=1` from `-17.87 -> -27.56 deg`.
3. **Asymmetric `dd` priors:** Real `d_eh - d_eff` has both signs across sessions (`-4.3 cm` to `+1.9 cm`), blowing up `085001_RUA` (`+18.2 deg`) and `031059_RUA` (`+20.5 deg`).
4. **Cold Auto-Mount `m_ua_eff` init & single-hand curl SVD:** Blocked by carrying-angle convention mismatch, `20-48%` upper-arm soft-tissue lag (`Cutti 2005/2006`), `8-12 deg` false pulls on `085001`, and `0.0 s` strict curl-SVD coverage (`55-77 deg` false planes).
5. **Window-shared `WinMarg` & hierarchical `WinHier` (`VC4_Hier`):** `WinMarg` regressed `3-5` arms up to `+13.6 deg`; best `WinHier` still starved Ch2 across the `8.0 deg` cliff (`141406_s07 +2.29`, `232252 +2.53 deg`).
6. **Loosening Ch2 calibration gate (`7.5..9.0 deg` ramp):** Immediately broke `085001` exact zero-pull control (`0.00 -> 9.09 deg` on both `cal=F` and `cal=T`), confirming `8.0 deg` as a hard physical ceiling.

Closing the remaining `~6 deg` close-to-chest residual cleanly requires true 3D clavicle/thorax-pitch shoulder kinematics or an optional forearm IMU (`2-DOF` elbow hinge).

---

## 5. Auto-Mount Arm Drift, Cross-Day Strap Persistence & `18.5 s` Guided Choreography

### 5.1 Sub-Minute Auto-Mount Arm-Drift Fix (`0 / 36` Blowups)

In `140054` (and `5 / 11` earlier controller slices once `include_hands=True` was enabled), swinging arms early and tucking an elbow while clicking Stop produced a small start-to-end clavicle/posture shift. Because the open-chain arm gyro-drift penalty flattened out at large angles, Stage 3B dumped that shift into up to `30 deg` of fake arm gyro drift (`+15.35 / -30.00 deg` on `140054`) and baked it directly into the applied arm mount.

- **Shipped Physics Fix (`calib_unified_types.py`, `calib_unified_map_kernels.py`, `calib_unified_map.py`, `calib_mounting.py`):** Replaced the non-convex arm drift prior with strictly convex `Pseudo-Huber (d = 3.0)`, disabled arm gyro-drift spline fitting on `< 60 s` non-spliced Auto-Mount captures (where true IMU drift is `~1 deg`), and enforced physical duration-scaled drift-rate bounds (`15 dpm` arms / `45 dpm` body; spliced and full SysID runs exempted).
- **Verified Result (`36` real captures with `include_hands = True, hands_have_rot = True`):** **`0 / 36` blowups**. Every `< 60 s` Auto-Mount holds exact **`+0.000 / +0.000 deg`** arm end-drift (`133451`, `140054`, `120851`), while `> 60 s` captures drop cleanly inside physical drift bounds (`231106_calib2`: `+13.62 -> +4.52 deg`, `001316_mount`: `-14.28 -> -5.86 deg`, `225542`: `+3.02 / -3.37 deg`).

### 5.2 Four Cross-Day Strap Persistence & Handoff Bugs Fixed

Persistent straps appearing to "disappear and re-learn" across sessions came from four concrete bugs rather than physical unobservability:

| Bug | Root Cause | Shipped Fix | Verified Result |
|---|---|---|---|
| **A. Cold-Boot `R_right` Wipe** (`otpe.py`) | `OTPE.last_mnt_q4` snapshotted unmounted power-on tracker rotations at boot; Day-2 Auto-Mount transported canonical saved straps by random power-on VQF yaw (`dM`), wiping **`62.5-87.5%`** (`100-140/160`) and corrupting survivors by `21.5-57.6 deg` (`6.1-11.0 cm`). | `_mask_unmounted_slots` keeps `dM = I` until the session's first real mount/reset while preserving exact same-day room-turn (`+95 deg`) and mount (`+35 deg`) transport. | **`0 / 160` wipes**, **`0.000000 cm`** (`< 1e-12 m`) corruption across `20` random power-on yaw trials |
| **B. Zero Saved-Strap Fit Check** (`calib_unified_map.py`, `calib_mounting.py`) | Auto-Mount never checked whether saved straps matched today's `zpSVF4` accelerations (blindly keeping shifted straps on weak moves). | Exact data-only R5 `6x6` normal equations `(G_e, b_e, y2_e)` + lag-2 Bartlett empirical dispersion (`0.50` floor) + analytical `3.5-sigma` Bayesian Rao-score test (`evaluate_strap_prior_fit_report`), cold 1-step `6x6` Cholesky refit on mismatch, and preserving `REUSED_UNVERIFIED`/`COLD_UNOBSERVED` states. | **`0 / 48` (`0.0%`)** false alarms on unchanged straps; **`28 / 28` (`100%`)** `90 deg` wrap shifts & **`16 / 16` (`100%`)** `10 cm` axial shifts detected and refit |
| **C. Unconditional `EB_VER` Purgatory + Torso Starvation** (`otpe.py`) | `otpe_reset_mounting_or_full_njit` stripped `EB_VLOCK` and cleared `I_LOCKED_GREEN` even when Auto-Mount converged `8/8` straps (`sg = 0.69-0.96`), then gated torso `EB_VER` behind `MIN_EDGE_K_FROB = 4.0`. | One-shot `I_AUTOCAL_VERIFIED_MASK` (`OTPE_I64_LEN = 27`, `seam_abi.py` parity) promotes verified Auto-Mount straps directly to `EB_GREEN=True, EB_VER=False, EB_VLOCK=True` (post-GREEN 2-bout slip monitor stays live; manual Full Reset stays in verify mode) + torso `EB_VER` `||K||_F` gate lowered to `2.0`. | `133451` / `140054` / `044516` exit Auto-Mount with **`8 / 8` GREEN** immediately; ordinary walking unlocks torso verification cleanly |
| **D. `60 s` `BgRef` Post-Mount Lockout** (`bg_reference_estimator.py`) | `onMountingReset` wiped `BgRef` strap Grams without carrying over `OTPE`'s freshly verified strap certainty (`pend_me < 12.0`). | Clears `WKB_SEG_SLIP` on mount/full reset, anchors low-eig current-epoch local ridge solves on `WK_SNAP_FROZEN_ONLINE_U` (`STRAP_WARM_LAM = 150.0`) with pure data in `g_data`/`g_run`, and publishes `pend_me = max(me, 12.0)` (`12.0 < 16.0 < 40.0` -> zero circular `BgRef -> OTPE` feedback, `0 B` Arena growth). | Lockout **`60 s -> 0 s`** (`134932` Reset 3 `minEigBg = 12.0` at `+14.44 s`); `001619` spun-thigh pre-mount A/B bleed **`0.000000e+00 deg`** |

### 5.3 Proven `18.5 s` Guided Choreography & `missingMotionHints`

Per-edge audit across `22` real controller captures and `51` `sim_physical_imu` / `120 Hz` CMU MoCap runs proved why pure planar ski squats lock **`0 / 8`** straps: sagittal pitch about the lateral `X` axis places `u_x` (`up_x`/`uc_x`) in an exact kinematic nullspace (`100%` of weakest axes on `E0/E1/E4/E5`, `73-91%` on `E2/E3/E6/E7`).

**Proven 4-Phase `18.5 s` Routine (`R4_Optimal_18s_FullLock`):**
1. **`0.0 - 2.5 s` - Stand Still:** Calm upright neutral stance (`StandLock` vertical reference).
2. **`2.5 - 6.5 s` - Ski Squat + Torso Lean & Twist:** `1-2` ski squats or a forward bow paired with a gentle side lean and hip twist (excites `E0/E1` across all `3` axes).
3. **`6.5 - 12.0 s` - Bent-Elbow Arm Arcs & Curls:** Raise bent elbows (`70-130 deg`) outward toward a T-pose arc plus `1-2` hanging bicep curls without twisting wrists (locks `L_UA`/`R_UA` mounts, `E6/E7` straps, and `stance_dy` / `m_ua_eff` to `0.1-2.6 deg`).
4. **`12.0 - 18.5 s` - Short Room Walk With Turn & Knee Raise:** Walk `2-3 m` with a crisp `90-180 deg` turn and `1` quick knee lift per leg (excites lateral `u_x` on `E2..E5` and polishes leg mounts).

| Validation Suite | Body7 MAE / Max (deg) | Arm MAE (deg) | Conf / Arms | Min `strap_gamma` / `min_comp_g` | `u_hat` RMSE (cm) | Feedback Emitted |
|---|---:|---:|---:|---:|---:|---|
| `R0_Stand_Ski_15s` (planar baseline) | `1.30-1.49 / 1.96-3.49` | `17.0-91.7` | `7/9` / `False` | `0.000-0.121 / 0.000-0.003` | `10.70-11.51` | Torso + Leg + Arm hints |
| `R3_nikki_18s` (baseline routine) | `0.52-0.63 / 1.08-1.77` | `1.92-2.13` | **`9/9`** / **`True`** | `0.798-0.834 / 0.651-0.674` | `4.73-5.54` | `[]` (`ALL_CLEAR`) |
| **`R4_Optimal_18s_FullLock`** | **`1.34-2.19 / 2.55-3.49`** | **`1.69-1.77`** | **`9/9`** / **`True`** | **`0.910-0.920 / 0.703-0.765`** | **`3.14-3.20`** | `[]` (`ALL_CLEAR`) |
| `R4` + `18` Haar `SO(3)` & Role-Swap Torture | `0.35-1.72 / 0.66-3.62` | `1.02-2.57` | **`18/18` (`9/9`)** | `0.914-0.926 / 0.747-0.782` | `2.74-4.35` | `12/12` swaps exact (`SNR 57-61`) |
| `CMU_Stitch_B` (`19.7 s` real `120 Hz` MoCap) | `1.50-2.04 / 2.37-3.78` | `11-13` (CMU T-off) | **`9/9`** / **`True`** | `0.832-0.852 / 0.739-0.783` | `3.60-4.05` | `E6/E7` `1.68-2.74 cm` |
| `R4_Skip_*` (`Turns`/`Squat`/`Arms`/`Walk`/`Stand`) | Exact physical failure surfaced | - | - | Drops `< 0.35` on skipped axes | - | **`5 / 5`** exact physical `missingMotionHints` |

**Design Catch on `missingMotionHints` (`calib_mounting.py`):** `walk_fwd_samples` stayed at `126` from torso sway alone during `R4_Skip_Walk`, so walk/leg hints gate strictly on physical leg-strap convergence (`min_comp_gamma[2..5] < 0.35` or `strap_gamma[2..5] < 0.65`), filtering out non-IMU and `O_24` polarity-quarantined slots.

---

## 6. Full `023041` 44-Minute Audit & Replay Viewer Speedup

### 6.1 Sharded 44-Minute Episode Census (`EP001..EP065` + `29` Secondary)

Every `>= 2.0 deg` primary excursion (`CHEST`, `L_TH`, `R_TH`, `L_SH`, `R_SH`) and `>= 4.0 deg` secondary excursion (`HIP`, `WAIST`, `L_UA`, `R_UA`) across all `2,679.34 s` (`430,327` frames) of `rec_2026-11-30_023041` Equalized at `0.0 s` was dissected across `5` independent time slices (`0..536`, `536..1072`, `1072..1608`, `1608..2144`, `2144..2679 s`) with **`0` uncovered primary windows**:

| Classification | Episodes | Share | Dominant Mechanism |
|---|---:|---:|---|
| `genuine_physical_limit` | `23` | `35.4%` | Unobservable quiet standing, sitting, Kneel #1 (`1990..2124 s`), and Kneel #2 (`2288..2406 s`) gyro drift under clean `HOLD` + `R2` stance |
| `implementation_bug` | `19` | `29.2%` | Post-R1 `Event C` `om_yaw_comp` + `cal_edge_yaw` lock-in (`14` eps) & uncorroborated leg `TinyOri` fallback hijacks (`EP014/018/019/044/045/047`) |
| `algorithm_flaw` | `10` | `15.4%` | Dual `d_com` anti-phase chest sawtooth (`7` eps), in-place flex scatter (`EP012/013`), `CHEST` `TinyOri` handoff (`EP035`), `L_SH` leg-cross hijack (`EP057`, same Bug #1 path) |
| `clean_recovery` | `10` | `15.4%` | Textbook `SVF4 + BgRef` multi-slot walking/stepping recoveries |
| `reference_bug` | `3` | `4.6%` | Pure offline `ref_v4_1` `d_com` head-roll cliffs (`EP011`, `EP034 @ 1447 s`, `EP056 @ 2220 s` where live SHARK held `0.00 deg`) |
| **Total Primary (+ Secondary)** | **`65` (+`29`)** | **`100.0%`** | All `29` minor `2-4 deg` secondary excursions traced to the same mechanisms |

### 6.2 Three Corpus-Wide Bugs Uncovered & Resolved

None of the three bugs exposed by `023041` were single-recording quirks:

1. **Bug #1 - Uncorroborated Leg `TinyOri` Fallback Hijacks (`auto_heading_recovery.py`):**
   - *Mechanism & Corpus Scope:* Whenever a leg slot (`3 <= k <= 6`) had `svf_node_info[k] == 0` during a crouch (`R_TH @ 894 s`, `+8.95 deg` pull), leg-crossing (`L_SH @ 2246..2287 s`, `+8.48 deg` pull frozen across Kneel #2), or pre-kneel transition while `TinyOri` asserted `mzf = 1`, `_compute_ori_fallback_safe` pulled `online_deg[k]` away from `SVF4`/`BgRef` hold. Corpus scan found **`18` false pulls across `6 / 36` full replays** (`023041`, `231822`, `230708`, `072652`, `003453`, `095645`) and `9 / 9` `sni == 0` leg triggers on `023041 Eq@0s`.
   - *Fix & Impact:* `_compute_ori_fallback_safe` returns `hold_yaw` unconditionally for leg slots `3 <= k <= 6` when `!sev[k]`. On `023041 Eq@0s`, `L_SH [2240..2295 s]` MAE fell **`7.84 -> 0.459 deg`** (max `11.95 -> 1.179 deg`, swing `+7.41 -> 0.159 deg`) and `R_TH [890..900 s]` swing fell **`1.380 -> 0.008 deg`** (`885..920 s` max `9.04 -> 6.006 deg`).
2. **Bug #2 - Post-Reset `Event C` `om_yaw_comp` Double-Count / Stance Bake (`auto_heading_recovery.py`, `bg_reference_estimator.py`, `replay_loop_kernel.py`, `ik_heading_manager.py`, `replay_runner.py`):**
   - *Mechanism & Corpus Scope:* Downstream applied `eff_yaw = ahr.applied_deg + om_yaw_comp`, while `AHR`, `BgRef`, and `OTPE` solved in raw `R_adj` coordinates unaware of `om_yaw_comp` (and Equalize ran uncalibrated, letting `cal_edge_yaw` bake Reset #1's `-11.3 deg` duck-foot stance for `25 min`). Across the full corpus, this actively corrupted **`17 / 59` (`28.8%`) yaw resets across `6` normal unseeded replays** (`095834`, `230708`, `102938`, `105837`, `214714`, `031027`) and structurally exposed **`49 / 59` (`83.1%`)** resets whenever saved mounts are loaded (`39.0%` quiet-60s exact `2x` double-count).
   - *Fix & Impact:* Shifted `AHR` `SVF4` (`dch`, `cth`, `de[e]`) and `BgRef` fusion (`psi[0..6]`, keeping `bg_gaze` in world frame using `psi_ch_eff` and arms unshifted) by active `-om_yaw_comp`, subtracted `dyc_e` inside `BgRef` `_cal_edge_yaw_njit`, added race-free per-`rc` `_yc_rc`/`_yc_rad` ring, and set `calibrated_mounting_mode = True` when Equalize seeds mounts. `023041` post-R1 `L_TH` MAE fell **`8.98 -> 2.262 deg`** (end `+7.20 -> +0.323 deg`), `095834 rc9->10 HIP` fell **`4.81 -> 0.737 deg`**, and `102938`/`105837`/`230708` double-counts disappeared cleanly.
3. **Bug #3 - Dual `d_com` Head-Roll Chest Sawtooth (`18+ / 33` Captures) & Candidate Offline `ref_v4_2` Upgrade:**
   - *Mechanism & Corpus Scope:* Both offline `ref_v4_1` and live `BgRef` combined `4.2 Hz` `dch` with a `6.67x` over-weighted `[0.25, 0.90] Hz` `d_com` term (`3.33x` tighter Huber `delta = 0.15 vs 0.50` x `2.0x` `wl = 2.0 * icom`) on a stiff vertical neck stick. Slow standing head rolls (`~100-120 s` rhythm) drove `+-2 deg` waves in `14 / 33` references (up to `5.50 deg`), amplified `1.27x..1.99x` in `SHARK - Ref` by `BgRef`'s `~35-40 s` anti-phase lag.
   - *Live Fix (Merged):* Continuous rotational-leverage attenuation (Sec. 3.2) cut live `023041 [1500..1720 s]` chest sawtooth p95 **`-54.5%`** (`4.563 -> 2.076 deg`).
   - *Verified Offline-Reference Research Candidate (`ref_v4_2`, Kept Separate From Current `3e948006` Caches):* Removing `d_com` double-counting (`eff_d, eff_i, eff_r = dch, ich, rch`), scaling strictly the unary `HMD -> CHEST` precision in `L_m[2, 2]` by `1 / (1 + (rho_rot^2 / 0.45)^2)` across Pass 1 and Pass 2 (preserving pairwise `E0..E8`), and adding the missing `H0: constant` null test (`min(vsLin, vsConst) > 9`) in `offline_attachment.py:_blind_changes` (eliminating `8` false strap-shift splits including `023041 LEFT_SHIN @ 644.8 s` while keeping `100%` of real shifts) achieved **`-75%`** chest sawtooth reduction on `023041` (`2.00 -> 0.52 deg` p95, `2220 s` cliff **`-3.83 -> -0.47 deg`**, `-88%`), **`-46%`** on `001316`, **`-35%`** on `075537`, and **`-52%`** on `231106` (`0.000000 mm` stretch, `0` NaN). Pairing this with Sec. 2.2's `PchipInterpolator` pause-gap fix forms a clean optional `ref_v4_2` candidate upgrade (with tunable `rho0^2 = 0.45` vs `0.60` trading peak sawtooth suppression against slow-walk `CHEST obsYaw%`).

### 6.3 Replay Viewer Equalize Speedup & `numba_cache.py` CRLF Fix

Three stacked bottlenecks explained why warm `023041 Eq@0s` took `~110-152 s`: (1) non-replay file edits busted Viewer caches for both SHARK and Stock, (2) Stock ran sequentially *after* SHARK while executing unused SHARK front-end math and a slow Python loop, and (3) Windows CRLF vs Linux LF line endings caused isolated clones to miss main's shared Numba cache.

- **Shipped Fixes (`shark_py/numba_cache.py`, `replay_loop_kernel.py`, `replay_runner.py`, `tools/shark_replay_viewer.py`, `tools/shark_replay_viewer.html`):**
  - Normalized `\r\n` / `\r` -> `\n` prior to SHA-256 hashing and AST parsing in `numba_cache.py` (`100%` LF hash preservation + instant Windows CRLF hits).
  - Added `CFG_I_SHARK_EN = 12` Stock fast path (`1,302 -> 3` chunks), vectorized `prescan_ref_seeded_window`, scoped Viewer cache invalidation to replay-only and Stock-only files (`~0.5 s` hit on non-replay edits; Stock preserved across SHARK-only edits), added singleflight selective `.ref.npz` seed loading (`3.14 -> 0.34 s`), wired direct subsampled memmap reading (`-795..-849 MB` peak RAM, `np.array_equal` bit-exact), and launched SHARK (`3T`) + Stock concurrently.
- **Verified Integrated Timing (`023041 Eq@0s`, `430,327` frames, `554,261,208 B`):**
  - Parallel Stock Equalize: **`21.42 s`** (`100%` hidden behind SHARK = **`0 s` user wait**, bit-exact SHA-256 `81b048c2a4283e44af2be0b954cb5b952b242e249e0dc741e9be0cdbb91311a0`).
  - Combined warm SHARK + Stock Equalize E2E: **`81.66 s`** (`81.7 s`; down from `151.97 s` sequential baseline).

---

## 7. Combined Verification Scorecards

All five workstreams were integrated cleanly into one `shark_py/` workspace and verified across DGX Spark (`31/31` corpus + `141406` + `134932`) and Windows (flagship replays, `calib-eval`, `cmu-sil`, full unit/Tier-2/architecture/hygiene suites, and independent `Model: "pro"` review).

### 7.1 DGX Spark `31/31` Continuous 11-KPI Gate (`6,540,344` Frames, `11.49 hr`, `ref_v4_1` `3e948006`)

- **Runtime & Safety:** `31/31` instant `3e948006` `.ref.npz` HITs in `0.30 s`; full `31`-clip scan `305.5 s` (`5m 05s`, `18` pinned cores, `:8002` healthy). **`0` NaN** (live & ref), **`0` unexplained lockups**, **`0.000609 mm`** max live bone stretch (`0.000000 mm` ref), `1 == 1` pre-existing `074153` unmounted `rc=0` flip, `5 == 5` unexplained Top-1 (`065729` `1 -> 0`, `234658` `0 -> 1` ranking promotion).
- **Clip-Level Diff vs Pre-Overnight Dec 8 `ref_v4_1` Baseline (`31/31` identical cache):** `38 IMPROVED / 194 UNCHANGED / 85 TRADE-OFF / 70 REGRESSED` (flagships: `023041` **`42 IMPROVED / 1 REGRESSED`**, `234658` **`33 / 1`**, `001316` **`12 / 1`**).

| Metric | Dec 2 `v1` (`ref_v3_2`) | Dec 8 Pre-Overnight (`ref_v4_1`) | Integrated (`ref_v4_1`) | Delta vs Dec 8 | Notes |
|---|---:|---:|---:|---:|---|
| `kpi1_obs_yaw_mean_deg` | `8.761` | `8.843` | **`8.681`** | `-0.162` | Improved |
| `kpi1_obs_yaw_p95_deg` | `24.128` | `24.983` | **`24.060`** | `-0.923` | Improved |
| `kpi1_e_yaw_causal_p95_deg` | `34.421` | `32.392` | **`32.377`** | `-0.015` | Better aggregate (`072652` `+1.72`) |
| `kpi1_e_yaw_upright_p95_deg` | `32.430` | `34.784` | **`34.754`** | `-0.030` | Improved |
| `kpi4_e_strap_p95_cm` | `10.203` | `16.791` | **`16.622`** | `-0.169` | Improved |
| `kpi5_e_end_xyz_mean_cm` | `3.107` | `2.857` | **`2.715`** | `-0.142` | Improved |
| `kpi5_e_local_rot_mean_deg` | `3.054` | `3.091` | **`2.950`** | `-0.141` | Improved |
| `kpi5_pose_body_p95_deg` | `27.186` | `27.789` | **`27.096`** | `-0.692` | Improved |
| `kpi6_r_lock_yaw_pct` | `42.832` | `48.790` | **`50.242`** | `+1.452` | Improved aggregate |
| `kpi6_t_lock_yaw_p50_s` | `28.700` | `39.274` | **`31.793`** | `-7.481` | Improved aggregate |
| `kpi6_t_lock_yaw_p95_s` | `124.392` | `111.878` | **`81.902`** | **`-29.976`** | Major recovery speedup |
| `kpi6_t_lock_yaw_max_s` | `133.002` | `117.760` | `129.683` | `+11.923` | Trade-off (`072652` `50.4 -> 129.7 s`) |
| `kpi7_f_pull_gaze_ah_deg` | `4.392` | `4.643` | **`4.411`** | `-0.232` | Better aggregate (`065729`/`075537`/`095645` up) |
| `kpi7_f_pull_gaze_rate_dpm` | `30.000` | `30.000` | `46.107` | `+16.107` | Trade-off (`075537`) |
| `kpi7_f_pull_hold_app_deg` | `10.794` | `10.709` | **`10.604`** | `-0.105` | Improved |
| `kpi7_f_pull_qstand_ah_deg` | `0.328` | `2.927` | `4.718` | `+1.791` | Trade-off (`065729` `0.00 -> 4.72`) |
| `kpi7_target_zero_bleed` | `11 / 2910 f` | `3 / 1581 f` | `4 / 1934 f` | `+1 / +353 f` | `031027` `CHEST +590 f`, `072652` `L_TH -241 f` |
| `kpi11_unexplained_causal_yaw` | `1224` | `1019` | `1027` | `+8` | `-197` vs Dec 2 `v1` |

**Honest Per-Clip Trade-Offs on Spark `31/31`:**
- `065729`: `24 IMPROVED` (`obs_yaw_mean 5.70 -> 5.13`, `reset_delta_psi_max 30.30 -> 21.13`, `top1 1 -> 0`), traded against `qstand_ah 0.000 -> 4.718 deg` (`23.82 dpm`; per-slot audit confirmed `0.000 deg` on all `7` body/leg slots + `L_UA`, with `R_UA` optical controller convergence unmasked by `C^1` slew) and `gaze_ah 0.609 -> 2.621 deg`.
- `075537`: `31 IMPROVED` (`causal_p95 10.50 -> 8.40`, `high_omega_p95 18.30 -> 8.66`), traded against `gaze_rate_dpm 30.00 -> 46.11 dpm` and `gaze_ah 2.870 -> 4.411 deg`.
- `095645` (`61 s` quiet stand): `gaze_ah 1.149 -> 3.448 deg` (`rate 1.14 -> 3.42 dpm`).
- `031027`: `CHEST.max 17.67 -> 15.96`, traded against `CHEST target_zero_bleed` `1 / 1278 f -> 2 / 1868 f`.
- `072652`: `30 IMPROVED` (`L_TH bleed 303 -> 62 f`, `e_end_xyz_max 49.00 -> 47.53`), traded against `t_lock_max 50.42 -> 129.68 s`, `causal_p95 7.31 -> 9.03 deg`, `L_UA.mean 5.74 -> 7.67 deg`, `R_UA.mean -2.92 -> -7.07 deg`, and `HIP` bleed `0 -> 1` (`4` frames).

### 7.2 Full `74.6-min 141406` (Original Disconnected Metadata) & Clean `134932` (`f93c89d8` Ref)

| Capture & Metric | Prior Dec 8 (`twin`) | Integrated `default` | Integrated `twin` | Assessment |
|---|---:|---:|---:|---|
| **`141406`** `0-7 min` `L_UA` p95 (old flare `55.96`) | `11.53 deg` | `30.69 deg` (cold) | **`11.53 deg`** (`3.74 cm`) | Cold flare eliminated (`0` NaN, `0.000291 mm` stretch) |
| **`141406`** `62-73.6 min` `R_UA` p95 (post-tap `s07`) | `15.53 deg` | **`4.62 deg`** | **`4.58 deg`** | Major win (`< 5 deg` in `31.65 s`, `< 3 deg` in `35.58 s`) |
| **`141406`** Full `CHEST` / `R_UA` p50 / p95 | `0.84/3.27` \| `2.03/5.02` | - | **`0.81/3.01`** \| **`1.63/4.60`** | Improved |
| **`141406`** Full `L_UA` p50 / p95 | `1.91 / 10.93` | - | `4.29 / 10.93` | Mid-session (`13-40 min`) p50 trade-off; `p95` unchanged |
| **`134932`** Stationary-glance `ch_bgd_swing` | `3.47 deg` | **`2.72 deg`** | **`2.83 deg`** | Improved (`-0.64..-0.75 deg`) |
| **`134932`** Stand-up `PAUSED_POSTURE` release | `5.28 s` | **`3.79 s`** | **`3.79 s`** | Faster release (`-1.49 s`) |
| **`134932`** Post-unpause `bg_delta` delay / first solve | `10.64 s` / `23.73 s` | **`4.18 s`** / **`9.48 s`** | **`4.18 s`** / **`9.48 s`** | Faster recovery (`Seg3 CH p50 = 0.44 deg`) |
| **`134932`** Reset 3 Auto-Mount `BgRef` lockout | `60 s` (bug) | **`0 s`** (`+14.44 s`) | **`0 s`** (`+14.44 s`) | Fixed (`Seg3 pre-pause CH p50 = 0.87 deg`) |
| **`134932`** `RC=1` close-to-chest `R_UA` p50 / p95 | `app = -9.67` | `6.50 / 8.83 deg` | `6.30 / 8.48 deg` | Confirmed physical residual (`L_UA` clean `3.09 / 3.28`) |

### 7.3 Windows Flagships, Calibration, CMU SIL, Suites, Memory & Independent Pro Review

| Verification Gate | Status | Verified Metrics |
|---|---|---|
| **`023041 Eq@0s`** (Viewer 3T + parallel Stock) | **PASS (`81.66 s`)** | Stock `21.42 s` (`0 s` wait, SHA-256 `81b048c2...` bit-exact); 9-slot MAE **`3.41 -> 2.578 deg`**; `CHEST` glance `4.643 -> 2.274` (`-51.0%`), sawtooth `4.563 -> 2.076` (`-54.5%`); `L_TH` post-R1 `8.98 -> 2.262` (end `+0.323`); `L_SH` `2240..2295 s` `7.84 -> 0.459` (max `1.179`); `R_TH` `890..900 s` swing `1.380 -> 0.008 deg` |
| **`085001`** Zero-Pull Control (`cal=F` & `cal=T`) | **EXACT ZERO** | `L_UA / R_UA` max `|app| = 0.0000 / 0.0000 deg` on both `cal=F` and `cal=T`; `0` NaN, `0.000231 mm` stretch |
| **`001316`** Bicep-Curl & Lock Control | **PASS** | `R_lock = 100.0%`, `E_yaw(causal) p95 = 2.732 deg`, `R_UA min_app = -2.965 deg`, `L_UA max_app = +1.532 deg` |
| **`095834` / `232252` / `230708`** Controls | **PASS** | `095834`: `qStand = 0.000`, `rc9->10 HIP = 0.737 deg`; `232252`: `bleed = 0`, `qStand = 1.061 deg`; `230708`: stretched-leg sit `100.0% PAUSED_POSTURE` (`0.0042 deg` swing, `qStand = 0.802 deg`, `rc3->4 WAIST = 1.545 deg`) |
| **`calib-eval` + `include_hands=True` (`36` clips)** | **PASS (`0/36` blowups)** | `20/20` real (`0` FA/FR) + `15/15` synth (`max = 0.247 cm`); `0/36` arm-drift blowups (`133451` / `140054` `+0.000/+0.000 deg`, `225542` FTS `SOLVED 9/9 mount, 8/8 green`) |
| **`cmu-sil --full` (`120 Hz` MoCap)** | **PASS (`27/27`)** | **`0.000 mm`** max stretch across all `8` regimes (`12.38 s`, `228.4 MB` RSS) |
| **Python Test Suites (Full + Post-PR-Fix)** | **PASS** | Full pre-PR-fix suite: **`326 PASS / 5 EXPECTED`** pre-Kotlin-port `test_bgref_parity.py` golden diffs (`18/18` Tier 2 serial PASS, `0` non-parity failures). Post-PR-fix (`2 P1 + 4 P2 + 3` new tests): **`171 / 171`** fast suite PASS + **`71 / 71`** targeted suites PASS |
| **Hygiene, Architecture & `_Arena` Budget** | **PASS (`0 B` growth)** | `verify-clean`: `0` non-ASCII, `0` scratch, `torch=False`, `0` zombies; `check_architecture`: `0` cycles, `6/6` `@cfunc` seams, `85/85` anchors; `_Arena = 6,800,277 B` / total **`6,815,238 <= 6,815,744 B`** (`6.4995 MiB`, `506 B` headroom) |
| **Independent `Model: "pro"` Review** | **`APPROVE`** | 3-shard review caught `2 P1 + 4 P2` items (incl. `offline_pose_reconstructor.py` `ref_cache_lookup` wiring, `REUSED_UNVERIFIED`/`COLD_UNOBSERVED` strap preservation, IMU-only hints guard, `clear_arm_priors`/`live_swap` fixes); all fixed + verified by fresh Pro hunk re-review **`APPROVE (0 P0 / 0 P1 / 0 P2)`** |

---

## 8. Falsified `NO-GO` Ledger, Open Residuals & Kotlin Porting Notes

### 8.1 Rejected Mechanisms (Do Not Re-Attempt)

| Rejected Mechanism | Measured Failure Mode |
|---|---|
| **Category-B chest timers & posture classifiers** (`asym sit`, `2 s` stand-up override, `0.08 m` stationary cutoff, `20 -> 5 s` warmup hack, `POST_SIT_BURST` / `POST_UNPAUSE_BURST`) | Brittle regime tuning; asymmetric-sit classifier changed stand-up chest error by `< 0.05 deg`; hard stationary threshold leaked on tiny weight shifts. Retired cleanly for continuous observability. |
| **`contraction_pull` bin-rejection gate (`P0-2a`)** | Minimum-distance estimate drifted into cosine trough `d_min` on healthy low-excitation bins, starving `141406_LUA` (`43/49` solves rejected, G8 `81 -> 0%`) and `031059_LUA` (`100 -> 0%`). |
| **Forward-protraction 3D shift & asymmetric `dd` priors** | Forward shoulder shift shortened predicted reach and worsened `134932 RC=1` (`-17.87 -> -27.56 deg`); asymmetric `dd` priors blew up `085001` (`+18.2 deg`) and `031059` (`+20.5 deg`). |
| **Cold Auto-Mount `m_ua_eff` init & single-hand curl SVD** | Blocked by carrying-angle convention mismatch, `20-48%` upper-arm STA, `8-12 deg` false pulls on `085001`, and `0.0 s` strict curl-SVD coverage (`55-77 deg` false planes). |
| **Window-shared `WinMarg` & hierarchical `WinHier` (`VC4_Hier`)** | `WinMarg` regressed `3-5` arms up to `+13.6 deg`; best `WinHier` regressed `141406_s07` (`+2.29`) and `232252` (`+2.53`) at the Ch2 `8.0 deg` calibration cliff. |
| **Loosening Ch2 calibration gate (`7.5..9.0 deg` ramp)** | Immediately broke `085001` exact zero-pull control (`0.00 -> 9.09 deg` on both `cal=F` and `cal=T`) and regressed `031059 R_UA`; confirms `8.0 deg` as a hard physical ceiling. |
| **Pure planar ski squats for strap learning** | Leaves lateral strap position `u_x` in an exact kinematic nullspace (`0 / 8` straps lock across all planar ski captures). |
| **`walk_fwd_samples` as a walk-skip detector** | Stayed at `126` samples from torso sway alone when walking was completely skipped (`R4_Skip_Walk`); replaced by leg strap convergence (`min_comp_gamma` / `strap_gamma`). |

### 8.2 Open Residuals & Next-Wave Porting Notes

1. **Close-to-chest upper-arm contraction (`134932 RC=1` `~6.3 deg` p50 / `8.5 deg` p95; `232252`):** Confirmed physical observability limit of a rigid-shoulder box with one upper-arm IMU; future closure requires 3D thorax-pitch/clavicle protraction kinematics or an optional forearm IMU.
2. **`141406` `13-40 min` `L_UA` p50 trade-off (`1.91 -> 4.29 deg`, `p95` unchanged at `10.93 deg`):** Paired with the `55.96 -> 11.53 deg` cold-flare win and `15.53 -> 4.58 deg` post-tap `R_UA` win on the same recording.
3. **Localized `KPI-7` & `072652` trade-offs on Spark `31/31`:** `065729` `qstand` (`0 -> 4.72 deg`, pure `R_UA` controller convergence), `075537` `gaze_rate` (`30 -> 46.1 dpm`), `095645` `gaze_ah` (`1.15 -> 3.45 deg`), `031027` `CHEST` bleed (`+590` frames), and `072652` `t_lock_max` (`50.4 -> 129.7 s`) / arm mean.
4. **1-to-1 Kotlin Server Port (`SlimeVR-Server` `alpha/v1`) Readiness:** Porting the verified Python changes into `BackgroundReferenceEstimator.kt` (reusing `trkBufB[67500..89999]` and reclaiming `_unused_pad` for `0 B` Arena growth; verifying `< 8,000 B` HotSpot bytecode and `0` `Ref$*` boxes), `AutoHeadingRecovery.kt` (using non-negative `((idx % 750) + 750) % 750` modulo on ring indices), `OnlineTrackerPositionEstimator.kt`, `ContinuousMountingCalibrator.kt`, `UnifiedCalibrationSolver.kt`, `LiveSwapMonitor.kt`, and `IkHeadingManager.kt` - alongside the two server-only items (moving Auto-Mount Stop off the pose thread and latching "ever connected" in `HighRateRecorder` metadata) - will also align the `5` expected `test_bgref_parity.py` golden parity checks and expose `missingMotionHints` / `strapLockedCount` / `strapShiftedEdges` to the live UI.
