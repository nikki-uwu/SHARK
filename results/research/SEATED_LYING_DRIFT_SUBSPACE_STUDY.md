# Sitting & Lying Yaw-Drift Observability, 3D Sensor Bias, and Subspace Separation Study (`45 deg / 10 min` Runaway Recovery)

**Study Scope & Integrity:** Empirical investigation across `10` curated real high-rate recordings in `sessions_highrate/` (including long continuous sitting, reclining, sofa, kneeling, and bed/floor lying sessions up to `113.8 min`; reference reconstruction via [offline_pose_reconstructor.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/tools/offline_pose_reconstructor.py) and [forensic_reconstruct.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/tools/forensic_reconstruct.py); posture labels from [timeline_all.csv](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/etalon/timeline_all.csv)), `645` commercial-safe `120 Hz` CMU MoCap BVH clips ([MOCAP_PIPELINE_RECOVERED.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/data/MOCAP_PIPELINE_RECOVERED.md)), read-only audit of `SlimeVR-Server/` and VQF firmware, and `ICM-45686` hardware specifications ([page_018.md](file:///E:/Development/SlimeVR/ICM45686_datasheet/pages/page_018.md)). Every injected perturbation strictly modifies **pure yaw around world gravity (`+Y`)** (`R_inj = R_y(theta) * R_clean`, `a_inj = R_y(theta) * a_clean`), leaving pitch, roll, and gravity alignment untouched. Zero edits were made to `SlimeVR-Server/`.

---

## Executive Decision Summary

| Core Engineering Question | Verdict | Verified Quantitative Evidence |
|---|---|---|
| **1. Can causal online processing catch `45 deg / 10 min` runaway seated/lying drift (`<= 10 deg`) without breaking real sits or slow turns?** | **YES (GO)** | Standalone 2-stage breath-averaged `A1_abs_blk5_hdb` (`W=60s`, `5s` blocks, hard deadband `1.5 dpm`) cuts exact `600s` `45 deg` drift to **`7.1-9.7 deg` (`CHEST`, med `4.4-9.5`)**, **`8.7-9.8 deg` (`WAIST`)**, **`6.5-7.0 deg` (`R_TH`)**, and **`7.6-9.1 deg` worst-case all-torso correlated (`Corr45`)**, with **`3.08-3.57 deg` mean clean control harm** (`p90 = 6.44-7.74 deg`). Adding `3D b_pcb` RLS + static/walk separation (`3D_PCB_RLS_2comp`) slashes `Ctrl` sit/lie error to **`0.69 deg` (`p90=1.89`)** while keeping `4.5 dpm` residual at **`3.13-4.22 deg`**. |
| **2. Can naive frame-level medians or stock VQF rest-bias solve seated `CHEST` drift?** | **NO (Physics Trap Discovered)** | Chest breathing/sway velocity asymmetry (`corr(wy, wz) = +0.467` in `031027 calm_2m`) causes per-frame quiet gating (`|wxz|<1.5`) to chop breath cycles asymmetrically and fabricate **`-3.20` to `-6.52 dpm`** spurious yaw bias on zero-drift data; closed-loop frame `A1` leaves **`42.2-43.5 deg`** unrecovered on seated `CHEST`. Integrating over `5s` blocks first (`blk5`) cancels breath cycles. |
| **3. Where is the fundamental physical noise floor & slowest-turn confusion limit?** | **Hard limits quantified** | Clean zero-bias `90%` floor (`blk5`): **`2.4-3.5 dpm`** (pelvis/legs) and **`3.6-6.0 dpm`** (`CHEST`) over `60 s`; dropping to **`0.3-1.0 dpm`** (pelvis/legs) and **`1.7-2.0 dpm`** (`CHEST`) over `10 min`. Ultra-slow intentional turns (`30 deg / 120 s` = `15 dpm`) stay under single-IMU rate caps (`10.3 deg` false absorption in `A1_abs`), cut to **`7.08 deg`** by `STFT ratio_dc_post` veto or **`3.01 deg`** by neighbor-relative `A2_rel_parent` (which misses correlated drift `34.5 deg`). |
| **4. Does Nikki's own `ICM-45686` data already show constant bias in standing/sitting/lying?** | **Sub-`1 dpm` real drift exists; visible over `15-30m`, buried under `60s` noise** | Across `91` anchored `>=120s` bouts, real hardware drift is `median |rate| = 0.203 dpm`, `max = 2.291 dpm`. In `031027` `29.1m` sit, `SVF4` measures **`HIP -0.69`, `WAIST +0.58`, `CHEST +0.97 dpm`**, and breath-averaged `raw_blk5` independently recovers **`-0.602` (`SE 0.179`), `+0.379` (`SE 0.204`), `+0.571` (`SE 0.427`) dpm** (`raw_q15_frame` gets `-1.259 dpm` wrong sign). In `stand_talk`, gyro-only quiet `blk5` `60s` noise (`2.66-6.23 dpm p90`) hides `1-3 dpm`; `SVF4` anchors are required there. |
| **5. Can we learn 3D sensor bias `b_pcb` across orientation shifts & separate static vs. walking drift for `45..180 deg` downstream un-spin?** | **YES (`b_pcb` + `b_walk` 2-comp RLS)** | Stock 1D scalar `walk_SVF_only` fails when posture flips (`23.68 deg` on orthogonal bias) and **poisons clean `031027` sit by `+96.7` to `+142.8 deg`** if walking has motion-induced drift! **`joint_2comp_plus_online_3D`** cleanly separates `b_static = 3.10` (`true 3.0`) vs `b_walk = 3.10 dpm`, cutting `031027` `109.1 deg` (`148.8 deg CHEST`) to **`7.9 deg` (`8.2 deg CHEST`)** with **`0.5 deg`** error under pure walk drift. |
| **6. Offline processing with post-bout stand-up back-propagation?** | **YES (`2-5 deg` MAE)** | Pre-to-post `SVF4` linear interpolation (`sigma=4.7 deg` realistic end noise) yields **`2.73 deg` (sit) / `2.07 deg` (lie)** MAE on linear `4.5 dpm` drift and **`5.20 / 3.85 deg`** on nonlinear thermal ramps (`1.62-2.13 deg` on slow turns). Un-anchored offline non-causal `blk5_hdb` achieves `14.98 / 6.95 deg`. |
| **7. Zero-shot CMU MoCap neural classifier -> Nikki real sits/lies?** | **Conditional GO (`BreathCalm`) / NO-GO (`Pure`)** | Rigid CMU (`C_NN1_TCN_Pure`) fails zero-shot (`AUC=0.5209`) because MoCap actors rarely sit still; naive breathing (`TCN_Breath`) hits **`54.2%` `CHEST` Ctrl FPR**. **`C_NN1_TCN_BreathCalm`** (CMU + breathing + pose-grounded calm holds, `165,954` params) transfers zero-shot at **`AUC = 0.8653`** (`4.5vTurn = 0.9383`, vs Nikki in-domain `TinyMLP 0.8725`), cutting closed-loop `Ctrl` harm to **`2.04 deg`** (`CH45=16.59`, `Corr45=13.34`). |
| **8. Are controllers-on-knees a reliable seated anchor?** | **NO-GO** | `0%` connected in `043013`, `031027`, most of `230708`/`032604`; `0%` on lap in `072652`; even when near thighs in `065729`/`120851`, strict lap fraction is `0.1-22.5%` with `yaw_std = 6.15-70.57 deg`. |

---

## 1. Root Cause Physics: Why Stock Drift Compensation, `StayAligned`, and VQF Fail While Sitting or Lying

### 1.1 Exact 3D Sensor-Frame Projection Law (`b_pcb` vs. `1D` World Yaw)

In any 6-axis gravity-stabilized IMU fusion (VQF, Madgwick, Mahony), accelerometer feedback constrains pitch and roll relative to Earth gravity (`+Y_world = [0, 1, 0]^T`), leaving heading around `+Y_world` purely gyro-integrated. A physical MEMS gyroscope zero-rate bias vector `b_pcb = [bx, by, bz]^T` resides in the **sensor PCB frame**, not in world coordinates. Given PCB-to-world rotation `R_pcb(t) in SO(3)`, the instantaneous world-vertical yaw drift rate is the projection of `R_pcb(t) * b_pcb` onto `+Y_world`:

```text
psi_dot_drift(t) = y_hat_w^T * (R_pcb(t) * b_pcb)
                 = (R_pcb(t)^T * y_hat_w)^T * b_pcb
                 = g_pcb(t)^T * b_pcb
```

where `g_pcb(t)` is the second row of `R_pcb(t)` (world-up unit vector in PCB frame, invariant to yaw drift). We verified two exact invariants before all experiments:
1. **Coordinate identity across all `10` real captures:** Extracting `R_pcb` from native `.ref.npz` `imu_raw_rot` matches `pcb_local_rot * R_y(-m_ref_deg) * R_raw_row1` with **`max |diff| = 1.0e-7`** across every recording.
2. **Continuous `SO(3)` simulation check (`600 s` `Stand -> Sit -> Lie-Supine -> Lie-Side`, `b_pcb = [2.5, 3.5, -2.0] dpm`):** Integrating 3D gyro bias in an `SO(3)` gravity-tilt complementary loop (`kp_tilt = 1.5 rad/s`) produced `+29.276 deg` world yaw drift versus `+29.278 deg` from `integral g_pcb(t)^T b_pcb dt` (`max diff = 0.0028 deg`, `max tilt err = 0.0473 deg`).

**Crucial Observability Consequence (Mahony et al. 2008; Tedaldi et al. 2014; Kok et al. 2017):** From gravity alone (`dot` product invariance around `+Y_world`), a single stationary orientation `k` gives **only 1 linear equation** `g_pcb,k^T b_pcb = psi_dot_k`, leaving the 2D orthogonal subspace unobserved. Transitioning from standing to sitting (thighs pitch `~90 deg`, pelvis reclines up to `~65 deg`, torso reclines `~10-35 deg`) or lying supine/on-side rotates `g_pcb` onto orthogonal PCB axes. If bias lives on the PCB out-of-plane axis (`horiz_orth`), standing exhibits `~0 dpm` drift and lying suddenly develops `4.5 dpm` drift. Recovering all 3 components `[bx, by, bz]^T` requires `K >= 3` non-coplanar gravity attitudes (`rank([g_pcb,1 ... g_pcb,K]^T) = 3`).

### 1.2 Audit of Stock SlimeVR, VQF Firmware, and `ICM-45686`

Read-only inspection of `SlimeVR-Server/` and Spark/local firmware explains why all three existing layers fail during seated/lying VR sessions:

1. **Stock `TrackerResetsHandler` (`DriftCompensationConfig`):**
   - [DriftCompensationConfig.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/config/DriftCompensationConfig.kt#L5-L26) defines `enabled=false, prediction=false, amount=0.8f, maxResets=6`, but [TrackerResetsHandler.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerResetsHandler.kt#L126-L138) hardcodes `compensateDrift = false` (`line 127`, disabled since Stay Aligned PR `#1442`), and GUI components explicitly assign `allowDriftCompensation = false`.
   - Even if re-enabled, `calculateDrift` / `adjustToDrift` ([TrackerResetsHandler.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerResetsHandler.kt#L278-L287), [L611-L701](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerResetsHandler.kt#L611-L701), `DRIFT_COOLDOWN_MS = 50000L`) suffer three flaws: (i) they average 1D world-Y reset deltas (`getYawQuaternion`) rather than 3D `b_pcb`, so extrapolating across a posture change applies the wrong rate or sign; (ii) storing interval *totals* `driftQuats[i]` while dividing elapsed time by `totalDriftTime = sum(driftTimes)` under-scales predicted rate by `~N` for `N` equal intervals; (iii) manual reset posture error directly biases the slew estimate.
2. **Stock `StayAligned` & Custom `AutoHeadingRecovery`:**
   - [StayAligned.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/stayaligned/StayAligned.kt), [StayAlignedDefaults.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/stayaligned/StayAlignedDefaults.kt), and [RestDetector.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/stayaligned/trackers/RestDetector.kt) use a rotation-only detector (`maxRotation = 2.0 deg`, `enterRestTime = 1 s`, `enterMovingTime = 3 s`) with zero `b_pcb` tracking. Couch-resting legs lock to `lockedRotation`, while moving upper-body nodes pull toward `CenterYaw` at `0.15 deg/s` (`9 deg/min`, distorting asymmetric seated twists) or get zero correction in `UNKNOWN` poses (slouched/crossed/side-lying). [IkHeadingManager.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/IkHeadingManager.kt#L292) pauses stock `StayAligned` whenever `AutoHeadingRecovery` is operational.
   - [AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L110) enforces `UPRIGHT_FRAC_MIN = 0.45`, holding `0.00 deg` incremental correction during sitting/lying and rescuing only after standing up (`POST_SIT_RESCUE_WINDOW_S = 60.0 s`, `POST_SIT_BURST_SLEW_DEG_PER_S = 1.5 deg/s`, `POST_SIT_MIN_INFO = 340.0`).
   - [HighDisturbanceTrackerFilter.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/HighDisturbanceTrackerFilter.kt) is a zero-lag DOB-KF protecting bones against transient impacts/disturbances, not multi-minute DC gyro bias.
3. **Onboard VQF Rest-Bias Failure Under Chest Breathing & GCG (Laidig & Seel 2023):**
   - Upstream VQF (`restFilterTau = 0.5 s`, `restMinT = 1.5 s`, `restThGyr = 2.0 deg/s`, `restThAcc = 0.5 m/s^2`, `motionBiasEstEnabled = true`) and Spark VQF tuning (`restFilterTau = 2.565 s`, `restMinT = 1.832 s`, `restThGyr = 2.127 deg/s`, `restThAcc = 0.104 m/s^2`, `biasSigmaRest = 0.07 deg/s`) require continuous quiet dwell `restT >= restMinT` before updating 3D `bias` toward `restLastGyrLp`. In motion mode, vertical bias along gravity is strictly unobservable and weakly decayed via `biasVerticalForgettingFactor = 0.0001`.
   - Seated `CHEST`/`WAIST` nodes experience continuous `0.2-0.4 Hz` respiration, `~0.5-3 deg/s` precordial gyrocardiography (GCG, Tadi et al. 2017, *Scientific Reports*), and speech tremor. With long `restFilterTau = 2.565 s` (`f_c = 0.088 Hz`), breathing trips `restThAcc = 0.104 m/s^2` (`~10.6 mg`), starving `restDetected`; with shorter `restMinT` (`0.118 s` in local `jitingcat` where `motionBiasEstEnabled = false`), breathing turnaround pauses admit velocity-skewed `restLastGyrLp`. Meanwhile, couch-cushioned thighs lock to `restDetected = true`.
4. **`ICM-45686` Spec vs. Real Strapped Drift (`DS-000577 Rev 1.0`):**
   - [page_018.md](file:///E:/Development/SlimeVR/ICM45686_datasheet/pages/page_018.md) lists initial ZRO `+/-0.3 deg/s` (`+/-18 dpm`), board-level tempco `+/-0.005 deg/s/degC` (`+/-0.3 dpm/C`, Note 9 explicitly warning board design dependence), and noise `0.0038 deg/s/sqrt(Hz)` (`~1.9-2.2 deg/hr` = `0.032-0.037 dpm` lab Allan BI). Real strapped warm-up (`2-15 C` gradient), elastic PCB torque, and un-anchored turn-on residuals routinely produce `0.6-6 dpm` (`6-60 deg` in `10 min`, matching the user's friend's `45 deg / 10 min` observation).

---

## 2. Corpus, Track 0 Real Hardware Drift & Physical Noise Floor

### 2.1 Curated Real Corpus & Cache Integrity Findings

From the `21` recordings documented in [etalon/README.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/etalon/README.md) (`141-154 Hz` trackers logged at `~161-164 Hz`), we built `25 Hz` + native `>3 Hz` HF + `4.2 Hz zpSVF4` + `[0.25, 0.90] Hz CoM` caches across `10` sessions (`rec_2026-11-25_031027` `49.6m`, `rec_2026-11-23_230708` `113.8m`, `rec_2026-11-24_032604` `83.9m`, `rec_2026-11-25_072652` `62.2m`, `rec_2026-11-27_065729` `37.1m`, `rec_2026-11-27_031059` `16.4m`, `rec_2026-11-28_120851` `19.4m`, `rec_2026-11-25_043013` `3.9m`, `rec_2026-11-23_214714` `10.8m`, `rec_2026-11-26_231106` `12.6m`).

- **Timeline Integrity:** Reference `forensic_reconstruct` `is_sit_chair` misclassified side-lying in `065729` (`chest_y > 0.45`), so all posture slicing strictly uses human-verified [timeline_all.csv](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/etalon/timeline_all.csv) segments (bridging non-standing events <= `60 s` inside constant `seg_id`, never bridging walking/standing).
- **Ref-Artifact & Numerical Hygiene:** `is_clean_chunk` (`max_detrend <= 2.5 dpm` and `max_dy_step <= 1.0 deg`) rejected 4 `.ref.npz` wrap/slip artifacts, yielding **`28` clean `3..10 min` chunks (`21` sit, `7` lie; `11` exact `600 s` = `8` sit + `3` lie)** plus supplemental tests on `031059` (`56 s` sofa sit), kneeling (`1.7m`, `6.1m`), and full `11.9-29.1m` long bouts. Note also `120851` floor recline (`[698.5..894.8]` `196.3s` + `[911.3..1039.2]` `127.9s` separated by HIP dropout; one `23.8s` fragment `[1067.8..1091.6]` failed `is_clean_chunk`).
- **`arccos` Float32 Cache Bug Fixed:** During Track 0 / 3D PCB analysis, `arccos` on float32-cast `SO(3)` steps (`prepare_dataset.py`) was found to produce `+/-0.40 deg/s` numerical noise spikes on near-identical frames. Replacing with `atan2(0.5 * ||w||, 0.5 * (tr - 1))` (`safe_so3_log_vec`) in float64 eliminated this floor and matched `-d(yaw_drift_ref)/dt` to `0.001 dpm`.

### 2.2 Breathing-Cycle Velocity-Skewed Collider Bias & Real Hardware Drift

During `031027` calm chair sitting (`[1206..1326 s]` `2.0m` calm sit and full `[1086.5..2833.0 s]` `29.1m` sit), we uncovered a fundamental signal-processing pitfall on chest IMUs (`safe_so3_log_vec` verified):

| `031027` `CHEST` Window | Clean Mean `wy` (`dpm`) | `corr(wy, wz)` | Frame Median Clean (`dpm`) | Frame Quiet `q15` (`60-64%`, `dpm`) | Non-Quiet `~q15` (`dpm`) | `blk5` Clean Median (`dpm`) | `blk10` Clean Median (`dpm`) | Raw `q15` Frame (`dpm`) | Raw `blk5` (`dpm`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `calm_2m` (`1206..1326s`) | **`+0.233`** | `+0.467` | `-4.960` | **`-6.524`** | `+12.111` | `+1.028` | `+1.545` | `-5.576` | **`+1.996`** |
| `sit_29.1m` (`1086.5..2833s`) | **`-0.306`** | `+0.223` | `-2.707` | **`-3.197`** | `+4.495` | `-0.660` | `-0.371` | **`-2.231`** | **`+0.308` (`+0.571`*)** |

*\*`+0.571 dpm` when `blk5` gates whole blocks by `wxz_rms < 2.5 deg/s, acc_rms < 0.25 m/s^2, |wy| < 18 dpm` (`SE = 0.427 dpm`).*

**Mechanism:** Respiration has asymmetric phase velocities (slow exhalation/pause below `|wxz| < 1.5 deg/s`, brisk inhalation/recoil above `1.5 deg/s`) coupled with ribcage yaw-pitch-roll coupling (`corr(wy, wz) = +0.467`). Any **frame-level** median or per-frame quiet gate acts as a statistical collider, clipping positive halves of breath cycles and fabricating `-2.2` to `-6.5 dpm` fake DC bias (even flipping the sign of `031027` `CHEST`'s true `+0.97 dpm` drift to **`-1.259 dpm`** raw!). **Integrating/averaging `wy` across whole `5 s` (`blk5`) or `10 s` (`blk10`) blocks first** closes periodic cycles cleanly before gating/medianing.

**Real Nikki Baseline Hardware Drift (Track 0):**
- Across `91` anchored `>= 120 s` sit/lie node-bouts, actual hardware drift is small (`median |SVF4 rate| = 0.203 dpm`, `max = 2.291 dpm`):
  - `031027` (`29.1m` anchored sit): `SVF4` pre-to-post net drift = **`HIP -20.12 deg (-0.691 dpm)`**, **`WAIST +17.04 deg (+0.585 dpm)`**, **`CHEST +28.18 deg (+0.968 dpm)`**, `R_TH -3.11 deg (-0.107 dpm)`, `L_SH -6.83 deg (-0.235 dpm)`. Two-stage `raw_blk5` independently measures **`HIP -0.602` (`SE 0.179`)**, **`WAIST +0.379` (`SE 0.204`)**, **`CHEST +0.571` (`SE 0.427`)**, `R_TH -0.177`, `L_SH -0.146 dpm` (split-half `14.5m / 14.5m` on `CHEST`: `+0.993 / +0.615 dpm`).
  - `072652` (`11.9m` anchored lie): `SVF4` = `HIP +0.64`, `WAIST +0.34`, `CHEST +0.29`, `R_TH +0.06`, `L_SH +0.48 dpm`; `raw_blk5` measures `+0.803`, `+0.286`, `+0.346`, `+0.199`, `+1.162 dpm`.
  - `065729` (`16.8m` un-anchored end lie): `raw_blk5` measures `HIP +0.326` (`SE 0.30`), `WAIST +0.676` (`SE 0.35`), `CHEST +0.804` (`SE 0.61`), `R_TH +0.089` (`SE 0.15`).
  - `031059` (`16.4m` active walk/stand): full-session `SVF4` = `CHEST +11.78 deg (+0.719 dpm)`, `L_SH +9.51 deg (+0.581 dpm)`, `L_TH +0.460`, `WAIST +0.332`, `HIP +0.028 dpm`.
- Over `< 10 min` bouts, `raw_blk5` vs `SVF4` shows `MAE = 0.731 dpm, r = -0.051` because Nikki's real residual bias (`~0.2 dpm` median) lies below the single-bout standard error (`0.5-1.5 dpm`); over `15-30 min`, `SE` drops to `0.18-0.43 dpm` and sub-1 dpm drift becomes cleanly measurable.
- **3D `b_pcb` on real `imu_raw_rot`:** In multi-posture sessions (`031027`, `230708`, `032604`, `065729`), Nikki's real `||b3_svf||` is only `0.49-2.18 dpm` (`R^2_3d_over_zero = 0.002-0.090`), confirming real micro-motion dominates `60s` residuals (`2.1-7.0 dpm` RMSE); in `072652` (`||b3_svf|| = 1.22-3.25 dpm`, `R^2 = 0.126-0.288`) posture tilt variance captures minor PCB drift.

### 2.3 Empirical Zero-Bias Detection Floor (`deg/min`) by Posture & Body Node

Using clean detrended streams (`wxz < 2.5 deg/s, acc < 0.25 m/s^2, |wy| < 18 dpm`), Table 1 gives the exact minimum drift rate distinguishable above real human micro-sway:

| Posture | Metric (`blk5` quiet yield `q25%`) | `HIP` | `WAIST` | `CHEST` | `L_TH` | `R_TH` | `L_SH` | `R_SH` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`stand_talk`** (`n=6`) | `q25%` / `60s` `1-sig (p90)` | `37.4%` / `3.14 (2.66)` | `23.9%` / `4.05 (6.23)` | `19.7%` / `2.77 (5.57)` | `35.0%` / `2.48 (3.38)` | `24.2%` / `2.52 (4.53)` | `37.8%` / `1.85 (2.87)` | `27.0%` / `2.43 (4.50)` |
| **`walking`** (`n=21`) | `q25%` (gyro-only yield) | `0.6%` (`N/A`) | `0.0%` (`N/A`) | `0.0%` (`N/A`) | `0.0%` (`N/A`) | `0.0%` (`N/A`) | `0.0%` (`N/A`) | `0.0%` (`N/A`) |
| **`sit`** (`n=34`) | `q25%` / `5s 1-sig` | `50.4%` / `4.51` | `42.5%` / `5.04` | `30.9%` / `6.37` | `43.5%` / `4.48` | `47.6%` / `4.42` | `41.2%` / `4.74` | `44.0%` / `4.77` |
| **`sit`** (`n=34`) | `60s 1-sig (p90)` | `2.02 (2.78)` | `2.13 (3.09)` | **`3.48 (5.97)`** | `1.92 (2.42)` | `2.10 (2.59)` | `2.32 (3.50)` | `2.51 (3.36)` |
| **`sit`** (`n=34`) | **`10m 1-sig (p90)`** | **`0.28 (0.43)`** | **`0.47 (0.73)`** | **`1.12 (2.03)`** | **`0.38 (0.62)`** | **`0.29 (0.42)`** | **`0.36 (0.58)`** | `0.62 (1.03)` |
| **`lie`** (`n=8`) | `q25%` / `5s 1-sig` | `37.5%` / `3.55` | `39.2%` / `4.33` | `38.2%` / `5.73` | `50.0%` / `3.02` | `50.1%` / `2.90` | `25.5%` / `2.62` | `35.3%` / `2.68` |
| **`lie`** (`n=8`) | `60s 1-sig (p90)` | `1.50 (2.59)` | `2.26 (2.64)` | **`2.18 (3.61)`** | `1.15 (1.39)` | `0.87 (1.63)` | `0.80 (1.35)` | `0.98 (1.39)` |
| **`lie`** (`n=8`) | **`10m 1-sig (p90)`** | **`0.65 (0.94)`** | **`0.65 (1.02)`** | **`1.17 (1.67)`** | **`0.20 (0.31)`** | **`0.31 (0.47)`** | `0.42 (0.61)` | `0.47 (0.70)` |

---

## 3. Systematic 5-Subspace Benchmark (Causal Online & Non-Causal Offline)

### 3.1 Subspace A: Time-Domain Two-Stage Cycle-Averaged Quiet-Block DC Gyro Bias (`blk5`/`blk10`)

We evaluated `430,896` subspace runs across `W in {1..120 s}`, quiet gates, deadbands (`soft |m|-db` vs `hard_db` where `|m|>db` passes un-shrunk `m`), and 4 reference signals:
- **`A1_abs`:** world `wy` directly (catches both single-node and all-torso correlated `Corr45` drift).
- **`A2_rel_parent`:** `wy_i - median(wy_neighbors)` (immune to whole-body pivots at all speeds, blind to correlated torso drift).
- **`A2_rel_hmd`:** `wy_i - wy_HMD`. **Fails (`CH45 = 44.3-45.0 deg`)** because VR `HMD` constantly scans horizontally (`|wxz| < 2.5` overlap rare).
- **`A3_hybrid`:** `A1_abs` gated by `|wy_HMD_5s| < 15 dpm` OR active neighbor mismatch (halves `Ctrl` to `0.6-2.0 deg` at the cost of missing `18-24 deg` on `CH45` when head moves while seated).

**Table 2: Subspace A Causal ROC & Postural Breakdown (`W = 60 s`, `10-min` equiv deg across `28` chunks; Exact `600 s` `Sit/Lie` also shown)**

| Variant & Gate | `Ctrl` Mean (`p90`) `[Sit / Lie]` | `CH 1/2/4.5/8/Therm` (`deg`) | `WA45 / RTH45 / Mix` | `Corr45` (`deg`) | `Exact 600s` (`n=44`) `Ctrl -> CH45 / WA / RTH / Corr45` | `Turns` `30s / 60s / 120s` |
|---|---|---|---|---|---|---|
| `A1_abs_frame` (`wxz<1.5, q>=.35, db=0.5`) | `1.5 (4.7)` `[1.6 / 1.3]` | `10.1 / 18.8 / 40.2 / 70.0 / -` | `29.0 / 17.1 / -` | `30.2` | `1.42 -> 40.0 / 29.9 / 14.9 / 30.7` | `1.8 / 1.8 / 6.9` |
| **`A1_abs_blk5_hdb` (`wxz<3.5, q>=.25, db=2.0`)** | `4.29 (10.30)` `[4.77 / 2.86]` | `6.0 / 8.1 / 12.7 / 28.0 / 13.9` | `10.1 / 8.8 / 10.0` | **`10.5`** | `Sit: 2.49 -> 12.7 / Corr 10.2` \| `Lie: 3.12 -> 3.6` | `4.1 / 4.0 / 10.3` |
| **`A1_abs_blk5_hdb` (`wxz<2.5, q>=.15, db=1.5`)** | `5.11 (12.62)` `[5.17 / 4.94]` | `7.2 / 7.8 / 12.2 / 24.9 / 12.9` | `9.0 / 7.3 / 9.0` | **`9.7`** | **`3.57 -> 7.1 (med 4.4) / 8.7 / 6.5 / 7.6`** | `5.7 / 6.2 / 12.9` |
| `A1_abs_blk5_hdb` (`wxz<3.5, q>=.25, db=1.5`) | `4.80 (10.84)` `[5.07 / 4.00]` | `6.3 / 7.6 / 12.2 / 27.9 / 13.4` | `9.9 / 8.8 / 9.3` | `10.2` | **`3.08 (p90=6.44) -> 9.7 / 9.8 / 7.0 / 9.1`** | `4.5 / 4.5 / 10.8` |
| `A2_rel_parent_blk5_hdb` (`wxz<5.0, q>=.25, db=2.0`) | `4.04 (9.36)` `[4.12 / 3.81]` | `5.4 / 6.2 / 13.4 / 26.3 / 14.3` | `10.9 / 10.1 / 12.0` | `34.5` | `Sit: 3.12 -> 12.3` \| `Lie: 3.58 -> 8.3` | **`3.0 / 3.0 / 3.0`** |
| `A3_hybrid_blk5_hdb` (`wxz<3.5, q>=.15, db=1.5`) | **`2.04 (4.72)`** `[2.43 / 1.94]` | `7.5 / - / 18.0 / - / -` | `- / 19.7 / -` | `21.1` | `2.04 -> 18.0 (med 9.7) / 31.5 / 19.8 / 21.1` | `3.2 / 3.7 / 3.8` |
| **`Causal A1_blk5 + STFT r_post<=0.40 Veto`** (`q>=.25`) | `Sit 4.99 / Lie 3.25` | `Sit 15.8 / Lie 7.2` (`Therm 17.3/9.2`) | `-` | `15.7 / 14.4` | *(Torso3 slots `[0,1,2]`)* | **`3.8 / 3.7 / 7.1`** |
| **Offline `A1_abs_blk5_hdb` (`causal=False`)** | `Sit 4.87 / Lie 3.40` | `Sit 15.0 / Lie 7.0` (`Therm 15.3/7.0`) | `-` | `11.6 / 7.8` | `45 deg/10m ->` `11.8 med Sit / 4.8 med Lie` | `3.6 / 3.6 / 8.4` |
| **Offline Pre/Post Endpoint Linear Interp (MAE)** | **`Sit 3.13 / Lie 4.40`** | **`Sit 2.73 / Lie 2.07`** (`Therm 5.20/3.85`) | `-` | **`3.09 / 2.99`** | *(Simulated post-bout `SVF4` noise `sigma=4.7 deg`)* | **`2.1 / 1.6 / 1.6`** |

**Supplemental Real Bouts (`A1_abs_blk5_hdb`, `db=1.0`, un-scaled actual `deg`):**
- **Long Continuous Sits & Lies (`11.9 - 29.1 min`):** `065729` `16.8m` lie **`75.58 -> 0.83 deg`** (`CHEST`, `Corr45`: `HIP 6.39`, `WAIST 13.07`, `Ctrl CHEST 17.44`); `072652` `11.9m` lie **`53.47 -> 2.00 deg`** (`CHEST`, `Ctrl 3.21`); `031027` `29.1m` sit **`130.98 -> 31.36 deg`** (`CHEST`), **`15.84 deg` (`HIP`)**, **`19.50 deg` (`WAIST`)**, `Ctrl CHEST 11.54`; `230708` `16.3m` sit **`73.46 -> 28.10 deg`** (`CHEST`), **`4.01 deg` (`WAIST`)**, **`12.96 deg` (`HIP`)**, `Ctrl CHEST 4.61`.
- **Edge Cases (`031059` `56s` Sofa & Kneeling):** Short `56 s` sofa (`< 60s` window) leaves `4.20 -> 4.20 deg` untouched (`Ctrl 0.00`); active kneeling in `230708` (`1.7m`, `CH45` `7.68 -> 6.76 deg`, `WA45 1.53 deg`, `Ctrl 0.18-3.88 deg`) and `120851` (`6.1m`, `27.45 -> 27.45 deg`, `Ctrl R_TH 9.11 deg`) triggers too few quiet `blk5` windows (`q15=9-20%`).

### 3.2 Subspace B: Frequency / Spectrogram (`STFT` Band-Ratio & Cross-Coherence)

Converting `60 s` windows into frequency bands (`< 0.03 Hz` DC, `0.05-0.30 Hz` posture/breathing, `0.30-3.0 Hz` dynamic, `>= 3.0 Hz` HF) and Welch cross-coherence (`12 s` 50%-overlap) revealed a **spectral energy inversion**:
- **`4.5 dpm` (`0.075 deg/s`) drift vs. `ctrl_0` (`n=390` `CHEST` spectra each):** `dc_med` moves `2.6 -> 5.3 dpm`, `stft_snr` moves `0.40 -> 0.71`, **`ratio_dc_post = P_dc / (P_post + 1.0)` is `0.03 -> 0.05`**, and **`coh(wy, |wxz|)` is identical (`0.22` vs `0.22`)** because real seated breathing/fidgeting in `0.05-0.30 Hz` outweighs `0.075 deg/s` DC power by `20x`!
- **Slow Intentional Turns (`n=17` each):** `turn_20_60s` (`dc_med=29.2`, **`r_post=0.50`**), `turn_45_60s` (`dc_med=65.7`, **`r_post=2.68`**, `stft_snr=1.98`), `turn_45_30s` (`dc_med=81.2`, **`r_post=8.16`**), `turn_45_3s` (`dc_med=89.2`, `r_dyn=0.53`, `coh_par=0.90`).
- **Closed-loop Verdict:** Standalone spectral estimation `B_raw_dc` (`Ctrl=5.9`, `CH45=17.1`, `Corr45=15.7`) is strictly inferior to `blk5_hdb`, and adding strict `coh_wxz`/`p_post` gates (`B_dc_lowratio_hdb`, `B_stft_coh_strict`) rejects >95% of real sits (`CH45 = 44.4-45.0 deg`). **STFT's true role is a causal slow-turn veto (`r_post > 0.40`)** on `A1_abs_blk5_hdb`, cutting `30 deg / 120 s` false turn absorption (`10.26 -> 7.08 deg`).

### 3.3 Subspace C: Geometric Feature Space & LOSO-CV Classifiers (`5,570` Real `60s` Windows)

Evaluated strictly via **Leave-One-Recording-Out CV** across `3,800` drifted (`1.0, 2.0, 4.5, 8.0 dpm` single/multi/corr, linear + thermal) and `1,770` negative (`ctrl_0` + `turn_45_3s/30s/60s`, `turn_20_60s`, `turn_45_60s_nohmd`) `60 s` windows:

| Model (`LOSO-CV`) | `AUC All` | `4.5 vs Ctrl` | `4.5 vs Turns` | `Corr4.5` | `1.0 / 2.0 dpm` | `TPR@1% / @5% FPR` (`Prec`) | `10m Gate@5%` `Ctrl / Turn / CH4.5 / Corr4.5` |
|---|---:|---:|---:|---:|---:|---|---|
| `Single_abs_med` | `0.7204` | `0.8655` | **`0.5156`** | `0.7457` | `0.5599 / 0.5989` | `0.5% / 4.9%` (`50.0% / 68.4%`) | `8.77 / 44.94 / 20.67 / 19.20` (`db=2.5`) |
| `Single_snr_wy` | `0.7400` | `0.8113` | `0.7091` | `0.7921` | `0.5345 / 0.5726` | `1.5% / 30.5%` (`75.3% / 92.9%`) | `-` |
| `LogReg_SingleNode` (`19f`) | `0.8270` | `0.8190` | `0.8758` | `0.8580` | `0.7189 / 0.7466` | `4.6% / 32.3%` (`90.7% / 93.2%`) | `-` |
| `LogReg_AllIMU_NoHMD` (`21f`) | `0.8336` | `0.8399` | `0.8785` | `0.8466` | `0.7240 / 0.7546` | `2.0% / 31.8%` (`80.7% / 93.2%`) | `2.15 / 4.26 / 32.99 / 34.95` |
| **`Poly2_Full`** (deg-2 geom.) | **`0.8884`** | **`0.8925`** | **`0.9439`** | **`0.8987`** | **`0.7910 / 0.8261`** | `24.0% / 49.7%` (`98.1% / 95.6%`) | `2.89 / 2.53 / 26.84 / 28.12` |
| **`TinyMLP_Full`** (`23-32-16-1`) | `0.8725` | `0.8670` | **`0.9456`** | `0.8858` | `0.7728 / 0.7994` | **`29.8%` / `49.4%`** (`98.4% / 95.5%`) | `3.21 / 2.06 / 26.71 / 26.75` |

- **Top Predictive Physical Features:** Highest standardized logistic weights are **`band_ratio_dc_post` (`w=-2.48` rejects slow turns)**, **`log_drift_tilt_diff` (`w=+1.85`, `AUC=0.680`)**, `abs_med_wy_q` (`w=-1.68`, `AUC=0.720`), `med_wxz_q` (`w=+1.67`), and `rms_acc_hf3` (`w=+0.91`); highest single-feature AUCs are **`abs_rel_parent_dpm` (`0.7427`)**, **`subwin_med_iqr_rat` (`0.7401`)**, and **`snr_wy_q` (`0.7400`)**.
- **Limitation of Hard ML Gating:** Because a single `60 s` snapshot of `1.0-4.5 dpm` drift has `~49.7%` TPR at strict `5%` FPR against slow turns, hard snapshot gating discards half the integration time, leaving `~27-28 deg` residual at `4.5 dpm`.

### 3.4 Subspace D: Seated Micro-Motion `SVF4` Pockets & Wide Runaway Fence

1. **D1 - Seated/Lying `SVF4` Micro-Motion Pockets (`HMD p_neck <-> CHEST` + `[0.25, 0.90] Hz CoM`, and Spine `E8`):**
   - Clean `SVF4` pockets do occur during posture shifts/gestures, but remain sparse:
     - **Sit (`HMD <-> CHEST`):** **`5.56%`** (`ac>=0.15, inf>=20, r>=0.70`, MAE `5.9 deg`, bias `-0.2`), **`2.96%`** (`ac>=0.20, inf>=40, r>=0.80`, MAE `5.1`, bias `+0.1`), **`1.39%`** (`ac>=0.25, inf>=80, r>=0.88`, MAE `4.1`), **`0.52%`** at full Kotlin gate (`ac>=0.25, inf>=180, r>=0.90`, MAE `3.8`). Internal spine `E8` is `0.00-0.38%`.
     - **Lie (`HMD <-> CHEST`):** **`3.93%`** (MAE `6.0`, bias `+4.7`) down to **`0.27%`** (`inf>=180`, MAE `6.3`, bias `+6.4` from couch/neck cushion constraint).
     - **Causal closed-loop (`0.5 * diff` up to `1 deg/s`):** Sit `45 -> 21.9 deg` (`ac>=0.15`, `Ctrl=4.5`) or `28.4 deg` (`ac>=0.25, inf>=80`, `Ctrl=2.0`); Lie `29.3-31.3 deg` (`Ctrl=1.8-2.9`). Too sparse alone, safe as opportunistic reset at `ac>=0.25, inf>=80`.
2. **D2 - Wide Soft Anatomical Runaway Fence (`20 s` Sustained Hold, `0.25 deg/s` Slew):**
   - **Critical Pitfall Fixed (`R_hp_y`):** Requiring pelvis upright `R_hp_y > 0.65` completely disabled the torso consensus fence during comfortable chair sitting (`031027` `R_hp_y = 0.418`, `65 deg` recline; `065729` `R_hp_y = 0.497`, leaving `up_both = 0.00`), while `031027` clean `|CH - HP|` reached `p95 = 20.6 deg`.
   - Relaxing to seated pelvis tolerance **`R_hp_y > 0.35` & `R_ch_y > 0.50`** across all `n_ch = 16` (`n_ctrl = 48`) calibrated sit chunks: **`DB = 20 deg, hold = 20 s` gives `CtrlSit = 0.00 (p90=0.00, max=0.00 deg)`, `TurnNoHMD = 0.0 deg`**, capping single-limb runaway at `CH45 = 24.4 deg` (`DB=25`: `CtrlSit max = 0.00`, `CH45 = 26.8 deg`). Note why `CH45` averages `24-27 deg` on 3-10m chunks: `4.5 dpm` only crosses `20 deg` after `4.4 min`, so the fence acts strictly as an emergency upper ceiling on `>20-25 deg` single-tracker excursions.
   - `hmd_upright` (`CH/WA/HP` vs `HMD`, `DB=20..30, hold=20s`): catches `Corr45` (`22.3-28.8 deg`) with `CtrlSit = 0.52-1.51 deg`, but falsely pulls **`15.1-24.0 deg`** if a user twists `45 deg` in their chair while keeping their head facing forward (`turn_45_60s_nohmd`).

### 3.5 Subspace E: Controllers-on-Knees Empirical Availability Check

Across all `10` sessions (`54` sit/lie/kneel bouts): **`043013`, `031027`, and `214714` had `0.0%` controller connection** while sitting; `032604` had `0.0%` on-lap in all `31` sit/lie bouts; `072652` had `0.0%` on-lap in all sit/lie bouts (`100%` connected); `230708` had `0.0-5.1%` on-lap (`0.0-1.6%` strict, `yaw_std = 4.2-17.5 deg`) in `3/16` sit bouts (`0%` in the other `13`); `065729` reached `23.0%` (`9.8%` strict, `yaw_std = 6.15 / 26.67 deg`) in 1 sit and `32.2%` (`15.2%` strict) in 1 lie; `120851` floor lies had `15.2-46.5%` hand proximity with **`yaw_std = 30.0-70.6 deg`** (active hand use). **Verdict: `NO-GO`** as a general reliable anchor.

---

## 4. 3D PCB Bias (`b_pcb`) Under Posture Shifts & Static vs. Walk Slew Pre-Correction (`45..180 deg`)

### 4.1 3D `b_pcb = [bx, by, bz]` vs. `1D` World Prior Across `Stand -> Sit -> Lie-Supine -> Lie-Side`

Across `4` continuous multi-posture captures (`065729_seg0`, `072652_seg1`, `031027_seg0`, `032604_seg22_23`) plus the continuous `30.8m` 5-stage sequence `065729_stitched_5stage` (`Stand+Walk -> Sit -> Lie-Supine -> Lie-Side -> Return-to-Sit`, `CORE7`), we compared `Raw`, `1D_World_Prior` (learns single scalar `b_y` from upright stand/walk `SVF4` then subtracts forever), `1D_blk5_online` (resets 60s buffer when `g_pcb` tilts `> 20 deg`), `3D_PCB_RLS_blk5` (3-state RLS on quiet `blk5` only), **`3D_PCB_RLS_2comp` (5-state RLS `[bx, by, bz, b_walk, c_0]` separating static `b_pcb` from causal dynamic walk drift `a_rms > 0.55 m/s^2`, with `Cov_b_noise` Empirical-Bayes adaptive shrinkage)**, and `3D_PCB_RLS_SVF_noWalkSep` (ablation without `b_walk`):

**Table 3: Posture-Orientation Shift & Motion-Drift Ablation (`4.5 dpm`, `10-min` Equiv Residual Error `deg` Mean / `p90`)**

| Method | Isolated `Sit/Lie` `ctrl_0` | Isolated `Sit/Lie` `axial_stand` | Isolated `Sit/Lie` `horiz_orth` (`0` stand -> `4.5` lie) | Isolated `Sit/Lie` `diag_3d` | Isolated `Sit/Lie` `motion_walk_only` | Full-Session `Thighs` (`axial / horiz / diag`) | Full-Session Mag Sweep (`2.0 / 4.5 / 8.0 dpm`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `Raw` | `0.00 (0.00)` | `16.56 (36.44)` | `22.22 (40.23)` | `21.25 (36.22)` | `0.70 (1.85)` | `14.46 / 13.93 / 13.66` | `7.27 / 16.17 / 24.02` |
| `1D_World_Prior` (Stock idea) | `2.12 (5.43)` | **`25.47 (48.10)`** | **`23.68 (37.21)`** | `20.05 (52.76)` | **`14.39 (30.71)`** | **`23.15 / 16.17 / 17.19`** | `5.35 / 15.04 / 20.46` |
| `1D_blk5_online` (`reset>20 deg`) | `4.53 (15.23)` | `6.34 (15.36)` | `8.88 (24.76)` | `8.35 (21.45)` | `4.75 (14.47)` | `10.65 / 3.83 / 5.84` | `3.78 / 7.87 / 14.96` |
| `3D_PCB_RLS_blk5` (Gyro only) | `1.18 (2.87)` | `5.63 (12.82)` | `4.34 (9.97)` | `4.92 (10.56)` | `1.40 (3.60)` | `7.97 / 2.44 / 4.17` | `4.73 / 7.91 / 13.70` |
| **`3D_PCB_RLS_2comp` (Recommended)** | **`0.69 (1.89)`** | **`3.13 (7.42)`** | **`4.22 (10.06)`** | **`4.02 (7.56)`** | **`1.13 (3.26)`** | **`5.12 / 1.84 / 3.38`** | **`3.27 / 4.85 / 7.88`** |
| `3D_PCB_RLS_SVF_noWalkSep` | `0.59 (2.20)` | `2.66 (5.84)` | `3.96 (9.78)` | `3.61 (7.33)` | **`2.19 (6.06)`** | `2.44 / 1.99 / 2.40` | `-` |

**3D `||b_err||` Convergence as Posture Diversity Grows (`065729_stitched_5stage`, `4.5 dpm`):**
On `3D_PCB_RLS_2comp`, 3D PCB parameter error drops sequentially as orthogonal gravity poses arrive:
- `axial_stand`: `3.29 dpm` (stand) -> `2.19 dpm` (lie) -> **`2.02 dpm`** (end)
- `horiz_orth` (`0 dpm` while standing, invisible until lying!): `4.54 dpm` (stand) -> **`1.39 dpm`** (lie) -> **`1.38 dpm`** (end)
- `diag_3d`: `4.06 dpm` (stand) -> `1.98 dpm` (lie) -> **`1.89 dpm`** (end)

Notice why `1D_World_Prior` is actively harmful on thighs (`23.15` vs `Raw 14.46 deg`): sitting pitches the thighs `~90 deg`, so `1D_World_Prior` keeps subtracting the standing bias along an axis now orthogonal to gravity! Separating `b_walk` prevents motion-induced walking drift from poisoning clean sitting (`1.13` vs `14.39` `1D_World_Prior` and `2.19 deg` `noWalkSep`).

### 4.2 Walk-to-Sit Slew Learning & Downstream SteamVR Un-Spin (`45..180 deg`)

Evaluated across `6` long sessions (`031027_sit29m`, `230708_seg4_sit16m`, `230708_seg3_4_41m`, `032604_seg22_23_sitlie11m`, `065729_lie17m`, `072652_lie12m`) on `[HIP, WAIST, CHEST, R_TH]`, predicting and un-spinning `yaw_out = yaw_raw - theta_pred` solely on the downstream SteamVR output without feeding back into the tracking loop:

**Table 4: Actual Un-Scaled Target Bout End Residual Error (`MAE`) Across `6` Long Sessions (`10..29 min`) + Longest-Session Highlights (`Torso3`)**

| Method | All6 `ctrl_0` | All6 `const_4.5` | All6 `const_6.0` | All6 `walk_only_5.0` | All6 `comb_3+4` (`b_st` / `b_wk`) | All6 `turn_45_60s` | `031027_29m` `const_6.0` (`Raw 109.1` / `CH 148.8`) | `031027_29m` `walk_only_5.0` (`Raw 0.3`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `Raw` (No corr.) | `0.00 (0.0)` | `38.41 (19.9)` | `51.21 (26.6)` | `0.50 (0.24)` | `25.71 (13.4)` (`-/-`) | `0.00` | `109.1` (`CH 148.8`) | `0.3` |
| `walk_SVF_only` (1D walk reset slew) | **`14.22 (7.1)`** | `59.53 (30.0)` | `62.59 (31.3)` | **`66.94 (34.1)`** | **`65.13 (33.5)`** (`4.95 / 0.0`) | `14.22` | `24.7` | **`96.7`** (`CH 101.6` / `All4 113.5`) |
| `stand_talk_blk5_only` | `2.75 (1.4)` | `34.20 (17.6)` | `46.15 (23.7)` | `3.06 (1.55)` | `22.43 (11.6)` (`0.74 / 0.0`) | `2.75` | `98.8` | `9.4` |
| `stand_talk_SVF+blk5` | `4.51 (2.4)` | `15.56 (8.0)` | `19.31 (9.8)` | `4.91 (2.52)` | `12.81 (6.8)` (`2.10 / 0.0`) | `4.51` | `25.8` | `1.2` |
| `joint_2comp_pre` (Freeze in sit/lie) | **`0.63 (0.3)`** | `5.98 (3.0)` | `7.44 (3.65)` | `3.21 (2.52)` | `7.14 (4.0)` (`2.99 / 3.44`) | `0.63` | `14.3` | `1.5` |
| `stand_talk_blk5+online3D` (No SVF) | `1.06 (0.6)` | `11.67 (7.2)` | `14.56 (9.2)` | `0.96 (0.57)` | `8.73 (5.2)` (`- / -`) | `1.05` | `17.6` | `1.9` |
| **`joint_2comp_plus_online_3D`** | **`0.67 (0.3)`** | **`4.95 (2.58)`** | **`4.78 (2.55)`** | **`1.28 (0.86)`** | **`4.48 (2.4)`** (**`3.10 / 3.10`**) | **`0.55 (0.28)`** | **`7.9`** (**`CH 8.2`**) | **`0.5`** |

Additional long-session highlights (`joint_2comp_plus_online_3D`):
- `031027_sit29m` `combined_3_plus_4`: Raw `54.8 deg` (`CH 74.8`) -> `walk_SVF_only = 142.8 deg` (`All4 150.4`) vs **`joint_2comp_plus_online_3D = 4.7 deg` (`CH 2.6`)**!
- `230708_seg4_sit16m` `const_6.0`: Raw `91.6 deg` -> **`3.8 deg`**; `walk_only_5.0`: `walk_SVF_only = 47.0` vs **`0.0 deg`**.
- `065729_lie17m` `const_6.0` (note: axial upright bias projects weaker horizontally while lying, `Raw = 23.2` Torso3 / `55.7 CHEST`): `walk_SVF_only = 68.3` vs **`3.9 deg`** (`CH 4.4`); `walk_only_5.0`: `walk_SVF_only = 78.7` vs **`2.4 deg`**.

---

## 5. Neural Drift Separation Trained Purely on Commercial-Safe CMU MoCap -> Zero-Shot Nikki Evaluation

To test Nikki's question on whether a sequence model trained on MoCap with injected yaw drift transfers to real human sitting/lying, we built a strictly commercial-safe benchmark from `data/cmu_mocap/data/<001..144>/*.bvh` (dropping Frame-0 T-pose, holding out subjects `137..144` as `val`, zero LAFAN1/Bandai, zero Nikki recordings seen during training): **`645` clips (`4.38 h`: `458` train / `187` val; `261` sit/idle, `84` sit/lie/crouch pose, `218` locomotion, `82` other)** -> `8,280` `60 s` train windows, `2,070` `60 s` val windows, plus `851` unstitched `>=30 s` continuous val windows. Three simulation conditions were compared on `NVIDIA GB10` CUDA GPU:
1. **`Pure`:** rigid CMU kinematics + virtual IMU strap wobble, mount tilt, white noise (`0.05-0.12 deg/s`), smooth VQF tilt leak (`0.4-1.0 deg`).
2. **`Breath`:** `Pure` + `0.22-0.30 Hz` asymmetric respiratory chest pitch/roll micro-sway.
3. **`BreathCalm`:** `Breath` + `50%` CMU-pose-grounded calm holds (real CMU sit/idle frames modulated by `0.04-0.18 Hz` seated micro-sway).

Architectures: **`C_NN1` (`CausalDriftTCN`, `165,954` params)**, an exact sign-equivariant multi-scale dilated causal 1D-TCN (`5 Hz`, `11` channels, dilations `1,2,4,8,16,32`) outputting `(p_drift, signed_rate_dpm)`; **`C_NN2` (`GeoMLPNet`, `3,777` params)** and **`C_CMU_Poly2`** on the 23 `FEAT_NAMES`.

**Table 5: Held-Out CMU Val & 100% Zero-Shot Transfer to Nikki's `28` Real Chunks (`5,570` Windows + Full `10-min` Closed-Loop)**

| Model (Training Source) | CMU Val `AUC` (`4.5vC / 4.5vT`) | Nikki `AUC All` (`Sit / Lie`) | Nikki `4.5vC / 4.5vT / Corr4.5` | Nikki `TPR@1% / @5%` (`CMU_FPR5 Ctrl / CH FPR`) | `10-min` `Ctrl (p90)` | `10-min` `CH45 / Corr45` | `Turns` `30/60/120s` |
|---|---|---|---|---|---|---|---|
| `Physics A1_abs_blk5_hdb (wxz<3.5)` | `-` | `-` | `-` | `-` | `4.29 (10.30)` | **`12.69 / 10.52`** | `4.0 / 4.0 / 10.3` |
| `Nikki_LOSO_Poly2_Full` (In-dom.) | `-` | **`0.8884`** (`0.886/0.894`) | `0.893 / 0.944 / 0.899` | `24.0% / 49.7%` (`-`) | `1.34 (3.72)` | `19.37 / 20.87` | `2.0 / 1.8 / 5.1` |
| `Nikki_LOSO_TinyMLP_Full` (In-dom.) | `-` | `0.8725` (`0.874/0.865`) | `0.867 / 0.946 / 0.886` | `29.8% / 49.4%` (`-`) | `1.82 (4.66)` | `21.26 / 18.82` | `1.9 / 2.0 / 3.8` |
| `C_NN1_TCN_Pure` (CMU zero-shot) | `0.6406` (`0.512/0.684`) | `0.5209` (`0.516/0.549`) | `0.506 / 0.469 / 0.564` | `0.8% / 5.3%` (`0.9% / 0.3%`) | `0.39 (1.15)` | `44.58 / 43.95` | `0.3 / 0.3 / 0.5` |
| `C_NN1_TCN_Breath` (CMU zero-shot) | `0.6770` (`0.507/0.733`) | `0.6518` (`0.675/0.544`) | `0.504 / 0.882 / 0.647` | `2.0% / 8.8%` (**`35.8% / 54.2%`**) | `2.71 (8.37)` | `25.13 / 28.98` | `3.4 / 3.2 / 6.2` |
| **`C_NN1_TCN_BreathCalm` (+ `blk5` med)** | **`0.8955`** (`0.818/0.935`) | **`0.8653`** (`0.867/0.863`) | **`0.863 / 0.938 / 0.889`** | **`28.7% / 50.5%`** (`16.5% / 30.5%`) | **`2.04 (5.39)`** | **`16.59 / 13.34`** | **`2.4 / 3.5 / 9.0`** |
| `C_NN1_TCN_BreathCalm` (`@nkfpr5`) | `(same model)` | `0.8653` | `(same)` | `28.7% / 50.5%` | `0.99 (3.31)` | `22.11 / 17.87` | `1.5 / 2.2 / 7.0` |
| `C_NN1_TCN_BreathCalm_Reg` (NN rate) | `(same model)` | `(rateMAE=2.42)` | `-` | `-` | `1.47 (4.09)` | `28.83 / 24.87` | `2.1 / 2.7 / 4.6` |
| `C_NN2_GeoMLP_BreathCalm` | `0.8867` (`0.835/0.909`) | `0.7736` (`0.785/0.722`) | `0.747 / 0.889 / 0.823` | `9.3% / 25.3%` (`28.5% / 25.8%`) | `3.00 (7.57)` | `19.27 / 14.31` | `3.5 / 4.1 / 13.0` |
| `C_CMU_Poly2_BreathCalm` (`@nkfpr5`) | `0.8769` (`0.810/0.910`) | `0.8141` (`0.831/0.779`) | `0.806 / 0.852 / 0.833` | `17.5% / 35.5%` (`0.4% / 1.3%` `@cmu`) | `0.87 (2.20)` | `33.33 / 27.99` | `1.0 / 1.0 / 5.6` |

**Three Clear Scientific Insights from the MoCap Experiment:**
1. **Why raw CMU fails (`0.5209`):** Real CMU actors move continually (`med_wxz ~ 5-15 deg/s`), drowning `4.5 dpm` (`0.075 deg/s`) drift. Un-calibrated breathing alone (`TCN_Breath`) rejects turns (`0.8822`) but over-fires on `54.2%` of real quiet `CHEST` sits (`sim-to-real` mismatch).
2. **Sequence TCN generalizes better than hand-engineered HF features:** Adding CMU-pose calm holds yields `TCN_BreathCalm` zero-shot **`AUC = 0.8653`** (just `-0.030` below CMU val `0.8955`, matching in-domain `TinyMLP 0.8725`), whereas `GeoMLP` drops `-0.113` (`0.8867 -> 0.7736`) because raw `a_rms` and `>3 Hz` HF differ between virtual strap physics and `ICM-45686`.
3. **Gate vs. Rate Estimator:** TCN's learned probability gate (`@cmufpr5`) cuts clean control harm in half (`4.29 -> 2.04 deg`) and reduces `30/60s` turn pull (`2.4/3.5 deg`), while physics `blk5` supplies a less-shrunk rate estimate (`CH45 16.59` vs learned regressor `28.83 deg`). Note that on active `val30sPureCont` MoCap, `TCN_BreathCalm` returns `AUC = 0.470` (it activates only when calm intervals exist, as intended).

---

## 6. Recommended Architecture (Offline & Online Production Path)

### 6.1 Offline Reconstruction Architecture (Post-Capture Solver)
1. **Anchored Intervals (`SVF4` Stand/Walk Endpoints Before & After Sit/Lie):** Retain pre-to-post endpoint anchoring (`~2-4 deg` MAE everywhere; `3.85-5.20 deg` even under strong thermal ramps).
2. **Thermal-Aware Intra-Bout Refinement:** Fit 3D PCB RLS (`[bx, by, bz]`) + non-causal `blk5` (`W=60s`, `tau_wxz=3.5, tau_acc=0.35`, `hard_db=1.5`) constrained to match the endpoint delta where anchors exist, or stand alone when a session ends while still seated/lying (`065729` `16.8m` lie: `75.58 -> 0.83 deg`).
3. **Mandatory Numerical Hygiene:** Always extract angular velocity using `atan2(0.5*||w||, 0.5*(tr-1))` in float64 rather than float32 `arccos`, and integrate `5 s` breath-cycle blocks before gating.

### 6.2 Online Causal Architecture (Downstream SteamVR Pre-Correction, Zero Feedback Loop)
1. **Unified 5-State Causal 3D PCB RLS per Tracker (`[bx, by, bz, b_walk, c_0]`):**
   - Track `g_pcb(t) = row_1(R_pcb(t))` directly from raw IMU quaternion `imu_raw_rot` (world-up in PCB coordinates).
   - Feed **`5 s` whole-block cycle-averaged yaw rates (`blk5`)** when stationary (`~dyn_5s`, `wxz_rms < 3.0 deg/s`, `acc_rms < 0.30 m/s^2`, `tilt_excursion < 10 deg`, `|wy| < 18 dpm`), Huber-weighted (`delta = 3.5 dpm`) and **vetoed against slow whole-body turns** (`STFT ratio_dc_post <= 0.40` or optional `CausalDriftTCN` gate).
   - Feed **`SVF4` heading anchors** continuously during standing/walking (`sigma_svf = 2.0 deg`), integrating `phi_pcb = integral g_pcb dt` and `phi_walk = integral I(a_rms > 0.55) dt` with Schur-complement marginalization of `c_0` across resets.
   - Apply **Cramer-Rao Wiener Empirical-Bayes shrinkage** (`db_eff = max(0.6, 1.2 * sigma_r)` dpm from `Cov_b_noise`) on `rate_pred(t) = g_pcb(t)^T b_hat_pcb`, integrating `theta_pred(t)` solely onto downstream output `yaw_out = yaw_raw - theta_pred`.
2. **Wide Soft Torso Consensus Safety Rail (`DB = 20-25 deg`, `hold = 20 s`):** Active when seated upright/reclined (`R_hp_y > 0.35` & `R_ch_y > 0.50`) as a `0.00 deg` zero-harm emergency clamp capping runaway single-tracker divergence (`45..180 deg`) if a sensor suffers sudden step-offset or un-observed orientation drift.

---

## 7. Verified Code & Literature References

- **SlimeVR Server (Inspected Read-Only):** [TrackerResetsHandler.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerResetsHandler.kt), [DriftCompensationConfig.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/config/DriftCompensationConfig.kt), [StayAligned.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/stayaligned/StayAligned.kt), [StayAlignedDefaults.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/stayaligned/StayAlignedDefaults.kt), [RestDetector.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/stayaligned/trackers/RestDetector.kt), [AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt), [HighDisturbanceTrackerFilter.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/HighDisturbanceTrackerFilter.kt), [IkHeadingManager.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/IkHeadingManager.kt).
- **Tools, Reference Corpus & Datasheet:** [offline_pose_reconstructor.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/tools/offline_pose_reconstructor.py), [forensic_reconstruct.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/tools/forensic_reconstruct.py), [sim_physical_imu.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/tools/sim_physical_imu.py), [build_cmu_mocap_npz.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/tools/build_cmu_mocap_npz.py), [read_highrate_rec.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/tools/read_highrate_rec.py), [etalon/README.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/etalon/README.md), [MOCAP_PIPELINE_RECOVERED.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/data/MOCAP_PIPELINE_RECOVERED.md), [ICM-45686 Datasheet p.18](file:///E:/Development/SlimeVR/ICM45686_datasheet/pages/page_018.md).
- **External Literature:**
  1. D. Laidig & T. Seel (2023), *"VQF: Highly Accurate IMU Orientation Estimation with Bias Estimation and Magnetic Disturbance Rejection,"* Information Fusion 91:187-204 (`https://doi.org/10.1016/j.inffus.2022.10.014` | `https://arxiv.org/abs/2203.17024`).
  2. R. Mahony, T. Hamel, J.-M. Pflimlin (2008), *"Nonlinear Complementary Filters on the Special Orthogonal Group,"* IEEE TAC 53(5):1203-1218 (`https://doi.org/10.1109/TAC.2008.923738`).
  3. D. Tedaldi, A. Pretto, E. Menegatti (2014), *"A robust and easy to implement method for IMU calibration without external equipments,"* IEEE ICRA (`https://doi.org/10.1109/ICRA.2014.6907297`).
  4. M. Kok, J. D. Hol, T. B. Schon (2017), *"Using Inertial Sensors for Position and Orientation Estimation,"* Foundations & Trends in Signal Processing 11(1-2) (`https://arxiv.org/abs/1704.06053`).
  5. J. Wahlstrom & I. Skog (2020), *"Fifteen Years of Progress at Zero Velocity: A Review"* (`https://arxiv.org/abs/2008.09208`); E. Foxlin (2005), IEEE CG&A (`https://doi.org/10.1109/MCG.2005.140`).
  6. M. J. Tadi et al. (2017), *"Gyrocardiography,"* Scientific Reports (`https://doi.org/10.1038/s41598-017-07248-y`).
  7. T. Seel et al. (2014), Sensors 14(4) (`https://doi.org/10.3390/s140406891`); X. Yi et al., *TransPose* (SIGGRAPH 2021, `https://arxiv.org/abs/2105.04605`) & *PIP* (CVPR 2022, `https://arxiv.org/abs/2203.08528`).
