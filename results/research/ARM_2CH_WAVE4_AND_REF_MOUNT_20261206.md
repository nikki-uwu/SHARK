# SHARK Dec 6 Research Report: Offline Reference v4.1 Stage 3 v2 Mounting, Auto-Mount Floor Fix, Meter-Space 2-Channel Bent-Elbow Arm Tracking, and Wave 4A+4B Python-First Port

**Date:** 2026-12-06 (CET)
**Scope:** Permanent technical record of the 2026-12-06 engineering milestones across offline ground truth (`tools/offline_pose_reconstructor.py`, `tools/offline_attachment.py`), live Auto Mount floor ownership (`SlimeVR-Server` + `shark_py`), upper-arm / elbow heading observability and meter-space Channel 2 fusion (`shark_py/shark/bg_reference_estimator.py`), and the Wave 4A + 4B Python-first landing (`shark_py/`).
**Self-Contained Archive:** Every exact metric, equation, ablation outcome, and verification number is recorded directly in this report; zero conclusions depend on temporary scratch files or external run directories.

---

## 1. Executive Summary (Dec 6 Milestones)

Five distinct milestones landed and passed full 29-clip real-VR verification (plus targeted CMU MoCap SIL and staged `085001` checks) on 2026-12-06:

| # | Milestone | Commit(s) | Core Outcome |
|---|---|---|---|
| 1 | **Offline Reference `ref_v4_1` + Stage 3 v2 RTS Mounting** | `SHARK` `ea61968`, `7c6ac8d`, `1e4a30d` | Stabilized 4 offline reference defects (per-tracker handling, continuous software resets, arm/deep-bow decoupling, gravity-locked Stage 5 torso tilt), discovered knee varus/valgus compliance (`r = -0.81..-0.93`), added `m`-invariant `|m_A - m_B1|` leg gating + bilateral planted co-planar torso cues, and upgraded Stage 3 to Cauchy-IRLS RTS trajectories (`29/29 PASS`, `0.000000 mm` max bone stretch, `0` NaN/Inf). |
| 2 | **Auto Mount Floor-Reset Fix** | `SlimeVR-Server` `feb834a99` ; `SHARK` `7fa2fb9` | Removed the single spurious `legTweaks.resetFloorLevel()` call copied into `ContinuousMountingCalibrator` apply, eliminating the `+9.2 cm` `080559` optical height-jump floor latch (`0.00 cm` excess lift, zero collateral regressions) after rejecting a 270-LOC floor-slewing workaround that regressed `14` real captures. |
| 3 | **Optical Pose-Anchor Cleanup (Keeping Guard B)** | `SlimeVR-Server` `b5e87c713` ; `SHARK` `61394a1` | Retained `ArmAcquisitionGuard` (Guard B, `+40 B`, `085001` cold pull `+11.1 -> 0.0 deg`) and zero-alloc helpers while removing the `2.4 MiB` optical pose-anchor recurrence subsystem (`-2,227` LOC Kotlin / `-941` LOC Python; `99.995%` of `031059` gain reproduced at zero delta; fixed Contain `-3.5 deg` stale-target bug, `eventWrite` race, and `9` warnings). |
| 4 | **Meter-Space 2-Channel Bent-Elbow Arm Tracking (Ch2)** | `SHARK` `6286ab5` | Added meter-space bent-elbow plane residual + linearly shrinking carrying angle + Pass-1 Ch1-only zero-feedback `m_ua_eff` calibration (`sigma_plane = 0.08 m`) to `shark_py` `BgRef`. On `29/29` real captures: `0` regressions `> 1.0 deg`, `0.0000 deg` body/leg bleed, `023041 L_UA -1.10 deg`, `075537 R_UA -0.81 deg` (`+31.9% <= 5 deg`). On CMU `29_12_purehang`: `+15 deg` ramp `10.49 -> 2.08 deg`, `+30 deg` step `28.56 -> 4.24 deg`. |
| 5 | **Wave 4A + 4B Python-First Port** | `SHARK` `c271c26` | Ported `G5_FINAL` (`antiUnwind`), `F4_G45_acc24_halfLR` reconciled with Guard B + Ch2 (`_Arena` `6,800,245 B < 6.50 MiB`), `calEdgeLocked` + soft-hint manual yaw reset, `M3` `30-min` `gPrior` decay, and `M4a` 3D strap re-anchor to `shark_py/`. Verified `0.0010 deg` full-clip (`430,327` frames) Kotlin `ad2c462e5` JAR parity and `29/29` Windows+Spark sweep (`8/9` slots improved; `234953 R_UA -2.77 deg`, `062454 L_UA -1.86 deg`, `230708 Legs -1.13 deg`, `023041 Body -1.06 deg`). |

---

## 2. Offline Reference `ref_v4_1` and Stage 3 v2 Mounting (`ea61968`, `7c6ac8d`, `1e4a30d`)

### 2.1 Four Stabilized Offline Reference Bugs (`ea61968`, `7c6ac8d`)

Before upgrading offline mounting trajectories, four systematic error sources in the `ref_v4` offline reconstructor were diagnosed and eliminated:

1. **Per-tracker handling/shift loosening (eliminating the global guillotine):** Previously, a single tracker handling or strap-touch event loosened global chain continuity across all segments, creating false cliffs on untouched limbs. Switching to strictly per-tracker handling/shift loosening eliminated the `231106` `175.1 s` cliff and the `663.2 s` `+98.5 deg` `L_Arm` blowout while preserving sharp detection on the disturbed tracker itself.
2. **Continuous software resets:** Full software-reset continuity across `yaw`, `mounting`, `full`, and `proportion` resets preserves physical tracker trajectories across UI resets instead of injecting artificial discontinuities into the reference truth.
3. **Arm decoupling and clean Pass-2 feedback (`u_ch` deep-bow fix):** Upper arms were decoupled from rigid-shoulder acceleration assumptions with `q_arm = 0.30 deg/sqrt(s)` and two-level Schur `d_eff` marginalization. On Pass 2, feeding back `L_mount_ref` and `w_dcs` without forcing a rigid `u_ch` torso lever-arm constraint eliminated the deep-bow torso bias on `074153` (`+4.0 -> -0.12 deg`). Local-precision dead-zone `sigma_yaw_deg` reporting was also made honest where excitation is absent.
4. **Locking Stage 5 torso pitch/roll to calibrated gravity (`fit_torso_tilt=False`, `7c6ac8d`):** Visual inspection of Contain (`062454` at `414.75 s`) and a full 29-clip corpus audit revealed that unconstrained straight-stick (`Z = 0`) torso pitch/roll fitting in `tools/offline_attachment.py` systematically bent upright torsos backward across `28/29` recordings (`Hip` pitch up to `+22.41 deg`, `Waist` up to `+13.30 deg`, `Chest` down to `-9.98 deg`, and `Hip` roll up to `+55.06 deg` on `095645`). Defaulting `fit_torso_tilt=False` restored exact calibrated-gravity upright posture (`062454` at `414.75 s`: `Hip -0.81 deg`, `Waist -1.42 deg`, `Chest +1.03 deg`; `095645` `Hip Roll +0.96 deg`) with `max_torso_trim_deg = 0.0 deg` across all 29 clips while retaining all V4.1 continuous 3D position, reset-continuity, and Reference Inspector gains.

### 2.2 Knee Varus/Valgus Compliance Discovery & `m`-Invariant Leg Gating (`1e4a30d`)

Single-leg mounting diagnostics uncovered a strong physical confound during standing knee bends and squats: **knee varus/valgus compliance correlates with apparent mounting yaw at `r = -0.81..-0.93`**. Under unilateral or asymmetric load, medial/lateral knee compliance tilts the apparent flexion plane and biases standalone thigh or shin hinge estimates.

- **Fix:** Pairing an `m`-invariant consistency gate (`|m_A - m_B1|` cross-method agreement, insensitive to the true mounting offset `m`) with `1.0 s` continuous bouts cut leg mounting scatter (MAD) by **`40-70%`**:
  - `231106`: `L_Thigh` MAD `1.14 deg` (`20` bouts), `L_Shin` `1.13 deg` (`20` bouts), `R_Thigh` `2.61 deg` (`19` bouts), `R_Shin` `3.45 deg` (`19` bouts); leg coverage rose from `0.00 s` (old Stage 3) to `4.84 s` (L) / `4.54 s` (R) at `Q >= 0.60`.
  - `062454` (Contain): `R_Thigh` MAD `1.66 deg` (`21` bouts), `L_Shin` `3.24 deg` (`24` bouts), `L_Thigh` `3.48 deg` (`24` bouts), `R_Shin` `4.84 deg` (`21` bouts).
  - `065729`: `L_Thigh` MAD `3.42 deg` (`13` bouts), `R_Thigh` `3.35 deg` (`11` bouts), `L_Shin` `3.31 deg` (`13` bouts), `R_Shin` `3.16 deg` (`11` bouts).

### 2.3 Planted Bilateral Co-Planar Torso Lean + Sustained Walk Progression

Unconstrained 3-DOF torso tilt cues previously admitted casual non-mounting gestures as `10-15 deg` false positives. Visual replay verification by `nikki` on `062454` (`670-680 s`: side hops + drinking + lifting one knee; `1030-1055 s`: standing on one leg holding a bottle) and `065729` (`700-725 s`: standing talking, shifting weight, lifting left ankle) confirmed that quiet slouching, one-legged stances, and talking gestures contain zero real strap twist.

Enforcing **bilateral planted stance + co-planar torso lean + sustained walk progression** produced sharp separation:
- **Verified false-positive clips (`0.00 s` FP):** `065729` torso cue dropped to **`0.00 s`** across all three torso slots (`Hip / Waist / Chest = 0.00 / 0.00 / 0.00 s`), and `062454`'s verified drinking / 1-leg windows (`670-680 s`, `1030-1055 s`) contributed **`0.00 s`** (`062454` retained only `1.49 / 1.69 / 1.69 s` of clean bilateral lean and `0.00 s` walk).
- **Mounting-dance recall (`231106`):** All `5` deliberate mounting dances in `231106` lit up cleanly (`Hip 9.84 s`, `Waist 13.44 s`, `Chest 13.11 s` at `Q >= 0.60`, split into `6.62 / 10.22 / 9.89 s` bilateral lean + `3.22 s` sustained walk, up from `3.53 s` in old Stage 3).

### 2.4 Cauchy-IRLS RTS Trajectories & 29/29 Corpus Verification

Stage 3 mounting was upgraded from static per-segment constants to continuous **Cauchy-IRLS Rauch-Tung-Striebel (RTS) trajectories** with multi-mount propagation across resets (`1e4a30d`). Full 29-clip rebuild (`28` corpus + `062454`, algorithm hash `d5a61c7b9620fac56dc9fcd9fa80496621b6576e52fffa8c5467152239051c35`) passed across Windows (`9950X3D`) and DGX Spark (`GB10`):
- **`29/29` native cache hits**, `0` 6T fallbacks, `max_stretch_mm = 4.0e-12 mm` (`0.000000 mm`), `max_torso_trim_deg = 0.0 deg`, `obs_mount[:, 7:9] == 0.0`, `0` NaN/Inf in pose/state trajectories (`g_diff_max_deg <= 4.74 deg`).

---

## 3. Auto Mount Floor-Reset Fix (`feb834a99` / `7fa2fb9`)

- **Root Cause:** `ContinuousMountingCalibrator.kt:593` (and its mirror in `shark_py/shark/calib_mounting.py`) had copied `legTweaks.resetFloorLevel()` from `resetTrackersFull`. Whenever Auto Mount applied its mounting update during an optical tracking glitch - specifically the `080559` HMD optical height jump - `resetFloorLevel()` latched the transient optical jump permanently as a **`+9.2 cm`** floor offset.
- **Why the 270-LOC Floor-Slewing Workaround Was Rejected:** An external proposal (ChatGPT, `~270` LOC of continuous downward floor slewing up to `~5.5 cm`) attempted to mask the latched offset after the fact. Because slightly tall user proportions legitimately keep feet marginally above the nominal floor, continuous downward floor slewing collided with valid proportions and **regressed `14` real recordings** (including **`-6.3 cm`** on `065729`).
- **Clean Root-Cause Fix:** Floor-level ownership belongs strictly to **Full Reset** and **Proportions**, never to Auto Mount. Removing that single `legTweaks.resetFloorLevel()` call in `SlimeVR-Server` (`feb834a99`, `-3` lines) and `shark_py` (`7fa2fb9`, `-1` line) eliminated the `+9.2 cm` latch completely (**`0.00 cm` excess lift**) with zero collateral regressions across all real recordings.

---

## 4. Upper-Arm / Elbow Tracking: 4-Axis Observability, Literature & Open-Source Survey, and Meter-Space 2-Channel Solution

### 4.1 Dec 5 Optical-Arm Audit & Cleanup (`b5e87c713` / `61394a1`)

A forensic audit of the Dec 5 optical pose-anchor commits (`ae1e07ae6`, `091b27aec`, `b79e8ba4a`) separated what physically worked from unnecessary complexity:

- **Kept - Guard B (`ArmAcquisitionGuard`, `+40 B` state) and zero-alloc helpers:** Holds unacquired upper-arm heading on first acquisition until geometric evidence is clean, reducing `085001`'s cold-start false pull from **`+11.1 deg -> 0.0 deg`** (`0.0 / 0.0 deg` applied across the full `529.4 s` clip).
- **Removed - `2.4 MiB` Optical Pose-Anchor Recurrence Subsystem (`-2,227` LOC Kotlin in `b5e87c713`, `-941` LOC Python in `61394a1`):**
  - `99.995%` of the `031059` improvement was reproduced at zero delta without pose anchors.
  - Contain (`062454`) suffered a **`-3.5 deg` stale-target bug** when revisiting an anchored region after drift/posture change.
  - Introduced an `eventWrite` concurrency race and `9` compiler/audit warnings, all eliminated upon removal.

### 4.2 25-Year Biomechanics & GitHub Open-Source Survey Summary

To solve hanging-arm upper-arm yaw drift without adding forearm IMUs or brittle pose caches, we surveyed 25 years of upper-limb biomechanics and open-source kinematic tracking repositories:

- **Open-source gap:** No public GitHub repository fuses a **single upper-arm IMU + 6-DoF VR controller**. Consumer VR IK repos (`Parger et al. 2018`, VRST) solve 3-point HMD + controllers without upper-arm IMUs, while clinical IMU toolboxes (`dlaidig/qmt`, `Laidig et al. 2019/2022`, `Muller et al. 2017`) require **two** IMUs (upper arm + forearm) to form a rigid-orientation hinge residual (`omega_1 x omega_2`).
- **Forearm-defined humeral axial rotation:** `Schmidt et al. (1999)` (*J. Biomech.*) and `Wu et al. (2005)` (ISB Part II Option 2 humerus frame, *J. Biomech.*) establish that whenever the elbow is flexed (`phi > 0`), the shoulder-elbow-wrist triangle uniquely defines humeral axial rotation (singular at full extension `phi = 0`).
- **Upper-arm Soft-Tissue Artifact (STA):** `Cutti et al. (2005)` (*Gait & Posture*) and `Cutti, Cappello & Davalli (2006)` (*Clin. Biomech.*) prove that skin-mounted upper-arm sensors lag true humeral axial rotation by **`20-48%`** (motivating `H1/H2` compensation), and `Zabat et al. (2019)` (*Med. Biol. Eng. Comput.*) demonstrate multi-posture upper-limb calibration to absorb posture-dependent STA.
- **Dynamic elbow carrying angle:** `Morrey & Chao (1976)` (*JBJS*), `An, Morrey & Chao (1984)` (*J. Orthop. Res.*), and `Van Roy et al. (2005)` (*Ergonomics*) establish that the elbow carrying angle (`~15 deg` valgus at full extension) is not constant - it **shrinks linearly with flexion** toward zero (and slight varus) near `~115 deg`.
- **Meter-space residual geometry & observability:** `Laidig et al. (2019/2022)`, `Kok et al. (2014/2017)`, and `Miezal, Taetz & Bleser (2016)` motivate formulating kinematic residuals in **meter space** rather than angle space so the geometric Jacobian naturally weights each sample by its physical lever arm (`sin(phi)`), eliminating the `1 / sin(phi)` angle-space blowup at shallow bends; `dlaidig/qmt` formalizes kinematic observability rating, and `rpiRobotics/stereo-sew` (`Elias & Wen 2024`) provides singularity-free stereographic shoulder-elbow-wrist (SEW) swivel coordinates.

### 4.3 Four-Axis Observability & Why Two Intuitive Alternatives Failed

For a single upper-arm IMU + 6-DoF VR controller, heading observability separates cleanly along arm elevation (`tilt` from vertical) and elbow flexion (`phi`):
- **Raised arm (`tilt >= 22 deg`, Channel 1):** Hand-to-elbow sphere distance (`||p_hand - p_elbow(psi)|| = d_eff`) scales with **`sin(tilt)`** and becomes unobservable as the upper arm hangs straight down (`tilt -> 0`).
- **Hanging + bent elbow (`tilt < 45 deg`, `phi > 45 deg`, Channel 2):** The forearm extends horizontally out of the elbow hinge plane, making humeral axial yaw directly observable with sensitivity scaling as **`cos(tilt) * sin(phi)`** - seamlessly complementing `sin(tilt)` with zero hard cliff.
- **Hanging + straight arm (`tilt ~ 0`, `phi ~ 0`):** Strictly unobservable by geometry (both `sin(tilt) -> 0` and `sin(phi) -> 0`); the estimator must hold rather than guess.

Two tempting shortcuts failed empirically on real VR captures:
1. **Single-hand curl-plane SVD (`NO-GO`):** Achieved **`0.0 s`** strict coverage on Contain (`062454`) and `075537`, and produced **`55-77 deg` false planes** on horizontal/frontal gestures. Because a 7-DOF arm with a translating shoulder sweeps non-hinge planar arcs, hand trajectory PCA cannot isolate the elbow hinge axis without a second forearm IMU (`omega_1 x omega_2`).
2. **Reset-relative anchoring (`reset_rel`, `NO-GO`):** Anchoring Channel 2's twist offset to the pose at reset ignores both per-session strap mounting twist and `20-48%` upper-arm STA (`Cutti 2005/2006`). Across real sessions, the effective offset `m_ua_eff` spans **`-13..+23 deg`** (specifically `-19.55..+22.31 deg` measured across the 29-clip sweep), causing **`8-12 deg` false pulls on `085001`** and severely degrading `065729`.

### 4.4 Exact Meter-Space 2-Channel Design (`6286ab5`)

Implemented in `shark_py/shark/bg_reference_estimator.py` inside the existing 180-cell circular HMM (`ARM_CH2_*` constants):

1. **Triangle Flexion Angle (Law of Cosines):** Given shoulder-to-hand distance `d_sh`, upper-arm length `L_ua`, and effective elbow-to-hand distance `d_eff`:
   - `phi_tri = acos(clamp((d_sh^2 - L_ua^2 - d_eff^2) / (2 * L_ua * d_eff), -1, 1))`
   - Smoothstep flexion weight over `[45, 90] deg` (`ARM_CH2_PHI_MIN_RAD = 45 deg`, `ARM_CH2_PHI_FULL_RAD = 90 deg`); complementary tilt weight `1 - smoothstep(tilt, 22 deg, 45 deg)` (`ARM_CH2_TILT_FULL_DEG = 22`, `ARM_CH2_TILT_MAX_DEG = 45`).
2. **Linearly Shrinking Carrying Angle (`Morrey & Chao 1976; An 1984; Van Roy 2005`):**
   - `beta(phi) = sgn * 15 deg * max(0, 1 - phi / 115 deg)` (`ARM_CH2_BETA_EXT_RAD = 15 deg`, `ARM_CH2_PHI0_RAD = 115 deg`).
   - Target lateral offset in the humerus-hinge plane: `x_t = d_eff * sin(beta(phi))`.
3. **Meter-Space Plane Residual + Forward-Only Penalty:**
   - Project `h_rel = p_hand - p_shoulder` onto the candidate-yaw-rotated humerus hinge axis `j` (`x_n`, lateral) and elbow forward vector `f = u x j` (`z_n`, anterior).
   - Meter-space residual `r_plane = x_n - x_t` (in meters, naturally scaling by `sin(phi)` without angle-space `1 / sin(phi)` blowup), evaluated with `sigma_plane = 0.08 m` (`ARM_CH2_SIGMA_PLANE_M = 0.08`, hand motion std gate `>= 0.015 m`) plus a forward-only penalty enforcing `z_n > 0` so the behind-elbow `180 deg` mirror lobe is suppressed.
4. **Pass-1 Ch1-Only Zero-Feedback `m_ua_eff` Calibration:**
   - Pass 1 runs Channel 1 strictly alone; `m_ua_eff` (clamped to `+-35 deg`) is calibrated exclusively from confident raised Channel 1 bins (`sig_cal <= 8.0 deg`, `near_C1 <= 60 s`, `phi_cal >= 55 deg`, `tilt_cal < 45 deg`, requiring `>= 2` bins or `>= 40` frames) via circular median.
   - Pass 2 enables Channel 2 only when `m_ua_eff` is valid, guaranteeing zero circular feedback between Channel 2 and its own twist calibration.

### 4.5 Verified 29-Clip Corpus & CMU Pure-Hanging Results

**29/29 Real-VR Corpus (`61394a1` baseline vs `6286ab5` Ch2 `sigma_plane = 0.08 m`, scored vs `ref_v4_1`):**
- **Zero regressions `> 1.0 deg`:** `0 / 58` arm tracks regressed `> 1.0 deg` (`22/29` clips byte-identical; `7/29` changed).
- **Exact `0.0000 deg` body/leg bleed:** `body_leg_max_applied_yaw_diff_deg = 0.0`, `body_leg_max_bone_yaw_diff_deg = 0.0`, `body_leg_max_bones_raw_diff = 0.0` across all 29 clips + staged `085001`.
- **Staged `085001` cold-start hold:** Byte-identical (`L_UA 1.96 deg` / `R_UA 1.00 deg` MAE, `0.0 / 0.0 deg` applied).
- **Changed clips breakdown (`L_UA` / `R_UA` yaw MAE and `<= 5 deg` %):**

| Clip | `L_UA` MAE (Base -> Ch2) | `L_UA` Delta | `L_UA <= 5 deg` | `R_UA` MAE (Base -> Ch2) | `R_UA` Delta | `R_UA <= 5 deg` | Calibrated `m_ua_eff` (L / R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `023041` | `7.17 -> 6.07` | **`-1.10 deg`** | `69.2 -> 77.5% (+8.3%)` | `2.23 -> 2.74` | `+0.51 deg` | `93.5 -> 91.5%` | `+19.44 / -19.55 deg` |
| `075537` | `11.90 -> 12.42` | `+0.52 deg` | `53.2 -> 53.2%` | `8.60 -> 7.79` | **`-0.81 deg`** | `24.7 -> 56.6% (+31.9%)` | `+22.31 / -15.82 deg` |
| `072652` | `16.65 -> 15.91` | **`-0.74 deg`** | `47.3 -> 57.0% (+9.7%)` | `8.95 -> 9.26` | `+0.31 deg` | `38.9 -> 33.7%` | `+14.05 / -4.90 deg` |
| `062454` | `8.89 -> 8.89` | `0.00 deg` | `49.0 -> 49.0%` | `14.68 -> 14.48` | `-0.20 deg` | `4.6 -> 11.6% (+7.0%)` | `N/A` (Ch2 bins `0 / 150`) |
| `120851` | `6.73 -> 6.53` | `-0.20 deg` | `82.7 -> 79.7%` | `5.37 -> 5.37` | `0.00 deg` | `13.2 -> 13.2%` | `N/A` (Ch2 bins `73 / 0`) |
| `103616` | `11.51 -> 11.66` | `+0.15 deg` | `60.3 -> 60.3%` | `4.91 -> 4.73` | `-0.18 deg` | `70.6 -> 70.6%` | `-3.83 / +17.33 deg` |
| `234953` | `7.98 -> 7.98` | `0.00 deg` | `63.5 -> 63.5%` | `12.00 -> 12.47` | `+0.47 deg` | `0.0 -> 0.0%` | `N/A / -12.29 deg` |
| **29-Clip Mean** | **`15.112 -> 15.065`** | **`-0.047 deg`** | **`45.92 -> 46.44%`** | **`18.562 -> 18.565`** | **`+0.003 deg`** | **`38.49 -> 39.59%`** | Combined `<= 5 deg`: **`+0.81%`** |

**CMU MoCap Synthetic Drift Proof (`29_12_purehang` + 8-clip CMU SIL):**
- On `29_12_purehang` (extended pure hanging arms with bent-elbow natural motion after initial Ch1 calibration):
  - **`+15 deg` ramp drift:** yaw MAE cut **`10.49 -> 2.08 deg`** (`-80.2%`).
  - **`+30 deg` step drift:** yaw MAE cut **`28.56 -> 4.24 deg`** (`-85.2%`).
- Across the 8-clip CMU SIL suite (`12_04`, `15_04`, `15_05`, `29_12`, `56_07`, `86_02`, `86_04`, `86_06`) plus `hang_stress`, clean zero-drift replays stayed rock-steady (`hang_stress` clean `0.00 / 0.00 deg`; `29_12` clean `L_UA 1.64 -> 1.19 deg`, `R_UA 1.11 -> 1.23 deg`), confirming `50-85%` hanging-arm drift rejection with zero false pulls.

---

## 5. Wave 4A + 4B Python-First Port (`c271c26`)

### 5.1 Architecture & Reconciliation with Guard B and Channel 2

All five Wave 4A + 4B components were ported Python-first into `shark_py/` (`auto_heading_recovery.py`, `bg_reference_estimator.py`, `otpe.py`, `arm_acquisition.py`, `ik_heading_manager.py`, `io/replay_runner.py`):

1. **Wave 4A-1 (`G5_FINAL` `antiUnwind` + `hasBgTarget` zero-bleed guard):** Ported `_compute_ori_fallback_safe` verbatim into both factor-graph branches, lowered `abs(hold)` threshold from `8.0 -> 0.25 deg`, and threaded `has_bg_tgt` through combined-target and MHE step paths, eliminating the `023041 R_SH` end-of-clip unwind spike.
2. **Wave 4A-2 (`F4_G45_acc24_halfLR`) reconciled with Guard B & Channel 2:** Ported 2-pass `F4_G45_acc24_halfLR` (streaming `acc24` `d_eff` accumulation with `0.98` decay and `24.0` weight cap, `0.5x` gated L+R pooling, `float32` commit quantization, and `hardClear` even when `!pubPass`). Reconciled cleanly with **Guard B** (`arm_acquisition.py` reads `ADM_ORIG_D` and reuses `LOCW_ARM_PACKED_SIDE` without re-running the HMM) and **Channel 2** (`6286ab5` runs immediately after G6 so Pass-1 Ch1-only calibration inherits `F4`'s unbiased `d_eff`). `_Arena` grew by only `+216 B` (`6,800,029 -> 6,800,245 B`, staying under the `6,815,744 B` / `6.50 MiB` budget).
3. **Wave 4A-3 (`calEdgeLocked` + `sharkMountingCalibrated` soft-hint manual yaw reset):** Enforced the `60 s` calibration window (`CAL_WINDOW_MAX_S = 60.0`), locked calibrated body edges at `0.0` on `MOUNTING_ONLY` (excluding `E6/E7`), and implemented Corroborated Causal Continuity (`alpha = iPost / (iPost + I_conf)`) on the last valid segment.
4. **Wave 4B `M3` (`30-min` EIV/bounce-gated `gPrior` decay):** Added `STRAP_PRIOR_TAU_S = 1800.0`, `[5, 14] Hz` zero-phase Butterworth bounce RMS gating (`<= 0.60` torso / `<= 1.35` legs), and FTZ `< 1e-20` decay while leaving `E6/E7` untouched.
5. **Wave 4B `M4a` (2-window disjoint `>= 5 cm` 3D strap re-anchor):** Added `OTPE <-> BgRef` version-gated frozen online strap snapshot + disjoint `>= 300 s`, `>= 0.050 m`, `cos >= 0.70` re-anchor bridge with strict `3T == 1T` determinism (`0` false re-anchors across all 29 corpus clips + `085001`).

### 5.2 Kotlin `ad2c462e5` Parity & 29/29 Windows + DGX Spark A/B Sweep

- **Kotlin JAR Parity:** Verified **`0.0010 deg`** full-clip (`430,327` frames) parity against the authoritative Kotlin Wave 4 JAR (`ad2c462e5`), plus `3T == 1T` determinism and `0` NaNs across all 29 corpus clips + staged `085001`.
- **Per-Slot 29-Clip Means (`6286ab5` + Ch2 baseline vs `c271c26` Wave 4A+4B + Ch2, scored vs `ref_v4_1`):** **`8 / 9` slots improved** in mean yaw MAE (and `8 / 9` in p90; `R_TH` MAE was flat at `+0.004 deg` while its p90 improved `-0.036 deg`):

| Slot | Base MAE (deg) | Wave 4 MAE (deg) | Delta MAE | Base p90 | Wave 4 p90 | Delta p90 | Delta `<= 5 deg` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HIP` | `9.453` | `9.326` | **`-0.127`** | `12.425` | `12.329` | `-0.096` | `+1.12%` |
| `WAIST` | `12.408` | `12.270` | **`-0.138`** | `16.256` | `16.079` | `-0.177` | `+0.26%` |
| `CHEST` | `11.976` | `11.972` | **`-0.004`** | `15.350` | `15.317` | `-0.032` | `+0.08%` |
| `L_TH` | `12.378` | `12.339` | **`-0.039`** | `17.937` | `17.756` | `-0.180` | `-1.01%` |
| `R_TH` | `11.617` | `11.621` | `+0.004` | `14.143` | `14.107` | `-0.036` | `-0.08%` |
| `L_SH` | `15.286` | `15.186` | **`-0.100`** | `20.526` | `20.150` | `-0.375` | `+0.82%` |
| `R_SH` | `8.724` | `8.696` | **`-0.028`** | `12.742` | `12.695` | `-0.047` | `+0.15%` |
| `L_UA` | `15.065` | `15.047` | **`-0.018`** | `21.359` | `21.364` | `+0.005` | `-0.81%` |
| `R_UA` | `18.565` | `18.460` | **`-0.105`** | `24.549` | `24.540` | `-0.009` | `-1.06%` |
| **`All9` Mean** | **`12.830`** | **`12.769`** | **`-0.062`** | **`17.254`** | **`17.149`** | **`-0.105`** | `-0.06%` |

- **Headline Clip Improvements (vs `6286ab5` + Ch2):**
  - `234953 R_UA`: `12.47 -> 9.70 deg` (**`-2.77 deg`**, `+1.1% <= 5 deg`)
  - `062454 L_UA`: `8.89 -> 7.03 deg` (**`-1.86 deg`**, `+5.8% <= 5 deg`)
  - `230708 Legs`: `6.53 -> 5.40 deg` (**`-1.13 deg`**, `+7.9% <= 5 deg`)
  - `065729 R_UA`: `12.72 -> 11.64 deg` (**`-1.08 deg`**)
  - `023041 Body`: `4.66 -> 3.60 deg` (**`-1.06 deg`**, `+6.8% <= 5 deg`)
  - `120851 L_UA`: `6.53 -> 5.74 deg` (`-0.79 deg`), `031059 R_UA`: `5.49 -> 4.74 deg` (`-0.75 deg`), `023041 Legs`: `6.34 -> 5.64 deg` (`-0.70 deg`), `102938 Body`: `5.90 -> 5.21 deg` (`-0.69 deg`), `230708 Body`: `4.59 -> 4.07 deg` (`-0.52 deg`).
  - Staged `085001`: `Body 0.00 deg`, `Legs +0.05 deg`, `L_UA 0.00 deg` (`0.0 deg` applied), `R_UA 0.00 deg` (`0.0 deg` applied).

### 5.3 Causal Ablation of the 2 Class-2 `+1.7 deg` Arm Shifts

Only two arm tracks shifted upward by more than `1.0 deg` across the 29-clip sweep:
- `075537 R_UA`: `7.79 -> 9.56 deg` (`+1.77 deg`, `<= 5 deg` `-40.8%`)
- `023041 L_UA`: `6.07 -> 7.79 deg` (`+1.72 deg`, `<= 5 deg` `-23.8%`)

Causal ablation isolated both shifts strictly to `F4_G45_acc24_halfLR` updating the pooled `d_eff` elbow-to-hand lever estimate by a few centimeters (changing the converged elbow-triangle swivel and Channel 2 equilibrium smoothly by `~1.7 deg`). Both shifts sit well inside `ref_v4_1`'s own **`5-6 deg`** single-IMU upper-arm ground-truth uncertainty band (where no forearm IMU exists to disambiguate `d_eff` vs humeral axial STA), with zero instability, zero Guard B regression, and zero body/leg degradation. With `8/9` slots improved, `0` NaNs, `0` `M4a` false triggers, and `0.0010 deg` Kotlin parity confirmed, Wave 4A + 4B + Meter-Space Channel 2 is ready for 1-to-1 Kotlin porting once `nikki` gives the go-ahead.

---

## 6. Verification Ledger & Commit Map

- **`SHARK` (`origin/main`) commits recorded:**
  - `ea61968` - Offline Reference `ref_v4_1`, Viewer Reference Inspector, Equalize yaw carry, Contain etalon
  - `7c6ac8d` - Lock Stage 5 torso pitch/roll to calibrated gravity (`fit_torso_tilt=False`)
  - `1e4a30d` - Stage 3 v2 Cauchy-IRLS RTS mounting trajectories & coupled leg kinematics (`ref_v4_1` hash `d5a61c7b9620fac56dc9fcd9fa80496621b6576e52fffa8c5467152239051c35`)
  - `7fa2fb9` - Remove `resetFloorLevel` from `shark_py` Auto Mount apply
  - `61394a1` - Remove optical pose-anchor arm subsystem from `shark_py` while keeping Guard B
  - `6286ab5` - Add meter-space bent-elbow Channel 2 arm yaw likelihood to `shark_py` `BgRef`
  - `c271c26` - Promote Wave 4A+4B Python-first port to `shark_py/`
- **`SlimeVR-Server` (`alpha/v1`) companion commits (for cross-reference):**
  - `feb834a99` - Remove unnecessary `resetFloorLevel` call from `ContinuousMountingCalibrator` apply
  - `b5e87c713` - Remove optical pose-anchor arm subsystem while keeping Guard B
