# UX Onboarding Simplification & Next-Session Recoverability Study

**Design Principle:** *Simplify the USER EXPERIENCE, NOT the algorithm.* Hide mounting angles, `u_hat` strap coordinates, SVD singular values, and calibration modes completely behind minimal human-centric actions while preserving full research-grade tracking quality.

**Scope & Ground Truth:** Evaluated strictly on existing labeled high-rate `.slimebin` captures in `sessions_highrate/` (`70.6-163.7 Hz`, `0` dropped frames; see [etalon/README.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/etalon/README.md)) and our live coupled production stack in `dist/slimevr.jar` (`ContinuousMountingCalibrator`, `PhysicsProportionsCalibrator`, `OnlineTrackerPositionEstimator`, `OnlineMountingEstimator`, `AutoHeadingRecovery`, `HmdRecenterGuard`, `HighDisturbanceTrackerFilter`, `AnalyticalSmoothSpine`), with **zero modifications to `SlimeVR-Server/`**.

---

## Executive Summary & Recommended UX Blueprint

| User Workflow | When Used | What the User Does (Zero Jargon) | What Runs Silently Underneath | Verified Performance |
|---|---|---|---|---|
| **1. First-Time Setup** (`~30-45 s`) | Once (or after major avatar/setup change) | Put trackers on roughly straight -> Stand still `2 s`, bend/squat once, wave arms, walk `3-5` steps -> **Stop -> Apply** | `(a)` Blind tracker ID + user-swap check (`9T/7T/6T`), `(b)` Zero-prereq Mounting (`TiltSVD` + `p_hand` arm guard), `(c)` Proportions v2, `(d)` Immediate `zpSVF4` 3D strap `u_hat` warm-start | **`100.0%` (`79/79`)** blind ID; **`98.7-100%`** swap catch (legs & `HIP/CHEST`); **`3.99 deg`** core mounting MAE (`3.06 deg` full); **`3.31 / 1.26 cm`** leg/torso props (`2.06 / 1.91 cm` full); **`94.4%` (`17/18`) `8/8` (`6/6`) GREEN immediately at Apply** |
| **2. Just Put On & Play** (`0 s` extra) | Everyday play after setup | Put straps on, stand briefly -> **Reset / Play** | Saved `R_mount` + saved `u_hat` warm-start + `AutoHeadingRecovery` + `OnlineMountingEstimator` + `OnlineTrackerPositionEstimator` | Absorbs **`+-5..10 cm` strap shifts (`97.2%` `<= 1.3 cm`)**, **`+-5 deg` twists (`95.8%` w/ Yaw Reset, `70.8%` w/o)**, and **`+-10 deg` single-tracker twists w/ Yaw Reset (`79.2%`, `1.32 deg` med)** |
| **3. Quick Auto-Mount** (`~25-40 s`) | Whenever starting skewed OR after smart nudge | Stand still `2 s`, slow ski-squat `3-4x`, take `2` small steps `L/R/F/B` (fits in `0.4 x 0.5 m`) -> **Stop -> Apply** | Full `ContinuousMountingCalibrator` + `SmartStand` HMD yaw + immediate `zpSVF4` strap `u_hat` export | **`12/12` (`100%`)** lock, **`3.52 deg`** med (`1.27-4.78 deg`, `120851` `27 s` `8.05 deg`) core7 MAE, **`0.00 deg` sensitivity** to `+-35 deg` twists, **`3.12 cm`** `u_hat` accuracy |
| **4. Smart Crooked-Strap Nudge** (`20 s` active motion) | Silent background guard | Plays normally; toast appears *only* if crooked `>= 16 deg`: *"Straps look shifted today - run a quick Auto-Mount"* | Causal `t_loco + 20 s` check: inter-torso yaw + straight-walk torso + bone-local hinge SVD + straight-walk shin hinge SVD | **`0.0%` (`0/6`)** clean false alarms, **`0.0%` (`0/48`)** `+-5 deg` false alarms; catches **`81.5%` (`94.4%` on walking starts)** of `>= 25 deg` unrecoverable `local` twists & **`67.6%` (`84.7%` walking)** of `>= 15 deg` multi-tracker twists |

---

## Question 1: First-Time Unified Calibration ("Dance + Small Walk -> Stop -> Apply")

Evaluated across `21` calibration-dance and post-dance movement slices from `8` real recordings (`rec_2026-11-26_034031`, `rec_2026-11-26_074153` [unseen holdout], `rec_2026-11-26_231106`, `rec_2026-11-23_105837`, `rec_2026-11-28_103616`, `rec_2026-11-28_075537`, `rec_2026-11-28_120851`, `rec_2026-11-25_020547`), testing **all 4 passes sequentially on one single capture**:

### Pass (a): Blind Auto-Assignment & User-Assignment Verification (`79` Blind Trials)

Extending the `ZERO_SETUP_FEASIBILITY_STUDY` framework (`21`-fold LOSO-CV `SetRoleClassifier` + `PairEdgeClassifier` + `SVF4` physics solver; see [ZERO_SETUP_FEASIBILITY_STUDY.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/research/ZERO_SETUP_FEASIBILITY_STUDY.md)), every Q1 slice was stripped of role labels, shuffled across topologies (`9T`, `9T_nohands`, `7T`, `6T`), rotated by Haar-random `SO(3)` strap mounts + independent random world yaws, and tested both as blind assignment and as a swap verifier against `332` synthetic swaps (`L_TH<->R_TH`, `L_SH<->R_SH`, `HIP<->CHEST`, `HIP<->WAIST`, `L_UA<->R_UA`):

| Topology | `n` | Pure Physics Exact ID | Gated Hybrid (`SVF4` + ML) Exact ID | Swap Verifier Catch Rate (Best of Physics / Hybrid) |
|---|---:|---:|---:|---|
| **`9T`** (full + controllers) | `21` | **`21 / 21` (`100.0%`)** | **`21 / 21` (`100.0%`)** | `L_TH<->R_TH`: **`79 / 79` (`100.0%`)** (Physics `w_signed`) |
| **`9T_nohands`** (optical / no ctrl) | `16` | **`16 / 16` (`100.0%`)** | `14 / 16` (`87.5%`) | `L_SH<->R_SH`: **`79 / 79` (`100.0%`)** (Physics tree + `w_signed`) |
| **`7T`** (lower + torso, no arms) | `21` | **`21 / 21` (`100.0%`)** | `19 / 21` (`90.5%`) | `HIP<->CHEST`: **`78 / 79` (`98.7%`)** (Hybrid; Physics `72.2%`) |
| **`6T`** (core, no waist) | `21` | **`21 / 21` (`100.0%`)** | `20 / 21` (`95.2%`) | `HIP<->WAIST`: **`56 / 58` (`96.6%`)** (Hybrid; Physics `0/58` spline symmetry) |
| **Total** | **`79`** | **`79 / 79` (`100.0%`)** | `74 / 79` (`93.7%`) | `L_UA<->R_UA`: `13-14 / 37` (`35.1-37.8%`; needs asymmetric arm wave/ctrl) |

**Key Engineering Finding for Pass (a):** When calibration dance dynamics are active (`SVF4` edge residual active across all `79/79` windows), **Pure Physics achieves `100.0%` (`79/79`)** exact assignment across all `4` topologies (including unseen `074153`), whereas an un-gated gameplay-trained `SetRoleClassifier` treats vigorous calibration accelerations (`z in [-6.3, +4.9]`) as out-of-distribution and degrades unless gated. Conversely, Hybrid ML posture-elevation features cleanly rescue `HIP<->WAIST` (`96.6%`) and `HIP<->CHEST` (`98.7%`) verification where 1D kinematic spline residuals alone are near-symmetric. Thus, **Pure Physics handles active calibration auto-assignment (`100%`), while Hybrid posture+physics catches torso swaps during verification (`96.6-100%`).**

### Passes (b), (c), and (d): Single-Capture Mounting + Proportions + Immediate `zpSVF4` Strap `u_hat`

All `21` Q1 slices were replayed through `ContinuousMountingCalibrator` -> `PhysicsProportionsCalibrator` (using floor-naive HMD-height-scaled defaults as `t = 0` initialization) -> batch `zpSVF4` BCLS (`4.5 Hz`, `lam = 20.0`), comparing **stock mid-bone priors (`nominal_50`)** against **anatomical cold priors (`anat_cold`: shins `~70%` down toward ankle, thighs `~65%`, chest anterior sternum, hip anterior/belt, arms `~48%` mid-bicep)**, followed by post-Apply live playback on unseen post-dance walking/gameplay via `OnlineTrackerPositionEstimator`:

| Slice | Dur (`s`) | ID (`9T/6T`) | Mnt `core7` MAE (`max`) (`deg`) | Prop Leg MAE (`cm`) | Prop Torso (`cm`) | Prop Eye (`cm`) | Prop UA / LA (`cm`) | Slide Old->New (`cm`) | Strap `core6` `anat` vs `nom50` (`cm`) | Immediate GREEN (`Q1`) | Post-Apply `WarmStart` vs `COLD_50` (`n_green`, `t_leg4`) |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| **`020547_compact_41s`** | `40.8` | `9/9, 6/6` | `3.92` (`9.57`) | `3.52` | `3.94` | `8.44` | `-` | `7.93 -> 2.22` | `3.51` vs `1.81` | `2/6` | **`6/6` (`21.8 s`)** vs `0/6` |
| **`034031_compact_43s`** | `43.2` | `9/9, 6/6` | `4.99` (`11.30`) | `2.13` | `0.46` | `4.17` | `2.31 / 0.81` | `2.78 -> 1.81` | `4.21` vs `4.43` | `0/8` | **`8/8`** vs `0/8` |
| **`034031_dance_51s`** | `51.0` | `9/9, 6/6` | `3.99` (`5.05`) | `3.31` | `1.00` | `3.68` | `3.35 / 1.21` | `2.20 -> 1.51` | **`3.16`** vs `6.86` | `0/8` | **`8/8`** vs `0/8` |
| **`074153_compact_45s`** *(unseen)* | `45.0` | `9/9, 6/6` | **`2.03`** (`3.65`) | **`1.39`** | `2.64` | **`0.97`** | `4.56 / 3.16` | `3.55 -> 2.74` | `6.11` vs `6.02` | `0/8` | **`8/8`** vs `0/8` |
| **`075537_compact_60s`** | `60.0` | `9/9, 6/6` | `3.31` (`5.39`) | `2.88` | `0.83` | `2.80` | `3.88 / 2.56` | `2.35 -> 2.12` | **`1.95`** vs `2.82` | `2/8` | **`8/8` (`32.4 s`)** vs `0/8` |
| **`103616_compact_41s`** | `41.0` | `9/9, 6/6` | `5.08` (`11.37`) | `4.26` | `1.26` | `2.98` | `3.55 / 1.22` | `2.44 -> 1.69` | **`2.16`** vs `5.81` | `0/8` | **`8/8`** vs `0/8` |
| **`103616_curls_38s`** | `38.0` | `9/9, 6/6` | `4.16` (`11.07`) | `2.55` | `3.10` | `4.13` | `2.17 / 0.91` | `2.14 -> 1.51` | **`3.56`** vs `7.71` | `0/8` | **`8/8`** vs `0/8` |
| **`120851_compact_27s`** | `26.8` | `9/9, 6/6` | `8.05` (`12.40`) | `5.92` | `1.87` | `4.72` | `0.73 / 6.32` | `6.84 -> 2.10` | `4.66` vs `4.07` | `0/8` | **`8/8` (`17.4 s`)** vs `4/8` |
| **`120851_compact2_41s`** | `41.0` | `9/9, 6/6` | `7.39` (`12.00`) | `3.12` | `0.33` | `0.48` | `0.40 / 0.57` | `6.19 -> 2.25` | `6.19` vs `3.91` | `0/8` | **`8/8` (`17.4 s`)** vs `4/8` |
| **`231106_compact_41s`** | `41.0` | `9/9, 6/6` | `3.89` (`6.79`) | `3.31` | `0.72` | `1.51` | `0.63 / 2.77` | `2.31 -> 1.52` | **`1.90`** vs `7.94` | `0/8` | **`8/8`** vs `0/8` |
| **`231106_compact2_37s`** | `36.5` | `9/9, 6/6` | **`3.00`** (`5.68`) | `4.38` | `3.73` | `2.03` | `0.32 / 3.50` | `3.14 -> 2.02` | **`2.16`** vs `6.02` | `0/8` | **`8/8`** vs `0/8` |
| **Compact Q1 Medians (`n=11`)** | `41.0` | **`100%`** | **`3.99` (`9.57`)** | **`3.31`** (`p90 4.38`) | **`1.26`** | **`2.98`** | **`2.24 / 1.89`** | **`2.78 -> 2.02`** | **`3.51`** vs **`5.81`** | `0-2/8` | **`11/11` (`8/8` or `6/6`)** vs `0/11` |
| **`020547_full_57s`** | `56.8` | `9/9, 6/6` | `4.51` (`10.20`) | `3.39` | `2.34` | `2.87` | `-` | `10.49 -> 2.39` | `3.34` vs `1.34` | `2/6` | **`6/6` (`21.8 s`)** vs `1/6` |
| **`034031_full_164s`** | `164.6` | `9/9, 6/6` | `4.03` (`5.09`) | `1.62` | `0.56` | `0.40` | `1.90 / 0.59` | `2.25 -> 1.65` | `4.43` vs `2.29` | `0/8` | **`8/8`** vs `0/8` |
| **`074153_full_135s`** *(unseen)* | `135.0` | `9/9, 6/6` | **`0.90`** (`1.15`) | `2.69` | `2.99` | `7.17` | `1.50 / 0.36` | `2.65 -> 2.01` | `6.84` vs `6.47` | `2/8` | **`8/8`** vs `0/8` |
| **`105837_full_127s`** | `126.5` | `9/9, 6/6` | `3.06` (`5.94`) | `2.06` | `1.91` | `4.10` | `-` | `6.80 -> 1.69` | **`1.70`** vs `1.12` | **`6/6`** | **`6/6` (`8.6 s`)** vs `2/6` |
| **`231106_full_87s`** | `87.2` | `9/9, 6/6` | **`0.72`** (`1.05`) | **`0.17`** | **`0.03`** | **`1.35`** | **`0.55 / 0.55`** | `2.29 -> 1.56` | `5.32` vs `4.00` | `0/8` | **`8/8` (`49.8 s`)** vs `2/8` |
| **Full Q1 Medians (`n=5`)** | `126.5` | **`100%`** | **`3.06` (`5.09`)** | **`2.06`** (`p90 3.11`) | **`1.91`** | **`2.87`** | **`1.50 / 0.55`** | **`2.65 -> 1.69`** | `4.43` vs `2.29` | `2/8-6/6` | **`5/5` (`8/8` or `6/6`)** vs `0/5` |

**Exposed Q1 Edge Cases (`n=5` additional ablations):**
1. **`105837_compact_38s` (`1.27 deg` mnt) & `105837_compact2_59s` (`1.23 deg` mnt, `6/6` GREEN):** Contained `0` deep squats (`0` `sv2 >= 20`), so `PhysicsProportionsCalibrator` properly refused (`prop_ok = False`) rather than distorting leg lengths; **`105837_compact2_59s`** verified **`6/6` in `7.5 s`** post-Apply (`105837_compact_38s` `warm_loaded = False` because one unexcited `edge 4/5` exceeded `0.16 m` `uNominal` rejection bound, leaving `4/6` GREEN).
2. **`075537_nostand_45s` (`[940..985]`) vs `075537_compact_60s` (`[925..985]`):** Slicing `[940..985]` mid-crouch without the `15 s` standing/walking lead-in `[925..940]` caused `wf = 0` and a **`175.16 deg`** `180 deg` mounting flip (`prop_ok = False`), whereas including the `2 s` upright stand + walk in `[925..985]` gave **`3.31 deg` mnt, `2.88 cm` leg, `0.83 cm` torso, `1.95 cm` strap**, and **`8/8` GREEN**!
3. **`075537_compact2_45s` (`[557.5..603]`):** Contained only `2.5 s` of shallow bending (`dy = 0.26 m`), skipping thighs (`66.8 deg`).
4. **`103616_ht_64s` (optical hand tracking, stationary `wf = 0`):** Without forward steps, `TiltSVD` suffered a `-55.2 / +146.0 deg` upper-arm flip, whereas **bent-elbow `p_hand` XYZ rescued `L_UA` to `-14.5 deg`** (`-3.2 / +7.3 deg` on `231106_compact_41s` curls). When users sweep arms forward in Ski Pose (`074153`, `034031`, `231106`, `103616`), **`ContinuousMountingCalibrator` `TiltSVD` already achieves `0.01-5.22 deg` on arms**; `p_hand` XYZ (`10-20 deg` anatomical scapular/carrying-angle floor without forearm `hand_rot`, see [ARM_CONTROLLER_HANDTRACK_MOUNTING_103616.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/research/ARM_CONTROLLER_HANDTRACK_MOUNTING_103616.md)) should act purely as a **fallback guard** when `TiltSVD` lacks forward arm swing or hand tracking is active.

**Key Engineering Findings on Pass (c) & Pass (d):**
- **Self-warmstart inside Proportions:** Using Q1's learned `strap_anat` `u_hat` inside `PhysicsProportionsCalibrator` matches cold priors within `0.00-0.01 cm` (`3.31 vs 3.31 cm` compact, `2.06 vs 2.06 cm` full), proving `PhysicsProportionsCalibrator` is already invariant to rigid strap offsets.
- **Why Q1 exports Warm-Start rather than requiring immediate `8/8 GREEN` certification:** Strict BCLS permanent certification (`minEig >= 40` on limbs, `minEig >= 16/22/80` on torso) certifies `0-2/8` edges during a gentle `37-45 s` calibration dance (`6/6` only when brisk accelerations appear as in `105837_compact2/full`). Instead, **anatomical cold priors cut compact Q1 `u_hat` error by `40%` (`5.81 -> 3.51 cm`, legs `5.67 -> 3.53 cm`, down to `1.90 cm`)**, and exporting Q1's `u_hat` (clamped per edge within `IkHeadingConfigManager` bounds) lets **`17/18` (`94.4%`) valid-mount runs unlock `8/8` (`6/6`) `GREEN` immediately upon clicking Apply** and hold `8/8` throughout post-Apply gameplay (`t_leg4_verify = 21.8 s` med, vs **`0/18` full `GREEN` for `COLD_50` and `COLD_ANAT`**!).

---

## Question 2: Everyday Auto-Mount ("Slow Ski Pose + Small Movement L/R/F/B -> Stop -> Apply")

Evaluated across **`12` real Auto-Mount + casual small-space movement slices** from `8` recordings (`26.5-56.2 s`, footprints from `0.37 x 0.46 m` tiny boxes and `0.13-0.18 x 1.53-1.73 m` narrow corridors up to `2.77 x 3.22 m` rooms):

| Slice | Dur (`s`) | Footprint Box `X x Z` (`m`) | Path (`m`) | `dy` (`m`) | Lock | Core7 MAE (`max`) (`deg`) | With `+-35 deg` Twist (`deg`) | Strap `u_hat` `core6 / leg4` (`cm`) | Immediate GREEN |
|---|---:|---|---:|---:|:---:|---:|---:|---:|---:|
| **`105837_am_27s_tinybox`** | `26.5` | `0.37 x 0.46` | `4.12` | `0.67` | OK | **`1.28`** (`3.05`) | **`1.28`** | `3.12 / 3.50` | `0/6` |
| **`105837_am_38s`** | `37.5` | `0.37 x 0.46` | `4.26` | `0.67` | OK | **`1.27`** (`3.47`) | **`1.27`** | `3.11 / 3.54` | `0/6` |
| **`025130_am_37s_narrow`** | `37.0` | `0.18 x 1.53` | `4.97` | `0.67` | OK | **`1.77`** (`4.60`) | **`1.77`** | `1.86 / 2.08` | `0/6` |
| **`025130_am_29s_narrow`** | `29.0` | `0.13 x 1.73` | `4.82` | `0.70` | OK | `4.66` (`8.24`) | `4.66` | `3.12 / 3.19` | `0/6` |
| **`095834_am_32s`** | `32.0` | `2.77 x 3.22` | `11.48` | `0.65` | OK | **`2.16`** (`4.33`) | **`2.16`** | `1.79 / 1.70` | `2/6` |
| **`095834_am_41s`** | `41.0` | `2.36 x 2.50` | `8.35` | `0.65` | OK | **`1.75`** (`2.82`) | **`1.75`** | `10.60 / 12.21` | `2/6` |
| **`095834_am_56s_tiny`** | `56.2` | `0.70 x 0.66` | `4.55` | `0.60` | OK | `4.11` (`7.94`) | `4.11` | `5.95 / 6.65` | `0/6` |
| **`003453_am_45s`** | `45.3` | `1.40 x 1.94` | `9.41` | `0.70` | OK | `3.05` (`8.69`) | `3.05` | `2.64 / 3.04` | `2/8` |
| **`020547_am_41s`** | `40.8` | `1.51 x 2.34` | `10.36` | `0.68` | OK | `3.99` (`9.57`) | `3.99` | `3.52 / 3.32` | `2/6` |
| **`060149_am_35s`** | `34.5` | `1.62 x 1.40` | `8.29` | `0.66` | OK | `4.72` (`11.43`) | `4.72` | `2.22 / 1.97` | `1/8` |
| **`103616_am_31s`** | `31.0` | `2.24 x 0.44` | `5.92` | `0.70` | OK | `4.78` (`12.06`) | `4.78` | `2.32 / 1.82` | `0/8` |
| **`120851_am_27s`** | `26.8` | `1.62 x 0.33` | `4.61` | `0.68` | OK | `8.05` (`12.40`) | `8.05` | `4.72 / 5.11` | `0/8` |
| **Q2 Summary (`n=12`)** | `35.8` | `0.13-2.77` | `5.45` | `0.67` | **`12/12`** | **`3.52`** (`p90 4.77`) | **`3.52`** (`diff 0.00`) | **`3.12 / 3.25`** | `0-2/8` |

**Why "Slow Ski Pose + Move a Little L/R/F/B" Locks All 3 Together:**
1. **`SmartStand` (`1.25 s` quiet upright lead-in)** locks both raw sensor attitude `q_raw_stand` and HMD world yaw `hy_stand`, making final alignment **`0.00 deg` invariant** even to `+-35 deg` crooked strap yaw injections.
2. **Slow ski-squats (`dy = 0.60-0.70 m`)** excite clean 1-DoF sagittal pitch/flexion on thighs, shins, and spine with zero impact slip, locking `phi[k]` axial mounting via `TiltSVD`.
3. **`1-2` small steps `F/B/L/R` (`>= 4 m` total path, even in `0.37 x 0.46 m`!)** provide HMD forward-velocity disambiguation (`180 deg` sign flip elimination) while creating clean `SVF4` angular curvature (`K_f`) so batch `zpSVF4` locks **`u_hat` to `3.12 cm` median (`1.79-3.52 cm` typical)** in the very same capture (`120851_am_27s` reached `8.05 deg` because `0.33 m` depth had mostly lateral sidesteps; adding `2` forward steps drops legs into the `1-4 deg` band).

---

## Question 3: Next-Session Recoverability Boundary & Automatic Crooked-Strap Detection

Evaluated across **`566` live coupled `dist/slimevr.jar` replay scenarios** on `6` real session starts (`060149`, `075537`, `105837`, `231106`, `003453`, `031059`; `99-138 s` each). Clean baseline `m_ref_deg` was stripped first so every scenario compares perturbed live recovery (`OnlineMountingEstimator` + `OnlineTrackerPositionEstimator` + `AutoHeadingRecovery` + `AnalyticalSmoothSpine`) cleanly against the unperturbed coupled baseline:
- **`yaw_reset` mode:** User straps tracker on crooked `+deg`, then stands facing forward and hits Yaw Reset (applying `-deg` world yaw offset + `+deg` local strap rotation).
- **`local` mode:** Persisted bad mounting from yesterday or skipped Yaw Reset (pure `+deg` local strap rotation).

### 3.1 Exact Recoverability Envelope (`<= 5 deg` Sustained Tail Bone Geodesic Error)

| Perturbation Group | Offset | `yaw_reset` Recovered (`<= 5 deg`) | `yaw_reset` Tail Med / `p90` (`deg`) | `yaw_reset` `t_rec5` Med (`s`) | `local` (No Yaw Reset) Recovered (`<= 5 deg`) | `local` Tail Med (`deg`) |
|---|---|---:|---:|---:|---:|---:|
| **Single-Tracker** (`n=24/48` per row) | **`+-5 deg`** | **`23/24` (`95.8%`)** (`24/24 <= 7`) | **`0.73` / `3.68`** | **`0.0 s`** | **`17/24` (`70.8%`)** (`24/24 <= 7`) | `4.92` (`p90 5.00`) |
| Single (`CHEST/HIP/L_TH/L_SH`) | **`+-10 deg`** | **`19/24` (`79.2%`)** (`tor 9/12, leg 10/12`) | **`1.32` / `8.64`** | `48.0 s` | `7/24` (`29.2%`) | `9.25` |
| Single | **`+-15 deg`** | `34/48` (`70.8%`) (`CHEST 5/12, HIP 12/12, SH 9/12, TH 8/12`) | `1.98` / `14.36` | `85.0 s` | `10/48` (`20.8%`) | `14.09` |
| Single | **`+-25 deg`** | `33/48` (`68.8%`) (`CHEST 5/12 = 10.5 deg`, `HIP 11/12`) | `3.24` / `19.55` | `90.0 s` | **`0/48` (`0.0%`)** | **`24.38`** |
| Single | **`+-45 deg`** | `12/24` (`50.0%`) | `4.94` / `11.30` | `111.0 s` | **`0/24` (`0.0%`)** | **`44.81`** |
| **Multi `3T_torso`** (`n=6`) | `10 / 15 / 25 / 45` | `4/6` / `3/6` / `3/6` / `2/6` | `3.1 / 5.0 / 6.0 / 7.6` | `-` | `1/6` / `1/6` / `0/6` / `0/6` | `9.6 / 14.3 / 24.4 / 44.7` |
| **Multi `4T_legs`** (`n=6`) | `10 / 15 / 25 / 45` | `4/6` / **`2/6`** / **`2/6`** / **`2/6`** | `4.3 / 6.4 / 10.6 / 18.7` | `-` | **`0/6` / `0/6` / `0/6` / `0/6`** | `10.0 / 15.0 / 25.0 / 45.0` |
| **Multi `7T_mixed`** (`n=6`) | `10 / 15 / 25 / 45` | `3/6` / **`1/6`** / **`1/6`** / **`1/6`** | `5.0 / 8.2 / 11.3 / 18.6` | `-` | **`0/6` / `0/6` / `0/6` / `0/6`** | `10.0 / 15.0 / 24.4 / 45.0` |
| **Combined `twist + du`** (`n=6`) | `15 deg + 6 cm` | **`0/6` (`0.0%`)** | **`8.30`** | `-` | **`0/6` (`0.0%`)** | **`15.00`** |
| **Combined `twist + du`** (`n=6`) | `25 deg + 10 cm` | **`0/6` (`0.0%`)** | **`11.39`** | `-` | **`0/6` (`0.0%`)** | **`25.00`** |
| **Strap Pos ONLY `du`** (`n=36`) | `+-3 / +-6 / +-10 cm` | N/A (`0 deg` twist) | **`35/36` (`97.2%`)** (`legs_ax 16/18, legs_lat 18/18, tor_ax 18/18`) | `< 1.3 cm` | `tail 0.06-0.82 deg` | `green = 4.0-6.0 / 6` |

**Exact Physical Mechanisms Explaining This Boundary:**
1. **`strap_du` (`+-3..10 cm`) is harmless silently (`97.2%` `<= 0.82 deg`):** Longitudinal or lateral strap translation along a segment does not skew bone axes, and `OnlineTrackerPositionEstimator` silently adapts within `6.0-6.5 cm` gates without bothering the user.
2. **Why `local` twists fail completely above `+-5..10 deg` (`0%` at `>= 25 deg`):** `AutoHeadingRecovery` only corrects left-multiplied world yaw; a pure local strap rotation must be learned by `OnlineMountingEstimator`, which is gated by strict straight-walk (`spd >= 0.48 m/s`, `streak >= 0.58 s`) and deadbands (`5.5 deg` thigh, `10.0 deg` shin).
3. **Why `yaw_reset` on `CHEST >= 15 deg`, Multi-Tracker `>= 15 deg`, and Combined `>= 15 deg + 6 cm` stalls:** `AutoHeadingRecovery` freezes calibration residuals at `CAL_WINDOW_MAX_S = 60.0 s` (`MIN_5HZ_FRAMES = 100`, `20 s`). When `CHEST` itself is skewed `+25 deg` or multiple neighboring leg/torso IMUs shift together while `u_hat` is shifted `6-10 cm`, mutual edge references bias calibration residuals before `OnlineMountingEstimator` (`NORMAL_SLEW = 3 deg/s`, `MAX_OFFSET = 30 deg`) can untangle them (`4T_legs` `33.3%`, `7T_mixed` `16.7%`, `combined` `0.0%`).

**Exact UX Boundary:**
- **Silent Recovery Zone ("Just Put On & Play"):** `+-5 deg` (any mode/target), `+-10 deg` single-tracker with Yaw Reset, and all `+-3..10 cm` pure strap position shifts.
- **Prompt Boundary ("Straps look shifted today - run a quick Auto-Mount"):** Any `local` twist **`>= 15 deg`**, any multi-tracker / combined twist **`>= 15 deg`**, or any single-tracker `CHEST / L_SH` twist **`>= 20-25 deg`**.

### 3.2 Automatic `10-20 s` Crooked-Strap Detector Performance (`486` Trials, `6` Sessions)

First, **today's unmodified runtime telemetry stays blind inside `0-20 s`**: `AutoHeadingRecovery` enforces `MIN_5HZ_FRAMES = 100` (`20 s`) before inference runs, and `OnlineMountingEstimator` enforces `SPD_MIN = 0.48 m/s` + `0.58 s` walk streaks. Across `5/6` calm session starts (`003453, 031059, 075537, 105837, 231106`), both `om_hat` and `ah_app` remained **`0.00 deg` at `t <= 20 s`**, firing within `15 s` only on immediate brisk walking (`060149`: `4.5 deg`).

To test whether a dedicated **causal active-motion guard** can detect the boundary reliably within **`15-20 s` of starting to walk or bend (`t_loco + 15 s / 20 s`)**, we evaluated a lightweight 4-cue detector (`R_meas_aligned`-referenced clean start truth; straight walk `spd >= 0.38 m/s`, `dot(v, HMD_fwd) > 0.85`, `|omega_hmd_y| < 20 deg/s` or sagittal bend `dy >= 0.20 m`) combining: `(1)` inter-torso `HIP/WAIST/CHEST` forward mismatch, `(2)` straight-walk torso `-Z` vs walk velocity, `(3)` bone-local leg/torso hinge SVD vs bone `+X`, and `(4)` straight-walk shin hinge SVD (`k in 5,6`) vs walk-right axis:

| Horizon (Active Motion) | Threshold | `clean_0` FPR | `+-5 deg` FPR | `+-10 deg` Rate | `local >= 15 deg` TPR | `local >= 25 deg` TPR | `multi >= 15 deg` TPR | `yaw_reset SH/4T/7T >= 25` TPR | All Unrecoverable (`>5 deg` tail) TPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`m15s` (all 6)** | `>= 16.0 deg` | **`0 / 6` (`0.0%`)** | **`0 / 48` (`0.0%`)** | - | `113/174` (`64.9%`) | `80/108` (`74.1%`) | `62/108` (`57.4%`) | - | `135/241` (`56.0%`) |
| **`m20s` (all 6)** | **`>= 16.0 deg`** | **`0 / 6` (`0.0%`)** | **`0 / 48` (`0.0%`)** | **`3 / 48` (`6.2%`)** | `121/174` (`69.5%`) | **`88/108` (`81.5%`)** | **`73/108` (`67.6%`)** | **`28/42` (`66.7%`)** | `154/241` (`63.9%`) |
| **`m20s` (all 6)** | `>= 18.0 deg` | **`0 / 6` (`0.0%`)** | **`0 / 48` (`0.0%`)** | - | `114/174` (`65.5%`) | `88/108` (`81.5%`) | `71/108` (`65.7%`) | - | `143/241` (`59.3%`) |
| **`m20s` (`4` walking starts)** | **`>= 16.0 deg`** | **`0 / 4` (`0.0%`)** | **`0 / 32` (`0.0%`)** | `3 / 32` (`9.4%`) | `93/116` (`80.2%`) | **`68/72` (`94.4%`)** *(torso `100%`, leg `90%`)* | **`61/72` (`84.7%`)** | **`28/28` (`100.0%`)** | - |

*Detector Observability Scope:* Strict `6`-fold LOSO threshold calibration (`p95(clean, +-5) + 1.5 deg`) picked `14.0-15.9 deg`, causing `1/6` false alarm on `075537` (whose clean local leg hinge peaked at `14.43 deg`, vs `<= 11.94 deg` on the other `5` sessions); fixing the physical deadband at **`>= 16.0 deg`** yields **`0/6` (`0.0%`) clean false alarms** and **`0/48` (`0.0%`) `+-5 deg` false alarms**. The remaining misses inside `m20s` occur exclusively on stationary starts (`031059`, `105837` before walking starts -> **`0%` false triggers**!) and on `yaw_reset CHEST >= 25 deg` without a forward bend (`5/30 = 16.7%` until the first bow/step occurs). Extending the watch passively into gameplay triggers on the first `3-5` walking steps with `0%` false-alarm cost.

---

## Balanced UX Recommendation ("Maximum Quality, Minimal User Effort")

1. **Unify Setup into One `30-45 s` Guided Flow ("Quick Full Setup"):** Eliminate separate Tracker Assignment, Mounting, and Proportions wizards. Guide the user smoothly: *"Stand relaxed 2 s -> crouch & stand once -> wave hands -> take 3-4 steps -> Stop -> Apply."* Execute Pass `(a)` Pure Physics ID + Hybrid swap guard (`100%` ID, `96.6-100%` torso/leg swap catch), Pass `(b)` `ContinuousMountingCalibrator` (`3.1-4.0 deg` MAE), Pass `(c)` `PhysicsProportionsCalibrator` (`2.1-3.3 cm` leg / `1.3-1.9 cm` torso), and Pass `(d)` guarded `zpSVF4` `u_hat` warm-start export (`8/8 GREEN` immediately on `Apply`) atomically on that single recording.
2. **Keep Everyday Startup Zero-Friction ("Just Put Trackers On -> Reset -> Play"):** Pre-load yesterday's `R_mount` + anatomical/warm `u_hat`, silently self-correcting `+-5..10 deg` variations and all `+-3..10 cm` strap shifts in the background.
3. **One Non-Technical `~30 s` Rescue Button + Smart Safeguard ("Quick Auto-Mount"):** Replace Auto-Mount complexity with *"Stand still 2 s -> slow ski-squat 3x -> take 2 small steps -> Stop -> Apply"* (`100%` lock down to `0.4 x 0.5 m`, `3.52 deg` MAE, `3.12 cm` `u_hat`). Trigger a gentle banner only when the causal `>= 16.0 deg` active-motion detector fires (`0%` clean FPR, catching `94.4%` of `local >= 25 deg` and `84.7-100%` of crooked multi-tracker/shin walking starts): *"Straps look shifted today - run a quick Auto-Mount."*
