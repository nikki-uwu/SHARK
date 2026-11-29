# Proportions, Floor-Observability & Calibration Physics Audit (`alpha/v1` @ `1dc83fb63`)

- **Date:** `2026-11-29`
- **Target Head:** `1dc83fb63` (`fix(ik): physical standing floor-closure proportions, controller arm guard, shift silence, and continuous HumanSkeleton gate`) on [SlimeVR-Server](../../../SlimeVR-Server) (`dist/slimevr.jar`).
- **Consolidated Audit Scope (Self-Contained, Read-Only):**
  - Static code, constants, priors, `HumanSkeleton` FK convention mapping, and cross-module floor/height dependency audit (`PhysicsProportionsCalibrator.kt`, `FirstTimeSetupCalibrator.kt`, `IkHeadingManager.kt`, `SkeletonConfigManager.kt`, `HumanSkeleton.kt`, `LegTweaks.kt`, and all coupled calibration/runtime estimators).
  - Full `27`-capture / `77`-slice real corpus inventory, HMD/Guardian floor forensics, and `1,495`-run compiled `slimevr.jar` floor-shift, tilt, and mid-jump stress-test.
  - First-principles `23`-parameter Jacobian SVD observability proof (`6T`..`9T_foot_arm`) and `503`-case multi-height CMU MoCap ground-truth audit (`148..198 cm`, `short_leg` / `balanced` / `long_leg`, `6T` / `7T` / `9T`, and `-50..+50 cm` floor perturbations).

---

## Executive Answer & Nikki's Decision Fork

### 1. Can Calibration Recover True Proportions Completely WITHOUT Floor Height?
**No - proven both algebraically (Jacobian nullspace) and empirically across CMU MoCap (`148..198 cm`) and all `27` real recordings.**

- **Exact Unobservable Subspace (`obs_fraction = 0.000`):** Without foot IMUs (`6T`/`7T`/`9T`) and without a valid VR floor `y_floor`, **`h_ankle_to_floor`** (~`4.5..7.5 cm`, the difference between the rotating knee-to-ankle tibia `L_tibia` and SlimeVR's knee-to-floor `LOWER_LEG = L_tibia + h_ankle_to_floor`) sits in the **strict nullspace** of every flat-foot squat, bow, stand, and open-chain sitting swing (`p_sole(t) - mean(p_sole)` cancels constant `R_ft_0 * [0, -h_ankle_to_floor, -footLength]` identically). Even during walking heel-rise toe-pivots without foot IMUs (`M6`), eliminating unknown per-frame foot pitch yields severe degeneracy (`cond = 14.7..66.7`, Cramer-Rao `std = 1.69..21.55 cm`, plus `+7.06..+26.63 cm` metatarsal rocker bias). Adding foot IMUs (`9T_foot`) restores `rank = 6`, `cond = 1.00`, and `obs(h_ankle_to_floor) = 1.000` at `fl = 0`.
- **What motion ALONE DOES recover cleanly (`fl = 0`):** `headShift`, `neckLength`, `(upperChestLength + chestLength)` sum, `waistLength` (weakly separated from `hipLength` in `7T/9T`, `sv = 0.0179`), `upperLegLength`, `L_tibia` (rotating shin), `hipsWidth` (requires hip yaw/roll), `upperArmLength`, `lowerArmLength`, `shouldersWidth`, and `shouldersDistance` (the last two currently left fixed/discarded in `PhysicsProportionsCalibrator.kt`).
- **Exact residual error when VR floor is ignored (`DiffOnly`):**
  - **CMU `9T` (`148..198 cm`, `tight_2deg`):** `neck` (`0.03..0.39 cm`), `torso` (`0.57..0.80 cm`), and `upperLeg` (`0.55 cm` `DF` MAE) are recovered cleanly, but `lowerLegLength` / `eyeHeightCm` carries a systematic **`-2.58 +- 0.97 cm` (`-1.60%`)** deficit (`lowerLeg` MAE `3.77 cm`) because `ankleOffsetM = clamp(0.025 * curH, 3.2, 4.8) cm` (`PhysicsProportionsCalibrator.kt:1690`) trails `0.036 * H` (`5.33..7.13 cm`) and interacts with `L_sn - 1.18 * L_th`.
  - **CMU `6T` (`no waist tracker`):** Virtual `0.55 Hip + 0.45 Chest` slerp (`PhysicsProportionsCalibrator.kt:2216`) overshoots `DiffOnly` eye height by **`+6.80 cm` (`clean`) / `+7.23 cm` (`tight_2deg`)** (`lowerLeg` MAE `5.95 / 4.57 cm`).
  - **Real Corpus (`dedicated_13`):** Pure-differential `eyeHeightCm` averages `160.55 +- 4.11 cm` (`real = 171.53 +- 4.39 cm`, range `154.77..167.05 cm`), vs `163.36 +- 2.11 cm` (`real = 174.53 +- 2.26 cm`, matching Nikki's `~175..176 cm` stature and `vrconfig.yml` `164.50 cm`) when TrueGuardian floor is used. When `sv3[2] < 11.5` (`ankleM` snaps to `0`) or `bends_only` occurs, `DiffOnly` diverges `-12..-27 cm`.

### 2. Is Floor Height Needed, and How Should Bad Floors Be Detected & Handled?
**Yes - a valid VR floor is genuinely required** to pin the unobservable `h_ankle_to_floor` (`~5..7 cm`) and `6T` waist error (`HumanSkeleton` upright `LEFT_FOOT.y = 0` strictly requires `userHeightFromOffsets == eyeHeight`), cutting CMU `9T` `eye` MAE from `2.58 -> 0.01 cm` and `lowerLeg` MAE from `3.77 -> 1.86 cm`, and halving real `dedicated_13` stature scatter (`4.11 -> 2.11 cm`).

**However, `1dc83fb63` currently has four critical floor-handling defects:**
1. **Proportions Modal closed-loop self-pinning bug (`IkHeadingManager.kt:806`):** `FirstTimeSetupCalibrator.kt:784, 1124` fixed `floorY = 0.0`, but `IkHeadingManager.handleProportionsAction("stop")` (`806`) STILL passes `skeleton.legTweaks.floorLevel.toDouble()`. Because `LegTweaks.preUpdate()` (`LegTweaks.kt:307`) sets `floorLevel = avg(footY) + 0.0025f = phY_reset - OLD_userHeight + 0.0025f`, Pass 3 pulls calibrated bones back toward the **old uncalibrated height** (if `<= 10 cm` diff) or emits a false floor-mismatch error (if `> 10 cm` diff).
2. **`10 cm` hard cliff + overwhelming `pFloor = 40,000 * nEff` stiffness (`PhysicsProportionsCalibrator.kt:1726-1751, 3167-3171`):** Inside `[-9.5, +9.5] cm` floor error, Pass 3 (`sigma = 0.5 cm`, ~20x-100x stiffer than the kinematic data) leaks **`99.8%` (`0.998x`)** of VR floor errors (including Nikki's actual `-5..-7 cm` Quest Guardian sessions!) directly into bone lengths (`~34%` thigh, `~49%` shin, `~17%` torso), then jumps discontinuously by **`~9.5 cm`** across `+-10 cm` and overwrites `floorOffsetFromEyeM` at line `1750`.
3. **Asymmetric gate from `+2.58 cm` ankle-prior deficit:** On CMU `9T`, `+2.58 cm` `preGateFloorOffset` shifts the `+-10 cm` boundary to **`-12.6 / +7.4 cm`** (`-10.5 cm` floor error passes `0%` tripped -> `10.03 cm` eye MAE; `+9.5 cm` trips `100%`).
4. **Conditioning-blind detection:** Weak `bends_only` (`sv3[2] = 1.9..2.2`) overshoots `DiffOnly` by `+15..+27 cm` (false-alarming at `0 cm` and masking `+25 cm` floor errors), while `sv3[2] < 11.5` drops `ankleM -> 0` and expands real `dedicated_13` discrepancy to `+9.18 cm`.

**Recommended Path Forward ("Condition-Gated Floor Trust + Debiased Sus-Floor Alert"):**
- Fix `IkHeadingManager.kt:806` to pass `floorY = 0.0`.
- Raise `ankleOffsetM` prior from `0.025 * curH` (`3.2..4.8 cm`) to `~0.035 * curH` (`4.5..6.8 cm`) and include `hAnkM` / `FOOT_SHIFT` consistently in bout detection & `evalFootSlideRmsCm`.
- Only evaluate `"your floor looks off by ~X cm, please recalibrate"` and floor-rejection when **`sv3[2] >= 11.5 && !bendsOnly && headTurnFrames > 0`** (and account for `6T` virtual waist offset). Under those conditions on CMU (`148..198 cm`, `9T`), debiasing lifts `|fs| = 5 cm` detection to **`AUC = 1.0000`**, achieving **`100% TPR / 0% FPR` at `|fs| = 8..10 cm`** (`thr ~ 5-6 cm` / `3-4%` of `dfEye`), while on real `dedicated_13` (`sv3[2] >= 11.5`), raw `5 cm` FP drops once debiased (`[-1.20, +2.95] cm` on clean `headTurns > 0` captures, separating Nikki's `-5.2..-7.1 cm` Quest Guardian sessions cleanly from `0 cm` sessions!).
- Soften or warn rather than hard-cliffing at `10 cm`, and fix the active box-clamp stall (`3290-3298`) for `148 cm` short users.

---

## 1. Inventory of Labeled Calibration Slices & HMD/Floor Forensics (26 Indexed / 27 On-Disk Captures)

### 1.1 Corpus Inventory Reconciliation (`77` Candidate Slices)
- **`etalon/` curated corpus ([events.csv](../../etalon/events.csv), [events_extended.csv](../../etalon/events_extended.csv), [timeline_all.csv](../../etalon/timeline_all.csv)):** Indexes **26** `.slimebin` captures (`095645`..`044516`, `821` / `1,401` events, `3,522` timeline segments; `5,513,015` frames, `9.7263 hr`, `67` resets per [etalon/README.md](../../etalon/README.md)).
- **27th `.slimebin` on disk:** [rec_2026-11-26_074153.slimebin](../../sessions_highrate/rec_2026-11-26_074153.slimebin) (`301.9 s`, `161.86 Hz`, commit `ab444368`) is a genuine `PhysicsProportionsV2` First-Time Setup capture (`rigid_pip_active == 0` over `[91.285..211.204 s]`, `rc = 1` at `236.93 s`). Additionally, `2026-11-29_044516` (`E809..E821` without `calib_*` event tags) is a dedicated `PhysicsProportionsV2` FTS capture (`pip_off [10.897..87.842 s]`, `rc = 1 @ 100.989 s`).
- **Complete `77`-interval catalog across all layers:**
  - **`calib_automount` (`22`):** `095834` (`E177`, `E178`, `E014`), `102938` (`E033`, `E036`), `105837` (`E056`), `230708` (`E089`), `020547` (`E125`), `025130` (`E129`, `E139`), `043013` (`E156`), `034031` (`E462`, `E181`, `E467`, `E185`), `231106` (`E478`, `E482`, `E191`, `E504`, `E218`), `003453` (`E244`), `120851` (`E511`).
  - **`unlabeled_fts_autobone` (`5`):** `074153_test_0_211` (`0.0..211.2 s`), `074153_test_70_211` (`70.0..211.2 s`), `074153_fts_pipoff` (`91.285..211.204 s`), `044516_fts_0_100` (`0.0..100.989 s`), `044516_fts_pipoff` (`10.897..87.842 s`).
  - **`tl_calib_cluster` (`16`):** `095834_ski_win`, `102938_ski_win`, `105837_ski_win`, `230708_ski_win`, `025130_mount1_win`, `031027_rc1_squat`, `072652_early_cal`, `234658_squats_3x`, `003453_end_soft_ski`, `031059_1600_deep_ski`, `065729_kneel_crouch`, `075537_end_ski`, `103616_ski12_232`, `103616_cleanski_296`, `232252_start_ski`, `004611_end_ski`.
  - **`tl_bends_cluster` (`6`):** `095834_bends_win`, `105837_bends_win`, `214714_bends_crouch`, `065729_bends`, `060149_bends_arms`, `234953_bends`.
  - **`negative_control` (`7`):** `095645_neg_walk`, `102938_neg_bends_nothigh`, `230708_neg_rises`, `032604_neg_walk`, `031027_neg_standup_kn`, `043013_neg_sit`, `072652_neg_crouch_walk`.
  - **`calib_strap_learn` (`21`):** Long wear / `OnlineTrackerPositionEstimator` strap-learning spans excluded from proportions solving.
- **Stage 1 validation outcomes (`56` non-`strap_learn` candidate slices tested at `stride = 1` with `dist/slimevr.jar` @ `1dc83fb63`):**
  - **`41` solved `ok = true`** (covering `22/27` unique captures).
  - **`15` rejected cleanly (`ok = false`):** all `7/7` `negative_control` slices (`095645_neg_walk` `5/9` mounting skip, `102938_neg_bends_nothigh` `8/9` skipped `L_UL`, `230708_neg_rises` `7/9`, `072652_neg_crouch_walk` `7/9`, `032604_neg_walk` `sv=[4.7, 4.1]`, `031027_neg_standup_kn` `sv=[9.8, 9.0]`, `043013_neg_sit` `sv=[15.7, 4.2]`), all `4` short `3.5..4.5 s` active-only automount crops without pre-stand (`095834_E177/E178`, `102938_E033/E036`: `dynDur = 0.00 s` after `0.35 s` SVF trim), and `4` non-calibration excerpts (`065729_kneel_crouch` `7/9`, `065729_bends` `7/9`, `234953_bends` `8/9`, `004611_end_ski` `sv=[18.3, 9.8]`).
- **Controller availability:** `9` captures have `0%` hands (`095645..105837, 214714, 020547, 025130, 031027, 043013`), `2` have partial hands (`230708` `23.5% L / 25.5% R` overall and `0%` inside `E089`/`ski_win`; `032604` `14.0% L / 14.9% R`), and `16` (`072652, 034031..044516`) have `~100%` hands (`99.7..100%`).

### 1.2 HMD Standing Height, Guardian Floor Eras, Tilt & Glitches (`27` Sessions)
Every `.slimebin` logs SteamVR/OpenXR world `native_pos[:, 0, 1]` (`+Y` up, [read_highrate_rec.py](../../tools/read_highrate_rec.py)). All `27` captures share the same `~175..176 cm` wearer (`%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml` `hmdHeight = 1.645 m`), so standing `p_hmd.y` variation directly reflects playspace Guardian floor shifts between capture days:

| Session Era (Captures) | `cfg_eye` (`cm`) | Standing `hy_med` (`cm`) | `pre_foot_y` (`cm`) | Root Cause / Floor State |
|---|---:|---:|---:|---|
| `2026-11-23 am` (`095645`) | `158.00` | `224.73` | `+60.95` | Elevated playspace (`~+61 cm`); `0..0.494 s` `(0,0,0)` HMD freeze + `228.64 cm` startup teleport |
| `2026-11-23 am` (`095834, 102938, 105837`) | `163.12` | `227.30..228.35` | `+63.66..+63.98` | Elevated playspace (`~+64 cm` Guardian offset) |
| `2026-11-23/24` (`214714, 230708, 032604`) | `163.12` | `213.71..219.59` | `+55.09..+57.35` | Guardian floor ~8 cm lower (`~+55..+57 cm` offset) |
| `2026-11-25 am` (`020547, 025130, 031027, 043013`) | `163.12` | `236.74..240.69` | `+75.56..+77.11` | Elevated Guardian (`~+76..+77 cm`) |
| `2026-11-25 07:26` (`072652`) | `163.12` | `219.58` | `+56.50` | Elevated `~+56.5 cm`; slow Guardian time drift `-3.52 cm` over `62.2 min` (`R^2 = 0.566`) |
| `2026-11-26 03:40` (`034031`) | `161.38` | `161.42` | `+9.12` | Near-`0 cm` Guardian (`+9.12 cm` pre-foot Y comes from un-reset `rc=0` legs + `LL=42.33 cm`) |
| `2026-11-26 07:41` (`074153`) | `148.46` | `157.34` (`p90 160.76`) | `+8.19` | Near-`0 cm` Guardian (`cfg_eye = 148.46 cm` from older AutoBone run) |
| `2026-11-26..28` (`231106..103616`, 8 caps) | `164.50` | `157.24..159.69` | `-5.22..-7.12` | **Quest Guardian floor `~5..7 cm` ABOVE `0`** relative to `164.50 cm` calibrated stature |
| `2026-11-28 12:08` (`120851`) | `164.50` | `218.39 -> 215.00` | `+53.86` | Elevated `~+54 cm`; in-session headset shift at `113..129 s` (`-3.39 cm` HMD, `-2.34 cm` neck pivot) |
| `2026-11-28/29` (`232252, 234953, 004611`) | `164.50` | `168.48..172.50` | `+6.01..+7.68` | Guardian `~+6..+7 cm` (`004611` notes `y_stand = 1.717 m`, `y_floor = 0.062 m`) |
| `2026-11-29 04:45` (`044516`) | `153.76` | `160.06` | `+6.84` | Near-`0 cm` Guardian (`cfg_eye = 153.76 cm` saved by live `51cab97d` floor-free AutoBone) |

- **Floor Plane Tilt & Time Drift:** Across `21` captures with `>= 0.40 m` `(X, Z)` standing span (`bu_x_span_m = 0.71..3.87 m`, `bu_z_span_m = 0.60..3.63 m`), fitted neck-pivot plane tilt is **`0.06..2.11 deg`** (`1.0..36.9 mm/m`, `R^2 = 0.005..0.667`); `3` narrow Z-corridor captures (`074153`, `231106`, `044516`) show `-0.47`, `+0.27`, and `+1.04 deg` slopes (`no >= 5 deg` tilted floors exist in the real corpus). Time drift stays within `-1.26..+2.11 cm` on `25/26` multi-sample sessions (max `-3.52 cm` over `62.2 min` on `072652`).
- **Calibration Glitches:** `004611_end_ski` suffers a `0.127 s` (`22`-frame) HMD freeze + `8.80 cm` jump (`2273.26 s`, causing `ok = false` `sv = [18.3, 9.8]`); `034031_E462/E181/E467` contain a `5.62 cm` HMD jump and `1265.5 ms` HIP stale burst (`034031_E467`, still solves); `230708_E089` contains a `3.96 cm` HMD jump.

---

## 2. First-Principles Jacobian Observability & Multi-Module Floor Dependencies

### 2.1 Exact Jacobian SVD Observability (`23` Parameters)
Central-difference Jacobians (`eps = 1e-6 m`, normalized by `1 / sqrt(N)` per residual block so singular values do not inflate with frame rate) evaluated across `M_FULL_CALIB` (head yaw/pitch/roll `M2` + 3D squats/hip yaw-roll `M5` + arm reaches/curls/wrist tilt `M9` + straight-leg bows `M4`, `400` frames):

| Topology | Active Closure Loops | Rank (`fl=0`) | Nullity (`fl=0`) | Min Nonzero SV (`fl=0`) | Rank (`fl=1`) | Nullity (`fl=1`) | Min Nonzero SV (`fl=1`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `6T_rigid` (`R_wa=R_ch`, no arms/feet) | Head + Lower-body | 8 | 15 | 0.1017 | 9 | 14 | 0.1001 |
| `6T_interp` (`R_wa=slerp(hip,ch)`, no arms/feet) | Head + Lower-body | 9 | 14 | 0.0173 | 10 | 13 | 0.0206 |
| `7T` (`HIP+WAIST+CHEST+legs`, no arms/feet) | Head + Lower-body | 9 | 14 | 0.0177 | 10 | 13 | 0.0193 |
| `9T` (`7T + L/R_UA + controllers`) | Head + Lower-body + Arms | 15 | 8 | 0.0179 | 16 | 7 | 0.0194 |
| `9T_foot` (`9T + L/R_FOOT IMUs`, incl. `M6`) | Head + Lower-body + Arms + Feet | 16 | 7 | 0.0160 | 17 | 6 | 0.0181 |
| `9T_foot_arm` (`9T_foot + L/R_LA IMUs`) | Head + Lower-body + Vector Arms + Feet | 16 | 7 | 0.0162 | 17 | 6 | 0.0184 |
| `STOCK9T` (`HumanSkeleton` fallback `footBone=R_sh`) | Same as `9T`, wrong foot rot | 15 | 8 | 0.0179 | 16 | 7 | 0.0193 |

Per-parameter observability fraction `obs_fraction = sqrt(1 - ||P_null e_j||^2)` across `M_FULL_CALIB`:

| Parameter Group | `6T_rigid` (`fl=0/1`) | `6T_interp / 7T` (`fl=0/1`) | `9T` (`fl=0/1`) | `9T_foot` (`fl=0/1`) | Governing Physical Mechanism / Nullspace |
|---|---|---|---|---|---|
| `headShift`, `neckLength` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | Yaw (`sv=0.811`) separates `headShift`; pitch (`sv=0.460`) separates `neckLength` |
| `upperChestLength`, `chestLength` | `0.577` | `0.707 / 0.707` | `0.707 / 0.707` | `0.707 / 0.707` | **Exact split nullspace** `(upperChest - chest)` without `UPPER_CHEST` IMU |
| `waistLength`, `hipLength` | `0.577` / `1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | Weakest lower-body mode `[0.786*waist - 0.578*hip - ...]` (`sv = 0.0179`) |
| `hipsWidth` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | **Exact nullspace (`0.000`) in pure sagittal motion** (`M3`); needs hip yaw/roll |
| `upperLegLength`, `lowerLegRotLength`, `footShift` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `0.000` in straight-leg bows (`M4`); unlocked by knee/shin flexion (`sv ~ 0.10..0.50`) |
| **`h_ankle_to_floor`** | **`0.000` / `0.707`** | **`0.000` / `0.707`** | **`0.000` / `0.707`** | **`0.000` / `0.707`** *(flat)* / **`1.000` (`M6`)** | **Exact flat-foot nullspace at `fl=0`**; at `fl=1`, coupled strictly to `(h_ank - y_floor)` |
| `footLength` | `0.000 / 0.000` | `0.000 / 0.000` | `0.000 / 0.000` | `1.000 / 1.000` | Cancels under constant `R_ft = I` (Note: stock `HumanSkeleton` copies `R_sh`!) |
| `y_floor` | `0.000 / 0.707` | `0.000 / 0.707` | `0.000 / 0.707` | `0.000 / 0.707` | Only observable via difference `(h_ankle_to_floor - y_floor)` |
| `upperArm`, `lowerArm`, `shWidth`, `shDist`, `ctrlY`, `ctrlZ` | `0.000` | `0.000` | `1.000 / 1.000` | `1.000 / 1.000` | Straight circles (`M8`) leave `ctrlZ = 0.000`; curls+wrist (`M9`) leave `[-0.728*cy + 0.681*la]` weak (`sv=0.0358`) |
| `chestOffset`, `hipOffset`, `elbowOffset`, `skeletonOffset` | `0.000` | `0.000` | `0.000` | `0.000` | Open-chain computed-tracker leaf offsets (`100%` exact nullspace) |

- **Heel-Rise / Walking Toe-Pivot (`M6`, pivoting on stationary metatarsal/toe joint):** Eliminating unknown per-frame foot pitch `theta_ft(t)` exposes extreme degeneracy **without foot IMUs (`9T`)**, vs exact conditioning **with foot IMUs (`9T_foot`)**:

| Regime & Peak Heel-Off Pitch | Mode | `sv_1, sv_2` | Condition Number | Cramer-Rao `std(h_ank)` @ `1 cm` FK noise | `4 cm` Metatarsal Rocker Bias on `h_ank` |
|---|---|---|---:|---:|---:|
| `10 deg` (toe-off start) | `No foot IMU` (`9T`) | `0.1233, 0.0018` | **66.70** | **21.55 cm** | **+26.63 cm** |
| `20 deg` (normal push-off) | `No foot IMU` (`9T`) | `0.2458, 0.0074` | **33.32** | **6.32 cm** | **+14.01 cm** |
| `45 deg` (deep heel rise) | `No foot IMU` (`9T`) | `0.5435, 0.0369` | **14.73** | **1.69 cm** | **+7.06 cm** |
| `60 deg` (extreme tip-toe) | `No foot IMU` (`9T`) | `0.7125, 0.0649` | **10.98** | **1.09 cm** | **+5.68 cm** |
| `20 deg` | `With foot IMU` (`9T_foot`) | `0.2459, 0.2459` | **1.00** | **0.41 cm** | `0.00 cm` (known `R_ft`) |
| `45 deg` | `With foot IMU` (`9T_foot`) | `0.5447, 0.5447` | **1.00** | **0.18 cm** | `0.00 cm` (known `R_ft`) |

- **Sitting / Open-Chain Leg Swings (`M7`):** Even with `35 deg` shin swings and `25 deg` ankle flexion, neither `fl = 0` nor `fl = 1` anchors `p_sole(t)` (`rank = 1`, `obs(h_ankle_to_floor) = 0.000`, `obs(L_tibia) = 0.000`).
- **`u_hat` Strap Offsets + Pelvis (`11`-DOF `[hipsWidth, hipLength, r_hip, r_lth, r_rth]`):** Accel transport yields `rank = 0/11` static, `6/11` sagittal (`hipsWidth` & lateral X in nullspace), and `10/11` in full 3D motion leaving **only `[0.707*hipLength - 0.707*r_hip_y]`** unobservable.
- **Mounting Angles (`12`-DOF `[yaw, tiltX, tiltZ]` on `CH, L_TH, L_SH, L_UA`):** `rank = 8/12` static (`4` yaws unobservable), `9/12` bends-only, `12/12` (`min_sv = 0.0092`) with squats + arm raises.

### 2.2 Floor & Height Dependencies in Companion Modules
All non-Proportions IK modules were traced across `(F1) Static -50 cm`, `(F2) Static +50/+85/+115 cm`, `(F3) Tilted Floor`, and `(F4) Mid-Session -50 cm Jump`:

| Module (`file:lines`) | Bone-Length Coupling | Static `-50 / +50 cm` Floor | Tilted Floor (`F3`) | Mid-Session `-50 cm` Jump (`F4`) |
|---|---|---|---|---|
| `ContinuousMountingCalibrator.kt` (`305, 912-974, 1339-1647, 1885-2433, 2671-3281, 4163-4449`) | `headShift, neckLength, shWidth, shDist, upperArm, lowerArm` (`solveUpperArmFromHandXyz`), all `9` bones (`buildStrapWarmStartFromOutcome`) | At `-50 cm` (`yStand=2.10 m`), `minHmdY <= 0.82*yStand=1.722 m` **rejects a `30 cm` squat**; at `+115 cm` (`yStand <= 0.50 m`), falls back to `yStand=1.60 m` | Downhill lowers `ph.y` below `0.85/0.78*yStand`, dropping walk frames from `MermaidWalkPolish` / `NonSquatWalkFallback` & breaking `torsoYawRad` | Permanently breaks `>= 0.78*yStand` upright/walk masks (`torsoYawRad`, `nonWalkMask`, `MermaidWalkPolish`), misclassifying walking as squats |
| `BlindTrackerAutoId.kt` (`722-744, 902-920, 1710-1907`) & `LiveSwapMonitor` (`IkHeadingManager.kt:543`) | **None** (hardcodes `0.13 / 0.08` neck, free `[0.14..0.42]` hand sphere) | `-50 cm` immune; `+50 cm` on `1.60 m` user (`1.10 <= 1.15`) hits `(phy - yFloorM) > 1.15` wall, forcing `evalLeg/ArmTurningLock` to `mLeg/mCh` bent-pose fallback | Biases `upS`/`upLeg` (`hyThr = p85 - 0.12`) toward higher room side | Splits `upS`/`upLeg` to pre-jump half; `dpH > 0.25` interpolates `phRaw`, ringing `4.2 Hz` `zpSVF4` across jump edge |
| `OnlineTrackerPositionEstimator.kt` (`1221-1338, 2436-2459, 2910-2946`) | All `9` bones (`uNominal`, `edgeCharLen`, `ahF` neck shift, anatomical clamps; minor live `boneChestLen` vs batch `upperChest+chest` discrepancy) | `-50 cm` immune; `+85 cm` (`phY <= 0.80`) blocks `yStandRef` init (note `yStandRefSamples < 5` keeps `heightOk = true`) | Downhill `> 16%` below `yStandRef` forces `heightOk = false` | **`yStandRef` freezes permanently** (`< 0.88 * yStandRef`), disabling online strap learning, slip checks & CoM updates until reset |
| `OnlineMountingEstimator.kt` (`352-369, 961-1129`) | **None** | Survives `+-50 cm` for `1.60 m`; **`+85 cm` (`phY <= 0.80`) bricks all 3 zones permanently** | Downhill `> 18%` drops `hRatio < 0.82/0.80`, muting walk zones & expiring `recentlyUpright` (`5 s`) | **`yStandEma` freezes forever** (`< 0.82 * yStandEma`), killing Zones 1B, 2, 3 and expiring Zone 1A (`onYawOrRecenterPause` does not reset `hasStandY`) |
| `FirstTimeSetupCalibrator.kt` (`737-822, 1124-1170`) | Triggers `Proportions -> setNominalPriorsFromSkeleton -> warmStart -> onMountingApplied` | Passes `floorY = 0.0`; `+-50 cm` trips `> 0.10 m` gate cleanly (`DiffOnly`), while `<= 10 cm` passes into Pass 3 | Shift-invariant (`standYRef - phY >= 0.15`) | Downward `>= 15 cm` jump marks every subsequent frame as squat/bend |
| `LegTweaks.kt` (`34, 93, 271-316, 419-482, 866-1076`) & `LegTweaksBuffer.kt` (`352-363`) | `footLength`, `upperLeg + lowerLeg` (`isNonStandingPosture`), all bones (`computeCenterOfMass`) | Post-reset `floorLevel = avg(footY) + 0.0025f` cancels static floor & bone-height offsets (`IkHeadingManager.kt:806` then leaks this into Proportions Modal!) | Uphill unlocks legs (`> +0.065 m`); downhill `correctClipping` forces feet/knees up to flat reset `floorLevel` | **`-50 cm` hits `lowHipCutoff` (`871-872`), shutting off all `LegTweaks`**; `+50 cm` exceeds `+0.065 m`, unlocking both legs until reset |
| `AutoHeadingRecovery.kt` (`2613-2725`) & `AnalyticalSmoothSpine.kt` (`179, 1180-1246`) | `boneLen5` (`HEAD..HIP`) in `M2c` quadrature | Same `ph.y > 0.80` init rule | Same `>= 0.88 * yStand` gate | `-50 cm` freezes `yStandM` & `standingHmdY` (`FloorDamper` attenuates bent-knee spine curvature) |

---

## 3. Compiled `1dc83fb63` Stress-Test: Real 27-Capture Corpus & 503-Case CMU Benchmark

### 3.1 Baseline Performance Across Real Captures & Diverse CMU Heights (`148..198 cm`, `fs = 0`)
- **Real Corpus (`41` passing slices; `NaN` vs `100.0 m` bit-exact identical):** Across all `41` passing slices (`315` bone comparisons), `yFloorM = Double.NaN` and `yFloorM = 100.0 m` produce `0.000000 cm` max difference. Comparing **`Nom y0`** (`yFloorM = 0.0`), **`Pure-Diff NaN`**, and **`TrueGuard`** (session-true Guardian floor `pre_foot_y_cm` when `cfg_eye >= 162 cm`, else `0.0`):

| Bone / Metric (cm, mean +- sd [min..max]) | `canonical_22` Nom `y0` (`n=22`) | `canonical_22` Pure-Diff `NaN` (`n=22`) | `canonical_22` TrueGuard (`n=22`) | `dedicated_13` Pure-Diff `NaN` (`n=13`) | `dedicated_13` TrueGuard (`n=13`) |
|---|---|---|---|---|---|
| `floor_mismatch` count | `11 / 22` | `0 / 22` | `2 / 22` | `0 / 13` | `0 / 13` |
| `upperLegLength` | `40.56 +- 1.83 [35.18..43.66]` | `40.91 +- 1.88 [35.18..43.66]` | `41.70 +- 1.83 [35.18..44.23]` | `41.08 +- 1.56 [38.53..43.66]` | `41.98 +- 1.19 [40.41..44.23]` |
| `lowerLegLength` | `47.20 +- 2.59 [41.27..51.58]` | `47.66 +- 2.77 [41.27..54.09]` | `48.80 +- 2.32 [41.27..53.08]` | `48.11 +- 2.78 [44.03..54.09]` | `49.43 +- 1.96 [46.14..53.08]` |
| `upperChest` (`== chest`) | `18.38 +- 0.84 [17.25..21.56]` | `18.41 +- 0.83 [17.25..21.56]` | `18.53 +- 0.84 [17.32..21.56]` | `18.21 +- 0.40 [17.25..18.72]` | `18.38 +- 0.48 [17.32..19.38]` |
| `waistLength` | `22.42 +- 1.33 [20.78..27.27]` | `22.48 +- 1.25 [20.71..27.27]` | `22.69 +- 1.29 [20.78..27.27]` | `22.11 +- 0.65 [20.71..23.16]` | `22.36 +- 0.87 [20.78..24.05]` |
| `torso_4bone` (incl. `hip=4.00`) | `63.18 +- 2.95 [60.11..74.38]` | `63.29 +- 2.85 [60.27..74.38]` | `63.75 +- 2.90 [60.40..74.38]` | `62.52 +- 1.28 [60.27..64.60]` | `63.11 +- 1.72 [60.53..66.82]` |
| `neckLength` | `9.51 +- 1.50 [6.30..13.72]` | `9.51 +- 1.50 [6.30..13.72]` | `9.51 +- 1.50 [6.30..13.72]` | `8.84 +- 1.30 [6.30..10.00]` | `8.84 +- 1.30 [6.30..10.00]` |
| `headShift` | `11.10 +- 1.33 [10.00..14.47]` | `11.10 +- 1.33 [10.00..14.47]` | `11.10 +- 1.33 [10.00..14.47]` | `11.22 +- 1.21 [10.00..12.99]` | `11.22 +- 1.21 [10.00..12.99]` |
| `hipsWidth` | `26.28 +- 0.88 [24.39..28.50]` | `26.43 +- 0.90 [24.39..28.50]` | `26.81 +- 0.72 [24.39..28.50]` | `26.32 +- 0.72 [25.30..27.48]` | `26.76 +- 0.38 [25.88..27.20]` |
| `upperArmLength` (`n=13`/`6`) | `32.87 +- 1.59 [28.60..35.00]` | `32.87 +- 1.59 [28.60..35.00]` | `32.87 +- 1.59 [28.60..35.00]` | `32.80 +- 0.54 [32.07..33.42]` | `32.80 +- 0.54 [32.07..33.42]` |
| `lowerArmLength` (`n=13`/`6`) | `28.96 +- 5.15 [21.97..40.48]` | `28.96 +- 5.15 [21.97..40.48]` | `28.96 +- 5.15 [21.97..40.48]` | `28.24 +- 2.74 [23.77..31.44]` | `28.24 +- 2.74 [23.77..31.44]` |
| `eyeHeightCm` (`== userCfg`) | `160.44 +- 5.25 [148.26..174.78]` | `161.37 +- 5.41 [148.26..174.78]` | **`163.77 +- 4.47`** `[148.26..174.78]` | `160.55 +- 4.11 [154.77..167.05]` | **`163.36 +- 2.11`** `[158.18..165.37]` |
| `realUserHeight` (`/ 0.936`) | `171.41 +- 5.61 [158.40..186.73]` | `172.40 +- 5.78 [158.40..186.73]` | **`174.97 +- 4.78`** `[158.40..186.73]` | `171.53 +- 4.39 [165.36..178.47]` | **`174.53 +- 2.26`** `[168.99..176.68]` |
| `foot_slide_new` (`old` ~`3.00`) | `1.95 +- 0.45 [1.34..3.44]` | `1.93 +- 0.44 [1.34..3.38]` | `1.98 +- 0.42 [1.38..3.35]` | `1.76 +- 0.28 [1.34..2.24]` | `1.83 +- 0.29 [1.38..2.36]` |

- **Neutral `HumanSkeleton` Foot Grounding:** Applying `1dc83fb63` places `LEFT_FOOT` / `RIGHT_FOOT` Y at **`-0.002 +- 0.005 cm`** (`-0.014..+0.011 cm`) and `LegTweaks.floorLevel` at `+0.25 cm` (`userHeightFromConfig == eyeHeightCm` identically, zero `-5 cm` floating-foot artifact). Under `yFloor = 0.0` on the `11` near-zero sessions (`231106..103616`), the `-5..-7 cm` Quest Guardian offset pulls `eye_height_cm` down to `160.28 +- 3.48 cm` vs `DiffOnly` `162.12 +- 3.80 cm`.
- **CMU Multi-Height Generalization (`148..198 cm`, `9T`, `balanced`, `tight_2deg`, `fs = 0`):** Zero height hardcoding in spine/legs (`skel footY = +-0.01 cm`, `armsSolved = 21/21`):

| User Height (Eye GT cm) | GT Shank / Ankle (`cm`) | `DiffOnly` Eye Err (`clean` / `tight`, `cm`) | `Gated 1dc83fb63` Eye MAE (`tight`, `cm`) | `preGateOff` (`tight`, `cm` / `%` Eye) | `FC` `upperLeg` MAE (`cm`) | `FC` `lowerLeg` MAE (`cm`) | `FC` `neck` MAE (`cm`) | `FC` `ua / la` MAE (`cm`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `148 cm` (`138.5`) | `43.8 / 5.33` | `-1.44` / `-1.93` | `0.01` | `+1.93` (`+1.42%`) | `1.19` | `2.49` | `0.03` | `3.40 / 1.77` |
| `156 cm` (`146.0`) | `46.2 / 5.62` | `-1.72` / `-1.75` | `0.01` | `+1.75` (`+1.22%`) | `1.00` | `1.43` | `0.18` | `0.78 / 0.18` |
| `165 cm` (`154.4`) | `48.9 / 5.94` | `-2.02` / `-2.25` | `0.01` | `+2.25` (`+1.48%`) | `1.12` | `2.84` | `0.24` | `0.24 / 0.12` |
| `174 cm` (`162.9`) | `51.5 / 6.26` | `-2.28` / `-2.48` | `0.01` | `+2.48` (`+1.55%`) | `1.32` | `1.44` | `0.21` | `0.21 / 0.28` |
| `184 cm` (`172.2`) | `54.5 / 6.62` | `-2.62` / `-3.42` | `0.01` | `+3.42` (`+2.03%`) | `1.17` | `1.62` | `0.05` | `0.33 / 0.29` |
| `192 cm` (`179.7`) | `56.9 / 6.91` | `-3.16` / `-3.32` | `0.01` | `+3.32` (`+1.89%`) | `1.46` | `1.06` | `0.24` | `1.28 / 1.10` |
| `198 cm` (`185.3`) | `58.6 / 7.13` | `-3.36` / `-2.90` | `0.01` | `+2.90` (`+1.59%`) | `1.57` | `2.14` | `0.39` | `4.07 / 3.14` |

- **Body Build & Topology Comparison (`148..198 cm`, `fs = 0`):**

| Group (`n = 7` heights each) | `DiffOnly` Eye MAE (`cm`) | `preGateOff` Mean (`cm`) | `FC` Eye MAE (`cm`) | `FC` `upperLeg` MAE (`cm`) | `FC` `lowerLeg` MAE (`cm`) | `FC` `torso` MAE (`cm`) |
|---|---:|---:|---:|---:|---:|---:|
| `short_leg` (`9T`, `tight_2deg`) | `2.62` (`bias -2.62`) | `+2.62` | `0.011` | `1.49` | `2.21` | `0.80` |
| `balanced` (`9T`, `tight_2deg`) | `2.57` (`bias -2.57`) | `+2.57` | `0.010` | `1.24` | `1.59` | `0.57` |
| `long_leg` (`9T`, `tight_2deg`) | `2.64` (`bias -2.64`) | `+2.64` | `0.010` | `1.21` | `2.00` | `0.76` |
| `6T` (`no waist/arms`, `clean / tight`) | `6.80 / 7.23` (`bias +6.80/+7.23`) | `-6.80 / -7.23` | `0.018 / 0.020` | `1.96 / 1.62` | `5.95 / 4.57` | `4.06 / 3.06` |
| `7T` (`clean / tight`) | `2.37 / 2.54` (`bias -2.37/-2.54`) | `+2.37 / +2.54` | `0.010 / 0.010` | `1.28 / 1.28` | `1.39 / 1.58` | `0.14 / 0.52` |
| `9T` (`clean / tight`) | `2.37 / 2.57` (`bias -2.37/-2.57`) | `+2.37 / +2.57` | `0.010 / 0.010` | `1.28 / 1.24` | `1.39 / 1.59` | `0.14 / 0.57` |

- **Two scaling/topology effects revealed on CMU:**
  1. **`DiffOnly` baseline offset:** In `9T`, `DiffOnly` has `+2.58 +- 0.97 cm` (`+1.60%`) `preGateFloorOffset` (`-1.75..-3.42 cm` eye error) due to `ankleOffsetM = clamp(0.025 * curH, 3.2, 4.8) cm` trailing `0.036 * H` (`5.33..7.13 cm`) plus `pRat` shrinkage. In `6T` (`no waist`), `DiffOnly` flips to `+6.80 / +7.23 cm` overshoot (`preOff = -7.23 cm`), inverting `+-10 cm` asymmetry (`-2.8 cm` trips vs `+17.2 cm` needed).
  2. **Fixed `shouldersWidth = 0.35 m` (`PhysicsProportionsCalibrator.kt:1959`):** `upperArm/lowerArm` MAE is `0.21..0.33 cm` around `165..184 cm`, but degrades to **`3.40 / 1.77 cm` at `148 cm`** (`30.7 cm` GT) and **`4.07 / 3.14 cm` at `198 cm`** (`41.1 cm` GT, `-3.7 / +3.0 cm` bias even on noise-free `clean_oracle`).
- **Track 1 Native BVH Clips (`10` clips, `fs = 0`):** `86_02` (`-0.55..+1.13 cm` `FC` eye at `174 cm`, `sv3[2] = 11.7..12.1`) and `02_06` with aligned `hipLength = 11.9 cm` (`+4.59 cm` vs `-21.31 cm` with raw `4.0 cm` hip) solve cleanly; low-shin or unplanted-foot clips (`113_02, 143_18` `sv3[2] = 4.7..6.3`; `26_09, 114_10` `16..19 cm` ankle lift) collapse `DiffOnly` `-12.9..-27.0 cm`.

### 3.2 Synthetic Floor-Shift, Gate-Cliff, Tilt & Jump Sweeps (`1,495` Real Runs + `CMU 9T`)

| Floor Perturbation `fs` (`cm`) | Real Corpus Centered (`n=28`): `mm%` / `dEye` (`cm`) | CMU `9T` `tight_2deg` (`n=21`): `mm%` / `preOff` (`cm`) | CMU Eye MAE `DF / FC / Naive` (`cm`) | CMU `lowerLeg` MAE `DF / FC / Naive` (`cm`) | CMU `upperLeg` MAE `DF / FC / Naive` (`cm`) |
|---|---|---|---|---|---|
| `-50.0` | `100.0%` / `+0.00` | `100.0%` / `-47.40` | `2.60 / 2.60 / 19.51` | `3.79 / 3.79 / 15.50` | `0.54 / 0.54 / 9.58` |
| `-25.0` | `100.0%` / `+0.00` | `100.0%` / `-22.42` | `2.58 / 2.58 / 16.49` | `3.78 / 3.78 / 15.50` | `0.55 / 0.55 / 5.13` |
| `-15.0` | (see `-25/-10.5`) | `100.0%` / `-12.42` | `2.58 / 2.58 / 12.58` | `3.78 / 3.78 / 13.55` | `0.55 / 0.55 / 2.54` |
| **`-10.5`** | **`100.0%`** / **`+0.00`** | **`0.0%`** / `-7.92` | `2.58 /` **`10.03`** `/ 9.61` | `3.78 /` **`9.08`** `/ 11.45` | `0.55 / 1.92 / 1.31` |
| **`-9.5`** | **`0.0%`** / **`-9.47`** | `0.0%` / `-6.92` | `2.58 / 9.13 / 8.84` | `3.77 / 8.48 / 10.87` | `0.55 / 1.61 / 1.04` |
| `-5.0` | `0.0%` / `-4.99` | `0.0%` / `-2.42` | `2.58 / 4.98 / 5.00` | `3.77 / 5.55 / 7.76` | `0.55 / 0.33 / 0.16` |
| `-3.0` | `0.0%` / `-2.99` | `0.0%` / `-0.42` | `2.58 / 3.00 / 3.01` | `3.77 / 4.09 / 6.05` | `0.55 / 0.37 / 0.53` |
| `0.0` | `0.0%` / `0.00` | `0.0%` / `+2.58` | `2.58 /` **`0.01`** `/ 0.02` | `3.77 /` **`1.86`** `/ 3.52` | `0.55 / 1.26 / 1.23` |
| `+3.0` | `0.0%` / `+2.99` | `0.0%` / `+5.58` | `2.58 / 2.98 / 2.97` | `3.77 / 0.66 / 1.07` | `0.55 / 2.17 / 1.94` |
| `+5.0` | `0.0%` / `+4.99` | `0.0%` / `+7.58` | `2.58 / 4.97 / 4.96` | `3.77 / 1.82 / 0.47` | `0.55 / 2.77 / 2.48` |
| `+8.0` | `0.0%` / `+7.99` | `66.7%` / `+10.57` | `2.57 / 4.70 / 7.95` | `3.68 / 3.93 / 2.70` | `0.54 / 1.55 / 3.27` |
| **`+9.5`** | **`0.0%`** / **`+9.48`** | **`100.0%`** / `+12.07` | `2.57 /` **`2.57`** `/ 9.44` | `3.68 / 3.68 / 3.90` | `0.54 / 0.54 / 3.64` |
| **`+10.5`** | **`100.0%`** / **`+0.00`** | **`100.0%`** / `+13.07` | `2.57 / 2.57 / 10.44` | `3.68 / 3.68 / 4.70` | `0.54 / 0.54 / 3.88` |
| `+25.0` | `100.0%` / `+0.00` | `100.0%` / `+27.57` | `2.57 / 2.57 / 21.84` | `3.68 / 3.68 / 13.02` | `0.54 / 0.54 / 7.63` |
| `+50.0` | `100.0%` / `+0.00` | `100.0%` / `+52.61` | `2.61 / 2.61 / 27.06` | `3.82 / 3.82 / 14.50` | `0.55 / 0.55 / 12.63` |

- **Real Corpus Tilted Floor & Mid-Calibration Jump Behavior (`28` primary slices):**

| Mode | Axis / Deg | `ok` | `mm` | `dEye vs diff` (mean +- sd, max cm) | `dUL` (`cm`) | `dLL` (`cm`) | `dTor` (`cm`) | `dUA` (`cm`) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `rot3d_cent` | `X 5d` / `Z 5d` | `28/28` | `0` | `-1.66 +- 0.97` (`4.26`) / `-0.69 +- 0.86` (`2.64`) | `-2.63` / `-0.06` | `+0.12` / `+0.11` | `+0.66` / `-0.70` | `-0.07` / `+0.82` |
| `rot3d_cent` | `X 10d` / `Z 10d` | `27/28` / `28/28` | `2` / `7` | `-5.31 +- 3.71` (`16.39`) / `+0.42 +- 8.76` (`30.00`) | `-5.55` / `+0.75` | `-1.13` / `+1.48` | `+1.04` / `-1.78` | `+0.30` / `+1.99` |
| `y_shear_cent` | `X 5d` / `Z 5d` | `28/28` | `0` | `+0.05 +- 0.84` (`1.73`) / `+0.87 +- 0.89` (`2.97`) | `+0.02` / `+0.45` | `+0.08` / `-0.41` | `-0.06` / `+0.87` | `-0.33` / `+1.03` |
| `y_shear_cent` | `X 10d` / `Z 10d` | `28/28` | `4` / `10` | `+1.09 +- 5.57` (`18.07`) / `+6.16 +- 6.01` (`17.65`) | `+0.56` / `+2.50` | `+0.53` / `+1.58` | `+0.01` / `+2.20` | `-0.24` / `+2.21` |
| `midjump +20 cm` | `cent` / `y0` / `nan` | `26/28` (`075537`, `232252` mount fail) | `3` / `17` / `0` | `+0.51 +- 2.92` (`7.66`) / `+0.72 +- 4.80` (`10.44`) | - | - | - | - |

- **CMU Non-Ideal Floors & Weak Excitation (`148, 174, 198 cm`, `9T`, `tight_2deg`):**

| Scenario (`case`) | `148 cm` (`preOff` / `mis` / `DF` -> `FC` eye) | `174 cm` (`preOff` / `mis` / `DF` -> `FC` eye) | `198 cm` (`preOff` / `mis` / `DF` -> `FC` eye) | `sv3[2]` / Mechanism |
|---|---|---|---|---|
| `Tilt 5 deg` (`fs = 0`) | `+4.45` / `False` / `-4.21` -> `+0.22` | `+5.65` / `False` / `-5.37` -> `+0.26` | **`+10.13` / `True` / `-9.81` -> `-9.81`** | Standing travel shifts effective `y_floor`; `198 cm` crosses `+10 cm` |
| `Tilt 10 deg` (`fs = 0`) | `+3.92` / `False` / `-4.50` -> `+0.92` | **`+13.71` / `True` / `-14.40` -> `-14.40`** | **`+16.96` / `True` / `-17.74` -> `-17.74`** | `10 deg` ground tilt + `tight_2deg` tilts degrade `th/sn` |
| `Jump +25 cm @ T/2` | `+3.05` / `False` / `-2.24` -> `+0.79` | `+4.08` / `False` / `-3.00` -> `+1.07` | `+4.62` / `False` / `-3.38` -> `+1.22` | Bout velocity split isolates step in `DF`; `phYStand` median stays pre-jump |
| `bends_only` (`fs = 0`) | **`-15.22` / `True` / `+15.87` -> `+15.87`** | **`-14.47` / `True` / `+15.24` -> `+15.24`** | **`-25.91` / `True` / `+26.74` -> `+26.74`** | `sv3[2] = 1.9..2.2`, `bends-only`: `DF` overshoots `+15..+27 cm` -> false floor alarm |
| `bends_only` (`fs = +25`) | **`+9.78` / `False` / `+15.87` -> `+25.64`** | `+10.54` / `True` / `+15.23` -> `+15.23` | **`-0.91` / `False` / `+26.74` -> `+25.09`** | `+15..+27 cm` `DF` overshoot cancels `+25 cm` floor shift -> gate stays SILENT! |
| `shallow` (`fs = 0`) | `+5.56` / `False` / `-5.76` -> `-0.21` | **`+11.62` / `True` / `-11.80` -> `-11.80`** | `+8.41` / `False` / `-8.66` -> `-0.27` | `sv3[2] = 2.9..3.3 < 11.5`: `ankleM = 0` + `1.18` prior -> `174 cm` falsely trips |
| `shallow` (`fs = +25`) | `+30.56` / `True` / `-5.76` -> `-5.76` | `+36.62` / `True` / `-11.80` -> `-11.80` | `+33.41` / `True` / `-8.66` -> `-8.66` | Correctly rejected (`+31..+37 cm`), `FC` inherits `-5.8..-11.8 cm` `DF` |

- **Box-Clamp Stall Bug (`PhysicsProportionsCalibrator.kt:3290-3298`):** On `148 cm` CMU at `-10.5 cm` (`lSn` hitting `lb[3] = 36.0 cm`), unprojected clip-after-solve stalls at iteration 4 with `-4.881 cm` remaining floor residual (reproduced in Java `eye = 132.01 cm`); active-set projected Gauss-Newton converges cleanly (`-0.072 cm` in 7 iterations).

### 3.3 "Sus Floor" Detection Precision & ROC Across Real Captures & Diverse CMU Heights
- **Real Corpus Floor-Error Diagnostic (`guard_disc_cm = (ph_stand - y_guard) - diff_eye`, un-debiased `|preOff|`):**

| Cohort / Evaluation Reference | `n` | Discrepancy Mean +- SD (`cm`) | Range `[min, max]` (`cm`) | `|disc| > 5 cm` (`FP / Trigger`) | `|disc| > 8 cm` | `|disc| > 10 cm` |
|---|---:|---:|---:|---:|---:|---:|
| **`dedicated_13` vs True Guardian** | `13` | `+2.81 +- 3.87` | `[-3.59, +9.18]` | **38.5% (`5/13` FP)** | `7.7%` (`1/13`) | **0.0% (`0/13` FP)** |
| **`canonical_22` vs True Guardian** | `22` | `+2.51 +- 5.18` | `[-11.71, +13.87]` | **36.4% (`8/22` FP)** | `13.6%` (`3/22`) | **9.1% (`2/22` FP)** |
| **`all_ok_41` vs True Guardian** | `41` | `+2.14 +- 4.86` | `[-11.71, +13.87]` | **36.6% (`15/41` FP)** | `12.2%` (`5/41`) | **4.9% (`2/41` FP)** |
| **Near-zero captures (`canonical_11`, `y0`)** | `11` | `-1.85 +- 4.03` | `[-7.57, +5.04]` | **27.3% (`3/11` FP)** | `0.0%` (`0/11`) | **0.0% (`0/11` FP)** |
| **Near-zero all slices (`all_16`, `y0`)** | `23` | `-1.57 +- 3.89` | `[-8.47, +5.06]` | **26.1% (`6/23` FP)** | `4.3%` (`1/23`) | **0.0% (`0/23` FP)** |
| **Mixed raw `canonical_22` (`y0` nominal)** | `22` | `+33.55 +- 36.38` | `[-7.57, +83.60]` | `63.6%` (`14/22`) | `50.0%` (`11/22`) | **50.0% (`11/22` exact)** |

  Stratifying `dedicated_13` directly shows WHY `5 cm` fires false positives un-debiased:
  - `sv3[2] >= 11.5` (`n = 8`, `ankleM ~ 4.0 cm` active): raw `dGrd = +1.60 +- 3.14 cm` (`-3.59..+5.45 cm`; `headTurns > 0` captures outside `034031` stay within `[-2.10, +5.45] cm`, i.e., `[-4.60, +2.95] cm` after `+2.5 cm` debiasing!).
  - `sv3[2] < 11.5` (`n = 5`, `ankleM` snaps to `0.0 cm`): raw `dGrd` jumps to **`+4.75 +- 4.87 cm`** (`+7.69 cm` neck-adjusted, hitting `+9.18 cm` on `230708_E089`).
- **CMU Diverse Heights (`148..198 cm`, `9T`, `tight_2deg`, `sv3[2] >= 11.5`, `n = 21` zero-shift negatives vs `n = 42` exact / `210..378` `>= |fs|` positives):**

| Detector Score (`|fs|` vs `0 cm`) | `3 cm` AUC (`exact / >=`) | `5 cm` AUC (`exact / >=`) | `8 cm` AUC (`exact / >=`) | `10 cm` AUC (`exact / >=`) | `15 cm` AUC | Operating Point (`TPR / FPR`) |
|---|---|---|---|---|---|---|
| Uncentered `|preOff|` (`1dc83fb63`) | `0.519 / 0.916` | `0.736 / 0.965` | `0.985 / 0.998` | `0.9996 / 1.000` | `1.000` | `thr=10 cm`: `10cm 50%/0%` (`-10: 0%, +10: 100%`) |
| Debiased `|preOff - 2.5 cm|` | **`0.972`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | `thr=4 cm`: `5cm 83%/0%`, `8cm 100%/0%`; `thr=5 cm`: `8..10cm 100%/0%` |
| Debiased rel `|preOff / dfEye - 1.5%|` | **`0.979`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | `thr=3%`: `8..10cm 100%/0%` (`thr=4%`: `10cm 100%/0%`) |

*(Crucial condition gate: never fire Sus Floor on `bends_only` or `sv3[2] < 11.5`, where weak `DiffOnly` swings `-11.8..+26.7 cm` and causes `100%` false alarms or cancels `+25 cm` floor shifts!)*

---

## 4. Complete Constant, Prior & `HumanSkeleton` Mapping Audit

### 4.1 Master Inventory & Classification in `PhysicsProportionsCalibrator.kt`
Every constant, prior weight, bound, and gate in [PhysicsProportionsCalibrator.kt](../../../SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/PhysicsProportionsCalibrator.kt) classified into `(i)` justified physical/DSP constants, `(ii)` nullspace/weak-mode anthropometric priors, and `(iii)` suspicious thresholds, cliffs, or bugs:

| Symbol / Literal | Value | Location (`file:line`) | Class | Role & Notes |
|---|---|---|---|---|
| `DEFAULT_HEIGHT_M` | `1.58 m` | `PhysicsProportionsCalibrator.kt:152` | (i) | Exact sum of `SkeletonConfigManager.HEIGHT_OFFSETS` defaults (`0.10+0.16+0.16+0.20+0.04+0.42+0.50`) |
| `EYE_HEIGHT_TO_FULL_RATIO` | `0.936` | `PhysicsProportionsCalibrator.kt:153` | (i)/(ii) | Drillis & Contini (1966) eye-to-stature ratio, matches `BodyProportionError.kt:33` |
| `INITIAL_CAP` / `MAX_FRAMES` | `2048` / `36000` | `PhysicsProportionsCalibrator.kt:154-155` | (i) | Heap-bounded SoA buffer (`36000 = 180 s @ 200 Hz`, `-Xmx128M` safe per `51cab97d7`) |
| `MIN_SAMPLE_INTERVAL_NS` | `5_000_000L` (`200 Hz`) | `PhysicsProportionsCalibrator.kt:156` | (i) | Caps capture rate cleanly at `5 ms` |
| `HEARTBEAT_INTERVAL_NS` | `40_000_000L` (`25 Hz`) | `PhysicsProportionsCalibrator.kt:157` | (i) | Stationary frame heartbeat |
| `STALE_IMU_NS` | `100_000_000L` (`100 ms`) | `PhysicsProportionsCalibrator.kt:162` | (i) | Stale packet freshness mask threshold |
| `MAX_BOUT_DUR_S` | `18.0 s` | `PhysicsProportionsCalibrator.kt:163` | (iii) | Splits planted bouts `> 18 s` at quietest tilt (`2800-2825`), bounds drift per bout |
| `POSE_DIV_BIN_RAD` | `0.14 rad` (`~8.0 deg`) | `PhysicsProportionsCalibrator.kt:164, 348` | (iii) | `15-D` voxel quantization (`7*0.14 = 0.98 < 1.0`, saturates `[0.91..1.0]` into bin `+7`) |
| `ARM_DIV_BIN_RAD` | `0.16 rad` (`~9.2 deg`) | `PhysicsProportionsCalibrator.kt:165, 360` | (iii) | `6-D` arm voxel bin (`7*0.16 = 1.12 > 1.0`, no unit-vector saturation) |
| `ORIENT_FILT_FC_HZ` | `4.0 Hz` (`zeta=0.7071`) | `PhysicsProportionsCalibrator.kt:166, 1391, 3500` | (i) | Zero-phase 2-pass Butterworth HMD/IMU/hand smoothing |
| `SVF_FC_HZ` | `4.2 Hz` | `PhysicsProportionsCalibrator.kt:167, 2282` | (i) | Zero-phase 8-pole SVF4 for hip-thigh belly-pinch `a - K u` check |
| `SVF_EDGE_TRIM_S` / `GAP_RESET_SEC` | `0.35 s` / `0.15 s` | `PhysicsProportionsCalibrator.kt:168-169, 2306` | (i) | Trims boundary transients (`~9 tau`) and resets filter across dropouts |
| `SLIP_SNAP_THRESH_MPS2` | `3.5 m/s^2` | `PhysicsProportionsCalibrator.kt:170, 2366` | (iii) | Hip-thigh `zpSVF4` snap residual threshold for belly-pinch detection |
| `FLOOR_DAMPER_FC_HZ` | `1.0 Hz` (`zeta=1.0`) | `PhysicsProportionsCalibrator.kt:171, 1570, 1578` | (i) | Zero-phase critically-damped `FloorDamper` transition smoothing |
| `HN_MIN_TOTAL_DUR_S` / `HN_MIN_DY_EXC` | `3.0 s` / `0.05` | `PhysicsProportionsCalibrator.kt:172-173, 2528, 2602` | (iii) | Min clean head-turn duration and pitch excitation (`pure yaw excluded`) |
| `DEFAULT_CHEST_SPINE_FRAC` | `0.32 / 0.52` (`0.6154`) | `PhysicsProportionsCalibrator.kt:174, 1487` | (ii) | Default ratio `(UPPER_CHEST+CHEST)/(UPPER_CHEST+CHEST+WAIST)` |
| `detectStatus` thresholds | `0.3 cm` raw / `0.8 cm` scaled | `PhysicsProportionsCalibrator.kt:220-222` | (iii) | Classifies `RAW_DEFAULT`, `HEIGHT_SCALED_ONLY`, `CALIBRATED` |
| Capture gates (live UI) | `nF>=150`, `t>=5.0s`, `sq>=25 \|\| hd>=20` | `PhysicsProportionsCalibrator.kt:2060-2062` | (iii) | Snapshot `readyToSolve`; stop hard floor `nFrames < 60 \|\| totalDurS < 2.3` (`1108`) |
| `updateLiveCounters` | `wh>25`, `wc<15`, `whip<12`; `up>0.92`; `bend<0.94` | `PhysicsProportionsCalibrator.kt:1056-1064` | (iii) | Live UI counter heuristics only |
| Mounting observability gate | `torsoConf==3`, `thighConf==2` (or `bendsMountOk`) | `PhysicsProportionsCalibrator.kt:1373-1375` | (iii) | `bendsMountOk`: `chestPeak>=35 && thighPeak<25` |
| 6T `WAIST` synthesis | `0.55 Hip + 0.45 Chest` slerp | `PhysicsProportionsCalibrator.kt:2216-2220` | (ii)/(iii) | Differs from `SkeletonConfigValues.WAIST_FROM_CHEST_HIP_AVERAGING = 0.30f` |
| Pinch-pair check | `gap 1..45 s`, `\|spanMed-outMed\|>=5.0 deg`, `+-1.5 s` | `PhysicsProportionsCalibrator.kt:2401-2427` | (iii) | Masks slipped belly-pinch segment between two snap events or `+-1.5 s` single spike |
| `solveHeadNeckClean` upright/turn | `r[:,4]>0.94`, `hmdSpd<0.16`, `wH>25`, `wC<12`, `wHip<10` | `PhysicsProportionsCalibrator.kt:2477-2484` | (iii) | Clean stationary head-turn bouts (`>=0.65 s`, gap `<=0.8 s`, expand `wC<16`, `>=15` frames) |
| `solveHeadNeckClean` torso proxy | `0.57143*Ch + 0.35714*Wa + 0.07143*Hip` | `PhysicsProportionsCalibrator.kt:2557-2562` | (ii)/(iii) | Normalized default ratios `(0.32, 0.20, 0.04) / 0.56`; multiplies uncalibrated `lTorsoEst` (`1478`) |
| `solveHeadNeckClean` IRLS & prior | `p0=0.015*totalN`, `fScale=0.015 m`, `h0 [-0.18,-0.03]`, `h1 [0.04,0.20]` | `PhysicsProportionsCalibrator.kt:2609-2637` | (ii)/(iii) | Fair/Huber loss (`8` iters) with equal isotropic ridge on `(h0, h1)` |
| Stage 2 `fracCh` & `uchFrac` | `fracCh [0.48,0.74]` if `CALIBRATED`, `uchFrac [0.2,0.8]` | `PhysicsProportionsCalibrator.kt:1484-1490` | (ii)/(iii) | Preserves `UPPER_CHEST/CHEST` split (exact nullspace without `UPPER_CHEST` IMU) |
| Stage 2 `upM` standing mask | `r[0,2,3,4,5,6].y > 0.95` (`>=5f`) else `[2,3,4].y > 0.90` | `PhysicsProportionsCalibrator.kt:1536-1555` | (iii) | `phYStand = median(phY[upM])` (`1563`). Accepts `18.2 deg` tilt & ignores HMD pitch |
| Stage 2 `FloorDamper` | `dropThresh=(0.25*curH).coerceIn(0.35,0.48)`, `cosKnee<0.78`, `gain=0.20` | `PhysicsProportionsCalibrator.kt:1573-1576` | (iii) | Diverges from live `AnalyticalSmoothSpine.kt:1239-1241` (`0.33*ref`, `0.42..0.60`, `<0.72`, `0.25`) |
| Planted bout detector | `+-0.10s vel<0.25`, `\|pfY-yStandFoot\|<0.28`, `hipY>-0.25`, `shY>0.45`, `dur>=0.80s` | `PhysicsProportionsCalibrator.kt:2723-2796` | (iii) | Uses `hAnkM = 0.0` (`2747`); gap merge `<=0.30 s`; unmounted shin `rShY > 0.966` (`15 deg`) |
| Planted excitation & SVD gates | `max(chMax,thMax)>=22`, `dynDur>=0.8s`, `nDyn>=15`, `sv2p[0]>=20`, `sv2p[1]>=5.0` | `PhysicsProportionsCalibrator.kt:1669-1686` | (iii) | `bendsOnly = (thMax<25) \|\| (sv2p[1]<5.0)`; `shinExcited = (shMax>=18) && (sv3p[2]>=11.5) && shinsConf` (`1689`) |
| `ankleM` (`hAnkM`) | `(0.025*curH).coerceIn(0.032, 0.048)` if `shinExcited` else `0.0` | `PhysicsProportionsCalibrator.kt:1690, 2669, 2687` | (i)/(iii) | Trails `0.036*H` GT; omitted in `evalFootSlideRmsCm` (`3038`) & `FOOT_SHIFT`! |
| `solveLowerBodyIrlsV2` bounds | `lb=[0.38,-0.06,0.32,0.36,0.18]`, `ub=[0.78,0.06,0.58,0.66,0.34]` | `PhysicsProportionsCalibrator.kt:3081-3082` | (iii) | Box bounds on `[L_sp, d_spl, L_th, L_sn, w_hip]` (clip-after-solve stalls on `lb[3]` at `148 cm`) |
| IRLS robust kernel & damping | `iter 0..4`: Huber `2.5 cm`; `5..17`: Cauchy `max(2.8, 2*1.4826*medRn)`; `diag += 5.0`; step `+-0.04` | `PhysicsProportionsCalibrator.kt:3229-3298` | (i)/(iii) | `18` iters GN-LM; in `bendsOnly`, `axW=[0.25, 1.0, 0.25]` (`3095`) downweights XZ |
| Lower-body prior 1 (`pSpl`) | `d_spl ~ N(0, 1.8 cm)`, `w = 0.20*nEff / 1.8^2 * 1e4` (`= 617.3 * nEff`) | `PhysicsProportionsCalibrator.kt:3138-3140` | (ii) | Regularizes `(L_ch, L_wa)` split nullspace in `6T`/low-bend |
| Lower-body prior 2 (`pWh`) | `wHip ~ N(0.26*H/1.58, 1.5 cm)`, `w = 0.25*nEff / 1.5^2 * 1e4` (`= 1111.1 * nEff`) | `PhysicsProportionsCalibrator.kt:3143-3146` | (ii) | Regularizes exact sagittal pelvis-width nullspace |
| Lower-body prior 3 (`pRat`) | `L_sn - 1.18*L_th ~ N(0, 3.5 cm)`, `nRat = (0.04 or 0.35)*nEff` (`32.7` vs `285.7 * nEff`) | `PhysicsProportionsCalibrator.kt:3149-3151` | (ii)/(iii) | Regularizes vertical-shin / weak-lean exchange (`1.18 ~ 0.50/0.42`) |
| Lower-body prior 4 (`pThSp`) | `L_th - 0.808*L_sp ~ N(0, 3.0 cm)`, `w = 0.35*nEff / 3.0^2 * 1e4` (`= 388.9 * nEff`) | `PhysicsProportionsCalibrator.kt:3154-3156` | (ii) | Active only if `bendsOnly`: ties `L_th` to `L_sp` (`0.808 = 0.42/0.52`) |
| Lower-body prior 5 (`pInit`) | `(L_sp, L_th)` toward `initRef`, `w = 5.0 / 20^2 * 1e4` (`= 125.0` fixed) | `PhysicsProportionsCalibrator.kt:3160-3164` | (ii)/(iii) | Weak scale anchor not scaled by `nEff` |
| Pass 3 Floor-Closure gate & `pFloor` | `abs(floorOffsetFromEyeM) > 0.10`, `0.80..2.30`, `sigma = 0.5 cm`, `w = 40000 * nEff` | `PhysicsProportionsCalibrator.kt:1726-1751, 3167-3171` | (iii) | **Critical cliff + overriding stiffness** (~20x-100x kinematic data!) |
| Arm prep & excitation gates | `m>=30`, `reach [0.12, maxReachM]`, `jump > max(0.08, 3.8*dt)`, `ang95>=20`, `svU[1]>=0.08`, `posStdCm>=5.0` | `PhysicsProportionsCalibrator.kt:1826, 3348, 3400-3571` | (iii) | `maxReachM = 0.95 * max(1.0, eyeHeight/1.58)` |
| Arm hand-rot usability | `rotNonIdent >= max(10, m/10)`, `noisyJump (>30 deg vs ua<max(15,0.5*hj)) <= 10%` | `PhysicsProportionsCalibrator.kt:3468-3498` | (iii) | Heuristic controller vs noisy optical wrist classifier |
| Arm 3-DOF solver (`fitWithSignFlip`) | `lua,lla [0.15, 0.45]`, `sd [0.04, 0.16]`, `pSd = 74.1 * mObs`, `diag += 1e-2` | `PhysicsProportionsCalibrator.kt:3715-3787` | (ii)/(iii) | Vertical `shDist` vs `upperArm` collinearity prior; **`sd` discarded after solve!** |
| Arm acceptance gates | `rmsInCm<=4.0`, `svJ[1]>=12.0`, `cond<=12.0`, `flex 65..135 >= max(12, 10%)`, `lua,lla 0.152..0.448` | `PhysicsProportionsCalibrator.kt:3814-3874` | (iii) | **Bug E:** skips `candOpticalZero` whenever `isGeomValidArmCand(bestCtrl)` passes (`3850-3858`) |

**Concrete Bugs & Mismatches Summary:**
1. **Bug A (`IkHeadingManager.kt:806`):** Proportions Modal passes stale `skeleton.legTweaks.floorLevel` instead of `0.0`.
2. **Bug B (`PhysicsProportionsCalibrator.kt:1726-1751, 3167-3171`):** Hard `0.10 m` gate + overpowering `pFloor = 40,000 * nEff` (`sigma = 0.5 cm`) + overwriting `floorOffsetFromEyeM` at `1750` + loose `upM` (`r[:,4] > 0.95`, accepts `18.2 deg` tilt & head pitch).
3. **Bug C (`2747, 3038` & `FOOT_SHIFT`):** `detectCleanPlantedBouts` and `evalFootSlideRmsCm` pass `hAnkM = 0.0` instead of `ankleM`, and `footPosInto` omits `FOOT_SHIFT = -0.05` (`+2.5 cm` at `30 deg` shin lean).
4. **Bug D (`3717-3883`):** `solveArmsGuarded` optimizes 3-DOF `[lua, lla, sd]` then discards `sd` without updating `SHOULDERS_DISTANCE` (`curShWidth` also frozen at `0.35 m`).
5. **Bug E (`1dc83fb63` optical hand regression, `3850-3858`):** Always returns `bestCtrl` if `isGeomValidArmCand(bestCtrl)` passes, risking `-10..-13 cm` `lowerArmLength` bias on smooth optical hand tracking (`qHand ~ qLa`).
6. **Bug F (`3290-3298`):** Unprojected box-clamp stall on `lb[3] = 36.0 cm` for short (`148 cm`) users.
7. **Convention / Model Mismatches:** `FLOOR_OFFSET = 0.05f` (`SkeletonConfigManager.kt:599`) is dead code (`40c6dda1d` misapplied it; `1dc83fb63` rightly reverted it); `6T` waist slerp (`0.55/0.45` at `2216`) differs from `HumanSkeleton.kt:942` (`0.30`); legacy `Sig28` + non-causal `FloorDamper` (`1517, 1573-1576`) diverges from live `AnalyticalSmoothSpine.kt` (`M2c`, `0.33*ref`, `< 0.72`); `POSE_DIV_BIN_RAD = 0.14` (`348`) saturates `[0.91..1.0]` at bin `+7`.

### 4.2 Complete `HumanSkeleton` Parameter Mapping & Soundness Verdict

| `SkeletonConfigOffsets` / Config Field | Default (`m`) | Where Solved / Set | Bone Vector in `HumanSkeleton` (`SkeletonConfigManager.kt:181-311`, `HumanSkeleton.kt:1455-1490`) | Mismatches / Unsolved Notes |
|---|---|---|---|---|
| `HEAD` (`headShift`) | `0.10` | `solveHeadNeckClean` (`1470, 1857`) | `(0, 0, +headShift)` (`183`); zeroed if HMD pos/rot lost (`1459`) | Clamped `[0.04, 0.20]`; solved before Stage 2 (`curUch..curHip`) |
| `NECK` (`neckLength`) | `0.10` | `solveHeadNeckClean` (`1470, 1858`) | `(0, -neckLength, 0)` (`185`) | Clamped `[0.03, 0.18]`; shrinks toward prior on gentle nods |
| `UPPER_CHEST` (`upperChestLength`) | `0.16` | Stage 2 `uchFrac * lChTot` (`1489, 1760, 1859`) | `(0, -upperChestLength, 0)` (`190`) | **Unobservable separately from `CHEST` in `6T/7T/9T`** |
| `CHEST` (`chestLength`) | `0.16` | Stage 2 `(1-uchFrac)*lChTot` (`1761, 1860`) | `(0, -chestLength, 0)` (`202`) | `OnlineTrackerPositionEstimator.kt:2921` clamps by `0.15*chestLen` vs batch `390` `upperChest+chest` |
| `WAIST` (`waistLength`) | `0.20` | Stage 2 `(1-fracCh)*lSp - dSpl` (`1759, 1861`) | `(0, -waistLength, 0)` (`204`) | `lSp` bounded `[0.38, 0.78]`, `dSpl` in `[-0.06, 0.06]` |
| `HIP` (`hipLength`) | `0.04` | **NOT solved** (keeps `curHip`, `1458, 1705`) | `(0, -hipLength, 0)` (`206`) | Assumes fixed pelvis height `curHip` (`0.04 m` default) |
| `HIPS_WIDTH` (`hipsWidth`) | `0.26` | Stage 2 `curParams[4]` (`1757, 1864`) | `(-/+ hipsWidth/2, 0, 0)` (`215-227`) | Nullspace in sagittal bends/squats -> prior-driven (`pWh`, `1.5 cm`) |
| `UPPER_LEG` (`upperLegLength`) | `0.42` | Stage 2 `curParams[2]` (`1755, 1862`) | `(0, -upperLegLength, 0)` (`229-234`) | Bounded `[0.32, 0.58]` |
| `LOWER_LEG` (`lowerLegLength`) | `0.50` | Stage 2 `curParams[3]` (`1756, 1863`) | `(0, -lowerLegLength, -footShift)` (`243-248`) | **SlimeVR convention = knee-to-floor (`l_shank_rot + h_ankle`)**; bounded `[0.36, 0.66]` |
| `FOOT_LENGTH` / `FOOT_SHIFT` | `0.05` / `-0.05` | **NOT solved** | `(0, 0, -footLength)` (`250-255`); `lowerLeg` tail gets `+0.05 m` in `+Z` (`247`) | **Not modeled in `footPosInto`!** (`+2.5 cm` at `30 deg` shin lean) |
| `SKELETON/CHEST/HIP/ELBOW_OFFSET` | `0.0` | **NOT solved** | Output `*_TRACKER` leaf bones (`197-240, 309`) | Visual/tracker bone offsets only (`0` solver callers) |
| `SHOULDERS_WIDTH` (`shouldersWidth`) | `0.35` | **NOT solved** (keeps `curShWidth`, `3353`) | `(-/+ shouldersWidth/2, ...)` (`271-283`) | Fixed `0.35 m`; leaks `3.1..4.1 cm` into arms at `148` / `198 cm` |
| `SHOULDERS_DISTANCE` (`shouldersDistance`) | `0.08` | **Solved internally (`sd`), then DISCARDED** (`3717, 3876-3883`) | `(..., -shouldersDistance, 0)` (`271-283`) | **Bug D:** solved `sd` in `[0.04, 0.16]` not applied to skeleton |
| `UPPER_ARM` / `LOWER_ARM` | `0.26` / `0.26` | Stage 3 `solveArmsGuarded` (`1878-1879, 3878-3879`) | `(0, -upperArm, 0)` / `(0, -lowerArm, 0)` (`285-297`) | Safety range `15.2..44.8 cm`; reversed if controller-tracked (`1463`) |
| `HAND_Y` / `HAND_Z` | `0.035` / `0.13` | Read as `handOffsetY/Z` (`1466-1467`) | `(0, -HAND_Y, -HAND_Z)` (`299-304`), negated from controller (`1469`) | **Bug E:** `1dc83fb63` forces controller offsets even on smooth optical hands |
| `FLOOR_OFFSET` (`0.05f`) | `0.05f` | Unused constant (`SkeletonConfigManager.kt:599`) | **Dead code in stock SlimeVR** (`0` FK/height callers) | Temporarily used in `40c6dda1d`, reverted cleanly in `1dc83fb63` |
| `vrconfig.yml` `hmdHeight` / `floorHeight` | `0f` / `0f` | `applyLastProposalInternal` (`2023-2024`) | `hmdHeight = eyeHeightCm/100f`, `floorHeight = 0f` | Exact match: `userHeightFromOffsets == eyeHeightCm / 100` (`< 0.01 cm`) |

- **Core Estimator Soundness:** Pass 0-1 differential foot-constancy + `zpSVF4` slip guard + `solveHeadNeckClean` + 3-DOF arm sphere geometry are **mathematically sound and floor-invariant in their differential kinematics**.
- **`HumanSkeleton` Conventions (NOT core solver bugs, though source of prior confusion):** Storing knee-to-floor (`L_tibia + h_ankle_to_floor`) in `LOWER_LEG`, `+Z` `HEAD` shift, `-FOOT_SHIFT`, upstream controller offset negation (`HumanSkeleton.kt:1469`), and unused `FLOOR_OFFSET = 0.05f` explain convention friction. When `userHeightFromOffsets == eyeHeightCm / 100` (`1dc83fb63`), `HumanSkeleton` feet ground cleanly (`-0.002 cm`). The remaining discrepancies come strictly from **Bugs A-F** above plus the unobservable `h_ankle_to_floor` nullspace when VR floor is unknown or slightly miscalibrated.
