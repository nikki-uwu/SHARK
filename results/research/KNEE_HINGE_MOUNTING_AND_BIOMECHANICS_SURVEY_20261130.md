# Knee-Hinge Online Mounting Proof (`065729`) and Magnetometer-Free Biomechanics Survey

- **Date:** `2026-11-30 CET`
- **Scope:** Permanent technical synthesis of (1) SHARK's verified `rec_2026-11-27_065729` twist-gated knee-hinge and yaw-drift-free Seel scalar-hinge online leg-mounting evidence vs the current `alpha/v1 @ 86f57c0e3` baseline and rejected `0.30 m/s` slow-walk prototype, (2) the TU Berlin / Seel-Laidig-VQF magnetometer-free biomechanics lineage, (3) a body-part-by-body-part survey of neighboring kinematic methods across legs, arms/VR controllers, torso/hips/3-DOF spine, and lever-arm (`u_hat` / `o_1, o_2`) estimation, (4) an explicit SHARK cross-check matrix, and (5) ranked actionable leads for SHARK `alpha/v2` and beyond.
- **Baselines & Repos:** `SlimeVR-Server` branch `alpha/v1 @ 86f57c0e3` (`OnlineMountingEstimator.kt`, `AutoHeadingRecovery.kt`, `OnlineTrackerPositionEstimator.kt`, `SeatedLyingDriftEstimator.kt`, `HighDisturbanceTrackerFilter.kt`, `ContinuousMountingCalibrator.kt`); frozen `28`-capture (`10.55 hr`, `5,992,214`-frame) `etalon/baseline_shark_v1.json`; `LESSONS_LEARNED.md`; `HANDOFF.md`.
- **Basis of Claims Legend:** Throughout this document, provenance is kept strictly distinct:
  - `[SHARK VERIFIED]`: Direct measurements from SHARK source code, `rec_2026-11-27_065729` replay/audits, the `28`-capture Spark evaluation corpus, `LESSONS_LEARNED.md`, or `HANDOFF.md`.
  - `[PUBLISHED LITERATURE]`: Peer-reviewed or preprint literature findings with exact authors, year, venue, verified DOI/URL, and reported numbers.
  - `[FIRST-PRINCIPLES GEOMETRY / PROPOSED DESIGN]`: Mathematical derivations, observability analyses, and proposed SHARK `alpha/v2` architectures that have not yet been corpus-tested in Java/Kotlin.

---

## Executive Plain-Physics Summary

### The Intuition Behind the Breakthrough

1. **Why the knee-hinge mounting law works without fast walking:**
   When a person stands or takes casual steps in a small VR playspace, they rarely maintain straight forward walking above `0.48 m/s` long enough to trigger SHARK's current leg-mounting windows. Yet almost every step, weight shift, or shallow knee bend drives relative angular velocity `w_rel = w_sh - w_th` across the knee joint. Because the knee bends primarily around one anatomical mediolateral hinge axis, rotating a thigh or shin tracker around the bone's long (`Y`) axis by an unknown mounting error `delta_m` simply rotates that hinge vector by `delta_m` inside the tracker's horizontal XZ plane. Measuring where `w_rel` points in each bone's local XZ plane (`Signal A`) directly reveals the static mounting twist `delta_m` from ordinary small-room stepping - without needing `0.48 m/s` straight walking or dedicated calibration routines.

2. **Why Seel's scalar hinge law (`||w_th x h_th|| = ||w_sh x h_sh||`) is immune to live yaw drift `dpsi`:**
   `Signal A` computes `w_rel = w_sh - w_th` in a common world frame, so if the shin tracker has drifted in world yaw by `dpsi = +7.6..+8.0 deg` relative to the thigh tracker (as actually happened on the right leg in `065729`), `Signal A` unavoidably absorbs roughly half of `dpsi` (`+3.15..+4.57 deg` bias on `R_SH`). Thomas Seel's 2012/2014 scalar hinge law avoids the world frame completely: for a rigid 1-DOF hinge, the thigh and shin must share the exact same angular-velocity magnitude perpendicular to the hinge axis (`||w_th_loc x h(m_th)|| == ||w_sh_loc x h(m_sh)||`). Because each side is a local-frame vector norm computed strictly inside its own IMU, world yaw drift `dpsi` cancels identically (`0.00 deg` sensitivity). On `065729` Side R, Seel's scalar law cuts causal `R_SH` error from `+3.15..+4.57 deg` down to `+0.40..+1.19 deg` right through `+7.6 deg` of live drift. The physical catch - proven mathematically by Nowka, Kok, & Seel (2019) and reproduced live on `065729` - is the flip side of that same equation: if the leg executes pure 1D hinge bending with near-zero off-axis angular velocity (`w_perp ~= 0`), both norms vanish and the 2D Hessian flattens into a valley (`R_TH` collapsed to `+20.53 deg` on an under-excited `1.20 s` subset). `Signal A` wants pure hinge motion (minimal twist); Seel needs 3D off-hinge motion for identifiability.

3. **Why upright `20-50 deg` twist-gating solves the real-world biomechanics traps:**
   Real human knees are not laboratory aluminum hinges. Direct physics audits on `065729` - matching cadaveric and in-vivo biomechanics literature - reveal four distinct regimes that poison ungated hinge estimators:
   - **Terminal extension (`phi < 20 deg`):** Automatic tibial screw-home rotation shifts the apparent shin hinge axis by `2.24..2.84 deg` on `065729` (`5-15 deg` clinically).
   - **Deep flexion (`phi > 50 deg`):** Quadriceps muscle bulging twists the thigh strap independently of the femur (`+10.00..+11.50 deg` jump on `065729 R_TH`, matching `7-10 deg` published thigh soft-tissue artifact).
   - **Non-upright postures (sitting, kneeling, lying):** Floor/chair contact, calf squish (`4-8 deg`), and valgus cross-talk (`7-10 deg`) inject `4` to `37 deg` of false mounting bias.
   - **Oblique kicks (`720-726 s`):** High axial twist (`med_tw = 0.60..0.61`) biases ungated `L_SH` by `+24..+27 deg`.
   Restricting knee-hinge mounting strictly to **upright posture (`0.40 s` streak), mid-flexion `phi in [20, 50] deg`, and low causal windowed axial twist (`tw_max <= 0.20`, `win_tw <= 0.18..0.25`)** keeps all four leg bones within **`<= 1.18 deg`** on reference orientations (`1.59 deg` causal LPF RMSE), drops oblique-kick leakage to **`0.00-0.07 deg`**, and guarantees **`0.00 s` / `0.00 deg` drift** across `362 s` of sitting, `187.5 s` of kneeling, `395.2 s` of lying, and quiet standing.

4. **Why this opens a magnetometer-free biomechanics "flower field" - and where the real walls are:**
   The knee-hinge constraint sits at the root of an entire decade-long TU Berlin / Hannover / Linkoping / KU Leuven / DFKI research ecosystem (Seel, Laidig, Lehmann, Nowka, Olsson, Weygers, Kok, McGrath, Stirling, Teufl, Bleser) built specifically to eliminate magnetometers from wearable IMU tracking. Mapping that ecosystem onto every SlimeVR tracker reveals high-leverage opportunities for **legs** (twist-gated knee S2S + excitation-conditioned Seel + Olsson fast/slow accel-weighted uncertainty + Laidig 1-DOF knee-hinge relative heading `delta`), **arms** (Laidig 2-DOF elbow constraint + VR-specific 6-DOF hand-controller forearm-length and 2-DOF wrist anchoring), and **onboarding** (bilateral hip joint centers `o_R - o_L` under 3D hip excitation). Just as importantly, it exposes the **hard physical observability walls** on **3-DOF waist/spine/chest**: zero instantaneous rotational equality constraints exist across a 3-DOF spine, so sitting still, turning in place (`w || g`), or pure axial twist remain fundamentally unobservable from pure IMU kinematics alone and must rely on HMD-coupled kinematics (bows, walks, CoM anchor) plus explicit low-observability HOLD.

### Executive Verdict Summary

| Area / Mechanism | Provenance | SHARK Status | Key Quantitative Result / Observability Verdict |
|---|---|---|---|
| **Current `OnlineMountingEstimator` Zones 2/3 (`0.48 m/s` straight walk)** | `[SHARK VERIFIED]` | **ACTIVE (`86f57c0e3`)** | Safe on `28`-rec corpus, but scored **`0.00 s` / `0.00 deg`** on `065729` legs (`5.43 s`, `CHEST +0.331 deg` only) because `spd >= 0.48 m/s` totaled `16.56 s` (max streak `1.84 s`). |
| **Lowered `0.30 m/s` Slow-Walk Leg Mounting (`mount_offset_proto`)** | `[SHARK VERIFIED]` | **NO-GO (REJECTED)** | **`55 REGRESSED`** on `28`-rec corpus (`45/55` proven from `0.30 m/s` walk via `change1_gate` ablation); pulled `065729 R_TH` wrong sign (`+2.92`, peak `+4.40` vs GT `-1.5 deg`). |
| **Single-Bone Gravity Roll (`Signal B2`)** | `[SHARK VERIFIED]` | **NO-GO (REJECTED)** | **`22.20 deg` RMSE** on `065729` (`L_TH -31.55 deg`, `R_TH +21.96 deg`) despite 100% yaw invariance; ruined by natural hip abduction/turnout. |
| **Twist-Gated Upright `20-50 deg` Knee-Hinge (`Signal A`)** | `[SHARK VERIFIED]` | **HIGH-LEVERAGE LEAD (P1)** | **`<= 1.18 deg`** max err on `065729 REF_BONE` (`1.59 deg` causal LPF RMSE); `2.29-3.00 deg` causal `LIVE_ROT` RMSE (`R_SH` carries `+3.15..+4.57 deg` from `+7.6 deg` live `dpsi`); **`0.00 s`** drift in sit/kneel/lie/quiet-stand and `0.00-0.07 deg` on `720-726 s` oblique kicks. |
| **Yaw-Drift-Free Seel (2012) Scalar Hinge (`||w_th x h_th|| = ||w_sh x h_sh||`)** | `[SHARK VERIFIED]` + `[PUBLISHED LITERATURE]` | **COMPANION LEAD (P1, REQUIRES HESSIAN GATE)** | Eliminates `+7.6 deg` live `dpsi` on `065729` Side R (`R_TH -1.07 [+0.43]`, `R_SH -12.60 [+0.40]` on `phi[20,50]+win_tw<=0.22`), **BUT** collapses under pure 1D hinge excitation (`R_TH +20.53` err `+22.03 deg` on `1.20 s`), matching Nowka/Kok/Seel (2019). |
| **Laidig 1-DOF Knee-Hinge Relative Heading (`delta`)** | `[PUBLISHED LITERATURE]` | **GENUINELY NEW (P2, CONDITIONAL)** | Cuts magnetic-disturbance RMSE `25.8 -> 2.6 deg` (Laidig 2017 ICORR); recovers thigh-shin `dpsi` without walking accel, provided mounting `j1, j2` is calibrated, `j` is not vertical (`j || e_z` singularity), and mid-flexion/twist gates prevent Track C traps. |
| **2-DOF Elbow Constraint + VR 6-DOF Controller Arm Unlock** | `[PUBLISHED LITERATURE]` + `[FIRST-PRINCIPLES GEOMETRY]` | **GENUINELY NEW (P3)** | Pure-IMU 2-DOF elbow achieves `2.1 deg` FE / `3.7 deg` PS in `~10 s` (Laidig 2022); VR 6-DOF hand controllers add world-frame forearm-length closure (upper-arm only, soft due to `3-8 cm` shoulder shift) or shoulder-free 2-DOF wrist -> 2-DOF elbow heading chain (with forearm IMU). |
| **Bilateral Hip Joint Center (`o_R - o_L`) Pelvis Mounting** | `[PUBLISHED LITERATURE]` | **GENUINELY NEW (P4, ONBOARDING ONLY)** | Recovers signed pelvis mounting yaw without magnetometers/walking under 3D hip excitation + `w_pelvis != 0`, **but provably non-identifiable in straight-line walking** (McGrath & Stirling 2020/2022). |
| **3-DOF Torso / Spine ROM & Pure-IMU Heading** | `[PUBLISHED LITERATURE]` + `[SHARK VERIFIED]` | **OBSERVABILITY WALL / WIDE GUARDRAIL ONLY (P5)** | Zero instantaneous rotational constraints across 3-DOF spine; Lehmann (2020) ROM bounds drift (`< 4 deg` on phantom) only when hitting ROM limits. Tight live cones already failed in SHARK (`15.27%` lounging). Sitting/turning in place requires HMD-coupled cues + explicit HOLD. |

---

## 1. Current SHARK Online Mounting vs Twist-Gated & Seel Knee-Hinge (`065729` Proof)

### 1.1 Current SHARK Architecture Baseline (`alpha/v1 @ 86f57c0e3`) `[SHARK VERIFIED]`

SHARK runs on a `9T` (`0=HIP, 1=WAIST, 2=CHEST, 3=L_THIGH, 4=R_THIGH, 5=L_SHIN, 6=R_SHIN, 7=L_UA, 8=R_UA`, also supporting `7T` and `6T`) bench-calibrated `ICM-45686` 6-axis IMU rig (`409.6 Hz` VQF with rest-bias ON / motion-bias OFF, `~2.2 deg/hr` bench bias, `BMM350` magnetometer unused) paired with a Meta Quest Pro 6-DOF HMD at `~161-200 Hz` desktop rate (`Filtering = OFF` / `0%` prediction so orientation and linear acceleration remain `0.00 ms` phase-locked). Non-negotiable system invariants include `0.000000 mm` bone-length stretch (pure `SO(3)` updates via `Bone.setRotationRaw()` only), strictly downstream IK with zero feedback into raw tracker fusion, pause/HMD-recenter isolation (`HmdRecenterGuard`), Android API 26 zero-GC hot loops (`25.41 us/tick` steady / `29.54 us/tick` active-reset soak, `0.00 MB` heap delta, `-Xmx128M`), commercial-safe MIT/Apache-2.0 CMU-only `TinyOri` weights (`2,635,036 B`), `698/698` JUnit PASS, `27/27` `120 Hz` CMU SIL PASS, and regression gating against the frozen `28`-capture (`10.55 hr`, `5,992,214`-frame) `etalon/baseline_shark_v1.json` corpus.

Key production subsystems already running on `alpha/v1 @ 86f57c0e3`:

1. **Online Continuous Mounting (`OnlineMountingEstimator.kt`, `1,978` lines):** Strictly causal, zero-alloc, `50 Hz` internal decimation (`DT_STEP_MIN_S = 0.019 s`), `0.20 s` window updates, clamped to `+-30.0 deg`, covering slots `0..6` (`HIP..R_SH`; upper arms `7..8` excluded due to unobservable humeral axial carry/roll without forearm trackers, `wyRat` often `0.44..2.25`). Applies right-side bone-local Y rotation `q_out = q_bone * q_y(-m_hat)` via `Bone.setRotationRaw()`, preserving `u_hat` invariance (`R_corr @ (R_y(+m_hat) @ u_old) == R_meas @ u_old`). Couples to `AutoHeadingRecovery`, `OnlineTrackerPositionEstimator` (`strapEdgeSolved9`), and `HighDisturbanceTrackerFilter` (`k9LyingProb`, `k9SlotDisturbed9`), plus a `0.6 s` per-slot poke cooldown. Organized into three strict zones:
   - **Zone 1A (Strict Torso Forward Bends - `HIP, WAIST, CHEST`, `2.52 s` ring):** Upright standing-height baseline (`hRatio in [0.52, 0.87]`, `recentlyUpright <= 5.0 s`), shins upright (`ry > 0.84`), thighs not seated (`ry > 0.45`), `k9LyingProb < 0.15`, low HMD turn rate (`whAbs <= 30 deg/s`, `whpAbs <= 35 deg/s`), simultaneous full-torso bend (`HIP >= 28 deg`, `WAIST/CHEST >= 25 deg`) with tight heading-corrected bend-azimuth co-alignment (`<= 12 deg`, `20 deg` on WAIST); 2D SVD on own-yaw-frame tilt `vOwn`, `TORSO_MIN_EV_S = 0.60 s`, slew `3.0 deg/s`.
   - **Zone 1B (Coupled Walking Torso - `HIP, WAIST, CHEST`, `2.52 s` ring):** Straight forward/backward walk (`spd >= 0.30 m/s`, `dwWalkMin <= 18.0 deg`, `hRatio >= 0.82`, `walkTorsoStreak >= 0.45 s`) requiring settled SVF4 yaw (`ahCalLocked && ahSvfBandOk`, `svfNodeInfo >= 90` CHEST / `180` HIP/WAIST, `|svfObsDeg - appliedYawDeg| <= 3.5 deg`), taking the conservative common-sign magnitude of `resApp` and `resSvf` (`db = 2.2 deg + 3.0 deg` ramp, `TORSO_WALK_MIN_EV_S = 0.55 s`, slew `1.0-1.5 deg/s`).
   - **Zones 2 & 3 (Decoupled Left/Right Indoor-Walk Leg Pairs - `L_TH/L_SH`, `R_TH/R_SH`, `3.02 s` ring):** Forward-only straight walking (`dwFwd <= 16.0 deg`, **`spd >= SPD_MIN = 0.48 m/s`** over a `0.40 s` lagged `3.0 Hz`-filtered HMD displacement, `whAbs <= 24.0 deg/s`, `whpAbs <= 28.0 deg/s`, `hRatio >= 0.80`, `walkStreak >= 0.58 s`, window `dur >= 0.65 s`, `n >= 14`, `>= 1` thigh sagittal reversal `|om_loc_x| >= 0.35 rad/s`). Blends `0.70 * angOm + 0.30 * angVown` (2D PCA on local XZ `omega` and `vOwn`, `|angVown - angOm| <= 12.0 deg`, same-leg world swing consistency `<= 18.0 deg`), with wide deadbands (`DB_TH = 5.5 deg`, `DB_SH = 10.0 deg`, `DEADBAND_RAMP = 4.0 deg`), 1D Cauchy-Kalman filter, slip detector (`|innov| > 6 deg` for `>= 1.8 s`), `LEG_MIN_EV_S = 0.55 s`, slew `3.0 deg/s`.
2. **Batch Mounting (`ContinuousMountingCalibrator.kt`):** Native `160-200 Hz` zero-phase `zpSvf4AndAccel`, SmartStand v3.1, whole-body torso-IMU median yaw tracking (immune to `+-45 deg` HMD glances), and **bent-elbow `70-130 deg` pure-XYZ triangle plane upper-arm mounting** (`solveUpperArmFromHandXyz`, with `> 5 cm` forearm-length jump gate).
3. **Online Strap Lever-Arm Estimation (`OnlineTrackerPositionEstimator.kt`):** Causal `3.0 Hz SVF4` + `1 Hz` 6x6 Cholesky across `E0..E7` + loop chord `E8` (`HIP<->CHEST`), Cauchy-4 physics-residual weighting, quiet-window BCLS noise debiasing, torso spectral eigen-gate (`minEig >= 16, eig1 >= 22, eig3 >= 80`), anatomical cold priors, `[0.25, 0.90] Hz` `HMD p_neck <-> CHEST` CoM anchor, and **frozen-when-GREEN (`C00`)** with a 2-bout `> 9 cm` horizontal slip monitor.
4. **Online Heading Recovery (`AutoHeadingRecovery.kt`, Shot-4 `86f57c0e3`):** `9x9` circular `S^1` Cauchy-IRLS Gauss-Newton factor graph fusing `3.0 Hz SVF4` joint-center kinematics (`E0..E8` + neck + CoM) and CMU `TinyOri` priors, `PAUSED_POSTURE` HOLD (`0.000 deg` bleed on sit/kneel/lie), body-local parent-thigh sagittal forward-swing energy share `eFwd = S_zz / (S_xx + S_zz)` cubic smoothstep over `[0.10..0.26]` gating shin edges `E4/E5` (`24 KB` `ringFwd25`), `strapAllGreen` pre-cal protection, `0.80 -> 1.0` `svfConf` authority, `CHEST` oppose-guards, `holdFloor = 0.35`, `3.0 deg` deadzone, and `90 s` sideways-gaze veto shield.
5. **Seated/Lying 3D PCB Drift (`SeatedLyingDriftEstimator.kt`):** 5-state `3D_PCB_RLS_2comp` (`[bx, by, bz, b_walk, c_0]`) over staggered disjoint `5 s` (`blk5`) breath-cycle blocks with Huber IRLS, `2048`-pt STFT slow-turn veto (`ratio <= 0.40`), `3600 s` decay, and Schur marginalization preserving `b_pcb` across yaw resets.
6. **Disturbance Filter, Spine & Onboarding:** `HighDisturbanceTrackerFilter.kt` (`K9_Final` V2 analog DOB-KF, `0.00 ms` clean lag, 1-pass `3x3` SPD Schur retraction), `AnalyticalSmoothSpine.kt` (`M2c` 3D Cosserat spline + `FloorDamper`), posture-gated `LegTweaks.kt`, `PhysicsProportionsCalibrator.kt`, `BlindTrackerAutoId.kt` + `LiveSwapMonitor`, and `SessionShiftDetector.kt`.

---

### 1.2 Why Current Leg Mounting Scored `0.00 s` on `065729` and Why Naive Fixes Failed `[SHARK VERIFIED]`

#### Session `rec_2026-11-27_065729.slimebin` Ground Truth & Activity Profile
- **Recording:** `2,227.250 s` (`37.12 min`), `358,373` frames at `160.90 Hz` (causally decimated at `dt >= 0.019 s` to `N = 99,865` ~`50 Hz` frames for knee-hinge evaluation), `0` dropped frames, `9T` + Quest Pro HMD (build `d43de082`). Two manual `TapDetection` yaw resets occurred while lying down (`rc=0->1 @ 2081.968 s`, `rc=1->2 @ 2171.801 s`).
- **Ground-Truth Static Leg Mounting Offsets:** **`L_TH = +7.0 deg`**, **`R_TH = -1.5 deg`**, **`L_SH = +12.5 deg`**, **`R_SH = -13.0 deg`**.
  - Coordinate convention (SlimeVR right-handed Y-up, `-Z` forward): `R_meas = R_true @ R_y(delta_m)`; correction applies `R_corr = R_meas @ R_y(-m_hat)` where `R_y(+theta)` rotates `-Z` toward `-X` (`CCW` from above). Bone axis down = `-Y` (`-R[:, 1]`); knee flexion bends shin backward into `+Z_th` (`b_sh_in_th.z > 0`, relative rotation axis around `-X_th`, `wrel_th.x < 0` during flexion).
- **Posture Breakdown:** Reference masks span `is_upright_obs = 467.7 s`, `is_sit_chair = 1062.8 s`, `is_kneel = 187.5 s`, and `is_lying = 395.2 s`. Key segments include: quiet standing + early `33.0 deg` torso bend (`0..63 s`); `walk1` (`64..83 s`); Kneel #1 + Prone #0 + Kneel #2 (`82.5..198.0 s`); `walk2` + `53.7 deg` bend + `16.5 s` low squat/perch (`205..248 s`); `6.0-min` Sit #1 (`247.5..609.5 s`); `walk3` + deep bends (`80.7/86.6 deg`) + `8/8 GREEN` SelfID lock at `707.75 s` (`610..720 s`); **oblique standing kicks (`720..726 s`)**; `walk4` (`740..915 s`); Kneel #3 (`916.5..1001.5 s`); `walk5` (`1005..1069 s`); and `19.2-min` prone/side/supine lying block (`1074.25..2227.25 s`).
- **Upright HMD Horizontal Speed Distribution (max `1.125 m/s`):**
  - `spd >= 0.12 m/s`: `147.66 s`
  - `spd >= 0.30 m/s`: `52.29 s` (longest contiguous streak `2.60 s`)
  - `spd >= 0.40 m/s`: `27.84 s`
  - **`spd >= 0.48 m/s`**: **`16.56 s`** total across `37.1 min` (longest contiguous streak **`1.84 s`**)
  - `spd >= 0.60 m/s`: `6.01 s`; `spd >= 0.72 m/s`: `1.97 s`.

#### Baseline Failure on `065729` (`86f57c0e3`)
Running the production `OnlineMountingEstimator` (`86f57c0e3`) on `065729` yielded `accepted_sec = 5.43 s`, `max_offset_deg = 0.331 deg`, and final/peak offsets: **`HIP = 0.00, WAIST = 0.00, CHEST = +0.331, L_TH = 0.00, R_TH = 0.00, L_SH = 0.00, R_SH = 0.00 deg`**. All four leg trackers received **`0.00 s` / `0.00 deg`** adaptation across `37.1 min` despite `+7.0 / -1.5 / +12.5 / -13.0 deg` ground-truth offsets. Because upright walking exceeded `0.48 m/s` for only `16.56 s` in short turning bursts (`<= 1.84 s`), zero leg bouts survived the combined `0.40 s` smoothed speed gate, `dwFwd <= 16.0 deg` straight-heading gate, `whAbs <= 24.0 deg/s` yaw-rate gate, `0.58 s` streak, and `0.65 s` window duration.

#### Verified Failures of Naive Alternatives

1. **Lowering Leg Walk Speed to `0.30 m/s` (`mount_offset_proto` - NO-GO):**
   Lowering `SPD_MIN 0.48 -> 0.30 m/s`, `WALK_STREAK 0.58 -> 0.30 s`, and allowing bidirectional `dwWalkMin <= 18 deg` was tested on the full `28`-rec Spark corpus (`5,992,214` frames, `10.55 hr`) and produced **`55 REGRESSED`** (`34 IMPROVED / 254 UNCHANGED / 41 TRADE-OFF / 55 REGRESSED`; `16` core KPI-1..11 + `39` KPI-EXT regressions). A clean ablation (`change1_gate`) isolating the co-tested non-upright `E0` bend/crouch/kneel strap change dropped regressions from `55 -> 10` (`33 IMPROVED / 312 UNCHANGED / 29 TRADE-OFF / 10 REGRESSED`), proving that **`45/55` regressions came directly from `0.30 m/s` slow walking**. Off-sagittal indoor shuffling and foot toe-out poisoned legs across recordings:
   - `230708` (`23` regressions): `unobs_mount_pull_max 2.617 -> 8.836 deg`, `E_local_rot p95 9.50 -> 14.29 deg`, `HIP->R_TH mean 6.26 -> 12.64 deg`, `R_TH->R_SH mean 6.20 -> 12.37 deg`, `unexplained_causal_yaw 82 -> 116`.
   - `105837` (`16` regressions): `ObsY max 22.20 -> 26.07 deg`, `E_local_rot max 21.97 -> 27.18 deg`, `unobs_mount_pull_max 9.501 -> 14.646 deg`.
   - `004611` (`14` regressions): `L_SH E_mount max 0.0 -> 3.65 deg`, `L_TH->L_SH mean 2.24 -> 5.64 deg`.
   - `060149` (`13` regressions): new `Unexplained Top-1` on `R_THIGH 34.7 deg`.
   - `031027`: `E_mount max 9.30 -> 11.59 deg`, `R_SH mean -6.14 -> -7.19 deg`; `003453`: `R_lock(mount) 50 -> 0%`.
   - Even on `065729` itself, `0.30 m/s` walking raised `accepted_sec` `5.43 -> 14.59 s` only to pull **`R_TH` the wrong sign (`0.00 -> +2.92 deg`, peak `+4.40 deg` vs GT `-1.5 deg`)**, left `R_SH` at `-0.64 deg` (GT `-13.0 deg`), and regressed `11` metrics (`Body pose p95 9.30 -> 11.31 deg`, `unobs_mount_pull 0.331 -> 5.758 deg`).
2. **Ungated Knee-Hinge (`Signal A`) During Non-Walking Postures (`065729` - NO-GO):**
   Without upright + twist gating (`LIVE_ROT`, `wn >= 1.0, phi >= 20`), non-hinge postures injected **`3.8` to `36.8 deg` systematic bias**:
   - **Sitting:** `L_TH -11.51 deg`, `R_TH +15.75 deg`.
   - **Kneeling:** `L_TH -20.22 deg`, `L_SH -30.16 deg`, `R_TH +10.53 deg`, `R_SH +36.79 deg` (compounded by `4-8 deg` bare-floor calf-squish and `7-10 deg` thigh-shin valgus cross-talk documented in `LESSONS_LEARNED.md`).
   - **Lying:** `L_TH -11.46 deg`, `R_TH +12.40 deg`, `L_SH -5.09 deg`, `R_SH +7.32 deg`.
   - **Oblique standing kicks (`720-726 s`):** `L_TH +3.82 deg`, `L_SH +24.08 deg` (`LIVE`) / `+26.55 deg` (`REF`) error (raw `L_SH = +36.58..+39.05 deg`, `med_tw = 0.60..0.61`).
   - Similarly, an earlier **Track C gated gyro knee-hinge for heading recovery** (rather than mounting) failed on squats (`n = 0` gyro frames because shins stay near-vertical `rShY >= 0.90`, `|w_xz| < 0.40 rad/s`; static squat alignment `C5_sq` leaked `-33.88 / +54.43 deg` on `230708 E106` duck-foot and `+157.10 / -140.22 / -176.97 deg` on standing kicks) and on standing knee raises (`N=12`, `C1_gyro` `6.93` MAE / `9.43` RMSE / `20.15 deg` max vs existing `SVF4` `3.97 / 4.31 / 7.86 deg`).
3. **Single-Bone Gravity Roll (`Signal B2` - NO-GO):**
   Computing `mB2 = atan2(-sign(g_z)*g_x, |g_z|)` from local gravity `g_loc = R[1, :]` is 100% world-yaw invariant, yet suffered catastrophic **`22.20 deg` (`22.21 deg` @ `2227 s`) RMSE** in causal `065729` evaluation (`L_TH = -24.55` [err **`-31.55 deg`**], `R_TH = +20.46` [err **`+21.96 deg`**], `L_SH = +21.49` [err **`+8.99 deg`**], `R_SH = +7.35` [err **`+20.35 deg`**]). Natural human hip abduction and external turnout tilt the thigh/shin out of the pure vertical sagittal plane (`walk3/walk4/kicks` raw medians: `L_TH -26.77 / -18.96 / -37.77 deg`, `R_TH +16.44 / +17.81 deg`, `R_SH` flips `-31.89 -> +12.65 deg`).

---

### 1.3 Twist-Gated Upright `20-50 deg` Knee-Hinge (`Signal A`) on `065729` `[SHARK VERIFIED]`

#### Exact Signal Equations & Gates
At causal `50 Hz` (`dt in (0.005, 0.25) s`), backward `SO(3)` log-map angular velocities `w_th`, `w_sh` form the relative knee angular velocity `w_rel = w_sh - w_th`, projected into each local bone frame: `wrel_th = R_th^T w_rel`, `wrel_sh = R_sh^T w_rel`, with speed `wn = ||w_rel||`.

- **Signal A (Relative Knee-Hinge Axis Azimuth):** Hemisphere-folded XZ azimuth in local bone frame:
  ```text
  mA = atan2(sign(v_x) * v_z, |v_x| + 1e-12)   [deg],   v in {wrel_th, wrel_sh}
  ```
- **Signal B1 (Flexed Knee Plane Normal, evaluated for comparison):** With down axes `b_th = -R_th[:, 1]`, `b_sh = -R_sh[:, 1]` and flexion angle `phi = arccos(b_th . b_sh)` (requiring backward flexion `b_sh_in_th.z > 0`):
  ```text
  mB1_th = atan2(-b_sh_in_th.x, +b_sh_in_th.z),   mB1_sh = atan2(+b_th_in_sh.x, -b_th_in_sh.z)
  ```
- **Base Upright Gate (`base_ok`):** `up_hmd` (`phY >= y_stand - 0.16 * 1.60`), causal `0.40 s` upright streak (`20` samples @ `50 Hz`, `mean >= 0.99`, blocking kneel-down/rise transitions), `up_torso` (`R_CH[1,1] >= cos(35 deg)` and `R_HIP[1,1] >= cos(35 deg)`), `hd_weight >= 0.95` on `HIP/TH/SH`, `not_floor` (`R_TH[1,1] > 0.17`, `R_SH[1,1] > -0.15`), and physiological backward flexion (`b_sh_in_th.z > 0`).
- **Twist & Planarity Gates:**
  - Pointwise twist ratio: `tw_max = max(|wrel_th.y|, |wrel_sh.y|) / (||w_rel|| + 1e-9)` (`<= 0.20`).
  - Causal `0.24 s` windowed twist energy ratio: `win_tw = roll_mean_12(max(|wrel_th.y|, |wrel_sh.y|) * wn) / (roll_mean_12(wn^2) + 1e-9)` (swept `0.18..0.30`).
  - Causal planarity coherence (`coh`): 2D PCA `(l1 - l2) / (l1 + l2)` of `(wrel_x, wrel_z)` over `8-12` causal samples (`0.16-0.24 s`), `min(coh_th, coh_sh) >= 0.60` or `0.85`.
  - Hinge speed & mid-flexion band: `wn >= 1.0 rad/s`, **`phi in [20, 50] deg`**.

#### Live Relative Yaw Drift `dpsi = wrap(y_sh - y_th)` Measured on `065729` (`LIVE_ROT` vs `REF_BONE`)
- **Side L:** Small relative yaw drift throughout walking (`walk1: -2.38`, `walk2: +3.42`, `walk3: -2.03`, `kicks: -0.01`, `walk4: -1.91`, `walk5: -1.77`, `lying: -3.89 deg`).
- **Side R:** Large sustained live `dpsi` after Sit #1 (`walk1: +1.08`, `kneel1: +3.10`, `walk2: +2.06`, `sit: +4.05`, **`walk3 610-720 s: +7.57 deg (p90=8.58)`**, **`kicks 720-726 s: +8.16 deg`**, **`walk4 740-915 s: +7.57 deg (p90=7.93)`**, `kneel2: +9.04 deg`, **`walk5 1005-1055 s: +8.00 deg (p90=9.53)`**, `lying: +9.60 deg`), driven by `R_SH` live yaw error `+8.76..+10.13 deg` vs `R_TH` `+1.16..+1.95 deg`.

#### Table 1A: Pooled Upright `0..1055 s` Medians (`GT: L_TH=+7.0, R_TH=-1.5, L_SH=+12.5, R_SH=-13.0 deg`)

| Source & Gate Configuration | Admitted `L / R` (`s`) | `L_TH` (err) | `R_TH` (err) | `L_SH` (err) | `R_SH` (err) | Max Abs Err |
|---|---:|---:|---:|---:|---:|---:|
| **`REF_BONE` `phi[20,50]` `wn>=1.0, tw<=0.20`** | `8.17 / 7.32` | **`+6.75` (`-0.25`)** | **`-0.43` (`+1.07`)** | **`+11.91` (`-0.59`)** | **`-11.82` (`+1.18`)** | **`1.18 deg`** |
| `REF_BONE` `phi[20,50]` excl kicks `720-726 s` | `7.98 / 7.32` | `+6.75` (`-0.25`) | `-0.43` (`+1.07`) | `+11.71` (`-0.79`) | `-11.82` (`+1.18`) | `1.18 deg` |
| `REF_BONE` `phi>=20` `wn>=1.0, tw<=0.20` | `9.81 / 8.48` | `+6.99` (`-0.01`) | `+0.07` (`+1.57`) | `+11.79` (`-0.71`) | `-11.61` (`+1.39`) | `1.57 deg` |
| **`LIVE_ROT` `phi[20,50]` `wn>=1.0, tw<=0.20`** | `8.12 / 7.20` | **`+7.66` (`+0.66`)** | **`-3.29` (`-1.79`)** | **`+11.49` (`-1.01`)** | **`-9.66` (`+3.34`)** | **`3.34 deg`** |
| **`LIVE_ROT` `phi[20,50] + win_tw<=0.22`** (`A4`) | `1.74 / 1.83` | **`+7.40` (`+0.40`)** | **`-0.53` (`+0.97`)** | **`+11.81` (`-0.69`)** | **`-9.30` (`+3.70`)** | **`3.70 deg`** |
| **`LIVE_ROT` `phi[20,50] + win_tw<=0.20 + coh>=0.85`** | `1.25 / 1.56` | **`+7.40` (`+0.40`)** | **`-1.44` (`+0.06`)** | **`+10.72` (`-1.78`)** | **`-9.85` (`+3.15`)** | **`3.15 deg`** |
| `LIVE_ROT` `phi>=20` `wn>=1.0, tw<=0.20` (`A0`) | `9.30 / 7.94` | `+7.70` (`+0.70`) | `-2.22` (`-0.72`) | `+11.31` (`-1.19`) | `-9.38` (`+3.62`) | `3.62 deg` |
| `LIVE_ROT` `phi>=20 + win_tw<=0.22` (`A1`) | `2.19 / 2.06` | `+7.18` (`+0.18`) | `+0.78` (`+2.28`) | `+11.57` (`-0.93`) | `-8.95` (`+4.05`) | `4.05 deg` |

#### Table 1B: Strictly Causal Recursive Huber-Kalman Filter Timelines (`t = 0..2227 s`, `P0 = (20 deg)^2`)

| Causal Variant & Source | Admitted `0-1055 s` (`L/R`) | `t = 85 s` RMSE | `t = 700 s` RMSE | `t = 1055 s`: `L_TH / R_TH / L_SH / R_SH` (errs) | `t = 2227 s` RMSE |
|---|---:|---:|---:|---|---:|
| **`REF_BONE` `50 ms LPF A` (oracle yaw)** | `4.52 / 2.96 s` | `3.11 deg` | `2.20 deg` | **`+5.43 (-1.57) / -0.20 (+1.30) / +10.82 (-1.68) / -11.30 (+1.70)` (`1.57 deg`)** | **`1.59 deg`** |
| **`LIVE_ROT` `A1_air` (`win_tw<=0.22, ank_diff>=3cm`)** | `1.64 / 1.55 s` | `4.58 deg` | `3.18 deg` | `+5.38 (-1.62) / +1.23 (+2.73) / +10.82 (-1.68) / -9.98 (+3.02)` (`2.35 deg`) | **`2.29 deg`** |
| **`LIVE_ROT` `A1` (`win_tw<=0.22, phi>=20`)** | `2.19 / 2.06 s` | `4.20 deg` | `3.23 deg` | `+5.96 (-1.04) / -0.09 (+1.41) / +11.17 (-1.33) / -8.43 (+4.57)` (`2.53 deg`) | **`2.51 deg`** |
| **`LIVE_ROT` `Mode A` (`win_tw<=0.18 + coh>=0.85`)** | `1.09 / 1.25 s` | `4.89 deg` | `3.49 deg` | `+6.97 (-0.03) / +0.36 (+1.86) / +9.73 (-2.77) / -8.01 (+4.99)` (`3.00 deg`) | **`2.96 deg`** |
| `LIVE_ROT` `A` (`win_tw<=0.30, streak>=3`) | `1.10 / 1.20 s` | `4.36 deg` | `3.45 deg` | `+5.88 (-1.12) / +2.68 (+4.18) / +10.99 (-1.51) / -8.47 (+4.53)` (`3.22 deg`) | `3.19 deg` |
| `LIVE_ROT` `50 ms LPF A` (`win_tw<=0.25, >=3/8`) | `4.43 / 2.73 s` | `6.33 deg` | `3.92 deg` | `+6.31 (-0.69) / +1.58 (+3.08) / +10.18 (-2.32) / -7.68 (+5.32)` (`3.31 deg`) | `3.33 deg` |
| `LIVE_ROT` `B1_act` (flexion plane, active) | `1.03 / 1.10 s` | `3.62 deg` | `6.26 deg` | `+7.05 (+0.05) / +4.73 (+6.23) / +10.56 (-1.94) / -4.45 (+8.55)` (`5.38 deg`) | `5.37 deg` |
| `LIVE_ROT` `B2_roll` (single-bone gravity roll) | `5.13 / 50.29 s` | `6.91 deg` | `14.43 deg` | `-24.55 (-31.55) / +20.46 (+21.96) / +21.49 (+8.99) / +7.35 (+20.35)` (`22.20 deg`) | **`22.21 deg`** |

*(Note: Combining `B1` with `A` (`A+B1`) consistently degraded `LIVE_ROT` accuracy relative to `A` alone - e.g., `2.51 -> 3.45 deg` RMSE on `A1` and `2.96 -> 3.90 deg` on `Mode A` - because `B1` is more sensitive to both `dpsi` and deep-flexion/stance geometry on `R_TH`/`R_SH`.)*

#### Table 1C: Safety Audit Across Non-Walking and Adversarial Regimes (`065729`, `LIVE_ROT`)

| Regime / Trap Interval | `Mode A` (`win_tw<=0.18 + coh>=0.85`) | `A1` (`win_tw<=0.22`) | `A` (`win_tw<=0.30, streak>=3`) |
|---|---|---|---|
| **Sitting `248-610 s` (`362 s`)** | **`0.00 / 0.00 s` \| `0.00 deg` drift** | **`0.00 / 0.00 s` \| `0.00 deg`** | **`0.00 / 0.00 s` \| `0.00 deg`** |
| **Kneel #1 (`ref is_kneel`)** | **`0.00 / 0.00 s` \| `0.00 deg` drift** | **`0.00 / 0.00 s` \| `0.00 deg`** | **`0.00 / 0.00 s` \| `0.00 deg`** |
| Kneel #1 `78-205 s` (incl. upright walk transitions) | `0.00 / 0.00 s` \| `0.00 deg` | `0.07 / 0.02 s` \| `net 1.09 deg` | `0.04 / 0.00 s` \| `net 0.75 deg` |
| **Kneel #2 (`ref is_kneel`)** | **`0.00 / 0.00 s` \| `0.00 deg` drift** | **`0.00 / 0.00 s` \| `0.00 deg`** | **`0.00 / 0.00 s` \| `0.00 deg`** |
| Kneel #2 `914-1015 s` (incl. upright walk transitions) | `0.24 / 0.00 s` \| `net 1.16 deg` | `0.27 / 0.03 s` \| `net 0.55 deg` | `0.11 / 0.00 s` \| `net 0.53 deg` |
| **Oblique Kicks `720-726 s` (`6 s`)** | **`0.00 / 0.00 s` \| `0.00 deg` drift** | `0.04 / 0.00 s` \| `net 0.07 deg` | **`0.00 / 0.00 s` \| `0.00 deg`** |
| **Quiet Stand (`0-63 s` initial)** | **`0.00 / 0.00 s` \| `0.00 deg` drift** | `0.02 / 0.00 s` \| `5.52 deg` (1 frame @ `P0=20^2`) | `0.00 / 0.04 s` \| `9.64 deg` (`0.00/0.00 s` @ `win_tw<=0.25`) |
| **Quiet Stand (`is_up & wn < 0.3`)** | **`0.00 / 0.00 s` \| `0.00 deg` drift** | **`0.00 / 0.00 s` \| `0.00 deg`** | **`0.00 / 0.00 s` \| `0.00 deg`** |
| **Lying (`ref is_lying`)** | **`0.00 / 0.00 s` \| `0.00 deg` drift** | **`0.00 / 0.00 s` \| `0.00 deg`** | **`0.00 / 0.00 s` \| `0.00 deg`** |
| Lying `1055-2080 s` (incl. `1055-1069.7 s` pre-lie stand) | `0.02 / 0.00 s` \| `0.16 deg` | `0.07 / 0.00 s` \| `net 0.12 deg` | `0.02 / 0.00 s` \| `net 0.20 deg` |

**Audit Safety Caveats:**
1. Every reference `is_sit_chair`, `is_kneel`, `is_lying`, and low-motion Quiet Stand mask admitted **`0.00 s` (`0.00 deg` drift)** across all twist-gated causal variants; the small non-zero seconds inside `[78..205]`, `[914..1015]`, and `[1055..2080]` occurred strictly on `is_upright_obs == True` walking transitions.
2. However, during `0-63 s` before any evidence had accumulated (`P = (20 deg)^2`), a single `0.02-0.04 s` transient leg shift passed `A1` (`win_tw <= 0.22`) and loose `A` (`win_tw <= 0.30, streak >= 3`), jumping `m_hat` by `5.52..9.64 deg`. Tightening to `win_tw <= 0.25 + streak >= 3` or `coh >= 0.85` - and preserving `OnlineMountingEstimator`'s `LEG_MIN_EV_S >= 0.55 s` evidence threshold before slewing - eliminates this cold-start jump to `0.00 / 0.00 s` (`0.00 deg`).

---

### 1.4 Yaw-Drift-Free Seel (2012) Scalar Hinge (`||w_th x h_th|| = ||w_sh x h_sh||`) `[SHARK VERIFIED]`

Using local bone-frame angular velocities `w_th_loc = R_th^T w_th`, `w_sh_loc = R_sh^T w_sh`, and horizontal unit hinge vectors `h(m) = [cos(m), 0, sin(m)]^T`, Seel's scalar constraint minimizes `mean(r(m_th, m_sh)^2)` where:
```text
r(m_th, m_sh) = ||w_th_loc x h(m_th)|| - ||w_sh_loc x h(m_sh)||
              = sqrt(||w_th_loc||^2 - (w_th_loc . h_th)^2)
              - sqrt(||w_sh_loc||^2 - (w_sh_loc . h_sh)^2)
```
Because both terms are computed exclusively in their respective local sensor frames, `r(m_th, m_sh)` has **exact zero dependence on live world yaw drift `dpsi`**.

#### Table 1D: Seel Scalar Hinge Evaluation on `065729` (`LIVE_ROT`, `0..1055 s`, Nelder-Mead from `[0, 0]`)

| Gated Frame Subset (`LIVE_ROT`, `0..1055 s`) | Side L (`dur`) | `L_TH` (err vs `+7.0`) | `L_SH` (err vs `+12.5`) | Side R (`dur`) | `R_TH` (err vs `-1.5`) | `R_SH` (err vs `-13.0`) | `rms_r` (`L / R` rad/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`phi[20,50] + win_tw<=0.22`** | `1.74 s` | `+5.27` (`-1.73`) | `+5.63` (**`-6.87`!**) | `1.83 s` | **`-1.07` (`+0.43`)** | **`-12.60` (`+0.40`)** | `0.249 / 0.207` |
| **`A1`: `phi>=20 + win_tw<=0.22`** | `2.19 s` | `+3.75` (`-3.25`) | `+10.70` (`-1.80`) | `2.06 s` | **`-0.72` (`+0.78`)** | **`-11.81` (`+1.19`)** | `0.254 / 0.213` |
| `phi[20,50], tw<=0.20` (no `win_tw`) | `8.12 s` | `+4.66` (`-2.34`) | `+10.30` (`-2.20`) | `7.20 s` | `+1.37` (`+2.87`) | **`-13.48` (`-0.48`)** | `0.229 / 0.228` |
| `phi>=20, tw<=0.20` (no `win_tw`) | `9.30 s` | `+4.45` (`-2.55`) | `+10.96` (`-1.54`) | `7.94 s` | `+3.48` (`+4.98`) | **`-12.83` (`+0.17`)** | `0.231 / 0.227` |
| `Mode A`: `win_tw<=0.18 + coh>=0.85` | `1.09 s` | **`+6.11` (`-0.89`)** | `+10.36` (`-2.14`) | `1.25 s` | `+2.09` (`+3.59`) | **`-11.04` (`+1.96`)** | `0.191 / 0.223` |
| `win_tw<=0.30, streak>=3` | `1.10 s` | `+5.86` (`-1.14`) | `+10.24` (`-2.26`) | `1.20 s` | **`+20.53` (`+22.03`!)** | `-8.36` (`+4.64`) | `0.263 / 0.177` |

**Verified Breakthrough & Critical Degeneracy Linked to Nowka/Kok/Seel (2019):**
- **Breakthrough:** On Side R, where live `dpsi` reached `+7.57..+8.00 deg` and biased `Signal A` `R_SH` to `-8.43..-9.85 deg` (`+3.15..+4.57 deg` err), Seel completely removed `dpsi`, recovering **`R_TH = -1.07 (+0.43), R_SH = -12.60 (+0.40)`** on `phi[20,50] + win_tw <= 0.22`, **`R_TH = -0.72 (+0.78), R_SH = -11.81 (+1.19)`** on `A1`, and **`R_SH = -12.83..-13.48 deg` (err `<= 0.48 deg`)** on the `7.2-7.9 s` sets.
- **Verified Hessian Degeneracy Collapse:** When narrow gating isolates near-1D sagittal bending with little off-axis `w_perp`, both `||w x h||` terms become small and the 2D objective forms a flat valley. In `065729`, this caused two sharp failures: **`R_TH = +20.53 deg` (err `+22.03 deg`)** on the `1.20 s` `win_tw <= 0.30, streak >= 3` subset (even with lower `rms_r = 0.177 rad/s`), and **`L_SH = +5.63 deg` (err `-6.87 deg`)** on the `1.74 s` `phi[20,50] + win_tw <= 0.22` subset. This directly confirms **Nowka, Kok, & Seel (2019 ECC)** `[PUBLISHED LITERATURE]`, which proved mathematically that pure single-axis hinge rotation without spatial reorientation of the hinge axis leaves transverse parameters unidentifiable!
- **Sign Ambiguity & The Signal A vs Seel Trade-Off:** Because `||w x h|| == ||w x (-h)||`, Seel carries `+-180 deg` hemisphere ambiguity unless bounded (`|m| <= 30..40 deg`) or initialized from `Signal A` / anatomical prior. More deeply, there is a **structural excitation trade-off**: `Signal A` achieves peak accuracy on pure low-twist hinge swings (`tw <= 0.20`), whereas Seel mathematically requires non-zero off-hinge angular velocity `w_perp` (e.g., turns, hip sway, multi-plane stepping) to condition its 2x2 Gauss-Newton Hessian! Production deployment must therefore pair Seel with a formal 2x2 Hessian minimum-eigenvalue gate (`lambda_min`), Tikhonov / `Signal A` prior regularization, and robust loss.

---

### 1.5 Verified Knee Biomechanics: `065729` Cross-Checked Against Published Biomechanics

1. **Deep Flexion (`phi >= 50 deg`) Quadriceps Strap Twist:**
   - `[SHARK VERIFIED]` On `065729` (`REF_BONE`, Side R, GT `R_TH = -1.5 deg`): Shallow (`phi 10..25 deg`, `6.04 s`) gives `A_TH = -1.06 deg` (`+0.44` err); Mid (`phi 25..50 deg`, `5.86 s`) gives `A_TH = -0.19 deg` (`+1.31` err); **Deep (`phi >= 50 deg`, `0.84 s`) jumps to `A_TH = +10.00 deg` (`+11.50 deg` err, `iqr = 10.9`)**, with `B1_TH` jumping `-0.70 -> +0.68 -> +6.52 deg`. `LIVE_ROT` reproduces the exact jump (`-1.95 -> +9.27 deg`, `+10.77 deg` err). Capping at `phi <= 50 deg` removes this twist cleanly (`R_TH` error drops `+2.28 -> +0.97 deg` on `LIVE + win_tw`).
   - `[PUBLISHED LITERATURE]` Directly matches **Ancillao, Aertbelien, & De Schutter (2021)** and **Camomilla et al. (2017)**, which quantify thigh rigid soft-tissue artifact (STA) at **`~7-10 deg` in rotation** and **`~18-20 mm` in translation** (peaking up to **`~25 mm`** local bulge during deep flexion/squatting), where quadriceps/hamstring volumetric bulging past `90-120 deg` tilts thigh straps independently of the femur and degrades out-of-plane axes nonlinearly.
2. **Tibial Screw-Home Rotation (`phi < 20 deg` Terminal Extension):**
   - `[SHARK VERIFIED]` On `065729` (`REF_BONE`, `A_SH`): Side R (GT `-13.0`) shifts from **`-9.48 deg`** (`10..25 deg`) to **`-12.12 deg`** (`25..50 deg`) = **`+2.64 deg` shift** (`LIVE_ROT`: `-7.11` vs `-9.85` = `+2.74 deg`). Side L (GT `+12.5`) shifts from **`+13.42 deg`** (`10..25 deg`) to **`+11.18 deg`** (`25..50 deg`) = **`+2.24 deg` shift** (`+2.84 deg` to Deep `+10.58`; `LIVE_ROT` `+2.82 deg`). Flexion vs extension asymmetry on `A_TH` also spans `1.06..2.53 deg`. Requiring `phi >= 20 deg` avoids terminal extension (`phi >= 0` `MaxErr = 5.13 deg` vs `phi >= 20` `3.62 deg`).
   - `[PUBLISHED LITERATURE]` Directly matches **Weygers et al. (2021, *J. Biomech.* & *Sci. Data*)**, whose cadaveric bone-fixed (zero-STA) tibiofemoral rig proved that even with zero skin motion, coupled rolling/sliding and the screw-home mechanism make secondary knee axes deviate by amounts comparable to their entire physiological ROM under idealized hinge assumptions; and **Piazza & Cavanagh (2000)**, showing `~5-15 deg` of automatic tibial external rotation in the final `20-30 deg` of extension where a `2-5 deg` flexion-axis error creates up to `~15 deg` of spurious screw-home crosstalk.
   - **Combined Biomechanical Window:** Together, terminal-extension screw-home (`< 20 deg`) and deep-flexion quad bulge (`> 50 deg` in strapped VR trackers; `> 90 deg` severely in clinical gait) isolate **`phi in [20, 50] deg`** as the cleanest fixed-axis knee-hinge sweet spot for thigh-shin S2S estimation.
3. **Hip Abduction/Turnout, Stance-vs-Swing Dynamics & Oblique Kicks:**
   - `[SHARK VERIFIED]` Single-bone gravity roll (`B2_roll`) fails at `22.20 deg` RMSE due to hip abduction/turnout. Swing (`in-air`, `ank_diff >= 4 cm`) vs planted stance splits `A_TH`/`A_SH` by `~4 deg` (`REF_BONE`: `L_TH +5.02 vs +9.53`, `L_SH +9.98 vs +13.98`; `R_TH +2.85 vs -1.70`, `R_SH -12.64 vs -8.67`), reflecting open-chain swing vs closed-chain load-bearing kinematics. Oblique left kicks (`720-726 s`) carry median axial twist `med_tw = 0.60..0.61` (`L_SH` raw `+36.58..+39.05 deg`), crushed to `0.00 s` (`0.00 deg`) by causal windowed twist gating.

---

## 2. Origin & Lineage: Seel/Schauer/Raisch -> Laidig/VQF/`qmt` -> Magnetometer-Free Biomechanics Ecosystem `[PUBLISHED LITERATURE]`

The kinematic knee-hinge mounting law used in Section 1 is not an isolated trick - it is the founding equation of a rich, cohesive magnetometer-free inertial biomechanics research lineage centered at TU Berlin / Leibniz University Hannover, Linkoping University, KU Leuven, DFKI Kaiserslautern, and MIT/UMich.

### 2.1 Chronological & Conceptual Spine (TU Berlin / Hannover Lineage)

1. **Alignment-Free 1-DOF Hinge & Spherical Joint Centers - Seel, Schauer, & Raisch (2012 CCA; 2014 *Sensors*):**
   Introduced the two magnetometer-free scalar norm laws: `e_axis = ||g1 x j1||_2 - ||g2 x j2||_2 = 0` for 1-DOF hinge axes (`j1, j2` parameterized in spherical coordinates and solved by Gauss-Newton) and `e_pos = ||a1 - Gamma_{g1}(o1)||_2 - ||a2 - Gamma_{g2}(o2)||_2 = 0` for sensor-to-joint-center vectors (`o1, o2`), with `Gamma_g(o) = g x (g x o) + g_dot x o`. Demonstrated `< 1 deg` prosthetic and `~3 deg` (`3-4 deg`) human knee flexion RMSE and `~1 deg` ankle RMSE vs optical motion capture, and resolved the 4-way sign ambiguity `(+-j1, +-j2)` via trajectory congruence / acceleration residuals.
2. **2-DOF Self-Calibrating Elbow & Inclination Decoupling (2017):**
   - **Muller, Begin, Schauer, & Seel (2017 *IEEE JBHI*):** Generalized alignment-free self-calibration to the 2-DOF elbow (FE axis `j1` + PS axis `j2` + fixed carrying angle) via `w_12 = alpha1_dot * j1 + alpha2_dot * j2`, converging in `< 9.5 s` of arbitrary motion (`2.7 deg` FE, `3.8 deg` PS RMS).
   - **Seel & Ruppin (2017 *IFAC*):** Decoupled accelerometer-based inclination from magnetic yaw disturbances - the architectural foundation of VQF.
   - **Laidig, Schauer, & Seel (2017 *IEEE ICORR*):** Pivoted from pure S2S calibration to **magnetometer-free relative heading (`delta`) recovery** around vertical gravity `e_z` for 1-DOF approximate hinges, adding singularity handling near vertical axes (`j || e_z`) and slashing magnetically disturbed joint-angle RMSE from **`25.8 deg` down to `2.6 deg`**. (Companion elbow work: Laidig, Muller, & Seel 2017 *CDBME*.)
3. **Formal Identifiability & 2-DOF Real-Time Heading (2019):**
   - **Nowka, Kok, & Seel (2019 *ECC*):** Formal identifiability proof for 1-DOF hinge axes from 6D IMU constraints - proved constant joint angle gives zero observability, pure fixed-axis rotation leaves transverse components ambiguous, and purely planar vertical motion with a strictly horizontal axis creates a horizontal-axis degeneracy unless the axis reorients relative to gravity or 3D excitation occurs.
   - **Laidig, Lehmann, Begin, & Seel (2019 *IEEE EMBC*):** Extended real-time magnetometer-free relative heading `delta` to **2-DOF joints** (elbow, wrist, ankle, saddle/Cardan) via `j1_I^T * R_z(delta) * j2_I = 0` over sliding `1-5 s` windows with a dedicated singularity filter (`< 3 deg` mechanical, `< 6 deg` biological).
4. **Sliding-Window 1-DOF & Arbitrary 3-DOF ROM Heading (2020):**
   - **Lehmann, Laidig, & Seel (2020 *AUTOMED*):** Sliding-window 1-DOF heading cost `eps(delta) = sum_{k=1}^N (beta(t_k, delta)^2 + gamma(t_k, delta)^2)` eliminating long-term heading drift.
   - **Lehmann, Laidig, Deimel, & Seel (2020 *IFAC World Congress*):** Generalized heading recovery to **arbitrary 3-DOF joints** using moving-horizon anatomical ROM inequality penalties `V_ROM(R_rel(t_k, delta))`, achieving **`2.1 deg` total RMSE** and **`0.8 deg` heading `delta_RMS`** (`< 4 deg` sustained) on a bounded-ROM mechanical phantom whenever trajectories explore ROM boundaries.
   - **Seel, Kok, & McGinnis (2020 *Sensors*):** Tutorial synthesis of magnetometer-free inertial biomechanics.
5. **Calibration-Free Foot Gait, Unified 2-DOF Self-Cal, VQF & `qmt` (2021-2023):**
   - **Laidig et al. (2021 *Front. Digit. Health*):** Magnetometer-free foot-flat + ZUPT + VQF gait assessment (`0.67 deg` pitch, `0.63 deg` roll, `1.17 deg` yaw, `0.51 cm` vertical lift), while quantifying the exact bilateral inter-foot heading limit (`34.34%` step width / `35.20%` swing width rRMSE without inter-leg coupling).
   - **Laidig, Weygers, & Seel (2022 *Sensors*, `s22249850`):** Unified simultaneous 2-DOF axis self-calibration (`j1, j2` with polar chart switching when `|sin(theta)| < 0.5` / `1 deg` pole margin, plus carrying angle `beta_0`) and relative heading `Delta_psi` in `~10 s` of arbitrary motion (`2.1 deg` FE, `3.7 deg` PS RMSE vs OMC - beating 9D magnetometers on FE).
   - **Laidig & Seel (2023 *Information Fusion*, VQF):** Decoupled almost-inertial-frame 6D inclination + dedicated rest detection and dual rest/motion gyro-bias Kalman filter (`2.9 deg` average RMSE vs `5.3-16.7 deg` across 8 baselines; acausal `offlineVQF` `~2.37 deg`), slowing relative yaw drift `d(delta)/dt` between kinematic excitation events.
   - **`qmt` Open-Source Toolbox (`github.com/dlaidig/qmt`):** Reference implementation of `qmt.headingCorrection` (1-DOF, 2-DOF, 3-DOF), `jointAxisEstHingeOlsson`, and VQF.
   - **Weygers, Lehmann, Bachhuber, Laidig, & Seel (2023 *AUTOMED*):** Decade synthesis (*"Do we still need magnetometers for inertial motion tracking?"*) highlighting kinematic constraints' superiority indoors while flagging singularities and soft-tissue laxity as the remaining frontiers.

### 2.2 Wider Magnetometer-Free Biomechanics Ecosystem

- **Fast + Slow Weighted Hinge & Online Uncertainty (Linkoping / TU Berlin):** **Olsson & Halvorsen (2017 *FUSION*)** analyzed bias-compensated joint-center estimation (`3.1 mm` ideal vs `20-30 mm` human STA); **Olsson, Seel, Lehmann, & Halvorsen (2019 *FUSION*)** and **Olsson, Kok, Seel, & Halvorsen (2020 *Sensors*)** fused gyro and acceleration hinge constraints with adaptive norm-difference weighting `w_a(t_k) = 1 / sqrt(1 + (||a1|| - ||a2||)^2)`, dynamic subset selection (`125-1000` samples), and Hessian-curvature uncertainty (`SEQAD`), achieving `~2 deg` axis error in `~5 s` across both fast and slow speeds.
- **Tightly Coupled Joint-Center Acceleration Filtering & Cadaveric Limits (Linkoping / KU Leuven):** **Kok, Hol, & Schon (2014 *IFAC*; 2017 *FnTSP*)** formulated full-body magnetometer-free optimization using shared joint-center acceleration equality; **Weygers et al. (2020 *IEEE Sensors J.*)** built a drift-free tightly coupled EKF (`< 1.0 deg` gait FE, `< 3-4 deg` dynamic ADLs) and systematic review (2020 *Sensors*), followed by the zero-STA cadaveric validation (**Weygers et al. 2021 *J. Biomech.* & *Sci. Data***).
- **DFKI Kaiserslautern Lower-Body S2S & EKF Lineage:** **Miezal, Taetz, & Bleser (2016 *Sensors*, 2017 *ICRA*)** (online sliding-window S2S + probabilistic 4-point foot contact EKF), **Teufl et al. (2018 *Sensors*, `< 2.40 deg` 6-min walk; 2019 *PLOS ONE*, `< 3 deg` squats/jumps)**, and **Zimmermann, Taetz, & Bleser (2018 *Sensors*)** (CNN+LSTM lower-body segment assignment & alignment).
- **Factor-Graph Lower-Body & PCA Gait Calibration (MIT / UMich / UAlberta / EPFL / Bologna):** **McGrath, Fineman, & Stirling (2018 *Sensors*)** (walking PCA knee axis: `9.24 deg` abs / `3.49 deg` zero-mean RMSE), **McGrath & Stirling (2020, 2022 *Sensors*)** (GTSAM factor graph, `4.34 deg` knee RMSE, bilateral HJC `o_R - o_L` and straight-walk degeneracy proof); **Vitali et al. (2017 *Sensors*, `< 4 deg` CMM)** and **Vitali & Perkins (2020 *J. Biomech.*, 112-study S2S survey)**; **Nazarahari et al. (2019 *J. Biomech.* & *IEEE Sensors J.*)**; **Favre et al. (2008, 2009 *J. Biomech.*)** (`< 1 deg` repeatability, `4.0-8.1 deg` absolute error vs OMC); **Cutti et al. (2008, 2010 *MBEC*)**; **Vargas-Valencia et al. (2016 *Sensors*)**; **Pacher et al. (2020 *Sensors* 55-study review & *CMBBE* pelvis/hip)**; **Lebleu et al. (2020 *Sensors*)**; **Di Raimondo et al. (2022 *Sensors*)**; plus early upper-limb foundations (**Luinge, Veltink, & Baten 2007 *J. Biomech.***; **El-Gohary & McNames 2012, 2015 *IEEE TBME***; **Bonfiglio et al. 2024 *Front. Bioeng. Biotechnol.***).
- **Citation-Hygiene Note on "Salmond":** Systematic search across IEEE, *Sensors*, and *Journal of Biomechanics* confirmed **no lower-limb or pelvis IMU sensor-to-segment calibration paper** by an author named Salmond (matches were Gordon, Salmond, & Smith 1993 on particle filtering [`10.1049/ip-f-2.1993.0015`] and L. H. Salmond et al. 2015 on arm movement smoothness [`10.1152/jn.00712.2015`]).

---

## 3. The "Flower Field": Neighboring Methods Mapped to Every SlimeVR Body Part

### 3.1 Legs (Knee, Thigh, Shin, Ankle, Foot)

#### A. Knee S2S Mounting (`L_TH, R_TH, L_SH, R_SH`) `[SHARK VERIFIED]` + `[PUBLISHED LITERATURE]`
- **Hybrid `Signal A` + Excitation-Conditioned Seel + Olsson Weighting:**
  - `Signal A` (twist-gated `phi in [20, 50] deg`, upright `0.40 s` streak, `win_tw <= 0.20..0.25`, `coh >= 0.85` or `streak >= 3`, `LEG_MIN_EV_S >= 0.55 s`) provides fast, sign-unambiguous, well-conditioned convergence during small-room stepping (`<= 1.18 deg` on zero-`dpsi` reference, `2.29-3.00 deg` RMSE even under `+7.6 deg` live `dpsi`).
  - Seel's scalar constraint (`||w_th_loc x h_th|| = ||w_sh_loc x h_sh||`) removes live `dpsi` completely (`0.40..1.19 deg` err on `065729` Side R), but MUST only activate when the 2x2 Gauss-Newton Hessian has strong minimum eigenvalue (`lambda_min` gate verifying off-hinge 3D excitation, per Nowka/Kok/Seel 2019), initialized/regularized around `Signal A` to break hemisphere ambiguity.
  - **Olsson et al. (2019, 2020)** extends Seel into slow movements by fusing gyro hinge residuals `r_w` with gravity/accelerometer hinge residuals `r_a` weighted by:
    ```text
    w_a(t_k) = 1 / sqrt(1 + (||a1(t_k)|| - ||a2(t_k)||)^2)
    ```
    plus active sample selection (`125-1000` diverse samples) and online Hessian-curvature uncertainty (`SEQAD`) to declare convergence (`~2 deg` axis error in `~5 s`). In SHARK, adding a `SEQAD`-style curvature gate cleanly separates well-conditioned multi-plane bouts from degenerate 1D planar swings.

#### B. Laidig 1-DOF Knee-Hinge Relative Heading (`delta`) Recovery Without Walking Acceleration `[PUBLISHED LITERATURE]` + `[FIRST-PRINCIPLES GEOMETRY]`
- **Mechanism (Laidig, Schauer, & Seel 2017 *ICORR*; Lehmann, Laidig, & Seel 2020 *AUTOMED*):** Given calibrated local hinge axes `j1` (thigh) and `j2` (shin) and 6D gravity-aligned orientations `q1, q2`, relative heading error `delta(t)` around vertical `e_z = [0, 0, 1]^T` is parameterized by `q_delta = [cos(delta/2), e_z * sin(delta/2)]^T`. Mapping `j1_I = q1 * j1 * q1*` and `j2_I = q2 * j2 * q2*`, enforcing `j1_I = R_z(delta) * j2_I` (equivalently minimizing out-of-hinge Euler residuals `eps(delta) = sum_{k=1}^N (beta(t_k, delta)^2 + gamma(t_k, delta)^2)` over a sliding window) directly observes `delta(t)` **from static or moving knee posture alone - zero horizontal walking acceleration required!** Published accuracy: cut magnetic-disturbance RMSE from **`25.8 deg` to `2.6 deg`**.
- **Observability & Vertical Singularity:** Heading `delta` is strongly observable whenever the knee hinge axis is **horizontal** (standing, walking, bending, upright squatting) because rotating `j2_I` around `e_z` directly rotates the horizontal hinge vector. When the knee hinge axis points **vertically** (`j || e_z`, e.g., sitting cross-legged or lying on one side), `R_z(delta) * j2_I == j2_I`, creating a singularity with zero heading observability.
- **Direct Relevance to `065729` & Critical Guardrails Against SHARK Track C Traps:**
  - On `065729`, Side R carried `+7.57..+8.00 deg` live `dpsi` across `walk3..walk5` (`610-1055 s`) because `SVF4` translational acceleration was sparse. A Laidig 1-DOF knee-hinge factor between `R_TH` and `R_SH` directly observes that exact `dpsi` gap!
  - **Mandatory prerequisites (why early Phase 0-3 and Track C knee-hinge attempts failed in SHARK):** (1) Unlike `Signal A` mounting, Laidig heading **requires known `j1, j2` (calibrated leg mounting)** - any mounting error `e_m_th - e_m_sh` aliases 1:1 into `delta`! (2) Must stay strictly within upright `phi in [20, 50] deg` with low axial twist (`win_tw <= 0.20..0.25`) and horizontal-hinge conditioning (`||j_horiz|| >= 0.7`), excluding deep-flexion quad bulge (`> 50 deg`), terminal screw-home (`< 20 deg`), duck-foot static squats (`C5_sq` leaked `-33.88/+54.43 deg`), oblique kicks (`+157/-140/-177 deg`), and side-lying/cross-legged singularities.

#### C. Ankle & Foot (1-DOF/2-DOF Ankle vs Foot-Flat / ZUPT / ZARU) `[PUBLISHED LITERATURE]` + `[SHARK VERIFIED]`
- **Ankle Joint Constraints:** Seel et al. (2014) modeled the ankle as a 1-DOF plantar/dorsiflexion hinge (`~1 deg` gait RMSE); Laidig et al. (2019, 2022) modeled talocrural + subtalar motion as a 2-DOF joint (`< 6 deg` bio / `~2-4 deg` self-calibrated, noting anatomical axes are non-orthogonal/non-intersecting approximations). Meta-analysis benchmarks show aligned sagittal knee/ankle kinematics at `4.62 deg` RMSE (`95% CI: 3.34-5.90 deg`) vs `15-24 deg` uncalibrated transverse/frontal axes.
- **Foot-Flat + ZUPT + VQF (Laidig et al. 2021 *Front. Digit. Health*; Foxlin 2005; Skog et al. 2010; Mariani et al. 2013):** On **shoe-mounted** rigid foot IMUs, GLRT/SHOE zero-velocity detectors bound stride dead-reckoning to `0.1-0.3%` of distance, and Laidig (2021) achieved `0.67 +- 0.26 deg` pitch, `0.63 +- 0.19 deg` roll, `1.17 +- 0.69 deg` yaw, `0.51 +- 0.17 cm` vertical lift, and `0.34 +- 0.15 cm` lateral shift. **Crucially, Laidig (2021) also proved numerically that independent foot IMUs still fail on bilateral inter-foot heading (`34.34%` step width, `35.20%` swing width rRMSE)** without kinematic-chain coupling.
- **SHARK VR Reality Check (Confirmed NO-GOs on ZUPT & Active-Wear Shin ZARU):** `[SHARK VERIFIED]` Unlike outdoor shoe-mounted gait labs, indoor VR wearers stand in socks on carpet/rugs and shift weight continuously. In SHARK, HMD 3D position single-stance ZUPT pulled **`3.96 deg` false error (`25.6%` harm)** from `2-6 cm` sock glide (and dual-stance was swamped by `1.49 cm` crouch/sway noise). Similarly, active-wear grounded-shin ZARU on Capture #28 (`023041`) proved **NO-GO**: true `0.1..0.4 deg/10s` gyro drift was buried `8-50x` under real `~6 deg` (`1..15 deg/10s`) knee shuffles and `~90 deg` kneeling pivots, worsening `R_SH` by **`-114..-144%`** on Kneel #1 and flipping apparent drift sign (`+3.7 -> -3.1 deg`) between Kneel #1 and Kneel #2. Therefore, ZUPT/ZARU is only safe on dedicated rigid foot trackers with strict stance detection - never on shins or carpet-sliding ankles.

---

### 3.2 Arms (Upper Arm, Forearm/Elbow, Shoulder + 6-DOF VR Controllers & HMD)

#### A. Pure-IMU 2-DOF Elbow Constraint (`L_UA <-> L_FA`, `R_UA <-> R_FA`) `[PUBLISHED LITERATURE]` + `[FIRST-PRINCIPLES GEOMETRY]`
Modeled as a 2-DOF joint with humeroulnar flexion-extension (FE) axis `j1` fixed in upper-arm sensor `S1`, radioulnar pronation-supination (PS) axis `j2` fixed in forearm sensor `S2`, and fixed anatomical **carrying angle** offset `beta_0` (`5-15 deg`, so structural angle `alpha = 90 deg +- beta_0`, `cos(alpha) = sin(beta_0)`):

- **Published Equations (Muller et al. 2017 *JBHI*; Laidig et al. 2019 *EMBC*; Laidig, Weygers, & Seel 2022 *Sensors*, `s22249850`):**
  Let `u(t) = j1^{E1}(t) = R_{E1, S1}(t) * j1` and `v(t) = j2^{E2}(t) = R_{E2, S2}(t) * j2`. Because no 3rd rotation occurs around `j1 x j2`, the world-space dot product is invariant across all valid poses:
  ```text
  u(t)^T * (R_z(delta) * v(t)) = cos(alpha) = sin(beta_0)
  ```
  (Quaternion residual in Laidig 2019/2022: `e_{w,k}(delta_hat) = (arcsin(2*q0*q1 + 2*q2*q3) - beta_0) * r_{w,k}` with singularity rating weight `r_{w,k}`, paired with Muller's velocity subspace `w_12 = alpha1_dot * j1 + alpha2_dot * j2` for joint self-calibration.)
- **Published Performance:** Converges to stable `j1, j2` and relative heading `delta` in **`~10 s` of arbitrary unconstrained motion** (`< 9.5 s` Muller 2017; `~10 s` Laidig 2022), achieving **`2.1 deg` FE and `3.7 deg` PS RMSE** vs optical motion capture (Laidig 2022; `< 3 deg` mechanical / `< 6 deg` biological in Laidig 2019). Spherical coordinates `(theta_i, phi_i)` switch local chart near poles (`|sin(theta_i)| < 0.5` or `1 deg` margin).
- **Algebraic Expansion, Singularities & Practical Traps (`[FIRST-PRINCIPLES GEOMETRY]`):**
  Expanding `u^T * R_z(delta) * v = c` (`c = sin(beta_0)`) gives `A(t) cos(delta) + B(t) sin(delta) + C(t) = 0`, where `A = ux*vx + uy*vy`, `B = uy*vx - ux*vy`, `C = uz*vz - c`, obeying:
  ```text
  A(t)^2 + B(t)^2 = (ux^2 + uy^2) * (vx^2 + vy^2) = sin^2(tilt_1) * sin^2(tilt_2)
  ```
  This exposes four mandatory engineering guardrails:
  1. **Hanging-Arm Vertical Singularity:** If EITHER `j1 || g` (transverse horizontal forearm sweep) OR `j2 || g` (arm hanging straight down at the user's side), `A = B = 0` and `delta` disappears identically. Raising/flexing the forearm immediately restores observability.
  2. **2-Way Static Mirror Ambiguity:** Any single pose has two mirror solutions for `delta` across `atan2(B, A)` (merging with zero Jacobian sensitivity when `|C| = sqrt(A^2 + B^2)`). Resolving the mirror requires gyro continuity or multi-tilt windows.
  3. **Carrying Angle & Forearm Strap Placement:** Ignoring `beta_0` (`5-15 deg`) biases `delta` by `~beta_0 / (||u_xy|| * ||v_xy||)`. Also, PS rotates the radius around the ulna: a wrist-side forearm strap sees full PS, whereas a proximal elbow-side strap sees mostly ulna, adding mounting-location error; upper-arm biceps/triceps deformation degrades humeral axial fidelity.
  4. **Relative-Only Limit:** Pure-IMU 2-DOF elbow locks `delta_{u,f}` between upper arm and forearm, NOT absolute world yaw of the arm pair.

#### B. VR-Specific Unlock: 6-DOF Hand Controllers + 6-DOF HMD
- **Published Sparse VR / Hybrid IMU Landscape `[PUBLISHED LITERATURE]`:**
  - Analytical 2-bone IK: **Tolani, Goswami, & Badler (2000 *Graphical Models*)** (closed-form 7-DOF arm IK parameterized by the **swivel angle** circle of `p_E` around `p_W - p_S`).
  - Wrist/sparse inertial arm priors: **ArmTrak** (Shen et al. 2016 *MobiSys*) and **MUSE** (Shen et al. 2018 *MobiCom*).
  - 3-point VR pose reconstruction (HMD + 2 controllers): **CoolMoves** (Ahuja et al. 2021 *IMWUT*), **AvatarPoser** (Jiang et al. 2022 *ECCV*), **QuestSim** (Winkler et al. 2022 *SIGGRAPH Asia*), **SparsePoser** (Ponton et al. 2023 *ACM TOG*), **EgoPoser** (Jiang et al. 2024).
  - Hybrid 6-DOF VR + sparse body IMUs / dynamic calibrators: **HMD-Poser** (Dai et al. 2024 *CVPR*, on-device Quest/PICO fusion of HMD + controllers + 2-3 IMUs + body shape), **Fusion Poser** (`PMC9234850`), **EMHI / MEPoser** (2024), **Ultra Inertial Poser / UIP** (ETH SIPLab 2024 *SIGGRAPH*, UWB inter-sensor distance ranging analogous to known controller-to-HMD vectors), **TIC** (Zuo et al. 2025 *ACM TOG / SIGGRAPH 2025 Best Paper*, dynamic Transformer estimating continuous world drift `R_{G'G}` and S2S mounting `R_{BS}` without T-pose), and **VAIC** (Hollidt & Holz 2026 *SIGGRAPH Asia*, monocular video + uncalibrated IMUs, `~95.9%` bone assignment). Industry references include Meta Quest IOBT (camera-based upper-body tracking), Standable (procedural FBE), and stock SlimeVR arm modes (currently manual reset only).

- **First-Principles Geometric Unlocks for SlimeVR `[FIRST-PRINCIPLES GEOMETRY / PROPOSED DESIGN]`:**
  Published literature covers pure-IMU 2-DOF elbows and neural VR posers, but leaves a clear analytical gap for **online heading and S2S mounting of arm IMUs anchored by 6-DOF VR controllers**. Two distinct geometric regimes emerge:

  1. **Scenario 1 - Upper-Arm IMU + 6-DOF Hand Controller (No Forearm IMU) + Estimated Shoulder `p_S(t)`:**
     Let `d(t) = p_W(t) - p_S(t)` in drift-free world frame `W`, `v_u(t) = R_{E1, S1}(t) * b_u^{S1}`, and bone lengths `L_u`, `L_f`.
     - **Constraint 1 (Rigid Forearm-Length Closure -> World Yaw `delta_u` & 2-DOF Humerus Axis `b_u^{S1}`):**
       Enforcing `||p_W(t) - (p_S(t) + L_u * R_z(delta_u) * v_u(t))||^2 = L_f^2` yields:
       ```text
       d(t)^T * (R_z(delta_u) * v_u(t)) = (||d(t)||^2 + L_u^2 - L_f^2) / (2 * L_u)
       ```
       This has the **exact same `A cos(delta_u) + B sin(delta_u) = C` form** as Laidig's 2-DOF equation, except `d(t)` lives in **drift-free world frame `W`**, so it directly observes **absolute world yaw `delta_u`** (equivalent to intersecting the IMU's gravity-anchored elevation cone with Tolani's swivel circle in at most 2 symmetric points, disambiguated across 2+ non-coplanar poses). Singular when `v_u || g` or `d || g`; **best conditioned when the arm is raised/extended horizontally (`||d|| -> L_u + L_f`)**, maximizing Fisher information on `delta_u`! Across varied 3D reaches, this also constrains the 2-DOF humerus axis `b_u^{S1}`.
     - **Constraint 2 (Elbow Orthogonality -> Humeral Axial Mounting Roll `j1^{S1}`):**
       Whenever the elbow flexes (`||d|| < L_u + L_f`, practically `> 15-20 deg`, and in SHARK batch calibration strictly `70-130 deg`), the forearm vector `p_W - p_E` must stay perpendicular to the elbow FE axis `j1^W` up to carrying angle `beta_0`:
       ```text
       (R_z(delta_u) * R_{E1, S1}(t) * j1^{S1})^T * (p_W(t) - p_E(t)) = L_f * sin(beta_0)
       ```
       This observes the missing humeral roll axis `j1^{S1}` (full 3-DOF S2S mounting + world yaw!), and even observes `delta_u` when the upper arm hangs vertically (`v_u || g`) if the elbow is bent `~90 deg` horizontally.
     - **Mandatory Practical & SHARK Guardrails:**
       - *Shoulder-center sensitivity:* Because `p_S` is propagated from HMD -> neck -> chest -> clavicle, scapular protraction/elevation moves the true glenohumeral joint by **`3-8 cm`**, and chest yaw error adds `~18 cm * sin(20 deg) ~= 6 cm` - a `6 cm` error over a `30 cm` humerus creates `~11 deg` bias in `delta_u` if treated as a hard constraint! Thus Scenario 1 MUST be low-gain/soft-weighted.
       - *SHARK `103616` elbow-angle lesson `[SHARK VERIFIED]`:* For pure-XYZ elbow-plane mounting (`p_shoulder -> p_elbow -> p_hand`), flexion **`< 50-60 deg` triggers collinearity blow-up (`56..89 deg` yaw spikes)**, and **`45-60 deg` palm-up curls inject `25-35 deg` carrying-angle + pronation bias**; unaligned arm yaw (`psi_L = -29 deg`) aliases directly into mounting. Only **`70-130 deg`** bent-elbow triangles (`std 1.1..4 deg`) with settled arm yaw and a `> 5 cm` forearm-length jump filter are safe (already deployed in `ContinuousMountingCalibrator`).
       - *SHARK controller set-down trap (`LESSONS_LEARNED.md:30`) `[SHARK VERIFIED]`:* Setting controllers down or letting inside-out Quest Pro controllers lose tracking threw `+79 deg` false pulls on body heading; any controller-anchored arm estimator must reject non-held / tracking-lost / forearm-length-violating frames (`| ||p_W - p_E|| - L_f | > 5 cm`).

  2. **Scenario 2 - Upper-Arm IMU + Forearm IMU + 6-DOF Hand Controller (Zero Dependence on Shoulder `p_S`!):**
     - The human **wrist** is a **2-DOF joint** (flexion-extension + radial-ulnar deviation; pronation-supination occurs in the forearm, not the wrist; Laidig 2019 *EMBC*).
     - **Shoulder-Free Chain:** (1) The 6-DOF hand controller anchors forearm world yaw `delta_f` directly into world frame `W` through the 2-DOF wrist constraint + PS angular-rate alignment (limited only by grip slip and wrist deviation); (2) Laidig's 2-DOF elbow constraint (`j1^{E1} . R_z(delta_{u,f}) j2^{E2} = sin(beta_0)`) locks upper-arm-to-forearm heading `delta_{u,f}` and self-calibrates `j1, j2`; (3) Composing `delta_u = delta_f + delta_{u,f}` anchors the upper arm to `W` **completely independent of shoulder position `p_S`, scapular shift, chest yaw, or bone lengths `L_u, L_f`!**
     - *(Bonus soft cue: tracing backward from both controllers `p_W -> p_E -> p_S_L, p_S_R` yields a rough bilateral shoulder vector `p_S_R - p_S_L` as a very soft chest heading bound, subject to arm-length/wrist noise.)*

---

### 3.3 Hips / Waist / Chest (3-DOF Pelvis, Spine, and Hips)

#### A. 3-DOF Joint ROM Constraints (Lehmann, Laidig, Deimel, & Seel 2020 *IFAC*) `[PUBLISHED LITERATURE]`
- **Formulation:** Minimizes a moving-horizon cost `J = sum_{k=k0}^{k0+N} ( V_ROM(alpha_k(psi)) + w_psi * ||psi_k - psi_{k-1}||^2 )` where `V_ROM` penalizes candidate relative yaw `psi` only when reconstructed joint angles violate `[alpha_min, alpha_max]`.
- **Published Performance:** On a bounded-ROM multi-axis mechanical phantom, achieved **`2.1 deg` total RMSE**, **`0.8 deg` heading `delta_RMS`**, and **`< 4 deg` sustained total error**.
- **Critical Limitation & SHARK Cross-Check:** `V_ROM == 0` everywhere inside the feasible ROM box, creating an unobservable **interior deadband** unless the user repeatedly sweeps against multiple ROM limits (and requiring known S2S alignment). In SHARK (`LESSONS_LEARNED.md`), tight live zero-lag Swing-Twist ROM cones (`45/35/60 deg`) were tested and **rejected (NO-GO)** because they fought `15.27%` of genuine lounging poses, while loose `66/51/87 deg` cones caught `0%` of `<= 52 deg` squishes. Thus, 3-DOF ROM is **not** a precision calibrator for SlimeVR; its only valid role is as an ultra-wide runaway drift guardrail (`> 60-90 deg`).

#### B. 3-DOF Joint-Center Linear Acceleration Heading (Kok 2014; Teufl 2018/2019; Weygers 2020) `[PUBLISHED LITERATURE]`
- Equating 3D global joint-center accelerations across any 3-DOF hip or torso joint:
  ```text
  R_i * (a_i^{loc} + w_i x (w_i x r_{ij}) + w_i_dot x r_{ij})
  = R_j * (a_j^{loc} + w_j x (w_j x r_{ji}) + w_j_dot x r_{ji})
  ```
  constrains relative heading `R_i <-> R_j` whenever horizontal dynamic acceleration or lever-arm acceleration is nonzero and `r_{ij}, r_{ji}` are known (`< 2.40 deg` 6-min walk in Teufl 2018; `< 3 deg` squats/jumps in Teufl 2019; `< 1.0 deg` gait FE / `< 3-4 deg` dynamic in Weygers 2020).
- **SHARK Connection `[SHARK VERIFIED]`:** SHARK **already exploits this exact physics** via its `3.0 Hz SVF4` `9x9` circular factor graph across `E0..E8` (`HIP<->WAIST<->CHEST`, `HIP<->THIGH`, `THIGH<->SHIN`, `HMD p_neck <-> CHEST`, plus `[0.25, 0.90] Hz` CoM anchor). Its fundamental physical limitation is also already verified in SHARK: during sitting/lying, horizontal acceleration drops to `0.02-0.07 m/s^2` (`0%` 8-edge closure), vanishing completely at rest.

#### C. Bilateral Hip Joint Center (`o_R - o_L`) Pelvis Mediolateral Axis (McGrath & Stirling 2020/2022; Pacher 2020) `[PUBLISHED LITERATURE]` + `[FIRST-PRINCIPLES GEOMETRY]`
- **Published Method:** Parameterizing left and right hip joint center vectors `o_L`, `o_R` in the local pelvis IMU frame (via Seel's acceleration norm or GTSAM vector factor graph) defines the pelvis anatomical mediolateral axis directly from `o_R - o_L`, combined with upright gravity for the full pelvis frame without magnetometers or walking.
- **Verified Identifiability Trap (McGrath & Stirling 2020, 2022 *Sensors*):** Uniquely identifying `o_L` and `o_R` requires **multi-axis 3D hip rotation** (flexion + abduction/circumduction). During **pure straight-line walking**, the hip degenerates toward a **1-DOF sagittal hinge**, leaving the mediolateral component of `o_L, o_R` **provably non-identifiable** (every point along the sagittal hinge line shares identical acceleration!).
- **SlimeVR-Specific Geometric Analysis `[FIRST-PRINCIPLES GEOMETRY]`:**
  - *Advantage:* Because SlimeVR assigns explicit Left/Right thigh roles, `o_R - o_L` is a **signed** left-to-right vector (zero `180 deg` front/back ambiguity!).
  - *Three Hard Limits:* (1) Recovers pelvis S2S mounting `R_{S_pelvis, B_pelvis}`, **NOT** absolute world yaw `delta_pelvis`; (2) Fails during pure straight walking; (3) Under Seel's scalar norm constraint `||a_pelvis - Gamma_pelvis(o_L)|| = ||a_th - Gamma_th(o_th)||`, if the pelvis remains stationary (`w_pelvis = 0`), then `Gamma_pelvis(o_L) = 0` and **`o_L` disappears identically from the equation!** Observing pelvis-frame `o_L, o_R` therefore requires EITHER non-zero pelvis angular motion (`w_pelvis != 0`) OR known pelvis-to-thigh relative orientation (vector constraint).

#### D. Honest Assessment of Fundamental Observability Walls on 3-DOF Waist / Spine / Chest `[PUBLISHED LITERATURE]` + `[FIRST-PRINCIPLES GEOMETRY]`

Why can knee and elbow constraints recover heading and mounting effortlessly while torso/waist/chest remain fundamentally harder? It follows directly from the **DOF Constraint Hierarchy**:
- **1-DOF Hinge (Knee):** `2` scalar rotational equality constraints per instant (`j1^{E1} = R_z(delta) j2^{E2}` + `||w1 x j1|| = ||w2 x j2||`) -> overdetermines `delta` and identifies `j1, j2`.
- **2-DOF Universal (Elbow, Wrist, Ankle):** `1` scalar rotational equality constraint per instant (`j1^{E1} . R_z(delta) j2^{E2} = sin(beta_0)`) -> determines `delta` across `2+` non-singular poses.
- **3-DOF Ball-and-Socket / Multi-Vertebrae Spine (Hip, Shoulder, Pelvis <-> Waist <-> Chest):** **`0` instantaneous rotational equality constraints!** Any `R_rel in SO(3)` is kinematically legal instantaneously; worse, the human spine is a flexible multi-vertebrae chain with shifting instantaneous center of rotation and high clothing/strap compliance (Vitali & Perkins 2020, 112-study survey).

#### Table 3A: Magnetometer-Free Observability Matrix for Torso / Pelvis / Chest in VR

| User Motion / Regime | Pelvis/Chest S2S Mounting Yaw (`R_{S,B}`) | Relative Yaw (`delta_{chest,pelvis}`) | World Yaw (`delta_W`) with 6-DOF HMD + Controllers |
|---|---|---|---|
| **Sitting still / standing quietly** | **UNOBSERVABLE.** Gravity fixes only pitch+roll (2 DOF). | **UNOBSERVABLE.** `a = g`; ROM interior gives zero gradient. | **UNOBSERVABLE** kinematically (only wide neck ROM `~+-75 deg` to HMD or soft anterior hand prior). |
| **Turning in place (`w || g`)** | **UNOBSERVABLE.** Vertical `w` defines no horizontal anatomical direction. | **UNOBSERVABLE.** Both segments rotate about `z`; invariant to `R_z(delta)`. | **UNOBSERVABLE** from IMU kinematics (HMD rate matches body rate, confirming rate only, not constant offset). |
| **Pure axial torso twist (pelvis fixed)** | **UNOBSERVABLE.** `w_chest || g` gives no sagittal/mediolateral cue. | **DEADBAND ONLY.** Bounded only at ROM limits (`~+-40-45 deg`, Lehmann 2020). | **DEADBAND ONLY** via neck ROM (`~+-75 deg` to HMD). |
| **Planar sagittal forward bow / squat / sit-to-stand** | **OBSERVABLE!** Horizontal `w` defines mediolateral axis; gravity forward tilt resolves `+-180 deg` sign (Vitali 2020; Di Raimondo 2022; SHARK Zone 1A). | **ASSUMPTION-DEPENDENT.** Only if pelvis and chest bow in the same sagittal plane (user could twist then bow -> SHARK enforces `<= 12 deg` azimuth co-alignment). | **STRONGLY OBSERVABLE via HMD!** Forward bow translates HMD horizontally along torso forward direction (`delta_p_HMD` aligns with chest tilt). |
| **Straight-line walking / running** | **PARTIALLY OBSERVABLE** via forward accel + pitch sway (Nazarahari 2019), but noisy; **HJC `o_R - o_L` is UNOBSERVABLE** (McGrath & Stirling 2020/2022). | **OBSERVABLE** via joint-center accel (Teufl 2018; Weygers 2020; SHARK `SVF4`) when horizontal accel is strong. | **STRONGLY OBSERVABLE via HMD** when walking forward (SHARK Zone 1B + `SVF4`), **fails if strafing/backpedaling** (`33-72 deg` HMD-velocity error in `LESSONS_LEARNED.md:29`). |
| **Multi-axis hip motion + pelvis angular motion** | **OBSERVABLE for pelvis** via signed `o_R - o_L` (McGrath & Stirling 2020), requires `w_pelvis != 0` or coupled orientation. | **OBSERVABLE across hip** via joint-center accel (Kok 2014; Weygers 2020). | **NOT observed** by HJC alone (fixes S2S mounting, not world yaw). |
| **Active VR reaching in front of chest** | **UNOBSERVABLE** kinematically. | **UNOBSERVABLE** kinematically. | **STATISTICAL / SOFT PRIOR ONLY** (hands mostly anterior; optional 2-arm controller back-projection, or learned dynamic calibrators like TIC 2025 / HMD-Poser 2024). |

**Bottom-Line Torso Verdict:** In VR without magnetometers, the strongest real physical anchors for torso/chest/pelvis are **HMD-coupled multimodal kinematics** (SHARK's existing Zone 1A full-torso forward bows, Zone 1B SVF4-coupled walks, `HMD p_neck <-> CHEST` `SVF4` + CoM anchor) - NOT pure IMU-internal rotational constraints. When the user sits still, lies down, or turns in place without bending or walking, **no magnetometer-free kinematic algorithm can observe torso yaw or mounting yaw**, and explicit low-observability HOLD (plus PCB gyro-bias tracking like `SeatedLyingDriftEstimator` `blk5` for slow drift) is mathematically mandatory.

---

### 3.4 Strap Positions / Lever Arms (`u_hat` / `o_1, o_2`) `[PUBLISHED LITERATURE]` + `[SHARK VERIFIED]`

- **Published Equations & Spatial Accuracies `[PUBLISHED LITERATURE]`:**
  - Scalar norm law (Seel 2012, 2014): `||a1 - Gamma_{g1}(o1)||_2 = ||a2 - Gamma_{g2}(o2)||_2` where `Gamma_g(o) = g x (g x o) + g_dot x o`.
  - Vector equality (Salehi et al. 2015; Weygers et al. 2020): `(a1 + w1 x (w1 x r1) + alpha1 x r1) - R_12 * (a2 + w2 x (w2 x r2) + alpha2 x r2) = 0`.
  - Verified spatial accuracy floor across literature:
    - **Olsson & Halvorsen (2017 *FUSION*):** **`~3.1 mm`** ideal simulation, **`~5-15 mm`** controlled trajectories, degrading to **`~20-30 mm`** under vigorous human STA.
    - **Salehi et al. (2015):** **`~15-30 mm`** (`1.5-3.0 cm`) on wearable hip/knee IMUs.
    - **Crabolu et al. (2017 *BioMed. Eng. OnLine*):** **`2.1 +- 1.0 cm`** (`21 +- 10 mm`) vs MRI gold standard at the shoulder.
    - **Bonnet et al. (2015 *IEEE Sensors J.*; 2017 *IEEE TNSRE*):** **`15.08 mm` RMSE** with STA-compensated lever-arm modeling vs **`31.32 mm`** under a rigid constant-vector assumption.
  - **Physical Observability Limits:** Signal scales with `||w||^2 ||o||` and `||w_dot|| ||o||` (vanishing at slow speed; numerical `w_dot` amplifies gyro noise). Spherical joints require 3D rotational excitation; **1-DOF hinge joints (knee) carry an inherent 1D null-space along the hinge axis `(j1, j2)`** because every point along the hinge line moves with identical acceleration.
- **Direct Comparison with SHARK's `OnlineTrackerPositionEstimator` & Stage 3B Verdict `[SHARK VERIFIED]`:**
  - SHARK's `OnlineTrackerPositionEstimator` uses causal `3.0 Hz SVF4` + `1 Hz` 6x6 Cholesky with Cauchy-4 physics weighting, quiet-window BCLS noise debiasing, torso spectral eigen-gating (`minEig >= 16, eig1 >= 22, eig3 >= 80`), anatomical cold priors (zero lateral shin `ucx = 0`, radial shin clamp `0.11 m`, specifically stabilizing the knee hinge-axis null space!), and **frozen-when-GREEN (`C00`)** with a yaw-aligned 2-bout `> 9 cm` slip monitor.
  - In Stage 3B (`44` Track B candidates tested across the corpus), **frozen-when-GREEN `C00` beat all `43` continuous post-GREEN `u_hat` adaptation variants** (`score 19.347 vs 20.605`): continuous adaptation hit the exact `15-30 mm` human STA wobble SNR floor documented by Olsson (2017) and Bonnet (2017), plus unresolvable `(u_p, dtheta_e)` yaw-engagement co-rotation (`6..22 deg` -> `13.70 cm` on `072652`; `30 deg` -> `230708 max 7.73 -> 10.38 cm`, `105837 max 8.03 -> 9.94 cm`), regressing `kpi4_e_strap_p95_cm` (`7.555 -> 9.006 cm`) and `kpi7_poke_strap_pull_max_cm` (`2.055 -> 2.299 cm`). Literature and SHARK corpus evidence agree completely: lock `u_hat` once spectrally GREEN and only re-learn on verified macroscopic strap slip (`> 9 cm`).

---

## 4. SHARK Cross-Check Matrix: Already Used vs Tried & Rejected vs Genuinely New

| Method / Literature Concept | SHARK Status | Exact SHARK Evidence / Literature Basis | Engineering Takeaway |
|---|---|---|---|
| **3-DOF Joint-Center Accel Heading (`a_{J,i} = a_{J,j}`)** (Kok 2014; Teufl 2018; Weygers 2020) | **ALREADY USED** | `AutoHeadingRecovery.kt` `3.0 Hz SVF4` `9x9` circular factor graph (`E0..E8` + `HMD p_neck` + `[0.25, 0.90] Hz` CoM) + Shot-4 `eFwd [0.10..0.26]` shin gate (`86f57c0e3`). | Core backbone of SHARK; keep intact and protect from standing lateral sway (`eFwd`). |
| **Online Lever-Arm (`u_hat` / `o_1, o_2`) + Frozen-When-GREEN** (Seel 2014; Salehi 2015; Olsson 2017; Bonnet 2017) | **ALREADY USED** (Continuous post-GREEN **REJECTED**) | `OnlineTrackerPositionEstimator.kt` (`SVF4` + BCLS + Cauchy-4 + `C00` freeze + `> 9 cm` slip monitor). Stage 3B rejected all `43` continuous variants (`score 19.347 vs 20.605`, `15-30 mm` STA floor). | Keep `C00` frozen-when-GREEN; do not re-open continuous post-GREEN `u_hat` ESKF. |
| **VQF 6D Inclination Decoupling & Rest Gyro Bias** (Seel & Ruppin 2017; Laidig & Seel 2023) | **ALREADY USED** | Tracker firmware runs `409.6 Hz` VQF rest-bias ON / motion-bias OFF (`~2.2 deg/hr`); coupled `SeatedLyingDriftEstimator` (`blk5` `3D_PCB_RLS_2comp`) tracks slow seated/lying PCB drift. | Keep strictly upstream/uncoupled; do not feed IK back into tracker VQF. |
| **Torso Forward-Bend & Walk-Coupled Mounting** (Vitali 2020; Di Raimondo 2022; Nazarahari 2019) | **ALREADY USED** | `OnlineMountingEstimator` Zone 1A (full-torso `HIP >= 28`, `WAIST/CHEST >= 25`, `<= 12 deg` azimuth co-alignment) & Zone 1B (settled `SVF4` common-sign walk). | Solved `075537` lean-aliasing and `< 3.5 deg` drift-leak traps; keep strict gates. |
| **Bent-Elbow `70-130 deg` Hand-XYZ Upper-Arm Mounting** | **ALREADY USED (Batch)** | `ContinuousMountingCalibrator.kt` (`solveUpperArmFromHandXyz`, `> 5 cm` jump gate); `< 60 deg` collinearity (`56..89 deg`) and `45-60 deg` pronation (`25-35 deg`) rejected (`103616`). | Proven batch method; informs online VR controller arm gating. |
| **Slow-Walk `0.30 m/s` Leg Mounting (`mount_offset_proto`)** | **TRIED & REJECTED** | **`55` corpus regressions** (`45/55` proven from `0.30 m/s` walk via `change1_gate`); wrong-sign `065729 R_TH +2.92` vs GT `-1.5 deg`. | Never lower Zones 2/3 straight-walk speed to `0.30 m/s`. |
| **Single-Bone Gravity Roll (`Signal B2`)** | **TRIED & REJECTED** | **`22.20 deg` RMSE** on `065729` (`L_TH -31.55`, `R_TH +21.96 deg`) from hip abduction/turnout. | Dead end for leg mounting. |
| **Ungated Knee Hinge / Track C Squat & Knee-Raise Heading** | **TRIED & REJECTED** | Sit/kneel/lie/kicks bias `4-37 deg`; Track C squats `n=0` gyro (`C5_sq` `-33.88/+54.43 deg` duck-foot, `+157/-140/-177 deg` kicks); knee raises `9.43` RMSE vs `SVF4` `4.31 deg`. | Proves knee-hinge constraints MUST be upright + `phi[20,50]` + low-twist gated. |
| **Shoe-Style ZUPT & Active-Wear Grounded-Shin ZARU** (Foxlin 2005; Skog 2010; Laidig 2021) | **TRIED & REJECTED** (on shins / carpet socks) | HMD ZUPT pulled `3.96 deg` (`25.6%` harm, `2-6 cm` sock glide); `023041` shin ZARU worsened `R_SH` `-114..-144%` (`8-50x` buried under knee shuffles) and flipped sign (`+3.7 -> -3.1`). | Only viable on rigid foot IMUs with strict foot-flat detection, never shins/socks. |
| **Tight Live 3-DOF Swing-Twist ROM Cones (`45/35/60`)** | **TRIED & REJECTED** | Fought `15.27%` genuine lounging; loose `66/51/87` caught `0%` of `<= 52 deg` squishes (`LESSONS_LEARNED.md`). | Only wide-margin (`> 60-90 deg`) runaway ceiling (Lehmann 2020) makes sense. |
| **HMD Velocity Heading, Unfiltered Controller Body Heading, Monolithic Stage 3B `5x5` ESKF, Neural Pose Regressors** | **TRIED & REJECTED** | HMD vel `33-72 deg` strafe/backpedal err; controller set-down `+79 deg`; Stage 3B ESKF regressed `eyaw_causal_p95 41.55 -> 43.80 deg`; neural pose breaks `> 36 deg` lying & lacks fault isolation. | Keep hard-won architectural boundaries intact. |
| **Twist-Gated Upright `20-50 deg` Knee-Hinge (`Signal A`) + Excitation-Conditioned Seel Scalar Mounting** | **GENUINELY NEW (HIGHEST VALUE)** | `065729`: `<= 1.18 deg` (`REF_BONE`), `0.40..1.19 deg` Side R error with Seel despite `+7.6 deg` live `dpsi`, `0.00 s` drift on sit/kneel/lie/quiet-stand; Nowka (2019) Hessian gate prevents `R_TH +20.53` collapse. | **Priority P1** for `alpha/v2` online leg mounting (replaces `0.00 s` casual-play starvation safely). |
| **Olsson (2019/2020) Fast+Slow Accel-Weighted Hinge & `SEQAD` Curvature Uncertainty** | **GENUINELY NEW (HIGH VALUE)** | `w_a = 1 / sqrt(1 + (||a1|| - ||a2||)^2)` + active sample selection + Hessian uncertainty (`~2 deg` in `~5 s`, Olsson 2020 *Sensors*). | Directly provides the principled observability/uncertainty gate needed by Seel & online mounting. |
| **Laidig (2017) / Lehmann (2020) 1-DOF Knee-Hinge Relative Heading (`delta`)** | **GENUINELY NEW (HIGH VALUE, CONDITIONAL)** | `25.8 -> 2.6 deg` RMSE (Laidig 2017); recovers `R_TH <-> R_SH` `dpsi` (`+7.6 deg` in `065729`) without walking accel when `j1, j2` calibrated & non-vertical (`j` not `|| e_z`). | **Priority P2** after P1 leg mounting locks `j1, j2`; strict `phi[20,50]` + twist + horizontal-axis gates mandatory. |
| **2-DOF Elbow Constraint (Laidig 2019/2022) + VR 6-DOF Controller Arm Unlock** | **GENUINELY NEW (HIGH VALUE FOR ARMS)** | `2.1 deg` FE / `3.7 deg` PS in `~10 s` (Laidig 2022); VR controllers add world-frame forearm-length closure (UA-only, soft) or shoulder-free 2-DOF wrist -> 2-DOF elbow chain (UA+FA). | **Priority P3** to bring upper/lower arms into online heading & mounting recovery. |
| **Bilateral HJC (`o_R - o_L`) Pelvis Mounting (McGrath & Stirling 2020/2022)** | **GENUINELY NEW (NICHE / ONBOARDING)** | Signed pelvis mediolateral axis without magnetometers/walking under 3D hip excitation + `w_pelvis != 0`; fails in straight-line walking. | **Priority P4** for guided multi-axis onboarding, not casual walking. |
| **Wide-Margin Lehmann (2020) ROM Guardrail & Learned Dynamic Calibrators (TIC 2025 / HMD-Poser 2024)** | **GENUINELY NEW (RESEARCH WATCH / GUARDRAIL)** | Lehmann 2020 (`< 4 deg` on phantom when hitting ROM); TIC 2025 (SIGGRAPH Best Paper dynamic `R_{G'G}` + `R_{BS}`); HMD-Poser 2024 (on-device Quest/PICO). | **Priority P5** (wide runaway safety net only; monitor commercial-safe licensing & fault-isolation limits for ML). |

---

## 5. Ranked High-Value Actionable Leads for SHARK (`alpha/v2` and Beyond) `[FIRST-PRINCIPLES GEOMETRY / PROPOSED DESIGN]`

### Lead 1 (Priority P1 - Highest Immediate Leverage): Hybrid Twist-Gated `20-50 deg` Knee-Hinge (`Signal A`) + Excitation-Conditioned Seel Scalar Online Leg Mounting
- **Target:** `OnlineMountingEstimator.kt` Zones 2 & 3 (`L_TH, R_TH, L_SH, R_SH`).
- **Expected Gain:** Solves the `0.00 s` casual small-room leg-mounting starvation exposed on `065729` (recovering `~2-8 s` of clean evidence per leg during ordinary stepping without requiring `0.48 m/s` straight walking) while avoiding all `45/55` off-sagittal regressions caused by `0.30 m/s` slow-walk lowering.
- **Proposed Dual-Stage Mechanism:**
  1. **Primary Causal Estimator (`Signal A`):** Gate strictly on `base_ok` (upright HMD + `0.40 s` streak, `up_torso <= 35 deg`, `hd_weight >= 0.95`, `not_floor`, `b_sh_in_th.z > 0`), mid-flexion **`phi in [20, 50] deg`** (excluding `< 20 deg` screw-home and `> 50 deg` quad bulge), **`wn >= 1.0 rad/s`**, pointwise `tw_max <= 0.20`, causal windowed **`win_tw <= 0.20..0.25`** with **`streak >= 3` or `coh >= 0.85`**, and require **`LEG_MIN_EV_S >= 0.55 s`** accumulated evidence before slewing (eliminating the `0-63 s` cold-start single-frame jump).
  2. **Yaw-Drift-Free Refinement (Excitation-Conditioned Seel + Olsson Curvature Gate):** Accumulate a compact active sample ring (a la Olsson 2020, `125-500` diverse frames with optional slow-motion `w_a` weighting) of local `(w_th_loc, w_sh_loc)` over `base_ok && phi in [20, 50] deg` frames (not restricted to ultra-low `tw` alone, since Seel needs non-zero off-hinge `w_perp`!). Solve the 2x2 damped Gauss-Newton Seel problem initialized/weakly regularized at the `Signal A` estimate, and **admit Seel updates ONLY when the 2x2 Gauss-Newton Hessian minimum eigenvalue `lambda_min` exceeds a strict identifiability threshold** (Nowka/Kok/Seel 2019; Olsson `SEQAD`) so pure 1D planar swings can NEVER reproduce the `065729` `R_TH +20.53 deg` collapse.
- **Verification Gate Before Promotion:** Must pass full `28`-capture (`5,992,214`-frame) Spark corpus evaluation with zero non-standing drift (`sit/kneel/lie/quiet-stand == 0.00 deg`), clean `065729` recovery on all 4 leg slots, and zero regressions on `230708`, `105837`, `004611`, `060149`, `031027`, and `003453`.

### Lead 2 (Priority P2 - High Leverage for Leg Heading): Mid-Flexion Singularity-Gated Laidig 1-DOF Knee-Hinge Factor in `AutoHeadingRecovery`
- **Target:** `AutoHeadingRecovery.kt` `9x9` circular factor graph edges `E4` (`L_TH <-> L_SH`) and `E5` (`R_TH <-> R_SH`).
- **Expected Gain:** Directly observes and closes thigh-shin relative yaw drift `dpsi` (such as `065729`'s `+7.57..+8.00 deg` Side R drift during `walk3..walk5`) even during low-acceleration stepping or upright knee bends where `3.0 Hz SVF4` translational acceleration is weak.
- **Strict Prerequisites & Safety Gates:**
  1. **Only enable once leg mounting (`L_TH/L_SH` or `R_TH/R_SH`) is converged/calibrated** (via Lead 1 or batch `ContinuousMountingCalibrator`), otherwise static mounting error `e_m_sh - e_m_th` injects constant heading bias directly into `delta`.
  2. **Horizontal-hinge singularity gate:** Require `min(||j1_I_horiz||, ||j2_I_horiz||) >= 0.70` (rejecting vertical-axis `j || e_z` singularities during side-lying or cross-legged sitting).
  3. **Biomechanical & Track C trap shields:** Restrict strictly to upright (`PAUSED_POSTURE == false`), `phi in [20, 50] deg`, active low-twist hinge motion (`wn >= 1.0 rad/s`, `win_tw <= 0.22`) - never static squats (`C5_sq` duck-foot trap) and never oblique kicks (`med_tw = 0.60`). Weight with Cauchy-IRLS so `SVF4` remains authoritative during brisk walking.

### Lead 3 (Priority P3 - High Leverage for 9T/11T VR Arm Users): 6-DOF Controller-Anchored Arm Heading & Mounting Recovery
- **Target:** Upper-arm (`7..8: L_UA, R_UA`) and optional lower-arm (`L_FA, R_FA`) trackers when 6-DOF VR hand controllers are active.
- **Proposed Two-Tier Design:**
  - **Tier A (Upper-Arm + Forearm IMUs + 6-DOF Controller - Highest Accuracy):** Couple 6-DOF controller -> forearm via 2-DOF wrist / PS angular-rate alignment (`delta_f`), then run Laidig's 2-DOF elbow constraint (`j1^{E1} . R_z(delta_{u,f}) j2^{E2} = sin(beta_0)`, with carrying angle `beta_0` and hanging-arm singularity weight `sin(tilt_1) * sin(tilt_2)`) to self-calibrate `j1, j2` and transfer drift-free world yaw `delta_u = delta_f + delta_{u,f}` with zero dependence on shoulder position `p_S`.
  - **Tier B (Upper-Arm IMU Only + 6-DOF Controller - Soft/Low-Gain):** Use rigid forearm-length closure `d^T R_z(delta_u) v_u = (||d||^2 + L_u^2 - L_f^2)/(2 L_u)` during raised/extended horizontal reaches (`||v_xy||` and `||d_xy||` large) for low-gain world yaw `delta_u`, paired with `70-130 deg` bent-elbow orthogonality/plane (`solveUpperArmFromHandXyz` rules) for humeral axial mounting `j1^{S1}`.
- **Mandatory Safety Gates:** Strict controller-held & tracking-valid check + `| ||p_W - p_E|| - L_f | <= 5 cm` jump gate (blocking the `+79 deg` set-down controller trap in `LESSONS_LEARNED.md:30`), `< 60 deg` collinearity exclusion for axial mounting (`103616`), hanging-arm vertical singularity mute, and low gain on Tier B to absorb `3-8 cm` scapular/chest-yaw error.

### Lead 4 (Priority P4 - Targeted Calibration & Diagnostics): Olsson `SEQAD` Uncertainty Score & Optional Multi-Axis Bilateral HJC (`o_R - o_L`) Pelvis Onboarding
- **Olsson Curvature Uncertainty (`SEQAD`):** Replace heuristic sample-count/time thresholds in online mounting and strap locking with formal local Hessian curvature / condition-number metrics so convergence is declared only when excitation genuinely spans the parameter space.
- **Bilateral HJC (`o_R - o_L`) Pelvis Mounting:** Useful strictly as an optional **guided onboarding movement** (3D hip circles / knee raise + abduction with slight pelvis motion, `w_pelvis != 0`, explicitly NOT straight-line walking per McGrath & Stirling 2020/2022) to recover arbitrary pelvis strap mounting around the waist without bowing or walking.

### Lead 5 (Priority P5 - Safety Guardrail & Long-Horizon Watch): Wide-Margin 3-DOF ROM Runaway Ceiling & Commercial-Safe Dynamic Calibrator Watch
- **Wide-Margin Lehmann (2020) ROM Guardrail:** Keep tight live Swing-Twist cones permanently rejected (`15.27%` lounging interference), but evaluate ultra-wide physiological runaway penalties (`> 65-90 deg` impossible waist/neck/hip twists sustained over multi-second windows) solely to cap catastrophic multi-hour drift runaway.
- **Learned Dynamic Calibrators (TIC 2025 / HMD-Poser 2024):** Track as long-horizon inspirations for sparse-IMU world/mounting priors during low-acceleration seated VR, while enforcing SHARK's non-negotiable rules: MIT/Apache-2.0 clean training weights (CMU-only), zero-GC `-Xmx128M` Android budget, and strict single-tracker fault isolation (never letting one disturbed tracker corrupt the full skeleton).

---

## 6. Verified Literature References

1. **Ahuja, K., Ofek, E., Gonzalez-Franco, M., Holz, C., & Wilson, A. D. (2021).** "CoolMoves: User Motion Accentuation in Virtual Reality." *Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies (IMWUT / UbiComp)*. DOI: `10.1145/3463499`.
2. **Ancillao, A., Aertbelien, E., & De Schutter, J. (2021).** "Effect of the soft tissue artifact on marker measurements and on the calculation of the helical axis of the knee during a gait cycle: A study on the CAMS-Knee data set." *Human Movement Science*, 80, 102866. DOI: `10.1016/j.humov.2021.102866`.
3. **Bonfiglio, A., et al. (2024).** "Effects of IMU sensor-to-segment calibration on clinical 3D elbow joint angles estimation." *Frontiers in Bioengineering and Biotechnology*. DOI: `10.3389/fbioe.2024.1385750`.
4. **Bonnet, V., Joukov, V., Kulic, D., Fraisse, P., Ramdani, N., & Venture, G. (2015, 2017).** Relative lever-arm and STA-compensated inertial joint estimation. *IEEE Sensors Journal* (DOI: `10.1109/JSEN.2015.2503765`) & *IEEE Transactions on Neural Systems and Rehabilitation Engineering* (DOI: `10.1109/TNSRE.2017.2768535`).
5. **Camomilla, V., Bergamini, E., Fantozzi, S., & Vannozzi, G. (2017).** "Human movement analysis using inertial measurement units: current and future challenges." *Sensors*, 17(6), 1338. DOI: `10.3390/s17061338`.
6. **Crabolu, M., Pani, D., Raffo, L., Conti, M., Crivelli, P., & Cereatti, A. (2017).** "In vivo estimation of the shoulder joint center of rotation using magneto-inertial sensors: MRI-based accuracy and repeatability assessment." *BioMedical Engineering OnLine*, 16, 34. DOI: `10.1186/s12938-017-0324-0`.
7. **Cutti, A. G., Giovanardi, A., Rocchi, L., Davalli, A., & Sacchetti, R. (2008).** "Ambulatory measurement of shoulder and elbow kinematics through inertial and magnetic sensors." *Medical & Biological Engineering & Computing*, 46(2), 169-178. DOI: `10.1007/s11517-007-0296-5`.
8. **Cutti, A. G., Ferrari, A., Garofalo, P., Raggi, M., Cappello, A., & Ferrari, A. (2010).** "'Outwalk': a protocol for clinical gait analysis based on inertial and magnetic sensors." *Medical & Biological Engineering & Computing*, 48(1), 17-25. DOI: `10.1007/s11517-009-0545-x`.
9. **Dai, P., Zhang, Y., Liu, T., Fan, Z., Du, T., Su, Z., Zheng, X., & Li, Z. (2024).** "HMD-Poser: On-Device Real-time Human Motion Tracking from Scalable Sparse Observations." *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2024)*. `arXiv:2403.03561` (https://arxiv.org/abs/2403.03561).
10. **Di Raimondo, G., et al. (2022).** "Inertial Sensor-to-Segment Calibration for Accurate 3D Joint Angle Calculation for Use in OpenSim." *Sensors*, 22(9), 3259. DOI: `10.3390/s22093259`.
11. **El-Gohary, M., & McNames, J. (2012).** "Shoulder and Elbow Joint Angle Tracking with Inertial Sensors." *IEEE Transactions on Biomedical Engineering*, 59(9), 2635-2641. DOI: `10.1109/TBME.2012.2208750`.
12. **El-Gohary, M., & McNames, J. (2015).** "Human Joint Angle Estimation with Inertial Sensors and Validation with A Robot Arm." *IEEE Transactions on Biomedical Engineering*, 62(7), 1759-1767. DOI: `10.1109/TBME.2015.2403368`.
13. **Favre, J., Jolles, B. M., Aissaoui, R., & Aminian, K. (2008).** "Ambulatory measurement of 3D knee joint angle." *Journal of Biomechanics*, 41(5), 1029-1035. DOI: `10.1016/j.jbiomech.2007.12.003`.
14. **Favre, J., Aissaoui, R., Jolles, B. M., de Guise, J. A., & Aminian, K. (2009).** "Functional calibration procedure for 3D knee joint angle description using inertial sensors." *Journal of Biomechanics*, 42(14), 2330-2335. DOI: `10.1016/j.jbiomech.2009.06.025`.
15. **Foxlin, E. (2005).** "Pedestrian Tracking with Shoe-Mounted Inertial Sensors." *IEEE Computer Graphics and Applications*, 25(6), 38-46. DOI: `10.1109/MCG.2005.140`.
16. **Hollidt, D., & Holz, C. (2026).** "Vision-Aided IMU Calibrator: Robust On-body IMU Calibration from a Single Video (VAIC)." *SIGGRAPH Asia 2026* (ETH Zurich SIPLAB).
17. **Huang, Y., Kaufmann, M., Aksan, E., Black, M. J., Hilliges, O., & Pons-Moll, G. (2018).** "Deep Inertial Poser (DIP): Learning to Reconstruct Human Pose from Sparse Inertial Measurements in Real Time." *ACM Transactions on Graphics (SIGGRAPH Asia 2018)*. DOI: `10.1145/3272127.3275108`.
18. **Jiang, J., Streli, P., Qiu, H., Fender, A., Laich, L., Snape, P., & Holz, C. (2022).** "AvatarPoser: Articulated Full-Body Pose Tracking from Sparse Motion Sensing." *ECCV 2022*. `arXiv:2207.13784`, DOI: `10.1007/978-3-031-20065-6_26`.
19. **Jiang, Y., Ye, Y., Gopinath, D., Won, J., Winkler, A. W., & Liu, C. K. (2022).** "Transformer Inertial Poser (TIP): Real-time Human Motion Reconstruction from Sparse IMUs with Simultaneous Terrain Generation." *SIGGRAPH Asia 2022*. DOI: `10.1145/3550469.3555428`.
20. **Jiang, J., et al. (2024).** "EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere." `arXiv:2409.03319` (https://arxiv.org/abs/2409.03319).
21. **Kok, M., Hol, J. D., & Schon, T. B. (2014).** "An optimization-based approach to human body motion capture using inertial sensors." *19th IFAC World Congress*, 47(3). DOI: `10.3182/20140824-6-ZA-1003.02252`.
22. **Kok, M., Hol, J. D., & Schon, T. B. (2017).** "Using Inertial Sensors for Position and Orientation Estimation." *Foundations and Trends in Signal Processing*, 11(1-2), 1-153. DOI: `10.1561/2000000094` (`arXiv:1704.06053`).
23. **Laidig, D., Schauer, T., & Seel, T. (2017).** "Exploiting kinematic constraints to compensate magnetic disturbances when calculating joint angles of approximate hinge joints from orientation estimates of inertial sensors." *IEEE International Conference on Rehabilitation Robotics (ICORR)*, pp. 971-976. DOI: `10.1109/ICORR.2017.8009375`.
24. **Laidig, D., Muller, P., & Seel, T. (2017).** "Automatic anatomical calibration for IMU-based elbow angle measurement in disturbed magnetic fields." *Current Directions in Biomedical Engineering*, 3(2), 167-170. DOI: `10.1515/cdbme-2017-0035`.
25. **Laidig, D., Lehmann, D., Begin, M.-A., & Seel, T. (2019).** "Magnetometer-free Realtime Inertial Motion Tracking by Exploitation of Kinematic Constraints in 2-DoF Joints." *41st IEEE EMBC*, pp. 1233-1238. DOI: `10.1109/EMBC.2019.8857535`.
26. **Laidig, D., Jocham, A. J., Guggenberger, B., Adamer, K., Fischer, M., & Seel, T. (2021).** "Calibration-Free Gait Assessment by Foot-Worn Inertial Sensors." *Frontiers in Digital Health*, 3, 736418. DOI: `10.3389/fdgth.2021.736418`.
27. **Laidig, D., Weygers, I., & Seel, T. (2022).** "Self-Calibrating Magnetometer-Free Inertial Motion Tracking of 2-DoF Joints." *Sensors*, 22(24), 9850. DOI: `10.3390/s22249850`, `PMC9785932`. (Toolbox `qmt`: https://github.com/dlaidig/qmt and https://qmt.readthedocs.io/.)
28. **Laidig, D., & Seel, T. (2023).** "VQF: Highly accurate IMU orientation estimation with bias estimation and magnetic disturbance rejection." *Information Fusion*, 91, 187-204 (`arXiv:2203.17024`). DOI: `10.1016/j.inffus.2022.10.014`.
29. **Lebleu, J., et al. (2020).** "Lower Limb Kinematics Using Inertial Sensors during Locomotion: Accuracy and Reproducibility of Joint Angle Calculations with Different Sensor-to-Segment Calibrations." *Sensors*, 20(3), 715. DOI: `10.3390/s20030715`.
30. **Lehmann, D., Laidig, D., & Seel, T. (2020).** "Magnetometer-free motion tracking of one-dimensional joints by exploiting kinematic constraints." *Proceedings on Automation in Medical Engineering (AUTOMED 2020)*, 1(1), Paper 027. DOI: `10.18416/AUTOMED.2020.027`.
31. **Lehmann, D., Laidig, D., Deimel, R., & Seel, T. (2020).** "Magnetometer-free inertial motion tracking of arbitrary joints with range of motion constraints." *IFAC-PapersOnLine (21st IFAC World Congress)*, 53(2), 16016-16022. DOI: `10.1016/j.ifacol.2020.12.401` (`arXiv:2002.00639`).
32. **Luinge, H. J., Veltink, P. H., & Baten, C. T. M. (2007).** "Ambulatory measurement of arm orientation." *Journal of Biomechanics*, 40(1), 78-85. DOI: `10.1016/j.jbiomech.2005.11.011`.
33. **Mariani, B., Rouhani, H., Crevoisier, X., & Aminian, K. (2013).** "Quantitative estimation of foot-flat and stance phase of gait using foot-worn inertial sensors." *Gait & Posture*, 37(2), 229-234. DOI: `10.1016/j.gaitpost.2012.07.012`.
34. **McGrath, T., Fineman, R., & Stirling, L. (2018).** "An Auto-Calibrating Knee Flexion-Extension Axis Estimator Using Principal Component Analysis with Inertial Sensors." *Sensors*, 18(6), 1882. DOI: `10.3390/s18061882`.
35. **McGrath, T., & Stirling, L. (2020).** "Body-Worn IMU Human Skeletal Pose Estimation Using a Factor Graph-Based Optimization Framework." *Sensors*, 20(23), 6887. DOI: `10.3390/s20236887`.
36. **McGrath, T., & Stirling, L. (2022).** "Body-Worn IMU-Based Human Hip and Knee Kinematics Estimation during Treadmill Walking." *Sensors*, 22(7), 2544. DOI: `10.3390/s22072544`.
37. **Miezal, M., Taetz, B., & Bleser, G. (2016).** "On Inertial Body Tracking in the Presence of Model Calibration Errors." *Sensors*, 16(7), 1132. DOI: `10.3390/s16071132`.
38. **Miezal, M., Taetz, B., & Bleser, G. (2017).** "Real-Time Inertial Lower Body Kinematics and Ground Contact Estimation at Anatomical Foot Points for Agile Human Locomotion." *IEEE ICRA*, pp. 3256-3263. DOI: `10.1109/ICRA.2017.7989467`.
39. **Muller, P., Begin, M.-A., Schauer, T., & Seel, T. (2017).** "Alignment-Free, Self-Calibrating Elbow Angles Measurement Using Inertial Sensors." *IEEE Journal of Biomedical and Health Informatics (JBHI)*, 21(2), 312-319. DOI: `10.1109/JBHI.2016.2639537`.
40. **Nazarahari, M., Noamani, A., Ahmadian, N., & Rouhani, H. (2019).** "Sensor-to-body calibration procedure for clinical motion analysis of lower limb using magnetic and inertial measurement units." *Journal of Biomechanics*, 85, 224-229. DOI: `10.1016/j.jbiomech.2019.01.027`.
41. **Nazarahari, M., & Rouhani, H. (2019).** "Semi-Automatic Sensor-to-Body Calibration of Inertial Sensors on Lower Limb Using Gait Recording." *IEEE Sensors Journal*, 19(24), 12465-12474.
42. **Nowka, D., Kok, M., & Seel, T. (2019).** "On Motions That Allow for Identification of Hinge Joint Axes from Kinematic Constraints and 6D IMU Data." *18th European Control Conference (ECC)*, pp. 4325-4331. DOI: `10.23919/ECC.2019.8795846`.
43. **Olsson, F., & Halvorsen, K. (2017).** "Experimental Evaluation of Joint Position Estimation Using Inertial Sensors." *20th International Conference on Information Fusion (FUSION)*. DOI: `10.23919/ICIF.2017.8009669`.
44. **Olsson, F., Seel, T., Lehmann, D., & Halvorsen, K. (2019).** "Joint Axis Estimation for Fast and Slow Movements Using Weighted Gyroscope and Acceleration Constraints." *22nd International Conference on Information Fusion (FUSION)*. DOI: `10.23919/FUSION43075.2019.9011409` (`arXiv:1903.07353`).
45. **Olsson, F., Kok, M., Seel, T., & Halvorsen, K. (2020).** "Robust Plug-and-Play Joint Axis Estimation Using Inertial Sensors." *Sensors*, 20(12), 3534. DOI: `10.3390/s20123534`.
46. **Pacher, L., Chatellier, C., Vauzelle, R., & Fradet, L. (2020).** "Sensor-to-Segment Calibration Methodologies for Lower-Body Kinematic Analysis with Inertial Sensors: A Systematic Review." *Sensors*, 20(11), 3322. DOI: `10.3390/s20113322`.
47. **Pacher, L., Fradet, L., Tarent, Y., Retailleau, M., Colloud, F., Chatellier, C., & Vauzelle, R. (2020).** "Pelvis and hip calibration methods for movement analysis with inertial sensors." *Computer Methods in Biomechanics and Biomedical Engineering*. DOI: `10.1080/10255842.2020.1714227`.
48. **Piazza, S. J., & Cavanagh, P. R. (2000).** "Measurement of the screw-home motion of the knee is sensitive to errors in axis alignment." *Journal of Biomechanics*, 33(9), 1129-1137. DOI: `10.1016/s0021-9290(00)00056-7`.
49. **Ponton, J. L., Yun, H., Aristidou, A., Andujar, C., & Pelechano, N. (2023).** "SparsePoser: Real-time Full-body Motion Reconstruction from Sparse Data." *ACM Transactions on Graphics (SIGGRAPH Asia 2023)*. `arXiv:2311.02191`, DOI: `10.1145/3625264`.
50. **Salehi, S., Bleser, G., Reiss, A., & Stricker, D. (2015).** "Body-IMU Autocalibration for Inertial Hip and Knee Joint Tracking." *EAI Endorsed Transactions on Pervasive Health and Technology*. DOI: `10.4108/eai.28-9-2015.2261522`.
51. **Seel, T., Schauer, T., & Raisch, J. (2012).** "Joint axis and position estimation from inertial measurement data by exploiting kinematic constraints." *IEEE International Conference on Control Applications (CCA)*. DOI: `10.1109/CCA.2012.6402423`.
52. **Seel, T., Raisch, J., & Schauer, T. (2014).** "IMU-Based Joint Angle Measurement for Gait Analysis." *Sensors*, 14(4), 6891-6909. DOI: `10.3390/s140406891`.
53. **Seel, T., & Ruppin, S. (2017).** "Eliminating the Effect of Magnetic Disturbances on the Inclination Estimates of Inertial Sensors." *IFAC-PapersOnLine (20th IFAC World Congress)*, 50(1), 8798-8803. DOI: `10.1016/j.ifacol.2017.08.1534`.
54. **Seel, T., Kok, M., & McGinnis, R. S. (2020).** "Inertial Sensors - Applications and Challenges in a Nutshell." *Sensors*, 20(21), 6221. DOI: `10.3390/s20216221`.
55. **Shen, S., Wang, H., & Roy Choudhury, R. (2016).** "I am a Smartwatch and I can Track my User's Arm (ArmTrak)." *ACM MobiSys 2016*.
56. **Shen, S., Gowda, M., & Roy Choudhury, R. (2018).** "Closing the Gaps in Inertial Motion Tracking (MUSE)." *ACM MobiCom 2018*. DOI: `10.1145/3241539.3241582`.
57. **Skog, I., Handel, P., Nilsson, J.-O., & Rantakokko, J. (2010).** "Zero-Velocity Detection - An Algorithm Evaluation." *IEEE Transactions on Biomedical Engineering*, 57(11), 2657-2666. DOI: `10.1109/TBME.2010.2060723`.
58. **Teufl, W., Miezal, M., Taetz, B., Frohlich, M., & Bleser, G. (2018).** "Validity, Test-Retest Reliability and Long-Term Stability of Magnetometer Free Inertial Sensor Based 3D Joint Kinematics." *Sensors*, 18(7), 1980. DOI: `10.3390/s18071980`.
59. **Teufl, W., Miezal, M., Taetz, B., Frohlich, M., & Bleser, G. (2019).** "Validity of Inertial Sensor Based 3D Joint Kinematics of Static and Dynamic Sport and Physiotherapy Specific Movements." *PLOS ONE*, 14(2), e0213064. DOI: `10.1371/journal.pone.0213064`.
60. **Tolani, D., Goswami, A., & Badler, N. I. (2000).** "Real-Time Inverse Kinematics Techniques for Anthropomorphic Limbs." *Graphical Models*, 62, 353-388. DOI: `10.1006/gmod.2000.0528`.
61. **Vargas-Valencia, L. S., Elias, A., Rocon, E., Bastos-Filho, T., & Frizera, A. (2016).** "An IMU-to-body alignment method applied to human gait analysis." *Sensors*, 16(12), 2090. DOI: `10.3390/s16122090`.
62. **Vitali, R. V., Cain, S. M., McGinnis, R. S., Zaferiou, A. M., Ojeda, L. V., Davidson, S. P., & Perkins, N. C. (2017).** "Method for Estimating Three-Dimensional Knee Rotations Using Two Inertial Measurement Units: Validation with a Coordinate Measurement Machine." *Sensors*, 17(9), 1970. DOI: `10.3390/s17091970`.
63. **Vitali, R. V., & Perkins, N. C. (2020).** "Determining anatomical frames via inertial motion capture: A survey of methods." *Journal of Biomechanics*, 106, 109832. DOI: `10.1016/j.jbiomech.2020.109832`.
64. **Weygers, I., Kok, M., Konings, M., Hallez, H., De Vroey, H., & Claeys, K. (2020).** "Inertial Sensor-Based Lower Limb Joint Kinematics: A Methodological Systematic Review." *Sensors*, 20(3), 673. DOI: `10.3390/s20030673`.
65. **Weygers, I., Kok, M., De Vroey, H., Verbeerst, T., Versteyhe, M., Hallez, H., & Claeys, K. (2020).** "Drift-Free Inertial Sensor-Based Joint Kinematics for Long-Term Arbitrary Movements." *IEEE Sensors Journal*, 20(14), 7969-7979. DOI: `10.1109/JSEN.2020.2982459`.
66. **Weygers, I., Kok, M., Seel, T., Shah, D., Taylan, O., Scheys, L., Hallez, H., & Claeys, K. (2021).** "In-vitro validation of inertial-sensor-to-bone alignment." *Journal of Biomechanics*, 128, 110781. DOI: `10.1016/j.jbiomech.2021.110781`. (Companion dataset: *Scientific Data*, 8, 223, DOI: `10.1038/s41597-021-00995-8`.)
67. **Weygers, I., Lehmann, D., Bachhuber, S., Laidig, D., & Seel, T. (2023).** "Do we still need magnetometers for inertial motion tracking?" *Proceedings on Automation in Medical Engineering*.
68. **Winkler, A., Won, J., & Ye, Y. (2022).** "QuestSim: Human Motion Tracking from Sparse Sensors with Simulated Avatars." *SIGGRAPH Asia 2022*. `arXiv:2209.09391`, DOI: `10.1145/3550469.3555411`.
69. **Yi, X., Zhou, Y., & Xu, F. (2021).** "TransPose: Real-time 3D Human Translation and Pose Estimation with Six Inertial Sensors." *ACM Transactions on Graphics (SIGGRAPH 2021)*. DOI: `10.1145/3450626.3459786`.
70. **Yi, X., Zhou, Y., Habermann, M., Shimada, S., Golyanik, V., Theobalt, C., & Xu, F. (2022).** "Physical Inertial Poser (PIP): Physics-aware Real-time Human Motion Tracking from Sparse Inertial Sensors." *CVPR 2022*. DOI: `10.1109/CVPR52688.2022.01282`.
71. **Yi, X., Zhou, Y., & Xu, F. (2024).** "Physical Non-inertial Poser (PNP): Modeling Non-inertial Forces in Sparse-Inertial Motion Capture." *SIGGRAPH 2024*. DOI: `10.1145/3641519.3657436`.
72. **Zimmermann, T., Taetz, B., & Bleser, G. (2018).** "IMU-to-Segment Assignment and Orientation Alignment for the Lower Body Using Deep Learning." *Sensors*, 18(1), 302. DOI: `10.3390/s18010302`.
73. **Zuo, C., Huang, J., Jiang, X., Yao, Y., Shi, X., Cao, R., Yi, X., Xu, F., Guo, S., & Qin, Y. (2025).** "Transformer IMU Calibrator (TIC): Dynamic On-body IMU Calibration for Inertial Motion Capture." *ACM Transactions on Graphics (SIGGRAPH 2025 Best Paper Award)*. `arXiv:2506.10580`, DOI: `10.1145/3730937`.
74. **Additional Multimodal VR References:** Fusion Poser (`PMC9234850`, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9234850/); Ultra Inertial Poser / UIP (ETH SIPLab, *ACM SIGGRAPH 2024*, https://github.com/eth-siplab/UltraInertialPoser); EMHI / MEPoser (`arXiv:2408.17168`, https://arxiv.org/abs/2408.17168).

---

## 28-Recording Live Server Experiment & HOLD Verdict (2026-11-30)

`[SHARK VERIFIED]` An online Kotlin prototype of Biomech #1 (live knee-hinge leg mounting inside `OnlineMountingEstimator.kt`) was tested against the `SlimeVR-Server` `alpha/v1 @ f0112dd44` baseline and called **HOLD** (reverted from `SlimeVR-Server` so `alpha/v1 @ f0112dd44` remains clean):

- **Unit, Soak, and Single-Clip (`065729`) Checks Passed:** `34/34` `OnlineMountingEstimatorTest` JUnit cases passed, `PerformanceAndLeakSoakTest` ran at `23.85 us/tick`, and single-clip `065729` leg mounting improved from `9.70 -> 3.56 deg` RMSE with `0.000 deg` drift across sitting, kneeling, lying, and oblique kicks.
- **Full `28/28` Spark Live-Server Gate Failed (`HOLD`):** Across the `28`-recording (`10.55 hr`, `5,992,214`-frame) Spark corpus, the live closed-loop run scored **`IMPROVED=27 / UNCHANGED=278 / TRADE-OFF=14 / REGRESSED=65`**, showing real live overshoots, wrong-sign pulls, and upstream torso yaw cascades:
  - `031059`: live shin overshoots to `-17.3 / -19.65 deg` with `10.03 s` recovery lag.
  - `214714`: clean `R_SH` pulled to `-6.15 deg`.
  - `004611`: `L_TH` pulled wrong sign to `-3.3 deg`.
  - `025130`: `R_SH` pulled to `18.98 deg`.
  - `023041`: `R_SH->R_FT` degraded `12.2 -> 32.1 deg` and `d_freeze` degraded `21.1 -> 28.3 deg`.
  - Upstream torso cascade across the corpus: `unexplained_causal_yaw` rose `1257 -> 2122` (`+865`).
- **Scope Boundary & Parking Status:** The underlying cause of the live-vs-offline divergence was **not** further investigated once `HOLD` was called. Biomech #1 is parked as a possible future improvement pending offline Reference v3 and closed-loop decoupling analysis.
