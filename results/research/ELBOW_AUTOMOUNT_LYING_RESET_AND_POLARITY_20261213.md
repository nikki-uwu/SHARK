# Supine Lying Reset, Auto-Mount Elbow Physics, and Repeat-Calibration Polarity Hardening (`v21.1.2-shark-alpha-v1`, 2026-12-13)

- **Date:** `2026-12-13`
- **Landed Releases & Commits:**
  - `SlimeVR-Server` (`alpha/v1`, annotated tag `v21.1.2-shark-alpha-v1` @ `496bcd9ca`): 3 commits (`90d68bc78..496bcd9ca`) atop `v21.1.1-shark-alpha-v1` (`a6f63a489`), `17` files changed (`+2,214 / -90` lines), final `slimevr.jar` `27,101,743` B (`25.85 MiB`), SHA-256 `43378cc44c1bf5acf8e76c71990503549117c713ed0ce7daadfdeabd76a81efe`.
  - `SHARK` (`main` @ `722fc69`): 6 Python/test parity commits (`8e0a925..5fa8a65`, `11` files changed, `+1,976 / -82` lines) plus timeline/documentation/map promotion commit `722fc69` (`7` files changed, `+583 / -3` lines: 4 `etalon/timelines/*.timeline.json` files, `BACKLOG.md`, `progress.md`, `CODE_MAP.md`).
- **Audited Field Captures:**
  - **Set A (Supine Lying):** `rec_2026-12-13_100657` (`36.456 s`, `5,927` frames, `162.56 Hz`, `0` drops, `9T` `ICM-45686` + Quest Pro + L/R 6-DoF controllers, supine lying with bilateral `0..146 deg` elbow curls and `t = 26.1085 s` `TapDetection` yaw reset).
  - **Set B (Continuous Auto-Mount & Humeral STA):** `autocalib_mounting_2026-12-13_051622` (`42.120 s`, `6,847` frames, calm no-spin baseline + `80-103 deg` T-pose), `autocalib_mounting_2026-12-13_073346` (`41.817 s`, `6,773` frames, fast multi-turn spin, `armsSolved = False` on baseline), and `autocalib_mounting_2026-12-13_091304` (`35.348 s`, `5,728` frames, full `360 deg` CCW/CW spins + curls).
  - **Polarity Repeat-Calibration Capture (`user1`):** `user1_2026-12-12_134508` (`91 s` full capture + `0-35 s` and `0-48 s` short repeat-calibration prefixes, `6T` Quest Pro, `HIP` custom `proto=18` tracker carrying exact chip-frame `R_z(180 deg)` acceleration inversion).
- **Pre-Conditions Verified Clean Across Set A & Set B:** `filterType = "none"`, `filterAmount = 0.0`, `yawResetSmoothTime = 0.0`, `0` packet drops, `0` pause frames, `100%` connected L/R controllers (`maxAge <= 4 ms`, `0` bit-identical freezes, `max_step <= 3.11 cm`), and `.meta.json` bone lengths already matched to canonical user proportions (`d_eff = 41.59 cm`).

---

## 1. Executive Summary

Four field recordings from `2026-12-13` plus a repeat-calibration failure mode on `user1` (`134508`) exposed five distinct, physically verifiable bugs alongside two genuine physical observability boundaries. Following the Python-first (`shark_py/`) -> full-corpus gate -> 1-to-1 Kotlin (`SlimeVR-Server`) workflow, all five fixes were verified across Windows and DGX Spark and landed in `v21.1.2-shark-alpha-v1`:

1. **Supine Lying Body Curve (`100657`) - Ruled Out Spine/RF Bugs; Confirmed Physical Limit + Pillow Contour:** `AnalyticalSmoothSpine` (`M2c`) stayed `100.0%` OFF (`gNotLying = 0.000000`, `0.00 deg` diff vs Stock on all 18 bones) and `WAIST` RF stale bursts shifted spine bow by `<= 0.2 cm`. The visible curve was pre-existing torso yaw drift frozen under lying `PAUSED_POSTURE` HOLD (`39.7 deg` raw spread -> `-4.07 cm` live bow, flattened to `+0.48 cm` by the `26.1085 s` yaw reset) stacked on a real `30.2 deg` (`-4.1..-6.1 cm`) pillow-to-mattress sagittal contour.
2. **Fix A (P0) - Supine & UI-Reach `resetYaw()` World-Y Arm Swing (`100657`, `051622`/`073346`/`091304`):** `TrackerResetsHandler.resetYaw()` applied the standing I-pose `yawResetOffsetRad` (`L_UA -28.75 deg`, `R_UA +23.27 deg`) around world vertical `+Y` even when upper arms were horizontal. Lying supine (`armUpY = +0.12..+0.21`), world-Y swung both elbows `23-29 deg` inward into the ribcage; reaching for the UI Stop button jumped `R_UA` `+8.5..+11.8 deg`. Weighting `yawResetOffsetRad` smoothly by `smoothstep(0.50, 0.85, armUpY)` eliminates the inward swing (`100657` `L_UA` post-reset error `-23.74 -> +5.01 deg` Java / `+5.25 deg` Python) at exact `0.000000 deg` standing parity without mutating the stored offset or attenuating `extraYawOffsetRad`.
3. **Fix B (P1) - `ArmCoreset` Spin Saturation & Conditioning-First `armsSolved` Gate (`073346`):** Fast straight-arm spinning flooded the `160`-ball/arm world-frame FPS coreset (`320/320`), pushing `26` well-conditioned bent balls (`sv1 = 25.90 >= 12`, `cond = 5.09 <= 12`) to `8.1% < 10%` and failing `armsSolved` (`R_UA` left `+25.1 deg` off). Replacing unconditional stratification (which caused `001316_mount` seam duplication) with a **saturation-gated** stratified bent-elbow pool plus a capped `reqBent` floor (`min(12, max(8, ceil(0.10 * total)))` for 2 arms) restores `073346` `armsSolved = True` while preserving `5/5` `continuous_mount_arms` and `shallow_rejected = True`.
4. **Fix C (P2) - Travel-Gated Short-Capture (`< 60 s`) Arm Drift (`073346`, `091304`):** The blanket `< 60 s` arm-drift disable zeroed `end_drift[7, 8]` even across `849..1,268 deg` multi-turn spins. Empirical `< 60 s` corpus travel measurements showed calm captures reach `602.7 deg`, rejecting an initial `360 deg` per-arm proposal in favor of a **torso yaw travel gate at `720.0 deg`** (`>= 117 deg` clean margin on both sides) enforced at both `buildStateLayout` and `clampEndDriftRad` under convex Pseudo-Huber (`d = 3.0`) bounds.
5. **Fix D (P3, `D2a` Winner) - Deep-Squat `R4` De-Weighting & Auto-Mount `k_sta = 1.0` Parity:** Direct straight-arm abduction measurements quantified real T-pose droop at `k_sta = 0.73..0.81` (`~66-73 deg` IMU at `90 deg` T-pose, `dy = -5.4..-9.1 cm`), while `UnifiedCalibration` clamped `ARM_KSTA_LB = 0.91` and live `HumanSkeleton`/`BgRef` render at `k_sta = 1.0`. Across an `D0..D3b` design sweep, **`D2a`** (`sqrt(w_squat)` attenuation over `chTilt in [30, 60] deg` + Auto-Mount `k_sta = 1.0` live parity while keeping Proportions `[0.91, 1.04]`) cut `upper_arm` CV by **`-49.1%`** (`2.089% -> 1.063%`) and `cv_prop_mean` from `3.741% -> 3.645%` identically in Python and Java while improving Set B elbow plane/curl alignment.
6. **WP1 - Repeat-Calibration Polarity Survival, Reflection Rebind, `hwGen`, and Master Bypass (`134508`):** Short inconclusive repeat calibrations (`0-35 s` / `0-48 s` after a `91 s` solve) previously marked `HIP` `evaluated = true, op = 0` and erased confirmed `R_z(180 deg)` polarity; manual rebinding lifted confirmed `-O_24` reflection quarantine; same-object `resetAccelPolarity()` left bound monitor slots stale; and calibration handoff could publish live polarity while Master SHARK bypass was OFF. Separating attempted evaluation from **affirmative 3D identity evidence**, applying surviving prior proper ops strictly `1x` in batch, adding `accelPolarityConfirmedQuarantine`, monotonic `accelPolarityHwGen`, `@Volatile UDPDevice.protocolVersion`, `PolarityBindingSnapshot` revalidation, post-swap `syncBindingsFromSkeleton`, and Master SHARK bypass gating closed all four failure paths (`6/6` real `134508` repeat-cal paths verified green).

---

## 2. Supine Lying Forensics (`rec_2026-12-13_100657`) & Fix A (P0)

### 2.1 Ruled-Out Hypotheses for the Mild Supine Body Curve

A 5-mode isolation matrix against `ref_v4_3` (live `.slimebin` `post_pos`, Normal `shark_calT`/`shark_calF`, `Equalize @ 0.0 s`, Ignore-Resets `shark_noreset`, and Stock `shark_enabled = False`) ruled out both initial suspects:

- **`AnalyticalSmoothSpine` (`M2c`) ruled out:** Across all `5,927` frames, pelvis up-Y stayed in `uHpY in [-0.267, -0.085]`, well below the `0.35` smoothstep floor in `AnalyticalSmoothSpine.kt`. Consequently `gNotLying = 0.000000`, `pip_deltas = 0.000000`, and SHARK matched Stock to `0.00 deg` max difference across all 18 skeleton bones.
- **`WAIST` RF dropout ruled out:** Although `WAIST` logged `321` stale frames (`> 50 ms`, `311` of them post-reset, `maxAge = 603.3 ms`), `imu_connected` never dropped and the stale bursts shifted spine curvature by `<= 0.2 cm`.
- **Measured real causes:**
  1. **Pre-existing torso yaw spread held under lying `PAUSED_POSTURE` HOLD:** Raw torso IMUs entered lying with a `39.7 deg` azimuth spread (`CHEST -106.9`, `HIP -84.2`, `WAIST -67.2 deg`), creating an `-8.8..-9.2 cm` lateral bow in Stock/cold replay. Live SHARK held its pre-lying yaw offsets (`CHEST -7.43`, `WAIST +15.56`, `HIP +0.86 deg`), halving the lateral bow to **`-4.07 cm`**; the `t = 26.1085 s` yaw reset immediately flattened it to **`+0.48 cm`**.
  2. **Real pillow-to-mattress sagittal pitch contour:** `HIP -9.1 deg` -> `WAIST +6.0 deg` -> `CHEST +21.1 deg` (`30.2 deg` total sagittal arc, `-4.1..-6.1 cm` vertical curve), identical across Live, Stock, SHARK, and `ref_v4_3`.

### 2.2 Why Lying Curls Stayed at `0.0000 deg` Recovery (4 Deliberate Lockout Layers)

Before `t = 26.1085 s`, raw upper arms started severely drifted (`L_UA +38.6 deg` / `25.8 cm` elbow error; `R_UA +92.7 deg` / `48.4 cm` elbow error clipping across the spine into the left ribcage). Despite continuous `0..146 deg` bilateral curls, live recovery remained strictly `0.0000 deg` because four independent lockout layers enforce the unobservable-supine-chest physical wall:

1. `BackgroundReferenceEstimator` `up_cnt < 25` early idle exit (`solves_skipped_idle = 2`, `solves_completed = 0`).
2. `SFLAG_LIE` hard frame skip inside `BackgroundReferenceSpatialAndArms.kt`.
3. `chestCredible` gate blocking 6-DoF forearm-sphere arm closure whenever world `CHEST` heading is unobserved.
4. `AutoHeadingRecovery` `PAUSED_POSTURE` (`baseOk = false`) HOLD freezing applied yaw.

With zero supine torso translation/acceleration, world chest yaw is strictly unobservable; running world-anchored arm HMM against a drifted supine chest would bake chest yaw error straight into both upper arms.

### 2.3 Fix A (P0): Standing World-Y `yawResetOffsetRad` Applied to Horizontal Arms

- **Root cause (`TrackerResetsHandler.kt` / `shark_py/slimevr/tracker.py`):** At `t = 26.1085 s` (`idx 4245 -> 4246`), raw IMUs were continuous (`<= 0.04 deg`). `resetYaw()` aligned `HIP..R_SH` cleanly to `HMD_YZX = -85.57 deg`, but composed `reference * Ry(yawResetOffsetRad)` onto calibrated upper arms (`L_UA = -28.75 deg`, `R_UA = +23.27 deg`, originally calibrated in standing I-pose to preserve resting humeral yaw).
- **Geometric mechanism:** In standing I-pose (`armUpY ~ +0.96..1.0`), rotating around world `+Y` twists the humerus around its own long axis without displacing the elbow. Lying supine (`armUpY = +0.1216` L / `+0.2144` R), the humerus lies horizontal, so a world-`+Y` rotation **physically sweeps both elbows inward across the mattress into the ribcage** (`el_lat = -12.1 / +12.0 cm`, `4.3-4.4 cm` inside the `+-16.4 cm` shoulder width, compressing `d_eh` to `35.1 / 36.3 cm` vs true `41.6 cm`). The exact same mechanism caused `+8.5..+11.8 deg` `R_UA` jumps when tapping yaw reset while reaching horizontally toward the VR UI Stop button (`051622`/`073346`/`091304`).
- **Why the landed fix works:** Inside `resetYaw()`, extract the pre-yaw mounted rotation once (`rot_pre_yaw = mountRotFix.inv() * (gyroFix * (rawRot * mountingOrientation) * attachmentFix * mountRotFix)`) and compute the world-Y component of local `+Y` with zero allocations:
  ```text
  armUpY = 1.0 - 2.0 * (prx*prx + prz*prz) / lenSq   # guard lenSq > 1e-12 -> 1.0
  u      = clamp((armUpY - 0.50) / 0.35, 0.0, 1.0)
  wUp    = u * u * (3.0 - 2.0 * u)                   # C^1 smoothstep(0.50, 0.85, armUpY)
  yrOff  = yawResetOffsetRad * wUp + extraYawOffsetRad
  ```
  - **Signed `armUpY` vs `abs(armUpY)` (refinement over initial proposal):** Both are identical across `[0, 90 deg]` hanging-to-horizontal arms (`armUpY >= 0`), where standing I-pose (`tilt <= 31.8 deg`, `armUpY >= 0.85`) keeps `wUp = 1.0` (`0.000000 deg` change) and horizontal supine/UI-reach arms (`tilt >= 60 deg`, `armUpY <= 0.50`) drop smoothly to `wUp = 0.0`. Using **signed** `armUpY` instead of `abs(armUpY)` also keeps raised-overhead arms (`130..180 deg`, `armUpY < 0`) at `wUp = 0.0`, preventing an inverted-sign `-stance_dy` axial twist if a user resets with an arm raised overhead.
  - **Strict invariants:** Stored `yawResetOffsetRad` is never mutated (so a later standing reset still restores 100% of `stance_dy`), and `extraYawOffsetRad` (used exclusively by `OnlineMountingEstimator` `Event C` on torso/legs `0..6`) is never attenuated by `wUp`.
- **Measured `100657` Post-Reset Verification (`idx = 4246`, `n = 1,666` frames `t > 26.2 s` vs `ref_v4_3`):**

| Arm Slot | `armUpY` @ `idx=4246` | Stored Offset (Unmutated) | Old `35f21d17` Error | Java Fix A (`496bcd9ca`) | Python Fix A (`722fc69`) | Physical Interpretation |
|---|---:|---:|---:|---:|---:|---|
| **`L_UPPER_ARM`** | `+0.1216` (`wUp = 0.0`) | `-28.75 deg` | `-23.74 deg` | **`+5.01 deg`** | **`+5.25 deg`** | Full `-28.75 deg` inward ribcage swing eliminated |
| **`R_UPPER_ARM`** | `+0.2144` (`wUp = 0.0`) | `+23.27 deg` | `+49.45 deg` | **`+26.18 deg`** | **`+29.43 deg`** | `-23.27 deg` inward swing removed; remainder is real post-chest-tap arm abduction on bed |

### 2.4 Future `alpha/v2+` Opportunity: Lying Relative-to-Chest Arm Recovery & Bed-Contact Guard

While pre-reset motionless supine chest yaw remains unobservable, post-yaw-reset `100657` (`t > 26.11 s`) aligned `CHEST` within `3.1 deg` and `ref_v4_3` solved supine bent-elbow curls cleanly (`R_UA` `3.29 cm` residual, `d_eff = 42.0 +- 2.01 cm`). This motivates a future `alpha/v2+` study (recorded in `BACKLOG.md`, not shipped in `alpha/v1`) for post-reset chest-relative bent-elbow recovery paired with a **per-arm bed-contact guard** combining:
1. **Chest/body roll relative to gravity:** Classifies supine vs left/right side-lying so the down-side body-pinned arm is separated immediately from the free up-side arm.
2. **Learned upper-arm PCB mounting normal vs downward gravity (`-g`):** Rotates each arm tracker's physical strap-face normal into world coordinates; whenever body roll or downward PCB-face alignment indicates mattress/pillow pressure on a tracker, that arm automatically holds while the free up-side arm continues recovering cleanly against the anchored chest.

---

## 3. Auto-Mount Elbow Forensics (`051622`, `073346`, `091304`) & Fixes B, C, D (`D2a`)

### 3.1 Measured Deltoid Soft-Tissue Compression (`k_sta = 0.73..0.81`)

Comparing raw upper-arm IMU elevation `theta_imu` directly against geometric `p_shoulder -> p_hand` elevation `theta_true` on straight abducted arms (`flex <= 35 deg`, `d >= 45 cm`) quantified the `~70 deg` T-pose droop observed in VR:

| Capture & Side | Elevation Regime | `th_true` (deg) | `th_imu(raw0)` / `(new)` | Lag `raw0 - true` | Measured `k_sta` | Chest-Frame 3D Elbow Error (`th_true >= 65 deg`) |
|---|---|---:|---:|---:|---:|---|
| `051622 L_UA` | T-pose (`34.1..34.2 s`) | `81.4` | `63.7` / `68.6` | `-17.7` | **`0.783`** | `dy = -5.4 cm`, `dz = +3.7 cm` (`3D = 6.7 cm`) |
| `051622 R_UA` | T-pose (`34.1..36.1 s`) | `103.0` | `82.6` / `84.2` | `-20.4` | **`0.801`** | `dy = -8.5 cm`, `dz = +6.3 cm` (`3D = 11.0 cm`) |
| `073346 L_UA` | Side Abduct top-25% | `68.7` | `-` / `55.8` | `-13.1` | **`0.812`** | `dy = -6.2 cm`, `dz = +7.7 cm` (`3D = 10.1 cm`) |
| `073346 R_UA` | Side Abduct top-25% | `61.8` | `-` / `44.9` | `-17.3` | **`0.727`** | `dy = -9.1 cm`, `dz = +8.3 cm` (`3D = 13.4 cm`) |
| `091304 L / R` | Side Abduct top-25% | `42.9 / 55.3` | `-` / `34.7 / 41.2` | `-8.5 / -14.1` | **`0.810 / 0.745`** | Interpolated `90 deg` T-pose reads **`~66-73 deg`** |

Biomechanics literature confirms this `~17-24 deg` deficit is the sum of two comparable mechanisms: **scapulohumeral clavicle elevation** (`+5..+8 cm` vertical glenohumeral joint-center rise -> `~10 deg` apparent elbow droop on a rigid-chest skeleton: `de Groot & Brand 2001`, `Klopcar & Lenarcic 2006/2007`, `Ludewig et al. 2009`) plus **proximal deltoid skin lag** (`Cutti et al. 2005/2006`, `Hamming et al. 2012`, `Blache et al. 2017`, `Hoglund et al. 2021`). Because `UnifiedCalibration` clamped `ARM_KSTA_LB = 0.91` (`N(0.955, 0.025^2)`) only as an internal nuisance variable and live `HumanSkeleton`/`BgRef` render at `k_sta = 1.0`, `slouch_dz` absorbed `-2.3..-4.1 deg` (L) / `+3.8..+6.4 deg` (R) static outward tilt and left `+7..+13 deg` (L) / `-9..-12 deg` (R) upright curl yaw bias until ~5 min of live `BgRef` arm HMM pulled it back out to `0.91..1.60 cm` RMS.

### 3.2 Fix B (P1): Saturation-Gated Stratified `ArmCoreset` & Conditioning-First `reqBent`

- **Root cause:** `ArmCoreset` FPS features `z_arm[:, 3..5] = (cp - p_hmd) / 0.45 * inv_s2` are expressed in **world frame**. Fast straight-arm spinning (`073346`, `1,330 deg` travel) swept wide horizontal world circles and saturated all `160` balls/arm (`320` total), driving `26` well-conditioned bent balls (`sv1 = 25.90 >= 12.0`, `cond = 5.09 <= 12.0`) below the `10%` ratio threshold (`8.1% < 10%`), failing `arm_bent_elbow_ok` -> `armsSolved = False` (`R_UA` left `+25.1 deg` off).
- **Discarded alternative - Unconditional two-pool stratification:** Always splitting `cv` at `d_rel = ||cp - (p_hmd - (0, 0.14 * stand_h, 0))|| / stand_h < 0.38` into two disjoint FPS pools created artificial density doubling right along the `d_rel = 0.38` boundary on unsaturated captures and regressed `continuous_mount_arms` on `001316_mount` (`89.9 s`, `5/5 -> 4/5`, `-8.96..-9.90 deg` arm drift failure).
- **Landed solution (2-part):**
  1. **Saturation-gated stratification (`UnifiedCalibrationRolesAndCoresets.kt` / `calib_unified_s012.py`):** Run standard `fps_white_balls(z_arm, cv, h = 0.14, max_balls = 160)` first. **Only** when saturated (`a_idx >= 160`) AND the bent-elbow pool (`d_rel < 0.38`) has `< 32` selected balls while both pools are non-empty, re-run disjoint FPS with `max_balls = 40` on `bent_mask` and `160 - m_b` on `rest_mask`, concatenated and sorted ascending by frame index (preserving strictly monotonic `t_arm` for Stage 4 lag-1/lag-2 autocorrelation). Unsaturated captures remain 100% untouched.
  2. **Conditioning-first capped `reqBent` at both sibling sites:**
     - MAP post-check (`UnifiedCalibrationMapPost.kt` / `calib_unified_map.py` `computeArmBentElbowOk`): `capBent = if (nActiveArms >= 2) 12 else 8`, `reqBent = min(capBent, max(8, ceil(0.10 * totalArmBalls)))`, keeping `sv1 >= 12.0 && cond <= 12.0`.
     - Stage 1C wrist selector (`UnifiedCalibrationInit.kt` / `calib_unified_s012.py` `runWristIrlsGn`): `floorBent = if (nG >= 2) 8 else 6`, `capBent = if (nG >= 2) 12 else 6`, `reqBent = min(capBent, max(floorBent, ceil(0.10 * mObs)))`, keeping `sv1 >= 12.0 && cond <= 12.0`.
     - Preserves exact rejection on straight-arm circles (`bent = 0`), `< 65 deg` shallow elbows (`shallow_rejected = True`), and static captures (`0` false accepts).

### 3.3 Fix C (P2): Torso Yaw Travel Gate (`720.0 deg`) for `< 60 s` Arm End-Drift

- **Root cause:** Prior `< 60 s` arm-drift suppression unconditionally zeroed `end_drift[7, 8]` on short Auto-Mount captures to block calm blowups (`140054`), leaving `849..1,268 deg` fast-spin captures (`073346`, `091304`) unable to compensate genuine spin-induced VQF yaw drift.
- **Discarded alternatives:**
  - *Per-arm cumulative yaw travel (`armCumYawTravelDeg < 360.0`):* Discarded for two measured reasons. First, waving or curling arms while standing still (`140054`) generates large arm-IMU `wy` with near-zero body spin, falsely re-enabling arm drift on calm captures. Second, measuring Stage 0 torso gyro (`w_filt[:, 1]` along `CHEST -> HIP -> WAIST -> HMD`) across all `< 60 s` corpus captures showed calm captures reach **`602.7 deg`** (`051622 = 217.2`, `133451 = 508.0`, `001316_45s = 517.0`, `140054 = 538.9`, `020547_squat = 578.4`, `043013_mount = 602.7 deg`), so both `360 deg` and an intermediate `540 deg` proposal would have false-unlocked calm captures.
- **Landed solution:** Gate short-capture arm-drift disable on `durSec < 60.0 && torsoYawTravelDeg < 720.0` (`SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG = 720.0`, 2 full turns), separating calm captures (`<= 602.7 deg`) from real spin captures (`091304 = 849.4 deg`, `073346 = 1,267.8 deg`) with **`>= 117 deg` margin on both sides**. Enforced identically at both coupled sites (`buildStateLayout` and `clampEndDriftRad(..., torsoYawTravelDeg = 0.0)`) under convex Pseudo-Huber (`d = 3.0`) and `maxPhysicalDriftRad` bounds.

### 3.4 Fix D (P3): `D0..D3b` Deep-Squat `R4` & `k_sta` A/B Matrix - Why `D2a` Won

Deep ski squats (`chTilt = 66-74 deg`) shifted measured elbow-to-hand distance by `-2.3..-3.7 cm` via forward shoulder protraction; upright-only `R4` ablation cut `091304` `arm_rms` `-27%` (`1.13 -> 0.82 cm`), `051622` (`1.40 -> 1.31 cm`), and `073346` (`1.14 -> 1.09 cm`). To eliminate deep-squat protraction pull without starving squat-only captures or regressing `calib-eval`, we evaluated the full `D0..D3b` design matrix across smooth torso-tilt attenuation `w_sq = 1.0 - 0.80 * smoothstep(30, 60, chTiltDeg)` (`1.0` for `chTilt <= 30 deg` tapering `C^1` to `0.20` floor at `>= 60 deg`, folded directly into `armSqrtW` with `0` extra arrays or LM Jacobian discontinuities) and `k_sta` handling:

| Variant | Deep-Squat `R4` Multiplier on `armSqrtW` | `k_sta` Handling (`fixedBoneLengths` Auto-Mount vs Proportions) | Verdict & Technical Reason |
|---|---|---|---|
| **Baseline** | `1.0` (none) | `[0.91, 1.04]` in both | Baseline (`cv_prop_mean = 3.741%`, `upper_arm_cv = 2.089%`; `073346` `armsSolved = False`, deep-squat protraction + `k_sta` mismatch) |
| **`D0`** (Uncond-Strat) | `1.0` (none; Fix A/B/C only) | `[0.91, 1.04]` in both | **DISCARDED:** Slight `cv_prop_mean` drift (`3.748%`), `lower_arm_cv` widened (`3.233 -> 3.587%`), and unconditional stratification broke `001316_mount` (`4/5`, `-8.96 deg`) while leaving deep-squat protraction and Auto-Mount `k_sta` mismatch unsolved |
| **`D1a` / `D1b`** | `sqrt(w_sq)` (`5:1` info) / `w_sq` (`25:1` info) | Keep `[0.91, 1.04]` in both | **DISCARDED:** De-weights deep squats, but leaving `k_sta` free in `[0.91, 1.04]` during Auto-Mount preserves the calibration-vs-live geometry mismatch (`k_sta = 0.934..0.962` vs live `HumanSkeleton`/`BgRef` `k_sta = 1.0`), retaining systematic upright curl yaw bias |
| **`D2a` (Uncond-Strat)** | `sqrt(w_sq)` (`0.447x` res / `0.20x` info at `>= 60 deg`) | Auto-Mount (`fixedBoneLengths = true`): `idxArmKsta = -1` (`k_sta = 1.0` exact live parity); Proportions: `[0.91, 1.04]` intact | **SUPERSEDED BY SAT-STRAT `D2a`:** Improved `cv_prop_mean` (`3.703%`) and `upper_arm_cv` (`1.278%`), proving `D2a` physics won, but unconditional stratification still tripped `001316_mount` (`4/5`, `-9.90 deg`) |
| **`D2a` + Sat-Strat (LANDED WINNER)** | **`sqrt(w_sq)` (`5:1` upright preference, `0.20` squat floor)** | **Auto-Mount `k_sta = 1.0` live parity; Proportions `[0.91, 1.04]` intact** | **WINNER (GO):** `21/21` real (`0/0`), `15/15` synth, `5/5` `continuous_mount_arms` (`001316 PASS`), **`cv_prop_mean = 3.645%`** (`-0.096%`), **`upper_arm_cv = 1.063%`** (`-49.1%`), exact Python/Java parity, and cleaner Set B curl/plane alignment |
| **`D2b`** | `w_sq` (`0.20x` res / `0.04x` info, `25:1` upright preference) | Auto-Mount `k_sta = 1.0`; Proportions `[0.91, 1.04]` | **DISCARDED:** Over-attenuating deep-squat frames by `25:1` weakens conditioning on squat-heavy captures with sparse upright curls, whereas `D2a`'s gentle `5:1` (`sqrt(w_sq)`) already achieves `-49.1%` `upper_arm_cv` and clean Set B gains with a safe `0.20` information floor |
| **`D3a` / `D3b`** | `sqrt(w_sq)` / `w_sq` | Relax `ARM_KSTA_LB` to `0.75..0.80` (`sig = 0.06..0.08`) in Auto-Mount or both | **DISCARDED:** Pulling batch `k_sta` down to `0.75..0.80` while live `HumanSkeleton` and `BgRef` remain at `k_sta = 1.0` widens calibration-vs-live divergence (worsening live upright curl alignment unless live rendering also warps elevation) and risks inflating `upper_arm` length CV through the `90 deg` clavicle-rise collinearity wall (deferred to future `BACKLOG.md` Humeral STA study) |

#### Measured `calib-eval` Progression & Set B Before-vs-After (`Python == Java`)

*(Note: On-disk `calib-eval` JSON artifacts were retained for `Baseline`, `Uncond-Strat D0`, `Uncond-Strat D2a`, and `Final D2a + Sat-Strat`; `D1a`/`D1b`/`D2b`/`D3a`/`D3b` were discarded during prototyping/analysis for the physical reasons tabulated above.)*

| Metric | Baseline (`a6f63a489` / `29171b5`) | Uncond-Strat `D0` | Uncond-Strat `D2a` | Final Landed (`D2a` + Sat-Strat, Py / Java) |
|---|---:|---:|---:|---:|
| Real slices (`FA / FR`) | `21/21` (`0 / 0`) | `21/21` (`0 / 0`) | `21/21` (`0 / 0`) | **`21/21` (`0 / 0`)** / **`21/21` (`0 / 0`)** |
| Synth statures (`1.50..2.00 m`) | `15/15` | `15/15` | `15/15` | **`15/15` (`0.528 cm`)** / **`15/15` (`0.651 cm`)** |
| `continuous_mount_arms` | `5/5` (`001316=4.957`, `231106=4.021`) | `4/5` FAIL (`001316=8.960`, `231106=3.787`) | `4/5` FAIL (`001316=9.899`, `231106=4.388`) | **`5/5` PASS** (`001316=5.837 Py / 6.535 Java <= 7.5`, `231106=4.332 <= 5.0`) |
| `cv_prop_mean` | `3.741%` | `3.748%` | `3.703%` | **`3.645%`** (`-0.096%`, exact Py == Java) |
| `upper_arm` CV | `2.089%` | `1.797%` | `1.278%` | **`1.063%`** (`-49.1%`, exact Py == Java) |
| `lower_arm` CV | `3.233%` | `3.587%` | `3.658%` | `3.299%` (exact Py == Java) |
| `max_arm_jump_cm` | `0.034 cm` | `0.025 cm` | `0.024 cm` | `0.035 cm` Py / `0.04 cm` Java |
| `120851` `chest_err_55s` | `1.225 deg` | `1.225 deg` | `1.225 deg` | **`1.225 deg`** (exact Py == Java) |

| Set B Capture | Before (Baseline) | After (`Fix A/B/C + D2a`, Python / Java) |
|---|---|---|
| **`051622`** (calm, `217 deg` travel) | `armsSolved = True`, `rms = 1.38 cm`, `k_sta = 0.9588`, `L/R dr = +0.00/+0.00`, `plane -1.3/+4.0 deg` | **`armsSolved = True`**, `rms = 1.40 / 1.398 cm`, `k_sta = 1.0000`, **`L/R dr = +0.00/+0.00 deg`** (calm locked), **`plane -1.0/+3.3 deg`** |
| **`073346`** (spin, `1,268 deg` travel) | **`armsSolved = False`** (`28/320` bent), `L/R dr = +0.00/+0.00`, `joint_dpsi +12.0/-11.0`, `plane -9.3/+3.8 deg` | **`armsSolved = True`** (`34/320` bent), `rms = 1.19 / 1.193 cm`, **`L/R dr = -0.86/-0.24 deg`** (`-0.858/-0.237` Java), **`joint_dpsi +8.0/-8.0`**, **`plane -5.5/+0.6 deg`** |
| **`091304`** (spin, `849 deg` travel) | `armsSolved = True`, `rms = 1.01 cm`, `k_sta = 0.9624`, `L/R dr = +0.00/+0.00`, `plane -7.5/+5.4 deg` | **`armsSolved = True`**, **`rms = 0.98 / 0.983 cm`**, `k_sta = 1.0000`, **`L/R dr = +0.20/-0.79 deg`** (`+0.200/-0.788` Java), **`plane -7.0/+4.2 deg`** |

---

## 4. WP1 Calibration Polarity Hardening (`v21.1.2-shark-alpha-v1 @ 496bcd9ca` / `SHARK @ 722fc69`)

### 4.1 Four Structural Failure Modes Closed

All four WP1 defects stemmed from conflating distinct physical states: (a) **attempted evaluation** vs **affirmative identity decision**, (b) **transient unconfirmed Stage-1 quarantine** vs **confirmed `-O_24` reflection quarantine**, (c) **Java/Python object identity** vs **hardware/reset generation**, and (d) **calibration raw solving** vs **live publication under Master SHARK bypass**.

1. **Repeat Short-Calibration `R_z(180 deg)` Erasure (`134508` 91 s -> 35 s / 48 s):**
   - *Problem:* On `user1 134508` `0-35 s` (`r2IBoth = -0.649..-0.047`) and `0-48 s` (`-1.039..-0.085`), Stage 0B lacked enough multi-axis excitation to re-peel `HIP = Rz180`, yet unconditionally executed `if (refEvalCount > 0) evaluated[k] = true` with `o24Idx[k] = 0`. Live handoff then overwrote the already-confirmed `HIP` `Rz180` back to `(op = 0, trusted = true)`, corrupting both batch strap verification (`HIP -> L_TH`) and `43-56 s` of subsequent live tracking.
   - *Landed solution:* Added exact inverse LUT `IkDefaults.IKDEFAULTS_O24_TO_IKMATH_O24` / `ikDefaultsO24ToIkMathO24` (matching `shark_py/shark/ik_math.py`, full 24-element bijection tested) and frozen prior arrays (`priorPolarityO24Idx`, `priorPolarityQuarantined`) on `CaptureInput` (while keeping `aRaw` strictly raw uncorrected world acceleration). Stage 0B always scores `priorOp` (`ePrior`) and separates attempted evaluation from **affirmative identity evidence**:
     - Each reference votes affirmative identity only if not a fault vote AND `r2IBoth > 0.65 && ratio >= 0.80 && ratioImp >= 0.80`, plus `eI < 0.55 * ePrior` when retiring a prior proper op (preventing 1D motion along the prior op's invariant axis from falsely retiring it) and `eI < 0.70 * bestImpE` when retiring a prior reflection quarantine.
     - `decidedIdentity[k]` requires `affIdAgree >= 2 && affIdAgree > totalFaultVotes` (or single-ref `refEvalCount == 1 && affIdAgree == 1 && totalFaultVotes == 0 && maxAffIdR2 >= 0.75`).
     - In `_finalizeUnpeeledSlotsAndSurvivingPriors` (including `< 2`-slot / `m < 10` early exits): affirmatively decided slots set `evaluated[k] = true, o24Idx[k] = 0, quarantined[k] = false` (retiring the prior cleanly); **inconclusive** slots keep `evaluated[k] = false` (never overwriting live tracker state), apply surviving prior proper ops **strictly 1x** in-place to `proc.aFilt[k]` before Stages 1B/1C/3/4 via `applyO24ToSlotStreamInPlace`, and preserve `quarantined[k] = true` for surviving prior reflection quarantine.
   - *Verified result:* Confirmed `HIP Rz180` survives all `6/6` combinations (`{Auto-Mount, Proportions, First-Time Setup} x {35 s, 48 s}` on real `134508`), batch `HIP -> L_TH` strap verification matches the corrected-stream control, `100%` of post-prefix live `preUpdatePose` frames keep `Rz180` (`quarantinedMask = 0`), and clean 3D identity captures retire both prior `Rz180` and prior reflection quarantine cleanly.

2. **Confirmed Reflection Quarantine (`-O_24`) Survival Across Manual Rebind & Post-Swap Sync:**
   - *Problem:* Reassigning a reflection-quarantined physical tracker to another body role reset it to `STAGE_MONITORING / trusted = true` because `Tracker` did not distinguish confirmed reflection quarantine from a transient Stage-1 candidate. Additionally, `IkHeadingManager` did not immediately sync monitor slot bindings when a calibration applied role swaps on inconclusive slots.
   - *Landed solution:* Persisted confirmed reflection quarantine directly on the physical tracker (`Tracker.kt`: `@Volatile var accelPolarityConfirmedQuarantine`; `shark_py/slimevr/tracker.py`: bit 6 `F3_POL_CONFIRMED_QUAR = 1 << 6` in existing `flags3`, zero `TrackerSoA` / `seam_abi.py` churn). On `onSlotTrackerBound` / `accel_polarity_rebind_slot_njit`, confirmed reflection quarantine follows the physical tracker as `(op = 0, cand = 0, STAGE_UNRESOLVABLE, trusted = false)` (never reprobed by 4-op `R_z` Stage 2), while transient unconfirmed Stage-1 candidates (`op == 0 && !trusted && !confirmedQuar`) still reset cleanly to `STAGE_MONITORING / trusted = true`. Added `syncBindingsFromSkeleton` invoked immediately on `rolesSwapped` and propagated `accelPolarityConfirmedQuarantine` onto foot slots.

3. **Hardware-Generation (`hwGen`) Invalidation, `@Volatile protocolVersion`, & Binding Snapshot Validation:**
   - *Problem:* Same-object `Tracker.resetAccelPolarity()` (e.g. UDP IMU-type change without replacing the `Tracker` instance) left `TrackerAccelPolarityMonitor` stuck in `STAGE_CONFIRMED` / `STAGE_UNRESOLVABLE`; `UDPDevice.protocolVersion` lacked `@Volatile` between the UDP receiver and pose threads; and a mid-capture or pre-apply hardware reset could allow a stale solved polarity op to be seeded onto a reset tracker.
   - *Landed solution:* Added monotonic `AtomicLong` `accelPolarityHwGen` (`_pol_hw_gen` in Python) bumped on every `resetAccelPolarity()` (which also clears `accelPolarityConfirmedQuarantine`), annotated `@JvmField @Volatile var protocolVersion = 0` on `UDPDevice`, tracked `boundHwGen` in `TrackerAccelPolarityMonitor` (returning a non-zero `changedMask` to flush `FrontEndSignalBus`/`OTPE`/`K9`/`AHR`/`BgRef`), and introduced `PolarityBindingSnapshot` recorded/revalidated across all 3 calibrators (`ContinuousMountingCalibrator`, `PhysicsProportionsCalibrator`, `FirstTimeSetupCalibrator`) and checked in `IkHeadingManager.seedLiveAccelPolarityFromCalibration` (`snapTr === tr && hwGen match && protoVer match`).
   - *Scope boundary note on separate rotation vs accel packet receipt tracking:* Independent replay auditing of the parallel `alpha/v2` rewrite also flagged that rotation-only packets (UDP Packet 17 / Packet 1 and HID type 4) advance `lastDataTickNs` without delivering linear acceleration, which can mask stale `_acceleration` at the transport boundary. Independent `lastAccelTickNs` receipt tracking is scoped strictly to `alpha/v2` RC2 rather than `alpha/v1 @ 496bcd9ca`, where `alpha/v1` keeps its existing `Tracker.dataTick()` / `heartbeat()` separation untouched.

4. **Master SHARK Bypass (`sharkEnabled = false`) Isolation:**
   - *Problem:* Calibration handoff could publish live `accelPolarityOp` onto trackers while Master SHARK bypass was OFF, and momentarily `TIMED_OUT` or foot trackers could retain stale polarity ops when toggling bypass OFF or running `resetAllLearnedState()`.
   - *Landed solution:* Gated `seedLiveAccelPolarityFromCalibration` / `_seed_calibrated_accel_polarity` on `if (!sharkMasterEnabled || ...) return 0`, and cleared all known trackers (including momentarily `TIMED_OUT` and foot trackers, skipping redundant `hwGen` bumps on already-clean trackers) on bypass OFF and `resetAllLearnedState()`. `Tracker.getAcceleration()` remains free of global static flags (preserving parallel multi-server JUnit safety) and takes the exact vanilla `if (op == 0) acc` fast path when Master SHARK is OFF.

---

## 5. Dual-Repo Verification Scorecard (`v21.1.2-shark-alpha-v1` / `SHARK @ 722fc69`)

All gates ran across Windows (`9950X3D`, Temurin JDK `17.0.21.1+2`) and DGX Spark (`ARM64`, `taskset -c 1-9,11-19`, all 6 `*_NUM_THREADS=1`, `:8002` untouched, `0` `.ref.npz` rebuilds). Post-review P2 cleanup (`496bcd9ca` / `5fa8a65`) removed 3 unused default `stopAndSolve` parameters in `PhysicsProportionsCalibrator` / `calib_proportions.py` and re-verified targeted Gradle/JUnit, `shadowJar`, targeted pytest, Numba cache warmth, and `verify-clean`.

| Verification Gate | Host / Scope | Result | Verified Metrics |
|---|---|---|---|
| **Gradle Spotless & Build** | Windows (`496bcd9ca`) | **PASS** | `:server:spotlessCheck` PASS; `:server:desktop:shadowJar` PASS (`27,101,743` B, SHA-256 `43378cc44c1bf5acf8e76c71990503549117c713ed0ce7daadfdeabd76a81efe`); post-merge targeted suite `24/24` PASS (`CalibrationAndMountingAntiFlipTest` `11/11`, `ElbowMountAndLyingResetTest` `8/8`, `MountingGimbalLockFixTest` `5/5`) |
| **Full Gradle JUnit (`--rerun-tasks`)** | Windows (`da43d2d3b` pre-P2 equiv) | **981/983 PASS (`0` reg)** | `:server:core:test` `966/968` (`59` suites) + `:server:desktop:test` `15/15` (`3` suites). 2 confirmed non-regressions: pre-existing `MountingResetFixesTest` `001619` (`7 != 9`, 0 hand controllers fed) and 8-fork CPU contention flake in `LivePerArmControllerTrackingTest` (confirmed **PASS** standalone `--max-workers=1 --rerun-tasks --no-daemon`) |
| **Tier 2 Standalone 50k Soak** | Windows (`PerformanceAndLeakSoakTest`) | **PASS (`3/3`)** | Steady **`15.784 us/tick`** (`+0.01 MB`, **`0.000000 mm`** stretch); Active-reset **`16.700 us/tick`** (`p95 = 21.900 us`, `p99 = 44.200 us`, `+0.01 MB`, **`0.000000 mm`** stretch); `DisabledShortCircuit = 0.031 us/tick` |
| **Java `-Xmx128M` `--calib-eval --heap-ballast-check`** | Windows | **PASS** | **`21/21`** real (`0` FA / `0` FR), **`cv_prop_mean = 3.645%`**, **`upper_arm_cv = 1.063%`**, **`15/15`** synth (`max = 0.651 cm`), **`5/5`** `continuous_mount_arms` (`001316 = 6.535 <= 7.5`), `120851 = 1.225 deg`, `044516` (`eye = 159.028`, `9/9`, `green = 8`), **`45.00 MB` ballast `retainedDelta = 1.08 < 6.0 MB`** (`ALL_128M_BATCH_STAGES_PASSED`) |
| **Java `120 Hz` CMU SIL** | Windows (`--engine java --full`) | **PASS (`27/27`)** | `5.80 s`, `100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch across all 8 regimes |
| **Spark `41/41` Java Continuous Normal + `Eq0`** | DGX Spark (`13.3671 hr`, `7,635,609` frames, `ref_v4_3`) | **PASS (`0` reg)** | `41/41` `ref_cache` HITs (`0` rebuilds), `199.42 s` Normal / `201.08 s` `Eq0`, `0` NaN, `0` unexplained lockups, max live stretch `0.000533 / 0.000546 mm` (ref `0.000000 mm`); direct Java-vs-Java A/B vs `a6f63a489`: **`373/373 UNCHANGED`** (`max_abs_delta = 0.0`, `36/36` ContinuousCurve UNCHANGED) in Normal and **`0`-byte diff** across `3/3` flagged `Eq0` `SLIMELV2` dumps (`062454` `268.7 MB`, `095834` `86.5 MB`, `141406_-04` `125.6 MB`) |
| **Python Full Pytest + `calib-eval` + CMU SIL** | DGX Spark (`shark_py`) | **PASS (`0` reg)** | Tier 1 parallel `435 PASS, 29 SKIP` (`0` regressions; 2 confirmed non-regressions: pre-existing `001619` `with_hands=False` `7 == 9` and isolated Spark `sessions_users` symlink count `6 == 7`), Tier 2 serial **`19/19 PASS`**, post-P2 targeted WP1/2/3 **`40/40 PASS`** (`65.88 s`), `check_user_proportions.py` primary user `6/6` + `user1 3/3` PASS, `calib-eval` exact match (`21/21`, `3.645%`, `1.063%`, `15/15` `0.528 cm`, `5/5` mount arms), CMU SIL **`27/27 PASS`** (`6.75 s`, `0.000 mm`) |
| **Architecture, Numba Cache & Clean Hygiene** | Windows & Spark (`722fc69`) | **PASS** | `check_architecture.py` `47` files, `0` cycles, `6/6` `@cfunc` seams (`0` leaks), `456/456` fresh `CODE_MAP.md` anchors; `shark_py build --check-only` `8/8 HIT` WARM; `verify-clean` `ascii_bad = 0`, `scratch_bad = 0`, `torch_loaded = False`, `lingering_threads = 0`, `zombies = 0` |
| **Independent Sharded `Model: "pro"` PR Review** | 3 Shards + Fresh Hunk Re-Review | **`APPROVE`** | Shard 1 (Kotlin WP1, 12 files): `1 P2` (`stopAndSolve` dead params -> `496bcd9ca`); Shard 2 (Kotlin WP2/3, 8 files): `0/0/0` `APPROVE`; Shard 3 (Python WP1/2/3, 11 files): `2 P2` (`hpm.skeleton` unwrap + Fix D2a Python tests -> `efb60da`); Fresh Hunk Re-Review caught sibling Python `stopAndSolve` dead params -> `5fa8a65`. Final verdict: **`0 P0 / 0 P1 / 0 P2` (`APPROVE`)** |

---

## 6. Landed File Ledger

- **`SlimeVR-Server` (`a6f63a489..496bcd9ca`, `17` files, `+2,214 / -90`):**
  - Core & Trackers: `IkDefaults.kt`, `Tracker.kt`, `TrackerResetsHandler.kt`, `UDPDevice.kt`.
  - IK & Calibration: `TrackerAccelPolarityMonitor.kt`, `IkHeadingManager.kt`, `UnifiedCalibrationSolver.kt`, `UnifiedCalibrationPreprocess.kt`, `UnifiedCalibrationRolesAndCoresets.kt`, `UnifiedCalibrationInit.kt`, `UnifiedCalibrationMap.kt`, `UnifiedCalibrationMapPost.kt`, `ContinuousMountingCalibrator.kt`, `PhysicsProportionsCalibrator.kt`, `FirstTimeSetupCalibrator.kt`.
  - Permanent Tests: `CalibrationAndMountingAntiFlipTest.kt` (`+687` lines, 5 WP1 suites + `O_24` bijection), `ElbowMountAndLyingResetTest.kt` (`+797` lines, Fixes A/B/C/D2a).
- **`SHARK` (`8e0a925..722fc69`, `11` Python/test files `+1,976 / -82` + `7` timeline/doc/map files `+583 / -3`):**
  - Runtime & Calibration: `shark_py/slimevr/tracker.py`, `shark_py/shark/tracker_accel_polarity.py`, `shark_py/shark/ik_heading_manager.py`, `shark_py/shark/calib_unified_types.py`, `shark_py/shark/calib_unified_s012.py`, `shark_py/shark/calib_unified_map.py`, `shark_py/shark/calib_mounting.py`, `shark_py/shark/calib_proportions.py`, `shark_py/shark/calib_first_time_setup.py`.
  - Permanent Tests: `shark_py/tests/test_calib_flip_regression.py` (`+597` lines), `shark_py/tests/test_elbow_mount_and_lying_reset.py` (`+728` lines).
  - Promoted Timelines & Docs (`722fc69`): `etalon/timelines/rec_2026-12-13_100657.timeline.json`, `etalon/timelines/autocalib_mounting_2026-12-13_{051622,073346,091304}.timeline.json`, `BACKLOG.md`, `progress.md`, `CODE_MAP.md`.
