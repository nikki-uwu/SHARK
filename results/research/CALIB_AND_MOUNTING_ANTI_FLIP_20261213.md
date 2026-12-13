# Calibration & Mounting Anti-Flip Forensics, Root Causes, Landed Fixes & Regression Suite (`2026-12-13`)

- **Date:** `2026-12-13`
- **Landed Revisions:**
  - `SlimeVR-Server` (`alpha/v1`, tag `v21.1.1-shark-alpha-v1`): **`a6f63a489`** (`23` files changed, `+3,161 / -170` total: `15` production files `+629 / -125` = `+504` net production LOC; `8` test files `+2,532 / -45`).
  - `SHARK` (`main`): **`29171b5`** (`20` files changed, `+1,515 / -106` total: `11` production files `+468 / -76` = `+392` net production LOC; `7` test files, `1` tracked timeline `etalon/timelines/user1_2026-12-12_134508.timeline.json`, and `CODE_MAP.md`).
- **Scope:** Full technical forensics of the `user1` `6T` Quest Pro `134508` calibration failure, systematic cross-codebase audit of all calibration, mounting, polarity, 3D preview, and GUI orientation-flip families across both `SlimeVR-Server` and `shark_py/`, verified scorecards, discarded alternatives, and honest physical limits.

---

## 1. Executive Summary

Live `6T` testing on `user1` (`user1_2026-12-12_134508`, Quest Pro HMD + 3 official SlimeVR 0.4.0 trackers + 3 custom PCBs) exposed a compound failure after First-Time Setup Apply: the custom `HIP` tracker reverted to `180 deg`-inverted live acceleration, all three solved hip-adjacent strap offsets vanished, and the 3D tracker preview drew `HIP` on the front belly and `L_SH`/`R_SH` on the inner ankles.

Independent raw-signal forensics falsified the initial assumption that batch calibration had discarded `HIP` acceleration. Stage 0B inside `UnifiedCalibrationSolver` actually detected and un-flipped `HIP = Rz180`, solved all `6/6` mounts with zero `180 deg` flips, and solved all `5/5` straps cleanly. The real break occurred across downstream export, polarity handoff, and 3D visualization.

Sweeping sibling modules for the same orientation-flip, polarity-handoff, gimbal-lock, and hemisphere bug classes uncovered **nine additional defects** spanning `O_24` lookup-table indexing, live `0..3` op clamping, pre-quarantine/pre-confirmed calibrator ingestion, improper `det = -1` reflection quarantine, `6T` `+-PI` yaw-wrap averaging, `EulerOrder.YZX` gimbal-lock flips on sideways trackers during subsequent `resetFull()`, stale `refStand` fallback resets, `6T` / knee-edge 3D preview gaps, and antipodal quaternion inequality in the GUI. All ten defects were fixed cleanly in `SlimeVR-Server @ a6f63a489` (`v21.1.1-shark-alpha-v1`) and mirrored 1-to-1 in `SHARK @ 29171b5`, verified across Kotlin JUnit, Python pytest, `-Xmx128M` ballast checks, live replay parity, and a 3-shard independent engineering review (`APPROVE`, `0 P0 / 0 P1 / 0 P2`).

---

## 2. `user1` `134508` Raw-Signal Forensics

### 2.1 Capture Integrity & Hardware Geometry
- **Stream & Floor Integrity:** `16,996` frames, `0` dropped frames, Quest Pro playspace floor verified at `0.00 m` offset.
- **Custom `HIP` `R_z(180 deg)` Accelerometer Rotation:** The custom `HIP` tracker (`proto=18`, `trkNum=0`, custom firmware, worn `90 deg` sideways on the back of the pelvis at `93.1 deg` roll tilt) reported chip-local linear acceleration rotated by an exact proper `R_z(180 deg)` relative to its quaternion.
  - Independent `O(3)` Procrustes verification measured `det = +1.0000`, `diag = [-0.996, -0.986, +0.990]`.
  - Compensating `HIP` with `Rz180` raised `HIP <-> CHEST` acceleration `R^2` from `-1.375` (`I`) to **`+0.725`**.
  - Because `HIP` was mounted `90 deg` sideways, chip-local `Rz180` also inverted world vertical acceleration `a_y` (`corr = -0.081` raw -> `+0.374` corrected).
  - All five remaining trackers (`CHEST`, `L_TH`, `R_TH`, `L_SH`, `R_SH`) verified cleanly at `M = I`.
- **Inward `-Z` vs Outward `+Z` PCB Orientation:** Independent raw-pose geometry established that all three official SlimeVR 0.4.0 trackers (`CHEST`, `L_TH`, `R_TH`) had outward-facing `+Z` PCBs (`cos = +0.76..+1.00`), whereas all three custom boards (`HIP` on back of pelvis, `L_SH`/`R_SH` on outer-back ankles) had **inward-facing `-Z` PCBs** (`pcb+Z` pointing straight into the body: `HIP cos = -1.000`, `L_SH cos = -0.550`, `R_SH cos = -0.325`).
- **Verified Physical `R_TH` Strap Slip During Squat #1 (`t = 25..30 s`):** Tracking the yaw-invariant gravity vector in chip coordinates (`g_pcb = R_raw[1,:]`) proved that `R_TH` permanently slipped `10.8..13.6 deg` (`-11.8 deg` pitch, `-3.8 deg` roll) during Squat #1 (`t = 25..30 s`). That genuine physical slip accounts for the `+3.23 cm` upper-leg delta relative to `user1`'s canonical `43.04 cm` thigh length without indicating any solver defect.

### 2.2 Falsification of the Initial Hypothesis
An early hypothesis attributed the post-Apply failure on `134508` to batch calibration discarding `HIP` acceleration and flipping mounting. Direct offline replay of the raw capture falsified that hypothesis:
1. Stage 0B (`detectAndHandleAccelPolarity`) **correctly detected and compensated `HIP = Rz180`**.
2. Batch mounting solved **all `6/6` mounts with zero `180 deg` flips** (verified against squat, forward-bend, and walking knee flexion polarity).
3. Batch strap estimation solved **all `5/5` straps** (`E8 = 0.71`, `E2 = 0.82`, `E3 = 0.79`, `E4 = 0.88`, `E5 = 0.91`).

The user-visible breakage happened strictly *after* the batch solve finished:
1. Export code discarded all three solved `HIP` straps (`E8`, `E2`, `E3`) because it checked `faultDetectedMask` instead of `quarantinedForSolver`.
2. Apply code never handed `accelPolarityO24Idx` to live `Tracker` / `TrackerAccelPolarityMonitor`, and `onMountingReset()` reset live polarity back to `op = 0, trusted = true` - throwing `HIP` right back into `180 deg`-inverted live acceleration.
3. The 3D preview assumed outward `+Z` PCBs and ignored `6T` `E8` and thigh `E4/E5` knee fallback edges, rendering `HIP` on the front belly, `L_SH`/`R_SH` on the inner ankles, and `CHEST` as unlearned.

---

## 3. Complete Defect Matrix & Why Each Landed Fix Works

Auditing the full calibration, mounting, polarity, reset, 3D-preview, and GUI pipelines turned the `134508` investigation into ten concrete fixes landed in parity across `SlimeVR-Server @ a6f63a489` and `SHARK @ 29171b5`:

### 3.1 Polarity Export, Live Handoff, `O_24` Bijection & Raw Ingestion (`BUG-1..4`, `BUG-9`)
1. **Compensated-strap export kill (`BUG-2`):**
   - *Problem:* `UnifiedCalibrationMapPost`, `UnifiedCalibrationSolver`, and `ContinuousMountingCalibrator` checked `faultDetectedMask` (which marks every detected hardware polarity fault, including slots that Stage 0B cleanly compensated) instead of `quarantinedForSolver` (`0` for compensated `HIP`). That dropped all solved straps touching `HIP` (`E8`, `E2`, `E3`), exporting only `2/5` knee straps (`E4`, `E5`).
   - *Fix:* Gate strap export strictly on `quarantinedForSolver`, so compensated proper `O_24` slots export all converged straps while truly quarantined/improper slots remain excluded.
2. **Dropped live polarity handoff, reset wipe & missing change notifications (`BUG-1`):**
   - *Problem:* No apply path read `accelPolarityO24Idx`, and `onMountingReset()` reset `TrackerAccelPolarityMonitor` back to `op = 0, trusted = true`. In addition, apply paths that do not trigger `onMountingReset()` skipped `onAccelPolarityStateChanged(changedMask)`.
   - *Fix:* Seed `Tracker.accelPolarityOp` and `TrackerAccelPolarityMonitor` from every calibration apply path (`ContinuousMountingCalibrator`, `PhysicsProportionsCalibrator`, `FirstTimeSetupCalibrator`) using the exact post-swap slot map (`targetSlot = if (rolesSwappedToCanonical) c else rawSlotForCanonical[c]`), preserve any previously confirmed live op when a slot was not evaluated in Stage 0B (`!evaluatedForSlot[c]`, e.g., low excitation `rmsA < 0.16`), and invoke `onAccelPolarityStateChanged(changedMask)` on every apply path that mutates polarity state.
3. **Critical `O_24` lookup-table index mismatch (`IkMath` vs `IkDefaults`):**
   - *Problem:* Batch calibration indexed `IkMath.OCTAHEDRAL_O24_MATS` (where `3 = Rz180`), whereas live `Tracker.getAcceleration()` indexed `IkDefaults.O24_*` (where `2 = Rz180`). Passing a raw `IkMath` index into `Tracker.accelPolarityOp` would apply `Rz(270)` instead of `Rz(180)`.
   - *Fix:* Proved algebraically that both paths apply left-multiplication `a_world = R_raw * (M * a_sensor)` (exact equality `M_ikdefaults[op] == M_ikmath[o]`, not transpose) and added the verified 24/24 bijection `IkDefaults.ikMathO24ToIkDefaultsO24` / `ikDefaultsO24ToIkMathO24`, guarded by a unit test over all 24 matrices on 3D test vectors:
     - `IKMATH_O24_TO_IKDEFAULTS_O24 = [0, 4, 5, 2, 19, 18, 16, 17, 15, 1, 3, 14, 9, 8, 7, 6, 13, 12, 11, 10, 23, 21, 22, 20]`
     - `IKDEFAULTS_O24_TO_IKMATH_O24 = [0, 9, 3, 10, 1, 2, 15, 14, 13, 12, 19, 18, 17, 16, 11, 8, 6, 7, 5, 4, 23, 21, 22, 20]`
4. **Live `TrackerAccelPolarityMonitor` `0..3` op clamp (`BUG-3`):**
   - *Problem:* `TrackerAccelPolarityMonitor` clamped `accelPolarityOp` to `0..3`, silently wiping any calibrated non-`R_z` proper `O_24` op (`4..23`, such as `Rx180`, `Ry180`, `Rx90`, `Ry90`) back to `0` on bind/step.
   - *Fix:* Keep live uncalibrated online Stage-2 search fast and tight on `4-op R_z` (`0..3`), while allowing calibration-seeded ops across the full `0..23` `O_24` group to persist cleanly across `onMountingReset()`, re-calibration, role swaps, and `LiveSwapMonitor` (which reads `tr.getAcceleration()` and receives corrected acceleration from frame 1 once its ring buffer flushes).
5. **Calibrator `getAcceleration()` blindfold & pre-confirmed composition trap (`BUG-4`):**
   - *Problem:* All three calibrators previously read `tr.getAcceleration()` and zeroed acceleration whenever `!tr.accelPolarityTrusted`. If a tracker was already quarantined live before calibration, Stage 0B received zeros and could never recover it; conversely, if a tracker already had a confirmed `op != 0`, `getAcceleration()` hid the hardware fault so Stage 0B saw `I` (`0`), and Apply then wiped the confirmed op back to `0`.
   - *Fix:* Switched all three calibrators to read `tr.getRawAcceleration()` (`R_raw * a_sensor`, identical to `HighRateRecorder`) whenever `tr.hasAcceleration`, without zeroing `!accelPolarityTrusted`. Stage 0B now always inspects the true lossless hardware signal, solves the absolute hardware `O_24` op from scratch, and matches offline `.slimebin` replay bit-for-bit.
6. **Improper `-O_24` (`det = -1`) axis-reflection quarantine (`BUG-9`):**
   - *Problem:* Stage 0B previously screened only the 24 proper rotations (`det = +1`). Hardware or firmware bugs producing an improper axis reflection (`det = -1`, e.g. `-I`, `diag(1,1,-1)`, `diag(-1,1,1)`, or any of the 24 `-O_24` reflections) could either pass undetected or partially match a wrong proper rotation.
   - *Fix:* Extended Stage 0B's 2D yaw pre-screen and pair-fit evaluation to check the 24 improper reflections (`-M`) strictly for quarantine, keying votes per reflection via `-(o + 1)` and adding an `anchorR2` leaf guard (`anchorR2 >= 0.80 -> minKeepR2 = anchorR2 - 0.15`) so weak spurious votes cannot outvote a strong match. Confirmed reflections emit `"IMPROPER_REFLECTION"`, leave `o24Idx = 0`, set `quarantinedForSolver` / `quarantinedMask`, exclude straps touching the faulty slot, and seed live `accelPolarityTrusted = false`.

### 3.2 Mounting, `6T` Yaw Wrap, Gimbal Lock & Fallback Resets (`BUG-5`, `M1`, `M2`)
7. **`6T` `180 deg` yaw-wrap flip (`BUG-5`):**
   - *Problem:* `UnifiedCalibrationInit.estimateRobustPsiBody0` averaged `0.5 * (yaw0 + yaw1)` directly in raw radians. Whenever a turn before `StandLock` split `HIP` and `CHEST` across the `+-PI` branch cut (e.g., `+178 deg` and `-178 deg`), the arithmetic mean jumped to `0 deg` - flipping `6T` body heading an exact `180 deg`.
   - *Fix:* Anchored relative yaw at `stand.i0` with circular `wrapRad` accumulation (alongside zenith guards `hypot > 1e-6` and `-r[5] > 0`).
8. **`TrackerResetsHandler` `EulerOrder.YZX` gimbal-lock `134-180 deg` flip (`M1`):**
   - *Problem:* `TrackerResetsHandler.getYawQuaternion(rot)` extracted yaw via `rot.toEulerAngles(EulerOrder.YZX).y`, which has gimbal lock at `|sin(z)| = |R[1,0]| -> 1` (local `+X` vertical). `applyContinuousMountingFromStand` (and stock `resetMounting`) baked `gyroFix = fixGyroscope(qStand * mountingOrientation)` into `mountRotFix`. On the apply frame, `gyroFix` cancelled identically (`0.0000 deg`), so sideways-mounted trackers (`~90 deg` roll, like `134508` `HIP`) looked healthy immediately after Auto-Mount. On any subsequent `resetFull()`, however, recomputing `gyroFix` across a `1 deg` standing roll lean (`89.5 -> 90.5 deg`) jumped `toEulerAngles(YZX).y` by `134-180 deg`, flipping `mountRotFix.inv() * gyroFix_new` and twisting the calibrated mounting axis backwards (`90.0 deg` bend error).
   - *Fix:* Added a two-part guard in `TrackerResetsHandler.kt` that keeps `0.000000 deg` exact parity for all ordinary trackers (`|yzxSinZ| <= 0.85`):
     - When `|yzxSinZ(rot)| > 0.95` (`YZX_GIMBAL_FALLBACK_SIN_Z`), `getYawQuaternion` switches to the nonsingular, left-Y-equivariant `YXZ` yaw formula `atan2(R[0,2], R[2,2])` (where local `+Z` is guaranteed horizontal with `|R[1,2]| <= 0.312`).
     - During `resetFull()` on a tracker with an active calibrated right mount (`hasValidRightMount && tposeDownFix == IDENTITY`), whenever `|yzxSinZ(mountingAdjustedRotation)| > 0.85` (`YZX_GIMBAL_PRESERVE_SIN_Z`) or `lastGyroFixUsedFallback` is set and the pre-reset bone is upright (`boneUpY > 0.7`), the handler preserves the upright bone yaw `preservedBoneYaw = getYawQuaternion(qBoneBefore)` and updates `mountRotFix = (gyroFix * preservedBoneYaw).unit()`. This cuts sideways `resetFull()` error from `90.0 deg` down to **`< 0.05 deg`**.
9. **Stale `refStand` fallback on unconfident slots (`M2`):**
   - *Problem:* In `ContinuousMountingCalibrator.applyOutcomeToSkeleton`, unconfident `needReset` slots called `tr.resetsHandler.resetFull(refStand)` using `refStand` from the *start* of calibration against live raw rotation at the *end* of calibration - injecting `90-180 deg` yaw error if the user turned before clicking Stop.
   - *Fix:* Reset unconfident fallback slots against live `headNowRef` (matching the foot/extra-IMU path directly below it).

### 3.3 Inward `-Z` PCB 3D Preview, `6T`/Knee Coverage & GUI Antipodal Quaternions (`BUG-6/7/8`, `M3`)
10. **Inward `-Z` PCB 3D preview flip, `6T` `E8` / thigh `E4/E5` visuals (`BUG-6/7/8`) & GUI `similarQuaternions(q, -q)` (`M3`):**
    - *Problem:* `IkStatusSnapshotBuilder.makeVisual()` projected learned `rawLocalOffset` onto `pcbLocalRot`'s outward `+Z` horizontal normal `n_xz`, falling back to `+rDefault * n_xz` whenever `dot <= 0`. Inward `-Z` custom PCBs (`dot < 0`) therefore jumped `180 deg` to the opposite side of the torso or ankle. Simultaneously, `buildTrackerVisuals()` ignored `EDGE_HIP_CHEST_DIRECT` (`E8`) for `6T` `HIP`/`WAIST`/`CHEST` (leaving `6T` `CHEST` and `6T WAIST+CHEST` permanently unlearned in the preview) and ignored knee edges `E4`/`E5` on thighs when `HIP->THIGH` (`E2`/`E3`) was absent. In the GUI, `gui/src/maths/quaternion.ts` `similarQuaternions(a, b)` checked `(b - a).lengthSq()` without aligning antipodal hemispheres, returning `false` for `similarQuaternions(q, -q)` (including `FRONT = (0,1,0,0)` vs `-FRONT` and `I` vs `-I`).
    - *Fix:* Flip `n_xz` when a learned horizontal offset points clearly opposite `+Z` (`learned && !isShinTibialBow && horizR > 0.012 && dot < -0.15 * horizR`), where `isShinTibialBow` protects standard outward `+Z` outer-ankle trackers whose `rawLocalOffset` shifts slightly medial/posterior under anatomical tibial bow. Added `E8` visual support for `6T HIP+CHEST` and `6T WAIST+CHEST`, added `makeThighEdgeVisual` (`E2`/`E3` with `E4`/`E5` fallback), and fixed `similarQuaternions(a, b)` to align hemispheres (`min(||a - b||^2, ||a + b||^2)`).

---

## 4. All-Direction Flip Coverage Matrix

| Flip Family | Joints / Topologies | Status After `a6f63a489` / `29171b5` | Physical Limit / Operational Note |
|---|---|---|---|
| **Proper `O_24` accel-vs-quat rotation** (all 24 ops: `Rz/Rx/Ry 90/180/270`, permutations) | All 9 body joints + `8T` feet; `6T`/`7T`/`9T` | **HANDLED END-TO-END** (Stage 0B detects & compensates without killing straps, maps via 24/24 `IkMath -> IkDefaults` LUT, seeds live `TrackerAccelPolarityMonitor` `0..23`, survives `onMountingReset()`, re-calib, role swaps, pre-quarantine) | Live online Stage-2 search without calibration stays fast on `4-op R_z`; all 24 `O_24` ops work live once calibrated. |
| **Improper axis reflections** (`det = -1`: `-I`, `diag(1,1,-1)`, `diag(-1,1,1)`, all 24 `-O_24`) | All joints; `6T`/`7T`/`9T` | **QUARANTINED CLEANLY** (`-(o+1)` keying + `anchorR2` leaf guard -> `quarantinedMask` set, straps touching slot dropped, live `trusted = false`) | Requires 3D (rank-3) excitation; under pure 2D planar motion, reflecting the zero-acceleration normal is algebraically unobservable. |
| **Arbitrary 3D mounting** (upside-down, backwards, 90-deg sideways, front/back hip, inner/outer ankle) | All joints; `6T`/`7T`/`9T` | **HANDLED END-TO-END** including sideways `90 deg` `resetFull()` gimbal-lock immunity (`90.0 deg` -> `< 0.05 deg`, `0.000000 deg` diff for `|sin(z)| <= 0.85`) | Post-restart `trySetMountingReset` lacks persisted `attachmentFix` in `vrconfig.yml`; standard `~90 deg` sideways trackers still stay clean via the `YXZ` fallback branch. |
| **`0..360` / `+-180` yaw wrap, zenith pitch & `-q` hemisphere** | All joints; `6T`/`7T`/`9T`; GUI | **HANDLED END-TO-END** (`6T` `estimateRobustPsiBody0` `stand.i0` + `wrapRad`, zenith `hypot > 1e-6` + `-r[5] > 0`, GUI `similarQuaternions(q, -q)` fixed) | None. |
| **Inward `-Z` vs Outward `+Z` PCB 3D preview & partial topology (`6T` `E8`, thigh `E4/E5`)** | All 9 joints; `6T HIP+CHEST`, `6T WAIST+CHEST`, `7T`, `9T` | **HANDLED** (`dot < -0.15 * horizR` with `isShinTibialBow` guard, `6T` `E8` chest/waist/hip, thigh `E4/E5` knee fallback) | **Honest physical limit:** See Section 6.1 (inward `-Z` PCB on *inner* ankle vs outward `+Z` PCB on *outer* ankle with tibial bow). |

---

## 5. Discarded Hypotheses & Rejected Alternatives

1. **Initial claim that Stage 0B discarded `HIP` accel / flipped mounting on `134508` (Falsified):** Direct replay proved Stage 0B solved `HIP = Rz180`, `6/6` mounts, and `5/5` straps cleanly; fixing Stage 0B alone would have left all post-Apply bugs intact.
2. **Keeping `getAcceleration()` in calibrators and composing incremental `O_24` deltas (Rejected):** Fails whenever a slot is already quarantined (`!accelPolarityTrusted` zeros the stream) or already confirmed (Stage 0B sees `I`, then `onMountingReset()` wipes the confirmed op). Switching directly to `getRawAcceleration()` makes Stage 0B stateless, idempotent, and bit-identical to `HighRateRecorder`.
3. **Expanding uncalibrated online `TrackerAccelPolarityMonitor` search from `4-op R_z` to all 24 `O_24` ops (Rejected):** Increases live online false-positive surface and search budget unnecessarily when ordinary firmware faults are `R_z` and any exotic non-`R_z` custom PCB runs calibration once. Preserving calibrated `0..23` ops while keeping live uncalibrated search at `4-op R_z` covers both cleanly.
4. **Attempting to "compensate" improper `det = -1` reflections instead of quarantining (Rejected):** A left-handed reflection (`det = -1`) is not a proper `SO(3)` rotation, breaks right-handed lever-arm kinematics, and is non-unique under 2D planar motion. Strict quarantine is the only physically honest action.
5. **Unconditionally flipping 3D preview `n_xz` on any `dot < 0` across all bones (Rejected):** On shins, anatomical tibial bow shifts a standard outward-`+Z` outer-ankle tracker's `rawLocalOffset` slightly medial and posterior (`OnlineMountingEstimatorTest`), causing a naive `dot < 0` flip to invert healthy outward outer-ankle trackers to the inner ankle. The `isShinTibialBow` guard preserves outward outer-ankle previews cleanly.
6. **Replacing `TrackerResetsHandler`'s `EulerOrder.YZX` yaw extraction globally for all tracker orientations (Rejected):** Changing yaw extraction away from gimbal lock (`|sin(z)| <= 0.85`) would break exact compatibility with stock SlimeVR reset behavior across upright trackers. Confining the `YXZ` fallback to `|sin(z)| > 0.95` and upright bone-yaw preservation to `|sin(z)| > 0.85` yields `0.000000 deg` diff for ordinary mounts while eliminating the `134-180 deg` sideways flip.

---

## 6. Honest Physical Limits

1. **Inward `-Z` DIY PCB on the *Inner* Ankle vs Outward `+Z` PCB on the *Outer* Ankle (3D Preview Ambiguity):** SlimeVR's wire protocol never reports which side of a DIY PCB faces skin. On lower legs, an inward-`-Z` PCB strapped to the *inner* ankle produces the exact same `(pcbNormal, rawLocalOffset)` quadrant geometry as a standard outward-`+Z` PCB strapped to the *outer* ankle under anatomical tibial bow (`isShinTibialBow`). Outward outer/inner ankles and inward outer/front/back ankles all render accurately; resolving inward inner ankles unambiguously would require a firmware or UI PCB-face metadata flag.
2. **Rank-3 Excitation Floor for Improper `-O_24` Reflections:** Detecting a `det = -1` reflection requires genuine 3D linear acceleration across all three axes. Under strictly 2D planar motion, reflecting the zero-acceleration normal leaves residuals identical and is algebraically unobservable.
3. **Post-Restart Sideways `trySetMountingReset`:** Because `vrconfig.yml` persists `mountRotFix` without persisting `attachmentFix`, a sideways tracker restored across server restarts lacks the pre-restart `attachmentFix` context; standard `~90 deg` sideways trackers remain protected by the nonsingular `YXZ` yaw fallback branch (`|sin(z)| > 0.95`).

---

## 7. Landed Files & Full Verification Scorecard

### 7.1 Landed Commit Inventory
- **`SlimeVR-Server` (`v21.1.1-shark-alpha-v1 @ a6f63a489`, `23` files, `0` non-ASCII):**
  - *Production (`15` files, `+629 / -125`, net `+504` LOC):* `IkDefaults.kt`, `UnifiedCalibrationPreprocess.kt`, `UnifiedCalibrationInit.kt`, `UnifiedCalibrationRolesAndCoresets.kt`, `UnifiedCalibrationSolver.kt`, `UnifiedCalibrationMap.kt`, `UnifiedCalibrationMapPost.kt`, `ContinuousMountingCalibrator.kt`, `PhysicsProportionsCalibrator.kt`, `FirstTimeSetupCalibrator.kt`, `TrackerAccelPolarityMonitor.kt`, `IkHeadingManager.kt`, `TrackerResetsHandler.kt`, `IkStatusSnapshotBuilder.kt`, `gui/src/maths/quaternion.ts`.
  - *Tests (`8` files, `+2,532 / -45`):* `6` updated test suites plus new `CalibrationAndMountingAntiFlipTest.kt` (`6` tests incl. `13` parallel synthetic torture cases + real `134508` & `060210-03`) and `MountingGimbalLockFixTest.kt` (`5` tests).
- **`SHARK` (`main @ 29171b5`, `20` files, `0` non-ASCII):**
  - *Production (`11` files, `+468 / -76`, net `+392` LOC):* `shark_py/shark/{__init__,ik_math,ik_capture_buffer,calib_unified_types,calib_unified_s012,calib_unified_map,calib_mounting,calib_proportions,calib_first_time_setup,tracker_accel_polarity,ik_heading_manager}.py`.
  - *Tests, Timeline & Map (`9` files):* `6` updated test suites, new `shark_py/tests/test_calib_flip_regression.py` (`25` tests incl. real `134508` & `060210-03`), `etalon/timelines/user1_2026-12-12_134508.timeline.json`, and `CODE_MAP.md`.

### 7.2 Verification Scorecard (DGX Spark & Static Hygiene Gates)
- **Spotless, Compile & Packaging:** `spotlessCheck` PASS (`0` non-EOL changes), `:server:core:compileKotlin`, `:server:core:compileTestKotlin`, `:server:desktop:compileKotlin`, and `:server:desktop:shadowJar` (`27,085,556 B`, SHA-256 `0f23d6e26d594eb3d8302c8b06a21c5541568a06dd1a59e58109ea92fe64b845`) PASS.
- **Kotlin JUnit:**
  - `CalibrationAndMountingAntiFlipTest`: **`6 / 6` PASS** (real `134508` + `060210-03` executed).
  - `MountingGimbalLockFixTest`: **`5 / 5` PASS**.
  - `OnlineMountingEstimatorTest`: **`6 / 6` PASS** (`isShinTibialBow` verified).
  - Full `:server:core:test` (`58` suites, `955` tests): **`0` logic/physics failures** (`BatchHeapLimit128MTest` `9/9` and `BlindTrackerAutoIdTest` PASS standalone; only 2 untouched ARM64-vs-x86 `CooperativePacer` slice wall-time caps in `BackgroundReferenceEstimatorTest` / `LivePerArmControllerTrackingTest`).
  - `:server:desktop:test`: **`15 / 15` PASS**.
- **GUI TypeScript Check (`gui/src/maths/quaternion.ts`):** `0` TS diagnostics + **`7 / 7`** behavioral tests PASS (`FRONT == -FRONT`, `I == -I`, arbitrary `q == -q`).
- **Tier 2 Standalone `PerformanceAndLeakSoakTest` (quiet Spark CPU):** **`3 / 3` PASS** - steady **`27.457 us/tick`** (`+0.02 MB`), active-reset **`25.097 us/tick`** (`p95 = 29.488 us`, `+0.01 MB`), **`0.000000 mm`** max bone stretch.
- **Java `EtalonReplayRunner --calib-eval --heap-ballast-check`:** Exact baseline match - **`21 / 21`** real slices (`0` FA/FR, `cv_prop_mean = 3.741% == 3.741%`, `max = 11.2%`), **`15 / 15`** synthetic statures (`max = 0.651 cm`), **`5 / 5`** mount arms, **`-Xmx128M` + `45 MB` ballast PASS (`retainedDelta = 1.01 MB < 6.0 MB`)**.
- **3-Clip Live Replay Parity (`023041`, `085001`, `001619`):**
  - Java Normal: **`0` REGRESSIONS** (`IMPROVED=3 / UNCHANGED=377 / TRADE-OFF=1 / REGRESSED=0`; `ContinuousCurveDiff` `1/26/0/0`; `0` NaN/flips; `0.000340 mm` stretch).
  - Python Normal & `Eq0`: **BIT-EXACT `381 / 381` & `379 / 379` UNCHANGED**, `0` regressions.
- **Python Final Suite (`SHARK`):** `shark_py build` PASS, `7` targeted suites **`88 / 88` PASS** (incl. `test_calib_flip_regression.py` `25 / 25` with real `134508` + `060210-03`), `shark_py calib-eval` exact `21/21` + `15/15` + `5/5` match, `verify-clean` PASS (`0` non-ASCII, `0` scratch deps, `torch_loaded=False`, `0` zombies), `test_wave3_unified_calib.py` `68/69` (only pre-existing `001619` `7 vs 9` arms quirk).
- **Architecture & Independent PR Review:** `check_architecture.py` PASS (`0` SCC, `6/6` seams, `0` ABI leaks, max Kotlin bytecode **`5,649 B < 7,000 B`**), `--pr-check` PASS (`0` hot `Ref$*` boxes, `0` non-ASCII, Android API 26 clean, `Bone.kt` & `server/core/build.gradle.kts` untouched), and 3-shard + final hunk re-review **`APPROVE`** (`0 P0 / 0 P1 / 0 P2`).
