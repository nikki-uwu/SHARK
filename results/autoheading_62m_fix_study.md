# AutoHeadingRecovery 62-Min `072652` Offline Fix Study (`0cf415590` HEAD -> `v6_clean_final`)

**Verdict: CONDITIONAL GO (Algorithm & 5-Gate Benchmark PASS; 2 Pre-HOLD JUnit Test Assertions Need Phase B Update)**
- `SlimeVR-Server` (`E:/Development/SlimeVR/SlimeVR-Server`, commit `0cf415590`) remains **100% unmodified** (`git status --short` clean).
- Candidate sources & unified patch: [patch_candidate.diff](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/patch_candidate.diff), [AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/variants/v6_clean_final/AutoHeadingRecovery.kt), [OnlineStrapSelfID.kt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/variants/v6_clean_final/OnlineStrapSelfID.kt).

---

## 1. Root Causes & Surgical Candidate Design (`v6_clean_final`)

### Bug #1 - Missing Cervical Neck Pivot + High-Rate Head Turn Contamination in `CHEST -> HEAD` (`dCh`) & Baked `calChYaw`
1. **Cervical neck-base SVF4 tracking** ([OnlineStrapSelfID.kt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/variants/v6_clean_final/OnlineStrapSelfID.kt)):
   - Verified in [SkeletonConfigManager.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/config/SkeletonConfigManager.kt#L183-L185) and [HumanSkeleton.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/skeleton/HumanSkeleton.kt#L1258-L1291): local HMD offsets are `HEAD = (0, 0, +headShift)` and `NECK = (0, -neckLength, 0)`.
   - Added `setHeadNeckOffsets(headShift, neckLength)` (called automatically by `setNominalPriorsFromSkeleton(skeleton)` already invoked in [IkHeadingManager.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/IkHeadingManager.kt#L148)) and shifted the SVF4 HMD position input `pHmdSvf = pHmdLatest + headShiftM * R_hmd[:,2] - neckLengthM * R_hmd[:,1]` whenever `qHmd != null` (falls back cleanly to `pHmdLatest` when `qHmd == null`).
   - Updated `uChPrior[1] = max(0.14, lCh * 0.45)` and solved `gramCh` with `COLD_LAMBDA` (`20.0`) instead of `WARM_LAMBDA` (`150.0`) because `uChHat` is not persisted across warm-start loads.
2. **Fast head-turn filtering (`hmdInstOmegaDegS <= 180 deg/s`)** ([OnlineStrapSelfID.kt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/variants/v6_clean_final/OnlineStrapSelfID.kt), [AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/variants/v6_clean_final/AutoHeadingRecovery.kt)):
   - Tracks smoothed instantaneous HMD angular speed `hmdInstOmegaDegS` (`tau = 40 ms` EMA from `qHmd`), excludes `> 180 deg/s` frames from `gramCh` accumulation, and passes `hmdInstOmegaDegS` into `ringWh` so `computeRawEdgeYaws` filters out `> 180 deg/s` head turns when `nCalm >= 25` upright frames are present.
3. **Unbiased `calChYaw = 0.0` + SVF4 Trust Boost for `k in {0, 2}`** ([AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/variants/v6_clean_final/AutoHeadingRecovery.kt)):
   - `CHEST -> NECK` has no static mounting-vs-bone misalignment (`calChYaw` fixed to `0.0` while retaining `calChInfo`), preventing `-12.27 deg` early drift/artifact from baking into Reset 2.
   - In `fuseSvf4AndTinyOri`, sets `effInfK = infK * 1.45` for `HIP` (`k=0`) and `CHEST` (`k=2`) with `wAcc` scaling to `0.80` over `(effInfK - 180) / 450`, and clamps uncorroborated `TinyOri` overshoots (`agree > 8 && sameSign && |oriObs| > |ka|`) back to `ka[k]`.

### Bug #2 - `PAUSED_POSTURE` Bleeding Applied Yaw Back to `0 deg` + `51.36 m` Post-Crouch `TinyOri` Spike
1. **HOLD on `PAUSED_POSTURE`**:
   - Both non-upright exit (`upFrac < UPRIGHT_FRAC_MIN`) and `isHmdOffHead(...)` now copy `appliedYawDeg -> targetSafeDeg` (`System.arraycopy(appliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)`) instead of `targetSafeDeg.fill(0.0)`, freezing accumulated gyro-drift corrections during crouches/sitting/lying (`max|tgt-app| == 0.00 deg`, zero bleed). User reset, mounting reset, full reset, and `setEnabledState(false)` still clear both `targetSafeDeg` and `appliedYawDeg` to `0.0`.
2. **Decoupled SVF4 vs 5 Hz `TinyOri` post-sit tail crop (`30 s` vs `75 s`)**:
   - Keeps `SUSTAINED_NON_UPRIGHT_MIN_S = 30.0` for `ring25` (`postLen25`) + `POST_SIT_RESCUE`, preserving fast post-sit wake on `031027` (`wakeDt = 8.38 s` in `AlphaFinalPolishTest.testFix1`, `1.60 s` in continuous replay).
   - Tracks `lastNonUpDurS` and gates the 5 Hz `TinyOri` `postLen5` crop on `lastNonUpSnapS >= SUSTAINED_5HZ_SIT_MIN_S` (`75.0 s`), retaining full 120 s `TinyOri` context across ~63 s VR crouches (`072652` `51.36 m` `minOri0`: `-23.3 deg -> -1.5 deg`) while still cropping long sits (`230708 rc=9` ~7 min sit).

---

## 2. Complete 5-Gate Benchmark (`0cf415590` Baseline vs `v6_clean_final`)

Sources: [out_baseline_ALL.txt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/out_baseline_ALL.txt) and [out_v6_clean_final_ALL.txt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/out_v6_clean_final_ALL.txt).

| Gate / Recording | Metric | Baseline (`0cf415590`) | `v6_clean_final` | Status |
|---|---|---:|---:|---|
| **G0: `072652` (62m)** | `R2 calChYaw` / `uChHat` | `-12.27 deg` / `(-0.036,0.191,0.008)` | **`0.00 deg`** / **`(0.008,0.176,0.098)`** | Fixed |
| **G0: `072652`** | `dCh(30..62m)` med / std | `-15.2 deg` (`svfObs=-2.9`) / `8.01` | **`-11.1 deg`** (`svfObs=-11.1`) / **`2.24`** | Fixed |
| **G0: `072652`** | `crouch1(50.25..51.31m)` hold drift | `9.32 deg` (`-6.3 -> 0.0`) | **`1.75 deg`** (`-10.8 -> -11.1`) | Fixed |
| **G0: `072652`** | `crouch2(59.60..60.06m)` hold drift | `13.99 deg` (`15.4 -> 1.4`) | **`0.91 deg`** (`9.8 -> 9.9`) | Fixed |
| **G0: `072652`** | `spike51m(3078..3120s)` `minOri0` | `-23.3 deg` | **`-1.5 deg`** | Fixed |
| **G0: `072652`** | `61m` walk `MAE9` (mean / min / end) | `9.62 / 8.45 / 9.25` | **`5.08 / 4.40 / 5.10`** (`zero=13.34`) | Fixed (-45%) |
| **G0: `072652`** | `62m_END` `sessionEndMAE9` | `12.30 deg` | **`5.21 deg`** | Fixed (-58%) |
| **SYN + `A2`** | Parity / `advUnit` / `advFix` / `adv8_real` | `1e-5 / 0.000 / 0.000 / 0.000` | **`1e-5 / 0.000 / 0.000 / 0.000`** | Pass |
| **G1: `031027` COLD** | Seated `pull` (`max\|tgt-app\|` / leaks) | `24.62 deg` / `36` | **`0.00 deg` / `0`** (HOLD `24.07/28.65`) | Fixed |
| **G1: `031027` COLD** | Mid / Final `wakeDt` & `kneeRaises` | `8.40s / 8.61s`, `1.00 / 1.00` | **`1.40s / 1.60s`**, **`1.00 / 1.00`** | Faster |
| **G1: `031027` COLD/INJ0** | `finalMAE7` vs `zero=20.45` | `2.55 / 2.25 deg` | **`2.35 / 2.50 deg`** | Pass |
| **G2: `230708` (2h)** | `rc=9_slice` `finMAE` / `duck_slice` | `1.90 deg` / `0.00` | **`1.76 deg` / `0.00`** | Improved |
| **G2: `230708`** | `sit pull` / `side` / `tbl infMs` | `0.45 / 0.01 / 0.00` | **`0.00 / 0.00 / 0.00`** | Improved |
| **G2: `230708`** | `rc3Leak` / `kneel up,tgt` (`rc=8 appMAE`) | `10.86 / 0.57,1.00` (`1.97`) | `13.31 / 0.57,0.67` (`2.03`, `brknEdge=0.000`) | Note: stride3 |
| **G3: `032604` (84m)** | `qStand` / `sit pull` / `recLie pull` | `0.00 / 0.23 / 1.75` | **`0.00 / 0.00 / 0.00`** | Fixed |
| **G3: `032604`** | `BUG-A2b` `micro` / `slice_3778_4086` | `0.00 / 3.28,2.34` | `0.16 / 3.28,2.34` (JUnit `A2b=0.00`) | Parity |
| **G4: Short Sessions** | `All-7` Room / Hip MAE & Harm% | `2.64 / 2.66`, **`0.0% (0/63)`** | **`2.63 / 2.65`, `0.0% (0/63)`** | Improved |
| **G4: `Incl-214714`** | Room MAE / `jump(265..272.5s)` `maxTgt` | `2.78` / `0.00` | **`2.76`** / **`0.00`** | Pass |
| **G4: Scramble** | `sham0 / ind10 / ind30 / ind180 / c90` `endTgtH` | `0.00 / 4.44 / 3.78 / 4.03 / 1.19` | **`0.03 / 4.26 / 3.28 / 2.42 / 1.63`** | Pass |

*(Note on `230708` `rc=3`: continuous `stride=3` replay checks every `3.5 s` across reset 3 and showed `10.86` at baseline vs `13.31` in `v6`, while synthetic `brokenEdgeLeak` stays exact `0.000 deg` and `seg rc=3 appMAE = 5.52` is identical to `baseline = 5.52`.)*

---

## 3. Ablation Summary (`BenchMatrix62m ALL`)

| Variant | Key Change | `072652` `dCh std` | `51m ori0` | `072652` `61mEnd / End` | `031027` `COLD` | `testFix1 wakeDt` |
|---|---|---:|---:|---:|---:|---:|
| `baseline` | `0cf415590` HEAD | `8.01` | `-23.3` | `9.25 / 12.30` | `2.55` (bleed!) | `8.38 s` |
| `v1_neck_hold` | Neck pivot + `HOLD` | `2.19` | `-23.3` | `7.70 / 7.65` | `2.06` (`pull=0`) | - |
| `v2_neck_hold_nochcal` | + `calChYaw = 0.0` | `2.19` | `-23.3` | `7.06 / 7.09` | `2.06` | - |
| `v3_wacc80_cap` | + `wAcc=0.80`, `effInf*1.45`, SVF cap | `2.19` | `-23.3` | `5.18 / 5.29` | `2.36` | - |
| `v4_v3_crouch80` | + `SUSTAINED_NON_UPRIGHT = 80s` | `2.19` | `-1.5` | `5.18 / 5.29` | `2.36` | **`18.91 s` (Fail!)** |
| `v5_v4_omega180` | + `hmdInstOmegaDegS <= 180` guard | `2.24` | `-1.5` | `5.10 / 5.21` | `2.35` | `18.91 s` (Fail!) |
| **`v6_clean_final`** | Split `30s` SVF vs `75s` 5Hz crop | **`2.24`** | **`-1.5`** | **`5.10 / 5.21`** | **`2.35`** | **`8.38 s` (Pass!)** |

---

## 4. Official JUnit Verification (10 Classes, 51 Tests)

Runs: [out_junit_baseline.txt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/out_junit_baseline.txt) vs [out_junit_v6_clean_final.txt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/session60m_fix_study/out_junit_v6_clean_final.txt).
- **Result:** `49/51 PASSED` (baseline `51/51`), **0 warnings**, runtime latency `best = 46.55 ms, med = 47.00 ms` (limit `< 65 / 100 ms`), 50k-tick soak `18.783 us/tick`, `0.00 MB` heap growth, `BUG-A2b = 0.00 deg`, `BUG-A6 rc=9 = 1.75 deg`, `AlphaFinalPolishTest.testFix1 wakeDt = 8.38 s (MAE7 = 2.68 deg)`, `HMD-Table = PAUSED_POSTURE (0.00 ms)`.
- **Exact 2 Expected Pre-HOLD Assertion Mismatches (to update in Phase B alongside the code change):**
  1. [Session10HardeningTest.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/test/java/dev/slimevr/unit/Session10HardeningTest.kt#L667) (`testP1_5_KneelingUprightGateRejects230708KneelingWhilePreservingWalking`): expects `kneelMaxTarget == 0.0` at `t=295 s` kneeling immediately after `t=160..225 s` walking (`maxTarget = 20.96 deg` frozen from walking via HOLD while `kneelUpFrac = 0.000, state = "PAUSED_POSTURE"`).
  2. [AlphaFinalPolishTest.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/test/java/dev/slimevr/unit/AlphaFinalPolishTest.kt#L248) (`testFix1_AutoHeadingV5OptBW45OnReal031027FinalStandupKneeRaisesAndZeroSitting`): expects `maxSeatTgt == 0.0` in `endSlice`, which begins with walking (`2740..2761 s`) that slews `appliedYawDeg` to `0.368 deg` before sitting (`2764..2832 s`). HOLD freezes `0.368 deg` with `0.000 deg` seated slew (`assertEquals` against frozen applied yaw / `max|tgt-app| == 0.0` holds).
