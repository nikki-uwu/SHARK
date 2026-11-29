# AutoHeadingRecovery 50-Min Bugfix Candidate Verification (`rec_2026-11-25_031027`)

**Verdict: GO** - Candidate **`v5_optB_w45`** (`+97/-57` LOC, net `+40` LOC, isolated strictly to [AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt)) resolves all 4 `031027` bugs while keeping **0.000 deg** regression across all adversarial/posture gates, **0.0% Harm (0/63)** on `All-7`, **21/21** official JUnit pass, and `SlimeVR-Server` (`alpha/v1` @ `fc208749e`) untouched (`git status --short` clean).

Tested variant & artifacts (scratch in `to_delete/autoheading_50m_fix_study/`):
- Candidate source: [variants/v5_optB_w45/AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/autoheading_50m_fix_study/variants/v5_optB_w45/AutoHeadingRecovery.kt)
- Exact unified diff: [patch_v5_optB_w45.diff](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/autoheading_50m_fix_study/patch_v5_optB_w45.diff)
- Harness & JUnit runner: [BenchMatrix.kt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/autoheading_50m_fix_study/BenchMatrix.kt), [RunOfficialJUnit.kt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/autoheading_50m_fix_study/RunOfficialJUnit.kt)
- Raw logs: [out_baseline_ALL.txt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/autoheading_50m_fix_study/out_baseline_ALL.txt), [out_v5_optB_w45_ALL.txt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/autoheading_50m_fix_study/out_v5_optB_w45_ALL.txt), [out_junit_baseline.txt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/autoheading_50m_fix_study/out_junit_baseline.txt), [out_junit_v5_optB_w45.txt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/autoheading_50m_fix_study/out_junit_v5_optB_w45.txt)

---

## 1. Root Fixes & Key Ablation Findings

1. **Bug #1 (`CAL_WINDOW_MAX_S = 60.0` + `nodeInfo` decoupling):**
   - Replaced unbounded late calibration locking (`t=206.5..266.0 s` in `031027`, which baked `-20.8 / +25.4 / -27.7 deg` early drift into `calEdgeYaw`) with a monotonic `elapsedSinceResetS` clock (paused only when `pausedForCalibration`, cleared on `onUserReset()` / `setEnabledState(false)`, never on `onPlayspaceYawShift()`).
   - Edges unlocked past `60.0 s` freeze to `calEdgeYaw = 0.0`, `calEdgeInfo = 1000.0` (`63.00 s` worker tick on `031027`).
   - Removed `min(infTst, calEdgeInfo)` capping on `nodeInfo` inside `buildPathPropSvf4Result()` while preserving `calEdgeInfo >= MIN_EDGE_INFO` / `calChInfo >= MIN_EDGE_INFO * 0.5` as entry gates. Unblocks `wAcc >= 0.18` and `POST_SIT_BURST` (`>= 360`) on all non-HIP trackers.
   - Ablation reject: in `v1_fix1234a`, resetting `nowRingS` on `onPlayspaceYawShift()` plus overwriting locked `calEdgeYaw` whenever `infE > calEdgeInfo` re-locked `calChYaw` to `-90 deg` after `scramble[c90]` (`90.00 -> 90.00 deg`). Adding `elapsedSinceResetS` + early-refine freeze (`calN25Locked < 650 && inCalWindow`) fixed `scramble[c90]` (`bestTgtR = 0.87 deg`). `CAL_WINDOW_MAX_S = 90.0` (`v4_cal90`) gave identical metrics to `60.0 s`, so `60.0 s` is preferred for tighter drift protection.

2. **Bug #2 (`oriObs` vs shrunk `oriZf` in vetoes & opposition):**
   - Switched `directSvfOppose` (`fuseSvf4AndTinyOri`), `lastSvfVetoClockS` (`runInferenceCycleOnce`), and `EdgeLocalVeto` (`relOri`) from room-shrunk `ori.corZfirmDeg` to unshrunk `ori.corObsDeg`, preventing false vetoes when room consensus collapses while keeping `8/8` sideways-look and `032604` `BUG-A2b` at `0.000 deg`.

3. **Bug #3 (`isUprightPosture` `oneLegStance` vs naive `max(rLthY, rRthY)`):**
   - Ablation reject: naive `max(rLthY, rRthY) >= 0.65 && max(rLshY, rRshY) >= 0.45` matched stretched-left + vertical-right chair sitting in `230708 [6010..6128 s]`, failing `61.3%` sitting upright.
   - Unified `isUprightPosture(...)` across all 3 upright paths (`ingestPreHeadingFromSkeleton`, `ingestDirect5HzAnd25Hz`, `estimateUprightFrom5Hz`):
     - `bothLegs = min(rLthY, rRthY) >= 0.65 && max(rLshY, rRshY) >= 0.45`
     - `oneLegStance = phY >= 0.88 * yStandM && ((rLthY >= 0.80 && rLshY >= 0.65) || (rRthY >= 0.80 && rRshY >= 0.65))`
   - Passes `031027` high knee raises (`minUpFrac 0.89/0.81 -> 1.00/1.00`) while keeping chair sitting (`upFrac=0.058`) and `230708` kneeling (`upFrac=0.058`, JUnit `0.000`) in `PAUSED_POSTURE`.

4. **Bug #4 (`POST_SIT_MIN_25HZ_FRAMES = 150`, `POST_SIT_MIN_5HZ_FRAMES = 30`, `POST_SIT_BURST_WINDOW_S = 45.0`):**
   - Lowered 25 Hz post-sit tail minimum (`300 -> 150`, `6.0 s`) and removed the `upFrac < 0.45` cliff inside `timeSinceUprightS <= 30.0` (avoiding 382 sitting frames at `t=2849 s`).
   - Lowered 5 Hz `TinyOri` post-sit tail crop minimum (`100 -> 30`, `6.0 s`), cutting `031027` wake delay from `15.6-22.6 s` to **`8.40 s` (mid) / `8.61 s` (final)**. Keeps stock `POST_SIT_BURST_WINDOW_S = 45.0` (vs `60.0` in `v3_optB`, identical Gate 1-4 numbers).

---

## 2. Full 4-Gate Before-vs-After Benchmark (`baseline` `fc208749e` vs `v5_optB_w45`)

### Gate 1: `rec_2026-11-25_031027.slimebin` (50-min, 162 Hz `stride=1`)

| Metric | Baseline (COLD) | `v5_optB_w45` (COLD) | Baseline (INJECT0) | `v5_optB_w45` (INJECT0) |
| :--- | :--- | :--- | :--- | :--- |
| `calLock` window | `206.50..266.00 s` | **`63.00 s` (`0.0 deg / 1000`)** | `206.50..266.00 s` | **`63.00 s` (`0.0 deg / 1000`)** |
| `calEdgeInfo` / `chInfo` | `212..322` / `216` (`<360`) | **`1000` / `1000`** | `211..329` / `268` (`<360`) | **`1000` / `1000`** |
| Seated `maxTgt` (`leaks`) | `0.00 deg` (`0`) | **`0.00 deg` (`0`)** | `0.00 deg` (`0`) | **`0.00 deg` (`0`)** |
| Mid stand-up `wakeDt` (`@821.1s`) | `18.90 s` | **`8.40 s`** | `22.40 s` | **`8.40 s`** |
| Mid `endAPP` (`H,W,C,LT,RT,LS,RS`) | `1.0, 0.0, 0.0, 4.7, 0.0, 0.0, 4.9` | **`2.3, -25.1, +19.0, +13.5, +0.6, +3.3, +8.9`** | `0.9, 0.0, 0.0, 5.0, 0.0, 0.0, 5.1` | **`3.4, -24.4, +19.6, +14.2, +1.4, +4.7, +9.4`** |
| Knee raises `minUpFrac` (`b1, b2`) | `0.89, 0.81` | **`1.00, 1.00`** | `0.89, 0.81` | **`1.00, 1.00`** |
| Final `wakeDt` (`@2833.4s`) | `15.60 s` | **`8.61 s`** | `22.60 s` | **`8.61 s`** |
| Final burst cycles & fast IMUs | `1 cyc` (`HIP` only) | **`10 cyc` (`HIP,WA,CH,LT,RT,LS,RS,RU`)** | `1 cyc` (`HIP` only) | **`10 cyc` (all 7 + arms)** |
| Final `tRec50` / `tRec5` | `N/A` / `N/A` | **`26.10 s` / `33.10 s`** | `N/A` / `N/A` | **`26.10 s` / `33.10 s`** |
| Final `endAPP` (true `[29.2,-47.7,-2.0,22.5,8.9,17.5,15.4]`) | `[25.5, 0.0, 0.0, 0.0, 7.7, 3.5, 0.0]` | **`[26.4, -46.4, -2.6, 16.4, 8.5, 12.4, 13.8]`** | `[25.5, 0.0, 0.0, 0.0, 7.7, 1.7, 0.0]` | **`[26.9, -45.7, -1.7, 17.0, 9.0, 13.0, 14.4]`** |
| Final `MAE7` (`zero=20.45`) / `MAE9` | `15.22 deg` / `13.09` | **`2.57 deg` (`min=2.24`) / `4.24`** | `15.46 deg` / `13.28` | **`2.25 deg` (`min=2.23`) / `3.92`** |

Note on `seated maxApp` in `BenchMatrix`: `maxApp = 24.56 deg` (`COLD`) vs `4.91 deg` occurs immediately after entering the post-mid sit (`t=905..2830 s`) because mid stand-up had recovered `WA=-25.1 / CH=+19.0 / LT=+13.5 deg`; `targetSafeDeg` is `0.00 deg` throughout (`leaks=0`).

### Gate 2: `rec_2026-11-23_230708.slimebin` (2-hr Continuous `stride=3` + Official Slices)

| Sub-check | Baseline (`fc208749e`) | `v5_optB_w45` | Notes |
| :--- | :--- | :--- | :--- |
| `rc=0 [0..483s]` `appMAE` (`zero=4.82`) | `4.54 deg` (`maxTgt=2.55`) | **`4.38 deg`** (`maxTgt=5.38`) | Unblocked early `wAcc >= 0.18` helps walking |
| `rc=1..3` (`483..2169s`) `appMAE` | `2.15 / 5.57 / 5.52` | `2.15 / 5.57 / 5.52` | Broken-edge synth leak = `0.000 deg` |
| `rc=4 [2169..3889s]` `appMAE` (`zero=14.47`) | `14.47` (`maxTgt=0.00`) | `14.47` (`maxTgt=7.01` pre-sit, `sit=0.00`) | Active pre-sit walk; resets to `0.00` on sit |
| `rc=5..7` (`3889..5609s`) `maxTgt / maxApp` | `0.00 / 0.00 deg` | `0.00 / 0.00 deg` | Exact zero across all 3 sitting segments |
| `rc=8` (`5609..6171s`) `appMAE` (`zero=3.42`) | `1.90 deg` | `1.94 deg` | Continuous stride-3 stream |
| Official `rc=9` (`BUG-A6`) JUnit (`minMAE`) | `3.42 -> 1.83 deg` | **`3.42 -> 1.89 deg`** (`-44.7%`) | `BenchMatrix` slice: `1.92` vs `1.89`, `wakeDt: 21.5 -> 18.0 s` |
| `sit(2940..5590,5700..6125)` `maxTgt` | `0.00 deg` (`app=0.48`) | **`0.00 deg`** (`app=0.48`) | Exact match |
| `kneel` (JUnit `KneelingGate` / synth pose) | `0.000 / up=0.058 PAUSED` | **`0.000 / up=0.058 PAUSED`** | Continuous `t=245..248.5` transition (`up=0.57` both): `-1.4..-1.5 deg` Waist walk tail, `0.00` by `t=252 s` |
| `hmdTable(6792..6825)` | `tgt=0.00, 0.00 ms` | **`tgt=0.00, 0.00 ms`** | Exact match (`ySt=2.16 m`) |
| `duck_slice(6465..6622)` (`quietRShinTgt`) | `0.00 deg` | **`0.00 deg`** | Exact match |

### Gate 3: `rec_2026-11-24_032604.slimebin` (84-min Continuous `stride=3` + `BUG-A2b` Slice)

- **Bit-identical vs baseline across every guard:**
  - `micro(61..124 s, stale=1933)`: `tgt = 0.00 deg`, `app = 0.00 deg`
  - `sit(460..3775 s)`: `tgt = 0.00 deg`, `lateApp = 0.00 deg`
  - `qStand(3913..4060 s)`: `tgt = 0.00 deg`, `rs = 0.00 deg`
  - `recLie(4742..5033 s)`: `tgt = 0.00 deg`, `endApp = 0.00 deg`
  - Official JUnit `BUG-A2b` (`3778..4086 s`): **`maxRShinTgt4067 = 0.00 deg`**, `maxRShinApp4063 = 0.93 deg` (`BenchMatrix` continuous/slice identical to baseline at `3.20/2.35` & `3.28/2.34`)

### Gate 4: Short Sessions + `8/8` Sideways-Look + Sham + Scramble

| Check | Baseline (`fc208749e`) | `v5_optB_w45` |
| :--- | :--- | :--- |
| `All-7` (`095834/102938/105837`, 63 slots) Room / Hip MAE | `2.64 / 2.66 deg` | **`2.64 / 2.66 deg`** |
| `All-7` **Harm%** | `0.0% (0/63)` | **`0.0% (0/63)`** |
| `Incl-214714 (R1..R4)` Room / Hip MAE | `2.78 / 3.15 deg` | **`2.78 / 3.15 deg`** |
| `214714 jump (265..272.5 s)` `maxTgt` | `0.00 deg` | **`0.00 deg`** |
| **`8/8` Real Sideways (`095834`+`105837` `L45/R45/L90/B180`)** | **`0.000 deg`** | **`0.000 deg`** |
| Synthetic Sideways (`+-45/90/180`) + Sham `0 deg` (`sham0`) | `0.000 deg` / `0.00 deg` | **`0.000 deg` / `0.00 deg`** |
| `105837` Scramble `ind10` (`10.05`) -> `endTgtR / best / app` | `5.50 / 5.20 / 6.17` | **`4.62 / 4.32 / 5.79`** |
| `105837` Scramble `ind30` (`28.68`) -> `endTgtR / best / app` | `6.80 / 4.46 / 15.12` | **`4.69 / 3.91 / 9.59`** |
| `105837` Scramble `ind180` (`164.48`) -> `endTgtR / best / app` | `22.53 / 3.44 / 146.90` | **`5.20 / 3.38 / 149.05`** |
| `105837` Scramble `c90` (`90.00`) -> `endTgtR / best / app` | `2.81 / 1.19 / 70.62` | **`2.52 / 0.87 / 70.62`** |

### Official JUnit Suite (5 Test Classes, 21 Tests)

- Clean run (`out_junit_v5_optB_w45.txt`): **`found=21 started=21 succeeded=21 skipped=0 aborted=0 failed=0`**
  - `CMU 9t+6t parity`: `max_obs_9t=0.000010 deg`, `max_zfirm_9t=0.000010 deg`, `max_zfirm_6t=0.000017 deg`, latency `48.96 ms < 50 ms` (note: latency checks untouched `AutoHeadingOriKotlinNet.infer()` directly; under background CPU contention on this host both `baseline` and `v5_optB_w45` jittered near `50.1-51.4 ms`, passing cleanly at `48.96 ms` standalone).
  - `50k soak`: `20.417 us/tick`, heap `28.59 -> 28.59 MB` (`delta=0.01 MB`), `maxBoneErr=0.000000 mm`.

---

## 3. Exact Surgical Diff Spec (`AutoHeadingRecovery.kt` Only)

Tested unified diff saved at [patch_v5_optB_w45.diff](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/autoheading_50m_fix_study/patch_v5_optB_w45.diff) (`+97/-57`, net `+40` LOC across 7 localized regions in [AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt)):

1. **Constants (`~L80-86`):** Add `POST_SIT_MIN_5HZ_FRAMES = 30`, `POST_SIT_MIN_25HZ_FRAMES = 150`, `CAL_WINDOW_MAX_S = 60.0` (keep `POST_SIT_BURST_WINDOW_S = 45.0`).
2. **`buildPathPropSvf4Result` (`~L243-311`):** Remove `if (calLocked) min(inf*, cal*) else inf*` on `nodeInfo[0..8]`; set `nodeInfo[k] = infChTst` / `infTst[e]` directly while retaining `calEdgeInfo >= MIN_EDGE_INFO` / `calChInfo >= MIN_EDGE_INFO * 0.5` inside `edgeOk` / `chOk`.
3. **`fuseSvf4AndTinyOri` (`~L447`):** Change `abs(wrapDeg(oriZf[k] - ka[k])) > 8.0` to `abs(wrapDeg(oriObs[k] - ka[k])) > 8.0` in `directSvfOppose`.
4. **Monotonic `elapsedSinceResetS` (`~L540`, `~L693`, `~L761`, `~L860`, `~L933`):** Add `private var elapsedSinceResetS = 0.0`; clear ONLY in `onUserReset()` and `setEnabledState(false)` (never in `onPlayspaceYawShift()`); increment `if (!pausedForCalibration) elapsedSinceResetS += ...` in `ingestPreHeadingFromSkeleton` and `ingestDirect5HzAnd25Hz`.
5. **Single `isUprightPosture(...)` helper (`~L901`, `~L945`, `~L1616`):** Replace all 3 inline upright checks with `isUprightPosture` implementing `bothLegs || oneLegStance`.
6. **Post-sit tail crops (`~L1254-1272`, `~L1317-1326`):** Crop 25 Hz tail when `timeSinceUprightS <= 30.0 && postLen25 in POST_SIT_MIN_25HZ_FRAMES until n25` (drops `upFrac < UPRIGHT_FRAC_MIN` cliff); crop 5 Hz tail when `postLen5 >= POST_SIT_MIN_5HZ_FRAMES && postLen5 < tLen`.
7. **Cal window + veto `oriObs` (`~L1369-1421`, `~L1455`, `~L1466`):** Guard lock + `canRefineEarly` behind `inCalWindow = (elapsedSinceResetS <= CAL_WINDOW_MAX_S)`, freeze unlocked slots to `0.0 deg / 1000.0` (and `calAcRms = 0.50`) once `!inCalWindow`, and use `ori.corObsDeg` in `lastSvfVetoClockS` and `EdgeLocalVeto`.

*(Minor PR cleanup note when applying `patch_v5_optB_w45.diff` to `SlimeVR-Server`: indent `elapsedSinceResetS = 0.0` in `setEnabledState` to 4 tabs and omit the unused `val skipTinyOriSittingPolluted = false` constant branch retained from `v2_optA`, then re-run `./gradlew :core:test`.)*
