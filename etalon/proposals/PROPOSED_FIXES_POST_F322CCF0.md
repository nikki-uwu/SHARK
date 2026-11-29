# Proposed Post-`f322ccf0d` Offline Fixes (For Review)

- **Baseline audited:** `SlimeVR-Server` commit `f322ccf0d` across all 12 `sessions_highrate/` captures (`3,486,487` frames, `22,451.437 s` / `6.2365 hr` across unified timelines, `176` curated `events.csv` + `284` additions = `460` events in `events_extended.csv`), deterministic `stride=1` in both `9T` and `6T` layouts.
- **Scope:** Zero edits have been made to `SlimeVR-Server`. Below are ONLY verified `f322ccf0d` runtime defects/trade-offs separated strictly from `EtalonReplayRunner` scoring artifacts and physical sensor/capture limits.

---

## 1. Corpus Audit Separation (`f322ccf0d`, `9T` & `6T`)

| Bucket | Summary of Observed Items Across `batch_b1..b4` | Action |
|---|---|---|
| **Verified Server Edge Cases (`P1..P4` + Watch Items)** | Sit/kneel/lie/crouch `upFrac` lag (`10-21 s`), `fuseSvf4AndTinyOri` `[3.2, 4.0)` unclamped `oriZeroFirm`, missing `waitingForReset` + `!calLocked` quiet-stand bypass, `HmdRecenterGuard` omitted-velocity micro-drift stall, pre-`LOCKED_GREEN` cold-edge drift, controller disconnect telemetry, `lastSvfVetoClockS` clear, calm head-turn `tgt2` step | Ranked proposals `P1..P4` + Section 3 below |
| **Harmless Runner / Scorer Artifacts** | `072652` unassigned SteamVR controller flags (`E170/E172/E174`), `031027 E145` `HOLD` latch across real `1074..1084 s` stand-up walk, `032604 E111` `holdExc` across `E112` yaw reset, `10.03 s * 0.50 deg/s > 5.0` `SUDDEN_TARGET_JUMP` boundary + mid-window `postSitBurst`, `043013 E150` `20 s` `WARMING` latency, `102938 E033/E036` `AutoMount` start offset, `032604 E084` `59.3 cm < 60.0 cm` chair-rise `FloorDamper`, `025130 E138` post-reset re-convergence | Keep out of server patch scope (`EtalonReplayRunner` scoring-only updates) |
| **Sensor / Environment Limits** | Short `4.1 cm` `HIP->WAIST` `minEig < 40.0` in sit-heavy/gentle captures (`095645`, `230708` <1870 s, `032604` `37.28`, `031027` `19.43`, `214714` `15.15`, `025130` `26.3`), `095645` `rc=0` un-reset capture | Physical excitation / capture property (already `LOCKED_GREEN` when walked) |

---

## 2. Core Ranked Proposals

### Proposal P1 (Highest ROI): Fast `2 s` Posture-Entry Gate (`recent2sUpFrac < 0.30`) for Sit / Kneel / Lie / Crouch

- **Symptom & Exact Recordings Affected:**
  Every `PAUSED_POSTURE` entry-latency or pre-HOLD excursion `FAIL`/`WARN` in the `12`-capture corpus (`15` events across `7` recordings), while post-HOLD tracking itself held `0.000 deg` (`tgtDiff=0.000`) everywhere:
  - `230708`: `E083` kneel (`holdLat=20.73 s`), `E090` sit (`17.40 s`), `E091` sit (`12.16 s`, `onsetExc=1.571 deg` `6T` FAIL), `E097` sit (`20.10 s`), `E103` sit (`16.95 s`, `onsetExc=1.693 deg` `9T` FAIL).
  - `032604`: `E110` sit (`19.19 s`, `onsetExc=1.413/2.604`), `E111` sit (`17.39 s`, `onsetExc=2.799/2.853`), `E117` sit `BUG-A2b` (never entered HOLD before `4085.99 s`, `CHEST` slewed `-6.069/-6.474 deg`), `E119` sit (`17.19 s`), `E122` lie (`4.88 s`, `onsetExc=1.748/2.398` from `4741.38 s` transition inference).
  - `072652`: `E161` lie (`5.74 s` WARN), `E166` kneel (`16.04 s`), `E168` kneel (`17.93 s`), `E170` Crouch #1 (`12.26 s`, `onsetExc=3.462/3.688`), `E173` Crouch #2 (`17.75 s`, `onsetExc=2.049/1.485`), `E176` sit (`17.87 s`, `onsetExc=3.035/0.714`). Also **`E174` exit lag**: `wakeDt=17.28 s` (`FAIL > 15 s` even under `SKEL_NOHAND`) because `17.75 s` entry lag left `< 30 s` (`SUSTAINED_NON_UPRIGHT_MIN_S`) at `frac3s < 0.20`, so `standSeenClockS` never armed the post-sit exit crop.
  - `031027`: `E143` sit (`19.59 s`, `onsetExc=7.752/4.396`), `E145` sit (`19.29 s`, `onsetExc=5.867/3.438`).
  - `095834`: `E028` kneel (`821..840 s` never entered HOLD until `840.98 s`; `9T` `L_UA`/`R_UA` slewed `4.417 deg`).
  - `105837`: `E066` lie (`10.36 s`, `0.000 deg` harm).
  - `214714`: `E075` sit (`9.17 s` WARN, `0.000 deg` harm).
- **Exact File / Line Root Cause:**
  In [AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L1324-L1365), standing UP after sitting activates a post-sit tail crop (`lines 1335-1352`: `timeSinceUprightS <= 30.0 && n25 >= 150 && tailUpFrac >= 0.70`), whereas sitting DOWN has no symmetric recent-tail check. `upFrac` averages the entire `30 s` `ring25` (`RING_25HZ_CAP=750` @ `25 Hz`), so from `upFrac=1.00`, draining `55%` below `UPRIGHT_FRAC_MIN (0.45)` requires `>= 16.5 s` plus up to `WORKER_INTERVAL_MS = 3500 ms` cadence (`~17..20.7 s`). Meanwhile `AutoHeadingOriKotlinNet` keeps running `3-5` inference cycles on transition/seated frames.
- **Proposed Minimal Fix:**
  1. In `runInferenceCycleOnce` ([AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L1324-L1354)), compute `recent2sUpFrac` over the trailing `50` frames (`2.0 s` @ `25 Hz`) of `wsUp` whenever `n25 >= 50` (using raw `ring25` order, before any post-sit crop, or guarding `effN25 >= 50`), and enter the `PAUSED_POSTURE` HOLD block (`lines 1354-1365`) whenever `(upFrac < UPRIGHT_FRAC_MIN || recent2sUpFrac < 0.30)`.
  2. *(Optional companion for sub-5 s onset spikes like `032604 E122` and `031027 E143/E145`)*: Also check `recent2sUpFrac < 0.30` inside `push25HzSvfFrame` (`lines 1220-1241`, already running at `~2 Hz` on `ring25Write % 12 == 0` under `ringLock`) to latch `targetSafeDeg = appliedYawDeg` and skip the next cycle before a `3.5 s` worker tick can fire mid-recline.
  3. *(Exit-side companion)*: Re-check `SUSTAINED_NON_UPRIGHT_MIN_S` (`line 95`, currently `30.0 s`) vs `~15-20 s` so `~30 s` crouches (`072652 E173/E174`) also arm `standSeenClockS`.
- **Trade-off / Risk Assessment (Near-Zero-Trade-off High-ROI Win):**
  - Does NOT reset `appliedYawDeg`, `calLocked`, `ring5`, or `ring25`; only holds current `appliedYawDeg`.
  - Standing single-leg raises (`031027 E147/E148`, `oneLegStance`) already score `minUpFrac = 1.000`, and normal deep bends/floor rises `< 1.4 s` stay above `0.30` (`>= 15/50` upright frames in `2 s`).
  - Minor balance note: a sustained `>= 1.5 s` deep crouch/dodge pauses `AutoHeading` during the crouch and resumes immediately (`<= 0.6 s`) upon standing back up (desirable safety behavior). Keeping the check in `runInferenceCycleOnce` avoids any new worker/25Hz latch race; adding the `push25HzSvfFrame` latch requires bumping `ring5Gen` or guarding against an in-flight worker commit.

---

### Proposal P2: Fix `AutoHeadingRecovery.kt:458` `[3.2, 4.0)` Clamp Bypass & Add `waitingForReset` + `!calLocked` Quiet-Stand Gate

- **Symptom & Exact Recordings Affected:**
  1. **`3.2 <= |svf| < 4.0` Clamp Bypass (`230708`):** After `E090` sit stand-up (`1083.11..1090.11 s`), `ori` spiked to `+81.5..+89.0 deg`. In `6T`, `L_SH` and `R_SH` (`svf=3.6..3.8 deg`) bypassed the clamp and set `tgt[5]=+86.8 -> +82.4 -> +83.5 deg`, slewing `app[5]` `0 -> 5.26 deg` (`SUDDEN_TARGET_JUMP` `5.018 deg`); in `9T` at `1090.11 s`, `R_TH` (`svf=3.8 deg`) set `tgt[4]=+82.8 deg` (`app[4]=1.91 deg`). (In `9T E104` `6145.37 s`, `ori=+27.0..+35.3 deg` similarly amplified `L_TH` while `|svf[3]|=13.0 < 15.0`.)
  2. **Pre-Reset & `!calLocked` Quiet-Stand Pull (`095645` `rc=0`):** `E003` (`safety_quiet_stand` FAIL in `9T` & `6T`: `maxAppDelta=4.479/4.496 deg`, `maxAbsTgt=177.014/173.984 deg`) + `11` (`9T`) / `21` (`6T`) `SUDDEN_TARGET_JUMP` anomalies (`HIP` slewing at `0.50 deg/s` during `21.02..59.55 s`).
- **Exact File / Line Root Cause:**
  1. In `fuseSvf4AndTinyOri` ([AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L434-L460)), `line 434` clamps `fusedYawDeg = svfYawDeg[k]` when `agreeDeg > 8 && sameSign && |ori| > |svf|`. However, `line 443` requires `min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) >= 4.0`, so `3.2 <= |svf| < 4.0` with huge `|ori|` misses `line 443` and drops into **`line 458-460`**:
     ```kotlin
     } else if (oriZeroFirmMask[k] && (svfYawDeg[k] * oriZeroFirmDeg[k] > 0.0) && abs(svfYawDeg[k]) >= 3.2) {
         fusSafe[k] = oriZeroFirmDeg[k]
     }
     ```
     assigning unclamped, unramped `oriZeroFirmDeg[k]` (`+86.8 deg`) directly to `fusSafe[k]`.
  2. In `ingestPreHeadingFromSkeleton` ([AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L859-L885)), unlike `OnlineStrapSelfID.updateFromSkeleton` ([OnlineStrapSelfID.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/OnlineStrapSelfID.kt#L722-L734)), there is no `!strapId.hasCleanReset || tracker.needReset` gate (`waitingForReset`). *(Note: `EtalonReplayRunner.java:835` also unconditionally called `strap.onMountingOrFullReset(skel)` at `t=0` even on `rc=0` captures.)*
  3. At [AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L468), uncorroborated `TinyOri` during quiet standing is gated by `(quietStanding && calLocked)`, leaving `quietStanding && !calLocked` (`t=21.02..59.55 s` before the `CAL_WINDOW_MAX_S = 60.0 s` lock) free to slew at `0.50 deg/s`.
- **Proposed Minimal Fix:**
  1. At `AutoHeadingRecovery.kt:458-460`, replace `fusSafe[k] = oriZeroFirmDeg[k]` with the `fusedYawDeg` clamp + `mag > 3.2` ramp (or cap `min(abs(oriZeroFirmDeg[k]), abs(svfYawDeg[k]))` through the same `lines 444-448` ramp), ensuring `3.2 <= |svf| < 4.0` can never emit `> |svf|` (`<= 0.4 deg` ramped).
  2. Gate `ingestPreHeadingFromSkeleton` (`line 860`) on `if (!enabled || !strapId.hasCleanReset || pelvis.needReset || ...)` (and return early if `waitingForReset`), matching `OnlineStrapSelfID.kt:722-734`.
  3. Change `AutoHeadingRecovery.kt:468` from `(quietStanding && calLocked)` to `quietStanding`.
- **Trade-off / Risk Assessment (Pure Zero-Trade-off Bug Fix):**
  - `line 458` clamp: Zero trade-off; `|svf| >= 4.0` already clamps to `svfYawDeg[k]` at `line 434`, and `3.2 <= |svf| < 4.0` should strictly be *more* conservative, never injecting `+86.8 deg` raw model outliers.
  - `waitingForReset` + `quietStanding` at `line 468`: Zero trade-off; `OnlineStrapSelfID` already refuses to run before first Mounting/Full reset, and quiet standing (`!svfBandOk && tstAcRms < 0.20`) never carries valid `SVF4` corroboration before `calLocked`.

---

### Proposal P3: `HmdRecenterGuard` Omitted-Velocity Micro-Drift Stall Guard

- **Symptom & Exact Recordings Affected:**
  - `072652` (`E169` `safety_hmd_freeze` & `E165` `recovery_walk` FAIL in `9T` & `6T`, `FALSE_RECENTER` at frame `406302`, `t=2504.8109 s`, `dYaw=-15.148 deg`).
  - Live SlimeVR (`hasVelocity == true`) had `0` triggers on `072652`; headless `EtalonReplayRunner` sets `allowVelocity = false` (`hasVelocity == false` because `.slimebin` v1 omits HMD velocity), exposing a gap for any omitted-velocity bridge.
- **Exact File / Line Root Cause:**
  Direct decode of frames `406292..406302` in `rec_2026-11-25_072652.slimebin`:
  - Across `10` frames (`406292..406301`, `2504.7485..2504.8048 s`, `68.9 ms` total), Quest Link stalled with `dp = 0.000-0.202 mm` and constant synthetic `dRotDeg = 0.0243 deg/frame` (`0.0482 deg` on `406292`), while `CHEST`/`HIP` IMUs rotated smoothly at `~1.0-1.56 deg/frame` (`~12.5 deg` cumulative), followed at `406302` (`dt=6.16 ms`) by `dp=3.123 cm`, `dRotDeg=15.294 deg > JUMP_ROT_DEG (15.0)`.
  - In [HmdRecenterGuard.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/HmdRecenterGuard.kt#L283-L337):
    1. Bit-exact `poseChanged` (`lines 283-292`) treated `0.0243 deg/frame` as live motion, resetting `lastMovedNs = nowNs` so `preCutFrozenS = 0.006 s < PRECUT_FROZEN_S (0.25 s)`.
    2. `snapshotState` (`line 373`) overwrote `snapQ` every frame, so `computeMaxImuRotDeg` (`lines 391-409`) checked only single-tick IMU delta (`1.23 deg < IMU_STILL_MAX_ROT_DEG (10.0 deg)`), missing the `~12.5 deg` cumulative body rotation across the `69 ms` stall.
- **Proposed Minimal Fix & Crucial Balance Check:**
  - When `!hasVel`, treat `dp < 0.0005` (`0.5 mm/frame`) && `dRotDeg < 0.05` (`0.05 deg/frame`) as micro-drift/frozen **for `snapQ` anchoring** (do NOT overwrite `snapQ` during a micro-drift streak so `computeMaxImuRotDeg` accumulates across the stall and hits `>= 10.0 deg` -> `STALL_HOLD` at `t=2504.81 s`), OR maintain a `0.25 s` rolling `snapQ` history window in `HmdRecenterGuard` (independent of `hasVel`).
  - Additionally, to catch longer (`>= 0.25 s`) omitted-velocity micro-drifting freezes without breaking stationary recenters, gate `lastMovedNs` deadband carefully (see below).
- **Trade-off / Risk Assessment (Explicit Balance Decision - Must Verify Against Quiet Stand!):**
  - **Empirical quiet-stand check on `230708` (`6525..6545 s`) & `072652` (`50..70 s`) at `162 Hz`:**
    Normal live quiet standing with HMD on-head has `23.3%-30.8%` of frames under `(0.5 mm, 0.05 deg/frame)` with continuous streaks up to `120-154` frames (`0.74-0.95 s > PRECUT_FROZEN_S = 0.25 s`).
  - Therefore:
    - **Do NOT blindly freeze `lastMovedNs` on `< 0.5 mm && < 0.05 deg/frame`**, or a stationary Meta recenter after `>= 0.25 s` of quiet standing on an omitted-velocity bridge would false-trigger `GLITCH_HOLD` instead of `RECENTER_SHIFT`!
    - **Pure win instead:** Freeze `snapQ` (or track a `0.25 s` rolling IMU rotation window) when `!hasVel && dp < 0.0005 && dRotDeg < 0.05` (or always for `computeMaxImuRotDeg`). Stationary real recenters (`IMU rot < 10 deg` over `0.25 s`) STILL fire `RECENTER_SHIFT`, while turning stalls like `072652 t=2504.81 s` (`~12.5 deg` in `69 ms` / `~45 deg` in `0.25 s`) fire `STALL_HOLD` cleanly.

---

### Proposal P4 (Optional Minor Polish): Per-Edge Lock/Damping Once `GREEN` Before All-8 Lock

- **Symptom & Exact Recordings Affected:**
  - `102938` (`9T`: `11 x STRAP_SLIP_OR_DRIFT`, `3.02..3.35 cm` on `HIP->L_TH`, `HIP->R_TH`, `CH->L_UA` at `452..467 s` during dance) and `105837` (`9T`: `1 x STRAP_SLIP_OR_DRIFT`, `3.26 cm` on `WAIST->CHEST` at `443.4..453.5 s` while `HIP->WAIST minEig=33.0`); `0` slip events, `0` issues in `6T`.
  - Related benign observation in `072652` (`129.42..145.47 s`): `HIP->R_TH` shifted `3.48..4.54 cm` (`minEig` rising `47.0 -> 73.3`) while awaiting `HIP->WAIST` lock (`1545.6 s`).
- **Exact File / Line Root Cause:**
  In [OnlineStrapSelfID.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/OnlineStrapSelfID.kt#L1097), `val lockedEdge = edgeGreen[edgeIdx] && (edgeVerifiedLock[edgeIdx] || allLockedNow)` only freezes an edge (switching it to the post-GREEN slip monitor) when **all** active edges are `GREEN` (`allLockedNow`), or after a mounting/full reset verification (`edgeVerifiedLock`). Until slow `4.1 cm` trunk edges (`E0`/`E1`) clear `SIGMA_MIN_THRESH = 40.0` (`471.85 s` / `455.95 s`), already-GREEN edges keep accumulating Gram at `COLD_LAMBDA = 20.0` (`lines 1360, 1419`).
- **Proposed Minimal Fix:**
  Either transition an edge to `lockedEdge` once `edgeGreen[edgeIdx]` holds **above a higher conditioning margin** (e.g. `edgeGreen[e] && edgeMinEig[e] >= 65.0`) or switch its prior to `uHat[e]` with `edgeLambda[e] = WARM_LAMBDA (150.0)` once `edgeGreen[e]` is reached, instead of hard-locking immediately at `40.0`.
- **Trade-off / Risk Assessment (Honest Balance Decision - Optional Polish):**
  - *Risk of locking immediately at `minEig >= 40.0`:* In `072652` (`129..145 s`), `HIP->R_TH` first hit `GREEN` at `minEig=47.0` with slight `COLD_LAMBDA=20.0` prior pull `(0.124, -0.062, -0.096)`, then refined `4.54 cm` to `(0.092, -0.065, -0.125)` as `minEig` climbed to `73.3` during turns. Hard-locking at `40.0` would freeze that residual prior shrinkage permanently; deferring solo lock to `minEig >= 65-75` (or increasing damping) preserves accuracy while stopping late `3 cm` dance excursions.

---

## 3. Secondary Watch Items (Observed in `batch_b1..b4`, Lower Priority)

1. **Controller Disconnect Telemetry & Post-Sit `ori` Sensitivity (`AutoHeadingRecovery.kt:941-944`, `AutoHeadingOriKotlinNet.kt:356-418`):**
   - `lHand?.position ?: ph` and `lHand?.getRotation() ?: Quaternion.IDENTITY` do not check tracker connection/freshness; controller dropouts (`230708` `lc=0` at `1132.8 s`, `6140.5 s`, `6446 s`) feed `(0,0,0)` / `IDENTITY` and saturate `velNat` to `+/-4 m/s`, contributing to `+86.8 deg` (`1083 s`), `+35.3 deg` (`6145 s` Cluster C), and pre-HOLD `E091`/`E103` bias. Separately, idle/reclined assigned controllers degraded `072652 E174` `endMAE` (`5.70 -> 9.74 deg`). **Minimal guard:** treat disconnected/stale hand trackers identically to unequipped hands (hold `ph` / `IDENTITY` or `mask` rather than `(0,0,0)`).
2. **Ancestor-Weakened Veto Wipe & Un-Damped `relOnly` Fallback (`AutoHeadingRecovery.kt:1567-1569`, `449-483`):**
   - On `230708` (`6T` `6447..6474 s` Cluster E `R_SH +10.76 deg` & `9T` `6503.31 s`), `line 1567` cleared `lastSvfVetoClockS[ed.child]` whenever `!svf.maskObs[ed.child]` (ancestor `HIP->WAIST` weakened despite valid local `edgeOk[R_TH->R_SH]`), and `lines 476-483` emitted un-damped `relOnly = +14.0 deg` when `hasSvfRoom == false`.
   - On `095834` (`9T` `830 s` `R_UA`), `lines 449-457` (`|svf| >= 18` / `POST_SIT_RESCUE_WINDOW_S`) pulled `tgt[8]` to `+19.31 deg` without checking `recentSvfVeto[8]`, then snapped to `0.00` at `830.47 s`.
3. **Calm Head-Turn Hysteresis (`072652 E172 / E175`):**
   - Even under controller-matched `SKEL_NOHAND`, `tgt2` stepped `1.867` (`9T`) / `2.231 deg` (`6T`) in `E172` and `1.854` / `2.193 deg` in `E175` as `wh <= 180 deg/s` calm sample counts shifted `svf2` (`-12.41 -> -14.71 deg`) across fusion hysteresis (`app2` stayed smooth `<= 0.56 deg/cycle`). Low operational severity.
