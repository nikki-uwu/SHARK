# 06. Post-Research Track A Immediate Improvements (A1-A4) Audit & Verification

- **Date:** 2026-12-15
- **Baseline Audited:** `SlimeVR-Server alpha/v2 @ c022b153cbfaefda127f7a886b36128b2a7c6b27` (`dist/slimevr.jar` SHA-256 `0ed11166677e3bdfd4d660c1b2a86e6801517d8f74a855059e5ee80edc7a4f28`), `SHARK main @ dcb86d3 / 0e5efad3` (`ref_v4_3`, `ref_algo_hash = 224af55e7e3f`), re-frozen `43/43` baselines (`etalon/baseline_shark_v2.json` SHA-256 `f01ee626...61c1`, `etalon/baseline_shark_v2_eq0.json` SHA-256 `408cbb73...f4d4`).
- **Scope Reviewed:** All four concrete Track A source observations (A1-A4) plus prior neck-learning (`VA_Decouple`) and lying arm-release authority items raised in ChatGPT's post-research follow-up note (see [README.md](README.md) and [ChatGPT Archive](../ChatGPT/README.md)).
- **Shipped Outcome:** The clean **Track A2 + A3** patch (`+16 / -4` = `+12` net prod LOC across `TrackerAccelPolarityMonitor.kt`, `HeadingActuator.kt`, and `SeatedLyingDriftEstimator.kt`, plus Tier-1 JUnit suites `TrackA2StaleAccelClockTest` and `TrackA3StftBinParityTest`, with `BackgroundFilter.kt` completely untouched) passed `Model: "pro"` **`APPROVE (0/0)`** across all 5 [CHECKLIST.md](../../../engineering_review/CHECKLIST.md) lenses and `43/43` Spark **`0.000000 deg` exact parity**, and **is shipped into `SlimeVR-Server alpha/v2`**. Track **A1** (`BackgroundFilter.kt`) and Track **A4** (reporting-only display items) remain **`NO-GO` / unshipped** (with `0` remaining unguarded acceleration sites anywhere else in `ik/`).

---

## 1. Executive Verdict Summary

| Item | Description | Verdict | Net Prod LOC | Key Evidence |
|---|---|---|---:|---|
| **A1** | Slow optical vs inertial chest filter symmetry (`BackgroundFilter.kt:216-239`) | **NO-GO (Dropped; file untouched)** | `0` | Real `0.9425 / 0.8277` (`0.50 / 0.90 Hz`) gain asymmetry confirmed, and synthetic rigid `resRms` drops `40-119x`; **however**, on full `43/43` Spark Normal + `Eq0`, **both** symmetric candidates (`both_svf` and `no_svf`) yield zero CHEST heading win (`+0.0004..+0.0031 deg`) while nudging CoM/`chestCredible` gates and causing real CC & KPI regressions (`REGRESSED` in Normal + `Eq0`). |
| **A2** | Reject stale acceleration without discarding live rotation (`A2a`: `TrackerAccelPolarityMonitor.kt`, `A2b`: `HeadingActuator.kt` outage path) | **GO - Shipped (`alpha/v2`)** | `+10` | Real input-boundary contract gap at the 2 last unguarded sites in `ik/` (exhaustive sibling sweep verified `0` remaining unguarded sites across all `53` `ik/*.kt`; non-`ik/` stock/recorder files left untouched). `5/5` closed-loop split-clock JUnit PASS; `0.000000 deg` bit-exact `43/43` Spark parity on aligned replays; `Model: "pro"` `APPROVE (0/0)`. |
| **A3** | Skip unused STFT spectral bins past `0.30 Hz` (`SeatedLyingDriftEstimator.kt:589-607`) | **GO - Shipped (`alpha/v2`)** | `+2` | Early `break` at `f >= max(STFT_DC_MAX_HZ, STFT_POST_MAX_HZ)` skips `999/1,023` tail unpack iterations with **0-ULP IEEE-754 exact identity** (`2/2` JUnit PASS, `0.000000` Spark parity). Warmed unpack drops `1,068.0 -> 57.2 ns/call` (`-1.01 us/call` vs `15.48 us/call` total STFT+FFT; small clean hygiene win). |
| **A4** | Status display reporting (`A4a`: `6T` mirrored `WAIST` double-count; `A4b`: raw-`A_obs` `learnedAxisCount`) | **NO-GO for Signal Pass (Confirmed Reporting-Only, Deferred)** | `0` | Both reporting discrepancies confirmed real on `c022b153c` with **zero physics impact**. Kept out of the signal-path patch; deferred to a separate UI/telemetry cleanup pass. |
| **Prior** | Neck-learning (`VA_Decouple`) & arm-release lying authority repairs | **ALREADY SHIPPED (`c022b153c`)** | `0` | Verified landed in `SlimeVR-Server @ c022b153c` (`OnlineTrackerPositionEstimator.kt`, `BackgroundArms/Body/Window/ReferenceEstimator.kt`, `HeadingActuator.kt`, paired with `SHARK @ dcb86d3`; see [04_CHEST_TO_NECK_CALIBRATION_AND_LIFECYCLE.md](04_CHEST_TO_NECK_CALIBRATION_AND_LIFECYCLE.md)). |

---

## 2. Shipped Production Scope (`A2 + A3` Clean)

- **Production files modified (`3` files, `+16 / -4` = `+12` net prod LOC, pure ASCII, `BackgroundFilter.kt` `0`-byte diff):**
  - `server/core/src/main/java/dev/slimevr/tracking/processor/ik/TrackerAccelPolarityMonitor.kt` (`+4 / -1` = `+3` net LOC)
  - `server/core/src/main/java/dev/slimevr/tracking/processor/ik/HeadingActuator.kt` (`+9 / -2` = `+7` net LOC)
  - `server/core/src/main/java/dev/slimevr/tracking/processor/ik/SeatedLyingDriftEstimator.kt` (`+3 / -1` = `+2` net LOC)
- **Permanent Tier-1 JUnit regression suites added (`2` files, parallel-safe, pure ASCII):**
  - `TrackA2StaleAccelClockTest.kt` (`5/5` PASS)
  - `TrackA3StftBinParityTest.kt` (`2/2` PASS)
- **Verified Clean Build Artifact (isolated pre-merge JAR):** `26,447,865 B`, SHA-256 `d46a853a4b6fc95cb6354819dfc5035790e6d172c4e08f05638f0dbe8e8b8480`.

---

## 3. Per-Item Technical Verification

### 3.1 Track A1 - Slow Optical vs Inertial Chest Path (`NO-GO`, Dropped)

1. **Source Audit & Synthetic Physics:**
   - Confirmed live on `c022b153c` (`BackgroundFilter.kt:216-239`): inside `headset(p, lever)`, HMD `p_neck` undergoes `D_2 o band(0.25, 0.90) o svf()` (because `svf()` mutates `x` in place to extract `velocity(i)` before `band()` runs without reloading `neckPoint`), whereas chest `a_ch` and `R_ch * u_ch` go directly into `band(0.25, 0.90)` without `svf()`. Historically inherited verbatim from `tools/forensic_reconstruct.py:1574` (`c71b7960c`, Nov 29) -> `alpha/v1` -> `alpha/v2`.
   - Exact discrete `50 Hz` amplitude ratio (optical/chest, `0.0000 deg` phase diff): `0.9852` at `0.25 Hz`, `0.9425` at `0.50 Hz`, `0.8911` at `0.70 Hz`, `0.8277` at `0.90 Hz`, `0.6026` at `1.50 Hz`.
   - On synthetic rigid motion, both symmetric candidates (`both_svf`: add `svf()` before both chest `band()` calls; `no_svf`: run `band()` on raw `12 Hz`-AA `p_neck` first then reload for `svf()` velocity) cut noiseless `resRms` `40x-119x` (`0.1092 -> 0.00092` at `0.90 Hz`, `0.1025 -> 0.00108` mixed+rot), and `both_svf` crushed `6 Hz` chest wobble `20.6x` (`0.01749 -> 0.00085`).

2. **Full `43/43` (`7,657,457` Frames / `13.40 hr`) Spark Normal + `Eq0` A/B Results:**

| Mode (vs `c022b153c` `43/43`) | All uMAE (deg) | CHEST uMAE / p95 (deg) | `023041` Sawtooth `[1500..1720 s]` MAE | KPI (`W / U / T / R`) | CC (`W / U / T / R`) | Verdict |
|---|---:|---:|---:|---|---|---|
| `base` (`A2+A3`, Normal) | `6.9937 (+0.0000)` | `5.0048 / 9.5680` | `1.3354` | `0 / 371 / 0 / 0` | `0 / 387 / 0 / 0` | **EXACT PARITY** |
| `base` (`A2+A3`, Eq0) | `2.1029 (+0.0000)` | `1.0254 / 2.8430` | `1.2156` | `0 / 386 / 0 / 0` | `0 / 387 / 0 / 0` | **EXACT PARITY** |
| `both_svf` (Normal) | `6.9949 (+0.0012)` | `5.0078 / 9.5721` | `1.3239 (-0.0115)` | `11 / 339 / 8 / 13` | `1 / 384 / 0 / 2` | **NO-GO (REGRESSED)** |
| `both_svf` (Eq0) | `2.1016 (-0.0013)` | `1.0260 / 2.8429` | `1.1997 (-0.0159)` | `10 / 365 / 4 / 7` | `1 / 385 / 0 / 1` | **NO-GO (REGRESSED)** |
| `no_svf` (Normal) | `6.9919 (-0.0018)` | `5.0062 / 9.6058` | `1.3430 (+0.0076)` | `13 / 339 / 10 / 9` | `3 / 382 / 0 / 2` | **NO-GO (REGRESSED)** |
| `no_svf` (Eq0) | `2.1039 (+0.0010)` | `1.0258 / 2.8488` | `1.2302 (+0.0146)` | `5 / 355 / 15 / 11` | `0 / 386 / 0 / 1` | **NO-GO (REGRESSED)** |

- **Why A1 is an honest `NO-GO`:** Because phase difference is `0.0000 deg` and the primary `4.2 Hz` `normal` cue dominates chest heading, neither symmetric option improves real-world CHEST heading (`+0.0004..+0.0031 deg` mean; zero CHEST slots moved `>= 0.15 deg`). Meanwhile:
  - `both_svf` attenuates marginal `0.5-0.9 Hz` `com.info` near the `15.0 / 25.0` gates (`BackgroundStraps.kt:589, 595`), perturbing `chestCredible` and downstream arm publication (`062454` Normal `L_UA +0.535 deg` / `post_reset_t_lock_s 33.4 -> 70.9 s [+37.5 s]`, `R_UA exc +38.8 s`; `232252` Eq0 `L_UA p95 +2.55 deg` / `drift_slope +1.78 dpm`; `230708 T_lock_yaw 21.7 -> 41.7 s`).
  - `no_svf` weakens high-frequency `D_2` roll-off (`f^-2` post-AA), leaking optical jitter/gait skirt (`141406_-04` CHEST p95 `12.398 -> 14.058 [+1.660 deg]`, `072652` Eq0 `R_UA exc +71.9 s` & `T_lock_yaw_max +14.238 s`, `230708 L_TH +11.4 s`, `025130 HIP +7.1 s`, `target_zero_bleed` regressions).
- `BackgroundFilter.kt` was left completely untouched at exact `c022b153c` (`0`-byte diff).

### 3.2 Track A2 - Stale Acceleration vs Live Rotation Clock (`GO`, Shipped)

- **Root Cause & Exhaustive Sibling Sweep:** Rotation-only UDP (`UDPPacket1/16/17`) and HID (`packetType == 4`) advance `Tracker.lastDataTickNs` via `dataTick(hasAccel = false)` without refreshing `_acceleration` or `lastAccelTickNs`. `Tracker.accelReceiptTickNs()` already separates the clocks across `FrontEndSignalBus`, `IkCaptureBuffer`, and `SharedRawPoseRing`, leaving exactly **2 unguarded sites** across all `53` `ik/*.kt` files (`0` other unguarded sites in `ik/`; upstream non-`ik/` files `LegTweaks.kt`, `Localizer.kt`, `TapDetection.kt`, `TrackerFrame.kt`, `DataFeedBuilder.kt`, and `HighRateRecorder.kt` are outside SHARK `ik/` scope):
  1. **`A2a` - `TrackerAccelPolarityMonitor.kt:317-326` (`+4 / -1` lines):** Checked only `tr.lastDataTickNs` before reading `tr.getRawSensorAcceleration()` and setting `freshMask`. Stale nonzero accel projected against rotating gravity manufactured fake vertical/3D motion; stale zero degraded correlation. Fixed by gating `freshMask` on `accNs = tr.accelReceiptTickNs()` (`accNs > 0L && max(0.0, (nowNs - accNs) * 1e-6) <= limit`) after `connMask` and binding/`hwGen` sync, without gating on `accelPolarityTrusted` so quarantined raw `Rz180` sensors still recover in Stage 2.
  2. **`A2b` - `HeadingActuator.kt:597-614` (`+9 / -2` lines):** During HMD-stabilizing outages (`outage == true`), checked only `t.lastDataTickNs` before overwriting `acc[k] = t.getAcceleration().len().toDouble()`. Stale zero passed `SeatedLyingDriftEstimator` stillness tests; stale nonzero tripped arm `highMotionSinceBlk5S` or walk veto. Fixed by gating `acc[k]` assignment on `accStamp = t.accelReceiptTickNs()` (`accStamp > 0L && max(0.0, (now - accStamp) * 1e-6) <= limit`) and `mag.isFinite()`, leaving `acc[k] = Double.NaN` while preserving `fresh[k] = true` so independent angular checks (`omegaSupported`, arm angular cutoff) and `HIP` dynamic accel fallback continue working.
- **Closed-Loop Split-Clock Verification (`TrackA2StaleAccelClockTest.kt`, `5/5` PASS):** Verified fresh rotation + stale zero accel, fresh rotation + stale nonzero accel under rotating gravity, restored accel recovery, role rebind, quarantined `Rz180` Stage-2 recovery, HMD-stabilizing outage stillness & arm-cutoff immunity with preserved angular checks, and normal aligned traffic.
- **Aligned-Replay Parity:** Because replay runners leave `lastDataTickWallNs == 0L` and `lastAccelTickNs == lastAccelTickWallNs`, `Tracker.accelReceiptTickNs()` returns `lastDataTickNs` deterministically on aligned `.slimebin` replays, yielding **`0.000000 deg` exact bit parity** across all `43/43` Normal (`371/371` KPI, `387/387` CC) and `Eq0` (`386/386` KPI, `387/387` CC) Spark replays.

### 3.3 Track A3 - Skip Unused STFT Spectral Bins (`GO`, Shipped)

- **Change (`SeatedLyingDriftEstimator.kt:589-607`, `+3 / -1` lines):** In `computeStftStatsLocked`, `SAMPLE_HZ = 25.0`, `STFT_NFFT = 2048` (`df = 0.01220703125 Hz`), and callers accumulate strictly DC (`k=0`), `k=1..2` (`< 0.03 Hz`), and `k=5..24` (`[0.05, 0.30) Hz`). Adding `val maxUsedHz = max(STFT_DC_MAX_HZ, STFT_POST_MAX_HZ)` and `if (f >= maxUsedHz) break` at the top of `for (k in 1 until halfN)` skips `999/1,023` unused tail unpack iterations (`k = 25..1023`) while leaving DC, conjugate access, summation order, and the 2048-pt FFT completely untouched.
- **Verification (`TrackA3StftBinParityTest.kt`, `2/2` PASS):** Verified **0-ULP IEEE-754 exact equality** (`Double.doubleToRawLongBits`) against full `k = 1..1023` unpack across 11 spectral boundary/tone/mixture regimes.
- **Measured CPU Cost (honest reporting):** Warmed unpack drops `1,068.0 -> 57.2 ns/call` (`18.66x` faster unpack), saving `1.01 us/call` out of `15.48 us/call` total STFT+FFT (`-6.5%` per triggered STFT call, conditionally executed only on `5 s` quiet blocks with `|wyBlkMean| > 2.0 dpm`). Zero downside, bit-exact.

### 3.4 Track A4 - Status Display Reporting (`NO-GO` for Signal Pass; Confirmed Reporting-Only)

- **`A4a` - Mirrored `6T` `WAIST` double-count (`SeatedLyingDriftEstimator.kt:1080-1088, 1281-1288, 1531-1547`, `IkStatusSnapshotBuilder.kt:229-238`, `SmartTrackingSettingsModal.tsx:94-109, 423-436`):** Confirmed real on `c022b153c` when `hasWaist == false`: mirrored slot `1` increments `activeSeatedCount` twice, adds to `totalLearnedAxes` (out of hardcoded `27`), and renders a phantom `"Waist"` pill. Physics unaffected (`HeadingActuator.kt:632-634, 666` skips `slot 1`).
- **`A4b` - `countLearnedAxesLocked` raw `A_obs` vs marginalized Schur (`SeatedLyingDriftEstimator.kt:461-476`):** Confirmed real on `c022b153c`: thresholds raw `A_00 - A_prior,00` eigenvalues (`>= 0.50`) without marginalizing `(b_walk, c_0)` (e.g., 1 anchor at `t = 5 min` displays `1/3` axes at raw `eig = 1.064` while true Schur info `S_obs = 0.00249 << 0.50`). Physics unaffected (`evalShrinkageLocked` already uses exact `aInv3x3 = S_3^-1`).
- Both remain unshipped in this signal-path pass and deferred to a separate low-risk UI/telemetry cleanup pass.

---

## 4. Clean Final Verification Scorecard (`A2 + A3` Shipped)

| Gate | Result | Details |
|---|---|---|
| **Spotless (`spotlessCheck`)** | **PASS** | `0` violations (`--max-workers=4`, `11 s`). |
| **Clean Tier-1 JUnit** | **1,041 / 1,041 PASS** | `79` suites (`76` `:server:core` `1,026` tests + `3` `:server:desktop` `15` tests), fresh XML, `0` fail/err/skip (`TrackA2StaleAccelClockTest` `5/5`, `TrackA3StftBinParityTest` `2/2`, all `0 B/tick` & `0 B/slice` tests PASS). |
| **Standalone Tier-2 Soak** | **3 / 3 PASS** | `PerformanceAndLeakSoakTest` (`--max-workers=1`): **50k full = `12.709 us/tick`** (`+0.02 MB`, `0.000000 mm` stretch), **50k active-reset = `14.877 us/tick`** (`+0.00 MB`, `0.000000 mm` stretch). Combined JUnit: **`1,044 / 1,044` PASS**. |
| **Architecture / Bytecode / ASCII** | **PASS** | `check_architecture.py`: `53` `ik/*.kt` (`45,764` LOC), **`255/255` classes `< 7,000 B`** (max `2,869 B`), **`Ref$ = 0`**, **`API 26 = 0`**, **`0` non-ASCII bytes** across all 5 touched/added files. |
| **Spark `43/43` (`Normal + Eq0`)** | **EXACT PARITY** | `7,657,457` frames (`13.40 hr`), `43/43` `.ref.npz` HITs, `:8002` healthy: Normal `0W/371U/0T/0R` KPI & `0W/387U/0R` CC (`6.9937 deg`, `max |dMAE| = 0.000000`); Eq0 `0W/386U/0T/0R` KPI & `0W/387U/0R` CC (`2.1029 deg`, `max |dMAE| = 0.000000`). |
| **`Model: "pro"` PR Review** | **APPROVE (`0/0`)** | All 5 [CHECKLIST.md](../../../engineering_review/CHECKLIST.md) lenses (`L1..L5`) **PASS**, `0 FIX NEEDED`, `0 ACCEPTED`. |
