# Morning Engineering Report - `SlimeVR-Server` (`alpha/v1` @ `f322ccf0d`) & `etalon/` 6.24-Hr Audit

**Date:** `2026-11-25` | **Branch:** `alpha/v1` (`f322ccf0dda8ae3e4e76ca61dbd0f84bc9d1a0da`, clean working tree) | **Server Status:** Staged & ready to wear-test (`SlimeVR-Server` unmodified during Wave 2/3 audits)

---

## 1. Executive Summary (`f322ccf0d` Status)

- **Clean `alpha/v1` build (`f322ccf0d`):** Added Android API 26 `InputStream.readBytes()` compatibility in `AutoHeadingOriKotlinNet.kt`, moved `ik_heading_config.yml` warm-start writes onto a background `IkConfigPersist` daemon executor in `IkHeadingManager.kt`, added zero-allocation `IkMath.medianInPlace`, and cleaned up fusion symbol names in `AutoHeadingRecovery.kt`.
- **Unit & Style Gates:** `543/543` JUnit tests PASS (`server:core` + `server:desktop`: `543` tests, `0` failures, `0` errors, `0` skipped), `spotlessCheck` PASS, and Android API 26 clean (`0` desktop imports or Java 9+ API calls in `:server:core`).
- **Staged Artifact Parity:** `E:\Development\SlimeVR\SlimeVR-Server\dist\slimevr.jar` (`28,172,418 B`) matches `server\desktop\build\libs\slimevr.jar` byte-for-byte (`SHA-256: 12cfca8a0cdf15208585058938a19096e5f397b24f4e39eb430e7af83ba9ff9d`).
- **Live `-Xmx128M` Smoke Check:** `java -Xmx128M -jar dist\slimevr.jar --version` reports `SlimeVR Server f322ccf0`; isolated live `-Xmx128M` launch bound `127.0.0.1:21111` in `1.30 s`, served `GET http://127.0.0.1:21111/api/ik/status` (`200 OK`, `serverVersion="f322ccf0"`, `spineIkMode="ANALYTICAL"`, `0.500 ms` high-res timer active), and exited cleanly (`0`).
- **6.24-Hour Offline Audit Summary:** Across all `12` `sessions_highrate/` captures replayed end-to-end at native frame cadence (`stride=1`, `9T` + `6T` = `24` runs, `3,486,487` unique frames), `f322ccf0d` produced **`0` NaNs**, **`0` foot flips**, **`0` false strap slips**, **`0` `SUDDEN_TARGET_JUMP` anomalies**, and **`maxStretch = 0.00028 mm`**, with **`6T` matching or beating `9T`**.

---

## 2. Full 6.24-Hour `etalon/` Baseline Scorecard

All `24` native-cadence (`stride=1`) runs completed in `163.98 s` (`~164 s` wall time) against [events.csv](events.csv) (`176` curated events per layout = `352` total checks) and are frozen in [baseline_f322ccf0.json](baseline_f322ccf0.json).

| Recording | Dur (s) | 9T P/W/F | 6T P/W/F | Anom (9T/6T) | Strap (9T / 6T) | Stretch (mm) | Slips |
|---|---:|---|---|---:|---|---:|---:|
| `095645` (`rc=0`) | `61.8` | `5 / 0 / 1` | `5 / 0 / 1` | `0 / 0` | `0/8 / 0/5` | `0.000153` | `0` |
| `095834` | `928.0` | `23 / 0 / 2` | `24 / 0 / 1` | `0 / 0` | `8/8* / 5/5*` | `0.000174` | `0` |
| `102938` | `660.5` | `17 / 0 / 3` | `17 / 0 / 3` | `11 / 0` | `8/8* / 5/5*` | `0.000175` | `0` |
| `105837` | `475.2` | `16 / 0 / 1` | `16 / 0 / 1` | `1 / 0` | `8/8* / 5/5*` | `0.000170` | `0` |
| `214714` | `649.0` | `10 / 2 / 0` | `11 / 1 / 0` | `0 / 0` | `6/8 / 4/5` | `0.000158` | `0` |
| `230708` | `6,825.1` | `18 / 1 / 8` | `19 / 3 / 5` | `0 / 0` | `8/8* / 5/5*` | `0.000203` | `0` |
| `032604` | `5,033.1` | `11 / 0 / 5` | `11 / 0 / 5` | `0 / 0` | `7/8 / 5/5*` | `0.000191` | `0` |
| `020547` | `99.4` | `4 / 0 / 0` | `4 / 0 / 0` | `0 / 0` | `0/8 / 0/5` | `0.000153` | `0` |
| `025130` | `778.9` | `10 / 1 / 2` | `12 / 1 / 0` | `0 / 0` | `6/8 / 5/5` | `0.000177` | `0` |
| `031027` | `2,977.5` | `5 / 1 / 3` | `5 / 2 / 2` | `0 / 0` | `7/8 / 5/5*` | `0.000222` | `0` |
| `043013` | `232.6` | `9 / 0 / 1` | `9 / 0 / 1` | `0 / 0` | `2/8 / 2/5` | `0.000199` | `0` |
| `072652` | `3,730.3` | `6 / 4 / 7` | `6 / 1 / 10` | `8 / 8` | `8/8* / 5/5*` | `0.000280` | `0` |
| **Total (`12` recs)** | **`22,451.4` (`6.24 hr`)** | **`134 / 9 / 33`** | **`139 / 8 / 29`** | **`20 / 8`** | **`* = LOCKED_GREEN`** | **`0.000280`** | **`0`** |

**Key Takeaways:**
- **Zero Critical Physics/Runtime Failures:** Across `3,486,487` frames (`24` continuous sessions), there were **`0` NaNs**, **`0` foot flips**, **`0` false strap-slip triggers** (including all narrated hand-pokes/wiggles in `025130`), **`0` `SUDDEN_TARGET_JUMP` anomalies**, and `maxStretch = 0.000280 mm` (`35x` below the `0.01 mm` ceiling).
- **6-Tracker (`6T`) Matches or Beats 9-Tracker (`9T`):** `6T` achieved higher PASS counts (`139` vs `134`), fewer FAILs (`29` vs `33`), `2.5x` fewer anomalies (`8` vs `20`), and locked `5/5 GREEN` earlier on `8/12` captures (`032604`, `031027`, and `025130` pre-final-reset all reached `5/5` in `6T` via direct `HIP->CHEST` while `4.1 cm` `HIP->WAIST` remained under `minEig=40` in sit-heavy `9T`).

---

## 3. Honest Breakdown of Every `FAIL` & Anomaly (`62` FAILs & `28` Anomalies Explained Simply)

### Why `62` Events Scored `FAIL` (Exact `62/62` Accounting)

The overwhelming majority of `FAIL` flags trace to **one single known posture-entry timer**, not tracking errors during sitting or walking:

1. **`43 / 62` FAILs (`69.4%`) - One Single Cause: `30 s` `upFrac` Posture-Entry Lag (`Proposal P1`):**
   - `AutoHeadingRecovery` checks `upFrac < 0.45` across the entire `30 s` (`750`-frame) `25 Hz` window when entering sit/kneel/lie/crouch, with no symmetric fast-entry check. Draining `upFrac` from `1.00` below `0.45` takes `~10.4 - 21.0 s` (plus `20 s` initial `WARMING` in `043013 E150`), tripping the strict `10.0 s` `holdLat` gate.
   - **Once `PAUSED_POSTURE` HOLD engaged (`36/43` episodes), post-HOLD drift was literally `0.000 deg` (`holdExc=0.000`, `tgtDiff=0.000`) everywhere.** The remaining `7/43` were `< 25 s` sit/kneel/crouch episodes that finished before the `30 s` ring drained (`095834 E028`, `102938 E039`, `032604 E117` in `9T` & `6T`, plus `095834 E030` `5 s` crouch in `9T` where `targetSafeDeg` stayed `0.000` while earlier arm decay finished slewing `2.468 deg`).
2. **`5 / 62` FAILs - Short `4.1 cm` `HIP->WAIST` Low Trunk Excitation in `9T` (`0` in `6T`):**
   - `230708 E081/E087`, `025130 E128/E131`, and `031027 E141` (`calib_strap_learn`, `9T` only): gentle/sit-heavy trunk motion kept the short `4.1 cm` `HIP->WAIST` edge below `SIGMA_MIN_THRESH = 40.0` (`minEig = 5.9 - 37.3`), whereas `6T` bridges `HIP->CHEST` directly and scored `PASS` or `WARN` on every one (`0` slips).
3. **`4 / 62` FAILs - Harness `AutoMount` Window-Start Offset (`102938 E033` & `E036`, `9T` & `6T`):**
   - `events.csv` starts these two windows at `17.0 s` and `33.5 s`, leaving only `0.55 s` after settling before the ski squat (`17.5 / 34.0 s`), which is shorter than `STAND_STILL_HOLD_SEC = 1.0 s`. Starting at quiet-stand (`14.0 / 30.5 s`) solves cleanly.
4. **`4 / 62` FAILs - Omitted-Velocity Micro-Drift Stall (`072652 E169` & `E165`, `9T` & `6T` -> `Proposal P3`):**
   - At frame `406302` (`t = 2504.811 s`), Quest Link stalled (`<= 0.2 mm/frame`, synthetic `0.024 deg/frame` micro-drift over `68.9 ms` while body IMUs turned `~12.5 deg`), then jumped `15.29 deg`. **Live SlimeVR (`hasVelocity=true`) did NOT fire here.** Only headless `.slimebin` v1 replay (which omits HMD velocity, `hasVelocity=false`) triggered `RECENTER_SHIFT` (`-15.15 deg`), failing `E169` and tainting `E165` (whose `dChStd = 1.76 / 1.95 deg` passed `<= 3.5 deg`).
5. **`3 / 62` FAILs - `072652` `6T` Calm Head-Turn Hysteresis (`E167`, `E172`, `E175`):**
   - `9T` landed in `WARN` (`1.854..1.921 deg`), while `6T` landed just over `2.00 deg` (`2.091..2.231 deg` target step) as calm-head-turn sample counts nudged `svf2` across fusion hysteresis (`app2` itself stayed slew-limited `<= 0.56 deg/cycle`).
6. **`2 / 62` FAILs - Un-Reset Capture + Pre-Lock Quiet Stand (`095645 E003`, `9T` & `6T` -> `Proposal P2`):**
   - `095645` has `0` manual resets (`rc=0`, `meta.finished=false`). Without a `waitingForReset` check and with quiet-standing `TinyOri` gated only after `calLocked`, un-reset orientation differences pulled `4.48 / 4.50 deg` before `t = 60 s`.
7. **`1 / 62` FAIL - `230708 9T E104` Post-Sit Recovery (`38.5%` Cut vs `50%` Gate):**
   - `L_TH` recovered cleanly (`~13.5 deg`), dropping active `MAE9` `3.39 -> 2.09 deg` with `0` slots harmed (`6T` passed `3.29 -> 1.54 deg = 53.1%`), falling shy of `50%` only due to smaller residual `WAIST`/`L_UA` drift in the `9`-slot denominator.

### Why `28` Anomalies Flagged (`26 + 2 = 28`)

- **`26 / 28` `STRAP_SLIP_OR_DRIFT` (All Harmless Pre-Lock Convergence, `0` Slips -> `Proposal P4`):**
  - `11` in `102938 9T` (`452..467 s`, `3.02..3.35 cm` on `HIP->L_TH`, `HIP->R_TH`, `CH->L_UA`), `1` in `105837 9T` (`443..453 s`, `3.26 cm` on `WAIST->CHEST`), and `14` in `072652` (`7` in `9T` + `7` in `6T`, `129..145 s`, `3.48..4.54 cm` on `HIP->R_TH` as `minEig` climbed `47.0 -> 73.3`).
  - All occurred **after** an individual edge turned provisional `GREEN` (`allLockedNow=false`) while waiting for slow trunk edges (`HIP->WAIST` / `HIP->CHEST`) to lock. Once `LOCKED_GREEN` engaged, **zero** drift and **zero** slip events occurred.
- **`2 / 28` `FALSE_RECENTER` (`072652` `9T` & `6T`, frame `406302`):**
  - Both come from the single omitted-velocity Quest Link stall at `t = 2504.811 s` (`P3`), which did not occur live with `vVelocity`.
- **`0 / 28` `SUDDEN_TARGET_JUMP`:** Completely clean across all `3.49M` frames.

---

## 4. Prepared Offline Proposals (NOT Applied Yet - Ready for Your Review)

Zero edits were made to `SlimeVR-Server`. Full root-cause lines, trade-offs, and exact guards are documented in [proposals/PROPOSED_FIXES_POST_F322CCF0.md](proposals/PROPOSED_FIXES_POST_F322CCF0.md):

- **P1 (Highest ROI): Fast `2 s` Posture-Entry Gate (`recent2sUpFrac < 0.30`)** in `AutoHeadingRecovery.kt` (+ optional `2 Hz` latch & crouch exit trim) - drops sit/kneel/lie/crouch entry latency from `10-21 s` to `~2-4 s`, eliminating `43/62` FAILs with zero downside on `oneLegStance` or quick `< 1.4 s` bends.
- **P2 (Zero-Trade-off Bug Fix): Clamp `fuseSvf4AndTinyOri` `[3.2, 4.0)` + `waitingForReset` + `!calLocked` Quiet-Stand Gate** in `AutoHeadingRecovery.kt` - closes the `line 458` unclamped `ori` leak (`+86.8 deg` spikes) and stops un-reset / pre-lock quiet-stand pulls (`095645 E003`).
- **P3 (Careful Balance): `HmdRecenterGuard` Omitted-Velocity `snapQ` Accumulation (`!hasVel`)** in `HmdRecenterGuard.kt` - pauses `snapQ` updates (or uses a `0.25 s` rolling IMU window) during `< 0.5 mm` / `< 0.05 deg` micro-drift streaks so turning stalls (`072652 t=2504.81 s`) trigger `STALL_HOLD`, without freezing `lastMovedNs` during normal quiet standing.
- **P4 (Optional Polish): Per-Edge High-Margin Damping / Lock (`minEig >= 65-75` or `WARM_LAMBDA`)** in `OnlineStrapSelfID.kt` - avoids late `3 cm` dance excursions while waiting on slow spine edges without locking prematurely at `minEig=40`. *(Plus lower-priority watch items on disconnected controller pose handling and calm head-turn hysteresis.)*

---

## 5. New Permanent Tooling & Labeled Data Ready to Use

- **[timeline_all.csv](timeline_all.csv):** `2,160` continuous labeled segments covering `100%` of the `6.2365 hr` (`22,451.437 s`) corpus across all `12` recordings.
- **[events.csv](events.csv) & [events_extended.csv](events_extended.csv):** `176` curated gate events across `19` categories (`12/12` recordings) and `460` extended audit events (`176` curated + `284` additions).
- **[baseline_f322ccf0.json](baseline_f322ccf0.json):** Frozen `f322ccf0d` baseline (`24` `stride=1` runs, `9T` & `6T`, per-event scores, anomalies, and JAR/event/runner SHA-256 hashes).
- **One-Line Verification Commands (`tools/run_etalon_check.py`):**
  ```powershell
  # Fast 4-session flagship smoke check (~9T + 6T, stride=1)
  python tools\run_etalon_check.py --quick

  # Full 6.24-hr corpus replay (12 captures x 9T/6T = 24 stride=1 runs, ~164 s)
  python tools\run_etalon_check.py --full

  # Automated regression gate against frozen f322ccf0d baseline (non-zero exit on regression)
  python tools\run_etalon_check.py --full --compare etalon\baseline_f322ccf0.json
  ```
