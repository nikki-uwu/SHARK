# Track 1 + Track 2 Verification, Optimization & PR Review Consolidation (`alpha/v1 @ 2223b8294`)

- **Date:** `2026-11-29`
- **Promotion Target:** `alpha/v1` (base `f6d456dfc` -> `exp/overnight-seated-ux` promoted at `2223b82942a9df3eb4b5df81579e2eff536aba38`)
- **Diff Footprint (`f6d456dfc..2223b8294`):** `39` files changed, `+24,999 / -1,677` lines
- **Build Artifact:** `server/desktop/build/libs/slimevr.jar` (`dev.slimevr.desktop.Main.getVERSION() = "2223b829"`, non-dirty, `28,675,168` bytes, SHA-256 `012b68b1030186df7c79d68bdb471690c29ff5e11cf8ad38080beb9a5e3b3598`)
- **Companion Control-Theory Audit:** [CONTROL_THEORY_HEADING_BIAS_RESEARCH.md](./CONTROL_THEORY_HEADING_BIAS_RESEARCH.md)

---

## 1. Branch & Commit Progression (`f6d456dfc..2223b8294`)

| Commit | Scope | Summary |
|---|---|---|
| `f6d456dfc` | Pre-merge `alpha/v1` | Baseline SlimeVR IK Heading Recovery before Track 1 + Track 2 integration |
| `0f5a83d83` | Track 2 (`exp/t2-onboarding-ux`) | Anatomical cold strap priors (`anat_cold`), `p_hand` XYZ arm fallback, `BlindTrackerAutoId`, `Proportions v2`, `SessionShiftDetector` |
| `7d6c01c3f` | Track 1 (`exp/t1-seated-drift`) | Coupled 3D PCB seated/lying yaw-drift pre-compensation (`SeatedLyingDriftEstimator.kt` + `AutoHeadingRecovery.kt`) |
| `0e20bf542` / `dab2e45ec` | Unified integration + GUI | Track 1 + Track 2 seam, `FirstTimeSetupCalibrator`, `IkSidebandServer`, Electron `FirstTimeSetupPage` + `PreviewAlerts` + `SmartTrackingSettingsModal` |
| `ec4699bb3` .. `a39a73fc8` | DGX Spark overnight tuning | `uMinimax` disturbance blend, `uHeadingArmHat` isolation, `schurMarginalizeBWalk`, `MIN_BLK5_APPLY_ARM = 8`, `highMotionSinceBlk5S`, `ACTIVE_BLK5_STALE_S_BODY_LEG = 360.0 s`, `WF_MAX_HMD_WY_DEG_S = 15.0 deg/s` |
| `5b1a5f328` | Optimization & bug-hunt | Lock-split contention elimination (`LiveSwapMonitor`, `AutoHeadingRecovery`), staggered `blk5`, early `50 Hz` decimation skips, `NaN`/Cholesky/lifecycle hardening, Electron UX fixes (`28,669,813` B JAR) |
| `3cd189d6d` | StandLock & ankle physics | Unified `ContinuousMountingCalibrator` `StandLock` heading frame (`standRefIdx`, `worldYawStandRad`), cleared stale re-mount drift, fixed ankle physics |
| `f211b3fc1` | `HIP=0` vs `CHEST=2` & `MIN_EDGE_INFO` | Indexed `HIP` on `svfNodeInfo[0]` over `CHEST` `chInfo` and aligned limb `svfConf` ramp start with `MIN_EDGE_INFO = 180.0` |
| `7af6d8301` | PR review fixes | `12` surgical fixes + `5` regression tests (`CHEST(2)` consensus fallback, `8T+` `chestTrackerBone` preservation, `applyMounting` warm-start gate, zenith `-r[5] > 0.0` flip, Frobenius `1e-12` guards, Android R8 `-keep`, `@JvmOverloads`) |
| `2223b8294` | **Promoted HEAD (`alpha/v1`)** | Strengthened zenith `SessionShiftDetectorTest` and negative-zero Frobenius regression tests after final hunk re-review |

---

## 2. Executive Verification Gate Summary (`2223b8294`)

| Gate / Suite | Scope & Configuration | Blocking Safety (`NaN / Flip / Lockup / Stretch`) | Verified Key Metrics (`2223b8294`) | Verdict |
|---|---|---|---|---|
| **Local Gradle + JUnit** | `spotlessApply spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1` (`30` tasks, `3m 25s`) | `0` failures, `0` errors, `0` skipped, `0` non-ASCII diff bytes | **`678 / 678` PASS** (`:server:core:test` `28` suites / `669` tests; `:server:desktop:test` `2` suites / `9` tests); `slimevr.jar` = `SlimeVR Server 2223b829` | **PASS** |
| **50k Tick Soak (`PerformanceAndLeakSoakTest`)** | Steady + Active-Reset (`hasCleanReset=true`) 50,000-tick end-to-end soak | `0` memory leaks, `0.000000 mm` max bone stretch | At `2223b8294` (`678`-test single-JVM): **`24.022 us/tick`** steady (`0.00 MB`), **`26.124 us/tick`** active-reset (`+0.01 MB`, paced spread `225.3 ms`). At `5b1a5f328` standalone: **`21.518 us/tick`** steady (`+0.01 MB`, `DisabledShortCircuit = 0.037 us/tick`) / **`25.910 us/tick`** active-reset (`p95=41.5`, `p99=45.2 us`) | **PASS** |
| **Electron GUI (`gui/`)** | `pnpm run lint` + `pnpm run build` (`5b1a5f328`, `0` GUI edits in `5b1a5f328..2223b8294`) | `0` warnings (`tsc`, `eslint --max-warnings=0`, `prettier --check`) | Clean bundle with relative `./images/first_time_setup_robot.gif`, `15,000 ms` sideband timeout, `393 px` mobile navbar fit | **PASS** |
| **Spark Suite 1: Continuous Spike Gate** | `25/25` curated captures (`9.70 hr`, `5,495,696` frames, `--layout 9 --workers 10`, `280.38 s`) | `0` NaNs (live/ref), `0` IK flips, `0` lockups, `0` unexplained Top-1, max stretch `0.000541 mm` | **`orig22 = 5,577`** anom (`-56` vs `f6d456dfc` `5,633`, `-22` vs `5b1a5f328` `5,599`); **`all25 = 6,405`** anom; `4` unchanged `2026-11-28_060149 E360` spikes; `48` stock `Constraint.kt` flips | **PASS** |
| **Spark Suite 2: Curated Etalon (Track 1 ON)** | `25/25` captures (`50` runs, `1,616` events across `9T + 6T`, `--layout both --workers 16`, `123.42 s`) | `0` NaNs, `0` slips, `0` recenters, max stretch `0.000292 mm` | **`1433P / 67W / 116F`** (`9T`: `716/32/60`, `6T`: `717/35/56`), `NON_UPRIGHT_PULL = 65` (`34 + 31`), `STRAP_SLIP_OR_DRIFT = 6`, `RESET_RESIDUAL_HIGH = 3`, `POSE_INTEGRITY = 69620` (`034031`) | **PASS (expected Track 1 pull)** |
| **Spark Suite 2: Curated Etalon (Track 1 OFF)** | Same `25/25` (`50` runs, `1,616` events, `-Dprobe.seated=false -Dprobe.anatCold=true -Dprobe.logSeated=false`, `121.02 s`) | `0` NaNs, `0` slips, `0` recenters, max stretch `0.000292 mm <= 0.00030 mm` | **`1522P / 47W / 47F`** (`9T`: `760/24/24`, `6T`: `762/23/23`), **`NON_UPRIGHT_PULL = 0`** (`shared12`: `324P / 16W / 12F` vs `baseline_9fd1c1ca` `320P / 20W / 12F`, `STRAP_SLIP 26 -> 6`; `orig22`: `1059P / 44W / 47F` vs `f6d456dfc` `1064P / 42W / 44F`) | **PASS** |
| **Spark Suite 3: CMU `120 Hz` SIL** | Permanent `27/27` clips (`321.6 s`, `--full --target raw`, `8` regimes, `8.07 s`) | `0` `SO(3)` error, `0.000 mm` stretch | **`27 / 27 PASS`**: `100.00%` exact passthrough, `0.000% > 1.5 deg`, `0.000 deg` RMSE, `0.000 ms` lag, `0.00 deg` reset max | **PASS** |
| **Spark Suite 4: CMU Athletic Stress** | Full-pipeline `27` clips x `3` regimes (`A/B/C = 81` runs, `--workers 16`, `11.18 s`) | `81/81` `isOperational = true`, `0` crashes, `0` NaNs across `54` bones, max stretch `0.000176 mm <= 0.001 mm` | `LiveSwap` `0/81` FP; `SeatedDrift` `blk5 = 0` / `0.000 deg`; `OnlineMount` `0.000 deg`; `AutoHeading <= 1.101 deg` (`0.000` on `142_01`); `2` non-blocking `SessionShiftDetector` diagnostics (`13_04` stepstool `24.6..26.6d`, `142_01` Reg C `18.5d`) | **PASS (safety clean; 2 diagnostics)** |
| **Spark Suite 5.1: Track 1 Live-JAR** | `26/26` scenarios (`a_*`, `b_*`, `c_*`, `d_*`, `e_*`, `228.5 s`) | `0` NaNs, max stretch `0.000275 mm <= 0.0003 mm`, handoffs `<= 0.0501 deg` | **`26 / 26 PASS`**: `a*` `6/6`, `b*` `10/10` (`vecRMSE 1.272..2.550 dpm`, `<= 0.001 dpm` of `5b1a5f328`), `c*` `3/3`, `d*` `4/4`, `e*` `3/3`, `25/26` end `8/8` green (`b_065729_align_sidelie` `7/8` unchanged) | **PASS** |
| **Spark Suite 5.2: Track 2 Live-JAR** | `Suite5Confirm80036722`, `Suite5ModuleA`, `Suite5ModuleB`, `Suite5ModuleC` | `0` NaNs, max stretch `0.000157 mm` (`Mod B`) / `0.000151 mm` (`Mod A E2E`) | `0/9` clean-walk FPR; `84/84` Auto-ID; `0/18`+`0/9` swap FP; `45/45` live swap; `32/33` Live E2E; `26/26` Mod B GREEN at Apply (`060149` `4.37->1.54d`); `0/48` clean-walk transl FPR; `103616 p_hand` `3.83/4.33d` | **PASS** |

---

## 3. Continuous & Live-JAR Gate Details (`2223b8294`)

All Spark suites executed strictly sequentially on idle DGX Spark inside `taskset -c 1-9,11-19` (`>= 2` cores reserved).

### 3.1 Suite 1: `25/25` (`9.70 hr`, `5,495,696` Frames) Live-vs-Reference Spike Gate

| Metric | `f6d456dfc` (`22` recs) | `5b1a5f328` (`22` recs) | **`2223b8294` (Orig `22` recs)** | **`2223b8294` (All `25` recs)** |
|---|---:|---:|---:|---:|
| Captures / Frames / Hours | `22 / 4,723,851 / 8.37 hr` | `22 / 4,723,851 / 8.37 hr` | `22 / 4,723,851 / 8.37 hr` | `25 / 5,495,696 / 9.70 hr` |
| `total_anom_windows` | `5,633` | `5,599` | **`5,577`** (`-56` vs `f6d456dfc`, `-22` vs `5b1a5f328`) | **`6,405`** |
| `live_nan_count / ref_nan_count` | `0 / 0` | `0 / 0` | **`0 / 0`** | **`0 / 0`** |
| `unexplained_flips / lockups / top1` | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** | **`0 / 0 / 0`** |
| `stock_constraint_flips` | `48` | `48` | `48` | `48` |
| `unexplained_spikes` | `4` (`060149 E360`) | `4` (`060149 E360`) | `4` (`060149 E360`) | `4` (`060149 E360`) |
| `max_live_internal_stretch_mm` | `0.000560` | `0.000535` | **`0.000541`** | **`0.000541`** |

- **Cache & Runtime:** `24/25` `.ref.npz` cache HITs + `1` rebuilt (`rec_2026-11-28_232252.slimebin`, `195,081` frames, `78.8 s`, `stretch = 0.000000 mm`, `nans = 0`); `cacheWall = 79.345 s`, `scanWall = 200.254 s`, `totalWall = 280.382 s`.
- **Top-1..3 Continuous Outliers Audited (`5b1a5f328` / `2223b8294`, identical root causes):**
  1. `2026-11-23_095645` (`p95 = 142.9 deg`, `max = 180.0`, `71` anom): unmounted `rc = 0` + `wifi_stale` + `raw_imu_jump` (`28.3 s` `L_SHIN POS_CM 131.9 cm`).
  2. `2026-11-26_034031` (`p95 = 101.9 deg`, `max = 167.8`, `205` anom, `36` stock flips): unmounted `rc = 0` + `wifi_stale` + `36` `Constraint.kt` 180-deg twist branch cuts (`137.6 s` `R_THIGH->R_SHIN LOCAL_DEG 175.3 deg`).
  3. `2026-11-24_032604` (`p95 = 101.0 deg`, `max = 180.0`, `1,560` anom, `-29` vs `f6d456dfc` `1,589`): `strap_shift` (`rc = 2`, `3014.5 s` `UPPER_CHEST YAW_DEG 155.3 deg`) + `soft_tissue_dcs` + `gyro_drift`. (Highest single-window distance is `2026-11-27_065729` at `2203.4 s` `L_SHIN POS_CM 231.8 cm` `[rc_reset, wifi_stale]`.)

<details>
<summary>Per-Recording Continuous Spike Gate Metrics (All 25 Captures at 2223b8294)</summary>

| Recording | Frames | Dur (s) | Deg (`mean / p95 / max`) | ObsY (`m / p95`) | Pos mm (`mean / p95 / max`) | Stretch (`mm`) | Anom | Top-1 Window / Tag |
|---|---|---|---|---|---|---|---|---|
| `2026-11-23_095645` | `9,828` | `61.8` | `93.9 / 142.9 / 180.0` | `86.0 / 154.5` | `627.2 / 1233.8 / 1319.4` | `0.000282` | `71` | `28.3s L_SHIN POS_CM 131.9cm [wifi_stale,raw_imu_jump]` |
| `2026-11-23_095834` | `67,185` | `928.0` | `6.0 / 15.7 / 160.7` | `2.4 / 7.3` | `18.4 / 50.3 / 1101.8` | `0.000317` | `129` | `22.0s HIP->L_THIGH LOCAL_DEG 129.2d [rc_reset,wifi_stale]` (`stk=2`) |
| `2026-11-23_102938` | `46,617` | `660.5` | `7.4 / 10.5 / 180.0` | `5.5 / 9.5` | `27.0 / 65.6 / 1021.9` | `0.000321` | `138` | `9.7s L_SHIN POS_CM 102.2cm [rc_reset,yaw_slip]` |
| `2026-11-23_105837` | `76,799` | `475.2` | `2.4 / 8.0 / 21.2` | `3.0 / 8.9` | `9.7 / 26.3 / 125.0` | `0.000334` | `39` | `459.4s L_UPPER_ARM YAW_DEG 19.4d [gyro_drift]` |
| `2026-11-23_214714` | `106,245` | `649.0` | `1.5 / 7.0 / 27.2` | `2.0 / 6.3` | `8.5 / 17.6 / 223.5` | `0.000299` | `23` | `40.4s CHEST->WAIST LOCAL_DEG 23.5d [soft_tissue_dcs]` |
| `2026-11-23_230708` | `1,099,623` | `6825.1` | `12.9 / 73.4 / 180.0` | `3.8 / 9.8` | `68.2 / 471.7 / 1416.3` | `0.000389` | `838` | `4876.0s R_SHIN POS_CM 138.5cm [rc_reset,wifi_stale]` (`stk=10`) |
| `2026-11-24_032604` | `811,605` | `5033.1` | `27.2 / 101.0 / 180.0` | `6.4 / 21.4` | `182.2 / 621.9 / 1566.4` | `0.000366` | `1560` | `3014.5s UPPER_CHEST YAW_DEG 155.3d [strap_shift,dcs]` |
| `2026-11-25_020547` | `16,165` | `99.4` | `3.5 / 9.1 / 13.9` | `2.2 / 9.1` | `28.4 / 69.9 / 132.4` | `0.000320` | `10` | `52.9s R_SHIN POS_CM 12.2cm [soft_tissue_dcs,unmounted_rc0]` |
| `2026-11-25_025130` | `125,879` | `778.9` | `3.5 / 7.9 / 32.6` | `3.4 / 8.1` | `16.8 / 44.1 / 269.6` | `0.000333` | `136` | `537.0s L_SHIN POS_CM 27.0cm [low_obs_snr]` |
| `2026-11-25_031027` | `483,769` | `2977.5` | `6.0 / 17.5 / 22.6` | `2.3 / 7.6` | `34.6 / 101.3 / 222.6` | `0.000440` | `130` | `2851.5s WAIST->HIP LOCAL_DEG 32.4d [wifi_stale,non_upright]` |
| `2026-11-25_043013` | `37,774` | `232.6` | `2.7 / 5.6 / 16.2` | `1.9 / 4.9` | `13.3 / 28.9 / 74.3` | `0.000391` | `0` | `NONE` |
| `2026-11-25_072652` | `604,998` | `3730.3` | `4.1 / 9.6 / 167.7` | `3.9 / 9.4` | `23.8 / 77.8 / 1163.1` | `0.000541` | `874` | `3236.0s UCH->L_UA LOCAL_DEG 164.5d [soft_tissue_dcs]` |
| `2026-11-26_034031` | `34,810` | `215.3` | `41.1 / 101.9 / 167.8` | `9.0 / 42.9` | `188.0 / 408.6 / 867.1` | `0.000329` | `205` | `137.6s R_THIGH->R_SHIN LOCAL_DEG 175.3d [wifi_stale]` (`stk=36`) |
| `2026-11-26_231106` | `122,950` | `757.7` | `2.1 / 7.0 / 26.6` | `1.4 / 4.2` | `11.9 / 39.1 / 127.3` | `0.000354` | `104` | `557.5s CHEST TILT_DEG 21.8d [soft_tissue_dcs,non_upright]` |
| `2026-11-26_234658` | `39,212` | `243.4` | `8.5 / 34.1 / 39.1` | `10.7 / 34.6` | `33.0 / 75.6 / 179.1` | `0.000335` | `162` | `20.5s CHEST->WAIST LOCAL_DEG 45.7d [wifi_stale,low_obs_snr]` |
| `2026-11-27_003453` | `102,255` | `629.9` | `2.5 / 7.1 / 23.7` | `2.5 / 7.2` | `9.5 / 26.0 / 136.5` | `0.000365` | `21` | `207.4s L_SHIN SPIKE 13.4d/f [wifi_stale,raw_imu_jump]` |
| `2026-11-27_031059` | `159,028` | `982.6` | `3.9 / 14.2 / 29.4` | `4.1 / 14.0` | `22.2 / 68.2 / 162.7` | `0.000342` | `305` | `335.9s L_THIGH YAW_DEG 29.4d [wifi_stale,soft_tissue_dcs]` |
| `2026-11-27_065729` | `358,373` | `2227.2` | `8.3 / 16.9 / 180.0` | `2.3 / 9.1` | `67.7 / 134.9 / 2380.1` | `0.000364` | `222` | `2203.4s L_SHIN POS_CM 231.8cm [rc_reset,wifi_stale]` |
| `2026-11-28_060149` | `15,920` | `99.2` | `6.8 / 18.4 / 24.9` | `8.6 / 18.5` | `23.4 / 103.0 / 230.5` | `0.000293` | `100` | `50.5s L_SHIN POS_CM 23.1cm [soft_tissue_dcs]` (`4` `unexpSpk` at `43.67..45.82s E360`) |
| `2026-11-28_075537` | `158,843` | `987.0` | `2.8 / 9.6 / 16.7` | `3.2 / 9.7` | `7.4 / 27.4 / 144.0` | `0.000336` | `40` | `242.2s L_FOOT YAW_DEG 14.6d [gyro_drift]` |
| `2026-11-28_103616` | `58,895` | `366.7` | `8.9 / 29.9 / 38.4` | `8.4 / 31.2` | `22.4 / 55.1 / 325.1` | `0.000314` | `91` | `0.0s L_SHIN POS_CM 32.5cm [low_obs_snr]` |
| `2026-11-28_120851` | `187,078` | `1162.3` | `8.1 / 20.7 / 26.2` | `6.3 / 16.5` | `53.1 / 147.2 / 247.7` | `0.000315` | `379` | `12.6s HIP->R_THIGH LOCAL_DEG 36.8d [rc_reset,wifi_stale]` |
| `2026-11-28_232252` | `195,081` | `1208.3` | `9.1 / 29.7 / 53.6` | `7.4 / 30.9` | `32.4 / 96.4 / 210.1` | `0.000341` | `321` | `1075.3s CHEST->WAIST LOCAL_DEG 58.6d [rc_reset,hmd_discont]` |
| `2026-11-28_234953` | `207,618` | `1288.6` | `2.7 / 8.0 / 16.9` | `2.7 / 8.3` | `8.1 / 22.9 / 99.2` | `0.000347` | `42` | `273.8s HIP->R_THIGH LOCAL_DEG 22.1d [rc_reset,wifi_stale]` |
| `2026-11-29_004611` | `369,146` | `2287.5` | `17.0 / 75.1 / 156.2` | `1.9 / 5.7` | `111.4 / 615.3 / 1496.0` | `0.000346` | `465` | `5.5s R_SHIN POS_CM 147.7cm [rc_reset,hmd_discont]` |

</details>

### 3.2 Suite 2: `25`-Capture (`50`-Run, `1,616`-Event) Curated Etalon Gate (Track 1 ON & OFF)

| Configuration / Scope | Total (`P/W/F`) | `9T` (`P/W/F`) | `6T` (`P/W/F`) | `NON_UPRIGHT_PULL` | `STRAP_SLIP_OR_DRIFT` | `RESET_RESIDUAL_HIGH` | `POSE_INTEGRITY` | Slips / Recenters / NaNs | Max Stretch (`mm`) |
|---|---|---|---|---|---|---|---|---|---|
| `9fd1c1ca` (`shared12`, `352` ev) | `320 / 20 / 12` | - | - | `0` | `26` | - | `0` | `0 / 0 / 0` | - |
| `f6d456dfc` (`orig22`, `1150` ev) | `1064 / 42 / 44` | - | - | `0` | - | - | - | `0 / 0 / 0` | `<= 0.00030` |
| `5b1a5f328` ON (`orig22`, `1150` ev) | `997 / 63 / 90` | `498 / 29 / 48` | `499 / 34 / 42` | `55` (`29 + 26`) | `6` | `2` | `83682` (`034031`) | `0 / 0 / 0` | `0.00027` |
| **`2223b8294` ON (`25` caps, `1616` ev)** | **`1433 / 67 / 116`** | `716 / 32 / 60` | `717 / 35 / 56` | **`65` (`34 + 31`)** | `6` | `3` | `69620` (`034031`) | **`0 / 0 / 0`** | **`0.000292`** |
| `2223b8294` ON (`shared12`, `352` ev) | `294 / 17 / 41` | `148 / 8 / 20` | `146 / 9 / 21` | `46` (`24 + 22`) | `6` | - | `0` | `0 / 0 / 0` | - |
| `2223b8294` ON (`orig22`, `1150` ev) | `992 / 60 / 98` | `497 / 27 / 51` | `495 / 33 / 47` | `55` (`29 + 26`) | `6` | - | `69620` | `0 / 0 / 0` | - |
| **`2223b8294` OFF (`25` caps, `1616` ev)** | **`1522 / 47 / 47`** | `760 / 24 / 24` | `762 / 23 / 23` | **`0`** | `6` | `3` | `69620` (`034031`) | **`0 / 0 / 0`** | **`0.000292`** |
| `2223b8294` OFF (`shared12`, `352` ev) | `324 / 16 / 12` | `162 / 8 / 6` | `162 / 8 / 6` | `0` | `6` | - | `0` | `0 / 0 / 0` | - |
| `2223b8294` OFF (`orig22`, `1150` ev) | `1059 / 44 / 47` | `530 / 21 / 24` | `529 / 23 / 23` | `0` | `6` | - | `69620` | `0 / 0 / 0` | - |

- **Why Track 1 ON triggers `NON_UPRIGHT_PULL = 65`:** Etalon's legacy `PAUSED_POSTURE` rule asserts `|dApp| <= 0.5 deg` during non-upright holds, which flags `SeatedLyingDriftEstimator`'s intended `0.2..6.1 deg` pre-compensation on real-IMU captures. With Track 1 toggled OFF (`-Dprobe.seated=false`), `NON_UPRIGHT_PULL` drops to **`0`** across all `25` captures, and `shared12` improves `+4 PASS` over `baseline_9fd1c1ca.json` (`320 -> 324`, `STRAP_SLIP_OR_DRIFT 26 -> 6`).
- **Exact `5b1a5f328 -> 2223b8294` Etalon Deltas (`orig22` `997/63/90 -> 992/60/98` ON):**
  - `230708 [6T] E089 calib_automount` (`PASS -> FAIL`, `4.68 -> 5.02 deg`): caused by `3cd189d6d` batch `ContinuousMountingCalibrator` update (which simultaneously improved `Suite5ModuleB` Ski Pose torso MAE on `060149`, `074153`, and `105837`).
  - `f211b3fc1` aligned limb `svfConf` ramp start with `MIN_EDGE_INFO` (`250 -> 180`), turning `031059 [9T] E309` `FAIL -> PASS` (`maxTgtDelta 3.591 -> 0.000 deg`) while nudging borderline edges on `230708 [6T] E106` (`quietRShinTgt 0.069 -> 0.588 deg`), `231106` (`E205/E221 vsSeg0 4.21 -> 4.59 cm`, `E220/E224 maxTgtDelta +0.6..0.7 deg`), and `065729 E333` (`0.000 -> 0.915 deg`).
  - `shared3` (`232252`, `234953`, `004611`) matched `f211b3fc1` identically (`0` improvements, `0` regressions).

### 3.3 Suite 3 & Suite 4: `27`-Clip `120 Hz` CMU MoCap SIL & Full-Pipeline Athletic Stress (`2223b8294`)

- **Suite 3 (`27/27` CMU SIL, `--full --target raw`, `8.07 s`):** `27 / 27 PASS` across all `8` regimes (`A`, `A_warm`, `A_rc`, `B`, `B_warm`, `B_rc`, `C`, `C_warm`), `100.00%` exact passthrough, `0.000% > 1.5 deg`, `0.000 deg` RMSE, `0.00 deg` worst, `0.000 ms` lag, `0.00 deg` reset max (`A_rc`, `B_rc`), `0.000 mm` stretch.
- **Suite 4 (`81`-Run Full-Pipeline CMU Athletic Stress Pass, `27` clips x `A/B/C`, `11.18 s`):**

| Metric / Subsystem | Regime A (Ideal Rigid) | Regime B (HW Corrupt + Skew) | Regime C (HW + `6-10 Hz` Wobble) |
|---|---|---|---|
| Operational / NaNs / Max Stretch (`mm`) | `27/27` / `0` / `0.000169` | `27/27` / `0` / `0.000176` | `27/27` / `0` / `0.000170` |
| `SessionShiftDetector` (`det / eval / >=22s / max`) | `1 / 2 / 2/4 / 24.64 deg` | `1 / 2 / 2/4 / 25.87 deg` | `2 / 2 / 2/4 / 26.58 deg` |
| `LiveSwapMonitor` (`active / ready>=400 / maxSnrLr`) | `0 / 10 / 0.00` | `0 / 10 / 0.00` | `0 / 10 / 0.00` |
| `SeatedLyingDrift` (`actRuns / actTicks / blk5 / appDeg`) | `14 / 8285/38594 / 0 / 0.000` | `14 / 8285/38594 / 0 / 0.000` | `14 / 8225/38594 / 0 / 0.000` |
| `AutoHeading` (`maxYaw / meanRms / maxEnd / cycles`) | `1.101 / 0.005 / 0.375 / 19` | `0.000 / 0.000 / 0.000 / 19` | `0.973 / 0.005 / 0.312 / 19` |
| `OnlineMounting` (`active / maxOff / maxAcc`) | `0 / 0.000 deg / 4.20 s` | `0 / 0.000 deg / 4.22 s` | `0 / 0.000 deg / 4.15 s` |
| `TrackerPos` (`meanGreen / slips / meanUpd`) | `0.56 / 0 / 808.1` | `0.48 / 0 / 809.7` | `0.52 / 0 / 799.1` |
| `HighDisturbance` (`dampRuns / dampTicks / minW`) | `27 / 26088 / 0.0250` | `27 / 26369 / 0.0250` | `27 / 26348 / 0.0250` |
| `AnalyticalSpine` (`activeTicks / maxDelta`) | `38594 / 76.28 deg` | `38594 / 77.44 deg` | `38594 / 78.06 deg` |

- **Athletic Safety & Diagnostics:** Blocking safety passed `81/81` (`0` crashes, `0` NaNs across `54` bones, `<= 0.000176 mm` stretch). `LiveSwapMonitor` (`0/81`), `SeatedLyingDrift` (`blk5 = 0`, `0.000 deg` applied even on breakdance `85_10`, kicks `135_04`, falls `85_07/85_15`, stools `13_01/13_04`), and `OnlineMounting` (`0.000 deg`) had zero false activations. `AnalyticalSmoothSpine` absorbed `85_15` (`78.1 deg` delta) at `<= 0.000130 mm` stretch, and `HighDisturbanceTrackerFilter` damped cold athletic excursions (`minW = 0.0250`). Two non-blocking `SessionShiftDetector` diagnostics appeared on `>= 22 s` clips (`13_04` stepstool sit `24.64 / 25.87 / 26.58 deg:loc_hinge` in A/B/C; `142_01` Regime C wobble `18.5 deg:yr_hinge` vs `15.1` A / `14.4` B; `144_05` and `13_29` clean `0.0d`).

### 3.4 Suite 5.1 (Track 1 `26/26`) & Suite 5.2 (Track 2 Modules A/B/C) at `2223b8294`

- **Track 1 Live-JAR (`26/26` runs, `228.5 s` wall):**
  - Global invariants: `jar_git_hash = "2223b829"`, `nan_count = 0`, `max_bone_stretch_mm = 0.000160..0.000275 mm` (`<= 0.0003 mm`), `final_n_green = 8/8` on `25/26` (`b_065729_align_sidelie = 7/8`, identical to baseline), `C^0` sit-to-stand handoffs `maxStep <= 0.0501 deg` (`e_031027_*` `24.1/74.3 deg` jumps occur solely at the explicit `e5` manual `onYawReset`).
  - Clean `a_*` (`6/6`): `a_032604_clean sit56` `0.31/5.33/10.82 deg` (at `5b1a5f328`/`a39a73fc8`, `armMax = 8.45 deg` `-55%` vs `18.92 deg` in `ec4699bb3`), `a_120851_clean` `0.000/1.687 deg`, `a_230708_clean sit_45m` `0.08/2.83/4.20 deg`, `a_031027_clean sit2` `1.18/8.05/10.01 deg` (real IMU crystal bias).
  - Injected `b_*` (`10/10`): `vecRMSE = 1.272..2.550 dpm` (within `<= 0.001 dpm` of `5b1a5f328` across all `10` runs).
  - Walk->Sit `c_*` (`3/3`): `c_032604_walk50 sit56` `0.267/0.650/0.681 deg`, `c_072652_walk50` `b_pcb` norms `[2.077, 0.913..1.460] dpm`, `c_230708_walk50 sit_45m` `0.051/0.370/0.641 deg`.
  - Slow Turn `d_*` (`4/4`): STFT veto active (`24, 4, 9, 3` vetoes), `turn_120` `diffErr med/p90/max` = `0.575/1.568/2.748 deg` (`031027_lin`), `0.561/1.036/2.390 deg` (`031027_mj`), `0.000/0.884/0.973 deg` (`072652_lin`), `0.000/0.512/0.973 deg` (`072652_mj`).
  - VR Edge Cases `e_*` (`3/3`): `vecRMSE 1.341 / 2.159 / 3.361 dpm`; HMD outage preserved `blk2`, `2x 45 deg` recenter left `b_pcb` and `appliedSeatedDeg` bitwise invariant, disabled-arm isolation clean, pause froze all accumulators, `onYawReset` preserved `b_pcb`.
- **Track 2 Live-JAR Suites (`2223b8294`):**
  - **`Suite5Confirm80036722`:** `Straight-Walk-9` `SessionShiftDetector` **`0 / 9 (0.0% FPR)`** (`075537 = 14.30 deg`, `+1.70 deg` margin; `060149 = 11.94 deg`; `103616_walk = 2.98 deg`; `120851_walk = 6.61 deg`). `105837` `BlindTrackerAutoId` `6/6, 7/7, 9/9`. `103616` `p_hand` XYZ fallback: `valid = true`, `L_UA = 3.83 deg`, `R_UA = 4.33 deg` on both `ctrl_clean` and `optical_ht_noisy_jumps_badrot` (shifted from `1.33 deg` at `5b1a5f328` after `3cd189d6d` StandLock alignment while staying identical under optical noise). Live E2E `6/6` GREEN.
  - **`Suite5ModuleB` (`IkHeadingManager.handleMountingAction`, `N = 26`):** **`26 / 26 (100.0%)` `valid = true`**, **`26 / 26` GREEN at Apply (`8/8`, `6/6`, `5/5`)**, `26/26` `all_verifying`, `26/26` `all_warm_trusted`, `26/26` `reload_warm_started`, `26/26` `reload_reset_n_green == active`, `26/26` `ssd_reset_clean`, `max_stretch = 0.000157 mm` (Mod A E2E `0.000151 mm`). Ski Pose torso MAE improved (`3cd189d6d`): `060149` `4.37 -> 1.54 deg`, `074153` `4.87 -> 3.11 deg`, `105837` `2.15 -> 1.87 deg`. (Observation: row 19 `231106 9T cold_prior` had `apply = 8/8`, `reload_reset = 8/8`, `post_n_green = 7/8`; `231106_stand4s` row 20 had `post_n_green = 8/8`.)
  - **`Suite5ModuleC` (`SessionShiftDetector @ 16.0 deg`):** `C1`: `6` clean baselines + `231106 REAL_SHIFT` (`15.07 deg`) `det = false`; `3` unclipped non-clean windows fire as expected (`103616 32.41 deg`, `031059 24.86 deg`, `120851 18.92 deg`). `C2` (`72` coupled translations `+-3..10 cm`): **`0 / 48 (0.0% FPR)`** on the `6` clean walks (`24/72` on `3` unclipped windows). `C3` (`N = 1,800` twists): full-corpus `shift_16` counts match `5b1a5f328` (`+-5 deg: 125/360 = 34.7%`, `+-10 deg: 167/360 = 46.4%`, `+-15 deg: 233/360 = 64.7%`, `+-18 deg: 268/360 = 74.4%`, `+-25 deg: 288/360 = 80.0%`; note the clean-baseline capture curve at `c622946bc` excluding the `3` pre-firing non-clean windows was `2.8% / 20.6% / 45.0% / 58.6% / 67.2%`). `C4`: `clean_walk 1/4` (`031059_straight2`), `walk_twist 205/600`, `120851_mounted 0/2`, `clean_ua_exclusion 0/2`.
  - **`Suite5ModuleA` (`FirstTimeSetupCalibrator`, Auto-ID, Swap, Proportions v2, Live E2E):** `BlindTrackerAutoId` **`84 / 84`** (`ok = true`) across `6T/7T/9T`. Batch Swap (`N = 108`): clean FP **`0 / 18 (0.0%)`**, swapped exact `80 / 90` (`HIP<->CHEST 18/18`, `L_TH<->R_TH 17/18`, `L_SH<->R_SH 17/18`, `WAIST<->CHEST 14/18`, `L_UA<->R_UA 14/18`). `LiveSwapMonitor` (`N = 54`): clean FP **`0 / 9 (0.0%)`**, **`45 / 45 (100.0%)`** swapped live exact. `Proportions v2` (`N = 10`): `9 / 10` (`ok = true`), `9 / 9` floor-invariance (`delta_uleg = 0.0000 cm`, `delta_lleg = 0.0000 cm`). `Live E2E` (`N = 33`): **`32 / 33`** `stop_ok = true` & `apply_all_green = true` (`23/24` clean/unassigned with expected `031059 [0..120]` shallow squat gate; `5/5` `L_TH<->R_TH` and `4/4` `L_SH<->R_SH` swap recoveries pass).

---

## 4. Deep Runtime Optimizations, Concurrency & Hardening Fixes (`a39a73fc8 -> 5b1a5f328`)

### 4.1 Measured Runtime & Allocation Wins

| Benchmark / Path | BEFORE (`a39a73fc8` / `f6d456dfc`) | AFTER (`5b1a5f328`) | Fix Mechanism |
|---|---|---|---|
| **`BlindTrackerAutoId.LiveSwapMonitor` 200 Hz Stall** (`IkHotPathBench`, `400` ticks) | `avg = 14.328 ms`, `p99 = 63.040 ms`, `max = 68.528 ms`, **`97/400 > 5 ms`** | **`avg = 0.005 ms`**, `p50 = 0.001 ms`, `p99 = 0.098 ms`, **`max = 0.164 ms`**, **`0/400 > 1 ms`** (`417x` lower max stall) | Split `@Synchronized this` into `ringLock` (`~14 us` `System.arraycopy` `ring* -> eval*`) + `evalLock`; added `@Volatile stateGen`/`ringSeq`/`count`/`motionCount`/`isDismissed` for epoch-checked alert commits |
| **`AutoHeadingRecovery` `ringLock` Contention (`BenchE1` `C3`)** | `preUpdatePose`: `p99 = 12.700 us`, `max = 479.000 us`; `B2/B3/B4` max `248.8 / 241.1 / 339.9 us` | **`preUpdatePose p99 = 5.300 us` (`-58%`)**, `max = 294.000 us`; `B2/B3/B4` max **`32.4 / 30.2 / 53.5 us`** (`6.4x - 8.0x` lower max) | Enforced `inferScratchLock -> ringLock -> applyStateLock`; exited `ringLock` before `model.infer`, `buildFactorGraphSvf4Result`, `hasSidewaysGazeInWindow`, `fuseSvf4AndTinyOri`, and `feedSvfAnchors`; added `OnlineTrackerPositionEstimator.copyHeadingSnapshot` (`headingSnapshotLock`), `@Volatile` scalars, `applyStateLock`, and `hmdStabilizing` gate |
| **`SeatedLyingDriftEstimator` `blk5` (`BenchE1` Part A, 9 IMUs)** | `A1`: `avg 235.176`, `p95 291.310`, `p99 328.735`, `max 342.700 us`; `A2`: `avg 159.308`, `p99 243.568`, `max 251.800 us`; `A3`: `avg 159.094`, `max 224.800 us`; `A4`: `avg 199.067`, `max 221.100 us` | **`A1`**: `avg 20.747`, `p95 29.055`, `p99 38.400`, `max 88.200 us` (`11.3x` avg); **`A2`**: `avg 2.796`, `p99 11.006`, `max 45.100 us` (`57x` avg); **`A3`**: `avg 17.694`, `max 67.700 us`; **`A4`**: `avg 23.093`, `max 25.500 us` (`0.00 B/tick` alloc) | Per-slot stagger `(k * 14) % 125` (`staggerBlocks = true`), `blkExpectedSamples[k]` variance scale, zero-alloc `hip5sAccSqRing`/`hip5sFreshRing`, early STFT gate `abs(wyBlkMean) > 2.0 dpm`, `slotFreshThisTick[k]` gate, `!pausedForCalibration` telemetry guard |
| **Early `50 Hz` Decimation Skips (`SessionShiftDetector` / `OnlineMountingEstimator`)** | `SessionShift`: `0.327 us`, `256.0 B/tick`; `OnlineMounting`: `0.571 us`, `592.4 B/tick` | **`0.080 us, 0.0 B/tick`** (`200 Hz` avg `85.4 B`, `-67%`); **`0.101 us, 0.0 B/tick`** (`200 Hz` avg `197.5 B`, `-67%`) | Checked `rawDt < MIN_DT_S` / `DT_STEP_MIN_S` before calling `@JvmInline value class` `Quaternion`/`Vector3` tracker getters (`C1` `preUpdatePose` alloc `2210.56 -> 1554.46 B/tick`, `-30%`; `IkHeadingManager` `4037.7 -> 3381.6 B/tick`; `C2` seated `1260.32 -> 964.35 B/tick`) |
| **50k Soak (`PerformanceAndLeakSoakTest`)** | `f6d456dfc`: `21.529 us/tick`; `a39a73fc8`: `20.981 us/tick`, `+0.01 MB` | **`21.518 us/tick`** baseline (`+0.01 MB`, `0.000000 mm`), **`25.910 us/tick`** active-reset (`p95 = 41.5`, `p99 = 45.2 us`, `+0.00 MB`) | Preserved baseline short-circuit (`0.037 us/tick`) while verifying full active-reset path (`54,658` SVF updates `< 30 us` budget) |

### 4.2 Bug-Hunt, Memory-Leak, Lifecycle & Electron GUI Fixes

- **`NaN` / `Inf` / Zero-Quaternion / Cholesky Guards:**
  - `IkMath.solveSpdCholeskyInPlace` (`IkMath.kt`): added `.isFinite()` checks across `aFlat`, `b`, Cholesky diagonal `d`, `lIi`, `lJi`, `yI`, and `xI`, zeroing `xOut` and returning `false` on failure.
  - `OnlineTrackerPositionEstimator.kt`, `AnalyticalSmoothSpine.kt`, `HighDisturbanceTrackerFilter.kt`, `SeatedLyingDriftEstimator.kt`, `AutoHeadingRecovery.kt`, `AutoHeadingOriKotlinNet.kt`, and `HmdRecenterGuard.kt`: validated `.isFinite()` and `norm > 1e-12` before mutating IIR/filter states or applying `Bone.setRotationRaw`.
- **Memory Leaks, Lifecycle & Sideband Server:**
  - `FirstTimeSetupCalibrator.kt` (`~13.3 MiB`) and `PhysicsProportionsCalibrator.kt` (`~12.3 MiB`): wrapped `stopAndSolve()` in `try/finally` to release multi-MB SoA capture buffers.
  - `IkHeadingManager.kt`: cancelled proportions on `shutdown()`, cancelled `!firstTimeSetup.isIdle` (including retained `SOLVED` buffers) on competing wizard start, guarded `if (autoHeading.enabled != cfg.autoHeadingEnabled)` in `applyConfigToModules`, and removed redundant pre-`init` `buildSnapshot()`.
  - `HumanSkeleton.kt`: wired `clearTrackersMounting` -> `ikHeadingManager.onMountingReset()`.
  - `IkSidebandServer.kt`: added `!n.isNull` JSON checks (`optBool`/`optText`) across all `10` `/api/ik/config` fields, `CALIBRATION_DISPATCH_TIMEOUT_MS = 15000L` -> HTTP `504`, `trySendError`, and `ex.close()` in `finally`.
- **Electron GUI & Cross-Platform (`gui/`):**
  - `FirstTimeSetupPage.tsx`: fixed asset URL to `./images/first_time_setup_robot.gif`, checked `setupAction('cancel')` errors, restored Step 4 review on `SOLVED` re-entry, added `mountedRef`, `fmtNum`/`fmtSignedNum`, and `aria-current="step"` / `aria-pressed` / `aria-expanded`.
  - `smart-tracking.ts`, `SmartTrackingSettingsModal.tsx`, `translation.ftl`, `Navbar.tsx`, `Sidebar.tsx`: fixed `probeAbort` race, added `15,000 ms` `AbortController` timeout + backend error parsing, disabled controls when `available === false`, replaced non-ASCII `U+00B7` with `|`, prevented `393 px` mobile navbar clipping, and made `Sidebar` `inert`/`aria-hidden`/`invisible` with scrollable non-blocking `PreviewAlerts`.

---

## 5. Independent PR Review Findings, Post-Review Fixes (`2223b8294`) & Open Notes

### 5.1 Five-Lens Executive Scorecard (at `2223b8294`)

| Lens | Initial (`f211b3fc1`) | Final (`2223b8294`) | Summary |
|---|---|---|---|
| **L1. Coordinate Frames & Geometry** | `FIX NEEDED` (`3` bugs) | **`PASS`** | Fixed `8T+` `chestTrackerBone` clobber (`AnalyticalSmoothSpine.kt`), zenith up-pitch `-r[5] > 0.0` 180-deg flip (`OnlineMountingEstimator`, `BlindTrackerAutoId`, `SessionShiftDetector`), and Frobenius `s*s + c*c < 1e-12 -> 0.0` guards (`OnlineMountingEstimator`, `SeatedLyingDriftEstimator`, `ContinuousMountingCalibrator`). Stock `Constraint.kt` 180-deg twist cut remains `ACCEPTED`. |
| **L2. Signal Processing & Control** | `FIX NEEDED` | **Fixed `L2.8` bug; open architectural notes** | Fixed `fuseSvf4AndTinyOri` `CHEST(2)` room consensus fallback (`AutoHeadingRecovery.kt:723-725`) while keeping HIP-bridged `chInfo == 0.0` (`L587`). See Section 5.2 for Track 1 control-theory trade-offs (`L2.2`, `L2.3`, `L2.8`). |
| **L3. Real-Time `200 Hz` Runtime & Outliers** | `ACCEPTED` | **`ACCEPTED`** | Top-1..3 hitches eliminated; soak passes within `< 30 us/tick`; `@JvmInline` value-class boundary boxing remains measured trade-off (`~1,554 B/tick` pre-pose). |
| **L4. Memory, Concurrency & Lifecycle** | `FIX NEEDED` (`1` bug) | **`PASS`** | Fixed `applyMounting == false` warm-start gate (`IkHeadingManager.kt:832-845`, `FirstTimeSetupCalibrator.kt:1125-1132`) so `loadWarmStartDoubleArrays` executes only when `applyMounting && hadMount` / `effectiveProp.mountingAvailable`. |
| **L5. Verification, GUI, API 26 & Build** | `FIX NEEDED` | **`PASS` (Spark gate completed at `2223b8294`)** | Fixed Android R8 `-keep class dev.slimevr.tracking.processor.ik.IkHeadingConfig { *; }` (`server/android/proguard-rules.pro:57`), `@JvmOverloads` public APIs, `5` strengthened regression tests (`2223b8294`), and re-ran all Spark gates directly on `2223b8294`. |

### 5.2 Remaining Non-Blocking Observations & Future Architectural Follow-Ups

1. **Control-Theory Follow-Ups (`L2.2`, `L2.3`, `L2.8`, detailed in [CONTROL_THEORY_HEADING_BIAS_RESEARCH.md](./CONTROL_THEORY_HEADING_BIAS_RESEARCH.md)):**
   - **`5 s` Boxcar Respiration Leakage (`L2.2`):** `SeatedLyingDriftEstimator`'s `5 s` boxcar (`125` samples @ `25 Hz`) has frequency response `|sinc(5 * pi * f)|` that leaks `~21.2%` (`-13.5 dB`) at `0.30 Hz` breathing (`a_032604_clean sit56` armMax `= 8.45 deg`; `d_031027_slowturn sit_post` shifted `4.05/7.81 -> 11.56/11.96 deg` under staggered phasing). Migrating to a `10-15 s` Hann window + redescending Cauchy IRLS suppresses `0.2-0.4 Hz` below `-31 dB`.
   - **Double-Shrinkage & Upright `HOLD` Blind Spot (`L2.3`):** `evalShrinkageLocked` applies a second garrote deadband on top of Ridge prior (`SIGMA_PRIOR_PCB_DPM = 2.5`), suppressing real `CHEST` drift (`1.45-1.87 dpm` in `232252`), while upright quiet standing (`HOLD`, `~33%` of sessions) skips `stepSeatedDriftAndApply`. Unifying into a `5x5` downstream ESKF (`[theta, b_pcb, d_walk]`) + Brink PSKF + Winsorized CUSUM + output-only Spike-and-Slab is Rank 1 recommended future work.
   - **Torso `svfConf` `1.45x` Step (`L2.8`):** `AutoHeadingRecovery.kt:1387` multiplies torso `eInfo * 1.45` at `MIN_EDGE_INFO = 180.0`, producing a `0 -> 0.80` `svfConf` step (established pre-`f211b3fc1`); smoothing over `[180..281.25]` like leg slots is a clean future refinement.
2. **Etalon `PAUSED_POSTURE` Policy:** Decide whether Etalon's legacy `|dApp| <= 0.5 deg` non-upright assertion should exempt Track 1 (`65` `NON_UPRIGHT_PULL` flags ON vs `0` OFF).
3. **CMU Athletic `SessionShiftDetector` Diagnostics (`Suite 4`):** On `>= 22 s` athletic clips, `13_04` (stepstool sit) fired `24.6..26.6 deg:loc_hinge` and `142_01` Regime C (walk + wobble) fired `18.5 deg:yr_hinge` (`15.1 / 14.4 deg` in A/B).
4. **Build & Runtime Minor Cleanup (`L3.3`, `L5.3`, `L5.5`):** `server/desktop/build.gradle.kts:97-113` `generateBuildConfig` does not declare `.git/HEAD` as an input (always use `--rerun-tasks` for release `shadowJar` until fixed); `IkHeadingManager.buildSnapshot()` (`L1057`) can switch to lock-free `getLatestSeatedDriftTelemetry()`; `FirstTimeSetupPage.tsx` and `SmartTrackingSettingsModal.tsx` retain some hardcoded English labels (zero missing `translation.ftl` keys).

---

## 6. Visual Dashboards & Permanent Research Links

> **Dashboard Scope Note:** The four dark-theme visual dashboards below were rendered and QA-verified on the `5b1a5f328` pre-promotion audit snapshot (`22/22` `8.37-hr` spike gate, `26/26` Track 1, Track 2 Modules A/B/C, and `BenchE1`/`IkHotPathBench`/`50k` soak rescues). All final promotion numbers at `2223b8294` (`25/25` `9.70-hr` spike gate, `25`-cap Etalon, `27/27` CMU SIL, `81/81` CMU Athletic, Track 1/2 suites, and `678/678` JUnit) are tabulated in Sections 2-3 above.

### 6.1 Track 1 Seated & Lying 3D PCB Drift Recovery (`5b1a5f328`)
![Track 1 Seated and Lying 3D PCB Drift Dashboard](../viz_track1_seated_drift.png)

### 6.2 Real-Time `200 Hz` Latency Collapse & Forensic Bug Rescues (`a39a73fc8 -> 5b1a5f328`)
![200 Hz Pose-Loop Latency and Forensic Bug Rescues Dashboard](../viz_bugs_and_latency.png)

### 6.3 Track 2 SessionShiftDetector & Unified Onboarding (`5b1a5f328`)
![Track 2 SessionShiftDetector and Onboarding Dashboard](../viz_track2_onboarding_shift.png)

### 6.4 `8.37-hr` (`22/22`) Continuous Live-vs-Reference Spike Gate (`f6d456dfc -> 5b1a5f328`)
![Continuous Spike Gate Dashboard](../viz_corpus_spike_gate.png)

### 6.5 Related Permanent Studies
- [CONTROL_THEORY_HEADING_BIAS_RESEARCH.md](./CONTROL_THEORY_HEADING_BIAS_RESEARCH.md) - Unified ESKF/PSKF, directional forgetting, Winsorized CUSUM, and `10-15 s` Hann + Cauchy design roadmap.
- [SEATED_LYING_DRIFT_SUBSPACE_STUDY.md](./SEATED_LYING_DRIFT_SUBSPACE_STUDY.md) - Foundational Track 1 empirical subspace & respiration study.
- [UX_ONBOARDING_RECOVERABILITY_STUDY.md](./UX_ONBOARDING_RECOVERABILITY_STUDY.md) - Foundational Track 2 onboarding, `anat_cold` priors, and `SessionShiftDetector` study.
- [ARM_CONTROLLER_HANDTRACK_MOUNTING_103616.md](./ARM_CONTROLLER_HANDTRACK_MOUNTING_103616.md) - `103616` `p_hand` XYZ arm-mounting fallback study.
