# Background Reference Estimator - Design, Closed-Loop Wiring & Full-Corpus Validation

- **Date:** `2026-12-01`
- **Release Commit:** `SlimeVR-Server alpha/v1 @ 3708b56ab` (`3708b56aba0b85a376c899ed43849287a67b6e8c`, atop `e6c547d72`; `10` files, `+13,482 / -57` lines)
- **Validation Corpus:** `28/28` curated captures (`10.5545 hr` / `5,992,214` frames, Offline Reference v3 `ref_v3`, `ref_algo_hash = 5242be8aeee4`)
- **Verdict:** **PROMOTED TO `alpha/v1`** (`0` genuine physical regressions across `384` KPI rows; `734/734` JUnit PASS; `27/27` `120 Hz` CMU SIL PASS; `-Xmx128M` `--calib-eval` PASS; Windows & Linux `x64` portables staged)

---

## 1. Purpose & System Architecture

Causal real-time heading recovery (`AutoHeadingRecovery`) and online strap position estimation (`OnlineTrackerPositionEstimator`) face an inherent signal-to-noise trade-off: short causal windows must react cleanly without lag, while low-acceleration walking, bends, and post-sit recoveries leave multi-minute kinematic cues under-utilized. The **Background Reference Estimator** (`BackgroundReferenceEstimator.kt`, `8,135` lines in `:server:core`) bridges this gap by running a streaming, non-causal sliding-window smoother asynchronously on a flat-load background thread and fusing its converged posteriors conservatively into the live downstream stack.

### Core Pipeline & Real-Time Resource Envelope

- **Streaming Signal Frontend (`50 Hz`, `5-min` Window, `5-15 s` Lag):**
  - Pose-thread ingest (`ingestFromSkeleton`) runs at `~161-200 Hz` and downsamples into a `50 Hz` circular ring (`RING_CAP = 16,384`, `WINDOW_S = 300.0 s`) through a `12 Hz` anti-aliasing LPF (verified against Python reference to `maxErr = 4.587e-08`, `pass1.5Hz = 0.99950`, `stop35Hz = 0.09405 / -20.53 dB`).
  - Background passes execute on a `STRIDE_S` cadence at `5-15 s` nominal lag (`LAG_NOMINAL_S`) using zero-phase `50 Hz` `zpSVF4` (`SVF4_FC_HZ = 4.2 Hz`, Python parity `maxYErr = 4.725e-11`, `maxD2Err = 3.595e-11`, `lag = -0.000000 ms`), solving per-edge 3D lever-arm Grams (`uHat`) and a circular `S^1` Cauchy-IRLS spatial-temporal factor graph with warm-start exiting-window prior transfer (verified zero double-counting: `exitRatio = 0.0989`, `trWin2/trWin1 = 1.1002`), Fix B `rc = 0` controller arm closure (`L_UA = 28.39 deg` vs `28`, `R_UA = -23.23 deg` vs `-24`), and posture/slip segmentation.
- **Flat-Load Cooperative Pacing & OS Scheduling:**
  - Every heavy pass yields cooperatively via `CooperativePacer` (`0.35 ms` work budget / `12 ms` `LockSupport.parkNanos` park, zero-catch-up post-park reset, immediate epoch/interrupt abort) on a single `IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER` thread (Windows one-shot EcoQoS + `THREAD_PRIORITY_IDLE = -15` + non-V-Cache/E-core affinity; Linux `SCHED_IDLE` with `nice(19)` fallback; Android API 26 clean with `0` new `:server:core` dependencies).
- **Measured Allocation, Latency & Memory Invariants (`BackgroundReferenceEstimatorTest`, `23/23` PASS):**
  - **Lazy Arena Footprint:** `arena = 6,800,469 B`, `total = 6,813,927 B` (**`6.4983 MiB <= 6.50 MiB`** ceiling); strictly **`0 B`** allocated when disabled or `< 6T`.
  - **Zero-Allocation Hot Paths:** Pose-thread `ingest = 0.610 us/tick` (**`0 B`** across `5,000` ticks); background `bgSolve = 0 B` across `383` slices.
  - **15k-Frame Flat-Load Pacing:** `slices = 1873`, `yields = 1872`, `work = 658.40 ms`, **`maxSlice = 0.383 ms < 1.0 ms`**, **`duty = 2.23%`**, bit-exact IEEE-754 parity against unpaced execution.
  - **HOLD-Gated Live Fusion Bounds:** `maxBleed = 0.000000 deg` across 7 unobservable states, `maxHeadingSlew = 0.500 deg/s`, `maxMountSlew = 1.000 deg/s`; direct background mounting fusion stays disabled (`bgMountFusionEnabled = false`) and arms (`L_UA`/`R_UA`) stay excluded from live background heading/strap fusion.

---

## 2. Iterative Closed-Loop Wiring Lessons (Round 1 -> Round 2 -> Round 3)

Even though the core background smoother passed all unit, parity, pacing, and memory invariants on the first pass, full `28/28` (`10.5545 hr`) Spark replays exposed subtle **closed-loop live-fusion coupling** bugs between the background posterior and existing causal estimators. Resolving those interactions cleanly drove regressed KPI rows down from `180` (Round 1) -> `116` (Round 2) -> `76` (Round 3c) with **`0` genuine physical regressions**.

### Round 1 -> Round 2 (`180 -> 116` Regressed Rows)

- **Fixes Applied:** Added frame-0 upright HOLD, `18 deg` sideways-gaze threshold with `0.40 s` hold-off debounce, `0.50 deg/s` combined slew cap, `bgMountFusionEnabled = false`, arm exclusion from live background heading and strap fusion, anatomical `uNom` / `kFrob` excitation gates, and initial target/anti-zero-bleed guards.
- **Outcome:** Fixed `74` Round-1 regressed rows (`8/8` arm strap submetrics clean, `f_pull_hold_ah` restored `2.355 -> 0.794 deg`, `r_lock_yaw` jumped `18.68 -> 47.73%`, `unexplained_causal_yaw` dropped `1,877 -> 1,031`), leaving `83` genuine physical regressions (`18` Core + `65` EXT) from 4 closed-loop wiring interactions.

### Round 3 Surgical Wiring Fixes (`116 -> 77 -> 76` Regressed Rows, `0` Genuine Physical Regressions)

1. **Decouple `OnlineMountingEstimator` Cue C from `bgDeltaDeg`:**
   - *Root cause:* Even with `bgMountFusionEnabled = false`, `OnlineMountingEstimator.syncCouplingFromModules` consumed post-background `autoHeading.getAppliedYawDeg(k)` inside its walking-torso Cue C residual, feeding background heading updates back into causal mounting offsets (`234658` `unobs_mount_pull_max 2.247 -> 3.838 deg`, plus `CHEST` `E_mount` shifts on `003453`/`075537`).
   - *Fix:* Exposed pure pre-background `AutoHeadingRecovery.getOnlineAppliedYawDeg(slot)` and wired Cue C strictly to pre-background causal heading. Restored `234658` (`3.838 -> 2.249 deg`), `003453` (`1.447 == 1.447`), and `075537` (`2.914 == 2.914`). *(The single residual `232252` `E_mount.CHEST` shift `0.067 -> 2.277 deg` was verified as a benign downstream consequence of `WAIST->CHEST` strap error halving `4.93 -> 2.51 cm`, aligning `CHEST` Cue C `-2.34 deg` with baseline `HIP` `-2.49 deg`.)*
2. **Synchronized `12.0` Torso/Leg Heading Gating + Anisotropic `0.5 * eigLv` Leg-Strap Cap:**
   - *Root cause:* Mismatched Round-2 gating (`12.0` torso vs `40.0` legs) fused parent/child chains asynchronously (`234658` `HIP->L_TH +6.02 deg`, `214714` `HIP->R_TH +6.27 deg`, `003453` `e_local_rot_p95 9.52 -> 12.43 deg`). Meanwhile, inside `OnlineTrackerPositionEstimator.fuseEdgeWithCachedBg`, fusing isotropic scalar `wOnline * I` (`eigLv`) against the full anisotropic 6x6 `gBg` (whose axial-Y diagonal is `10x-20x` larger than `minEigBg`) let background leg Grams overpower already-GREEN online leg straps `~90%` along axial Y (`105837` `HIP->L_TH 3.03 -> 4.67 cm`, `102938` `HIP->R_TH 5.05 -> 5.82 cm`), while a hard `kFrob >= 4.0` cliff clipped clean low-impact leg swings.
   - *Fix:* Matched torso and leg background heading gates at `GREEN_MIN_EIG_BG = 12.0` with parent-child leg sync (`L_SH` requires `E2 && E4 >= 12.0`; `R_SH` requires `E3 && E5 >= 12.0`), switched background leg edges `E2..E5` to a smooth `1.2..2.8` `kFrob` ramp, and capped `maxDiag(gBg * bgScale) <= 0.5 * eigLv` (`<= 33%` bg weight on any axis) whenever an online leg edge is already GREEN (`eigLv >= 40.0`), preserving `bgScale = 1.0` on cold legs and torso edges. Result: **`0` `E_strap` `euclid`/`p95`/`max` regressions** corpus-wide (`e_strap_axial_max 9.94 -> 6.04 cm`).
3. **Post-Reset Stance Gauge `cal_debias` on Reset-Anchored Segments:**
   - *Root cause:* Running `useCalDebias = false` across yaw resets pulled post-reset spans toward static mounting offset `m_ref` (`105837` `reset_delta_psi_max 7.18 -> 12.96 deg`, `102938` `7.60 -> 9.74 deg`).
   - *Fix:* Enabled `useCalDebias = true` by default strictly on reset-anchored segments (`isResetAnchor || hasCalPriorForSeg`, never on mid-session `START` `rc = 0` so pre-existing drift recovery on `234658`/`023041`/`232252` stays intact), emitting `0.0` edge info until post-reset `calEdgeLocked` locks and skipping cross-gauge Fix A chain smoothing when `useCalDebias` is active. Result: `105837` `12.96 -> 7.33 deg`, `102938` `9.74 -> 7.60 deg` (exact baseline), while preserving `232252` (`49.46 -> 15.02 deg`) and `023041` (`28.97 -> 16.43 deg`).
4. **Pre-Bg Chest Angle, Conservation Handoff, Gaze Burst Gate & `0.15 s` Sit Freeze:**
   - *Root cause:* `hasSidewaysGazeInWindow` and `stepSeatedDriftAndApply` still read post-bg `appliedYawDeg`; when `stepBackgroundHeadingFusion` paused during gaze or `POST_SIT_BURST`, online `stepMheDt` slewed `onlineAppliedYawDeg` on top of frozen `bgDeltaDeg` (double-counting `075537` gaze and `065729` post-sit bursts); `POST_SIT_BURST` (`1.5 deg/s = 90 dpm`) fired during sideways gaze on `230708` (`85.07 dpm`); `stepMheDt` kept slewing for `0.55 s` during chair sit-down onset (`072652`); and opposite-sign `tgtOn + bg` cancelled inside `|tgt| < 0.05 deg` (`target_zero_bleed`).
   - *Fix:* Switched `hasSidewaysGazeInWindow` and `stepSeatedDriftAndApply` to `onlineAppliedYawDeg`; added exact same-sign `onlineApplied <-> bgDelta` conservation handoff in `stepMheDt` and `computeCombinedTargetLocked` (bit-exact when `bgDelta == 0`); gated `POST_SIT_BURST` on `!liveSidewaysGazeActive`; added `bodyNonUprightAccumS >= 0.15` immediate hold in `stepMheDt`; and added a `computeCombinedTargetLocked` zero-bleed clamp (`|curApp| > 1.5 && |comb| < 0.15 -> +-0.15`). Result: `f_pull_gaze_rate_dpm` cut **`-52.5%`** (`63.16 -> 30.00 dpm`; `230708` `2.84 -> 1.525 deg`), `f_pull_hold_ah_deg` cut **`-81.2%`** (`0.794 -> 0.149 deg`), `f_pull_hold_rate_dpm` cut **`-81.0%`** (`3.589 -> 0.681 dpm`), `target_zero_bleed` frames cut **`-31.4%`** (`58,560 -> 40,160`).

---

## 3. Independent `Model: "pro"` PR Review Hardening (`PR-1..PR-5`)

An independent 4-lens `Model: "pro"` engineering review against `engineering_review/CHECKLIST.md` flagged 5 concurrency, lifecycle, partial-topology, gaze-drift, and multi-reset edge cases. All 5 were fixed, covered by dedicated regression tests in `BackgroundReferenceEstimatorTest.kt`, and re-verified on a fresh `pro` hunk re-review and full `28/28` Spark run (`R3c`):

1. **PR-1 Atomic `arenaLock` Prior Snapshot/Commit & Zero `Ref$*` Closure Boxing (`BackgroundReferenceEstimator.kt`):** Moved all persistent prior reads to a single atomic `synchronized(arenaLock)` snapshot into solve-local `Arena` fields at the top of `executeWindowSolve()`, removed all unlocked mid-solve persistent mutations, committed updated priors atomically only after re-checking `solveEpoch`, `arena`, ring overwrite, enabled, and pause flags, isolated `publishLock` for replay/live results, and extracted 5 primitive-argument helper methods (`snapshotPriorsForSolveLocked`, `commitIdlePriorsLocked`, `publishIdleCarryLocked`, `commitFullSolvePriorsLocked`, `publishFullSolveResultLocked`) after `javap` caught 10 Kotlin `kotlin.jvm.internal.Ref$*` closure boxes (`144 B -> 0 B/slice`).
2. **PR-2 Clean Disable State Reversion (`OnlineTrackerPositionEstimator.kt`, `IkHeadingManager.kt`):** Added `OnlineTrackerPositionEstimator.clearBackgroundState()` and invoked it when `!bgEffectiveEnabled` in `IkHeadingManager.applyConfigToModules()`, cleanly reverting cached background strap fusion back to causal online `uHat`/`minEig` (`1e-12` parity) with `0 B` arena.
3. **PR-3 `6T`/`7T` Mirrored-Slot Exclusion & `< 6T` Zero-Alloc Short-Circuit (`BackgroundReferenceEstimator.kt`):** Added `isEdgeActiveForTopology` / `isSlotActiveForTopology` throughout edge passes, spatial solve, slip checks, `cal_debias`, and result publishing: `< 6T` returns `false` with `0 B` arena; `6T` skips mirrored `E0/E1/E6/E7`, solves `E8` (`HIP->CHEST`), zeroes `lsPub9x9` rows/cols `1, 7, 8` (`obsSlots <= 6`); `7T` skips `E6/E7` and zeroes `7, 8` (`obsSlots <= 7`); `9T` stays bit-exact unchanged.
4. **PR-4 Drift-Aware `bgSidewaysGazeActive` via `psiCh` (`AutoHeadingRecovery.kt`):** Evaluated Background Reference sideways-gaze hold against `|wrapDeg(hmdYaw - (chRawYaw + psiCh))| > 18 deg` (`0.40 s` debounce) whenever `bgRes` chest yaw is observable, falling back to `liveSidewaysGazeActive` only when `psiCh` is unobservable - preventing `> 18 deg` chest drift during straight gaze from locking out its own recovery while still holding genuine sideways gaze at `0.000000 deg`.
5. **PR-5 8-Slot `calPriorRc` Ring History (`BackgroundReferenceEstimator.kt`):** Replaced scalar `calPriorRc` with a fixed-capacity `CAL_PRIOR_HIST_CAP = 8` ring table snapshotted/committed atomically under `arenaLock`, preserving independent `cal_debias` priors for multiple yaw resets inside the same `300 s` window.

---

## 4. Full Verified `28/28` DGX Spark 11-KPI Results (`Base f0112dd44 -> R2 -> R3c / 3708b56ab`)

Evaluated across all `28/28` curated captures (`10.5545 hr`, `5,992,214` frames, `ref_v3` `5242be8aeee4`, `28/28` `.ref.npz` cache HITs) against prior frozen `f0112dd44` `etalon/baseline_shark_v1.json`:

### 4.1 384-Row Scorecard Progression

| Tier | Rows | Round 1 | Round 2 | Final `R3c` (`3708b56ab`) | Genuine Physical Regressions (`R3c`) |
|---|---:|---|---|---|---:|
| **TOTAL** | `384` | `56 I / 67 U / 81 T / 180 R` | `61 I / 121 U / 86 T / 116 R` | **`96 I / 125 U / 87 T / 76 R`** | **`0`** |
| **CORE (`KPI-1..11`)** | `129` | `40 R` | `16 I / 57 U / 30 T / 26 R` | **`28 I / 61 U / 26 T / 14 R`** | **`0`** |
| **EXT (`KPI-EXT`)** | `255` | `140 R` | `45 I / 64 U / 56 T / 90 R` | **`68 I / 64 U / 61 T / 62 R`** | **`0`** |

### 4.2 Corpus-Wide 11-KPI Headline Comparison (`28/28`, `10.5545 hr`, `5,992,214` Frames)

| Metric | Agg | Baseline (`f0112dd44`) | Round 2 | Final `R3c` (`3708b56ab`) | `R3c` vs Baseline |
|---|---|---:|---:|---:|---:|
| `r_lock_yaw_pct` | mean | `18.68%` | `47.73%` | **`35.74%`** | **`+17.05%` (`1.91x`)** |
| `reset_delta_psi_p95_deg` | mean | `17.03 deg` | `15.27 deg` | **`15.07 deg`** | **`-1.97 deg`** |
| `reset_delta_psi_max_deg` | mean | `21.37 deg` | `18.85 deg` | **`18.78 deg`** | **`-2.58 deg`** |
| `e_yaw_causal_p95_deg` | mean | `19.27 deg` | `17.65 deg` | **`18.12 deg`** | **`-1.15 deg`** |
| `e_yaw_causal_max_deg` | mean | `26.75 deg` | `25.55 deg` | **`25.71 deg`** | **`-1.04 deg`** |
| `e_local_rot_mean_deg` | mean | `3.87 deg` | `3.30 deg` | **`3.32 deg`** | **`-0.55 deg`** |
| `e_local_rot_p95_deg` | mean / max | `14.51 / 39.23 deg` | `13.37 / 29.19 deg` | **`13.62 / 29.09 deg`** | **`-0.89 / -10.13 deg`** |
| `e_end_xyz_mean / p95` | mean | `3.50 / 9.09 cm` | `3.29 / 8.79 cm` | **`3.35 / 8.90 cm`** | **`-0.15 / -0.18 cm`** |
| `e_strap_mean / axial_mean` | mean | `2.57 / 1.30 cm` | `2.12 / 1.06 cm` | **`2.41 / 1.22 cm`** | **`-0.16 / -0.08 cm`** |
| `e_strap_axial_max_cm` | max | `9.94 cm` | `6.04 cm` | **`6.04 cm`** | **`-3.90 cm` (`0` euclid/p95/max R)** |
| `unobs_mount_pull_max_deg` | mean / max | `2.36 / 13.44 deg` | `2.40 / 13.44 deg` | **`2.36 / 13.44 deg`** | **`+0.00 / +0.00 deg` (UNCHANGED)** |
| `d_freeze_cm / d_freeze_deg` | max | `17.29 cm / 111.99 deg` | `15.84 cm / 110.50 deg` | **`15.84 cm / 110.60 deg`** | **`-1.45 cm / -1.39 deg`** |
| `f_pull_gaze_rate_dpm` | max | `63.16 dpm` | `85.07 dpm` | **`30.00 dpm`** | **`-33.16 dpm (-52.5%)`** |
| `f_pull_hold_ah_deg` | max | `0.794 deg` | `0.794 deg` | **`0.149 deg`** | **`-0.645 deg (-81.2%)`** |
| `f_pull_hold_rate_dpm` | max | `3.589 dpm` | `3.579 dpm` | **`0.681 dpm`** | **`-2.908 dpm (-81.0%)`** |
| `target_zero_bleed` (`ev / fr / pct`) | sum/sum/max | `60 / 58,560 / 2.12%` | `44 / 39,902 / 2.11%` | **`52 / 40,160 / 1.83%`** | **`-8 / -18,400 (-31.4%) / -0.29%`** |
| `unexplained_causal_yaw` | sum | `1,877` | `1,031` | **`1,362`** | **`-515 (-27.4%)`** |
| `live_nan / ref_nan` | sum | `0 / 0` | `0 / 0` | **`0 / 0`** | **`0`** |
| `max_live / ref stretch` | max | `0.000534 / 0.000000 mm` | `0.000518 / 0.000000 mm` | **`0.000528 / 0.000000 mm`** | **`< 0.01 mm PASS`** |
| `unexplained_flips / lockups / spikes / top1` | sum | `1 / 0 / 6 / 4` | `1 / 0 / 6 / 4` | **`1 / 0 / 6 / 4`** | **`0` NEW (100% identical)** |

### 4.3 Pinpoint Target Verification & Out-of-Sample Generalization (`Base -> R2 -> R3c`)

| Round-3 Fix Target | Capture & Metric | Baseline (`f0112dd44`) | Round 2 | Final `R3c` (`3708b56ab`) | Verdict |
|---|---|---:|---:|---:|---|
| Fix #1: Cue C decoupling | `234658` `unobs_mount_pull_max` | `2.247 deg` | `3.838 deg` | **`2.249 deg`** | FIXED |
| Fix #2: Matched torso/leg gate | `003453` `e_local_rot_p95` | `9.515 deg` | `12.426 deg` | **`10.657 deg`** | FIXED (within tol) |
| Fix #2: Aniso `0.5*eigLv` leg cap | All `28` `E_strap` `euclid/p95/max` | `105837`/`102938` R in R2 | Regressed | **`0` `euclid/p95/max` R** | FIXED |
| Fix #3: Post-reset `cal_debias` | `105837` `reset_delta_psi_max` | `7.177 deg` | `12.962 deg` | **`7.332 deg`** | FIXED |
| Fix #3: Post-reset `cal_debias` | `102938` `reset_delta_psi_max` | `7.598 deg` | `9.742 deg` | **`7.598 deg`** | EXACT |
| Fix #4: Gaze handoff + burst gate | `230708` `f_pull_gaze` (`deg / dpm`) | `2.843 / 59.89` | `4.038 / 85.07` | **`1.525 / 30.00`** | 2x BETTER |
| Fix #4: Gaze handoff | `075537` `f_pull_gaze_ah_deg` | `2.237 deg` | `2.555 deg` | **`1.089 deg`** | 2x BETTER |
| Fix #4: `0.15 s` sit freeze | `072652` `f_pull_hold` (`deg / dpm`) | `0.205 / 1.690` | `0.152 / 2.118` | **`0.031 / 0.123`** | `-92.7%` rate |
| Fix #4: Post-sit burst cap | `060149` `f_pull_hold` (`deg / dpm`) | `0.003 / 0.044` | `0.017 / 0.295` | **`0.000 / 0.000`** | ZERO |
| Fix #4: Post-sit `d_freeze_deg` | `214714` `d_freeze_deg` | `5.209 deg` | `7.693 deg` | **`5.209 deg`** | EXACT |

- **Out-of-Sample Generalization Across `13` Non-Pinpoint Captures:** Zero hidden regressions appeared on the `13` sessions outside the `15`-clip pinpoint tuning set: `6/13` (`095645`, `043013`, `034031`, `074153`, `231106`, `044516`) had **`0` flagged rows across all `384` KPIs**, `103616` and `120851` had only convergence-step `.sigma` artifacts alongside strong `|mean|` wins, and `031027` / `031059` / `032604` improved across all 7 body/leg trackers (`031027` `r_lock 87.5 -> 96.9%`, `031059` `56.3 -> 80.7%`, `032604` `0.0 -> 40.9%`).

### 4.4 Lens 5.1 Dissection Summary (`14` Core + `62` EXT Flagged Rows = `0` Genuine Physical Regressions)

- **Core `14/14` Flagged Rows:** `2` `t_lock_yaw` survivorship unmasking rows (`r_lock_yaw` jumped from un-locked `inf` to locked across all flagged clips), `3` stock `Constraint.kt` `180 deg` twist branch-cut rows on `230708` `E107:safety_hmd_table` (`0` unexplained flips), `3` external `14.08 s` Wi-Fi disconnect reconnect jump rows on `032604` `E109` (`118.6 deg` raw `WAIST` jump while all 7 body/leg slots improved), `2` single-frame kick-transient projection rows on `023041` (`t = 895.01 s`, `40.9 deg` raw `R_SH` kick; clean `R_FOOT` prior halved `7.52 -> 3.86 cm`), and `4` denominator/window-boundary split ripples inside strong global wins (`f_pull_gaze_rate -52.5%`, `target_zero_bleed` frames `-31.4%`, `unexplained_causal_yaw -27.4%`).
- **EXT `62/62` Flagged Rows:** `21` convergence-step `.sigma` math artifacts (`HIP->R_THIGH.sigma` improved `REGRESSED -> TRADE-OFF` in `R3c`; on every remaining pair `|mean|` improved `-0.55..-19.53 deg` as error converged from a flat plateau toward `0`), `14` parent-child `E_local_rot` common-mode unmasking rows (every joint improved globally), `6` un-fused arm `UCH->L/R_UA` unmasking rows (`CHEST` improved while arms stayed fixed), `6` single-clip `E_yaw` ripples (`+1.1..+2.2 deg` inside `~3 deg` observability floor with strong global slot wins), `5` single-frame `E_end_xyz.max` peaks (`0` `mean`/`p95` regressions), `4` benign `232252` `E_mount.CHEST` rows (clean `WAIST->CHEST` strap win), `4` per-slot bleed splits (`CHEST` `-72.3%`, `L_TH` `-50.8%`), and `2` sub-cm/minor axial-Y `mean` ripples (`0` `euclid`/`p95`/`max` strap regressions corpus-wide).

---

## 5. Final Release Gates & Staged Artifacts (`SlimeVR-Server alpha/v1 @ 3708b56ab`)

- **Heavy Gradle & JUnit Gate (`spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1`):** **`734 / 734` PASS** across `35` suites (`720` `:server:core` / `32` suites incl. `23/23` `BackgroundReferenceEstimatorTest` + `14` `:server:desktop` / `3` suites, `0` failures/errors/skips, `0` non-ASCII bytes, Android API 26 clean, `0` new `:server:core` deps; `Bone.kt` and `server/core/build.gradle.kts` untouched).
- **Standalone 50k Latency Soak (`PerformanceAndLeakSoakTest`, `3/3` PASS):** **`21.553 us/tick`** steady (`DisabledShortCircuit = 0.024 us/tick`, `0.01 MB` heap delta) / **`29.736 us/tick`** active-reset (`p95 = 60.500 us`, `p99 = 71.500 us`, `0.00 MB` heap delta), **`0.000000 mm`** max bone stretch.
- **Batch Calibration & `-Xmx128M` (`--calib-eval --heap-ballast-check`, Windows JDK 17):** **`19/19`** real slices PASS (`0` FA/FR, `cv_prop_mean = 2.701%`), **`15/15`** synthetic statures PASS (`max = 2.645 cm`), `continuous_mount_120851` PASS (`chest_err_55s = 0.842 deg`), `-Xmx128M` (`45.00 MB` live ballast) PASS (`retainedDelta = 0.83 MB < 6.0 MB`, `ALL_128M_BATCH_STAGES_PASSED`), `0` numeric/algorithmic diffs vs `etalon/baseline_shark_v1_calib.json`.
- **Permanent `120 Hz` CMU MoCap SIL (`tools/run_cmu_sil_check.py --full`):** **`27 / 27` PASS** (`100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch across all 8 regimes).
- **Staged Binaries (`SlimeVR Server 3708b56a`, `GIT_CLEAN = true`, host `%APPDATA%` `vrconfig.yml` untouched):**
  - Fat JAR (`dist/slimevr.jar` both repos): `28,896,814` B, SHA-256 `BB6CBB0489D08A01C5FF660B21475BAE0693F1A4172BBE5DC862E1D32B208070`.
  - Windows Portable: `SlimeVR_Custom_Portable_3708b56a.zip` (`49,465,770` B / `47.17 MiB`, SHA-256 `38DB58FBB48BD8866AB0D4F79099EC0246F40CD65BEE617F0ED73824A8920D63`).
  - Linux `x64` Portable: `SlimeVR_Custom_Portable_Linux_x64_3708b56a.tar.gz` (`164,437,736` B / `156.82 MiB`, SHA-256 `077D3A71574D08BAAFD8DD79B3D6496AA64CA5B951E7D391A340F6EE7F2185F3`).
- **Re-Frozen `28/28` Reference Baseline (`alpha/v1 @ 3708b56ab` + `ref_v3`):**
  - `etalon/baseline_shark_v1.json`: **`1,420,473` B**, SHA-256 `4E6073468FA64C188B3B52EE6DE50D2D0941975DB8657A586D9E13A759F59C0A` (`28/28` captures, `5,992,214` frames / `10.5545 hr`, `0/0` NaNs, `maxLiveStretch = 0.000528 mm`, `maxRefStretch = 0.000000 mm`, `0` new unexplained flips/lockups/spikes/top1; Spark self-diff **`384 UNCHANGED / 0 IMPROVED / 0 TRADE-OFF / 0 REGRESSED`**, `has_regression = false`, `28/28` `.ref.npz` cache HITs; byte-exact Windows == Spark SHA-256 parity).
  - `etalon/baseline_shark_v1_calib.json`: unchanged at **`29,596` B**, SHA-256 `F68699F7EBE6939B30231FF8607A17907E4CAE7127836EC78FADB7A0073C0976` (`0` numeric/algorithmic diffs on `3708b56ab`).
