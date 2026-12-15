# 04. Chest-to-Neck Geometry (`u_ch`) Lifecycle Audit, Simple-Baseline Falsification & `VA_Decouple` Closed-Loop Proof

This report documents the end-to-end code audit, `116`-solve `UnifiedCalibration` empirical audit, `68`-replay closed-loop upper-bound / `BgRef` ablation study, and `111`-replay closed-loop A/B + stress evaluation of the chest-to-neck lever arm (`u_ch`) on `SlimeVR-Server alpha/v2 @ bf8715616` (`ref_v4_3` canonical proportions; `179` total closed-loop replays, `0` NaN, `<= 0.000272 mm` stretch, `0.000000000 deg` `V0_BASE` parity).

---

## 1. Executive Verdicts (4-Tier `+-1 deg` Acceptance Bar)

| Candidate Architecture | Verdict | Decisive Closed-Loop Evidence (`179` Replays, `116` Calib Solves) |
|---|---|---|
| **`VA_Decouple`** (Decouple online `u_ch` from `sessionLockedGreen` + fix lifecycle wipes/transport/pivot-change + clean 3D Cauchy-4 guards inside `OnlineTrackerPositionEstimator.kt`) | **`GO` (Tier 2 Clean Win - Ship Standalone First)** | Self-contained in `OnlineTrackerPositionEstimator.kt` (`~120-160` net prod LOC; `0` calib/YAML schema changes, `0 B` `BgRef` arena growth, `0` hot-path allocs). Eliminates zero-sample stranding & Proportions-wipe bugs, fixes unweighted spin/poke absorption with zero cold-start starvation, captures **`72.8%`** full-clip `Eq0` Oracle (best non-oracle full-clip `Eq0` & Body MAE, tightest worst-clip `+0.068 deg`), cuts Normal `CHEST > 10 deg` excursions **`-16.8%` (`-26.76 s`)**, and is placement/PCB-facing invariant (`98.7%` Oracle `BACK_CHEST`, `70.7%` `INWARD_PCB_FRONT`). |
| **`VB_CalibExport`** (`VA_Decouple` + Band-2 `2x 4.2 Hz zpButter2` fixed-exported-`h` `u_ch` export + per-axis precision from `UnifiedCalibration`, session-only) | **`CONDITIONAL GO` (Optional Phase-2 Add-On Atop `VA`)** | Strongest Normal metrics (`CH_full -0.0612 deg`, early `0..300 s -0.1680 deg`, `> 10 deg -18.6%` / `-29.61 s`) and instant `98-101%` Oracle from `t = 0` on both `BACK_CHEST` and `INWARD_PCB_FRONT`. Deferred behind `VA_Decouple` because `BackgroundReferenceEstimator` (`fitNeck`) already absorbs **`82-89%`** of steady-state `Svf4` `u_ch` error once active (`15.6..41.5 s`), compressing full-clip `Eq0` headroom over `VA` (`-0.0103` vs `-0.0299 deg`). |
| **`VS_SignedPrior`** (Static `~10 cm` front or `-10 cm * n_xz` PCB-normal depth, locked) | **`NO-GO` (Tier 4 on DIY Inward PCBs & Normal)** | Captures `68.6%` of early `0..300 s` `Eq0` Oracle on outward-`+Z` front mounts and `93.3%` on outward-`+Z` `BACK_CHEST`, but fails geometrically: hardcoded `+10 cm` breaks Back-Chest (`p95 +0.685 deg`, Body MAE worse than Stranded), while signed PCB normal `-10 cm * n_xz` breaks DIY inward-`-Z` PCBs (`+0.3482 deg` worse than Stranded, `-109.5%` Oracle), worsens Normal `CHEST > 10 deg` excursions `+12.83 s`, and degrades full-clip `Eq0` (`+0.0044 deg`, worst `+0.326 deg`). |
| **Blind Cross-Day `u_ch` Persistence** (unverified `ik_heading_config.yml` restore) | **`NO-GO` (Hard Safety Rule)** | Closed-loop `Eq0_RevDepth` proves a flipped-sign `u_ch` is **`2.8-3.0x`** more damaging than zero-depth stranding (`+0.382 deg` MAE / `+1.202 deg` p95 on Pure Locked-7; peaks `+1.21 deg` on `040823`, `+1.22 deg` on `023041 0..300 s`, `+1.99 deg` p95 on `072652`). Never persist `u_ch` across days without verification. |

---

## 2. Live Code Audit (`bf8715616`), Frame Contract & Verified Bugs

### 2.1 Why `UnifiedCalibration` Dropped `u_ch` & Exact Frame Contract (`Verified Facts`)
- **Structural omission, not a deliberate physics exclusion:** `UnifiedCalibration` already solves `u_ch` internally at `uEdgesStart` (`CalibMapResiduals.kt:521-528, 628-631, 960-963, 1351-1353, 2491-2505`) in Band 1 (`3.5 Hz zpSVF4`) with prior `(0, max(0.14, 0.45*(uc+ch)), 0)`, bounds `+-0.45`, sigmas `(0.07, 0.20, 0.09)`, and 3D residual rotated by `phi - drift(t)`. `CalibMapExport.kt:827-831, 1000-1004` skips `HMD -> CHEST` before Band-2 polish, Rao verification, and export solely because `svfEdgeToOtpeIndex` (`CalibMapResiduals.kt:455-466`) returns `-1` and `OTPE` `ALL_EDGES` covers body-to-body `E0..E8` (git history `0219aaf42` had `if (pK == SLOT_HMD) { uPtr += 3; continue }` with zero comment). Prior `NO-GO`s ([LESSONS_LEARNED.md](../../../LESSONS_LEARNED.md) rigid-stick `ref_v4_1` Pass 2; Phase 4A vertical-only `K_y`) were separate mechanisms.
- **Exact frame/sign contract:** `v_sensor = M * u_solved`, `u_online = M_live^T * v_sensor`, invariant to left room-yaw resets (`UnifiedCalibrationSolver.kt:304-347, 607-624`, `TrackerResetsHandler.kt:437-505, 999-1055`, `OTPE:1323-1355`). When `mountConfident[SLOT_CHEST] == false`, `ContinuousMountingCalibrator.kt:228` skips apply so `M_live != M_solved` and `D = M_live^T M_solved` transport is mandatory.
- **Consumers & persistence:** `Svf4FastObserver.kt:431, 589-639` is the sole live consumer of `OTPE.uChHat` (`3.0 Hz` + `[0.25, 0.90] Hz` CoM). `BackgroundReferenceEstimator` (`BackgroundStraps.kt:446-478`) fits its own `neck` independently (`2` outer passes x `4` Cauchy-4 IRLS, `ridge = 120`, `prior = null`, prior height `0.75 * chest` at `BackgroundSamples.kt:52` vs `OTPE` `0.45 * boneLCh`). `IkHeadingConfigManager.kt:35` persists `E0..E8` only (`u_ch` is unpersisted).

### 2.2 Four Core Lifecycle & Robustness Bugs Found in `bf8715616`
1. **Auto-Mount (`fixedBoneLengths = true`) co-optimizes `L_head`/`L_neck` with `u_ch` then discards them (`CalibMapResiduals.kt:685`, `CalibMapExport.kt:1480-1486`):** `StateLayout` hardcodes `solveBones = true` with soft priors (`sigHead = 0.020 m` cal / `0.080 m` raw; `neckRatio sigma = 0.015`), then `populateSolvedBones` discards `xOpt[0..12]` and exports `initialBoneLengthsM`. `xOpt[0..1]` drifts by median `13.8 mm` (max `51.1 mm`) on `headShift` and `12.4 mm` (max `34.0 mm`) on `neckLength`, injecting `+44%` extra scatter into Stage-3 Band-1 `u_z`.
2. **Joint Laplace Hessian for `u_ch` is computed and silently dropped (`CalibMapResiduals.kt:163-179`, `CalibMapOptimizer.kt:614-692, 812-885, 1228-1314`, `CalibMapExport.kt:1835-1845`):** The optimizer already computes `svfEdgeKappa[0]`, `svfEdgeInflate[0]`, `hDataBB`, `hDataDispBB`, `lPostBB`, and `gClusterB` covering `u_ch` and its cross-terms with `(L_head, L_neck, phi_CHEST, drift)`, then `solveUnifiedMap` discards local `lap`.
3. **Pre-transport cold-start wipe & incomplete `transportChestHeadVec` (`ContinuousMountingCalibrator.kt:316`, `OTPE:904-907, 1147-1153, 1175-1188, 1381`):** (i) `setNominalPriorsFromSkeleton` runs *before* `transportChestHeadVec`, wiping cold-start learned `uChHat` (`!warmStarted`) to `[0, uChPriorY, 0]`; (ii) `transportChestHeadVec` clears `gramCh`/`rhsCh` without rotating `uChPrior`, pulling subsequent open solves back toward `u_z = 0`; (iii) when `mergeMode && !anyKept && loadedCount > 0`, `OTPE:1147-1153` skips transport while overwriting `lastMountRotFixQ4[2]`.
4. **Zero robustness guards in unlocked `OTPE` `u_ch` OLS (`OTPE:1921-1950, 2212-2224`):** Pure `stepDt`-weighted OLS (`COLD_LAMBDA = 20.0`, bare `0.55 m` clamp) with zero Cauchy-4/Huber weighting, zero `K_frob` gate, and zero high-G/fast-spin guard below `35 m/s^2`, leaving `LESSONS_LEARNED.md` Sec 14 P1 unweighted spin absorption (`9.45-20.74 cm` 3D error) and `231106` chest-poke collapse live whenever `u_ch` is open.

### 2.3 Confirmed Stranding, Proportions-Wipe & Stale-Pivot Bugs (`7`-Flow Lifecycle Matrix)
- **Zero-sample stranding (`OTPE:713, 1143-1144, 1364-1449, 1705, 2213`, `IkHeadingManager:1529`):** `isLockedGreen` checks only `E0..E5` (`7T/9T`) or `E2..E5+E8` (`6T`). Verified calibration sets `autocalVerifiedMask`, locking `sessionLockedGreen = true` at `t = 0` and skipping `accumulateChestHeadGram` + `1 Hz` `uChHat` solve with `0` neck samples (`u_z = 0`).
- **Proportions `applyMounting = false` cold-lock wipe (`OTPE:2288-2290, 904-907`, `PhysicsProportionsCalibrator:325-327`, `IkHeadingManager:1525`):** `solveAndCheckGreen` sets `sessionLockedGreen = true` without setting `warmStarted = true`, so `setNominalPriorsFromSkeleton` (`if (!warmStarted)`) overwrites learned `uChHat` to `[0, 0.45 * boneLCh, 0]` while keeping it locked.
- **Stale optical pivot on warm start (`FrontEndSignalBus.kt:148-156, 284-286, 365-368`):** `FrontEndSignalBus` reads `HEAD`/`NECK` live at `200 Hz`, while `OTPE` never checks `(headShift, neckLength)` changes, stranding warm-started `uChHat` on the old pivot.

| User Flow (`bf8715616`) | `uChHat` Right After | Learning State | Can Strand at `u_z = 0`? |
|---|---|---|---|
| (a) Cold start (empty YAML) | `[0, 0.45 * boneLCh, 0]` | CLOSED until first reset | Opens after first full/mount reset; locks with `E0..E5` |
| (b) Continuous Auto-Mount (verified) | `[0, 0.45 * boneLCh, 0]` (or wiped pre-transport if `!warmStarted`) | LOCKED at `t = 0` (`0` neck samples) | **YES** |
| (c) Proportions (`applyMounting=true / false`) | `true`: same as Auto-Mount; `false` cold: wiped to `u_z = 0`; `false` warm: stale pivot | `true`: LOCKED if verified; `false`: STAYS LOCKED | **YES (both branches broken)** |
| (d) First-Time Setup (`applyMounting=true`) | `[0, 0.45 * boneLCh, 0]` | LOCKED at `t = 0` (`0` neck samples) | **YES** |
| (e) Yaw reset (tap) | Unchanged (`OTPE:1222-1239`) | Unchanged | Preserves any existing strand |
| (f) Manual Full / Mounting reset | Transported or `[0, uChPriorY, 0]` | OPEN during `EB_VER` (`>= 3 s`/edge) | Can re-lock under-converged if chest quiet |
| (g) Day-2 restart (`ik_heading_config.yml`) | `[0, 0.45 * boneLCh, 0]` (not persisted) | Day-2 Auto-Mount Rao `VERIFIED_PRIOR` locks at `t = 0` | **YES (on Day-2 Auto-Mount)** |

---

## 3. Complete `116`-Solve `UnifiedCalibration` Audit (`AM_canon`, Bone Frame, cm)

| Wearer Group (`n`) | `B1_joint` Mean / Std (cm) | `B2_MAP` (Exported `h`) Mean / Std (cm) | `B2_Unreg` Mean / Std (cm) | `ref_v4_3` `u_ch_vec` Mean / Std (cm) | `g_min` B1 -> B2 (Gain) | `gam` B2 `[x, y, z]` |
|---|---|---|---|---|---:|---|
| `nikki` all (`21`) | `[+0.51, 18.26, +7.55]` / `(0.82, 1.87, 2.15)` | `[+0.43, 17.73, +8.47]` / `(0.82, 1.40, 1.62)` | `[+0.53, 17.82, +10.49]` / `(1.15, 1.54, 1.08)` | `[+0.71, 20.67, +11.32]` / `(0.68, 1.33, 0.78)` | `136.2 -> 346.2` (`2.54x`) | `[0.667, 0.933, 0.827]` |
| `nikki` `autocalib_*` (`10`) | `[+0.90, 18.06, +8.30]` / `(0.80, 1.77, 1.34)` | `[+0.78, 17.75, +9.12]` / `(0.83, 1.20, 0.71)` | `[+1.01, 17.92, +10.64]` / `(1.17, 1.22, 0.62)` | `[+0.73, 20.28, +11.59]` / `(0.78, 1.53, 0.86)` | `139.5 -> 370.1` (`2.65x`) | `[0.710, 0.933, 0.833]` |
| `user1` 6T `BNO085` (`7`) | `[+0.98, 19.77, +8.54]` / `(1.31, 1.47, 0.56)` | `[+0.66, 19.53, +9.02]` / `(1.14, 2.27, 0.91)` | `[+0.94, 20.04, +10.50]` / `(1.42, 2.45, 1.72)` | `[+1.69, 19.27, +10.55]` / `(0.97, 2.29, 1.09)` | `209.4 -> 442.8` (`2.11x`) | `[0.755, 0.942, 0.855]` |
| `user2` 6T cal-only (`4`) | `[-1.71, 19.03, +8.67]` / `(0.44, 1.13, 0.81)` | `[-2.00, 17.70, +9.06]` / `(0.80, 0.83, 0.72)` | `[-2.83, 17.82, +10.57]` / `(1.33, 0.92, 0.65)` | `[-3.29, 16.77, +8.91]` / `(0.71, 2.63, 1.47)` | `429.4 -> 830.7` (`1.93x`) | `[0.832, 0.966, 0.905]` |

Four verified calibration traps uncovered by the `116`-solve audit:
1. **Band-1 starvation & weak lateral axis:** Band 2 (`2x 4.2 Hz zpButter2`) increases `g_min` by `1.93x-2.65x`; lateral `X` is universally weakest (`gam_x < gam_z < gam_y`). Short mount `120851` (`24.4 s`) hit `g1_min = 9.1, minGam1 = 0.04` (`B1 u_z` collapsed to `+1.75 cm`), proving per-axis `gamma` gating is mandatory.
2. **`h` co-optimization mismatch:** Re-solving at exported live `h` cut `nikki_autocalib` `u_z` scatter `-44%` (`1.34 -> 0.75 cm`; `B2 0.71 cm`). Perturbation stress (`+-3 cm`) measured `du_ch / dh = 0.31-0.40 mm/mm` (`headShift`) and `0.30-0.35 mm/mm` (`neckLength`).
3. **Deep-bow spine flexion:** Concentrating `70-73 deg` bows (`074153`) shortened `B1 u_y` by `-2.70 cm` (`18.41 -> 15.71 cm`) and `B2 u_z` by `-1.90 cm` (`B2u -3.29 cm`).
4. **Horizontal prior shrinkage on Back/Sideways mounts (`24` synthetic solves on `040657` / `074153`):** Front `[0, +20, +10]` `B1 1.86/2.68 cm -> B2_Unreg 0.27/0.26 cm`; Back `[0, +20, -12]` (`Ry180`) `B1 3.79/2.33 cm` (`-31%` shrink) `-> B2_Unreg 0.74/1.21 cm`; Sideways `[+11, +20, 0]` (`Ry90`) `B1 4.07/6.50 cm` (`-36..57%` shrink) `-> B2_MAP 2.73/4.17 cm` (`-25..37%`) `-> B2_Unreg 0.46/0.66 cm`.

*(Open-loop out-of-sample `HMD <-> CHEST` disagreement dropped `-47.7%` causal / `-54..-56%` ZP on `040657 -> 040823` and cut `accXZ` `-12.4..-45.6%` across `10/10` pairs - real, but overstated for live closed-loop `alpha/v2` because of `BgRef` absorption below.)*

---

## 4. Why `BgRef` Already Absorbs `82-89%` & Full `111`-Replay Closed-Loop A/B

### 4.1 Closed-Loop Upper Bound & `BgRef` Ablation (`68` Replays, `bf8715616`)

| Subset / Ablation | `Eq0_RefUch` CH MAE / p95 / Body | `Eq0_Stranded` (`u_z=0`) CH MAE / p95 / Body | `Eq0_RevDepth` (`-u_z`) CH MAE / p95 / Body | Stranded Penalty (`dCH / dp95`) | RevDepth Penalty (`dCH / dp95`) |
|---|---|---|---|---:|---:|
| Core 13 clips (`BgRef = ON`) | `1.612 / 3.743 / 2.764` | `1.682 / 3.946 / 2.794` | `1.818 / 4.351 / 2.888` | `+0.070 / +0.203` | `+0.206 / +0.608` |
| Pure Locked-7 (`0` full/mount resets) | `1.107 / 3.196 / 1.501` | `1.242 / 3.674 / 1.552` | `1.489 / 4.398 / 1.716` | `+0.135 / +0.478` | `+0.382 / +1.202` |
| Peak: `023041` (`0..300 s`, `BgOn`) | `1.38 / 3.35 (full)` | `2.27 / 3.92 (full)` | `2.60 / 4.93 (full)` | `+0.89 / +0.57` | `+1.22 / +1.58` |
| Peak: `040823` (`98.9 s`, `BgOn`) | `0.79 / 2.13 / 0.87` | `1.20 / 2.59 / 1.07` | `2.00 / 3.84 / 1.68` | `+0.41 / +0.46` | `+1.21 / +1.71` |
| Peak: `072652` (`62.2 m`, `BgOn`) | `0.96 / 2.72 (full)` | `1.38 / 4.30 (full)` | `1.59 / 4.71 (full)` | `+0.42 / +1.58` | `+0.63 / +1.99` |
| `023041` (`BgRef = OFF` vs `ON`) | `4.89` (`173.2 s >10`) | `5.89` (`404.1 s >10`) | `6.04` (`407.1 s >10`) | `+1.00 -> BgOn +0.18` (**`82%`** abs) | `+1.15 -> BgOn +0.37` |
| `031027` (`BgRef = OFF` vs `ON`) | `3.43` (`19.68 p95`) | `3.87` (`21.15 p95`) | `4.04` (`21.47 p95`) | `+0.44 -> BgOn +0.05` (**`89%`** abs) | `+0.61 -> BgOn +0.12` |

`BgRef` (`BackgroundStraps.kt:475`) fits its own 4-pass Cauchy-4 `neck` lever and begins publishing at `15.6..41.5 s` (`023041: 15.6 s`, `040823: 16.3-32.8 s`, `232252: 18.1-41.5 s`), absorbing `82-89%` of steady-state `Svf4` stranding error. Gaze, quiet-stand, hold, Arm MAE, and `bg_body_pub` (`686 == 686 == 686`) stay invariant (`<= 0.05 deg`).

### 4.2 Closed-Loop A/B: `Eq0_PostAutoMount` (`11` Multi-User Clips) & `Normal` (`8` Clips)

**Table A (`Eq0_PostAutoMount`: `7` Nikki 9T, `2` `user1` 6T, `2` `user2` 6T):**

| Variant | CHEST Full MAE | Delta vs V0 (`%` Oracle) | CHEST `0..300 s` | Delta vs V0 (`%` Oracle) | CHEST p95 | `> 10 deg` (s) | Body MAE | Clip Delta `[best, worst]` | `023041` Sidegaze |
|---|---:|---|---:|---|---:|---:|---:|---|---:|
| `V0_Stranded` (`u_z=0`) | `1.7828` | `0.0000 (0.0%)` | `1.9867` | `0.0000 (0.0%)` | `4.062` | `60.57` | `3.0043` | `[+0.000, +0.000]` | `1.512` |
| `VS_SignedPrior` (locked) | `1.7872` | `+0.0044 (-10.7%)` | `1.9210` | `-0.0657 (68.6%)` | `4.123` | `60.15` | `2.9996` | `[-0.370, +0.326]` | `1.319 (73.1%)` |
| **`VA_Decouple` (online)** | **`1.7529`** | **`-0.0299 (72.8%)`** | `1.9323` | `-0.0544 (56.9%)` | `4.105` | `60.25` | **`2.9935`** | **`[-0.310, +0.068]`** | `1.274 (90.0%)` |
| `VB_CalibExport` (OOS B2) | `1.7725` | `-0.0103 (25.1%)` | `1.9214` | `-0.0653 (68.3%)` | `4.146` | `60.15` | `3.0007` | `[-0.342, +0.138]` | `1.255 (97.4%)` |
| `V_OracleRef` (upper bound) | `1.7417` | `-0.0411 (100.0%)` | `1.8910` | `-0.0957 (100.0%)` | `3.989` | `60.09` | `2.9984` | `[-0.413, +0.125]` | `1.248 (100.0%)` |

**Table B (`Normal` Mode: `8` Multi-User Clips):**

| Variant | CHEST Full MAE | Delta vs V0 | CHEST `0..300 s` | Delta vs V0 | CHEST p95 | `> 10 deg` Total (s) | Body MAE | Clip Delta `[best, worst]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `V0_BASE` | `2.8426` | `0.0000` | `4.4711` | `0.0000` | `7.481` | `159.53` | `4.9843` | `[+0.000, +0.000]` |
| `VS_SignedPrior` | `2.8231` | `-0.0195` | `4.4781` | `+0.0070` | `7.461` | `172.36 (+12.83 s)` | `4.9789` | `[-0.108, +0.021]` |
| **`VA_Decouple`** | **`2.8007`** | **`-0.0419`** | **`4.4306`** | **`-0.0405`** | `7.484` | **`132.77 (-26.76 s)`** | `4.9790` | `[-0.247, +0.082]` |
| **`VB_CalibExport`** | **`2.7814`** | **`-0.0612`** | **`4.3031`** | **`-0.1680`** | **`7.374`** | **`129.92 (-29.61 s)`** | `4.9776` | `[-0.406, +0.075]` |

Zero Phase 4A v2 cold-start starvation: `VA_Decouple` locked cleanly on `11/11` `Eq0` and `8/8` Normal clips (`39.4..165.2 s`, `uChMinEig = 40.0..44.3`), and toggling Cauchy-4 (`d = 0.80 + 0.35 * ||y||`) gave `0.0001 deg` parity and exact identical lock times (`040823: 39.4 s == 39.4 s`; `074153: 160.16 s == 160.16 s`).

### 4.3 Back-Chest (`Ry180`) & DIY Inward-`-Z` PCB Stress Tests (`040823`, Synthetic Perturbations)

| Stress Scenario | Variant | CHEST MAE (deg) | Delta vs V0 (`%` Oracle) | CHEST p95 | Body MAE | Final `u_ch` (cm) & Lock |
|---|---|---:|---|---:|---:|---|
| **`040823_BACK_CHEST`** (true `[0, +20, -11] cm`) | `V0_Stranded` (`u_z=0`) | `1.7676` | `0.0000 (0.0%)` | `4.634` | `1.6513` | `[0.00, 17.06, 0.00]` |
| | `VS_FixedFront` (`+10 cm`) | `1.6250` | `-0.1426 (25.1%)` | `5.319 (+0.685)` | `1.7050 (+0.054)` | `[0.00, 17.06, +10.00]` (WRONG sign) |
| | `VS_SignedPcbNormal` | `1.2372` | `-0.5304 (93.3%)` | `2.619` | `1.3079` | `[+0.24, 17.06, -10.00]` |
| | **`VA_Decouple`** | **`1.2062`** | **`-0.5614 (98.7%)`** | **`2.578`** | `1.2899` | `[-0.95, 18.49, -10.59] @ 40.4 s` |
| | **`VB_CalibExport`** | **`1.1930`** | **`-0.5746 (101.0%)`** | **`2.544`** | **`1.2251`** | `[-0.62, 19.60, -11.32] @ 39.4 s` |
| | `V_OracleRef` | `1.1989` | `-0.5687 (100.0%)` | `2.549` | `1.2312` | `[0.00, 20.00, -11.00]` |
| **`040823_INWARD_PCB_FRONT`** (true `[0, +20, +10] cm`, DIY `-Z` facing inward) | `V0_Stranded` (`u_z=0`) | `1.0227` | `0.0000 (0.0%)` | `2.554` | `0.9725` | `[0.00, 17.06, 0.00]` |
| | `VS_FixedFront` (`+10 cm`) | `0.6927` | `-0.3300 (103.8%)` | `2.133` | `0.8550` | `[0.00, 17.06, +10.00]` |
| | `VS_SignedPcbNormal` | `1.3709` | `+0.3482 (-109.5%)` | `2.584` | `1.2307 (+0.258)` | `[+0.24, 17.06, -10.00]` (**FLIPPED**) |
| | **`VA_Decouple`** | **`0.7980`** | **`-0.2247 (70.7%)`** | `2.586` | `0.8877` | `[-0.81, 18.29, +9.14] @ 39.4 s` |
| | **`VB_CalibExport`** | **`0.7111`** | **`-0.3116 (98.0%)`** | **`2.138`** | `0.8668` | `[-0.60, 19.50, +9.50] @ 39.4 s` |
| | `V_OracleRef` | `0.7048` | `-0.3179 (100.0%)` | `2.135` | `0.8557` | `[0.00, 20.00, +10.00]` |

---

## 5. Exact Architectural Specifications & Open Questions

### 5.1 Phase 1 (`GO` - Recommended Standalone Fix): `VA_Decouple`
- **Touched vs Untouched:** Touch ONLY `OnlineTrackerPositionEstimator.kt` (`~120-160` net prod LOC) + new full-episode JUnit tests. Zero `UnifiedCalibration*` / `Calib*` edits, zero YAML schema changes, `0 B` `BgRef` arena growth, `0` hot-path allocations, zero `Svf4FastObserver` interface changes.
- **Exact State & Invariants:**
  1. **Independent `u_ch` Lock:** Add `uChLocked` + `uChMinEig` (`3x3` cyclic Jacobi `>= 40.0` + `10 s` `< 1.5 cm` stability). Gate `accumulateChestHeadGram` and the `1 Hz` `uChHat` solve strictly on `!uChLocked` (NEVER on torso/leg `sessionLockedGreen` / `isLockedGreen()`).
  2. **Lifecycle Wipe & Optical-Pivot Fixes:**
     - Remove the `if (!warmStarted)` overwrite of `uChHat` in `setNominalPriorsFromSkeleton` (`OTPE:904-907`); update only `uChPriorY` when unlearned.
     - Track `(lastHeadShiftM, lastNeckLenM)` from the skeleton: whenever `|dHead| > 0.005 m || |dNeck| > 0.005 m`, clear `gramCh`/`rhsCh` and set `uChLocked = false`.
     - In `transportChestHeadVec` (`OTPE:1147-1188`), execute mount transport whenever `chestMountDeltaDeg in (0.5, 75.0]` (independent of `anyKept`!) and rotate `uChPrior` alongside `uChHat`. On `chestMountDeltaDeg > 75 deg`, chest role swap, or chest polarity change: reset to cold `[0, uChPriorY, 0]` and reopen `uChLocked = false`.
  3. **Clean 3D `K_xyz` Robustness Guards (Never Vertical-Only `K_y`):**
     - Upright + high-G / fast-spin guard: `||a_ch|| <= 6.0 m/s^2`, `|w_ch| <= 220 deg/s`, `|w_hmd| <= 180 deg/s`.
     - Generous 3D Cauchy-4: `d = 0.80 + 0.35 * ||y||` (verified zero cold-start starvation).
     - Anatomical clamp: `|u_x| <= 0.18 m`, `u_y in [0.05, 0.35] m`, `|u_z| <= 0.22 m`.
  4. **Mandatory Verification Before Merge:** Full-episode JUnit tests covering all 4 defect paths (verified Auto-Mount zero-sample lock, cold-start Proportions `applyMounting = false` wipe, warm-start pivot shift, Back-Chest / Inward-PCB convergence), full `43/43` Spark Normal + `Eq0` gate, and fresh `Model: "pro"` PR review.

### 5.2 Optional Phase 2 (`CONDITIONAL GO` Atop `VA_Decouple`): `VB_CalibExport`
Only if instant `t = 0..40 s` post-Auto-Mount accuracy is prioritized later:
1. Add Band-2 (`2x 4.2 Hz zpButter2`) HMD stream in `CalibCoresets.kt` and run a frozen-`phi`, fixed-exported-`h` (`initialBoneLengthsM[0..1]` / exported `HEAD`/`NECK`) 3D Cauchy polish in `CalibMapExport.kt` (never export raw Stage-3 Band-1 `xOpt`).
2. Use an isotropic horizontal prior (`sig_xz = 0.15 m`, `sig_y = 0.20 m`) and attenuate deep chest bows (`chTilt > 40 deg`) to prevent back/sideways prior shrinkage (`25-57%`) and `074153`-style bow shortening.
3. Gate handoff on `chestMountConfident && !chestQuarantined && minCompGamma_b2 >= 0.40`, pass per-axis precision `prec_i = 20 + 130 * gam_i^2` with `M_live^T M_solved` transport into `OTPE` (keeping `VA_Decouple` online refinement active), and NEVER persist `u_ch` unverified across days.

### 5.3 Epistemic Status & Open Questions
- **Verified Facts:** Live code bugs, `116`-solve calibration audit, `68`-replay `BgRef` `82-89%` absorption proof, and `111`-replay closed-loop `alpha/v2` A/B rankings.
- **Conditional / Synthetic:** Back-chest (`Ry180`) and DIY inward-`-Z` PCB stress results were synthetic perturbations of `040823` (no real physical back-chest or inward-`-Z` chest `.slimebin` capture exists yet in the corpus).
- **Open Items:** Full `43/43` Spark Normal + `Eq0` gate + `Model: "pro"` PR review once `VA_Decouple` is authorized for implementation, and product decision on whether Phase-2 `VB_CalibExport` is worth the added calibration complexity for `t = 0..40 s`.
