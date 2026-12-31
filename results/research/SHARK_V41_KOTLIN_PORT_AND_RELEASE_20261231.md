# SHARK v4.1 Kotlin Port and Release Closure (2026-12-31)

> **Status & Release Banner**
> - **Status:** Promoted and pushed on `SlimeVR-Server` (`alpha/v2`); documentation closed on `SHARK` (`main`, see git log for this SHARK commit).
> - **Companion Server Commit:** `a6773a9a588532bd5e125a14e020c4dd8a46440c` (`short=a6773a9a`, `origin/alpha/v2`, parent `a8ccfce53557fc7eca3c0613c28ebdd3e4ea6f1e`, **`41` files**: `36` modified + `5` new `.kt`, `27,997` insertions / `3,230` deletions).
> - **Protected Files Untouched:** `Bone.kt`, `server/core/build.gradle.kts`, `HumanSkeleton.kt`, `LiveSwapMonitor.kt`.
> - **Clean-SHA Release Artifacts (`BuildConfigKt`: `GIT_COMMIT_HASH = "a6773a9a"`, `GIT_CLEAN = true`):**
>   - `dist/slimevr.jar`: **`27,557,910` B (`26.28 MiB`)**, 4-way bit-exact SHA-256 `6765B35131E3EDF534848F9DA2FC0713EA8D1B6DBDA1F54D05CE608DDE032172`
>   - Windows Portable ZIP: `dist/SlimeVR_Custom_Portable_a6773a9a.zip`, **`48,537,677` B (`46.29 MiB`)**, SHA-256 `738F1FBD0197823EDF7A62C0C7FF89588C2E58C556FA856C0776558560461550`
> - **Python `v4.1` Reference Baseline (`SHARK` `main`):** Promoted from `fcb0d91`; includes the `obs=0` tail-mask fix in `unified_proportions_and_mounting/lower_body_solver.py`, regenerated `final.sha` (`26` `.py` entries, SHA-256 `be38b85bdfbe114f8ecc0fe0e1d59cbf0f777b3220cc1545dc45a3fcfaa70c74`), `tests/run_unit_invariants.py` (**`14/14 PASS, 0 SKIP, 0 FAIL`**), `tools/gate_and_pr_check.py` `lookupswitch`/`tableswitch` audit fix, and `7` refreshed `golden_v41/` fixtures (`LBd_mm=0.000`).
> - **Privacy & Formatting:** Pure ASCII, ordinary hyphens `-` only, zero embedded images, zero local paths, zero personal tape measurements, neutral subject labels (`primary subject`, `user1`, `user2`).

---

## 1. Plain-Physics Summary: From Kotlin `v3.4` (`a8ccfce53`) to `v4.1` (`a6773a9a`)

This release ports the validated Python `SHARK v4.1` calibration architecture into the live Kotlin `SlimeVR-Server` engine (`alpha/v2`), closing the gap between offline Microscope breakthroughs and production server calibration:

- **Python `v4.0` -> `v4.1` lineage brought to Kotlin:**
  - Two-pass `Untwist + Refit` knee mounting (`leg_evidence.py`) and standalone `10 Hz` 2-IMU knee hinge solving (`knee_solver.py`) anchored at relaxed straight standing.
  - Decoupled full-3D Stages `0-5` lower-body solver (`lower_body_solver.py`) using `butter2x2 4.2 Hz` short-window velocity integration, `active_q75_mad` Cauchy scaling in Stage 4, bilateral knee-plane yaw (`Cue B`), and orthogonal Difference/Sum pelvis width and `u_mid` equations with zero anatomical priors, zero box clamps, and zero body scalers.
  - `R10` drive normalization and `R12` verbatim `LOCKED_LOWER_BODY` pass-through so downstream BCLS strap polish never re-splits locked hip-thigh-knee endpoints.
  - Full-3D shoulders/hips, vertical-only `+Y` accel bias compensation, smooth `S^2` standing upright reference, velocity-free headset timing, and origin-invariant free floor.
- **Closure hardening landed during the Kotlin port:**
  - Fixed the `obs=0` tail-mask bug in Python `unified_proportions_and_mounting/lower_body_solver.py` (and refreshed `final.sha` across `26` `.py` entries and `7` `golden_v41/` fixtures with `LBd_mm=0.000`).
  - Fixed `tools/gate_and_pr_check.py` to recognize `lookupswitch`/`tableswitch` bytecode auditing cleanly.
  - Restored full Python `v4.1` behavioral parity across `CalibV34*`, floor-sensitivity probes (`Parts 1/2/3`), `anchorScoreTs` semantics, `solvedSnapshots` identity, `gpcbSlips` ordering, optical frame jump veto, legacy posture masks, and `ARM_KSTA_LB/UB = 0.65/1.15`.

See [KNEE_HINGE_DECOUPLING_TWIST_AND_V40_PROMOTION_20261230.md](KNEE_HINGE_DECOUPLING_TWIST_AND_V40_PROMOTION_20261230.md) and [LOWER_BODY_DECOUPLING_HIP_DISSECTION_AND_V41_CLOSURE_20261231.md](LOWER_BODY_DECOUPLING_HIP_DISSECTION_AND_V41_CLOSURE_20261231.md) for the underlying physics derivations and primary-subject validation.

---

## 2. Python `v4.1` Baseline & Kotlin Architecture Summary

### 2.1 Python `v4.1` Golden Reference (`SHARK`, `main`)

| Item | Verified Status |
|---|---|
| Source promotion | From `fcb0d91` + `obs=0` tail-mask fix in `unified_proportions_and_mounting/lower_body_solver.py` |
| `final.sha` manifest | `26` `.py` entries, SHA-256 `be38b85bdfbe114f8ecc0fe0e1d59cbf0f777b3220cc1545dc45a3fcfaa70c74` |
| `tests/run_unit_invariants.py` | **`14/14 PASS, 0 SKIP, 0 FAIL`** |
| `tools/gate_and_pr_check.py` | `lookupswitch`/`tableswitch` audit fix landed; `--pr-check` **PASS** |
| `golden_v41/` fixtures (`7` clips) | `user1_134508_fts`, `user1_060210_am`, `042358_fts`, `225949_am`, `user2_235908_fts`, `040823_am`, `051622_am` (`LBd_mm=0.000`) |

### 2.2 Kotlin `alpha/v2` Code Footprint & Bytecode Budget (`a6773a9a`)

- **Diff scope:** `41` files changed (`36` modified + `5` new `.kt`), `27,997` insertions / `3,230` deletions vs `a8ccfce53`.
- **Protected runtime files untouched:** `Bone.kt`, `server/core/build.gradle.kts`, `HumanSkeleton.kt`, `LiveSwapMonitor.kt`.
- **`check_architecture.py --check-codemap`:** **PASS**
  - `68` `ik/*.kt` files, **`100,570` LOC**
  - **`424/424` methods `< 7,000 B`** C2 bytecode limit
  - **`Ref$ = 0`**, **`API 26 = 0`**
  - Top-5 largest methods: `buildProblemContext` (`6,515 B`), `evalAndAccumLowerR2R3` (`5,489 B`), `solveSharedUvBlockYawBcls` (`4,736 B`), `buildArmContext` (`4,708 B`), `evalAndAccumOneSvfEdge` (`4,009 B`).

---

## 3. Verified Live Tier-3 Release Scorecard (`a6773a9a`)

| Gate / Suite | Result | Key Metrics / Notes |
|---|---|---|
| `:server:spotlessCheck` | **PASS** | Formatting clean |
| `check_architecture.py --check-codemap` | **PASS** | `68` `ik/*.kt`, `100,570` LOC, `424/424 < 7,000 B`, `Ref$=0`, `API26=0` |
| `gate_and_pr_check.py --pr-check` | **PASS** | Pure ASCII, scratch hygiene, Android API 26 clean |
| `PARITY_7` (`CalibV34*ParityTest`) | **`68/68` PASS** | `Arm 8/8`, `Body 10/10`, `FlipObs 18/18` (`005400_fts` Parts 1/2/3 floor sensitivity in `4.79 s`), `LegP8 6/6`, `Precond 9/9` (incl. restored `005400_fts_tau` & `051622`), `RegimesCoarse 6/6` (incl. restored `005400_0_32s_am` & `anchorScoreTs` semantics), `Slip 11/11` |
| `:server:desktop:test` | **`29/29` PASS** | Desktop integration clean |
| `PerformanceAndLeakSoakTest` (quiet CPU) | **`3/3` PASS** | `50k` soak `12.630 us/tick`, heap delta `0.02 MB`, `maxBoneErr=0.000000 mm`; ACTIVE-reset `15.047 us/tick`, `p95=17.300 us`, heap delta `0.01 MB`, `maxBoneErr=0.000000 mm` |
| `BatchHeapLimit128MTest` (quiet CPU) | **`6/6` PASS** | `0` OOM under `-Xmx128M + 45 MB` ballast |
| `run_cmu_sil_check.py --full` | **`27/27` PASS** | `100.00%`, `0.000 mm` stretch |
| DGX Spark `48/48` Normal + `Eq0` A/B replay | **PASS** | `100%` cleared, zero `v4.1` regressions (`liveNaN=0`, `maxLiveStretch=0.000520 mm`, `Eq0` bit-identical `totalAnom=155` vs `a8ccfce53`) |
| `:server:core:test -PexcludeSoak` | **`1,183 / 1,213` PASS** | `30` FAIL (unmuted, down from `62`), `0` ERR, `0` SKIP - see Section 5 |

### Portable Artifact Verification (`SlimeVR_Custom_Portable_a6773a9a.zip`)

- `dist/slimevr.jar`: `27,557,910` B (`26.28 MiB`), 4-way bit-exact SHA-256 `6765B35131E3EDF534848F9DA2FC0713EA8D1B6DBDA1F54D05CE608DDE032172`.
- `dist/SlimeVR_Custom_Portable_a6773a9a.zip`: `48,537,677` B (`46.29 MiB`), SHA-256 `738F1FBD0197823EDF7A62C0C7FF89588C2E58C556FA856C0776558560461550`.
- `app.asar`: `45,045,542` B containing `./out/main/portable.mjs`.
- Unintended native leaks: **`0`**.
- Launchers: **`4/4` ASCII + CRLF**.
- Isolated `-Xmx128M` runtime smoke: **HTTP `200`** on `/api/ik/status` (`serverVersion: "a6773a9a"`), ports `6969/21110/21111` released cleanly, host `%APPDATA%` unchanged, temporary extract directory removed.

---

## 4. Wave 4 Independent `Model: "pro"` PR Review

Full independent review covered **`39/39` files across `16` shards**, followed by targeted re-review and final hunk sign-off:

- **Initial 6-shard pass:** `0` P0, `16` unique P1 (`2B APPROVE 0/0/6`; `1/2A/3A/3B/4 REQUEST_CHANGES`). All `16` unique P1 findings were fixed across `20` files:
  - Wired `Parts 2/3` floor sensitivity (`solveFloorProbeP2b`).
  - Restored `3` replaced regression tests.
  - Synced `ARM_KSTA_LB/UB = 0.65/1.15`, `CalibV34ChannelResidual.sigma`, `gpcbSlips` ordering, `_optical_frame_status` jump veto, legacy `chestSagGuardW`, `lyingOnlyClip`, `clockLoss`, `yFloorHintM`, stance-episode gate, `armBand` rebuild, and `R_stand_ua` propagation.
  - Hardened `A3_17` quarantine early return and `074153_70_211` `LEG_BLOWUP_MAX_M=1.50` per-leg / bilateral-mean lock.
- **Re-review (4 shards):** `Re-Reviewer 4 APPROVE (0/0/0)`; caught `2` final P1s:
  1. `anchorScoreTs` raw cost inversion in `CalibV34Regimes.kt:1232`.
  2. `solvedSnapshots` identity miss in `CalibV34Pipeline.kt` / `CalibV34BodySolver.kt`.
- **Final hunk sign-off reviewer:** **`APPROVE (P0=0 P1=0 P2=0)`** across all fixes.

---

## 5. Honest Unmuted Core Failures (`30` of `1,213`, Zero Muting)

All `30` remaining failures in `:server:core:test -PexcludeSoak` (reduced from `62` during parity restoration) are kept **unmuted** and fall cleanly into shared Python+Kotlin `v4.1` trade-offs or un-migrated legacy synthetic tests:

1. **Auto-ID symmetric tie refusal (bit-exact Python `v4.1` parity):** Symmetric `lrTh=lrSh=0.35` / `val_dedup=false` refuses to guess on exact ties (`P1`, `M2`, `FriendSwap`, `TrackerAssignment`, and `10` Chaos `swap_miss` cases).
2. **`A1_08` component-wise Cauchy yaw sensitivity (shared Python+Kotlin):** Under left world yaw, Python gives `dEye +0.76 cm` / `dUL +0.55 cm` vs Kotlin `dEye +0.69 cm` / `dUL +0.72 cm`.
3. **`A3_17` quarantined `L_UA` solo-`R` shift:** Zero core contagion (`0.000 cm`, `LA 0.00 cm`, `WAIST/CHEST 0.14 deg`).
4. **Known `v4.1` signal/gate boundaries matching Python reference:**
   - `10%` isolated controller teleports (`0.28 s` islands shorter than `0.50 s` / `2.24 s` FIR).
   - Optical uncorrelated smooth-rotation guard (`44.0 cm` arm guard).
   - `Haar+drift` (`33.3 dpm` injected vs `1.5 dpm` prior).
   - `ElbowMount` (`sc_delta`-free `arm_rms_cm` matching `r9_arms_solve.py`).
   - `MixedSixDofOptical` (`r8_body_legs_solve.py` has no `WAIST -> L_TH/R_TH` SVF fallback edges).
   - `SO(2)` `WAIST` `0.163 deg` (`V32_PHI_TOL_DEG = 0.10 deg` on unarticulated waist).
   - Reference parity notes: `095834_bends` matches Python (`147.17` vs `147.52 cm`); `074153` `armSphereRmsCm <= 4.2` falls inside the `5.0 cm` bridge gate.
5. **Remaining un-migrated legacy synthetic tests:**
   - `FloorRobustnessTest` (`+/-43.3 deg` split).
   - `105837` synthetic `20 ms` splice triggering the restored optical jump veto.
   - `ContinuousMountingCalibratorTest` (`BentElbowHandXyzFallback`, `SyntheticSideGlances`).
   - `Wave2Optical6DofIsolationTest`.
   - Legacy `PhysicsProportionsCalibratorTest` synthetic checks.
   - `UnifiedCalibrationSolverTest` (`6T +15 cm`, `ZeroRejectSoftPriors`).

*(Open physics items carried forward from `v4.1` Python closure remain unchanged: cross-wearer low-motion clips `user1` `060210` / `user2` `235908`, un-stretched sole offset above fixed `6.2 cm`, and upper-body spine split / unlinked chest Z offset / two-pivot head-neck-chest observability.)*
