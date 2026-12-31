# SHARK v4.1 Bucket-2 Safety Closure Report (2026-12-31)

## 1. Scope

This closure covers the four Bucket-2 safety rules ported symmetrically between Python (`unified_proportions_and_mounting`) and Kotlin (`SlimeVR-Server`, `dev.slimevr.tracking.processor.ik`):

1. Polarity verification and quarantine (`r4_polarity.py` / `CalibV34Polarity.kt`)
2. Unified standing yaw anchor and chest-turn yaw transport (`r7_coarse_search.py`, `r8_body_legs_solve.py`, `r9_arms_solve.py`, `r10_bad_segment_reject.py`, `r12_strap_offsets_obs.py` / corresponding `CalibV34*.kt` modules)
3. Wrist rigidity and uncorrelated wrist-motion refusal (`r9_arms_solve.py` / `CalibV34ArmSolver.kt`)
4. Tracker auto-ID swap safety and isolated-motion confirmation (`autoid_optional.py` / `CalibV34Regimes.kt`)

Design constraints held throughout:
- Zero magic constants, zero forced body ratios, and zero hidden pulls.
- Zero public API bypass flags (`enableRoleVerification` not added).
- Zero test tolerance loosening.
- Protected files untouched (`Bone.kt`, `server/core/build.gradle.kts`, `HumanSkeleton.kt`, `LiveSwapMonitor.kt`).
- Bucket 1 and Bucket 3 items are explicitly deferred and untouched.

Baseline commits before promotion:
- Python baseline: `1e1b9a3`
- Kotlin baseline: `a6773a9a5`
- Promoted Kotlin commit: `b1d67eef8` (`b1d67eef856d07e6ef92f13761ffad4f29bf04a5`, `BuildConfigKt.GIT_COMMIT_HASH = "b1d67eef"`, `GIT_CLEAN = true`)

## 2. Exact Promoted Files

### Python (7 solver modules + `final.sha`)
- `unified_proportions_and_mounting/r4_polarity.py`
- `unified_proportions_and_mounting/autoid_optional.py`
- `unified_proportions_and_mounting/r7_coarse_search.py`
- `unified_proportions_and_mounting/r8_body_legs_solve.py`
- `unified_proportions_and_mounting/r9_arms_solve.py`
- `unified_proportions_and_mounting/r10_bad_segment_reject.py`
- `unified_proportions_and_mounting/r12_strap_offsets_obs.py`
- `unified_proportions_and_mounting/final.sha` (regenerated, 26 `.py` entries, SHA-256 `B4B6D260691C8A5F4FFFD7F16B9028F7BDBB8487D981875368718CD85F733FDA`)

### Kotlin (12 files: 9 main + 3 parity test loaders)
Main solver modules (`server/core/src/main/java/dev/slimevr/tracking/processor/ik/`):
- `CalibV34Contracts.kt`
- `CalibV34Polarity.kt`
- `CalibV34Regimes.kt`
- `CalibV34Coarse.kt`
- `CalibV34Pipeline.kt`
- `CalibV34BodySolver.kt`
- `CalibV34ArmSolver.kt`
- `CalibV34SlipReject.kt`
- `CalibV34FlipObs.kt`

Parity test fixture/expression loaders (`server/core/src/test/java/dev/slimevr/tracking/processor/ik/`):
- `CalibV34BodyParityTest.kt` (wires `stand_anchor_clean.used_fallback`)
- `CalibV34ArmParityTest.kt` (wires `r5.stand_anchor_clean.*` and `resolveRStandAnchor` metadata)
- `CalibV34FlipObsParityTest.kt` (wires `resolvedHmdYawStandRad` from `rStandAnchorSource`)

## 3. Summary of Rule Logic

### Rule 1: Polarity Verification and Quarantine (`r4_polarity.py` / `CalibV34Polarity.kt`)
- Replaces the legacy coarse/fallback sample selection (`FALLBACK_TOP` removed) with the full 168-point yaw/ry lattice (`N_YAW * (N_FINE - 1)`), clamping both lever arms to `U_CAP` at every yaw before scoring `b2 - 2*ug + uHu - u_reg`.
- Evaluates sensors inside contemporaneous active comparison cohorts (`_comparison_cohorts` / `buildComparisonCohorts`), with paired error profiling (`_pair_errors`), ULP-aware separation (`_separated` / `separated`), third-link identity witnesses (`_identity_witnesses`), split-energy persistence (`_persistent` / `isPersistent`), and private pre-filter trial transforms (`_trial_raw_transform` / `copyPrecondSensorForTrial`) supporting all 48 proper and improper maps without mutating live inputs on rejected trials.
- Records explicit per-sensor `decision` values (`insufficient_support`, `ambiguous`, `identity`, `correct`, `quarantine`).
- **Quarantined-partner contagion fix:** In the `refuted_identity - applied` pass, all `applied` sensors (both flipped and quarantined) are excluded from the remaining partner pool in an order-independent pass, preventing an injected `-I` hub sensor from pulling healthy connected sensors into quarantine while keeping genuine planar ties (`Rz180`, `-I`, `Rx180`) quarantined with `decision="quarantine"` and updated `r2_best`.
- **Symmetry and NaN/memory hardening:** Normalizes conflict checks by each sensor's own energy (`loss / power` against `1.0`); guards finiteness before Cholesky factorization; fails closed on non-finite `power`, `loss`, or rival errors; rejects degenerate `part.size < 2` and non-finite `delta` in persistence; copies `omegaMagDps` in Kotlin trial sensor copies so rejected trials cannot mutate live precondition buffers.

### Rule 2: Unified Standing Yaw Anchor and Chest-Turn Transport (`r7`/`r8`/`r9`/`r10`/`r12`)
- **Root cause addressed (`083107_AM`):** Split R7/R8 standing anchors (`t0=303.94 s` vs `clean=37.22 s`) produced a `78.5 deg` chest shear, `21.4 cm` shoulder shift, and `21x` variance blowup.
- Moves `_is_lying_only_clip` and `_resolve_r_stand_anchor` into R7 (`r7_coarse_search.py` / `CalibV34Coarse.kt`) as the single shared anchor selector consumed by R7 and R8, exporting resolved standing metadata (`rStandI0`, `rStandAnchorSource`, `rStandChestYawIdx`) onto R8 output for R9, R10, and R12.
- R9 bounds-checks `i0`, constructs a shared valid `ok_yaw` mask across upper-arm and chest references, moves `i0` to the nearest valid tick or returns `no_shared_arm_yaw_reference`, and transports `R_stand_ua` via chest world rotation when `yaw_ref != i0` (gated on finite unmasked chest orientation at both `i0` and `yaw_ref`, returning `undefined_arm_yaw_transport` otherwise).
- R10 collects residual channels from `available` (not just `solved`) arms and uses `r_stand_meta.i0` for the universal reference mask.
- R12 reads `hmd_yaw_stand_rad` from `r5[anchor_source]` using `or fallback` semantics, and Kotlin perturbed builders forward all new body/arm metadata fields.
- `CalibV34Coarse.kt` requires `hmdYawStandCleanRad.isFinite()` before choosing `stand_anchor_clean`.

### Rule 3: Wrist Rigidity and Uncorrelated Wrist Refusal (`r9_arms_solve.py` / `CalibV34ArmSolver.kt`)
- Adds `_forearm_evidence` / `computeForearmEvidence` to check wrist-to-elbow arc closure and split-half grip transfer conditional on the solved shoulder, elbow, and grip (`max(residual, transfer) < min(measured, predicted)`), returning `ok`, `no_wrist_motion`, `unobserved_wrist_rotation`, `unresolved_forearm_motion`, or `nonfinite_forearm_evidence` (fail-closed on any non-finite input or metric).
- Kotlin streams `computeForearmEvidence` in 2 passes (after an arithmetic count/weight pre-loop) with reused per-frame workspace buffers, eliminating `12x DoubleArray(nUsed)` heap spikes under `-Xmx128M`.
- Accepts bilateral Fisher polish only when both arms remain solved; snapshots and restores mutable context fields (`state_meta.ctx` in Python, `ArmCtxSnapshot` in Kotlin) around bilateral polish before running single-arm Fisher fallback (`refineSingleArmFisherFallback` / `_run_single_arm_w_fisher_refine`).
- Masks exported bones and mounting for available-but-unsolved arms while preserving `available=true`, `forearmEvidence`, residuals, RMS diagnostics, and Kotlin `extrasCache` entries (`r10RawResult`) so R10 can still evaluate local bad bouts.

### Rule 4: Tracker Auto-ID Swap Safety (`autoid_optional.py` / `CalibV34Regimes.kt`)
- `_estimate_head_to_ref_psi` / `estimateHeadToRefPsi` and `_compute_ref_right_local` / `computeRefRightLocal` return `null` / `None` instead of silent `[1, 0, 0]` or `0.0` fallbacks when the yaw path is missing.
- Requires `HIP` in movable slots for `ref_slot` (drops `CHEST`/`WAIST` fallback), gates thigh L/R width scoring on a valid `e_right_loc`, and drops the non-joint hip-to-ankle (`lr_sh`) L/R vote.
- Adds `_isolated_acceleration` / chunked `isolatedAcceleration` (reusing a bounded buffer in Kotlin, replacing only `+Inf` with `0.0` without hiding `NaN` residuals) and reruns identification on `win_mask & ~isolated` when isolated ticks exist; reports `autoidReason = "assignment_depends_on_isolated_motion"`, `autoidWithheldSamples`, and `autoidConfirmationMargin` if confirmation fails or changes the assignment.

## 4. Verification Gates

| Gate | Result | Notes |
|---|---|---|
| Python `run_unit_invariants.py --require-captures` | `14/14` PASS | `178.95s`, 0 skip, 0 fail |
| Kotlin `CalibV34*ParityTest` | `68/68` PASS | All 7 parity suites green |
| Kotlin `FloorRobustnessTest` | `8/8` PASS | Anti-phase and floor safety |
| Kotlin `ElbowMountAndLyingResetTest` | `7/7` PASS | Mount and anchor safety |
| Kotlin `FriendSwapAndKeepMaskFixesTest` | `10/10` PASS | Swap and keep-mask safety |
| Kotlin `:server:desktop:test` | `29/29` PASS | Desktop integration suite |
| Kotlin `BatchHeapLimit128MTest` | PASS | 0 OOM under `-Xmx128M` |
| Kotlin `PerformanceAndLeakSoakTest` | `3/3` PASS | Soak and leak checks |
| CMU SIL `run_cmu_sil_check.py --full --max-speed` | `27/27` PASS | Full simulation check |
| DGX Spark `48/48` replay gate | PASS | Zero diff vs `v4.1` (`normal`: 405 unchanged / 0 regressed; `eq0`: same 2 pre-existing `v4.1` flags) |
| `check_architecture.py` | PASS | `Ref$=0`, `API26=0`, top HotSpot method `buildProblemContext = 6561B < 7000B` |
| Round-2 Pro review (Python) | `APPROVE` | `P0=0`, `P1=0`, `P2=2` non-blocking |
| Round-2 Pro review (Kotlin) | `APPROVE` | `P0=0`, `P1=0`, `P2=0` |
| Live promoted Tier 3 check | PASS | `:server:spotlessCheck` PASS; `server/core` `93/93` (`CalibV34*ParityTest` `68/68`, `FloorRobustnessTest` `8/8`, `ElbowMountAndLyingResetTest` `7/7`, `FriendSwapAndKeepMaskFixesTest` `10/10`); `server/desktop` `29/29`; standalone `PerformanceAndLeakSoakTest` `3/3` (`2.652s`); standalone `BatchHeapLimit128MTest` PASS (`HEAP_EXIT=0`, 0 OOM); `check_architecture.py` PASS (`436/436` build classes / `427/427` JAR classes, `Ref$=0`, `API26=0`, top method `buildProblemContext=6561B < 7000B`); `gate_and_pr_check.py --pr-check` PASS; `py_compile` `26/26` OK (7 promoted `.py` + regenerated `final.sha`, LF, pure ASCII); `CODE_MAP.md` refreshed (`498/498` fresh, `0` drifted, `0` missing); portable smoke test (`-Xmx128M`, isolated fake home/config) HTTP `200` on `/api/ik/status` (`serverVersion="b1d67eef"`), ports `6969/21110/21111` released (`0/0` TCP/UDP), host config SHA-256 unchanged, `app.asar` contains `out/main/portable.mjs`, `4/4` launchers ASCII+CRLF, 4-way bit-exact `slimevr.jar` SHA-256 match. |

## 5. Known Unrelated Bucket 1 / Bucket 3 Baseline Items (Untouched)

These pre-existing or out-of-scope items remain explicitly outside Bucket-2 safety closure:
- `TrackerAssignmentTest`: `16/18`
- `UnifiedCalibrationChaosAndAllFlipTest`: `12/68` matrix fails
- `PhysicsProportionsCalibratorTest`: `11/24` (12 pre-existing + `testWarmStartExportMeasuredArmsAndSwapDetection`, which now returns a clean abstention `[]` after dropping the non-joint hip-to-ankle vote)

## 6. Release Artifacts

- Kotlin commit: `b1d67eef8` (`b1d67eef856d07e6ef92f13761ffad4f29bf04a5`, pushed `origin alpha/v2` `a6773a9a5..b1d67eef8`, exact 12 files, 0 protected files)
- `BuildConfigKt`: `GIT_COMMIT_HASH = "b1d67eef"`, `GIT_CLEAN = true`
- Server JAR size: `27,592,600 B` (`26.31 MiB`)
- Server JAR SHA-256: `7E4B73AD07C38995D9BD8B74E102655022C801C51CD88A0F7390D21567AB4885`
- Portable package: `dist/SlimeVR_Custom_Portable_b1d67eef8.zip`
- Portable size: `48,570,447 B` (`46.32 MiB`, 15 entries)
- Portable SHA-256: `259F3B461391E02CA2DFF3C31DEA83D63FF861F21F29C5A3C0C8C4E410FA0279`
