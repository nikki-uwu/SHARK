# SHARK v4.1 Bucket-2 Safety Closure Report (2026-12-31)

## 1. Why This Change Happened (The 30-Test Audit)

After `SHARK v4.1` shipped (`1e1b9a3` / `a6773a9a5`), `30` unmuted `server/core` tests remained red. Auditing their physical meaning rather than chasing green checkmarks split them into three distinct groups:

- **Bucket 1 (deferred):** Broken fake-data generators and physically unobservable stand-still floor/height tests that ask for geometry no rigid body can observe without motion.
- **Bucket 2 (shipped here):** Real safety invariants that a calibration solver must always satisfy regardless of how noisy or awkward a capture is:
  1. Do not flip healthy ankles during normal alternating gait.
  2. Do not flip an upper arm `180 deg` after a standing spin.
  3. Do not accept a garbage, frozen, or uncorrelated wrist track as a solved arm.
  4. Do not scramble tracker roles because of a brief bump or an exact left/right tie.
- **Bucket 3 (deferred):** Optical-only and weak-motion edge cases (`TrackerAssignmentTest`, chaos/all-flip matrix, legacy synthetic tests) outside upright inertial calibration safety.

An earlier overnight attempt tried to drive those 30 tests green together and was **discarded in full**: it introduced magic angle thresholds (`#13` ankle-flexion gate: `25 deg` knee bend, `10/15 deg` tilt, `0.35` median cosine), a Kotlin-only optical-hip bridge (`#16`), a public `enableRoleVerification` API bypass flag (default `true`, added so a bump test could disable role checks), loosened test tolerances (for example `Haar+drift`, `Short_150_6T`, `Mid-cal`, `SO(2)` `WAIST`), a wrong lateral-sway sign, an `R11` loop-abort bug, and `R5` Cauchy IRLS variants (`V1/V2/V3`) that weakened 9-tracker margins or falsely swapped real legs.

To replace that cleanly, independent prototypes were built directly over clean `1e1b9a3` / `a6773a9a5` with zero magic constants, zero public API bypasses, and zero tolerance loosening. Only verified, symmetrical zero-constant safety rules were promoted into Python (`4570bbb`) and Kotlin (`b1d67eef8`).

## 2. The Four Safety Rules (Plain Physics)

### Rule 1: Do Not Flip Healthy Ankles or Spread Quarantine (`R4` Polarity)
- **Failure mode:** Coarse yaw sampling and unguarded pairwise scoring could confuse anti-phase alternating leg motion with a flipped sensor, or let an improper reflection (`-I`) tie slip through as a bogus proper flip.
- **Physical invariant:** Compare every sensor pair across the full 168-point yaw/ry lattice with both lever arms clamped before scoring, only commit a flip when separation beats numerical noise, persists across both halves of cumulative energy, and passes a third-link identity witness when needed. Trial transforms run on a private copy so rejected flips never touch live signals. If identity is decisively refuted yet no single proper map is safe (such as a planar `Rz180`, `-I`, or `Rx180` tie), quarantine the sensor without flipping it.
- **Bug caught during parity/review:** In the synthetic `{CHEST=I, HIP=-I, L_TH=I}` test, both Python and Kotlin initially quarantined healthy `L_TH` because already-quarantined `HIP` stayed in `L_TH`'s partner pool. Fixing `refuted_identity` to exclude all already-applied (flipped or quarantined) sensors in an order-independent pass eliminated contagion while keeping real planar ties quarantined. Review also caught Kotlin mutating live `omegaMagDps` on rejected trials (fixed via array copy) and normalized conflict checks by each sensor's own energy.

### Rule 2: Do Not Flip an Arm `180 deg` After a Spin (`R7`/`R8`/`R9`/`R10`/`R12` Anchor)
- **Failure mode:** On `083107_AM`, `R7` and `R8` picked two different standing anchors (`t0 = 303.94 s` vs `clean = 37.22 s`), introducing a `78.5 deg` chest shear, `21.4 cm` shoulder shift, and `21x` variance blowup.
- **Physical invariant:** One shared anchor selector lives in `R7` and feeds `R8`, which exports the resolved anchor index, source, and chest yaw index to `R9`, `R10`, and `R12`. When an arm's valid yaw reference moves away from `i0`, `R9` transports `R_stand_ua` through the measured chest world rotation (gated on finite unmasked chest orientation at both timestamps, failing closed with `undefined_arm_yaw_transport` otherwise).
- **Bug caught during review:** Bounds checks on `i0` and validity checks on `CHEST` at `yaw_ref` were tightened so an invalid chest sample can never corrupt yaw transport, and `CalibV34Coarse.kt` requires a finite clean standing yaw before selecting `stand_anchor_clean`.

### Rule 3: Do Not Accept a Garbage or Uncorrelated Wrist (`R9` Arms)
- **Failure mode:** A smooth, frozen, or uncorrelated wrist could satisfy a partial fit and export bogus elbow/upper-arm bones.
- **Physical invariant:** After solving shoulder, elbow, and grip, check whether wrist-to-elbow arc closure and split-half grip transfer stay strictly smaller than both measured and predicted wrist motion (`max(residual, transfer) < min(measured, predicted)`). Refuse failed wrists cleanly (`no_wrist_motion`, `unobserved_wrist_rotation`, `unresolved_forearm_motion`, or `nonfinite_forearm_evidence`), mask their exported bones and mounting, and keep `available=true` plus raw residual diagnostics so `R10` can still detect local bad bouts. Bilateral polish is kept only if both sides stay solved; otherwise each side falls back independently after restoring its pre-polish context.
- **Bug caught during parity/review:** Python bilateral fallback originally snapshotted the wrong key (`_ctx` instead of `state_meta.ctx`), caught by `inv3`. Kotlin `computeForearmEvidence` was rewritten as a 2-pass streaming loop using reused buffers to remove `12x DoubleArray(nUsed)` heap spikes under `-Xmx128M`.

### Rule 4: Do Not Scramble Trackers on a Brief Bump (`R5` Auto-ID)
- **Failure mode:** A brief hub bump (`6.5 m/s^2` on `HIP`) or a missing heading path could bias role assignment, and a non-joint hip-to-ankle side vote could override missing thigh/hip geometry.
- **Physical invariant:** Missing heading/right-axis paths return `null`/`None` instead of fabricating `[1, 0, 0]` or `0.0`. The reference slot must be `HIP` (no chest/waist fallback), thigh left/right scoring requires a valid right axis, and the non-joint hip-to-ankle vote is dropped. When any movable tracker disagrees at its closest paired joint more than all peers combined on a sample (`closest > total_error - closest`), identification is rerun without those isolated ticks; if confirmation fails or changes the assignment, Auto-ID abstains (`assignment_depends_on_isolated_motion`). Only `+Inf` (missing partner) is replaced with `0.0` so `NaN` residuals are never hidden.

## 3. What Remains Deferred (Buckets 1 and 3)

- **Bucket 1 (broken synthetic inputs / unobservable stand-still tests):** Tests asking for floor height or full proportions without sufficient motion, or relying on outdated pre-`v4.1` synthetic assumptions. Left untouched pending dedicated test-audit cleanup.
- **Bucket 3 (optical-only and weak-motion edge cases):**
  - `TrackerAssignmentTest`: `16/18`
  - `UnifiedCalibrationChaosAndAllFlipTest`: `12/68` matrix fails
  - `PhysicsProportionsCalibratorTest`: `11/24` (12 pre-existing + `testWarmStartExportMeasuredArmsAndSwapDetection`, which now returns clean abstention `[]` after dropping the non-joint hip-to-ankle vote)

## 4. Verification Gates

| Gate | Result | Notes |
|---|---|---|
| Python `run_unit_invariants.py --require-captures` | `14/14` PASS | `178.95s`, 0 skip, 0 fail |
| Kotlin `CalibV34*ParityTest` | `68/68` PASS | All 7 parity suites green |
| Kotlin `FloorRobustnessTest` | `8/8` PASS | Anti-phase and floor safety |
| Kotlin `ElbowMountAndLyingResetTest` | `7/7` PASS | Mount and anchor safety |
| Kotlin `FriendSwapAndKeepMaskFixesTest` | `10/10` PASS | Swap and keep-mask safety |
| Kotlin `:server:desktop:test` | `29/29` PASS | Desktop integration suite |
| Kotlin `BatchHeapLimit128MTest` | PASS | `HEAP_EXIT=0`, 0 OOM under `-Xmx128M` |
| Kotlin `PerformanceAndLeakSoakTest` | `3/3` PASS | `2.652s`, soak and leak checks |
| CMU SIL `run_cmu_sil_check.py --full --max-speed` | `27/27` PASS | Full simulation check |
| DGX Spark `48/48` replay gate | PASS | Zero diff vs `v4.1` (`normal`: 405 unchanged / 0 regressed; `eq0`: same 2 pre-existing `v4.1` flags) |
| `check_architecture.py` | PASS | `436/436` build / `427/427` JAR classes, `Ref$=0`, `API26=0`, top method `buildProblemContext=6561B < 7000B` |
| `gate_and_pr_check.py --pr-check` | PASS | PR static checks green |
| `:server:spotlessCheck` | PASS | Formatting clean |
| `CODE_MAP.md` refresh | PASS | `498/498` fresh, `0` drifted, `0` missing |
| Portable smoke test (`-Xmx128M`) | PASS | Isolated fake home/config, HTTP `200` `/api/ik/status` (`serverVersion="b1d67eef"`), ports `6969/21110/21111` released (`0/0`), host config SHA-256 unchanged, `app.asar` has `out/main/portable.mjs`, `4/4` launchers ASCII+CRLF |
| Round-2 Pro review (Python) | `APPROVE` | `P0=0`, `P1=0`, `P2=2` non-blocking |
| Round-2 Pro review (Kotlin) | `APPROVE` | `P0=0`, `P1=0`, `P2=0` |

## 5. Reference: Promoted Files and Release Artifacts

### Commits & Constraints
- Python baseline -> promoted: `1e1b9a3` -> `4570bbb` (`py_compile` `26/26` OK, LF, pure ASCII)
- Kotlin baseline -> promoted: `a6773a9a5` -> `b1d67eef8` (`b1d67eef856d07e6ef92f13761ffad4f29bf04a5`, pushed `origin alpha/v2`)
- `BuildConfigKt`: `GIT_COMMIT_HASH = "b1d67eef"`, `GIT_CLEAN = true`
- Protected files untouched: `Bone.kt`, `server/core/build.gradle.kts`, `HumanSkeleton.kt`, `LiveSwapMonitor.kt`

### Release Artifacts
- Server JAR size: `27,592,600 B` (`26.31 MiB`)
- Server JAR SHA-256 (4-way bit-exact): `7E4B73AD07C38995D9BD8B74E102655022C801C51CD88A0F7390D21567AB4885`
- Portable package: `dist/SlimeVR_Custom_Portable_b1d67eef8.zip`
- Portable size: `48,570,447 B` (`46.32 MiB`, 15 entries)
- Portable SHA-256: `259F3B461391E02CA2DFF3C31DEA83D63FF861F21F29C5A3C0C8C4E410FA0279`
- Python manifest: `unified_proportions_and_mounting/final.sha` (26 `.py` entries, SHA-256 `B4B6D260691C8A5F4FFFD7F16B9028F7BDBB8487D981875368718CD85F733FDA`)

### Python Files (7 modules + `final.sha`)
- `unified_proportions_and_mounting/r4_polarity.py`
- `unified_proportions_and_mounting/autoid_optional.py`
- `unified_proportions_and_mounting/r7_coarse_search.py`
- `unified_proportions_and_mounting/r8_body_legs_solve.py`
- `unified_proportions_and_mounting/r9_arms_solve.py`
- `unified_proportions_and_mounting/r10_bad_segment_reject.py`
- `unified_proportions_and_mounting/r12_strap_offsets_obs.py`
- `unified_proportions_and_mounting/final.sha`

### Kotlin Files (9 main + 3 parity test loaders)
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

Parity test loaders (`server/core/src/test/java/dev/slimevr/tracking/processor/ik/`):
- `CalibV34BodyParityTest.kt` (wires `stand_anchor_clean.used_fallback`)
- `CalibV34ArmParityTest.kt` (wires `r5.stand_anchor_clean.*` and `resolveRStandAnchor` metadata)
- `CalibV34FlipObsParityTest.kt` (wires `resolvedHmdYawStandRad` from `rStandAnchorSource`)
