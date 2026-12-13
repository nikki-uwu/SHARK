# SHARK Master Technical Handoff (`alpha/v2 @ ebd6b198b`, Java-Only)

## 1. Current Release & Immutable Bookmarks

- **Active Live Server (`SlimeVR-Server`):** branch `alpha/v2`, HEAD `ebd6b198bc5c367c59d13df629c3894469f8812a` (`ebd6b198b`), release tag `v21.1.2-shark-alpha-v2`.
  - `dist\slimevr.jar`: `26,366,242` B (`25.14 MiB`), SHA-256 `189a55f33e25c7d096e90b9778445961c21ffa67bc9d8b9a04a9e8929e965ae0` (bit-identical Windows == DGX Spark).
  - Frozen fallback branch: `alpha/v1 @ 496bcd9ca` (tag `v21.1.2-shark-alpha-v1`).
- **Workbench (`SHARK`):** Step B `alpha/v2` Java-only cutover complete.
  - Immutable `v1` bookmarks on `origin`: `v21.1.2-shark-alpha-v1 @ f7d8b2b` (final `alpha/v1` + `shark_py/` mirror) and `alpha-v1-final @ f78ad51`.
  - Retired `shark_py/` (`94` tracked files removed; `0` code/test hits for `shark_py` or `numba`).
  - Rescued `7` pure-`tools/` test files (`54` tests) into `tools/tests/`; combined with the `35` tests across `4` existing `tools/test_*.py` files, all `tools/` tests pass **`89/89` PASS** (`28.24 s` on Windows base Anaconda `C:\Users\manok\anaconda3\python.exe`; `87/87` fast PASS in `16.04 s` on Spark `.venv`).
  - Added `--shark-off` (pure Java Stock overlay) to both `tools/EtalonReplayRunner.java` and `tools/RefSeededReplayRunner.java`, and `--calib-windows` (decoupled `check_user_proportions.py`) to `tools/EtalonReplayRunner.java` (`RefSeededReplayRunner.java` has `--shark-off` only).
  - Replay Viewer (`tools/Launch_SHARK_Replay_Viewer.cmd`, `tools/shark_replay_viewer.{py,html}`) defaults to Java (`alpha/v2`) on standard Python + JDK 17 with zero `shark_py` / `numba`.

---

## 2. Clean-Room Single-Engine Kotlin `alpha/v2` Architecture

- **Size & Structure:** `48` `ik/*.kt` files (`43,163` LOC, `-40.7%` vs `v1`); `231/231` JVM classes checked by `check_architecture.py` (max bytecode `4,043 B < 7,000 B`, `Ref$ = 0`, `API 26 = 0`).
- **Retired in `alpha/v2`:** `TinyOri`, `HighDisturbanceTrackerFilter` (`K9`), legacy `AutoHeadingRecovery.kt`, `BlindTrackerAutoId.kt`, and `shark_py/`.
- **Online Core:** `IkHeadingManager`, `FrontEndSignalBus`, `PostureAndStandingState`, `SharedRawPoseRing`, `YawGaugeLedger`, `BodyHeading`, `Svf4FastObserver` (`V3` `blendBody`-decoupled torso loop, `60 s` wall-age / `10 s` pause-cap calibration clock), `HeadingActuator` (per-arm state, `retainAcquisition`, `0.25 s` pre-acceptance physical disagreement retirement), `ArmHeading`, `ArmAcquisitionGuard`, `ShoulderMount`, `BackgroundReferenceEstimator` (`BackgroundSamples`, `BackgroundFilter`, `BackgroundWindow`, `BackgroundStraps`, `BackgroundBody`, `BackgroundArms` with independent `armEpochLeft`/`armEpochRight`, `5.9526 <= 6.0 MiB`), `OnlineTrackerPositionEstimator`, `OnlineMountingEstimator`, `SeatedLyingDriftEstimator` (`B2` `6 min` rollover, actual-time `40 ms` binning, accel-independent arm cutoff), `AnalyticalSmoothSpine` (`M2c`), `HmdRecenterGuard`, `TrackerAccelPolarityMonitor` (`WP1`), `SessionShiftDetector`, `LiveSwapMonitor`, `CooperativePacer`, `DspFilters`, `IkMath`, `IkDefaults`.
- **Upstream Transport Contract:** `Tracker.kt` trimmed `-80.1%` via Architectural Root-Cause Placement to minimal independent `lastAccelTickNs` / `accelReceiptTickNs()` freshness tracking, `getPhysicsRotation()` seqlocks, and `heartbeat()` vs `dataTick()` separation; `TrackerResetsHandler.kt` carries sideways `YZX` gimbal-lock fallback and signed `armUpY` supine/UI-reach Fix A.
- **Batch Calibration (Kept Separate for Phase 2):** `CalibLifecycle`, `CalibBatch`, `CalibRoles`, `StandLock`, `IkCaptureBuffer`, `FirstTimeSetupCalibrator`, `ContinuousMountingCalibrator`, `PhysicsProportionsCalibrator`, and `UnifiedCalibration*.kt` (`v21.1.2` `WP1`, saturation-gated stratified `ArmCoreset`, `720 deg` torso-travel arm-drift gate, `D2a` deep-squat `R4` attenuation + Auto-Mount `k_sta = 1.0`).

---

## 3. Verified Wave 3 Scorecards & Frozen Baselines

| Gate / Artifact | Exact Verified Result |
|---|---|
| **`SlimeVR-Server` Build & JUnit** | `979/979` JUnit PASS (`72` suites: `69` `:server:core` [`52` in `unit/`: `46 *Test.kt` + `6 *Tests.kt` incl. `TwinExtendedBackTests.kt`, `16` clean-room `alpha/v2` in `tracking/processor/ik/`, `1` `QuaternionTest.kt`] + `3` `:server:desktop`); `dist\slimevr.jar` = `26,366,242` B (`25.14 MiB`), SHA-256 `189a55f33e25c7d096e90b9778445961c21ffa67bc9d8b9a04a9e8929e965ae0` |
| **50k Tick Soak & `BgRef` Footprint** | `12.471 / 13.920 us/tick` 50k soak; `BgRef` `5.9526 <= 6.0 MiB` (`0 B` disabled / `< 6T`, `0 B/tick` ingest, `0 B/slice` solve) |
| **Architecture & `CODE_MAP.md`** | `check_architecture.py --check-codemap` PASS (`48` `ik/*.kt`, `43,163` LOC, `231/231` classes, max `4,043 B < 7,000 B`, `Ref$ = 0`, `API 26 = 0`; `0` missing / `0` drifted anchors) |
| **`42/42` Continuous Normal (`ref_v4_3`)** | `7,641,536` frames / `13.38 hr`, `ref_algo_hash = 224af55e7e3f`, `302.96 s` wall on 18-core Spark; `41`-cap Normal MAE **`7.0879 deg`** (body `6.3743`, arm `11.5403`, vs `v1` `8.6006 deg`, `73W/5L`); `#42` `100657` (`36.5 s` supine lying): `0` NaN/lockups/flips/`> 10 deg` (`0.000275 mm` stretch); `42/42` `.ref.npz` HIT, `0` NaN/lockups/flips, `maxLiveStretch = 0.000534 mm`, `maxRefStretch = 0.000000 mm` |
| **`42/42` Continuous `Eq0` (`ref_v4_3`)** | `41`-cap `Eq0` MAE **`2.1651 deg`** (body `1.6211`, arm `5.5595`, vs `v1` `2.3534 deg`, `6W/5L`); `0` NaN/lockups/flips, `maxLiveStretch = 0.000532 mm`, `maxRefStretch = 0.000000 mm` |
| **Frozen Normal Baseline** | `etalon/baseline_shark_v2.json` (`3,323,548` B, SHA-256 `df0071ad17de3114b5c4465bd5b128c2dd4b5887e4572b7cfa54f7f7c4857d3e`; self-diff `371/371` KPIs + `378/378` slots `UNCHANGED`, `max_abs_delta = 0.0`) |
| **Frozen `Eq0` Baseline** | `etalon/baseline_shark_v2_eq0.json` (`3,077,384` B, SHA-256 `a6409f182c6cdeea3e8c53220844517af44cfe0a2ad7d74b8ec677ce46a0b448`; self-diff `386/386` KPIs + `378/378` slots `UNCHANGED`, `max_abs_delta = 0.0`) |
| **Batch Calibration (`--calib-eval`)** | `etalon/baseline_shark_v2_calib.json` (`48,468` B, SHA-256 `3d6da358e6d2945aa2ae72cd77450ccc9ed1560e5ed7e9e705ebb30a1b900254`): `21/21` real (`cv_prop_mean = 3.645%`, `upper_arm_cv = 1.063%`, `eye_height_cv = 0.851%`), `15/15` synth (`max_foot_closure = 0.651 cm`), `5/5` `mount_arms`, `-Xmx128M` ballast `1.06 < 6.0 MB` |
| **CMU `120 Hz` SIL** | `27/27` PASS (`5.33 s`, `100.00%`, `0.000 mm` stretch) |
| **Canonical Proportions** | `check_user_proportions.py --verify` PASS (`5.58 s`, `etalon/user_proportions.json` SHA-256 `F811ACB5...1960` untouched) |
| **Pure-`tools/` Python Suite** | `89/89` PASS across all `tools/` tests (`54` rescued across `7` files in `tools/tests/` + `35` across `4` existing `tools/test_*.py`; `28.24 s`, Windows base Anaconda `C:\Users\manok\anaconda3\python.exe`); `87/87` fast PASS (`16.04 s`, Spark `.venv`) |

Archived `etalon/baseline_shark_v1.json`, `etalon/baseline_shark_v1_eq0.json`, and `etalon/baseline_shark_v1_calib.json` remain untouched alongside the frozen `v2` baselines.

---

## 4. Standard Commands (Java-Only `alpha/v2`)

```powershell
# Standard test tiers (tools/ pytest + Gradle)
C:\Users\manok\anaconda3\python.exe tools\run_suite.py --tier fast
C:\Users\manok\anaconda3\python.exe tools\run_suite.py --tier full --host auto

# Fast <2 s architecture, C2, Ref$, API 26 & CODE_MAP check
C:\Users\manok\anaconda3\python.exe tools\check_architecture.py --check-codemap

# 42/42 continuous Normal + Eq0 gate (--engine java default)
C:\Users\manok\anaconda3\python.exe tools\run_ref_spike_gate.py --all --layout 9 --engine java --mode both --max-speed --diff-baseline etalon\baseline_shark_v2.json

# CMU SIL & canonical user proportions
C:\Users\manok\anaconda3\python.exe tools\run_cmu_sil_check.py --full --max-speed
C:\Users\manok\anaconda3\python.exe tools\check_user_proportions.py --verify

# Interactive Java-only Replay Viewer (base Anaconda + JDK 17)
tools\Launch_SHARK_Replay_Viewer.cmd
```

---

## 5. Next Steps (Phase 2)

1. **Phase 2 Unified Calibration Refactor (`UnifiedCalibration*.kt`):** Clean-room refactoring and consolidation of `UnifiedCalibrationSolver.kt` and its 5 phase files (`14,941` LOC kept separate during the online `alpha/v2` rewrite), preserving `21/21` real / `15/15` synth / `5/5` `mount_arms` / `-Xmx128M` ballast parity against `etalon/baseline_shark_v2_calib.json` and `check_user_proportions.py --verify`.
2. **Stock `162 Hz` `LegTweaksBuffer` Foot-Sticking Fix:** Address slow-stepping/uncalibrated `10-24 cm` foot pinning unmasked once replay `dt` matched live VR cadence.
3. **Remaining Physical Boundaries & Friends Beta:** Review the remaining `5/5` physical boundaries documented in [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) (e.g., supine lying arm recovery with bed-contact guard, elevated swing `yStand` recovery, downstream shoulder/clavicle elevation bounds) and gather multi-user `6T`/`7T`/`BNO085`/`BMI270` beta feedback.

---

## 6. Key Reference Docs

- Clean-room `alpha/v2` report & scorecard: [results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md)
- Supine reset, elbow Auto-Mount (`D2a`) & WP1 polarity: [results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md)
- Source map: [CODE_MAP.md](CODE_MAP.md)
- Engineering handbook: [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md), [engineering_review/CHECKLIST.md](engineering_review/CHECKLIST.md), [engineering_review/REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md), [engineering_review/SIGNAL_DEBUG_PROTOCOL.md](engineering_review/SIGNAL_DEBUG_PROTOCOL.md)
- Full history & physical limits: [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md), [LESSONS_LEARNED.md](LESSONS_LEARNED.md)
