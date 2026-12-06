# SHARK Python (`shark_py`) <-> Kotlin (`SlimeVR-Server`) Porting Map

The original entries below map the SHARK compiled Python replay to the Kotlin server at `alpha/v1 @ 0b6adc1a4`. Kotlin paths refer to that pinned revision. The direct-call release produced byte-identical one- and three-thread dumps on both flagship captures. The Windows suite passed 66/66 tests and CMU SIL passed 27/27. [Corpus results](../progress.md).

## 1. Workflow (`MATLAB -> C` Rule)

Guard B (first-acquisition arm hold) maps `shark_py/shark/arm_acquisition.py` 1-to-1 to `ArmAcquisitionGuard.kt` + `BackgroundReferenceEstimator.kt` / `AutoHeadingRecovery.kt` in `SlimeVR-Server`. The Dec 5 optical pose-anchor recurrence subsystem was removed from both repos while preserving Guard B and the zero-allocation helpers (`PackedQuaternion.kt`, `Tracker.writeRotationXyzw`, `HighRateRecorder.containsControllerToken`).

Wave 4A+4B (`antiUnwind G5_FINAL`, `F4_G45_acc24_halfLR` reconciled with Guard B + 2-Channel bent-elbow Ch2, `calEdgeLocked` + soft-hint manual yaw reset, `M3` `gPrior` decay, `M4a` 3D strap re-anchor) is now landed in `shark_py/` (`auto_heading_recovery.py`, `otpe.py`, `bg_reference_estimator.py`, `arm_acquisition.py`, `ik_heading_manager.py`, `io/replay_runner.py`), with the 1-to-1 Kotlin port pending `nikki`'s go.

1. **Design and prove in `shark_py/` first:** Implement new physics, filters, calibration stages, or fixes in `shark_py/` (flat NumPy SoA + `@njit(cache=True)` kernels).
2. **Clear full parity and regression gates in Python:** Run `pytest shark_py/tests/` and `python -m shark_py` (`verify-clean`, `calib-eval`, `cmu-sil`, `replay`, `equalize`, `spike-gate`) against all `28/28` curated captures and synthetic cases.
3. **Port 1-to-1 to Kotlin (`SlimeVR-Server/`):** Translate each modified block into its exact Kotlin class/method below, preserving primitive-array layouts, precision casts, lock ordering, and hot-path allocation/bytecode budgets.
4. **Verify Kotlin parity and runtime hygiene:** Run Gradle Tier-1 parallel suite (`-PexcludeSoak`), standalone Tier-2 soak (`PerformanceAndLeakSoakTest`), `tools/gate_and_pr_check.py --pr-check`, and cross-engine replay diff vs `shark_py/`.

> **Historical reference:** Git commit `c97d071` retains the original `97,005`-line verbatim Java-style mirror in git history (`git show c97d071:shark_py/<path>`) whenever line-by-line comparison against the pre-compaction mirror is needed.

### Source size by implementation stage

| Python source | `c97d071` | Compact Stage 2 | Compiled-loop release |
|---|---:|---:|---:|
| `slimevr/` foundation | 13,238 | 2,429 | 6,253 |
| `shark/` physics and calibration | 65,404 | 10,179 | 27,518 |
| `io/` and package entrypoints | 9,893 | 1,910 | 3,159 |
| `tests/` | 8,470 | 1,763 | 2,063 |
| **Total Python lines** | **97,005** | **16,281** | **38,993** |

The Stage 2 counts describe the compact kernels before the frame loop was compiled. The new code includes typed state, compiled frame updates and reusable work buffers. Historical line-count pairs in the module tables refer to `c97d071` and Stage 2. Current code is indexed by symbol.

---

## 2. Global State, Type & Convention Map

### Data & Execution Conventions

| Concept | `shark_py/` Canonical Form | `SlimeVR-Server @ 0b6adc1a4` Equivalent | Boundary / Precision Rules |
|---|---|---|---|
| Quaternion | `float64[4]` in **`[w, x, y, z]`** (`IDENTITY=[1,0,0,0]`) | `ktmath.Quaternion(w, x, y, z)` (`Float`) or primitive `DoubleArray`/`FloatArray` | Convert `[x,y,z,w]` ONLY at `SLIMEHR1`/`SLIMELV2` binary I/O, `TinyOri` 5 Hz rings, `BlindTrackerAutoId`/`SessionShiftDetector` SoA ingest, and `scipy` boundaries. |
| 3D Vector | `float64[3]` in `[x, y, z]` | `ktmath.Vector3(x, y, z)` (`Float`) or flat `DoubleArray(3)` / `FloatArray(3)` | Right-handed Y-up: `+Y` up, `-Z` forward (`HMD` forward = `-R[:, 2]`). |
| 3x3 Matrix | Flat `float64[9]` row-major `[xx,yx,zx, xy,yy,zy, xz,yz,zz]` | `DoubleArray(9)` (IkMath/solvers) or `ktmath.Matrix3` | Column `j` is `(m[j], m[3+j], m[6+j])`; row 1 (world-up in body) is `m[3..5]`. |
| Skeleton SoA | `bone_local_rot(65,4)`, `bone_rot_offset(65,4)`, `bone_global_rot(65,4)`, `bone_head/tail_pos(65,3)`, `cparams(65,8)` | `Bone` tree (`BoneType 0..64`, `Constraint` nodes) + `SkeletonConfigOffsets/Toggles/Values` | `HumanSkeleton` owns offsets/toggles/values directly (Java `HumanPoseManager` wrapper stripped). |
| Hot kernels | Compiled frame stages receive module state and reusable work arrays | Preallocated primitive arrays and the Kotlin BgRef arena | Keep allocations out of 200 Hz and 50 Hz work. Pin each native math library to one thread. |
| Numeric Invariants | `FTZ=1e-20`, `EPS=1e-6`, `F32_EPS=1.1920928955078125e-7`, `ETA_HALF_PI=1.5707964` | `IkMath` / `ktmath` constants + explicit `f32(...)` casts where Kotlin uses `Float` | Hemisphere-align `mat3 -> quat` (`dot(q, ref) >= 0`); always use `interpR` (shortest-arc, never `ktmath` `interpQ`/`lerpQ`). |
| IMU Slots & Edges | `0:HIP, 1:WAIST, 2:CHEST, 3:L_TH, 4:R_TH, 5:L_SH, 6:R_SH, 7:L_UA, 8:R_UA`; 8 tree edges + `E8` (`HIP->CHEST`) | `IkDefaults` / `OnlineTrackerPositionEstimator` (`NUM_TRACKERS=9`, `TOTAL_EDGE_SLOTS=9`) | Single-source `O24_PERM(24,3)` / `O24_SIGN(24,3)` / `apply_o24_vec3` in `slimevr/tracker.py` (re-exported by `IkDefaults` & polarity monitor). |
| CPU execution | Three replay threads by default. Torch loads only for explicit GPU work. | Kotlin frame thread and background workers | Single-thread verification executes the same boundary handlers inline. Compare complete `SLIMELV2` bytes across thread modes. |
| Unified Reset Hooks | `on_full_reset`, `on_yaw_reset`, `on_mounting_reset(yaw_reset_included)`, `on_recenter_shift`, `set_paused_for_tracking`, `on_unpause_tracking` | Matching lifecycle hooks dispatched from `IkHeadingManager` & `HumanSkeleton` | Every stateful online module implements its exact hook subset; never reset persistent calibration counters on transient pause. |

### Compiled replay boundaries

`io/replay_runner.py` builds the per-recording state and passes it into `shark/ik_heading_manager.py`. `step_chunk_njit` advances frames through sensor ingest, estimation, skeleton constraints, LegTweaks and telemetry. Its helpers receive the module state they use. Auto-heading, mounting, spine IK and the disturbance filter own their reusable numeric work arrays.

Full replay and reference-seeded Equalize share this loop. With `num_threads=3`, the frame thread advances to the next recorded event, a second thread handles BgRef solves, and a third handles TinyOri and LiveSwap work. With `num_threads=1`, the same events execute inline. Reset boundaries synchronize outstanding work before changing state.

At a BgRef trigger, `bgref_snapshot_for_solve_njit` captures the estimator's solve epoch, reset counter and recenter generation. `bgref_advance_publish_njit` validates those same values when the result is due. The HMD guard has its own recenter counter. Seated drift updates internally every tick, while `SLIMELV2` exposes the last published estimate on Kotlin's block, anchor and lifecycle events.

### Standing Kotlin Porting Checklist (Global Traps)

- **Zero allocation & JIT size:** Keep `200 Hz` and smoother hot methods at `0 B/tick` allocation and `< 8,000 B` HotSpot C2 bytecode (`javap -c` check; watch `-Xvalue-classes` accidental boxing).
- **Avoid `Ref$*` closure boxing:** Never capture mutable `var`s inside `synchronized { ... }` lambdas on hot paths; extract primitive-parameter helper methods.
- **Lock hierarchy & memory cap:** `AutoHeadingRecovery` strictly obeys `inferScratchLock -> ringLock -> applyStateLock`. `BackgroundReferenceEstimator` uses a lock-free SPSC ring + `arenaLock` / `publishLock` with lazy primitive `Arena <= 6.50 MiB` (`6,815,744 B`; current `6,800,245 B`, `+216 B` from Wave 4A `F4` accumulators).
- **Bone & slot parity:** Use `Bone.setRotation()` on `rotationOffset`-bearing bones (`chestTrackerBone` when `!hasDedicatedUpperChest`) vs `setRotationRaw()` on offset-free bones; resolve `waistSlot` in stock-FK priority (`waist -> chest -> hip -> upperChest`) with true `hasSeparateWaist`; preserve Pass-1/Pass-2 constraint save/restore.
- **Subnormal & multi-rate hygiene:** Flush decaying IIR states `< 1e-20` (FTZ); read unfiltered `Tracker.getPhysicsRotation()` in online physics estimators; use wall-clock/`tps`-adaptive staleness gates (`50-1000 Hz`) paired with G1 bit-identical optical freeze checks; check `status.sendData` + `.isImu()`/`.hasAcceleration`.
- **Decoupling & safety:** Feed causal downstream consumers pre-BgRef `getOnlineAppliedYawDeg()`; gate 6-DoF arm closure on `chestCredible`; never run batch `stopAndSolve()` synchronously on the pose thread; maintain Android API-26 compatibility.

### Canonical `Float` (`f32`) vs `Double` (`f64`) Parity Boundaries

| Module | `Float` (`f32`) / `[x,y,z,w]` Boundary Detail |
|---|---|
| `slimevr/math_quat.py` | `ktmath` `Quaternion`/`Vector3` are `Float`; preserve `f32(...)` casts on `ETA_HALF_PI`, `F32_EPS`, and `applyOutcomeToSkeleton` angles. |
| `io/slimebin_feeder.py` | `SLIMEHR1` (`32+776 B`) and `SLIMELV2` (`32+1,288 B`) serialize `[x, y, z, w]` `float32`; convert to canonical `[w, x, y, z]` `float64` on load. |
| `shark/tiny_ori.py` & `auto_heading_recovery.py` | 5 Hz TinyOri rings store `float32` `[x, y, z, w]`; CPU GEMM runs FP32 (`2.39e-5 deg` max diff vs Kotlin); CUDA path enforces `allow_tf32=False`. |
| `shark/bg_reference_estimator.py` | `_Arena` stores compact `float32` ring arrays (`6,800,245 B` total); promote every `float32` read to `np.float64(...)` inside `@njit` kernels. |
| `shark/calib_proportions.py` & `calib_mounting.py` | Preserve `f32` casts on `r_al`, `proposedMeters`, upright gates (`0.965/0.94/0.90`), belly-pinch `af/kf/rl`, `yaw_st`, `phiRad[k]`, and `0.70` shin/foot gate. |
| `shark/blind_tracker_auto_id.py`, `live_swap_monitor.py`, `session_shift_detector.py` | SoA ingest buffers expect `[x, y, z, w]`; `polBackupSlotA` is `float32`; convert at skeleton-ingest boundaries only. |

### Exact Per-Tick Execution Order (`HumanSkeleton.update_pose` & `IkHeadingManager`)

1. `StayAligned` tick (skips any tracker controlled by SHARK).
2. `IkHeadingManager.pre_update_pose(now_ns)`:
   - Pause check -> `HmdRecenterGuard.update` (dispatches recenter/stabilizing hooks to all online modules) -> `300 s` `max_calib_duration` auto-stop -> `hmd_stabilizing` fan-out.
   - If `ContinuousMountingCalibrator.is_active`: `mounting.tick_from_skeleton`; else: `TrackerAccelPolarityMonitor` -> `AutoHeadingRecovery.ingest_pre_heading` -> (if `!hmd_stabilizing`: `OTPE.update` -> `OnlineMounting.ingest` -> `BackgroundReferenceEstimator.ingest` + apply valid `BgRefResult` to `OTPE`, `AutoHeadingRecovery`, `OnlineMounting`).
   - `SessionShiftDetector.ingest` -> `LiveSwapMonitor.ingest` -> batch calibration capture ticks (`PhysicsProportionsCalibrator`, `FirstTimeSetupCalibrator`).
3. `HumanSkeleton.update_transforms()` (reads tracker rotations/positions into bones).
4. `IkHeadingManager.apply_auto_heading_downstream(now_ns)`: step K9 `HighDisturbanceTrackerFilter`, apply AH yaw + OM + K9 corrections, then call `HumanSkeleton.recompute_extended_models_post_auto_heading(...)`.
5. `HumanSkeleton.update_bones()` (topological DFS FK pass).
6. Pass-1 `HumanSkeleton.apply_constraints(False)` (with pre-spine & pre-arm rotation snapshots preserved).
7. `IkHeadingManager.apply_spine_ik(now_ns)` (`AnalyticalSmoothSpine`); if spine bones changed, run conditional Pass-2 `apply_constraints(False)`.
8. `HumanSkeleton.update_computed_trackers(now_ns)`.
9. Pause early-exit guard.
10. `LegTweaks.tweak_legs` (mutates ONLY the 5 computed lower-body trackers) -> `IkHeadingManager.post_update_pose(now_ns)` (4 Hz snapshot refresh + telemetry).

### Unified Reset-Hook Matrix (Online Modules)

| Module | `on_full_reset` | `on_yaw_reset` | `on_mounting_reset` | `on_recenter_shift` | `set_paused` / `on_unpause` |
|---|---|---|---|---|---|
| `OTPE` (`otpe.py`) | Yes (opt `skeleton`) | Yes (opt `warmup_s`) | Yes (`yaw_reset_included`) | Yes | Yes / Yes |
| `AutoHeadingRecovery` | Yes | Yes | Yes (`yaw_reset_included`) | Yes | Yes (+calib pause) / Yes |
| `SeatedLyingDriftEstimator` | Yes (`reset`) | Yes | Yes | Yes | Yes (+calib pause) / Yes |
| `HighDisturbanceTrackerFilter` | Yes | Yes | Yes | Yes | Yes / Yes |
| `OnlineMountingEstimator` | Yes | Yes | Yes | Yes | Yes / Yes |
| `AnalyticalSmoothSpine` | Yes (`reset`) | Yes | No (reset via full) | Yes | Yes / No |
| `HmdRecenterGuard` | `reset()` | No | No | Self-generated | Yes (keeps counts) / Yes |
| `TrackerAccelPolarityMonitor` | Yes | Yes | Yes | Yes | Yes / Yes |
| `BackgroundReferenceEstimator` | Yes (clears priors) | Yes | Yes (`mount_only` vs `mount+yaw`) | Yes | Yes / Yes |

---

## 3. Python-to-Kotlin module tables

Path shorthands in `SlimeVR-Server @ 0b6adc1a4`:
- `KTM` = `server/core/src/main/java/io/github/axisangles/ktmath/`
- `PROC` = `server/core/src/main/java/dev/slimevr/tracking/processor/`
- `SKEL` = `server/core/src/main/java/dev/slimevr/tracking/processor/skeleton/`
- `CFG` = `server/core/src/main/java/dev/slimevr/tracking/processor/config/`
- `STAY` = `server/core/src/main/java/dev/slimevr/tracking/processor/stayaligned/`
- `IK` = `server/core/src/main/java/dev/slimevr/tracking/processor/ik/`
- `TRK` = `server/core/src/main/java/dev/slimevr/tracking/trackers/`

### 3.1 `slimevr/` Foundation (`7` files: `13,238 -> 2,429` L)

| `shark_py` File (`c97d071 -> Stage 2` L) & Key Blocks | `SlimeVR-Server @ 0b6adc1a4` Mapping | State Arrays / Fields & Boilerplate Stripped | Critical Kotlin Porting Traps | Parity Verification Hook |
|---|---|---|---|---|
| `slimevr/__init__.py` (`114 -> 25`) Lazy PEP 562 package exports | N/A (package facade) | Static eager import list replaced by `__getattr__` map | Keep lazy to avoid circular imports and startup bloat | `pytest shark_py/tests/test_stage0_foundation_parity.py` |
| `slimevr/math_quat.py` (`1,934 -> 324`) `@njit` `qmul_s`, `qinterp_r_s`, `qto_mat3_s`, `mat3_to_q_s`, `q_from_euler_s`, `hmd_yaw_rad`, `vertical_yaw_rad`, thin `Quaternion`/`Vector3` | `KTM/{Quaternion,Vector3,Matrix3,EulerAngles}.kt` (`Quaternion`, `Vector3`, `Matrix3`, `EulerOrder`) | Flat `float64[4]`/`[3]`/`[9]` kernels; stripped immutable operator-overload wrappers on hot paths | Always use `interpR` (shortest-arc via `twinNearest`), never `interpQ`/`lerpQ`; match `f32` precision where `ktmath` uses `Float`; hemisphere-align `mat3_to_q` | `test_stage0_foundation_parity.py::test_math_quat_parity` |
| `slimevr/bone.py` (`1,301 -> 327`) `BoneType`, `BodyPart`, `build_topology`, `build_default_constraints`, `@njit` `fk_update_njit`, `fk_constraints_njit`, `set_bone_rot[_raw]_njit` | `PROC/{Bone.kt,BoneType.java,Constraint.kt,TransformNode.kt}`, SolarXR `BodyPart.java` | Flat `(65,4)`/`(65,3)`/`(65,8)` SoA arrays + DFS `bone_order(65,)`; stripped 65 per-bone object graphs & listeners | `setRotation()` applies `rotationOffset` (`chestTrackerBone` when `!hasDedicatedUpperChest`); `setRotationRaw()` skips offset; never touch `Bone.kt` unless asked | `test_stage0_foundation_parity.py::test_bone_and_constraints_parity` |
| `slimevr/tracker.py` (`1,931 -> 430`) `Tracker`, `TrackerPosition`, `TrackerStatus`, `O24_PERM/SIGN`, `apply_o24_vec3`, `@njit` adjust/reset/accel kernels | `TRK/{Tracker,TrackerPosition,TrackerStatus,TrackerResetsHandler,TrackerFilteringHandler,TrackerUtils}.kt` | Flat preallocated `rot/physics_rot/raw_rot/acc/pos` + fix quats (`left_fix` cached); stripped device/network/filter plumbing | Online physics must read unfiltered `getPhysicsRotation()`; check `status.sendData` (`OK`/`BUSY`), `.isImu()`, `.hasAcceleration`; single-source O24 table | `test_stage0_foundation_parity.py::test_tracker_parity` |
| `slimevr/human_skeleton.py` (`3,706 -> 682`) `HumanSkeleton`, exact 10-step `update_pose`, `recompute_extended_models_post_auto_heading`, Pass-1/2 constraints, reset APIs | `SKEL/HumanSkeleton.kt`, `PROC/HumanPoseManager.kt`, `CFG/{SkeletonConfigManager.kt,SkeletonConfigOffsets/Toggles/Values.java}` | Flat SoA bone arrays + `offsets(21,)`, `toggles(12,)`, `values(6,)`, `pre_spine_rot(12,4)`, `pre_arm_rot(12,4)`; merged `HumanPoseManager` | Preserve exact 10-step `update_pose` order, `waistSlot` stock-FK priority (`waist->chest->hip->upperChest`), true `hasSeparateWaist`, Pass-1/2 constraint save/restore, `0.000000 mm` bone stretch | `test_stage0_foundation_parity.py::test_human_skeleton_and_stay_aligned_parity` |
| `slimevr/stay_aligned.py` (`1,572 -> 245`) `StayAligned`, `StayAlignedConfig`, `StayAlignedTrackerState`, `@njit` `stay_aligned_adjust_tick` | `STAY/StayAligned.kt`, `StayAlignedDefaults.kt`, `STAY/{adjust,poses,trackers}/*.kt` | Flat per-tracker state vector + `RelaxedPoseConfig`; collapsed 14 visitor/pose helper classes into 1 kernel | Must skip SHARK-controlled trackers (`shouldPauseStockStayAligned` / `isTrackerControlledByShark`); match `hideYawCorrection` toggle | `test_stage0_foundation_parity.py::test_human_skeleton_and_stay_aligned_parity` |
| `slimevr/leg_tweaks.py` (`2,680 -> 396`) `LegTweaks`, `LegTweaksConfig`, `@njit` `leg_tweaks_{pre_update,solve_lower_body,tweak_legs}` | `SKEL/{LegTweaks,LegTweaksBuffer}.kt` | Per-instance flat ring arrays (zero module globals); collapsed `LegTweaksBuffer` object frames into flat arrays | Mutate ONLY the 5 computed lower-body trackers (hip, L/R knee, L/R foot), NEVER any `Bone`; pass raw `b_frot` (pre-foot-plant) into floor-clip helper | `test_stage0_foundation_parity.py::test_leg_tweaks_and_capture_buffer_parity` |

### 3.2 `shark/` Core Algorithms & Calibration (`20` files: `65,404 -> 10,179` L)

| `shark_py` File (`c97d071 -> Stage 2` L) & Key Blocks | `SlimeVR-Server @ 0b6adc1a4` Mapping | State Arrays / Fields & Boilerplate Stripped | Critical Kotlin Porting Traps | Parity Verification Hook |
|---|---|---|---|---|
| `shark/__init__.py` (`294 -> 46`) Lazy PEP 562 package exports | N/A (package facade) | Static re-export list replaced by lazy `__getattr__` | Keep lazy so CLI & CPU paths never eagerly import `bg_reference_estimator` or `torch` | `python -m shark_py verify-clean` |
| `shark/ik_math.py` (`1,941 -> 986`) `@njit` `hmd_yaw_rad*`, `vertical_yaw_rad*`, `safe_so3_log_vec`, `project_to_so3`, `svd_2x2_scatter`, `huber_2d_yaw_align`, `cyclic_jacobi_symmetric`, `solve_spd_cholesky`, `solve_from_cholesky_in_place`, `so3_exp`, `so3_log`, `rot_y_mat3`, `swing_twist_yxz`, `mat3_mul*`, `OCTAHEDRAL_O24_MATS`, `zp_filtfilt_{exact,quat}`, `zp_svf4_and_accel`, `central_diff{1,2}_non_uniform` | `IK/IkMath.kt` (`object IkMath`) | Stateless flat-buffer FP64 kernels (Wave 3 SO(3)/O24/Cholesky additions, backward-compatible with `step_chunk_njit`) | `OCTAHEDRAL_O24_MATS` (`0=I,1=Rx180,2=Ry180,3=Rz180`) is distinct from `tracker.py` `O24_PERM`; `zp_filtfilt_quat` operates on `[w,x,y,z]` with hemisphere alignment; zero-norm quats fall back to identity mat3 (`>= 1e-24`) | `test_stage0_foundation_parity.py::test_ik_math_parity` |
| `shark/ik_capture_buffer.py` (`1,538 -> 248`) `IkCaptureBuffer`, `IkSkeletonCaptureHelper`, `HandFallbackCache`, `resolve_controller_tracker` | `IK/IkCaptureBuffer.kt` (`IkCaptureBuffer`, `IkSkeletonCaptureHelper`, `HandFallbackCache`) | Lazy geometric `1.5x` SoA (`2048 -> 24,000` frames), half-compaction + interval doubling; stripped boxed frame lists | 200 Hz (5 ms min), 40 ms heartbeat, 100 ms stale gate; exact L/R controller anti-aliasing (`exclude`); free buffer via `release()` after batch solve | `test_stage0_foundation_parity.py::test_leg_tweaks_and_capture_buffer_parity` |
| `shark/calib_unified*.py` (`calib_unified.py` 195 L + `calib_unified_types.py` 1,324 L + `calib_unified_s012.py` 4,873 L + `calib_unified_s012_kernels.py` 994 L + `calib_unified_map.py` 3,306 L + `calib_unified_map_kernels.py` 2,219 L; 46 `@njit` total) `UnifiedCalibrationSolver`, Stage 0A-4 + Card-6 `CS_c065_sb07_q60` + `Z_2` + Exogenous Kalman Floor Tie-In + K1-K5 kernels | `IK/UnifiedCalibrationSolver.kt` (Wave 3) | Vectorized NumPy `(N,3,3)` stage drivers + immutable `MapProblem`/`FrozenWeights` NamedTuples + coarse K1-K5 `@njit(nogil=True, cache=True)` kernels; zero scratch arenas | Keep `O_24` in `ik_math` order; call `PreprocessedCapture.release()` before wrist targets (`< 6 MB` RSS); preserve `ik_math.solve_spd_cholesky` clamp semantics, Card-6 literals (`P_copl=0.065`, `N_eff` on squat-gated priors only, `Student-t(1)` R8 `0.07/0.06`), and module-global `compute_floor_tie_in_state` | `test_wave3_unified_calib.py` (68/1skip) & `test_wave3_refactor_contracts.py` (9/9) |
| `shark/calib_proportions.py` (Wave 3 thin wrapper) `PhysicsProportionsCalibrator`, delegates to `UnifiedCalibrationSolver` | `IK/PhysicsProportionsCalibrator.kt` | Uses `IkCaptureBuffer` SoA -> `CaptureInput` -> `UnifiedCalibrationSolver`; exposes `get_last_solved_strap_warm_start` | Call `get_adjusted_rot()` on resolved L/R hand trackers before buffer ingest; preserve zero-reject soft-prior contract (`ll_gamma <= 0.55` honest low observability); never run `stopAndSolve()` synchronously on pose thread | `test_wave3_unified_calib.py`, `test_batch_calib_parity.py`, `python -m shark_py calib-eval` |
| `shark/calib_mounting.py` (Wave 3 thin wrapper) `ContinuousMountingCalibrator`, live StandLock `StandAnchorInput(has_explicit_stand_window=False)` -> `UnifiedCalibrationSolver`, `applyOutcomeToSkeleton` | `IK/ContinuousMountingCalibrator.kt` | `IkCaptureBuffer` (`24,000` cap) + standing/walk rings -> `UnifiedCalibrationSolver`; OTPE `load_warm_start_per_edge_guarded` | Never call `lt.reset_floor_level()` in `applyOutcomeToSkeleton` (Floor Fix `7fa2fb9`); `is_live_stand_lock` uses `has_explicit_stand_window=False`; `tickFromSkeleton` reads reference-adjusted accel | `test_wave3_unified_calib.py`, `test_batch_calib_parity.py`, `python -m shark_py calib-eval` |
| `shark/calib_first_time_setup.py` (Wave 3 thin wrapper) `FirstTimeSetupCalibrator`, 2-step auto-ID -> `PhysicsProportionsCalibrator` / `UnifiedCalibrationSolver` | `IK/FirstTimeSetupCalibrator.kt` | `IkCaptureBuffer` (hand rot+reset enabled) + `OTPE` warm-start handoff | Always pass `yFloorM = 0.0`; call `get_adjusted_rot()` on resolved L/R hands; skip duplicate re-solve when `matchesSolvedCanonical` or `keepAssignedUnswapped`; exclude external 6-DoF optical from `isPhysicalBodyImu` | `test_wave3_unified_calib.py`, `test_batch_calib_parity.py`, `python -m shark_py calib-eval` |
| `shark/blind_tracker_auto_id.py` (`4,074 -> 528`) `BlindTrackerAutoId`, `EvalWorkspace`, `solveFromCapture*`, `checkAssignedSwapsFromSoa*`, `@njit` coupling/hand-sphere/DFS-tree kernels | `IK/BlindTrackerAutoId.kt` L1-3660 (`BlindTrackerAutoId`, `Topology`, `EvalWorkspace`, `AutoIdResult`, `SwapEvalResult`) | Flat `a_s(k,ns,3)`, `r_s(k,ns,9)`, `k_s(k,ns,9)`, `pf(k,k,10)`, `hf(k,10)`; retains `polBackupSlotA (float32)` | HMD `rhFilt` uses 2nd-order `zeta=0.7071` + per-frame `project_to_so3`, tracker `r_s` uses 4th-order `zp_svf4_and_accel` WITHOUT SO(3) projection; HMD activity energy uses `|a_hmd|` only; `_tsc` subtracts gravity `-0.50` separately after `-2.5*log1p(c)` | `test_batch_calib_parity.py` (T6/T7/T9 auto-ID & swap suites) |
| `shark/live_swap_monitor.py` (`1,762 -> 277`) `LiveSwapMonitor`, `applySwapToSkeleton`, `fillSkeletonTrackers`, `live_swap_ingest_njit`, `live_swap_snapshot_njit` | `IK/BlindTrackerAutoId.kt` L3661-4602 (`LiveSwapMonitor`), `ContinuousMountingCalibrator.kt` L481-493, `IkHeadingManager.kt` L1468-1509 | Preallocated 11-buffer `CAP=1800` SoA ring + eval copy + `_p43(43,)` scratch; re-exports `HandFallbackCache` from `ik_capture_buffer.py` | Match Kotlin input rounding and the 50 ms hand freshness decision. Convert `[w,x,y,z] -> [x,y,z,w]` at SoA ingest; read `head.get_adjusted_rot` (avoid 1-frame-stale `head.rot`); preserve hip->waist & chest->upper_chest fallbacks; restore `polBackupSlotA` in `finally` under `_eval_lock` | `test_batch_calib_parity.py` (swap & polarity suppression tests) |
| `shark/session_shift_detector.py` (`1,411 -> 268`) `SessionShiftDetector`, `@njit` `step_sample_njit`, `evaluate_window_njit`, `evaluate_mid_session_njit` | `IK/SessionShiftDetector.kt` (`SessionShiftDetector`, `ShiftSnapshot`, Phase-1 & Phase-2 evaluators) | Flat `_sf(17,)`, `_si(18,)`, `_bf(2048,7)`, `_bs(2048,7,7)`, `_bm(2048,16)`, `_ys(250,)`; stripped per-frame objects | Convert `[w,x,y,z] -> [x,y,z,w]` at `ingest_from_skeleton` only; flush transient state on invalid/paused/stale HMD BEFORE `0.019 s` 50 Hz early-exit; recompute `is_bend` vs final `y_stand`; Phase-2 2-hit requires same leg slot within `120 s` & `>= horizon - 1e-9` | `test_batch_calib_parity.py` (real walk + Phase-1/Phase-2 shift tests) |
| `shark/otpe.py` (`5,257 -> 778`) `OnlineTrackerPositionEstimator`, `solve_batch_zp_svf4_warm_start[_streaming]`, `build_anat_cold_priors`, single-dispatch `@njit` SVF4+BCLS+Cauchy-IRLS+verify/slip kernel | `IK/OnlineTrackerPositionEstimator.kt` (`OnlineTrackerPositionEstimator`, `EdgeDef`, `StrapSnapshot`) | Zero-copy flat views `a_f(27,)`, `k_f(81,)`, `gram(9,36)`, `rhs(9,6)`, `u_hat(9,6)`, `gram_ch(9,)`, `u_ch_hat(3,)` | `0 B/tick`, `< 8,000 B` hot method cap, `1e-20` FTZ on SVF4/COM filters; preserve `MOUNT_ROT_APPLY_MIN_DEG` / `INVALIDATE_DEG` delta checks, `E0` disturb cooldown, and `AUX_E8_POST_LOCK_GRACE_S`; keep `u_heading_arm` separate from `u_hat` | `test_online_core_parity.py::test_otpe_online_and_batch_parity` |
| `shark/auto_heading_recovery.py` (`6,353 -> 943`) `AutoHeadingRecovery`, `@njit` `solve_svf4_factor_graph_njit`, `fuse_unified_factor_graph_njit`, `woodbury_info_predict_9x9`, 5 Hz TinyOri+MHE+BgRef fusion | `IK/AutoHeadingRecovery.kt` (`AutoHeadingRecovery`, `HeadingSnapshot`, `LiveControl`, `LiveCoupling`) | Flat `float64` `[w,x,y,z]` state + `float32` `[x,y,z,w]` 5 Hz TinyOri rings; stripped Java lock/thread scaffolding | Strictly enforce lock order `inferScratchLock -> ringLock -> applyStateLock`; no `Ref$*` boxing in `synchronized`; feed causal downstream consumers pre-BgRef `getOnlineAppliedYawDeg()`; keep hot path `< 8,000 B` bytecode | `test_online_core_parity.py::test_auto_heading_recovery_parity` |
| `shark/seated_lying_drift.py` (`1,755 -> 346`) `SeatedLyingDriftEstimator`, `SeatedDriftTelemetry`, `@njit` bias/STFT-veto/SVF-anchor tick kernel | `IK/SeatedLyingDriftEstimator.kt` (`SeatedLyingDriftEstimator`, `SeatedDriftTelemetry`) | Preallocated flat `float64`/`bool` per-slot arrays (zero-copy when caller passes NumPy arrays) | Respect `opticalSlotMask` & `torsoSafetyFenceEnabled`; preserve STFT DC/post veto thresholds and `blk5` admission counts; avoid heap allocs on `stepTick` | `test_online_core_parity.py::test_seated_lying_drift_parity` |
| `shark/high_disturbance_filter.py` (`4,223 -> 698`) `HighDisturbanceTrackerFilter`, `stepDirect`, `copyEffectiveSlotQuatWxyz`, `@njit` dual-band span-boot bank, star-graph L1 CD, 3x3 SPD tree Schur DOB-KF | `IK/HighDisturbanceTrackerFilter.kt` (`HighDisturbanceTrackerFilter`, K9 disturbance/DOB-KF pipeline) | Flat `float64` SoA `_HdfState`; stripped Java wrapper classes | Conservative default `enabled=False`; exact `1e-20` FTZ (`DENORMAL_FLUSH_THRESH`, `flush_denormal`); preserve `stepDirect` & `copyEffectiveSlotQuatWxyz` ABI for `tools/run_cmu_sil_check.py` | `test_online_core_parity.py::test_high_disturbance_filter_parity` & `python -m shark_py cmu-sil` |
| `shark/online_mounting.py` (`3,072 -> 443`) `OnlineMountingEstimator`, `OnlineMountingSnapshot`, `@njit` 50 Hz Zone 1A/1B/2/3 SVF4 + BgRef Fisher fusion & downstream bone apply | `IK/OnlineMountingEstimator.kt` (`OnlineMountingEstimator`, `OnlineMountingSnapshot`) | Flat `_sf`, `_si`, `_gf`, `_gi`, `_cf` + ring buffers; stripped Java boilerplate | `MAX_OFFSET_DEG` clamp & ramp deadband; `apply_downstream_to_bones` must maintain `0.000000 mm` stretch; respect `sync_coupling` and BgRef clear hooks | `test_online_core_parity.py::test_online_mounting_parity` |
| `shark/analytical_smooth_spine.py` (`1,809 -> 299`) `AnalyticalSmoothSpine`, `Sig28`, `@njit` `step_floor_damper_njit`, `step_gate_and_damper_njit`, `solve_m2c_cosserat_njit`, `step_direct_njit` | `IK/AnalyticalSmoothSpine.kt` (`AnalyticalSmoothSpine`, `FloorDamper`, `Sig28`) | Flat spine state & 5-bone lengths; stripped intermediate object allocations | Propagate head-tree FK without overwriting `pre_spine_rot`/`pre_arm_mask`; write offset-bearing `setRotation()` on `chestTrackerBone` when `!hasDedicatedUpperChest`; keep `Sig28.computeRawDeltasRadBatch` for `calib_proportions` | `test_online_core_parity.py::test_analytical_smooth_spine_parity` |
| `shark/hmd_recenter_guard.py` (`694 -> 148`) `HmdRecenterGuard`, `Event`, `@njit` `hmd_recenter_guard_tick_njit` | `IK/HmdRecenterGuard.kt` (`HmdRecenterGuard`, `Event`) | Flat guard state (`RETURN_DEBOUNCE_S`, cumulative `recenter_count`, `total_shift_deg`) | Pair `ageMs` with G1 bit-identical optical freeze detection; apply 1-arg `applyPlayspaceYawShift(dyaw)` only to physical IMUs (`allowReset && sendData && !isInternal && !isHmd && !isComputed && !hasPos && hasRot`); preserve cumulative counters on pause | `test_online_core_parity.py` (recenter/freeze/stall guard test) |
| `shark/tracker_accel_polarity.py` (`2,230 -> 295`) `TrackerAccelPolarityMonitor`, `@njit` `polarity_ingest_njit`, multi-peel `pr0` stable sort + Stage-1/2 O24 confirmation | `IK/TrackerAccelPolarityMonitor.kt` (`TrackerAccelPolarityMonitor`, `AccelPolaritySnapshot`) | Reuses `O24_PERM/SIGN` & `apply_o24_vec3` from `slimevr/tracker.py`; flat per-slot accumulators | `ingest_direct` takes canonical `[w,x,y,z]` `(9,4)` quats; preserve stable insertion sort for multi-peel `pr0` ties and `STAGE_UNRESOLVABLE` quarantine; bump OTPE mount epoch on fix | `test_online_core_parity.py` (3-fault polarity & live skeleton test) |
| `shark/tiny_ori.py` (`1,420 -> 248`) `AutoHeadingOriKotlinNet`, `InferenceResult`, `resolve_weights_path`, `@njit` LayerNorm/SiLU/im2col + MKL BLAS GEMM | `IK/AutoHeadingOriKotlinNet.kt` (`AutoHeadingOriKotlinNet`, `InferenceResult`) | Flat FP32 weight tensors loaded from classpath or `slimevr.jar` zipfile (SHA-256 verified) | Input ring is `float32` `[x,y,z,w]`; CPU path MUST NOT import `torch`; optional CUDA path sets `allow_tf32=False`; match `2.39e-5 deg` FP32 / `1.14e-13 deg` FP64 parity | `test_online_core_parity.py` (TinyOri inference parity test) |
| `shark/bg_reference_estimator.py` (`13,003 -> 2,123`) `BackgroundReferenceEstimator`, `CooperativePacer`, `_Arena`, `@njit` SVF4 cache, Woodbury 9x9, Cauchy IRLS (3D/6D), chain forward-backward, 1D arm circular HMM | `IK/BackgroundReferenceEstimator.kt` (`BackgroundReferenceEstimator`, `Arena`, `BgRefResult`), `IK/CooperativePacer.kt` | Exact `6,800,245 B` primitive `_Arena` (`<= 6.50 MiB`); deduplicated `@njit` kernels with `*ForTest` hooks preserved | Strict `Arena <= 6.50 MiB` (`6,815,744 B`), freed on disable/shutdown; lock-free SPSC ring + `arenaLock`/`publishLock` (no `Ref$*` boxes); promote `float32` arena reads to `float64` inside kernels; lazy GPU-only `torch`; check `CooperativePacer` yield/abort epochs | `pytest shark_py/tests/test_bgref_parity.py` (12 parity tests incl. 5-min replays) |
| `shark/ik_heading_manager.py` (`3,503 -> 626`) `IkHeadingManager`, `IkDefaults`, `IkHeadingConfig`, `IkHeadingConfigManager`, `IkThreadSchedulerHook`, 4-phase skeleton hook (`pre_update_pose`, `apply_auto_heading_downstream`, `apply_spine_ik`, `post_update_pose`) | `IK/{IkHeadingManager,IkDefaults,IkHeadingConfigManager,IkThreadSchedulerHook}.kt` | Flat wiring to `HumanSkeleton` & all online/calib modules; stripped VRServer/RPC glue | Enforce exact `pre_update_pose` fan-out (pause -> recenter -> 300 s auto-stop -> `hmd_stabilizing` -> mounting OR polarity/AH/OTPE/OM/BgRef -> shift/swap -> calib), gate 6-DoF arm closure on `chestCredible`, 4 Hz snapshot throttle | `pytest shark_py/tests/test_e2e_parity.py` & `test_online_core_parity.py` |

### 3.3 `io/` & Package Entrypoints (`7` files: `9,893 -> 1,910` L)

| `shark_py` File (`c97d071 -> Stage 2` L) & Key Blocks | `SlimeVR-Server @ 0b6adc1a4` / Tool Mapping | State Arrays / Fields & Boilerplate Stripped | Critical Kotlin Porting Traps | Parity Verification Hook |
|---|---|---|---|---|
| `__init__.py` (`98 -> 24`) Lazy top-level package exports | N/A (Python package facade) | Static imports replaced by PEP 562 `__getattr__` | Never trigger eager `torch` or `bg_reference_estimator` imports | `python -m shark_py verify-clean` |
| `__main__.py` (`21 -> 8`) `python -m shark_py` entrypoint | N/A (CLI launcher) | Minimal `cli.main()` forwarder | Zero side effects on import | `python -m shark_py --help` |
| `cli.py` (`796 -> 332`) Subcommands `replay`, `equalize`, `calib-eval`, `cmu-sil`, `spike-gate`, `verify-clean` | `tools/{EtalonReplayRunner,RefSeededReplayRunner}.java`, `tools/run_ref_spike_gate.py`, `tools/run_cmu_sil_check.py` | Literal CLI defaults (`15.0`/`0.5`) avoid importing `bg_reference_estimator` during arg parse | `verify-clean` enforces pure ASCII, zero scratch tokens, zero `torch`, lifecycle & zero-zombie shutdown | `python -m shark_py verify-clean` |
| `io/__init__.py` (`266 -> 22`) Lazy I/O exports | N/A (package facade) | Static imports replaced by PEP 562 `__getattr__` | Preserve `EtalonReplayConfig`, `run_etalon_replay`, `RefSeededReplayConfig`, `run_ref_seeded_replay` imports for `tools/` | `test_e2e_parity.py` |
| `io/slimebin_feeder.py` (`2,732 -> 445`) `SLIMEHR1` (`32+776 B`) & `SLIMELV2` (`32+1,288 B`) codecs, `@njit` prescan `seg_psi` / true-fix / 18-bone SoA extractor, `Tracker`/`HumanSkeleton` binding | `SKEL/HighRateRecorder.kt` (`SLIMEHR1`), `tools/EtalonReplayRunner.java` (`SLIMELV2` writer & feeder) | Preserves all 72 `__all__` symbols; flat structured NumPy buffers | Exact `[x,y,z,w] <-> [w,x,y,z]` boundary conversion; preserve `LIVE_FLAG_*` bitmask semantics and exact `last_data_tick_ns` / `age_ms` timing | `test_stage0_foundation_parity.py` (`SLIMELV2` round-trip & 5 s FK goldens) |
| `io/replay_runner.py` (`3,591 -> 635`) `EtalonReplayConfig`, `run_etalon_replay`, `RefSeededReplayConfig`, `run_ref_seeded_replay`, `ReplayIkHeadingManager`, `run_batch_replays`, CLI `--trace-window`/`--layout`/`--no-profile` | `tools/EtalonReplayRunner.java` (5,809 L), `tools/RefSeededReplayRunner.java` (1,328 L) | `_run_compiled_loop` and `_ReplayWorkers` coordinate each event and bulk output | Match reset event dispatch (`_resets.jsonl`), `--stride`, `--layout 6|9`, deterministic BgRef draining, and `tools/compare_live_vs_reference.py` dump schema | `test_e2e_parity.py` (Rungs 1-5) & `python -m shark_py replay` |
| `io/calib_eval.py` (`2,389 -> 444`) `CalibRig`, 19 real slices, 15 synth stature x floor cases (`_JavaRandom(777)`), 4 arm cases, `120851` mount, `044516` FTS, 45 MB RSS ballast child check | `tools/EtalonReplayRunner.java` (`--calib-eval` harness) | Direct `HumanSkeleton` rig with `fallback_trackers_override = all_trackers`; exact golden JSON schema + `timing_s` | Preserve `_JavaRandom(777)` LCG & verbatim `_euler_yzx_wxyz` signs, `[x,y,z,w] -> [w,x,y,z]` on SLIMEHR1 load, and `LEFT_FOOT`/`RIGHT_FOOT` `bone_tail_pos[:, 1]` foot closure | `test_batch_calib_parity.py` & `python -m shark_py calib-eval` |

### 3.4 `tests/` Parity Suites (`6` files: `8,470 -> 1,763` L)

| `shark_py` Test File (`c97d071 -> Stage 2` L) | Scope Covered & Key Cases | Kotlin / Golden Oracle Checked Against | Run Command |
|---|---|---|---|
| `tests/__init__.py` (`2 -> 2`) | Test package marker | N/A | N/A |
| `tests/test_stage0_foundation_parity.py` (`1,455 -> 349`, 9 tests) | `math_quat`, `ik_math`, `tracker`, `bone`, `human_skeleton`, `stay_aligned`, `leg_tweaks`, `ik_capture_buffer`, `slimebin_feeder` | `stage0_unit_vectors.json`, `stage0_edge_vectors.json`, `fk_5s_{023041,065729}.bin`, `SLIMELV2` round-trip | `pytest shark_py/tests/test_stage0_foundation_parity.py -v` |
| `tests/test_batch_calib_parity.py` (`819 -> 377`, 12 tests) | `calib_proportions` (19 real + 15 synth + 4 arm), `calib_mounting` (`120851` + 5 rejection slices), `calib_first_time_setup` (`044516`), `blind_tracker_auto_id`, `live_swap_monitor`, `session_shift_detector`, `calib_eval` | `calib_eval_0b6adc1a4.json` (`SlimeVR-Server @ 0b6adc1a4`) + deterministic synthetic scenarios | `pytest shark_py/tests/test_batch_calib_parity.py -v` |
| `tests/test_online_core_parity.py` (`3,959 -> 415`, 10 tests) | `otpe`, `auto_heading_recovery`, `high_disturbance_filter`, `online_mounting`, `seated_lying_drift`, `analytical_smooth_spine`, `hmd_recenter_guard`, `tracker_accel_polarity`, `tiny_ori` | `0b6adc1a4` unit/trajectory references + machine-epsilon (`~1e-13..1e-16`) kernel checks | `pytest shark_py/tests/test_online_core_parity.py -v` |
| `tests/test_bgref_parity.py` (`1,252 -> 344`, 12 tests) | `CooperativePacer`, lazy `<= 6.50 MiB` `_Arena` alloc/release, reset types, 6T/7T/9T + optical masking, 5 s / 5 min / static replays | `bgref_{5s,5min,static}_*` Kotlin `0b6adc1a4` probes | `pytest shark_py/tests/test_bgref_parity.py -v` |
| `tests/test_e2e_parity.py` (`983 -> 276`) | Synthetic 9T/6T E2E, 5-cycle lifecycle/RSS/zero-zombie/zero-torch, ASCII & hygiene, Rung 1 (5 s `SLIMELV2` + `trace.csv`), Rungs 2-5 long-horizon, BgRef generation ownership and isolated computed-leg KPI impact | `rec_2026-11-{27_065729,30_023041}_{live_9t.bin,slice_5s.npz,trace.csv}` (`slimevr.jar @ 0b6adc1a4`) | `pytest shark_py/tests/test_e2e_parity.py -v` |

---

## 4. Preserved External `tools/` & CLI Compatibility Contract

The public entrypoints used by the Viewer, corpus gate and calibration tools are listed below.

- **`tools/compare_live_vs_reference.py` & `tools/shark_replay_viewer.py`:**
  - `from shark_py.io.replay_runner import EtalonReplayConfig, run_etalon_replay, RefSeededReplayConfig, run_ref_seeded_replay`
  - `python -m shark_py.io.replay_runner --slimebin <path> --dump-live-pose <path> --stride 1 --layout <6|9> --no-profile`
- **`tools/run_cmu_sil_check.py`:**
  - `from shark_py.shark.high_disturbance_filter import HighDisturbanceTrackerFilter`
  - `from shark_py.slimevr.math_quat import Quaternion, Vector3`
  - `HighDisturbanceTrackerFilter(enabled=True).stepDirect(...)` and `.copyEffectiveSlotQuatWxyz(slot, out4)`
- `python -m shark_py` provides `replay`, `equalize`, `calib-eval`, `cmu-sil`, `spike-gate` and `verify-clean`. Replay and Equalize use `--slimebin`. Equalize also requires `--seed-json` and `--dump-live-pose`.
- The Viewer defaults to Python and can select Java. The standalone comparison, spike gate and CMU tools default to Java. `compare_live_vs_reference.py --engine diff` runs both. Python supports `--num-threads` or `--replay-threads` 1 or 3 in the comparison tool, and `--threads` on `python -m shark_py.io.replay_runner`. Java accepts 2 in the comparison tool as well.

---

## 5. Parity Gates & Verification Thresholds

- **Full replay ladder.** Set `SHARK_PY_RECORDINGS_DIR` and `SHARK_PY_GOLDEN_DIR` to the input recording and Kotlin golden directories, and `SHARK_PY_E2E_RUNG=5`. Run `python -m pytest shark_py/tests` from the dedicated environment. Keep `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMBA_NUM_THREADS` and `TORCH_NUM_THREADS` at `1`.
- **CLI sanity & hygiene:**
  `python -m shark_py verify-clean` (asserts pure ASCII `0` bytes > 127, zero scratch tokens, `"torch" not in sys.modules`, lifecycle determinism, zero lingering threads/zombies).
- **Cross-engine & Kotlin release verification:**
  - Kotlin Tier-1 parallel tests: `./gradlew :server:core:test --init-script ".../tools/gradle_parallel_tests.init.gradle.kts" -PexcludeSoak`
  - Kotlin Tier-2 standalone soak: `./gradlew :server:core:test --tests dev.slimevr.unit.PerformanceAndLeakSoakTest` (`< 30 us/tick`, `0 B/tick` hot path)
  - PR/bytecode/API-26 check: `python tools/gate_and_pr_check.py --pr-check`

The recorded pose checks normally allow `0.0015 mm` for positions and `0.000323 deg` for orientations. They require zero non-finite values and exact discrete fields. Python 1T and 3T must produce identical `SLIMELV2` bytes. Each reported CPU timing must be finite and nonnegative. Deterministic status fields must match exactly.

- `023041` has a measured floating-point floor at two upper-chest quaternion samples and one right-lower-arm tail position. The local bounds are `0.000324 deg` and `0.001526 mm` respectively.
- `065729` has localized LegTweaks threshold crossings. The test constrains the affected computed tracker and frame range, caps the outlier count, and substitutes just that channel into the Kotlin dump to require an absolute KPI impact of `<= 0.0001`. The remaining samples use the ordinary position limit. [Computed-leg fixture](tests/fixtures/065729_computed_leg_residuals.csv)
- The two accepted `065729` passive tracker-swap warnings at 1460 and 1520 seconds can differ from Kotlin. All other warning intervals and bits are checked. [Known replay differences](../BACKLOG.md)
