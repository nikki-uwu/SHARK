# SlimeVR IK Engineering Review Checklist

Run this checklist on real features, multi-file changes, optimization passes, and pre-merge `alpha/v2` diffs.
Answer every relevant item using the 4-status legend and cite `file:line` plus measured metrics.

**Status Legend:** `PASS` | `N/A` | `ACCEPTED (trade-off + measured cost)` | `FIX NEEDED`

---

## 1. Coordinate Frames, Geometry & Physical Consistency

1. **Solve frame vs apply frame & re-mount inheritance** `[120851]`
   - Do calibrators align snapshot vectors and emit reference yaw from the *exact same* `standLock` instant (`hyStand`, avoiding `ContinuousMountingCalibrator` `hyStand` vs `hyRefOut` skew), and avoid inheriting stale `yTorso` across re-mounts?
2. **World-frame `getAcceleration()` vs right-side mounting** `[Phase4]`
   - Are accelerations transformed via `TrackerResetsHandler.getWorldHeadingFix()` (`constraintFix * yawFix * mountRotFix.inv() * gyroFix`) rather than naive `R_adj * R_raw^T`?
3. **Pitch/roll-free yaw, quaternion hemisphere & `interpR` guards** `[e28433f7]`
   - Does heading extraction use `IkMath.hmdYawRad` (not pitch/roll-leaking `2 * atan2(qy, qw)`), protect Frobenius `atan2` with `s*s + c*c < 1e-12 -> 0f` on 180-deg flips, call `canonicalizeQuat` before quaternion diffs, hemisphere-align `mat3->quat` outputs (`dot(qOut, qRef) >= 0`) to the input hemisphere (preventing `-q` double-cover flips), and use shortest-arc `interpR` / explicit `twinNearest` instead of `ktmath` `interpQ`/`lerpQ` (preventing `6T` 108-deg waist flips)?
4. **Visual `pcbNormal` vs raw `-u_c` lever arm** `[9e2a5d31]`
   - Does `IkHeadingManager.makeVisual` project horizontal `(x, z)` onto `pcbLocalRot` outward `+Z` horizontal normal `n_xz` (clamped `[rMin, rMax]`, chest sternum anchor) while keeping axial `y = -u_c.y`, avoiding Q-angle / tibial-bow skew?
5. **Pure `SO(3)` bone updates & `rotationOffset`-bearing bones (`0.000000 mm` stretch)** `[1bf8bc88f]`
   - Do downstream heading, mounting, and spine overrides mutate offset-free bones via unit-quaternion `Bone.setRotationRaw` (avoiding `offsetWorldY()` stretch and `setRotation()` offset-squaring), while using `Bone.setRotation(qWorld)` on `rotationOffset`-bearing bones (`chestTrackerBone` when `!hasDedicatedUpperChest`) so non-identity `SKELETON_OFFSET` / `CHEST_OFFSET` inversions are preserved?
6. **Zero upstream self-feedback & no estimation-on-estimation** `[f6b7d3c2]`
   - Do all online estimators consume pre-correction raw inputs, apply adjustments strictly downstream after `updateTransforms()`, and never fit sensor intrinsics from IK estimates?
7. **Downstream model recompute, `waistSlot` parity, Pass-2 holonomy & sibling sweep** `[1bf8bc88f]`
   - Does `HumanSkeleton.recomputeExtendedModelsPostAutoHeading()` run after downstream yaw updates (`extendedKnee`/`Pelvis`/`Spine`), do all downstream modules resolve `waistSlot` in stock-FK priority (`waist -> chest -> hip -> upperChest`) with true `hasSeparateWaist = (hip != null && waist != null)` and call `syncUpperChestDerivedArmBonesFromUpperChest()`, does `AnalyticalSmoothSpine` preserve dedicated `upperChestBone` / `chestTrackerBone` with pre-Pass-1 save/restore (`preConstraintArmLocalRots` / `preConstraintSpineLowerLocalRots`) so Pass 2 never double-clamps `Constraint.kt`, and were all sibling modules swept for the same bug class (`LESSONS_LEARNED.md` Sec 18.3)?
8. **Cervical pivot `p_neck` & topology-aware `omega` coupling** `[2dcd20fa]`
   - Are HMD anchors shifted to `p_neck` (`headShift`, `neckLength`, `wHmd <= 180 deg/s`) without leaking `omega_HMD` into `CHEST` (`CHEST <- WAIST`/`HIP`), using differential `omega` (never static `SLERP`) and torso upright yaw instead of `dhy` neck-glance skew?
9. **Arm collinearity & `Constraint.kt` branch cuts** `[103616]`
   - Do arm solvers reject `< 50-60 deg` collinear elbows and uncalibrated scapula bias (`70-130 deg` bent-elbow XYZ triangles, `> 5 cm` optical jump guard), and are residual steps clear of stock `Constraint.kt` 180-deg twist clamps?
10. **Verified constants, consumer alignment & display-vs-state parity** `[40c6dda1]`
    - Every physical or filter constant must have a documented physical/signal-processing justification (no arbitrary magic offsets), any external constant referenced from upstream SlimeVR must be verified against its actual consumers in `HumanSkeleton`, and UI display fields must reflect the exact solved skeleton state rather than applying separate display-only adjustments.
11. **Pre-BgRef decoupling, `chestCredible` arm gate, `om_yaw_comp` parity & two-evidence `StandLock`** `[b6df2f9d1, ebd6b198b]`
    - Do causal downstream consumers (`OnlineMountingEstimator`, `SeatedLyingDriftEstimator`, `hasSidewaysGazeInWindow`) read pre-background online yaw (`getOnlineAppliedYawDeg()`, never post-BgRef yaw), do `BodyHeading`/`HeadingActuator` (including `psi_ch_eff = wrap(psi_ch - yc2_deg)` in `aok`, `bg_gaze`, and arm `chest_lost`) and `BgRef` (`dyc_e`) subtract latched `Event C` `om_yaw_comp` cleanly (preventing `2x` post-reset mount double-count) with `calibrated_mounting_mode=True` on ref-seeded Equalize, does 6-DoF controller arm closure gate on `chestCredible`, and does live `ContinuousAutoMount` protect `hyStand` with two-evidence `StandLock` against post-squat UI glances?

---

## 2. Signal Processing, Observability & Continuous Control

1. **Unexcited nullspace axes & EIV attenuation** `[zpSVF4]`
   - Under weak axes (e.g. sagittal ski-squat shin X), does the solver gate excitation (`kMax >= 4.0` limbs; co-moving torso SNR ramp + BCLS `16/22/80`), subtract BCLS only above noise (`rawD > 2.5 * bPos && rawD >= 12`), use anisotropic Tikhonov ridges + radial bounds (`0.11 m` shin, zero leg `u_c.x` priors), and isolate cold arms via `uMinimax`?
2. **Periodic/breathing colliders vs full-cycle integration** `[a39a73fc]`
   - Do quiet detectors integrate complete `5 s` breath cycles (`blk5`) rather than frame gating (`|omega_xz| < 1.5 deg/s`, `-3.2..-6.5 dpm` breathing collider), pairing `3D_PCB_RLS_2comp` with STFT slow-turn veto (`ratioDcAcPost <= 0.40`) and active-arm motion limits (`<= 20 s`)?
3. **Walking-drift vs static-bias separation & slip yaw alignment** `[d43de082]`
   - Does the design avoid constant `deg/hr` slopes and online rest-accel bias fitting (`0.01-0.17 mg` rest bias vs `tauAcc ~ 4.2 s` dynamic tilt leak), call `schurMarginalizeBWalk` on yaw reset, scale `Cauchy-4` by observed `||y||`, align 2D bout yaw before slip checks, shield sideways gaze (`|HMD - CHEST| > 25 deg`), and break weak priors via high-conf `SVF4`?
4. **Continuous smooth servos over binary cliffs** `[f83a9839]`
   - Are hard lock/unlock thresholds replaced by continuous controls (`smoothstep` posture/observability ramps, `0.000 deg` HOLD across `PAUSED_POSTURE` and quiet/veto/opposition, `LegTweaks` `0.25 s` `standingBlend`, `FloorDamper` + `AnalyticalSmoothSpine` `M2c`, `db = 0 deg` + Mermaid ramp, `smoothstep(0.50, 0.85, armUpY)` lying-reset attenuation)?
5. **Float64 `atan2` (`safeSo3LogVec`) vs float32 `arccos`** `[7d6c01c3]`
   - Do `SO(3)` angle and log-map extractions use float64 `atan2(0.5 * wn, 0.5 * (tr - 1.0))` with small-angle series guard instead of precision-losing, clamp-sensitive float32 `arccos`?
6. **Zero-phase `filtfilt` vs causal lag** `[abedbed4]`
   - Do batch calibrators use rate-invariant ZOH trapezoidal `IkMath.zpFiltFiltExact` / `zpFiltFiltQuat` / `zpSvf4AndAccel` (`gapResetS = 0.15 s`, `0.20 s` windowed stillness) instead of causal filters (`~212 ms` lag), while live paths keep `0.00 ms` clean lag without delaying HMD?
7. **Derivative order & aliasing on ZOH wireless packets** `[102938]`
   - On `64-165 Hz` ZOH streams (`7-25%` repeats), does the design avoid 2nd/3rd derivatives (`SG4`/`FD4` amplifying ZOH steps and heel strikes) and `>= 6-10 Hz` `64 Hz` aliasing in favor of 1st-deriv velocity bands (`14/8 Hz` + `3 Hz SVF4`) with common-mode `min` norm?
8. **Node-index `HIP=0` vs `CHEST=2` & `MIN_EDGE_INFO` ramp alignment** `[234953]`
   - Do observability, consensus, veto, burst, and `zeroPriorW` gates index `HIP` (`0`) against `svfNodeInfo[0]` rather than room-anchor `chInfo` (`CHEST = 2`) while guarding corroborated `HMD->CHEST` from conflicting `0.80` zero bias, and do limb `svfConf` ramps start smoothly at `MIN_EDGE_INFO` (`180.0`) with extreme-opposition `svfConf >= 0.99` and cubic arm damping?
9. **Sagittal shin `eFwd` gating, strap-locked `CHEST` guards & ZARU/torso walls** `[86f57c0e]`
   - Do shin SVF4 gates use parent-thigh sagittal forward-swing share (`eFwd = S_zz / (S_xx + S_zz)` over `[0.10, 0.26]`) rather than 2D circular isotropy (which starves straight walking), do strap-locked nodes (`strapAllGreen`) guard `CHEST` against uncorroborated oppose/unwind without letting torso bonuses leak into `blendBody` (`V3` decoupled), and does the design avoid active-wear grounded-shin ZARU (shuffles/pivots bury gyro drift `8-50x`) and unobservable pure-IMU 3-DOF torso assumptions (diagonal lean vs mounting twist, pure `w || g` turns)?
10. **Canonical input normalization, optical freezes & edge spans** `[ref_v3_2]`
    - Do online physics estimators read unfiltered `Tracker.getPhysicsRotation()` (avoiding stock `SMOOTHING`/`PREDICTION`/`yawResetSmoothing` orientation-vs-accel desync), pair `ageMs` checks with bit-identical optical freeze detection (`G1`/`G2`), sanitize NaN/stale samples before IIR sweeps and isolate `< 22` `Rz180` accel polarity (`O_24`), guard sub-second `M <= 1` / `< 30`-frame sliver contiguity + short-user (`< 0.25 m`) bone rails, and separate `rawFloorOffsetM` sign (leg inflation vs real playspace floor)?
11. **Zero-evidence hold unification, pure-Ch1 arm prior & `C^1` observability** `[overnight_20261209, ebd6b198b]`
    - Do `BodyHeading`/`HeadingActuator` hold `hold_yaw` on zero accel evidence across room-anchor `CHEST` (`k == 2, base_room == 0`), legs (`3..6`), and arms (`7..8`; `TinyOri` retired), does `BgRef` isolate pure-Ch1 exiting arm priors from Ch2 (`ARM_CH2_SIG_CAL_MAX_DEG = 8.0 deg` hard floor) with independent per-hand generations and transient RF HOLD (never permanent retirement), and do `CoM` head-roll `rho` attenuation + continuous state-space slews replace binary sit/glance/unpause/arm timers?

---

## 3. Real-Time `200 Hz` Runtime, Outliers & Practical Optimization Tricks

1. **Percentile + max latency & contended profiling** `[BenchE1]`
   - Are benchmarks measuring sorted `avg`, `p95`, `p99`, and `max`, separating steady `200 Hz` ticks from periodic `blk5` spikes, and reproducing `Thread.MIN_PRIORITY` contention alongside `VRServer` cadence?
2. **Top-1 -> Top-2 -> Top-3 outlier drilling** `[5b1a5f32]`
   - Were the worst three runtime hitches drilled individually (`#1 -> #2 -> #3`) to classify concurrency/scheduling bugs (`LiveSwapMonitor` 68.5 ms stall, `ringLock` priority inversion, aligned `blk5`+STFT) vs irreducible physics?
3. **Off-pose-thread execution & lock-free / epoch snapshots** `[5b1a5f32]`
   - Are heavy solves (including batch calibration `stopAndSolve()`, never blocking `VRServer` via synchronous `runOnServerThread`) moved to background executors behind split locks (`ringLock`/`evalLock`, `workerLock -> ringLock -> applyStateLock`), leaf snapshot locks (`copyHeadingSnapshot`), `@Volatile` double-buffered targets, epoch guards (`stateGen`/`ring5Gen`), and cooperative `paceSliceNs` yielding?
4. **Lock priority inversions** `[5b1a5f32]`
   - Is every lock shared with the `200 Hz` pose thread strictly `O(1)` primitives / `System.arraycopy`, with zero heavy solves, `feedSvfAnchors`, or disk I/O nested inside pose-facing locks?
5. **Staggered work, precomputation & cheap early exits** `[5b1a5f32]`
   - Are periodic tasks staggered across slots (`(slot * 14) % 125` `blk5`), FFT twiddles / yaw `sin-cos` / L1 weights precomputed, and cheap gates (`rawDt < DT_STEP_MIN_S` *before* `@JvmInline` packing, `|wyBlkMean| > 2.0 dpm` STFT gate, `allClean`, `isLockedGreen()`, stationary skip, `!pausedForCalibration`) bypassing unneeded ticks?
6. **Zero per-tick heap allocations (`ThreadMXBean`)** `[PerformanceAndLeakSoakTest]`
   - Do `200 Hz` hot paths reuse flat primitive SoA buffers (`medianInPlace`, `solveSpdCholeskyInPlace`), pass calibrated `0 B/tick` `ThreadMXBean.getThreadAllocatedBytes` assertions (avoiding `@JvmInline` boxing in Java harnesses), and hold `< 30 us/tick` active (`< 0.25 us` disabled)?
7. **Simple concurrency/decimation over black magic** `[run_ref_spike_gate]`
   - Have single-threaded vs multi-threaded / decimation trade-offs (e.g. cooperative pacing on pose workers; `OMP=1` + LPT ordering + `max_tasks_per_child=1` RAM bounds in replay pools) been measured and verified bit-exact?
8. **Flat-load background pacing & OS low-impact scheduling** `[e6c547d7]`
   - Do background compute loops pace work via `CooperativePacer` (`0 B`/slice hot-path alloc, sub-ms budget `~0.35 ms` + `12 ms` zero-catch-up `LockSupport.parkNanos`, epoch/interrupt abort, bit-exact parity) and register `IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER` (Windows one-shot EcoQoS + `THREAD_PRIORITY_IDLE -15` + non-V-Cache/E-core affinity; Linux `SCHED_IDLE` with `nice(19)` fallback) while leaving pose and caller/JUnit threads untouched?
9. **HotSpot C2 `8,000 B` `HugeMethodLimit`, `Ref$*` lock boxing, `-Xvalue-classes` & subnormal FTZ** `[5705f9ba]`
   - Are `200 Hz` and smoother hot methods kept under `8,000 B` of JVM bytecode (preventing C2 JIT deopt), free of Kotlin `Ref$*` closure boxes from capturing mutable `var`s inside `synchronized` lambdas (extract primitive-parameter helpers), verified via `javap -c` when refactoring `-Xvalue-classes` helpers, and flushing decaying IIR states `< 1e-20` (FTZ) to prevent x86 subnormal stalls?

---

## 4. Memory, Concurrency, Reset & VR Edge-Case Lifecycle

1. **SoA buffer cleanup & IPC resource hygiene** `[5b1a5f32]`
   - Are multi-MB SoA calibration buffers freed in `try/finally` across solve, cancel, error, and `shutdown()` (with wizard mutual exclusion), and do HTTP/SSE handlers close `HttpExchange` in `finally`, timeout dispatches (`15 s -> 504`), guard JSON `null` (`!n.isNull`), and keep `activeSseClients == 0`?
2. **Lock hierarchy & `@Volatile` snapshot visibility** `[5b1a5f32]`
   - Is lock acquisition strictly acyclic, are shared flags/targets (`hmdStabilizing`, `ring5Gen`, `stateGen`, `liveControl`, `liveCoupling`) `@Volatile`, are abort checks evaluated before and mid-inference, and are `blk5` outputs gated on `slotFreshThisTick`?
3. **Reset tier separation, cold-boot `R_right`, `REUSED_UNVERIFIED` OTPE merge & no-op guards** `[b6df2f9d1, ebd6b198b]`
   - Does `onYawReset()` marginalize `b_walk` while keeping `b_pcb` and `uHat`, do manual `resetTrackersMounting` / `clearTrackersMounting` separate pure `MOUNTING_ONLY` (`yawResetIncluded = false`, `calLockedByMountOnly`, `lastUprightFrac = 1.0`, `isSharkBodyPart`) from yaw-resetting `FULL` / `ContinuousAutoMount` resets, does `BgRef.recordResetEvent` preserve `ResetType.START` when `arena == null` while stamping paused `rstTSec` and clearing slip flags on mount/full resets, does `OTPE` mask unmounted cold-boot slots (so Day-2 Auto-Mount never wipes saved straps via random power-on `R_right` VQF yaw), preserve `REUSED_UNVERIFIED` edges in OTPE merge while promoting `VERIFIED_PRIOR`/`CONVERGED_SOLVE` via autocal verified mask + endpoint `mountConfident`, transport `uHat` with full `R_right` + clear `E6/E7` arm Grams, load `solvedStrapWarmStart` *before* `onMountingReset()`, and skip no-op resets?
4. **Consecutive calibration isolation** `[abedbed4]`
   - Are stale `mounting.lastResult`, prior `firstTimeSetup` `SOLVED` buffers, and stale torso heading assumptions cleared or sanity-checked before a 2nd consecutive calibration or wizard transition?
5. **`pauseTracking` freeze, pause-clock cap & `< 0.15 s` ring flush** `[f6d456df, ebd6b198b]`
   - Does `setPauseTracking()` freeze all heading, position, mounting, and continuous-mount modules, bump `ring5Gen`, enforce calibration-window pause wall-age caps (`<= 60 s` wall / `<= 10 s` cumulative pause), preserve arm receipt guards (`retainAcquisition`), and flush rings plus `lastTickNs = 0L` warmup on unpause even for `< 0.15 s` pauses?
6. **HMD loss, `RECENTER_SHIFT` & Guardian floor offsets** `[7760ee69]`
   - Does calibration use relative planted bouts rather than Guardian-sensitive floor height (`+57..+79 cm` -> `floorMismatchDetected`), ignore HMD-on-table frames (`isHmdOffHead`), ride out `0.05 s` Link freezes (`0.15 s` rolling anchor), and reset `hmdSvfInit` / `lagCount` on `isStabilizing` or `!hmdLiveOk`?
7. **Tracker RF dropouts (`ageMs <= 50 ms` & `HIP -> WAIST`)** `[a6948a7c]`
   - Are stale `ageMs > 50 ms` packets gated *before* stepping SVF4/CoM filters (`staleHoldDtS` + `0.25 s` re-anchor warmup), and does `HumanSkeleton.updateSpineTransforms()` fall back to online `WAIST` when `hipTracker` drops?
8. **Partial topologies (`< 6T / 6T / 7T / 9T`) & sprint resets** `[f83a9839]`
   - Do `< 6T` topologies fall back to stock `StayAligned`, do `6T`/`7T`/`9T` share `E8` (`HIP->CHEST`) while excluding mirrored/empty slots, and do mid-sprint `reset_counter` transitions preserve clean continuity without filter step transients?
9. **`NaN` / `Inf` / zero-quat / SPD Cholesky guards & coupled pipeline** `[5b1a5f32]`
   - Do `IkMath.solveSpdCholeskyInPlace` and hot filters validate finiteness and `norm > 1e-12` *before* mutating IIR/Cholesky state (returning `false` + zeroing output on failure), while sharing read-only pipeline state and isolating config in `ik_heading_config.yml` (never `vrconfig.yml`)?
10. **Stock `-Xmx128M` Electron / Android heap limits & per-tracker `d = 9` streaming** `[51cab97d]`
    - Stock SlimeVR Electron runs `java -Xmx128M` (and Android has tight heap limits); do 90 s+ batch calibrations (`First-Time Setup`, `Auto-Mount`, `Proportions`) grow capture buffers dynamically, filter one tracker at a time (`d = 9`) instead of allocating multi-tracker `d = 81` padded arrays or duplicate `36,000`-frame scratch buffers, and pass inside a real `-Xmx128M` child JVM with live-server ballast (`45 MB`)?
11. **Multi-rate `50-1000 Hz` safety, `status.sendData`, mixed 6-DoF & physical feet** `[user1/2]`
    - Are freeze/staleness gates wall-clock (`dt`/seconds) or `tps`-adaptive (never raw tick counts on `500-1000 Hz` servers or `20 ms` ceilings that mute `50 Hz` IMUs), do modules check `status.sendData` (never raw `!= null` or `== OK` rejecting `BUSY`) and `.isImu()`/`.hasAcceleration` (protecting mixed 6-DoF optical trackers), isolate `PingPong`/wireless freezes, and apply per-tracker `StayAligned` ownership + shin-to-foot yaw propagation on physical foot trackers?

---

## 5. Verification, Outlier Drilling & Cross-Platform / SlimeVR Fit

1. **Continuous reference metrics, consumer invariants & regression-vs-unmasking** `[075537]`
   - Do unit, calibration, and live-JAR tests measure continuous error distributions (`mean`/bias, `sigma`, `p95`, max outlier) against ground-truth reference (`.ref.npz` or MoCap kinematics) and assert downstream `HumanSkeleton` consumer invariants (`0.000000 mm` stretch, applied skeleton pose/floor contact, `apply_green == apply_active_edges`, `C^0` sit-stand `<= 0.0501 deg`, `0/9` walk FPR, `0.0000 deg` hold/gaze, `EXACT_PARITY` after optimizations) rather than wide pass/fail range boxes or display proxies - distinguishing **true regressions** (degrading valid physics/signal regions) from **unmasking / honesty gains** (exposing hidden bugs, recording glitches, or unobservable dead zones to diagnose/re-label rather than revert)?
2. **`42/42` continuous Normal + `Eq0` diff gate (`ref_v4_3`), Etalon, CMU SIL & replay parity** `[ebd6b198b]`
   - Have `run_ref_spike_gate.py --mode both` (`42/42` `13.38-hr` `7,641,536`-frame `ref_v4_3` Java scan incl. `100657`, diffed against `etalon/baseline_shark_v2.json` + `etalon/baseline_shark_v2_eq0.json` frozen on `alpha/v2 @ ebd6b198b`: `0` NaN, `0` unexplained flips/lockups/top1/spikes, `< 0.01 mm` stretch, `0` unaccepted KPI regressions, never promoting on single-clip offline wins alone), `--calib-eval` (`etalon/baseline_shark_v2_calib.json`), `run_etalon_check.py` (with `-Dprobe.seated=false` isolation toggle), and `run_cmu_sil_check.py` (`27/27` clips `<= 30 rad/s` + reset toggles) passed on DGX Spark (with `.meta.json` + `_resets.jsonl` synced, SHA-256 JAR verified, and replay-runner parity preserved for controller `setFallbackTrackersOverride`, Pass-2 `didSpineIkModifyBones()`, and JAR/runner cache auto-invalidation), with continuous spikes #1/#2/#3 inspected?
   - Do verification and benchmark scripts resolve `.ref.npz` caches through `tools/ref_cache_lookup.py` and fail fast on ref misses rather than silently launching a 30 GB `.ref.npz` rebuild?
3. **Packaged Electron `file://` assets, UI/viewer watchdog safety, portable isolation & live GUI perf gate** `[5b1a5f32, 115d49ccc]`
   - Do GUI assets use relative `./` paths (never `/images/...`), guard `window.electronAPI`, `mountedRef`, `AbortController`, `loadSeq`, and `Number.isFinite` (`fmtNum`), keep local viewer heartbeats in a Web Worker with active HTTP/bg-job watchdog holdoff (preventing background Chrome tab throttling kills) and atomic temp writes, keep overlays non-blocking (`PreviewAlerts` scroll, `Sidebar` `inert`/`aria-hidden`/`invisible`, `393 px` mobile width), isolate `%APPDATA%` via `portable.mjs` + `SLIMEVR_RECORDER_DIR`, unpack zero extra native `.node`/`.dll` files, and pass the Tier 2 standalone live GUI performance gate (`tools/check_gui_perf.py`: Minimized `renderer <= 8%` / `gpu <= 1%` / rAF stopped, Visible-Unfocused VR-overlay `renderer <= 15%` / `gpu <= 8%` with live 3D rAF, Visible-Focused `renderer <= 35%` / `0` persistent `animate-pulse` storms, listener drift `<= 50`, zero stray processes, `%APPDATA%` untouched)?
4. **`:server:core` Android API 26 & interop safety** `[f322ccf0]`
   - Does `:server:core` have `0` desktop/AWT/Swing/JNA/HTTP/`InputStream.readAllBytes`/`java.util.stream` imports, `0` new Gradle deps, R8-safe code, `@JvmOverloads` on default-arg Kotlin APIs used from Java, and `ProtobufBridge` velocity presence guards?
5. **Cross-platform paths, Win11 timer, Spotless, Gradle gate hygiene & pure ASCII** `[1eb6241e]`
   - Are scripts/paths safe on Linux `x64` and Windows (`.cmd`/`.ps1` CRLF vs `.sh` LF, `WindowsHighResTimer` `PROCESS_POWER_THROTTLING` opt-out), did edit/debug loops use `tools/run_suite.py` (`--tier fast` / `--tier full`) and `--max-speed` while reserving `--tier release` (`spotlessCheck`, `--rerun-tasks --no-daemon`, parallel tests, standalone soak) for the single final release/packaging gate (after running `spotlessApply` on touched files), do `spotlessCheck` and full JUnit pass, and are all changed/new files pure ASCII (`0` bytes > 127)?
6. **Attribution, commercial-safe licensing & verified external links** `[1d0402f]`
   - Are shipped runtime dependencies, datasets, and weights commercial-safe (zero proprietary code or `NC`/`NC-ND` assets), are newly adopted papers/repos attributed cleanly in `references/REFERENCES.md` (separating prior art from original SHARK designs), and is every external link or citation live-verified rather than guessed?
7. **Physics & observability govern tests - never corrupt math for a green bar** `[PhysicsFirst]`
   - Before touching production code or test tolerances on any failure, were **raw physical inputs** (sensor kinematics, motion phases, dropouts - never solver internals/`chi2`/KPI tables alone) and **physical observability / test validity** verified first, confirming **no unphysical hacks, pose-assumption cheats, or threshold workarounds** were added to production math just to satisfy a legacy or unobservable test (retiring or rewriting invalid tests instead)?
   - Before editing production physics for a new recording artifact, was `KB` queried on how it was solved/tried before AND was the existing corpus scanned to establish whether the artifact already existed and why existing tests missed it?
   - Were existing recording labels used as fast non-binding starting hints (always spot-checking raw frames, since a newer solver may solve a window an older one could not), with newly discovered physical blind spots or broken windows annotated descriptively?
8. **Parallel Everywhere, hardware headroom & mandatory new-test design** `[0b6adc1a4]`
   - Are independent test suites (`tools/run_suite.py`), Python/Java gates (`--max-speed` with enforced RAM/VRAM/core caps), and internal multi-case loops (`>= 4` independent solves/captures/floor-or-seed sweeps/child-JVMs, collected deterministically by index before asserting) executed in parallel while honoring `1 physical core free` (`2` SMT threads on x86, `<= 8` Gradle forks; `18/20` cores on ARM64 Spark via `taskset -c 1-9,11-19`, keeping `:8002` + OS on cores `0, 10`), `>= 8 GB` free RAM & `>= 6 GB` free VRAM, and all 6 `*_NUM_THREADS=1` inside parallel Python workers, with Tier 2 timing/latency benchmarks (`@pytest.mark.tier2`, `PerformanceAndLeakSoakTest`, `IkHotPathBench`) isolated standalone?
   - Does every newly added test state (a) the exact invariant tested, (b) Tier 1 data/logic (parallel-safe, zero shared mutable state, internal loops parallelized) vs Tier 2 timing/latency (standalone), and (c) its core/RAM headroom budget?
9. **Single-Engine Kotlin `alpha/v2` (`SlimeVR-Server/`) & `tools/` Hygiene** `[ebd6b198b]`
   - Do live VR, portable builds, and headless replay run on the single clean-room Kotlin/Java `alpha/v2` codebase (`48` `ik/*.kt`, `TinyOri`/`K9`/`shark_py/` retired), verified end-to-end via `tools/run_suite.py` (`--tier fast`/`full`/`release`), `tools/check_architecture.py --check-codemap`, `--calib-eval` (`baseline_shark_v2_calib.json`), `run_cmu_sil_check.py`, and `42/42` Spark Java continuous Normal + `Eq0` gates (`baseline_shark_v2*.json`) rather than toy dummy proxies?
   - Does Python (`tools/`) stay strictly confined to Replay Viewer (`--shark-off` Stock overlay), offline `ref_v4_3` ground truth, evaluation/dashboards, calibration/CMU harnesses, and repo tooling on base Anaconda / Spark `.venv` (no `shark_py` env, no `numba_cache`), resolving `.ref.npz` cleanly via `tools/ref_cache_lookup.py` without brittle `mtime_ns` misses, keeping `"torch" not in sys.modules` on CPU, honoring all 6 `*_NUM_THREADS=1`, and passing `tools/run_suite.py` (`0` non-ASCII, `0` scratch deps, `0` `tools/` import cycles, `0` lingering threads/zombies)?
10. **Incoming-recording onboarding & mode coverage** `[Onboarding, overnight_20261209]`
    - When onboarding or diagnosing newly recorded `.slimebin` captures, were `.meta.json` metadata (`nativeDevices` reconciled against binary frame flags, zero PII/drops) and `pauseTracking` (bit-25) / reset flags verified first, long clips sliced cleanly (`tools/slice_slimebin.py`) with targeted `2-5 min` regression windows extracted, physical behavior windows labeled (stationary-glance post-flush, arm contraction, slew-stall, leg-cross, pre-kneel/kneel, asymmetric-sit), replays tested in both uncalibrated and `calibrated_mounting_mode=True` modes, and `--calib-eval` / Auto-Mount sweeps run with `include_hands=True`?
11. **Continuous full-curve Normal + `Eq0` verification & per-user proportions** `[Step4]`
    - Were continuous `Online - Ref` curves verified in both Normal and `Equalize @ 0.0 s` (`--mode both`) without legacy `frame_aligned`/`xfer_*` or `sigma_yaw <= 6.0` arm masking - scoring area-under-`|e|` MAE, signed bias/drift slope, sustained `> 10 deg` (`2/5/10 s`) excursions, post-reset `t_lock`/`dead_flat_plateau`, `ARM_STARVATION` (`bg_ref_publish_counts`), `G1`-immune 3D `hand_closure_3d`, and `<= 10%` per-slot artifact exclusions (`etalon/timelines/`) with `tools/gate_and_pr_check.py --diff-gate` exiting non-zero on regression - alongside `tools/check_user_proportions.py --verify`?
