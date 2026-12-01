# The SHARK Development Story: From Drifting Trackers and Floating Butts to Clean Rigid Physics

This is the plain-English walkthrough of how **SHARK** (**S**tate-space **H**eading, **A**lignment & **R**igid **K**inematics) evolved off SlimeVR `v21.1.0` through `SlimeVR-Server alpha/v1 @ e6c547d72` (official portable `f0112dd44`) and `SHARK main @ 1d0402f`.

Every major pivot came from breaking something in real VR or hitting a physical wall in recorded data. For full commit ledgers, benchmarks, and checksums, see [progress.md](progress.md). For engineering laws, rejected ideas, and physical limits, see [LESSONS_LEARNED.md](LESSONS_LEARNED.md). For live architecture and open-source/literature attribution, see [HANDOFF.md](HANDOFF.md), [CODE_MAP.md](CODE_MAP.md), and [references/REFERENCES.md](references/REFERENCES.md).

---

## 1. Starting Point: Great Hardware Still Drifted and Floated

We did not start with noisy sensors. The rig ran 9 custom SmolBrain `ICM-45686` 6-axis IMUs calibrated to datasheet limits (`~2.2 deg/hr` bench bias instability, `409.6 Hz` VQF) alongside a Meta Quest Pro (`HEAD` 6-DOF). Magnetometers could not help either: even at knee height in a normal room, indoor steel and desks warp magnetic fields by `15-60+ deg`, worse than pure kinematics.

Even with clean hardware, two real problems broke immersion:
- **Movement-dependent yaw drift:** Trackers still wandered several degrees within ~15 minutes (and much more while sitting), flipping sign with turn direction rather than following a steady `deg/hr` clock.
- **Butt lift and floating feet on deep bends:** Once proportions matched real anatomy, stock SlimeVR's HMD-down straight-stick forward kinematics lifted virtual hips and floated feet `+8..+13 cm` off the floor during deep forward bends, split between `headShift` pitching upward and upper-back rounding that straight spine sticks cannot express.

---

## 2. The Orientation Wall and the Joint-Acceleration Breakthrough

The intuitive first idea was watching tracker orientations: *"if a person can turn 9 yaw knobs until the legs stop waving, surely an optimizer or neural net can too."*

We tried rolling medians, functional knee hinges, controller reach cues, and orientation-only neural networks (`NMP`, `MOSAIC`) trained on disjoint MoCap splits. Even at their best, **orientation alone hit a hard `~3-4 deg` relative (`~4-7 deg` room) observability wall**. Natural stance asymmetry, duck-footed toe-out, and intentional twists look mathematically identical to small yaw drift when you only observe angles. Worse, trusting head orientation directly pulled body trackers `7-176 deg` on sideways looks until head-relative cues were isolated behind physical acceleration checks.

The breakthrough was **3D linear acceleration at shared joints**. Compute knee acceleration from the thigh tracker and again from the shin tracker: they must match unless one tracker's yaw around gravity has drifted. Dynamic acceleration cannot be faked by standing pigeon-toed or glancing at a monitor.

Making that work on SlimeVR took three steps:
1. **Fixing the acceleration frame:** `tracker.getAcceleration()` lives in an un-yaw-reset world frame while SlimeVR mounts rotations on the right. Naive transforms failed (`r = -0.18`); `TrackerResetsHandler.getWorldHeadingFix()` mapped accelerations cleanly into room space (`r = +0.77` mean, `+0.93` on `HIP->WAIST`).
2. **Learning each strap's 3D skin offset:** Trackers sit on skin, not inside joint centers, so spinning a limb adds lever-arm acceleration. Filtering out `6 Hz` soft-tissue wobble with a 4-pole `3.0 Hz` State-Variable Filter (`SVF4`), `OnlineTrackerPositionEstimator` (originally `OnlineStrapSelfID`) learns each strap's 3D offset online and locks `GREEN` only under genuine 3D excitation.
3. **Keeping evaluation honest:** A zero-GC `~200 Hz` binary recorder (`HighRateRecorder`) let us replay real sessions byte-for-byte in Python and compiled Kotlin, treating manual triple-tap resets honestly as `~3-6 deg` human-alignment proxies rather than optical MoCap ground truth.

---

## 3. Three Tries to a Rigid 3D Spine (`0.000000 mm` Stretch)

Fixing butt lift took three completely different designs before landing on the simplest one:
1. **`ClosedChain_v2_Y` (rejected live in minutes):** Fixed foot lift offline by shifting vertical joint offsets, then stretched and compressed spine bones `82-99 mm` in VRChat. Nikki's instant verdict: *"feels like I have a spring integrated into me."* That locked in **Hard Law #1: `0.000000 mm` bone stretch, pure `SO(3)` rotations forever.**
2. **`RigidAngleIK_v2` (rejected live):** Strictly `SO(3)` with zero stretch, but a thresholded floor-contact switch (`c_sup`) popped awkwardly on bent side-steps. Reactive contact switches for spine posture were retired permanently.
3. **Neural spines -> `AnalyticalSmoothSpine` -> 3D `M2c` Cosserat spine:** Recurrent neural nets (`RigidPIP`, `5.82 MB`) finally felt right in VR, until an independent review asked whether a tiny closed-form formula over the same curved-beam angles could replace the network. Zero-weight `AnalyticalSmoothSpine` matched or beat it ~4x faster with zero non-commercial dataset baggage and `~0.000 cm` sitting interference, and upgrading it to an analytic 3D constant-arc-length Cosserat spline (`M2c`, `S-bow` + `C-lean`) later cut bend, crouch, and side-lean errors another `21-38%` while preserving `8T+` upper-chest trackers.

---

## 4. Platform Lag and Zero-Phase Calibration Physics

Two hidden platform bugs explained why live VR still felt sluggish: stock `Prediction`/`SMOOTHING` ran a 6-packet FIFO on orientation while linear acceleration stayed unfiltered (`-30..-36 ms` lag, `8.6 cm` foot overshoot -> lock **`Filtering = OFF`** with a UI warning), and Windows 11 `PROCESS_POWER_THROTTLING` ignored `timeBeginPeriod(1)` on headless `java.exe`, throttling the server to `70.6 Hz` until `WindowsHighResTimer` unlocked true **`161-200 Hz`** updates.

Calibration made a matching leap from `25/50 Hz` causal shortcuts to full **`160-200 Hz` zero-phase forward-backward physics** (`zpFiltFilt` / `zpSVF4`):
- **Mounting (`ContinuousMountingCalibrator`):** Fits squat/tilt planes via Huber-IRLS SVD, polishes bow-legged ("Mermaid") mounts via walking (`-93%` error), tracks whole-body yaw from torso IMUs instead of the headset (eliminating `+42 deg` neck-glance snaps), and solves upper-arm mounts from `70-130 deg` bent-elbow controller or optical-hand XYZ triangles.
- **Proportions & floor immunity (`PhysicsProportionsCalibrator` v2):** Dropped prior-mounting and flat-floor prerequisites so shifted Guardian floors stop warping legs. After reverting a display-only `FLOOR_OFFSET` mistake (`40c6dda1d`, which referenced an unused stock constant), Stage 2 (`1b5ab76de`) shipped continuous floor-closure (`>= 5 cm` sus-floor warning) plus `LegTweaks` lowest-foot floor-jump recovery.
- **Fitting inside `-Xmx128M` (`51cab97d7`, Stage 3A `fbe730047`):** Because stock SlimeVR Electron runs Java at `-Xmx128M`, streaming one tracker at a time (`d = 9`) through a shared lazy `IkCaptureBuffer` eliminated 90 s+ `OutOfMemoryError` crashes and cut `-629` production LOC bit-exact.

---

## 5. Long-Session Survival and the Unified `S^1` Factor Graph

Real 45-to-114-minute sessions exposed every messy VR edge case: taking the HMD off onto a desk, `-29 deg` duck-foot standing, kneeling, 15-second Wi-Fi freezes, `62 ms` Quest Link stalls, playspace recenters (`HmdRecenterGuard`), and deliberate hand pokes on straps. Those runs forged the core heading stack:
- **Resilient strap learning:** Continuous **Cauchy-4** residual weighting stopped chest pokes from collapsing strap offsets (`15 -> 2.2 cm`); mounting resets switched to **verify-instead-of-wipe**; post-GREEN slip checks gained yaw alignment so drift stopped faking slips; torso edges unlocked during ordinary walking via BCLS debiasing; and Change #1 (`f0112dd44`) added a guarded `0.25x` pre-lock non-upright `HIP->WAIST` bootstrap cutting `065729` lock time by **`-123.5 s`**.
- **Unified `9x9` circular `S^1` factor graph:** Shifting the HMD anchor to the cervical neck pivot cut chest noise `3.6x`, and replacing pairwise tree propagation with a joint `S^1` Cauchy-IRLS solver over `HMD -> CHEST`, `E0..E8` (including the `HIP<->CHEST` loop chord), and a `[0.25, 0.90] Hz` CoM anchor closed `6T`/`9T` blind spots.
- **HOLD-not-zero, downstream order & Shot-4 (`86f57c0e3`):** Sitting, lying, quiet standing, and vetoed cycles all **HOLD** applied yaw instead of bleeding to zero; `extendedKnee`/`Pelvis`/`Spine` recompute *after* downstream heading so `85%`-shin-blended knees stop twisting; and Shot-4 added sagittal shin gating against lateral sway, a strap-locked `TinyOri` guard, and `CHEST` anti-unwind rules (`023041 CHEST 19.27 -> 10.86 deg`).

---

## 6. Analog `K9_Final` V2 Pose Filtering and `120 Hz` MoCap SIL

Damping live strap pokes, wobble, and couch squishes at `0 ms` clean lag took three tries: `M0` (`LivePoseDisagreementGuard`) used `0.75 s` inertial spheres that locked `15-33 s` during real lying (`065729`) and lagged `65 cm` behind sofa drops (VQF tilt leak breaks standalone `1-5 s` IMU XYZ integration); offline prototype `M5` dropped spheres, but its binary `p_lying > 0.5` switch snapped `59.5 deg` on sofa shoves; finally **`K9_Final` V2** (`HighDisturbanceTrackerFilter`, `f83a98393`) replaced hard switches with a continuous zero-sphere analog DOB-KF (1st-derivative velocity innovations, `6.2 Hz` `Fossen` zero-DC wobble oscillator, smooth posture-blended hold, and 1-pass `3x3` tree retraction) delivering `0.00 ms` clean lag and `0.000 s` lying lock.

Alongside renaming `OnlineStrapSelfID -> OnlineTrackerPositionEstimator` and `LivePoseDisagreementGuard -> HighDisturbanceTrackerFilter`, a permanent `27`-clip `120 Hz` CMU MoCap SIL gate caught mid-sprint reset transients and fast-swing shin lag that calm bedroom sessions missed, while zero-trace Windows/Linux portables (`portable.mjs` overriding Win32 `SHGetFolderPath`) and a DGX Spark mirror made verification repeatable.

---

## 7. Coupled Online Mounting, Seated 3D PCB Drift and First-Time Setup

Phases 24-26 (`9e2a5d314`..`1dc83fb63`) solved three everyday gaps and tagged **`v21.1.0-shark-alpha1`** under codename **SHARK**:
- **Coupled `OnlineMountingEstimator` & dropout fixes:** Coupling online mounting directly to heading, strap locks, and `K9_Final` stopped small gyro drift from leaking into persistent torso/leg mounting offsets (excluding unobservable upper arms), paired with `LegTweaks` seated knee disengagement (`0.000` chair skating), `HIP -> WAIST` RF-dropout fallback (`42 s` dropouts), and strict `pauseTracking` / HMD-outage cleanup.
- **The breathing collider & `SeatedLyingDriftEstimator`:** While sitting or lying still, frame-level quiet gates hit a hidden statistical trap: asymmetric `0.2-0.4 Hz` chest breathing acted as a collider fabricating `-3.2..-6.5 dpm` of fake yaw drift. Integrating full `5 s` breath cycles (`blk5`) into a 5-state 3D chip-frame RLS with an STFT slow-turn veto tracked drift smoothly across Stand -> Sit -> Supine -> Side-Lie flips.
- **Unified `200 Hz` First-Time Setup & `417x` stall fix (`5b1a5f328`):** Folded blind `6/7/9T` tracker Auto-ID, live swap alerts, active-motion strap-shift alerts, mounting, and proportions into one guided Electron wizard, while splitting `LiveSwapMonitor` and heading locks cut the worst `200 Hz` pose-thread hitch from **`68.5 ms` to `0.164 ms`**.

---

## 8. Honest Ground Truth (`ref_v3`), Unmasking Rules and Disciplined NO-GOs

Once coarse errors vanished, we built an offline non-causal 18-bone solver, upgraded it in Phase 29 to **`ref_v3`** (unifying the yaw-reset gauge across pure yaw resets and adding per-reset 6-DOF VR controller arm closure across `17/18` active spans), froze a `28`-capture (`10.55-hr` / `5.99M`-frame) `11`-KPI Spark diff gate, and built the interactive 3D/2D `shark_replay_viewer`.

That yardstick paid off twice:
- **Regression-vs-Unmasking (`c99685053`):** Wiring real `72-160 Hz` VR `dt` into replay `LegTweaksBuffer` unmasked `10-24 cm` foot-sticking in stock upstream `LegTweaksBuffer`, formalizing a standing rule: degrading clean physics is a regression, whereas exposing a hidden bug or unobservable dead zone via cleaner measurement is an unmasking discovery to track, not revert.
- **Saying NO at corpus scale:** Appealing ideas were dropped cleanly when the full Spark corpus rejected them - Stage 3B's monolithic `5x5` ESKF and continuous post-GREEN `u_hat` adaptation (`NO-GO` on `27/27`), active-wear grounded-shin ZARU (shuffles bury drift `8-50x`), and `Biomech #1` live knee-hinge leg mounting (parked after `65` Spark regressions despite a single-clip win). A `74`-citation biomechanics survey grounded these bounds in formal identifiability, confirming the hard **3-DOF torso/spine observability wall**.

---

## 9. Invisible Background Compute, Extreme Motion and Open Attribution

- **Flat-Load Background Compute (`Phase 30`, `e6c547d72`):** Added `CooperativePacer` (`0.35 ms` work slices / `12 ms` `LockSupport.parkNanos` parks, zero-catch-up, strictly **`0 B`/slice** allocation) paired with Windows EcoQoS + `IDLE -15` + non-V-Cache core affinity and Linux `SCHED_IDLE`, bit-exact (`0.000000 deg` diff) against `f0112dd44`.
- **Background Reference Estimator (`Phase 31`, `3708b56ab`):** Built the streaming `50 Hz / 5-min / 5-15 s-lag` `BackgroundReferenceEstimator` (`12 Hz` AA + `zpSVF4` + circular `S^1` Cauchy-IRLS smoother) atop `CooperativePacer` inside a lazy `6.4983 <= 6.50 MiB` arena (`0 B/tick` ingest, `0 B/slice` solve, `maxSlice = 0.383 ms`, `2.23%` duty). While the core smoother hit Python parity immediately, full `28/28` Spark runs caught subtle closed-loop live-fusion coupling bugs across Rounds 1-3 (`180 -> 116 -> 76` flagged rows, `0` genuine physical regressions): decoupling `OnlineMountingEstimator` Cue C and gaze/seated checks onto pre-bg causal heading, synchronizing `12.0` torso/leg heading gating with an anisotropic `0.5 * eigLv` cap on already-GREEN leg straps (`0` strap regressions), enabling reset-anchored `cal_debias` with an `8`-slot `calPriorRc` table, adding exact same-sign `onlineApplied <-> bgDelta` conservation handoff + `!liveSidewaysGazeActive` burst gating + `0.15 s` sit freeze, and hardening atomic `arenaLock` prior commits (`144 B -> 0 B/slice` by removing Kotlin `Ref$*` closure boxing), `6T`/`7T` mirrored-slot exclusion, clean disable reversion, and `psiCh`-aware gaze holds. Across `10.5545 hr` (`5.99M` frames), `r_lock_yaw` nearly doubled (`18.68 -> 35.74%`), `e_local_rot_p95` max dropped `39.23 -> 29.09 deg`, `e_strap_axial_max` dropped `9.94 -> 6.04 cm`, `f_pull_gaze_rate` fell `-52.5%`, `f_pull_hold_ah` fell `-81.2%`, `target_zero_bleed` frames fell `-31.4%`, and `unexplained_causal_yaw` fell `-27.4%` (`1,877 -> 1,362`). See [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md).
- **Harness Treadmills & Pole/Swing Audit (`63ab875`):** With `0/28` real treadmill or pole/swing captures on disk, physics-consistent synthetic treadmill replays (`12` runs, `825k` frames) and rigid-body + CMU optical rope/swing replays (`9` clips, `82k` frames) on frozen `f0112dd44` showed that realistic `<= 30 cm` harness treadmills stay near room-scale for heading and `32/32` straps **once stock `Skating Correction` is turned OFF** (otherwise sliding stance feet pin up to `49.97 cm`), while tight `<= 10 cm` clamping starves pelvis-bridge chords (`-65..-82%`). Gentle pole orbits help `SVF4` and fast/inverted spins cleanly `HOLD`, while revealing two clear future hardening targets: pre-lock `uChHat` spin absorption (`20.74 cm`) and elevated standing-swing Case C floating-floor / `yStandRef` latching (`+42.95 cm`).
- **Upfront Attribution (`1d0402f`):** Added a `## References` section in [README.md](README.md) and a `291`-entry [references/REFERENCES.md](references/REFERENCES.md) catalog separating prior literature and open-source foundations from SHARK's original engineering.
- **Simulation & Checkup Pipeline Speedup Wave 1+2 (`Phase 31B`, `df83d9c`):** Pure-tooling `SHARK/tools/` acceleration (`searchsorted` cause lookup, `gate_mode=True`, chunked Page CUSUM, selective `.ref.npz` `mmap`, `SwapObserverWorker`/`BgRefProducerWorker` harness parallelism, Spark GB10 big/little Partitioned LPT, and single-SSH `sync_to_spark.py`) cut full `28/28` Spark verification **`393.68 -> 186.27 s` (`2.11x`)** and straggler `230708` **`3.42x`** at exact `384/384 UNCHANGED` (`max_abs_delta = 0.0`) parity ([SIMULATION_PIPELINE_SPEEDUP_20261201.md](results/research/SIMULATION_PIPELINE_SPEEDUP_20261201.md)).
- **Phase 2 Server Runtime, Flat-Load & Internal `IkMath` Optimization (`Phase 32`, `5705f9bab`):** Profiled the live `200 Hz` pose thread, background workers, and `BackgroundReferenceEstimator` end-to-end, objectively rejected external math libraries (`EJML`/`JOML`) in favor of `0`-dependency internal zero-alloc `IkMath` (`cyclicJacobiSymmetric`, `projectToSo3InPlace`, `ZpFilterScratch`), precomputed per-subsegment `zpSVF4` `(dtC, exp(-wn * dtC))` reusing existing `Arena` buffers (`0 B` growth, `48x/12x` fewer `exp()` calls) + `CooperativePacer.maybeYieldNow` + Top-10 yield points (cutting BgRef unpaced CPU `-58.9..-66.5%` to `131-161 ms` and eliminating the `230708` win2 `102.1%` stride overrun down to `12.20 s` / `40.66%` with `0/2,781` slices `> 0.50 ms`), pooled `LiveSwapMonitor` `EvalWorkspace` (`27-28 MB -> 22-29 KB`, `-99.9%`) on cooperatively sliced `BACKGROUND_SMOOTHER` (plus Linux `SCHED_IDLE` for `AUTO_HEADING_WORKER`), fixed a `7.3x` quiet-lying x86 subnormal stall in `HighDisturbanceTrackerFilter` via `1e-20` FTZ (`14.75 -> 4.32 us`, `-70.7%`), eliminated `-Xvalue-classes` boxing (catching and working around a real `kotlinc` local-register lowering bug via `javap -c` in `HumanSkeleton.applyExtendedSpineAndPelvisPrimitive`), skipped the redundant 2nd `headBone.updateWithConstraints(false)` when spine IK is idle (`-10,008 B/tick` without touching `Bone.kt`), and pre-sized `AutoHeadingOriKotlinNet` once at `capT = 600` (`-98.8%` worker allocs). Independent `Model: "pro"` PR reviews (`3B-1`/`3B-2`/`3C`/`3D`) hardened per-slot `rAdjLatest` dropout fallback and race-free `LiveSwapMonitor` workspace release before the `28/28` Spark parity gate passed **`6 IMPROVED / 378 UNCHANGED / 0 TRADE-OFF / 0 REGRESSED`** in `173.292 s` ([SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md)).

---

## 10. Where SHARK `alpha/v1` Stands Today

At **`SlimeVR-Server alpha/v1 @ 5705f9bab`** (with `ref_v3` `5242be8aeee4`): `742/742` JUnit PASS (`24/24` `BackgroundReferenceEstimatorTest`), `spotlessCheck` PASS, Android API 26 clean, `0` new `:server:core` deps, commercial-safe (`MIT`/`Apache-2.0`) weights, `17.525 / 27.111 us/tick` 50k soak (`0.000000 mm` stretch), `21.59-24.09 us/tick` real `60k`-frame pose updates (`-25.8..-30.6%` CPU, `-45.9..-46.3%` allocs), `-99.2%` 1 Hz pose allocs, `-99.9%` `LiveSwapMonitor` allocs, `BackgroundReferenceEstimator` `131-161 ms` unpaced / `10.1-12.2 s` paced (`33.8-40.7%` of 30 s stride, `0/2,781` slices `> 0.50 ms`, warmed `maxSlice <= 0.380 ms`, `6.4854 MiB` lazy arena), `-Xmx128M`-safe batch calibration (`19/19` real, `15/15` synthetic, `0.83 < 6.0 MB`, `0` numeric diffs), `27/27` `120 Hz` CMU SIL PASS, and `28/28` (`10.5545-hr`) Spark 11-KPI validation (`6 IMPROVED / 378 UNCHANGED / 0 REGRESSED` vs `3708b56ab`, re-frozen `etalon/baseline_shark_v1.json` `E84AC6DF...` with `384/384 UNCHANGED` self-diff, `0` NaNs, `0.000542 mm` live stretch, Windows & Linux `x64` zero-trace portables staged).
