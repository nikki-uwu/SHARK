# The SHARK Development Story: From Drifting Trackers and Floating Butts to Continuous Full-Body Physics

This is the chronological, plain-English story of how **SHARK** (**S**tate-space **H**eading, **A**lignment & **R**igid **K**inematics) grew off SlimeVR `v21.1.0` through `2026-12-05` (`SlimeVR-Server alpha/v1 @ 0b6adc1a4` and `SHARK main` with `ref_v3_2` and the canonical Python reference `shark_py/`).

Every major architectural turn came from breaking something in real VR, spotting an artifact with our own eyes in 3D replay, or colliding with a physical observability wall in recorded motion. For commit ledgers, exact benchmark tables, and checksums, see [progress.md](progress.md) and [HANDOFF.md](HANDOFF.md). For physical laws, falsified approaches, and hardware findings, see [LESSONS_LEARNED.md](LESSONS_LEARNED.md). For source structure and prior-art attribution, see [CODE_MAP.md](CODE_MAP.md) and [references/REFERENCES.md](references/REFERENCES.md).

---

## 1. Starting Point: Great Hardware Still Drifted and Floated (`2026-10-08 to 2026-11-21`)

SHARK did not begin with cheap or noisy sensors. Months of firmware and bench calibration hardened nine custom SmolBrain `ICM-45686` 6-axis IMUs right down to datasheet limits (`409.6 Hz` VQF, `~2 deg/hr` stationary bias instability, BLE 2M radio) paired with a Meta Quest Pro headset. Magnetometers could not rescue yaw indoors: even at knee height in a normal room, desk steel and floor structure warp the magnetic field by tens of degrees, worse than pure kinematics.

Once the sensors reached their physical floor, two stubborn problems still broke VR immersion:
- **Movement-dependent yaw drift:** Trackers still wandered several degrees within ~15 minutes of active wear (and faster while sitting), flipping direction with turns rather than following a neat constant `deg/hr` clock.
- **Butt lift and floating feet on deep bends:** Once proportions matched real anatomy, stock SlimeVR's headset-down straight-stick forward kinematics lifted virtual hips and floated feet `+8..+13 cm` off the floor during deep forward folds - split between head-offset pitch and natural upper-back rounding that straight torso sticks cannot bend into.

---

## 2. The Orientation Wall and the Joint-Acceleration Breakthrough (`2026-11-22 to 2026-11-23`)

The obvious first hypothesis was orientation-only alignment: *"if a human can tweak nine yaw sliders until the legs stop swinging crookedly, surely an optimizer or neural network can too."*

We tested rolling medians, functional knee hinges, controller cues, and orientation-only neural networks trained on disjoint motion-capture splits. Even at their best, **orientation alone hit a hard `~3-4 deg` relative (`~4-7 deg` room) observability wall**. Natural stance asymmetry, duck-footed toe-out, and intentional torso twists look mathematically identical to small yaw drift when you only observe angles. Trusting head gaze directly was even worse, dragging body yaw sideways whenever the user glanced at a monitor.

The breakthrough was **3D linear acceleration across shared joints**. Compute knee acceleration from the thigh tracker and again from the shin tracker: because both sensors ride on the same physical joint, their horizontal accelerations must agree unless one tracker's yaw around gravity has drifted. Dynamic acceleration cannot be faked by standing pigeon-toed or turning your head.

Turning that insight into live tracking took three foundational pieces:
1. **Fixing the acceleration frame:** Stock `tracker.getAcceleration()` lives in an un-yaw-reset world frame while SlimeVR mounts rotations on the right. Naive transforms produced negative correlation; mapping accelerations through `TrackerResetsHandler.getWorldHeadingFix()` snapped joint accelerations cleanly into room space.
2. **Learning each strap's 3D skin offset:** Trackers sit on skin, not inside bone centers, so rotating a limb adds lever-arm acceleration. Filtering out soft-tissue wobble around `6 Hz` with a 4-pole `3.0 Hz` State-Variable Filter (`SVF4`), `OnlineTrackerPositionEstimator` learns each strap's 3D offset online and locks only under genuine 3D excitation.
3. **Honest replay data:** A zero-allocation high-rate binary recorder (`HighRateRecorder`) captured live sessions byte-for-byte so we could replay the same real movement in Python and compiled Kotlin, treating manual triple-tap resets honestly as human-alignment proxies (`~3-6 deg`) rather than optical MoCap ground truth.

---

## 3. Three Tries to a Rigid 3D Spine (`2026-11-23 to 2026-11-26`)

Eliminating butt lift took three completely different architectures before landing on the cleanest one:
1. **`ClosedChain_v2_Y` (rejected live in minutes):** Solved foot lift offline by shifting vertical joint offsets, but stretched and compressed spine bones nearly `10 cm` in VRChat. The instant live verdict: *"feels like I have a spring integrated into me."* That locked in **Hard Law #1: zero bone stretch (`SO(3)` rotations only), forever.**
2. **`RigidAngleIK_v2` (rejected live):** Strictly rigid rotations with zero stretch, but a thresholded floor-contact switch popped awkwardly during bent side-steps. Reactive contact switches for spine posture were retired permanently.
3. **Neural spines -> `AnalyticalSmoothSpine` -> 3D `M2c` Cosserat spine:** Recurrent neural models finally felt natural in VR, until an independent review asked whether a tiny closed-form curved-beam equation over the same inputs could replace the neural network. Zero-weight `AnalyticalSmoothSpine` matched or beat the network with zero external dataset baggage and zero sitting interference. Upgrading it on `2026-11-26` to an analytic 3D constant-arc-length Cosserat spline (`M2c`, combining sagittal S-bow and lateral C-lean) improved bends, crouches, and side-leans further while preserving dual-chest tracker setups.

---

## 4. Platform Lag, Zero-Phase Calibration, and `-Xmx128M` (`2026-11-24 to 2026-11-26`)

Two hidden platform issues explained why live VR still felt subtly sluggish:
- **Filtering mismatch:** Stock SlimeVR `Prediction`/`SMOOTHING` delayed orientation through a multi-packet FIFO while leaving linear acceleration unfiltered, creating lag and foot overshoot. Locking **`Filtering = OFF`** (with a UI warning) kept orientation and acceleration time-aligned.
- **Windows timer throttling:** Windows 11 `PROCESS_POWER_THROTTLING` ignored `timeBeginPeriod(1)` on headless `java.exe`, capping the server near `70 Hz` until `WindowsHighResTimer` unlocked true **`160-200 Hz`** updates.

Calibration made a matching leap on `2026-11-26` from low-rate causal approximations to full **`160-200 Hz` zero-phase forward-backward physics** (`zpFiltFilt` / `zpSVF4`):
- **Mounting (`ContinuousMountingCalibrator`):** Fits squat and bend planes via Huber-IRLS SVD, polishes bow-legged mounts during walking, tracks body yaw from torso IMUs instead of the headset (avoiding neck-glance snaps), and solves upper-arm mounts from bent-elbow controller or optical-hand triangles.
- **Proportions & floor immunity (`PhysicsProportionsCalibrator` v2):** Dropped prior-mounting and flat-floor assumptions so shifted Guardian floors stop warping legs, later paired with continuous floor-closure detection (`>= 5 cm` suspicious-floor warning) and `LegTweaks` lowest-foot floor-jump recovery.
- **Surviving stock `-Xmx128M`:** Because stock SlimeVR Electron launches Java with a `128 MB` heap cap, streaming one tracker at a time through a shared lazy `IkCaptureBuffer` eliminated long-capture `OutOfMemoryError` crashes while simplifying the codebase.

---

## 5. Long-Session Survival and the Unified `S^1` Factor Graph (`2026-11-25 to 2026-11-27`)

Real 45-to-114-minute sessions surfaced every messy VR edge case: setting the headset on a desk, duck-footed standing, kneeling, Wi-Fi stalls, playspace recenters (`HmdRecenterGuard`), and poking straps by hand. Those captures shaped the live heading engine:
- **Resilient strap learning:** Continuous Cauchy-4 weighting stopped chest pokes from collapsing strap offsets; mounting resets switched to verify-instead-of-wipe; post-lock slip checks gained yaw alignment so ordinary drift stopped triggering false slip wipes; and torso edges unlocked during normal walking via bias-corrected least squares.
- **Unified `9x9` circular `S^1` factor graph (`2026-11-25`):** Shifting the HMD anchor to the cervical neck pivot cut head-to-chest noise sharply, and replacing pairwise tree propagation with a joint circular Cauchy-IRLS solver over `HMD -> CHEST`, every limb edge (including the direct `HIP <-> CHEST` loop chord for `6T`/`7T`/`9T`), and a low-frequency center-of-mass anchor closed major blind spots.
- **HOLD-not-zero and downstream order (`2026-11-27`):** Sitting, lying, quiet standing, and vetoed frames all **HOLD** applied yaw instead of decaying toward zero; extended knee, pelvis, and spine models recompute *after* downstream heading so blended knees stop twisting.

---

## 6. Analog Disturbance Filtering (`K9_Final` V2) and `120 Hz` MoCap Validation (`2026-11-27 to 2026-11-28`)

Damping strap pokes, tissue wobble, and sofa squishes without adding lag during clean motion took three designs:
1. **`M0` (`LivePoseDisagreementGuard`):** Built short-window inertial spheres that froze trackers during real lying and lagged far behind sofa drops, because VQF tilt leakage ruins standalone multi-second IMU position integration.
2. **`M5` (offline prototype):** Dropped spheres, but a binary lying threshold (`p_lying > 0.5`) snapped violently during sofa shoves and locked jump-squats.
3. **`K9_Final` V2 (`HighDisturbanceTrackerFilter`, `2026-11-28`):** Replaced hard switches with a continuous zero-sphere analog disturbance-observer Kalman filter (velocity-level innovations, zero-DC wobble oscillator, smooth posture blending, and single-pass tree retraction) delivering zero lag on clean movement and zero lying lockups.

At the same time, we added a permanent `27`-clip `120 Hz` CMU MoCap software-in-the-loop gate to catch fast-swing shin lag and mid-sprint reset transients that calm bedroom recordings missed, along with zero-trace Windows/Linux portables and a symmetric DGX Spark verification mirror.

---

## 7. Coupled Mounting, the Breathing Collider, and First-Time Setup (`2026-11-28 to 2026-11-29`)

Phases 24-26 closed three daily usability gaps and tagged **`v21.1.0-shark-alpha1`** under codename **SHARK**:
- **Coupled `OnlineMountingEstimator` & dropout hardening:** Coupling live mounting to heading, strap locks, and `K9_Final` prevented small yaw drift from leaking into persistent mounting offsets (while excluding unobservable upper arms). Paired with `LegTweaks` seated knee disengagement, `HIP -> WAIST` RF-dropout fallback, and strict `pauseTracking` isolation.
- **The breathing collider (`SeatedLyingDriftEstimator`):** While sitting or lying still, naive frame-level stillness gates walked into a subtle statistical trap: asymmetric `0.2-0.4 Hz` chest breathing acted as a collider fabricating several degrees per minute of fake yaw drift. Integrating complete `5 s` breath cycles into a 3D chip-frame recursive estimator with a spectral slow-turn veto tracked real drift cleanly across standing, sitting, supine, and side-lying transitions.
- **Unified First-Time Setup & stall elimination:** Folded blind `6/7/9T` tracker Auto-ID, live swap detection, strap-shift warnings, mounting, and proportions into one guided wizard, while separating `LiveSwapMonitor` and heading locks eliminated multi-millisecond hitches on the live `200 Hz` pose thread.

---

## 8. Honest Ground Truth, Visual Debugging, Shot-4, and Disciplined NO-GOs (`2026-11-29 to 2026-11-30`)

Once coarse bugs disappeared, progress required a sharper microscope. We froze a `28`-capture (`10.5+ hr`) continuous `11`-KPI benchmark on DGX Spark, formalized a **Regression-vs-Unmasking rule** (after real-time replay `dt` exposed pre-existing stock `LegTweaksBuffer` foot-sticking rather than a SHARK bug), and built the interactive 3D/2D `shark_replay_viewer` with dual avatars, Equalize seeding, signed yaw plots, and usability heatmaps.

Inspecting a real 45-minute live recording (`rec_2026-11-30_023041`) where the left knee wandered sideways drove four key outcomes on `2026-11-30`:
- **Shot-4 online heading fixes (`86f57c0e3`):** Standing sway had been fooling three separate gates - `TinyOri` over-clamping clean `SVF4` estimates, planted-foot lateral sway fooling blind scalar shin energy, and a binary chest energy cliff jumping to `TinyOri`. Replacing 2D circular isotropy (which starved straight walking on Spark) with **body-local sagittal swing share (`eFwd`)**, keeping relaxed `TinyOri` overrides on HMD-anchored chest only, and unblocking clean `SVF4` chest unwinds solved standing sway cleanly.
- **Change #1 `HIP -> WAIST` bootstrap (`f0112dd44`):** Upright hip and waist move almost rigidly, delaying torso strap lock for over 15 minutes while upright gating blocked normal bends that actually flexed the spine. Adding a guarded pre-lock non-upright bootstrap (and deferring periodic multi-edge flushes until upright so ski-squats cannot pull straps) unlocked torso learning cleanly.
- **Disciplined NO-GOs at corpus scale:** Appealing ideas that worked on one recording were rejected cleanly when the full Spark corpus exposed hidden physics flaws:
  - *Active-wear grounded-shin ZARU:* Real standing/kneeling shuffles and pivots buried gyro drift `8-50x` and flipped sign across kneels.
  - *Slow bidirectional walking leg mounting (`Change #2`):* Indoor shuffling and natural toe-out dragged leg mounting off the straight travel line.
  - *Live knee-hinge leg mounting (`Biomech #1`):* Seel's yaw-drift-immune scalar hinge law worked offline, yet failed the live closed-loop corpus because leg-mount updates twisted hip/waist heading and fed bad yaw back into the legs (reverted and parked alongside a `74`-citation biomechanics survey confirming the unbreakable **3-DOF torso/spine twist-symmetry wall**).
  - *Anchor-to-anchor 3D gyro-bias learning (parked for `alpha/v2`):* Allan-variance analysis proved warm calibrated `ICM-45686` already sits at the random-walk floor, whereas cold or higher-drift IMUs (`BMI270` / `BNO085`) gain dramatically once deadbanded by Allan SNR.
- **Offline `Reference v3` (`528c3bf`):** Unified the yaw-reset gauge across pure yaw resets (removing a fake 15-second post-reset chest ramp caused by an overly tight pull-to-zero anchor) and added per-reset 6-DOF VR controller arm closure.

---

## 9. Invisible Flat-Load Compute, the Background Reference Estimator, and Weightless Runtime (`2026-11-30 to 2026-12-01`)

A live filter always has to decide immediately from the past; an offline smoother sees both sides of a quiet stretch and bridges cleanly across it. On `2026-11-30` and `2026-12-01`, we brought that non-causal hindsight directly into live VR without ever stalling a headset frame:
- **Flat-Load Background Compute (`e6c547d72`):** Instead of sawtooth CPU bursts that stutter VR frame pacing, `CooperativePacer` slices background math into sub-millisecond quanta with zero catch-up bursts, running under Windows EcoQoS + idle priority (deliberately avoiding Job Objects and background-memory mode, which stall JVM GC) and Linux `SCHED_IDLE` / Android lowest priority.
- **The `BackgroundReferenceEstimator` (`3708b56ab`):** Ported the `50 Hz` / 5-minute / lagged zero-phase smoother onto `CooperativePacer` inside a lazy pre-allocated primitive arena (zero live-tick allocations, zero slice allocations, zero memory when disabled or below `6T`). The core estimator matched Python immediately, yet full-corpus Spark tests caught four subtle live-wiring bugs (mounting and gaze guards reading bg-shifted outputs instead of pre-bg heading, staggered hip-vs-leg waiting gates, fighting static post-reset strap twists, and fast post-sit slew). Fixing that wiring nearly doubled overall heading lock rates while slashing gaze pulls and quiet-posture drift bleeds across the full corpus.
- **Treadmills, pole swings, and upfront attribution (`63ab875`, `1d0402f`):** Physics-consistent synthetic harness tests confirmed realistic VR treadmills preserve heading and strap locks cleanly **once stock `Skating Correction` is turned OFF** (otherwise sliding stance feet pin badly), while pole/aerial swings highlighted two future hardening items (fast-spin chest offset absorption and mid-air standing-height latching). We also added an upfront `References` section and a `291`-entry [references/REFERENCES.md](references/REFERENCES.md) catalog cleanly crediting prior literature and open-source foundations.
- **Making simulation and runtime fast (`df83d9c`, `5705f9bab`):** Vectorizing the Python evaluator and parallelizing Java replay cut the full `28`-clip Spark verification more than in half at bit-exact parity. On the server side, replacing external math library candidates with zero-dependency internal `IkMath` primitives, precomputing filter coefficients inside existing arena buffers, pooling `LiveSwapMonitor`, fixing an x86 subnormal stall during quiet lying, and working around a `kotlinc` value-class boxing bug cut both live pose-thread latency and `BackgroundReferenceEstimator` CPU dramatically while staying completely readable and Android API 26 clean.

---

## 10. Seeing With Our Own Eyes: Circular-HMM Arms, Shoulder Bones, and Live Controllers (`2026-12-01 to 2026-12-02`)

Opening the upgraded 3D Replay Viewer with an unlit personal avatar (kept strictly local and out of git) triggered a cascade of four real discoveries that summary numbers alone never revealed:
1. **Viewer alignment & cache honesty (`0b70603`, `4dd5571`):** Fixed stale replay caching, wired `BackgroundReferenceEstimator` into Equalize mode, rooted both avatars directly at the 6-DOF HMD with `UPPER_CHEST` integrated, shared a single floor-lock across avatars so knee hyperextension clamps stopped shifting heights, and fixed segment-transfer orientation alignment.
2. **Offline `Reference v3.1` circular-HMM arms (`bb2824b`):** Visual inspection exposed wild `20-85 deg` fake arm waves in `ref_v3`. Forensics traced them to clavicle shift breaking rigid-shoulder geometry, a dead diffusion constant, binary forearm-length flips, and an unimodal solver jumping between the **two mirror roots** of circle-sphere elbow-hand intersection. Switching to continuous effective forearm length, bent-elbow gating, realistic gyro diffusion, and an **exact circular `S^1` Forward-Backward HMM** that keeps both mirror roots alive until motion resolves them silenced fake arm waves across every recording while leaving torso and legs untouched.
3. **Unrotated shoulder bones & `6T`/spine sibling gaps (`5f7581c44`, `1bf8bc88f`):** Visual replay caught a real bug in our own downstream heading pass: rotating chest, upper chest, and upper arms left the **shoulder bones** in between stuck on drifted chest orientation, shifting arms sideways even at zero yaw error, while a second constraint pass after spine IK double-clamped arms and hips. Fixing shoulder-bone sync established a permanent standing rule (**never stop at one symptom site - sweep sibling modules for the same bug class**), which immediately surfaced and closed three matching `6T` waist-slot, chest-offset, and single-pass spine/lower-body constraint gaps.
4. **Live independent per-arm 6-DOF controller tracking (`2e5b10da0`):** Equalizing arm walks revealed why live arms still wandered: `BackgroundReferenceEstimator` was disabled on arms while `AutoHeadingRecovery` deliberately decayed arms back to zero during walking. Before porting the circular HMM live, two real-world physics findings shaped the design:
   - *Pythagorean wrist-twist invariance (`NO-GO` on wrist-twist calibration):* Because radial grip offset sits perpendicular to the forearm axis, elbow-to-controller distance stays invariant to forearm pronation/supination - well below anatomical clavicle shift, making a continuous scalar effective length exact.
   - *Real Quest Pro optical freezes:* One recording contained a **6-minute bit-identical controller freeze** (`connected=true`, fresh timestamps) ending in a one-meter snap-back, plus an optical-hand-to-controller switch mid-session.
   - Shipping the live circular HMM inside `BackgroundReferenceEstimator` with an 8-layer optical-fault guard stack and strict `0/1/2` arm-IMU x `0/1/2` controller independence (designed for one-arm accessibility as well as full setups) cut live arm error and zero-bleed dramatically and enabled our first **1 to 1.5 hour live VR sessions without recalibrating**.

---

## 11. The Thigh-Spin Torture Test and Reset-Lifecycle Cleanup (`2026-12-02`, `b6df2f9d1`)

Intentionally twisting a right thigh tracker over `100 deg` mid-session (`rec_2026-12-02_001619`), putting it back, and running `ContinuousAutoMount` exposed five mounting-reset and calibration-lifecycle bugs that offline replay had never triggered because the replay harness bypassed `IkHeadingManager`:
- **Post-squat UI glance skew:** `ContinuousMountingCalibrator` discarded its clean initial standing anchor whenever enough post-squat frames existed, baking whichever direction the user glanced toward the UI into every tracker (later spotted firing live again during a 2-hour session). Adding a two-evidence `StandLock` anchor locked the upright reference cleanly.
- **Unpause-before-reset Gram leak:** `IkHeadingManager` unpaused `BackgroundReferenceEstimator` one line *before* calling `onMountingReset()`, stamping the reset time at `0.0 s` and leaking the entire pre-mount spun-thigh history across the reset. Fixing the call order and hardening reset timestamping eliminated pre-mount bleed while keeping cold-start resets intact.
- **Pure mounting vs yaw-reset separation, `TPOSE_DOWN`, and continuous shift detection:** Separated manual mounting-only resets from yaw-resetting mounts so pure mounting resets stop wiping room yaw or baking drift into reference offsets; transported strap offsets cleanly under `TPOSE_DOWN` arm resets; and upgraded `SessionShiftDetector` from a one-shot startup latch to continuous upright walking detection (catching the `100+ deg` thigh spin in under `10 s` with zero false alarms across the entire benchmark).

Built and verified in a clean isolated workspace before merging, `b6df2f9d1` passed all local gates, independent PR review, and bit-exact Spark parity.

---

## 12. First Real-People Field Tests (`user1` & `user2`), Protocol Truths, and the Continuous System-ID Pivot (`2026-12-02`, `b782eda` -> Next)

Testing SHARK outside our own calibrated 9-tracker rig - on two experienced SlimeVR friends running `6T` Wi-Fi `BNO085` setups (`user1` on Quest 2; `user2` on Steam Frame with live L/R foot trackers) plus our own unbroken 2-hour wear test - changed our mental model of calibration overnight.

Even experienced DIY SlimeVR users ignore rigid calibration dances, shake their heads quickly, wear thighs upside-down, put shins on inner ankles, move hip trackers from front to back, turn a tracker off mid-session, leave `SMOOTHING` turned on, and run mixed firmware versions. To inspect all of these sessions side by side, we added a reusable session slicer (`tools/slice_slimebin.py`), upgraded `shark_replay_viewer` into a 4-source viewer (`Etalon`, `user1`, `user2`, staged long captures) with 12 searchable movement/failure tags, clickable segment jump pills, and a Calibration Inspector, and fixed a Chrome background-tab watchdog bug that caused `Failed to fetch` on long captures (`SHARK @ b782eda`).

Dissecting those real-world captures uncovered four game-changing findings:
1. **Opposite floor errors for opposite reasons:** On `user2`, Steam Frame's floor genuinely *was* `~15 cm` too low - SHARK caught it and nailed `user2`'s shin length within a millimeter of manual tape measurement, which is why `user2` immediately felt SHARK outperform stock SlimeVR. On `user1`, the Quest 2 floor was accurate, yet deep flat chest bends paired with a front hip tracker sinking into clothing hid torso drop in `6T` mode, stretching solved legs underground and triggering a false floor warning.
2. **A 3-layer physical foot-tracker bug (`user2`):** `ContinuousAutoMount` skipped foot trackers while marking mounting complete, stock `resetMountingFeet` stayed off, and SHARK skipped feet while disabling stock `StayAligned` globally - leaving feet stuck pitched up or twisting behind whenever SHARK corrected a shin.
3. **Mixed-firmware `180 deg` acceleration flip & protocol compatibility ([HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md)):** `user1`'s hip tracker sent linear acceleration flipped an exact `180 deg` relative to its quaternion, firing six false `HIP <-> CHEST` swap alerts that tricked `user1` into swapping trackers. A full server protocol audit proved the cause algebraically: `TrackersUDPServer` applies one hardcoded `R_z(-90)` to all protocol `< 22` sensors regardless of `sensorId`, flipping official auxiliary extension IMUs (`sensorId=1`) by `180 deg` - and proved it is auto-detectable from acceleration without forcing users to flash firmware. The same audit also found that `Tracker._rotation` already holds unfiltered zero-lag rotation even when user `SMOOTHING`/`PREDICTION` is enabled, alongside exact fixes for mixed 6-DOF Vive/Tundra setups, `50-100 Hz` packet rates, and powered-off tracker checks.
4. **Why rigid thresholds broke - and the Unified Continuous Full-Body System-ID proof-of-concept:** Rigid angle and speed cutoffs (`> 92 deg` bend rejection, `< 0.16 m/s` head-turn speed gate, `< 44 cm` offline shin rail) punished normal human movement. Nikki articulated the cleaner physics principle: **movement is continuous, not a checklist of rigid poses.** Sample the pose cloud uniformly like *"evenly spaced white balls on water"* so thousands of idle standing frames never drown out brief bends, cancel arbitrary upside-down/sideways/backwards 3D mounting algebraically relative to one calm upright instant, and minimize the coupled rigid-body residual across all streams with soft anatomical priors and zero hard rejection cliffs (preceded only by a tiny discrete pre-pass for `180 deg` firmware flips, role swaps, and coarse compass seeding).

A Python proof-of-concept validated that exact architecture blind (zero pre-mount or metadata hints) across Nikki's captures, random all-9 3D orientation + role-swap torture runs, `user1`, and `user2` - catching `user1`'s `180 deg` aux-IMU flip automatically, eliminating `user1`'s leg inflation, blindly recovering `user2`'s upside-down thighs, inner ankles, back hip, and `~15 cm` floor offset with zero rejections, and proving that turning off uniform pose-cloud sampling degrades solves dramatically.

---

## 13. Wave 2.5: Privacy-First Telemetry, Safe Defaults, 5:00 Auto-Calib Recording & Support Controls (`2026-12-02`, `0b6adc1a4`)

Before handing portable builds to broader beta testers, we stepped back from pure math and focused on privacy, day-one safety, and real-world troubleshooting (`SlimeVR-Server alpha/v1 @ 0b6adc1a4`, atop a clean 9-commit CI-only `upstream/main` sync `09882576c`):
1. **Privacy-first recording metadata cleanup (`HighRateRecorder.kt`, `SHARK-HRR-v1`):** Early debug captures stored raw hardware identifiers, file paths, and custom strings that testers should never have to worry about sharing. Wave 2.5 switched `.meta.json` and `_resets.jsonl` to strict zero-PII allowlists - stripping MACs, IPs, OpenVR serials, 12-hex HID IDs, last-5 HWIDs, usernames, hostnames, file paths, custom board names, firmware compile dates/hashes, and free-form reset sources, while replacing hardware IDs with local random 128-bit salted SHA-256 pseudonyms (`T1..Tn` in `ik_heading_config.yml`, `""` when disconnected).
2. **Conservative safe defaults:** Set `HighDisturbanceTrackerFilter` (`K9`) to opt-in OFF by default (`IkHeadingConfig.poseDisagreementGuardEnabled = false`, making default active pose ticks ~`2x` faster at `12.76 / 14.96 us/tick` while leaving the opt-in toggle intact) and defaulted fresh installs of `FiltersConfig` to `type = "none"` / `amount = 0.0f` without ever touching existing `vrconfig.yml` files.
3. **Automatic calibration recording, hard `5:00` cap, and the `-Xmx128M` G1 humongous cliff:** Upgraded `HighRateRecorder` to a shared dual-sink recorder (`manualSession` + `calibSession`) that automatically saves `autocalib_*` captures (flushing before solve and on cancel/shutdown) and shows a shared green `<CalibRecordingSavedBanner />` across Proportions, First-Time Setup, and Auto-Mount whether calibration succeeds or fails. Adding a monotonic `5:00` (`300 s`) auto-stop and in-place `<= 24k` buffer compaction (`200 -> 100 -> 50 Hz`) exposed a subtle JVM edge case under `-Xmx128M`: G1GC treats any array larger than `512 KiB` as a humongous allocation, which `300 s` subsampled captures in `BlindTrackerAutoId` crossed. Capping `BlindTrackerAutoId` at `6,000` subsampled frames (`421.9 KiB < 512 KiB`) and `FirstTimeSetupCalibrator` at `16,000` retained solve frames kept every `-Xmx128M` ballast stage cleanly at `0.00 MB` retained delta.
4. **Three UI support controls:** Added a reversible master **SHARK ON/OFF bypass** (vanilla SlimeVR fallback restoring `StayAligned` and `TrackerAccelPolarityMonitor` while preserving saved offsets and marking Home cards `"Bypassed"`), **Reset All Learned State** (`POST /api/ik/reset-learned`, keeping user toggles and tracker pseudonym maps intact), and a pure-ASCII zero-PII **Copy Support Summary** (`GET /api/ik/support-summary`), alongside viewer support for privacy-sanitized `SHARK-HRR-v1` metadata and opt-in `--trace-window` CSV export in `EtalonReplayRunner.java`.

---

## 14. Phase 39: Moving Algorithm Research to a Canonical Python Reference (`shark_py/`, `2026-12-03` -> `2026-12-04`)

We wanted to try a change to the heading solver, replay a real recording, and see what it did to a knee or shoulder before translating it into the live server. We built a Python reference around the same recordings, skeleton and physics as Kotlin `alpha/v1`. The Replay Viewer can run either engine on the same movement.

The first version followed Kotlin closely enough to compare the two implementations block by block. We then replaced the object-heavy code with NumPy arrays. That compact version was about 16,300 lines, but Python still dispatched every frame. Compiling the frame loop let it advance many frames at once, while background heading estimates were computed separately and applied at their scheduled recording times.

Replays also showed why the timing of a correction matters. On recordings with several resets, Python finished a background solve and then discarded it because two modules counted recenters differently. Using the reference estimator's own counter restored those corrections. The Viewer now opens with Python by default, with the Kotlin engine alongside it for comparison. [Python-to-Kotlin porting map](shark_py/PORTING_MAP.md)

---

## 15. Where SHARK Stands Today and What Comes Next (`2026-12-04`)

The released Kotlin server is `alpha/v1 @ 0b6adc1a4`. It combines continuous heading recovery, controller-assisted arm tracking, calibrated mounting offsets and a rigid skeleton. The 28 recorded sessions and the CMU motion-capture suite give us a way to check the Python reference against that release.

What comes directly next follows naturally from our `2026-12-02` / `2026-12-04` milestones:
- **Wave 1 (`Reference v3.2`, shipped):** Landed the offline reference fixes uncovered by real users - removing the artificial `< 44 cm` shin rail for shorter users, guarding sub-second reset spans and short strap-shift slivers, upgrading batch mounting to torso-IMU `StandLock` with anatomical flexion-polarity checks, adding iterative sparse-peeling `O_24` acceleration-polarity detection, and re-freezing the `28`-capture Spark baseline.
- **Wave 2 (`2026-12-02`, shipped in `SlimeVR-Server alpha/v1 @ 73ed1f5b4`):** Landed Live Drop-Ins #4/#5 and Protocol P0 hardware normalization rails across `33` server files - live `TrackerAccelPolarityMonitor`, unfiltered `Tracker.getPhysicsRotation()` smoothing bypass + `StampedLock` seqlocks, heartbeat no-spoof + `50 Hz` rate-adaptive packet age + `500-950 Hz` wall-clock HMD freeze/recenter guards, urgent `6T` `K9` & `HumanSkeleton` hemisphere-safe blending + powered-off isolation, `8T` physical foot alignment + per-slot `StayAligned`, mixed optical 6-DoF isolation, and calm head-neck calibration.
- **Wave 2.5 (`2026-12-02`, shipped in `SlimeVR-Server alpha/v1 @ 0b6adc1a4`):** Landed the CI-only `upstream/main` sync (`09882576c`), privacy-first `SHARK-HRR-v1` recording metadata cleanup, conservative safe defaults (`K9=OFF`, fresh `FiltersConfig=none/0.0f`), dual-sink automatic calibration recording with `5:00` auto-stop & `<= 24k` `-Xmx128M` compaction + green save banner, and 3 UI support controls.
- **Python reference.** The compiled replay work is in SHARK. The live server still uses the released Kotlin implementation. [Current verification results](HANDOFF.md)
- **Next Priorities (Python-First via `shark_py/` -> 1-to-1 Kotlin Port):**
  1. **Elbow / Arm-HMM Fix (`alpha/v1`):** Promote the `085001` elbow capture, prove the pure-physics arm-HMM fix cleanly across `085001` + all `28/28` captures in `shark_py/`, port the verified math diff to Kotlin `alpha/v1`, and release.
  2. **Wave 3 (`alpha/v2`, Unified Continuous Auto-Proportions & Auto-Mount):** Close the last two edge-case residuals in `shark_py/` across the full dataset, trim Wave 2 complexity headroom, and port 1-to-1 into Kotlin with `Automatic Mounting` wired onto the same unified engine.
  3. **Wave 4 (Heading & Strap-Creep Hardening):** Rebase onto Elbow Fix + Wave 3 and validate end-to-end.

## 16. Why the elbow moved while the hand stayed put (2026-12-05)

In `085001`, the avatar's right elbow swung outward during a conversation. The controller still knew where the hand was. With the upper arm hanging almost vertically, a small change in assumed elbow-to-grip distance made an 11 deg arm turn look plausible. The first estimator change (`KNEEL_C0`) stopped that pull, but also delayed a useful correction on another recording by about three and a half minutes. A narrower change, Guard B, compared holding with turning while allowing a plausible grip distance for each. It stopped the false pull and preserved the useful turn.

A second finding made it into Python replay. Revisiting a familiar hand pose can reveal a *change* in arm heading even when its absolute angle is uncertain. Using chest yaw to compare visits let chest drift masquerade as arm drift. Comparing them in an optical frame removed nearly all of that false response. The background solve supplies an absolute heading at a known time; the tracker carries forward only the supported change since that time. In a blind trial it corrected the left arm before the next background update and held through a longer right-arm gap with no convincing match. [Experiments, alternatives and full-recording results](results/research/OPTICAL_ARM_ANCHOR_20261205.md)

### Bringing the optical anchor into the live server

The JVM port exposed a timing detail the equations alone did not capture. Just after a reset, the server admitted a hand pose about eight seconds earlier than Python and later used it to infer a turn. Starting the new history at the first complete observation block after the new-gauge poll removed that discrepancy. On Spark the server then reproduced both the earlier left-arm correction and the long right-arm hold. [Server port and Spark validation](results/research/OPTICAL_ARM_SERVER_PORT_20261205.md)

## 17. Making the offline reference truly continuous and inspectable (2026-12-05 - 2026-12-06)

After wearing the portable build at Contain (`rec_2026-12-05_062454`), inspecting the replay exposed a deeper problem in the offline reference itself: software resets (`yaw`, `Auto Mount Apply`, and `PhysicsProportionsV2`) and a legacy global 9-tracker strap-shift cut were still splitting the offline timeline into disconnected worlds. On `231106`, tapping the chest at `663.2 s` triggered a global cut across all nine trackers that severed the arm chain and blew up `L_Arm` by `+98.5 deg`, while the proportions reset at `175.1 s` created vertical cliffs across the body.

Two steps turned the offline reference into a clean diagnostic baseline (`ref_v4_1`):
- **Shared PCB-frame attachment & true software-reset continuity:** Tracker positions and torso tilt now live on smooth 10 s knots in fixed physical PCB coordinates (`tools/offline_attachment.py`, `tools/offline_knee_attachment.py`), software resets act only as coordinate bookkeeping and anchors rather than discontinuity walls, and real physical strap moves (such as `231106` chest/waist/hip handling or `001619` right-thigh spin) loosen continuity strictly per tracker.
- **Clean arm decoupling, Pass 2 feedback & `Reference Inspector` tab:** Rigid chest-to-arm acceleration is locked off from pulling arm yaw, physical arm drift (`0.30 deg/sqrt(s)`) with two-level Schur `d_eff` marginalization is restored, Pass 2 feeds Pass 1's torso tilt, knee twists, and clean wobble weights back into yaw/mount/arm smoothing without overwriting Stage 2's bow-compliant neck vector, and the viewer gained a `Reference Inspector` tab showing local-bone position, mounting, world yaw drift, and joint-pair residuals for Pass 1 vs Pass 2 across all 9 bones. Equalize replay also now carries its seeded chest mount across yaw-only taps (`shark_py/io/replay_runner.py`). All 29 recordings (`28` corpus + `062454`) were rebuilt cleanly in parallel across Windows and DGX Spark (`29/29 PASS`, `0.000000 mm` stretch, `0` NaN). [Joint attachment model](results/research/OFFLINE_JOINT_ATTACHMENT_20261205.md)

## 18. Stock comparisons, strap preservation, arm collinearity, and fast rebuilds (2026-12-07 - 2026-12-08)

Comparing SHARK directly against stock SlimeVR in the 3D Replay Viewer - alongside an interactive output-smoothing preview - turned three visual glitches and one slow developer bottleneck into clean, verified fixes across both Python and the live Kotlin server:

- **Replay Viewer Stock comparison & honest smoothing verdicts:** Adding a third simultaneous Stock SlimeVR avatar and curve to the Replay Viewer let us see exactly where SHARK wins over stock from the first minute of real resets. Testing an interactive smoothing preview confirmed that unconditional output smoothing and blanket arm-likelihood scaling both slowed genuine recoveries on other recordings, so both were rejected as production defaults while keeping the preview tool in the viewer.
- **Fixing the yaw-reset and online-mounting double-apply seam:** Inspecting a sudden right-shin jump right after a manual yaw reset exposed a frame mismatch: the reset aligned the raw tracker without accounting for the small online mounting offset already learned, so the same twist got applied twice on the next frame. Composing the learned mounting angle into the yaw reset eliminated the jump cleanly with zero regressions across the full recording library.
- **Stopping Auto-Mount from snapping straps to bone centers:** Running a quick ski-pose Auto-Mount had been pulling already-learned thigh and shin straps back toward the middle of each bone and wiping them on large room turns. Four interacting causes - ignored prior strap positions, a zero-centered pull applied twice, blind overwrites on weakly excited moves, and a low turn-angle wipe cliff - were fixed together so Auto-Mount now reuses converged strap positions when excitation is weak and rotates them cleanly across room turns instead of wiping them.
- **Fixing the bicep-curl arm dip with a body-size-invariant collinearity guard:** During flat, single-axis bicep curls, assuming a fixed forearm length made a small elbow-to-hand distance change look like an upper-arm yaw turn, pulling the arm sideways. Rather than dampening all arm corrections, a dimensionless collinearity and step-size guard checks whether the forearm motion actually constrains heading independently of grip distance before accepting a cold arm correction - eliminating the bicep-curl dip while preserving real arm rescues across every recording. (A separate mild chest sawtooth on `023041` was also traced to head-roll leverage in the offline reference itself rather than live tracking.) [Auto-Mount reuse, forensics, and arm Schur guard](results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md)
- **Making cross-file Python replay rebuilds fast and trustworthy:** Because the compiled `200 Hz` Python loop previously inlined every physics module into one monolithic binary, editing a helper file could silently run stale compiled code or trigger a multi-minute full rebuild. Adding transitive cross-file cache hashing, collapsing redundant constant-value specializations, splitting the six major physics subsystems behind clean compiled seams, and pre-warming reset dispatch paths shrank the compiled cache nearly in half, made isolated workspace copies reuse warm builds in about a second, and made single-file physics edits rebuild cleanly in seconds with byte-identical replay output. [Numba build and seams optimization](results/research/NUMBA_BUILD_AND_SEAMS_OPTIMIZATION_20261208.md)
