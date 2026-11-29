# The `alpha/v1` Development Story: From Drifting Trackers and Floating Butts to Clean Rigid Physics

This is the plain-English story of how a custom SlimeVR server stack evolved from "why does my avatar drift after 15 minutes and float off the floor when I bend over?" to a clean, commercial-safe, Android-safe `alpha/v1` release candidate (`d43de082e`, staged as `SlimeVR Server d43de082`) off SlimeVR `v21.1.0`.

Every pivot came from breaking something in real VR or hitting a physical wall in recorded hardware data.

---

## 1. The Starting Point: Good Hardware Still Drifted and Floated

We did not start with noisy hardware. The test rig ran 9 calibrated `ICM-45686` 6-axis IMUs (`~2.2 deg/hr` bench bias instability, per-device gyro sensitivity and cross-axis calibration, VQF at `409.6 samples/s` with rest-bias learning on and motion-bias learning off) alongside a Meta Quest Pro (`HEAD` 6-DoF native tracking).

Even with clean sensors, two real problems broke immersion:
- **Heading drift over ~15 minutes:** Trackers still wandered several degrees (and much more during long seated VRChat hangs), and wear drift turned out to be largely movement-dependent rather than a fixed bench drift rate.
- **Butt lift and floating feet on deep bends:** With old fudged `vrconfig.yml` proportions, forward bends quietly dropped hips `-3.75 cm`; once calibrated to true anatomical proportions (`024803`), during 90-113 deg straight-leg forward bends, stock SlimeVR's raw HMD-down forward kinematics lifted the virtual hips `+3.3 to +8.4 cm` and floated the feet `+8.4 to +12.6 cm` off the floor. Half came from `headShift` pitching upward as you look up/down; half came from the chest strap pitching past 90 deg during upper-back rounding while the solver treated the spine like rigid straight sticks.

---

## 2. First Tries and the Orientation-Only Wall

The intuitive first idea was: *"A person watching 2 minutes of movement can turn 9 yaw knobs until the legs stop waving and the avatar looks natural. Surely an algorithm or neural network can do the same from tracker orientations."*

We tried both simple heuristics and serious models:
- **Heuristics:** 90-second rolling medians, single-joint functional knee hinges, controller-to-elbow reach cues (and held Quest Pro inside-out controllers that silently drift and smoothly pull back on re-lock), and Round 6's joint-angle optimizer. They either broke on flexed-knee twists, threw `+79 deg` false reach cues, or worsened untouched poses (`+16.3 deg` invented drift on `0 deg` sham controls).
- **Orientation-only neural nets:** `NMP-TTO`, `MOSAIC`, `IterMOSAIC-v3`, and `FlowMotionPrior-v2` trained on strictly disjoint MoCap splits. Pairing `MOSAIC-v2 + NMP-v3` with an `18 deg` cross-agreement gate cut `+-180 deg` error to `5.08 deg` (`3.81 deg` in `Phase3_Hybrid_ori`) and beat zero across 21 real live resets (`4.42` vs `4.64 deg` room), yet even at their best **orientation alone hit a hard ~3-4 deg relative (`~3.8-7 deg` room) observability wall**. Natural human posture asymmetry, duck-footed stance, and intentional hip or shoulder twists look indistinguishable from small yaw drift when you only observe joint angles.

We also learned why head-coupled alignment breaks in VR:
- SlimeVR's `StayAligned` works by gently nudging trackers toward a relaxed neutral posture, which does not know when you are intentionally posing arms or looking around.
- Worse, our own first neural room-heading model (`FusSafe v1`) trusted `R_hmd` room cues too easily. Walking or standing while **looking sideways (`+-45/90/180 deg`)** dragged trackers by `7 to 176 deg` toward where the headset was looking. Isolating head-relative orientation unless confirmed by real physical acceleration (`FusSafe v2`) knocked those false pulls back to `0.00 deg`.

---

## 3. The Physics Breakthrough: 3D Joint-Center Acceleration + Learned Strap Offsets

If orientation hits a 3-4 deg wall and indoor magnetometers get warped `15-60+ deg` by steel rebar, desks, chairs, and headset magnets, what physical signal is left?

**Linear acceleration at shared joints.** If your thigh and shin trackers sit on the same leg, the 3D acceleration of the knee joint center computed from the thigh tracker must match the 3D acceleration of the exact same knee joint center computed from the shin tracker - *unless* one tracker's yaw around gravity has drifted. Unlike orientation, real dynamic acceleration cannot be faked by standing slightly pigeon-toed or looking over your shoulder.

Making that work on real SlimeVR hardware took three pieces:
1. **Fixing SlimeVR's acceleration frame:** `tracker.getAcceleration()` lives in an un-yaw-reset raw world frame, and SlimeVR's mounting rotation sits on the right side (`R_adj = Y(psi) * R_raw * B_i`). Naively rotating accelerations with `R_adj * R_raw^T` failed (`r = -0.18`). Adding `TrackerResetsHandler.getWorldHeadingFix()` mapped every tracker's acceleration cleanly into SteamVR room coordinates (`r = +0.77` mean across 8 tree edges, `+0.93` on `HIP->WAIST`).
2. **Learning each strap's exact 3D skin offset (`OnlineStrapSelfID`):** A tracker strapped to skin does not sit at the bone's joint center; spinning your leg creates tangential and centripetal accelerations proportional to that 3D lever arm `u_i`. Using a 4-pole `3.0 Hz` State-Variable Filter (`SVF4`) - which removes `6 Hz` soft-tissue wobble and avoids noisy numerical differentiation - `OnlineStrapSelfID` solves all 8 body-tree edges via 6x6 Cholesky at `1 Hz` and locks `GREEN` only when an edge has genuine 3D excitation (`min_eig >= 40.0`) and stable convergence (`< 0.8 cm` drift over `10 s`). Raising the saved radial offset limit from `0.22 m` to `0.30 m` let `0.265 m` upper-arm offsets persist cleanly too.
3. **Landing on the biomechanics sweet spot:** Putting observability gating (Olsson/Kok 2020; Kok et al.), 3D joint-center acceleration matching (`SVF4`, Seel et al. 2014), and sliding-window consistency + orientation cross-checking (Weygers/Kok 2020; Li et al. 2026) together brought our solver right into the magnetometer-free literature sweet spot (~3 deg average accuracy when movement excites the joints, `0.00 deg` false drift when sitting still).

---

## 4. Honest Evaluation: No Fake Victory Laps

Good offline scores fooled us more than once, so we built strict ground rules for measuring progress:
- **Offline headless replay harness:** We built `HighRateRecorder` (`SLIMEHR1` binary format, zero-GC pool at ~`161-200 Hz`) so we could deterministically replay raw live captures byte-for-byte through both Python prototypes and compiled Kotlin builds.
- **Multiple test angles:** We scored real manual triple-tap yaw resets across multi-hour play, synthetic multi-tracker scrambles (`+-5` to `+-180 deg` and common `90 deg` room shifts), and targeted safety suites (chair sitting, reclining/lying, kneeling, sideways head looks, HMD-on-table, and Wi-Fi dropouts).
- **Brutal honesty on limits:** Manual yaw resets are **not** millimeter-accurate optical MoCap - they measure how the wearer chose to align their avatar (`~3-6 deg` human variation). And because we tuned guard thresholds while debugging our own `.slimebin` captures, those captures became **development regressions**, not independent unseen test sets.

---

## 5. Solving Butt Lift & Springiness: Three Tries to Simplicity

The spine solver went through three completely different designs before landing on the simplest possible answer:

1. **`ClosedChain_v2_Y` (Rejected Live Immediately):** Passed 10/10 offline checks (`0.001 mm` parity), then lasted minutes in VR. It solved foot lift by calling `Bone.offsetWorldY()` to push joints vertically. In VRChat, that stretched and compressed spine bones by `82-99 mm` during walking and crouching (worsening LAFAN5 3D hip `+63%` and breaking immediately on frog-crouch + side-steps). Nikki's immediate verdict: *"feels like I have a spring integrated into me."* That birthed **Hard Law #1: `0.000 mm` bone stretch, forever.**
2. **`RigidAngleIK_v2` (Rejected Live):** Rebuilt strictly with pure `SO(3)` unit-quaternion rotations (`0.000 mm` stretch). Offline numbers looked clean, but a reactive floor-contact switch (`c_sup`) grabbed and popped during bent-over side-steps. We retired reactive floor-contact gates for spine posture permanently.
3. **`RigidPIP_9IMU_v2` -> `RigidPip9ImuV3` -> `AnalyticalSmoothSpine`:** A zero-threshold `50 Hz` recurrent neural solver (`RigidPIP_9IMU_v2`, `2.85 MB`) first solved springiness live in VR (though over-pushing straight bends `-4.7 to -5.24 cm` at the hip), and `RigidPip9ImuV3` (`5.82 MB`) fixed deep bends via four curved-beam spine scalars (`r = +0.96`). Then an **independent engineering review** challenged us: could a tiny closed-form formula over those same curved-beam angles match it?
   - We tested `AnalyticalSmoothSpine`: **0 neural weights, ~30 scalar operations, `0.0004 mm` max stretch.**
   - It matched or beat the `5.82 MB` neural net on straight bends (`0.62` vs `1.25 cm`), cat-cow, ski poses, and floor rises, dropped sitting/quiet-standing interference from `0.5-1.8 cm` down to **`0.000-0.003 cm`**, ran ~4x faster in the 50k-tick soak (`19.1` vs `76.2 us/tick`), and wiped out all non-commercial MoCap licensing baggage in one stroke.

---

## 6. The Hidden 70 Hz Windows 11 Bug and Filter Lag

During live testing we kept noticing subtle sluggishness and overshoot on side-steps. Two hidden platform issues explained why:
- **Filter lag (`Prediction 10-20%`):** Session 1 (`012120`) measured `+28 ms` `adj`-vs-`raw` smoothing desync and `+18 ms` SlimeVR-to-SteamVR HMD lag; auditing live A/B/C side-steps in `034757` showed `Prediction 10-20%` added `-30 to -36 ms` lag, `4.3-5.0 cm p95 / 8.6 cm peak` foot overshoot, and `3.1x` quiet jiggle (`0.179` vs `0.049-0.063 deg`). Keeping **`Filtering = OFF` (`none`, `0%`)** gave `0.00 ms` phase lock.
- **Windows 11 `70.6 Hz` timer throttle:** Even after calling `winmm.timeBeginPeriod(1)`, our `200 Hz` recorder proved the server loop was plateauing at `70.6 Hz` (`p50 dt = 15.46 ms`, `73.6%` of frames pinned to `15.625 ms`). Windows 11 `PROCESS_POWER_THROTTLING` (`IGNORE_TIMER_RESOLUTION` + `EXECUTION_SPEED`) was coalescing both `DesktopHIDManager` (USB dongle polling) and `VRServer` child `java.exe` sleeps back to `15.625 ms`. Opting out via `SetProcessInformation` and requesting `NtSetTimerResolution(0.5 ms)` in `WindowsHighResTimer` unlocked true **`161.6-200 Hz`** live updates, while `WindowsThreadScheduler` pinned background work onto `9950X3D` CCD1 at `IDLE` priority so VRChat/SteamVR keeps CCD0 untouched.

---

## 7. Continuous Auto Mount, Mermaid-Legs & Better AutoBone

Two calibration pain points needed custom physics too:
- **Bow-legged mounting (`Mermaid Legs`) & Continuous Auto Mount:** An orientation neural net could not fix static yaw mounting errors (`mountFix^-1 * rot * mountFix` conjugation looked invisible to it). `ContinuousMountingCalibrator` fits squat/tilt planes via Huber-IRLS SVD (`0.48 / 0.92 deg` blind Ski Pose MAE), verifies tilt sign cleanly against opposing-tilt cancellations, and adds optional `Fused_SVF4_WalkSwing` walk polish (`-92%` error on `+-25 deg` bow-legged mounts).
- **Bout-segmented AutoBone (`PhysicsProportionsCalibrator`):** Casual 2-minute walking failed to identify leg lengths (`4.66 cm` MAE) due to ankle/foot-roll ambiguity without foot trackers, whereas a 15-second deliberate sequence (head nods, arm reaches, 2 deep planted squats + bow) hit `0.85 cm` all-6 MAE. Segmenting head turns and planted-foot stances into contiguous bouts stopped long room walks from railing bone estimates and preserved calibrated chest splits on weak captures.

---

## 8. Long-Session Hardening (2-Hr & 84-Min Live Runs) + Independent Review

Taking the stack into a `113.8-minute` session (`230708`, `1,099,623` frames) and an `83.9-minute` session (`032604`, `811,605` frames), followed by a formal independent engineering review, caught every subtle edge case:
- **Real bugs caught & fixed:**
  - *HMD on table (`BUG-A1`):* Taking the headset off collapsed the standing height EMA and fooled heading/strap/spine detectors -> fixed with `isHmdOffHead()` motion/chest cross-checks.
  - *Duck-foot wrong-way lock (`BUG-A2 / A2b`):* Standing/perching quietly with `-29 deg` natural toe-out in `032604` caused a `+20.9 deg` wrong-way `R_SHIN` lock on the older `1c3af331` build -> fixed by arming `SVF4` opposition vetoes across all valid edges (`inf >= 180`).
  - *Kneeling (`BUG-A3`) & Microwave Wi-Fi dropouts (`61-124 s` in `032604`):* Added shin-up height gate (`max(rLshY, rRshY) >= 0.45`) and `ageMs <= 50 ms` stale-packet filtering across `14-16 s` wireless freezes.
  - *Post-1-hr-sit stall (`BUG-A6`) & graph propagation (`FusSafe_v4` / `P1-P4`):* Fixed a 40 s post-sit recovery stall when `TinyOri`'s 2-minute ring still held sitting frames, fixed broken-edge `PathProp` propagation, unlocked `17/17` segments via late per-edge baseline capture (`LateEdgeCal`), stopped stationary target creep (`CleanTarget`), guarded `pauseTracking` against tick compounding, and preserved stock `StayAligned` fallback on `< 6`-tracker or unavailable layouts.
- **Sitting/lying reality check:** Across `1,604` real chair/recline/lying windows, horizontal torso acceleration sits at `0.018-0.066 m/s^2` (sensor noise floor, `0%` full-tree closure), while backrests and crossed legs shift straps `5.3-9.6 deg`. Sitting and lying **must** stay paused (`PAUSED_POSTURE`).
- **Playspace recenter & HMD glitch guard (`HmdRecenterGuard`):** Auto-shifts all physical tracker `yawFix` values on clean playspace recenters (`< 0.001 deg` error), ignores re-don snaps after `>= 0.25 s` freezes, and catches SteamVR `0.10 s` velocity-silence dead-reckoning (`0` false triggers across `1.18M` real frames; caught all 3 real ~2 s freezes in `230708`).
- **Three deliberate NO-GOs that kept the design honest:**
  1. *Constant `deg/hr` drift slopes:* Rejected because wear drift on calibrated `ICM-45686` trackers depends on movement and flips sign with turn direction.
  2. *Online IK-fed sensor intrinsics:* Rejected because tuning gyro scale/cross-axis matrices from downstream IK outputs creates an estimation-on-estimation feedback loop that absorbs the solver's **algorithmic footprint** instead of true hardware physics.
  3. *HMD 3D position ZUPT / walk-stride cues (`hmd_zupt_heading_study`):* Returned **NO-GO** - single-stance ZUPT pulled `3.96 deg` false error on sock glide, dual-stance was swamped by `1.49 cm` crouch/sway residuals, and debiased walk-stride tied `alpha/v1` identically (`2.92 == 2.92 deg` on real captures) because walking already excites `SVF4`.

---

## 9. Arriving at `alpha/v1`: Clean, Portable, and Ready to Test Live

All of those hard-won lessons were distilled onto a clean local branch `alpha/v1` (`e28433f7a`) off upstream SlimeVR `v21.1.0`:
- **Android-safe & clean dependencies:** `:server:core` has zero desktop/JNA/HTTP/Swing imports and adds zero new Gradle dependencies (reusing stock `commons-math3` via `IkMath`). Desktop features (`IkSidebandServer`, `WindowsHighResTimer`, `WindowsThreadScheduler`) live cleanly in `:server:desktop`.
- **100% commercial-safe (`MIT`/`Apache-2.0` compatible):** Removed LAFAN1/Bandai non-commercial `RigidPip9ImuV3` weights (`5.82 MB`) in favor of `AnalyticalSmoothSpine` (`0 B`), and retrained `AutoHeadingOriKotlinNet` (`2.64 MB`) strictly on CMU MoCap + Nikki's own captures supporting **`6+` trackers** (`Chest + Hip/Waist + 2 Thighs + 2 Shins` minimum).
- **Verified baseline:** At `e28433f7a`, `alpha/v1` passed `spotlessCheck`, `527/527` JUnit tests, `19.13 us/tick` 50k soak, and `-Xmx128M` headless launch into `dist\slimevr.jar`.

---

## 10. Live Wear-Test Polish on `alpha/v1` (`fc208749e` -> `2dcd20faa`)

Wearing `alpha/v1` across five real play sessions in a row stress-tested every corner of the stack in actual VR:

1. **Playspace recenters worked cleanly live (`020547`, `025130`):** `HmdRecenterGuard` handled `-78.2 deg` and `+16.9 deg` VR recenter jumps seamlessly while maintaining zero false triggers.
2. **Squat shrinkage, chest box placement, and 3D arm circles (`020547` -> `fc208749e`):**
   - The 3D chest box initially sat near the belly because `IkHeadingManager` offset it by both `upperChest + chest` instead of `chest` alone (`+20 cm` fix onto the sternum).
   - Slow quiet squats slightly shrank learned shin offsets toward the knees (`Errors-in-Variables` attenuation under weak rotation), so `OnlineStrapSelfID` gained a rotational excitation gate (`MIN_EDGE_K_FROB = 4.0`) and `15%` bone-proportional axial bounds.
   - 3D arm circles or casual walking after clean squats used to overwrite `ContinuousMountingCalibrator` back from `9/9 ready`; latching already-solved planar bouts and allowing standing planar arm raises (while still rejecting 3D circles) kept calibration `9/9 ready`.
3. **Hand pokes and 50-minute sitting leaks (`025130`, `031027`, `043013` -> `f50819e4c`):**
   - Deliberately poking the chest strap or wiggling leg trackers in `025130` collapsed `WAIST->CHEST` by `15 cm`. Instead of brittle centimeter cliffs or a neural net, **one line of continuous Cauchy-4 physics residual weighting** (`w = 1 / (1 + (r / d)^4)` scaled by bone size and **observed** joint acceleration `||y||`) knocked the chest error down to `2.2 cm` (`G1 = 0`) while keeping every clean capture and synthetic body size at `8/8 GREEN`. We also tested live-pose bump freezing and explicitly skipped it because smoothing adds `50-125 ms` lag and cannot separate a bumped chest hold from quiet thoracic slouching.
   - The 50-minute `031027` session uncovered four real `AutoHeading` bugs fixed cleanly in `v5_optB_w45`: bounding baseline capture to the first `60 s` so late drift never baked in, unlocking non-HIP trackers from `calEdgeInfo`, switching vetoes to unshrunk `oriObs`, accepting standing knee raises (`oneLegStance` at full height) without failing chair sitting, and trimming post-sit recovery down to `~8.5 s` (final stand-up error dropped from `15.2` to `2.2 deg`).
   - Session `043013` pinned the `HIP` preview box to the stronger thigh edges (`E2/E3`) and gave us the full answer to **why knees overshoot while sitting**: physical thigh cushion + flesh tilt (`~8-12 deg`, `+5..+8 cm`) plus stock SlimeVR's `LegTweaks.isStanding()` treating normal chair hip height (`> 35%` of standing height) as still standing (`83%` active during chair sitting), pushing foot deltas into knees (`0.8` lateral weight) while `extendedKneeModel` mixes `85%` shin yaw/roll onto the knee tracker bone only and slumped HMD-down spine FK tilts the pelvis forward.
4. **Verify-instead-of-wipe across mounting resets (`0cf415590`):** Resetting mounting used to snap every strap box back to rough nominal midpoints and wipe `20+` minutes of torso learning. Now `OnlineStrapSelfID` keeps previously trusted edges `GREEN` and verifies each one individually over `3 s` of weighted excitation (`relRms` + Gram `du`), dropping and re-learning *only* a strap you physically moved.
5. **The 62-minute neck-pivot & pause-HOLD polish (`072652` -> `2dcd20faa`, `v6_clean_final`):**
   - Looking around during walking made the naive HMD position look like artificial chest wobble. Moving SVF4 HMD tracking down to the **cervical neck pivot** (`headShift` + `neckLength`), ignoring fast head turns (`> 180 deg/s`), fixing `CHEST->HMD` baseline yaw to `0`, and prioritizing SVF4 on `HIP/CHEST` cut chest heading noise `3.6x` (`8.0 -> 2.2 deg` std).
   - Previously, entering `PAUSED_POSTURE` during a 40-second VR crouch bled already-learned yaw fixes back toward `0 deg`. Switching `PAUSED_POSTURE` to **HOLD** froze applied yaw cleanly across crouches and sits, while waiting `75 s` (instead of `30 s`) before cropping the 5 Hz neural buffer prevented a `-23.3 deg` post-crouch neural spike, cutting 62-minute end error more than in half (`12.3 -> 5.2 deg`).

At `2dcd20faa`, the live wear-test polish passed `536/536` JUnit tests (`17.7 us/tick`, `0` skips) and set the stage for Round #2 external review and the permanent `etalon/` regression suite.

---

## 11. Round #2 External Audit, 6.24-Hr Etalon Suite & Final `7760ee693` Candidate

Before calling `alpha/v1` ready for real multi-user testing, we sent the full architecture and code to an independent Round #2 audit, hardened every reduced-layout and concurrency seam, and froze a continuous `6.24-hour` labeled benchmark:

1. **Closing all Round #2 audit findings (`381542b8a` -> `f322ccf0d`):**
   - *Guarding recentering and clocks:* Restricted `HmdRecenterGuard` to run only when custom IK is enabled, checked active body-IMU freshness and `-q` quaternion flips, blocked omitted-velocity false triggers in `ProtobufBridge`, moved `AutoHeading` veto/post-sit clocks onto a monotonic time base unaffected by recenter buffer flushes, required fresh body packets *before* slewing, published an atomic `@Volatile` control target, and switched post-sit boost to per-tracker gates.
   - *True `6`- and `7`-tracker persistence & consensus:* Fixed `OnlineStrapSelfID` and `IkHeadingConfigManager` so 5/6/7/8-edge active layouts save and warm-start cleanly across restarts, and excluded empty arms and mirrored virtual waists from double-voting in heading consensus.
   - *Post-GREEN strap slip monitor & spine polish:* Switched mounting-reset verification to unweighted `minEig >= 12` with per-edge trust clearing, added a 2-bout post-GREEN slip detector (isolating a mid-session `15 cm` shin move cleanly to `0.98 cm` with `0` false triggers across `072652` and `025130` pokes), preserved dedicated `UPPER_CHEST` orientations in `AnalyticalSmoothSpine`, scaled the floor damper to standing height, made `:server:core` strictly Android API 26 safe (`readBytes()`), and moved YAML config saves off the pose loop (`IkConfigPersist`).
2. **Freezing the `6.24-hr` `etalon/` suite (`baseline_f322ccf0.json`) & finishing `P1-P3` (`7760ee693`):**
   - We built `etalon/` across all `12` `sessions_highrate/` captures (`3,486,487` frames, `2,160` continuous timeline segments, `176` curated gate events, `460` extended events) replayed end-to-end at native frame cadence (`stride=1`) in both `9T` and `6T` (`24` runs).
   - At `f322ccf0d`, `0` NaNs, `0` foot flips, `0` false slips, and `0` `SUDDEN_TARGET_JUMP` occurred, while the continuous trace exposed three clear fixes integrated cleanly in `7760ee693`:
     - **`P1` (Fast `2 s` posture-entry HOLD):** Sitting/kneeling/lying now enters `PAUSED_POSTURE` HOLD in `~1.1-2.1 s` (down from `12-21 s`), eliminating `43` latency failures.
     - **`P2` (`[3.2, 4.0)` `oriZeroFirm` clamp + pre-reset/quiet gates):** Closed an unclamped `+86.8 deg` outlier path and pre-reset quiet-stand drift (`095645` `0` FAILs).
     - **`P3` (`62 ms` bit-freeze + micro-drift stall guard):** Raw binary inspection of `072652` caught a `62.4 ms` Quest Link stall; adding `BIT_FREEZE_STALL_S = 0.05` and a `0.15-0.30 s` rolling IMU anchor dropped `FALSE_RECENTER` from `2` to **`0`**.
     - **`P4` (`SOLO_LOCK_MIN_EIG = 65.0`) was tested and cleanly dropped:** It reduced pre-lock strap notices (`26 -> 15`) but degraded joint-closure drop by `-1.09%` on `102938` (`> 0.5%` gate), keeping our accuracy rule intact.

At `7760ee693`, `alpha/v1` passed `spotlessCheck`, **`546/546` JUnit tests**, `-Xmx128M` live `/api/ik/status`, and scored **`314 PASS / 23 WARN / 15 FAIL`** across the `6.24-hr` `etalon/` suite (`072652 9T`: `0` FAILs, `0` NaNs/slips/false recenters).

---

## 12. Closing the Tree-Only Blind Spot: Factor Graph, `E8` Chord & Dual-Band CoM (`9fd1c1ca9`)

Even after `7760ee693`, `072652` in `6`-tracker mode still tripped three calm head-turn warnings/failures (`E167/E172/E175`), and our fusion stage still propagated pairwise `PathProp` trees before blending heuristics afterward. We tested three clean physics tracks offline and kept only what survived hard corpus truth:

1. **Two Confirmed NO-GOs (Rejected Before Integration):**
   - *Track C (Gated gyroscopic knee-hinge axis `w_thigh x w_shin`):* On all 9 corpus squats, shins stayed near-vertical (`rShY >= 0.90`, `n=0` usable frames). On standing knee raises, oblique human shin swing and soft-tissue twist gave `6.93 deg` MAE (`20.15 deg` max sham bias) compared to `3.97 deg` MAE (`7.86 deg` max) from existing `SVF4` on the exact same raises -> **`NO-GO`**.
   - *Track B sub-cues (`< 1 Hz` `HMD <-> HIP` and `HMD <-> THIGHS` CoM acceleration):* Thighs produced `+/-30..85 deg` stride bias, `HIP` hit `-175 deg` inverted-pendulum balance sway and `+3.4..+8.2 deg` straight-walk bias, and body-local EMA bled curved-walk centripetal acceleration -> **`NO-GO`**.
2. **Track A+B Combined & Tuned (`9fd1c1ca9`):**
   - **Unified 9x9 circular `S^1` factor graph (`AutoHeadingRecovery.kt` + zero-alloc `IkMath.kt` SPD Cholesky):** Replaced pairwise `PathProp` + heuristic fusion with joint `S^1` Cauchy-IRLS Gauss-Newton across `HMD -> CHEST(2)`, `E0..E8`, normalized `TinyOri` priors, and the C1 safety envelope (`0.000 deg` `PAUSED_POSTURE` HOLD and `8/8` sideways looks).
   - **Simultaneous `E8` (`HIP <-> CHEST`) loop chord in `9T`/`7T`:** `OnlineStrapSelfID` + `AutoHeadingRecovery` now solve `E8` concurrently alongside `E0..E7` without breaking `8`-edge `nGreenEdges()` / `8`-key YAML backward compatibility, capping post-lock CPU with `AUX_E8_POST_LOCK_GRACE_S = 5.0` (`StrapLockedSVF = 0.885 us/tick`).
   - **Dual-band `[0.25, 0.90] Hz` `HMD p_neck <-> CHEST + K_com * uChHat` CoM anchor:** Uses causal `LP4 + HP2` without body-local EMA (avoiding curved-walk centripetal bleed), a `2.0 s` warmup, and strict coherence/agreement gating (`r >= 0.92`, `|dChCom - dCh| <= 10 deg`, `COM_CH_INFO_WEIGHT = 2.0`).

At `9fd1c1ca9` (`+1,339/-155` across `5` files), `alpha/v1` passes `spotlessCheck`, **`549/549` JUnit tests** (`0` skips), `17.614 us/tick` 50k soak (`+0.01 MB`, `0.000000 mm` `maxBoneErr`), `-Xmx128M` live `/api/ik/status` `200 OK`, and improves the `6.24-hr` `etalon/` suite (`baseline_9fd1c1ca.json`) to **`320 PASS / 20 WARN / 12 FAIL`** (`0` regressions vs `7760ee693`, `12` improvements, `072652` **`6T` and `9T` both `0 FAIL`**, `072652 6T E174` cut `74.4%` to `3.04 deg`, `031027 [6T]` `3.19 -> 2.78 deg`, `230708 [9T] E094` `5.26 -> 4.69 deg`, `0.000289 mm` max bone stretch).

---

## 13. Zero-Prerequisite Proportions v2, Floor Immunity & Guarded 3-DOF Arms (`ab444368d`)

One onboarding catch remained for first-time setup: Proportions `v1` still trusted whatever Mounting Reset and Guardian floor level happened to be active before pressing Start, pinning lower legs to `hmdHeight - torso - thigh` and omitting arm lengths. If a new user forgot to reset mounting first or stood on a drifted `+65 cm` SteamVR/Guardian floor, bone lengths warped with it.

In `ab444368d`, **Proportions v2 + Joint Mounting + Guarded Arms** eliminates those prerequisites in one `25 Hz` recording pass:
- **Zero-prerequisite internal mounting pass (`ContinuousMountingCalibrator`):** Capturing raw IMU orientations and accels alongside HMD and SteamVR controllers (`HighRateRecorder.resolveControllerTracker` / `resolveFallbackController`) lets `solveBatchWithSmartStand` pick the quietest upright 1.0 s window, apply exact HMD world heading (`IkMath.hmdYawRad`) and per-bout tilt fallback, align every captured frame internally, and synthesize 6T waist orientation without requiring a prior Mounting Reset.
- **Floor-Y immunity & pose-diversity IRLS (`PhysicsProportionsCalibrator`):** Replaces the `hmdHeight - torso - thigh` pin with 2-pass `detectCleanPlantedBouts`, 21-D quantized UP-vector pose-diversity weighting (`computePoseDiversityWeights`), and `solveLowerBodyIrlsV2` (shin-excited ankle compensation, `bendsOnly` leg preservation, and Jacobian SVD rejection). Guardian floor offsets (`> 10 cm` mismatch) are flagged separately (`floorMismatchDetected`, `estimatedFloorOffsetCm`) without distorting any bone, and the UI surfaces both **Eye Height** and **Est. Full Height**.
- **Guarded 3-DOF elbow-sphere arms & joint apply:** `solveArmsGuarded` compares SlimeVR `+Z` vs `-Z` wrist offsets from bent-arm controller sweeps while rejecting stationary/desk motions, straight-arm collinear circles (`svJ[1] < 12.0 || cond > 12.0`), and teleports, and the Home modal offers default-ON `"Also apply Mounting Reset (N/M solved)"` via `IkHeadingManager.handleProportionsAction(action, applyMounting)`.

At `ab444368d` (`+3,880/-1,348` across `12` files), Proportions v2 brought zero-prereq mounting and floor immunity into `alpha/v1` at `25 Hz`.

---

## 14. Stopping Signal Waste: Full `160-200 Hz` Zero-Phase Forward-Backward Physics (`abedbed48`)

A full-stack signal-utilization audit asked a blunt question: where else were we throwing away `160-200 Hz` packets, linear/angular acceleration, curved spine kinematics, or non-causal zero-phase `filtfilt`?

While the live causal real-time loop (`OnlineStrapSelfID`, `AutoHeadingRecovery`, `HmdRecenterGuard`, `AnalyticalSmoothSpine`) already consumed full packet cadence with phase-matched `3.0 Hz` SVF4, **both batch calibrators were still throwing those signals away**:
- `PhysicsProportionsCalibrator` was capped at `25 Hz` (dropping `~85%` of packets), stored `aRaw9x3` without ever using linear or angular acceleration, ran straight-stick spine FK with an `81.4 deg` hip-tilt cutoff, used `200 ms` backward-diff foot velocities, and let `1/count` diversity weights boost singleton outliers `6x`.
- `ContinuousMountingCalibrator` capped capture at `50 Hz` (`25 Hz` via Proportions), gated Mermaid walk polish on raw sample counts, and ran one-way causal `SVF4` (`2 s` discard + `~212 ms` lag skew against unfiltered HMD/rotations).
- Meanwhile `IkHeadingManager` still allocated a `FastList` every tick via `server?.allTrackers`, hardcoded `fsHz = 200.0`, left `mounting.lastResult` stale after Proportions `"apply"`, and lacked mutual exclusion between Mounting and Proportions sessions.

Across all `14` real `.slimebin` captures, we prototyped the fixes in Python and ported only what proved out cleanly into pure Android API 26 Kotlin (`abedbed48`, `7` files `+4,793/-1,423`):
- **True rate-invariant zero-phase physics (`IkMath.zpFiltFiltExact`, `zpFiltFiltQuat`, `zpSvf4AndAccel`):** Native `160-200 Hz` zero-GC primitive SoA capture (`36,000` frames max, freed immediately on cancel/stop) paired with an exact continuous-time ZOH trapezoidal `(y, v)` filter (reflection-padded, gap resets at `> 0.15 s`). Phase lag drops to `0.000 ms` across `25-200 Hz`, cutting peak dynamic orientation error by `-96%` and beating causal `SVF4` on `6/6` accel benchmarks, while `zpSVF4` powers both `Mermaid` polish (`-93.2%` `Bow25` thigh MAE) and guarded non-squat pure walk chaining (`105837` walk `8/9` vs weak `095645` rejected at `3/9`).
- **Two honest findings kept the physics real:** First, direct `zpSVF4` joint-distance constraints inside Proportions (`a_p + K_p u_p = a_c + K_c u_c`) were **deliberately rejected**: slow squats lack accel excitation, high-energy ski/walk underestimates thigh length (`35-39` vs `41.8 cm`) from soft-tissue thigh-strap compliance, and no ankle tracker observes `d_sh_bot` (only the surgical `r_svf > 3.5 m/s^2` belly-pinch hip-thigh slip guard was kept, with `0/13` false triggers). Second, bare `Sig28` spine FK without `FloorDamper` overshot deep floor-touch captures (`074153 -> 168.1 cm`, `072652 -> 192.1 cm`); pairing `AnalyticalSmoothSpine` with zero-phase `1.0 Hz` `FloorDamper` (`0.20` gain) and lowering `hipOk` to `-0.25` aligned Proportions with live SlimeVR spine behavior (`034031 = 163.50`, `074153 = 156.94 / 157.11 cm`, `10`-capture squat `SD = 2.31 cm` / `COV = 1.45%`, `6/6` negative guards rejected).
- **Equal-weight Rep1 pose dedup, SmartStand v3.1 & guarded 3-DOF arms:** Replacing `1/count` singleton boosts with equal-weight Rep1 voxel dedup (`w <= 1.0`, `sumW`-normalized Jacobian SVs), Huber->Cauchy IRLS, connected-hand SmartStand v3.1, and `HAND_Y`/`HAND_Z` pre-ZP despiked arms rescued `074153 0..211` and `072652` arms cleanly while resisting `10% +3m` teleports.

At `abedbed48`, `alpha/v1` passes `spotlessCheck`, **`561/561` JUnit tests** (`0` skips, `17.513 us/tick` 50k soak, `+0.01 MB` heap, `0.000000 mm` stretch), `-Xmx128M` headless live `/api/ik/status` `HTTP 200 OK` (`abedbed4`, real `vrconfig.yml` untouched), Etalon `--quick` (`75P / 8W / 3F`, `0` regressions vs `baseline_9fd1c1ca.json`) + `034031` (`22/22 PASS`), and full 12-capture `320P / 20W / 12F` (`0` regressions) on the identical diff; `dist\slimevr.jar` (`28,266,227` B) is staged cleanly with ports `21110`/`21111` free for live VR verification and the multi-user `blind_heldout` pilot (see [HANDOFF.md](HANDOFF.md)).

---

## 15. Forensic X-Ray, Visual Proof & Drawing the Live vs. Offline Line (`2026-11-26`)

With the live zero-lag server locked at `abedbed48`, we stopped guessing what happened inside long VR sessions and built a non-causal forward-backward forensic analyzer ([tools/forensic_reconstruct.py](tools/forensic_reconstruct.py)). Instead of reacting one tick at a time, it looks both forward and backward across `160-200 Hz` packets via `zpSVF4` (`0.000 ms` lag), solves two-pass drift-aligned strap offsets (`u_fwd` vs `u_bwd`), fuses a `9x9` circular factor graph across time without hallucinating in dead zones (`98-100% UNOBSERVABLE` during long sits and kneels, `0` false slips on clean walks), and pinpoints single-sensor pokes at `6-14x` SNR.

Running that X-ray across all `14` captures exposed the exact mechanics behind earlier mysteries: during chair sit-downs, `WAIST` pitches forward `24-38 deg` before `HIP` snaps onto the cushion (`+23..+32 deg` seated deformation); raising one high arm elastically rolls the chest harness `3.4-6.2 deg` (`10.7 deg` peak); bare-floor lying can leave permanent strap shifts (`HIP -7.3`, `L_SH -4.5 deg` in `072652`) while others spring back; and uncalibrated `CH->UA` edges carry a `-16..-21 / +13..+22 deg` anatomical scapula bias unless actively calibrated. On real long sits and pokes, non-causal smoothing sharpened drift reconstruction down to `1.18-2.65 deg` (`031027`, `025130`, `230708 7T`, `032604 7T`) and `0.26-1.13 deg` on controlled synthetic injections. To make that physics visible, our symmetric 9-IMU `SO(3)` + `zpSVF4` reconstructor prototype auto-detected disturbed trackers without hardcoded rules (`CHEST` on `025130` poke & `072652` arm-lift, `L_TH` on thigh poke, `NONE` on `105837` clean walk `<= 0.36 deg`) and rendered the `680x1280` split portrait GIF ([offline_pose_reconstruction_strap_wobble.gif](results/offline_pose_reconstruction_strap_wobble.gif)) with real `OnlineStrapSelfID` strap boxes, zero-stretch bent controller forearms, and `0.000000 mm` max bone stretch.

Finally, auditing `1.74M` real frames across all `14` captures drew a crisp architectural line between **live zero-lag SlimeVR** and **offline MoCap reconstruction**:
- **Stock SlimeVR `PREDICTION` / `SMOOTHING` stays `NO-GO`:** Its single-tracker 6-packet FIFO and `77-87 ms` SLERP (paired with unfiltered acceleration in `Tracker.kt`) lags `-24..-36 ms` at `162 Hz`, overshoots `+5.7..+7.2 deg` at `70 Hz`, and adds `1.3x` quiet jitter. Keep **`Filtering = OFF`**.
- **VRChat PhysBone / Ragdoll `Swing-Twist` cones (`66/51/87/130/165 deg`) are `GO` offline, `NO-GO` live for couch squish:** Even `90-95 deg` forward bows keep lumbar flexion `<= 56.3 deg`, while real lounging sits inside `<= 52.1 deg` (`H->W`) and `<= 40.7 deg` (`W->C`). Tight `45/35/60` live cones fight `15.3%` (`~28 min`) of lounging and twist limits false-trigger `15.9%` under yaw drift, whereas offline reconstruction (after removing `iso_torso` deep-bend false triggers and raising `v_ch_hmd = 115 deg`) clamps severe `60-90 deg` squishes cleanly (`<= 1.46 deg` leak).
- **Fast dancing vs `6-12 Hz` loose-strap wobble is `GO` offline (`[5, 14] Hz` `zp_svf4`), `NO-GO` at `<= 5 ms` zero-lag live:** Offline bandpass `r_acc_bp` separates clean steps (`1.3-2.4x`) from `8 Hz` wobble (`4.7-10.0x`) and pokes (`27.8-80.7x`), whereas causal live `[5, 14] Hz` creates `81.8 ms` group-delay skew that leaks jumps (`3.8x`) above side-steps (`2.6x`) - making any live wobble damper strictly an optional `~20-45+ ms` v2 post-filter while `alpha/v1` stays `0.00 ms` phase-locked.

---

## 16. Analytic 3D Cosserat Spine (`M2c`, `3c7003d01`)

After locking `abedbed48`, watching the curved spine during diagonal side-leans and curled crouches showed why 1D `Sig28` left room on the table: the human back twists, bows forward in an S-curve (`HIP->WAIST` pitching differently from `WAIST->CHEST`), and leans sideways in an elastic C-curve (`C-lean`) all at once.

In `3c7003d01` (`AnalyticalSmoothSpine.kt`), we backed up the original 1D `Sig28` spine in `backups/analytical_smooth_spine_1d_sig28/` (keeping its `Sig28` companion untouched for `PhysicsProportionsCalibrator.kt`) and upgraded both live Kotlin and `tools/forensic_reconstruct.py` to an analytic 3D constant-arc-length Cosserat spline (`M2c`):
- **`S-bow` PCHIP + `C-lean` compliance Hermite + `6T` waist knot:** Distributes sagittal bows smoothly while letting coronal/axial side-leans share elastic compliance across vertebrae, keeping pure `setRotationRaw` Rodrigues quaternions at **`0.000000 mm` stretch** across `3.57M` real frames.
- **Shin-aware `gNotLying` + tucked-crouch damper:** Distinguishes curled floor lying (`0.0000 cm` false shift) and sitting (`0.0001-0.0005 cm`) from crouched bends, cutting deep bends **`-21%`** (`1.89 -> 1.49 cm`), crouches **`-24%`** (`1.88 -> 1.43 cm`), and 3D side leans **`-38%`** (`1.56 -> 0.97 cm`) with `0.00001 deg` Kotlin-vs-Python parity.

---

## 17. Four Live Wear Fixes (`492ece410`), Permanent 18-Bone Reference & `17`-Capture `etalon/`

The next pair of real wear captures (`231106` and `234658`) uncovered four textbook bugs you only see when wearing drifted straps over half an hour:
1. **The `extendedKnee` ordering bug (`HumanSkeleton.kt`):** `applyAutoHeadingDownstream()` ran *before* `extendedKnee` (`kneeTrackerAnkleAveraging = 0.85`), causing SteamVR `LEFT_KNEE` to spin `-18.6 -> -31.4 deg` right under `85%`-shin blend. Recomputing `extendedKnee`, `extendedPelvis`, and `extendedSpine` right *after* `applyAutoHeadingDownstream()` (`recomputeExtendedModelsPostAutoHeading`) fixed knee rotation permanently.
2. **Unaligned strap slip checks (`OnlineStrapSelfID.kt`):** Under `+/-35..45 deg` yaw drift in `234658`, comparing raw acceleration prediction vectors `u_fwd` directly against `u_nom` triggered a false `relRms = 0.804` slip on `WAIST->CHEST` at `t = 108 s`, wiping a real `+7.24 cm` waist shift (`-42.5 deg` overshoot). Solving bout-local 2D horizontal yaw alignment first dropped false slips to `0` (`234658` `8/8 GREEN`) while preserving real `15 cm` slip re-learning (`0.76 cm`).
3. **Sideways monitor gaze killing `SVF4` (`AutoHeadingRecovery.kt`):** Looking `-30..-69 deg` sideways toward a PC monitor poisoned `TinyOri` priors enough to fire the `90 s` veto against valid `SVF4` corrections. Shielding the `90 s` `TinyOri`-vs-`SVF4` veto whenever sustained sideways gaze (`|HMD - CHEST| > 25 deg`) is present rescued `SVF4` without re-opening single-cycle opposition (`032604 [9T] E122` PASS `15/1/0`).
4. **Calib #1 twisted-squat skip (`ContinuousMountingCalibrator.kt`):** Adding a clean per-bout planar thigh fallback lifted `231106` Calib #1 from `7/9 -> 9/9` (`eye = 161.18 cm`) while keeping `7/7` negative calibration guards strictly rejected.

At the same time, we promoted the full offline 18-bone Reference API ([tools/offline_pose_reconstructor.py](tools/offline_pose_reconstructor.py)), whole-skeleton 6-metric Radar-SNR + Top-K leaky-CUSUM comparator ([tools/compare_live_vs_reference.py](tools/compare_live_vs_reference.py)), `--dump-live-pose` in `EtalonReplayRunner.java`, and [CODE_MAP.md](CODE_MAP.md), and expanded `etalon/` with `231106`, `234658`, `003453`, and `031059` (`17` captures, `7.02 hr`, `3,944,742` frames, `0` drops, `309` curated events).

---

## 18. Causal (`0 ms`) Pose Disagreement Guard (`63a7b6468`) & What Stays Out

To catch in-session chest hand-pokes, thigh wiggles, and impossible couch squishes *live* at `0 ms` latency without repeating the latency and overshoot bugs we had proven against `PREDICTION`/`SMOOTHING`, we first tested every tempting shortcut and locked four explicit NO-GOs:
- **Standalone `2-5 s` free-run IMU XYZ integration (`54.2 cm` med / `220.2 cm` p90 drift; `131.7 / 308.6 cm` at `5 s` walk):** Dynamic VQF `tauAcc ~ 4.2 s` tilts virtual up toward linear acceleration (`0.72-0.93 deg`), creating quadratic `O(t^2)` drift.
- **Online rest-accel bias learning:** Stationary thermal bias after VQF absorption is only `0.01-0.17 mg` (`<= 2.1 cm` over `5 s` vs `140-190 cm` VQF tilt leak).
- **End-to-end neural pose regressors (`TransPose`/`DynaIP`/`HMD-Poser`/`BoDiffusion`) & arm-unaware arm-lift chest rejection (`072652`/`034031`):** Neural regressors break on missing joints/low accel without single-tracker fault isolation, and unilateral arm raises fall cleanly inside normal side-lean envelopes (`th_thor <= 16.0 deg`, `r_acc <= 0.54 m/s^2`).

What worked cleanly at `0 ms` lag was `LivePoseDisagreementGuard.kt` (`63a7b6468`, default ON via `poseDisagreementGuardEnabled` and rebuilt in `gui/out/`): decoupling dynamic tilt with a causal `B2` 2-pole Butterworth VQF observer (`tau = 4.2 s`), building a `V2` clean-parent velocity DAG (`0.000000 m/s` self-feedback, `-31%` leg error vs `v_HMD`), evaluating non-uniform `0.75 s` `D2_B2` displacement + `3.0 Hz` `SVF4` L1 accel residuals + twist-free `e_geom` + `66/51/87/130/165 deg` ROM cones + bounded shock hold (`s_mem_cap = 12.0`, `tau_mem_c = 4.0 s`), and applying `0.000000 mm` `SO(3)` fallbacks strictly downstream. On whole-skeleton `compare_live_vs_reference.py`, `231106` total anomalies dropped `137 -> 87` (`Burst1 -52%`, `Burst2 -68%`, `Clean3 0/6673` triggers), Top-1..11 chest pokes and thigh wiggles disappeared on `025130`, `105837` clean walk improved `81 -> 68`, and `031027` drifted sit held `0/3110` false triggers.

---

## 19. Upright HOLD-Not-Zero & High-Conf `SVF4` Trust (`d43de082e`)

Running `compare_live_vs_reference.py` across the full `7.02-hr` corpus exposed one subtle flaw still inside `AutoHeadingRecovery.kt`: even though crouching/sitting held `appliedYawDeg`, **standing quietly upright**, getting vetoed, or seeing weak `TinyOri` still bled previously recovered yaw fixes straight back toward **`0.0`**, creating `36.9 / 28.1 deg` `CHEST->WAIST` drops on `031027` and `30.1 deg` `L_TH->L_SH` drops on `072652`. At the same time, strong `SVF4` evidence (`svfStrongConf >= 0.50`, `nodeTestInfo >= 1500`) could still get stalemated by weak near-zero `TinyOri`, and the `softRampDeg` high ramp waited too long before trusting larger true drifts.

Commit `d43de082e` fixed all four cleanly: upright `quietStanding`, vetoed, opposition, and uncorroborated branches now **HOLD `appliedYawDeg`**, high-confidence `SVF4` breaks weak `TinyOri` deadlocks, `softRampDeg` ramps cleanly across `13.5..20.5 deg` (reaching `1:1` above `20.5 deg`), and uncorroborated active-walk arms release smoothly (`armWalkReleaseZero`).

Across `d43de082e` (`dist\slimevr.jar`, `SlimeVR Server d43de082`), all gates pass green: `spotlessCheck` PASS, **`580/580` JUnit PASS** (`573` core + `7` desktop, `0` fail/skip), `25.995 us/tick` 50k soak (`+0.01 MB` heap, `0.000000 mm` stretch), **`322 PASS / 18 WARN / 12 FAIL`** on the `12`-capture `6.24-hr` Etalon (`0` regressions, `+2` PASS, `12` improvements vs `baseline_9fd1c1ca.json`), **`223 PASS / 13 WARN / 30 FAIL`** on the `5` newly curated captures, and dramatic comparator cuts on `031027`, `072652`, `003453`, and `031059` (`t=981 s` & `E308`). Next up: a live VR wear test on `d43de082e`, the multi-user `blind_heldout` pilot, and seamless consumer onboarding polish (`Filtering != OFF` check, unified 5 s "Start Session" cue, first-run Proportions nudge, `< 6` tracker fallback; see [HANDOFF.md](HANDOFF.md)).
