# SHARK Human Physics Guide (`alpha/v2`)

This guide explains how **SHARK** (State-space Heading, Alignment & Rigid Kinematics, shipped in `SlimeVR-Server alpha/v2 @ ebd6b198b`) keeps full-body VR trackers aligned for an hour or more without magnetometers, optical body cameras, or bone-stretching hacks. It is written for a human systems engineer: physical cause and effect first, zero walls of Kotlin syntax, grounded in real human mechanics and measured VR captures.

For exact module APIs, memory layouts, lock orders, and equations, jump from any section below into the corresponding chapter in [design/](README.md#engineering-design-chapters-design) or open the [interactive 11-module explorer](explorer/index.html).

---

## Why This Problem Exists (And Three Laws We Never Break)

Even when you calibrate consumer 6-axis IMUs (`ICM-45686`, `BNO085`, `BMI270`) right down to their datasheet noise floors, two stubborn realities break indoor VR full-body tracking:

1. **Indoor magnetometers are unusable as compasses.** Desk steel, rebar, chair bases, and floor wiring distort indoor magnetic fields by `15-60+ deg` right at knee and hip height - worse than pure multi-sensor kinematics without a magnetometer.
2. **Gyro yaw drift in real wear is motion-induced and sign-reversing.** Gravity locks pitch and roll cleanly, but nothing in a single 6-axis IMU observes absolute rotation around gravity (yaw). Worse, real wear drift does not behave like a neat constant `deg/hr` clock: VQF tilt leakage, turn-rate scale residuals, and soft-tissue shock flip drift direction as you turn and move.

SHARK recovers heading and posture from **multi-body rigid kinematics** - using the fact that your body's trackers ride on connected bones anchored to a 6-DoF VR headset (and optionally 6-DoF VR hand controllers). Every subsystem obeys three inviolable engineering laws:

- **Law 1 - Zero bone stretch (`0.000000 mm`), forever.** Every heading, mounting, and spine correction acts strictly through pure 3D `SO(3)` rotations. Earlier vertical-offset experiments stretched spine bones `8-10 cm` and felt like having a spring bolted into your torso.
- **Law 2 - One-way downstream firewall.** All online estimators consume strictly raw, unfiltered sensor rotations and accelerations. Corrections apply only downstream to skeleton bones so no estimator ever chases its own tail.
- **Law 3 - HOLD, never decay to zero.** Whenever physics goes silent (sitting still, lying down, glancing sideways, or an RF dropout), SHARK holds the last earned heading correction instead of bleeding back toward `0 deg` and snapping your legs crooked mid-conversation.

---

## Part 1 - From Ideal Rigid Skeleton to Real-World Mess

The cleanest way to understand SHARK is to start with an impossibly clean textbook skeleton and add one real-world complication at a time.

### Layer 0: Ideal Rigid Trackers Welded to Bone Centers

Imagine nine flawless IMUs welded dead-center inside your pelvis, waist, chest, thighs, shins, and upper arms, with known mounting angles, zero skin wobble, and zero packet drops.

**The Orientation Wall (`~3-4 deg` relative / `~5-7 deg` room):**
Your first instinct might be to look at bone angles alone: *"If the thighs and shins swing in crooked planes, just rotate yaw until the skeleton looks neat."* We tested rolling medians, functional knee hinges, and orientation-only neural networks trained on motion capture. Every orientation-only method hit a hard `~3-4 deg` relative (`~5-7 deg` room) observability wall. Natural stance asymmetry, standing duck-footed (up to `-29 deg` observed live), and intentional torso twists look mathematically identical to small yaw drift when you only observe angles.

**The Shared-Joint Linear Acceleration Breakthrough:**
Linear acceleration breaks that wall completely. Take the left knee: you can compute the knee's 3D acceleration in room coordinates from the **thigh** tracker (shifting from thigh center down to the knee), and compute the exact same knee's acceleration independently from the **shin** tracker (shifting from shin center up to the knee). Because both sensors ride on the exact same physical joint, their horizontal acceleration vectors **must agree** unless one tracker's yaw around gravity has drifted away from the other. Standing pigeon-toed cannot fake a disagreement in linear acceleration.

Real recorded proof on capture `023041` (`[886.0, 897.5] s`): left thigh and left shin had drifted `15.51 deg` apart in raw tracker coordinates. Aligning their shared horizontal knee acceleration directly estimated `+17.72 deg` relative yaw, raising horizontal vector correlation from `0.9011` to `0.9453` and dropping residual acceleration from `0.585` to `0.435 m/s^2`.

**One subtle coordinate catch:** Stock SlimeVR mounts tracker offsets on the right side of the rotation quaternion while reporting linear acceleration in an un-yaw-reset world frame. Applying a naive rotation delta produces anti-correlated accelerations; mapping every tracker's acceleration through the exact world heading fix puts all joint accelerations cleanly into the same room coordinate frame. *(Details: [design/01_frontend_and_guards.md](design/01_frontend_and_guards.md), [design/02_fast_observers_and_straps.md](design/02_fast_observers_and_straps.md).)*

---

### Layer 1: Trackers Sit on Soft Skin

Real trackers are not welded to bone centers; they sit on elastic straps over muscle, fat, and clothing. Two physical realities immediately appear:

1. **Soft-tissue wobble (`~4.5-6 Hz`) vs rigid limb acceleration (`< 3 Hz`):**
   Every heel strike or quick step sets the strap ringing at `4.5-6 Hz`. On `023041` (`[889.0, 897.0] s`), raw left-shin horizontal acceleration spikes to `11.297 m/s^2` peak (`2.250 m/s^2` RMS) with a `4.62 Hz` soft-tissue ring. Passing both linear acceleration and the rotation matrix through the same causal 4-pole `3.0 Hz` critically damped state-variable filter (`SVF4`) cuts those skin spikes to `4.800 m/s^2` peak (`1.009 m/s^2` RMS), isolating the rigid limb acceleration while keeping orientation and acceleration `0.00 ms` phase-locked.
   - *Why stock SlimeVR filtering breaks physics:* Stock `SMOOTHING` and `PREDICTION` delay or extrapolate orientation through a multi-packet FIFO while leaving acceleration unfiltered, creating `6-36 ms` of orientation-vs-acceleration desync. In `alpha/v2`, physics estimators read the tracker's unfiltered physics rotation directly so user display filtering can never break phase lock (though keeping `Filtering = OFF` is still recommended for zero visual lag).

2. **Unknown 3D strap lever arms (`OTPE`):**
   Because a tracker sits several centimeters off the bone centerline, rotating a limb adds centripetal and tangential lever-arm acceleration (`alpha x r + omega x (omega x r)`). If you ignore that offset, clean limb rotations look like joint-acceleration errors and bias yaw.
   - SHARK's online tracker position estimator (`OTPE`) solves each joint's pair of 3D strap vectors from the `3.0 Hz` filtered kinematics using a `6x6` linear system per edge (including the direct `HIP <-> CHEST` chord so `6T`, `7T`, and `9T` topologies all close the torso loop).
   - **Poke protection (`Cauchy-4`):** Hand-poking a chest strap creates huge acceleration with near-zero rigid motion. Continuous `Cauchy-4` residual weighting smoothly rejects impulsive pokes without hard centimeter cliffs.
   - **Gentle torso excitation & noise debiasing:** Upright hips and waists barely flex relative to each other, so torso edges use noise-debiased quiet baselines (BCLS) and a guarded pre-lock non-upright bootstrap during normal bends instead of starving for 15 minutes.
   - **Surviving room turns and Day-2 cold boots (`R_right`):** When you re-mount or turn in the room, learned strap vectors are transported algebraically in full FP64 using the complete right-side mounting rotation (`R_right`), while unmounted cold-boot slots are masked so Day-2 power-on random gyro yaw never wipes Day-1 saved straps.
   - **Post-lock slip checks:** Once an edge locks GREEN, straps freeze at their converged physical offset (continuous post-lock adaptation sat at the skin-wobble SNR floor and was rejected as `NO-GO`). If you physically slide a strap mid-session, a bout-local yaw-aligned slip detector distinguishes real `10-15 cm` shifts from ordinary `+-45 deg` heading drift and re-learns cleanly. *(Details: [design/02_fast_observers_and_straps.md](design/02_fast_observers_and_straps.md).)*

---

### Layer 2: Walking vs Standing vs Sitting vs Lying

Human posture changes what is physically observable from second to second.

**Walking locks legs - separating real stride from standing sway (`eFwd`):**
During normal walking, knee accelerations lock thigh and shin heading rapidly. During quiet standing, however, a user shifts weight side-to-side on planted feet; blind scalar shin energy misreads that lateral wobble as walking excitation and pulls shins crooked. Projecting knee acceleration onto each parent thigh's forward sagittal axis and gating on the forward-swing energy share (`eFwd`) separates true walking stride (`eFwd` high) from planted-foot lateral sway cleanly - unlike 2D circular isotropy, which starves straight-line walking.

**The cervical neck pivot (`p_neck`) beats head gaze:**
The headset is your only world-referenced body anchor, yet trusting head orientation drags your chest sideways every time you glance at a monitor. Even trusting raw headset *position* fails: turning your head swings the headset on an arc (`~10 cm` forward shift plus `~10 cm` neck length) while your ribcage sits still. On `023041` (`[254.0, 268.0] s`), a brisk `86.3 deg` head glance at `226.6 deg/s` generates `0.954 m/s^2` RMS (`4.494 m/s^2` peak) at the raw headset. Shifting the anchor down to the cervical neck pivot (`p_neck`) cuts that false acceleration to `0.717 m/s^2` RMS (`3.595 m/s^2` peak), keeps chest heading decoupled from head glances, and pairs the `3.0 Hz` SVF4 anchor with a head-roll-attenuated `[0.25, 0.90] Hz` low-frequency center-of-mass cue.

**Quiet sitting, lying, and the breathing collider:**
When you sit in a chair or lie on a bed, horizontal linear acceleration collapses to sensor noise (`0.02-0.07 m/s^2`). Joint acceleration goes blind, so any active heading solver must **HOLD** its applied yaw instead of decaying to zero. Yet IMUs still slowly drift while you sit still. Why not simply average the gyro whenever the tracker looks motionless?

Because of the **breathing collider**. On a quiet seated chest tracker (`031027`, `[1525.0, 1585.0] s`), `0.28 Hz` respiration drives `1.353 deg/s` of correlated pitch/yaw oscillation. A naive frame-by-frame stillness gate (`|omega| < 1.5 deg/s`) clips one half of the breathing cycle harder than the other, acting as a statistical collider that fabricates `3-6 deg/min` of fake yaw drift on a zero-drift sensor.

SHARK solves quiet sitting and lying in four coordinated steps:
1. **Integrate full `5 s` breath cycles (`blk5`):** Averaging over complete `5 s` windows cancels periodic respiration, cutting `031027` chest gyro ripple `7.3x` (`1.353 -> 0.185 deg/s`).
2. **Pair adjacent blocks into `10 s` updates:** In `alpha/v2`, whenever `5 s` breathing leakage still exceeds block noise, two adjacent same-pose `5 s` blocks pair into a single `10 s` leakage-inflated Huber update so opposite half-breath remainders cancel cleanly.
3. **Estimate a 3D chip-frame bias vector (`b_pcb`) with bounded `6 min` rollover (`B2`):** Storing drift in 3D chip coordinates (projected onto gravity) lets the estimator carry seamlessly across `Stand -> Sit -> Supine -> Side-Lie` orientation flips without resetting, while a `6 min` posture rollover and posterior variance floor prevent multi-hour leverage blowups.
4. **Spectral slow-turn veto (`2048`-pt STFT):** A frequency-domain DC-to-AC ratio veto blocks genuine slow chair swivels from masquerading as gyro drift, and arms enforce an accelerometer-independent angular motion cutoff so waving your hands in a chair never extrapolates bad bias. On `031027` (`[1080.0, 1680.0] s`), SHARK holds 10-minute seated chest error to `2.71 deg` MAE against Stock's `18.82 deg`.

**The unbreakable 3-DOF torso/spine observability wall:**
Unlike a 1-DOF knee hinge, `HIP -> WAIST -> CHEST` is a 3-DOF ball-and-socket chain with zero instantaneous rotational equality constraints. As confirmed both empirically and in the magnetometer-free biomechanics literature (Seel, Laidig, Nowka, Olsson, Lehmann), pure IMU kinematics cannot separate diagonal upper-body leans from static torso mounting twist without an external forward/translational cue, cannot observe yaw during dead-still sitting/lying, and cannot observe heading during pure vertical-axis spinning in place (`omega || g`). Respecting this physical wall - replacing legacy neural orientation guesses (`TinyOri`, retired in `alpha/v2`) with pure physics and zero-evidence `HOLD` - actually *improved* full-corpus tracking accuracy while cutting `2.5+ MiB` of neural weights. *(Details: [design/02_fast_observers_and_straps.md](design/02_fast_observers_and_straps.md), [design/03_seated_drift_and_online_mounting.md](design/03_seated_drift_and_online_mounting.md).)*

---

### Layer 3: Upper Arms & Elbows

Upper arms are the hardest body segment in consumer VR: there is no forearm IMU in a standard `9T` setup, the shoulder joint itself slides `3-8 cm` on the clavicle as you raise your arm, and proximal deltoid skin lags behind humeral rotation. Fortunately, most VR users hold 6-DoF VR controllers (or use optical hand tracking), giving SHARK two complementary geometric channels that hand off smoothly by posture:

1. **Channel 1 - Raised-arm forearm sphere:**
   When your upper arm is tilted away from vertical (`>= 22 deg`), rotating upper-arm yaw around gravity sweeps the elbow along a horizontal circle around the shoulder. Because the forearm has an essentially constant effective length `d_eff` from elbow to controller grip, the 3D hand position defines a sphere that intersects that elbow circle at **at most two mirror roots**.
   - *Why wrist twist does not break `d_eff`:* By the Pythagorean theorem, any radial offset between your wrist axis and the controller grip sits perpendicular to the forearm bone, so pronating or supinating your wrist changes elbow-to-controller distance by `< 0.7 mm` RMS (`50-200x` smaller than clavicle slide). No wrist-twist calibration is needed.
2. **Channel 2 - Bent-elbow hinge plane (meter space):**
   When your arm hangs vertically at your side, rotating upper-arm yaw barely moves the elbow at all, so Channel 1 loses leverage. As soon as your elbow bends (`> 45 deg`), the forearm swings in a plane pinned to the upper arm's hinge axis (adjusted for the elbow's linearly shrinking anatomical carrying angle). Formulating this residual in **meters** rather than angles eliminates the `1 / sin(bend)` angle explosion on shallow bends, while cross-channel calibration of the upper-arm strap twist runs strictly from high-confidence Channel 1 windows (`sigma <= 8.0 deg` hard physical floor) with pre-solve rollback if a cold solve is rejected or held.

**Straight-arm quadratic blindness & the protraction mirage:**
On capture `073346` (`[4.0, 26.0] s`), bent-elbow sweeps (`4..12 s`, up to `138.6 deg` bend) lock upper-arm geometry tightly (`d_eh = 40.93 cm`), whereas straight-arm spinning (`12..24 s`, down to `5.6 deg` bend) leaves shoulder, elbow, and hand nearly collinear - making yaw sensitivity collapse quadratically (`O(delta_theta^2)`). Worse, two subtle traps emerge in real wear:
- *Collinear bicep curls (`V_SCH25_SCL`):* On a flat single-axis curl, a tiny `1-2 cm` change in shoulder-to-hand distance can mimic a `10 deg` arm turn. A dimensionless Cauchy-weighted 2D `(yaw, d_eff)` Fisher Schur guard checks whether yaw is actually distinguishable from grip-distance error before accepting cold small turns.
- *The protraction mirage (`V2_MIRAGE`):* Even when every individual 8-second window is collinear, opposite-sign shoulder protraction shifts across consecutive windows can cancel in a global 2D check, creating a false mirage of strong observability. `alpha/v2` evaluates an exact 8-phase staggered `8 s` block-Schur ratio across bins, paired with a marginal-evidence acquisition guard (Guard B, originally proved on `085001`'s hanging-arm elbow drift) so collinear ripples hold cleanly while real arm turns still recover.

**Supine lying `resetYaw()` horizontal fade (`armUpY` Fix A):**
When you stand in an I-pose, your upper arms naturally rest with a calibrated humeral yaw offset (`-28.75 deg` left / `+23.27 deg` right on capture `100657`). If you triple-tap a yaw reset while lying flat on your back (`100657` at `26.103 s`, where horizontal upper arms have `armUpY = +0.1215` left and `+0.2144` right), applying that standing offset around world vertical `+Y` physically swings your elbows `23-29 deg` inward into your ribcage (`-23.74 deg`). Smoothly fading the standing offset by `smoothstep(0.50, 0.85, armUpY)` leaves standing resets bit-exact (`0.0000 deg` change) while landing supine resets cleanly at `+5.01 deg`. *(Details: [design/04_background_reference_and_arms.md](design/04_background_reference_and_arms.md), [design/05_actuator_spine_and_skeleton_output.md](design/05_actuator_spine_and_skeleton_output.md).)*

---

### Layer 4: 5-Minute Non-Causal Hindsight (`BgRef`)

A live `200 Hz` causal filter only sees the past. If you walk for 20 seconds, stand quietly chatting for 100 seconds, and then raise your arm or take two steps, the live filter can only guess from pre-stand evidence during the quiet stretch. A **non-causal smoother** looking back over a sliding 5-minute window sees motion on *both* sides of the quiet stretch, filters forward and backward with zero phase lag (`4.2 Hz` `zpSVF4`), and bridges across quiet periods smoothly.

**How `BackgroundReferenceEstimator` brings hindsight live:**
- **Zero-phase `50 Hz / 5-min / 15 s-stride` smoother:** A `12 Hz` anti-aliasing filter feeds a `50 Hz` ring (`15,000` frames = `300 s`). Every `15 s` minimum free-run stride (never catching up in bursts after OS stalls, and never shorter than `15 s`, which is ~`2x` the `7.5 s` arm HMM bin width so exiting priors do not race), the background worker solves body straps and heading in two passes (unaligned -> yaw-aligned with relative-to-parent slip detection), estimates chest/shoulder mount, and runs an exact `180`-cell (`2 deg`) circular `S^1` Forward-Backward HMM per arm (`7.5 s` bins) that keeps both elbow mirror roots alive until movement resolves them.
- **Concrete hindsight payoff:** On `023041` (`[270.0, 570.0] s`), `alpha/v2` holds `CHEST` (`~1 deg`) and `L_TH` (`~8 deg` vs Stock `15.4 deg`) steadily across a 100-second quiet span (`330..430 s`). When `BgRef` publishes its circular-HMM arm solve at `438.0 s`, `L_UA` collapses from `+21.3 deg` to **`0.70 deg`** post-publish MAE while Stock stays stuck at `21.10 deg`.
- **Exiting-prior transfer without double-counting:** Only observations leaving the far tail of the 5-minute window transfer into the next solve's prior - and arms maintain a dedicated pure-Channel-1 exiting prior separate from the combined Channel 1+2 prior so bent-elbow calibration never feeds back into itself.
- **Invisible flat-load execution & fixed `5.95 MiB` arena:** To prevent VR frame-pacing stutters, `CooperativePacer` slices the solve into `0.35 ms` work quanta separated by `12 ms` zero-catch-up parks on low-impact OS threads (Windows one-shot EcoQoS + idle priority pinned to E-cores or non-V-Cache CCD cores; Linux `SCHED_IDLE`). All buffers live inside a single lazy pre-allocated primitive arena of **`5.9526 MiB` (`<= 6.0 MiB`)** (`0 B` when disabled or `< 6T`, `0 B/tick` ingest, `0 B/slice` solve, largest single array `360 KiB < 512 KiB` so JVM G1GC stays humongous-free).
- **Decoupled trajectories & per-hand isolation:** In `alpha/v2`, the actuator maintains two strictly separated yaw arrays: `online[7]` (pure live fast-observer + seated-drift heading fed to causal downstream learners like online mounting so lagged background updates never create feedback loops) and `applied[9]` (the smoothly blended display heading applied to bones). Independent `armEpochLeft`/`armEpochRight` generations ensure that replacing a left controller or transient wireless chest dropout never wipes healthy body or right-arm heading. *(Details: [design/04_background_reference_and_arms.md](design/04_background_reference_and_arms.md), [design/05_actuator_spine_and_skeleton_output.md](design/05_actuator_spine_and_skeleton_output.md).)*

---

### Layer 5: Rigid 3D Smooth Spine & Real-World Chaos Guards

**Rigid 3D Smooth Spine (`AnalyticalSmoothSpine` `M2c`, `0.000000 mm` stretch):**
Stock SlimeVR drives the torso from the headset straight down through rigid segments. When you bend forward to touch your toes, your thoracic and lumbar spine naturally curve into a smooth S-bow (and a lateral C-lean on side bends). Straight sticks cannot bend into that arc, so stock FK lifts your pelvis and floats your feet `+7..+13 cm` off the floor.

After rejecting bone-stretching vertical offsets ("spring feel") and thresholded floor-contact switches (awkward pops on bent side-steps), SHARK converged on a zero-weight closed-form 3D constant-arc-length **Cosserat curved beam (`M2c`)** applied purely through `SO(3)` unit-quaternion rotations. On capture `074153` (`[74.0, 86.0] s`, a `70.5 deg` chest / `58.4 deg` waist / `45.6 deg` hip forward bow), `M2c` eliminates **`+7.27 cm`** of floating foot lift and **`+6.62 cm`** of hip lift vs Stock while keeping total spine length locked at `59.994 cm` (`0.0003 mm` max stretch). Saving and restoring unconstrained bone rotations around Pass-1 constraints guarantees exact single-pass constraint equivalence (zero double-clamping).

**Absorbing real-world hardware chaos without blaming users:**
Field tests with real friends (`user1`, `user2`, mixed `6T`/`8T`/`9T` `BNO085`/`ICM-45686` rigs, Quest 2/Pro, Steam Frame) revealed that half of real-world tracking failures come from transport, firmware, and optical glitches rather than body kinematics:

- **Firmware-flipped accelerometers (`Rz180`):** For pre-protocol-22 SlimeVR UDP firmware (which omitted per-sensor `IMU_ROTATION` on the wire), `TrackersUDPServer` (the server) applied one hardcoded `-90 deg` sensor offset to every tracker, flipping wired auxiliary extension IMUs (`sensorId = 1`) by an exact `180 deg` around chip Z. On `user1` `134508` (`[78.0, 88.0] s`), raw `HIP` acceleration anti-correlated with `CHEST` at `r = -0.920` in sensor X (`-0.528` world Z). SHARK's polarity monitor (`4-op R_z` live + `24/24` `O_24` batch handoff with `-O_24` improper-reflection quarantine and repeat-calibration survival) detects and unflips it automatically, restoring `r = +0.920` (`+0.667` world Z) without forcing a firmware flash.
- **Wireless streaming hitches vs real playspace recenters:** Holding the headset button to recenter your VR playspace rotates the headset instantly in room space; without shifting all body trackers by that exact yaw delta, your entire body faces the wrong direction. Yet wireless VR streaming (Quest Link / Virtual Desktop) produces identical-looking catch-up snaps! On `072652` (`E169`, `[2504.304, 2505.299] s`), a real `56.3 ms` Quest Link freeze held the headset bit-identically while the user turned, snapping `-15.15 deg` / `3.12 cm` on resume. `HmdRecenterGuard` checks pre-cut freeze, live body-IMU angular rate, optional non-frozen controllers, and a **`90 ms` rigid gravity-aligned `SE(2)` settlement filter** (rejecting snapbacks), scoring `0` false shifts on wireless hitches while seamlessly shifting body heading on genuine playspace recenters.
- **6-minute optical controller freezes:** Quest Pro controllers can freeze bit-identically for over 6 minutes (`004611`, `58,921` frames) while continuing to emit packets with fresh `< 7 ms` timestamps, ending in a `100 cm` snap-back. SHARK pairs rate-adaptive packet age (`50-1000 Hz` safe, with heartbeat/ping-pong no-spoof and independent `lastAccelTickNs` freshness for rotation-only packets) with a bit-identical coordinate freeze detector (`G1`) and `+-18`-frame transition padding (`G2`).
- **RF dropouts, tracking pauses, strap spins, and swapped trackers:** If your `HIP` tracker loses RF while sitting on a couch, stock FK freezes the pelvis; SHARK falls back to live `WAIST` cleanly until `HIP` returns. `pauseTracking` freezes every online estimator and caps calibration pause-clock age (`<= 60 s` wall / `<= 10 s` pause, fixing `134932`'s `+10.13 deg` post-pause baseline drift). Mid-session strap twists (like `001619`'s intentional `103.5 deg` right-thigh spin) are caught in `< 10 s` by `SessionShiftDetector` on yaw-drift-invariant local walking hinge cues, while `LiveSwapMonitor` catches true multi-tracker permutation swaps with `0` natural corpus false alarms.
- **Seated knee kicks & physical foot trackers:** `LegTweaks` smoothly disengages floor skating locks during chair sitting (`0.25 s` blend) so crossed or shifting seated knees stop snapping, recovers sudden Guardian floor jumps from the lowest foot, and shares per-slot `StayAligned` ownership so physical foot trackers (`8T` setups like `user2`) stay aligned to SHARK's corrected shins instead of twisting sideways. *(Details: [design/01_frontend_and_guards.md](design/01_frontend_and_guards.md), [design/05_actuator_spine_and_skeleton_output.md](design/05_actuator_spine_and_skeleton_output.md), [design/06_calibration_swaps_and_phase2_roadmap.md](design/06_calibration_swaps_and_phase2_roadmap.md).)*

---

### Layer 6: Calibration Without Rigid Dances

Traditional full-body calibration forces users through brittle pose checklists with hard angle cutoffs. Real wearers fidget, stand idle most of the time, look sideways at UI menus, wear trackers sideways or upside-down, and sometimes have a shifted VR playspace floor. SHARK's continuous calibration engine is built around four physical ideas:

1. **Movement is continuous - "white balls on water":**
   If you sample a 3-minute calibration recording uniformly in time, idle standing frames drown out brief bends and squats. On `074153` (`[0.0, 211.0] s`), time-uniform sampling packs **`81.0%`** of points into the idle standing cluster (`< 15 deg` chest tilt, `< 20 deg` knee bend) while starving `87.1 deg` bows and `91.8 deg` squats. Uniform Farthest-Point Sampling spreads retained samples evenly across the pose manifold like white balls floating on water, cutting idle-cluster share to **`21.7%`** so brief natural movements carry full geometric leverage.
2. **Separating real shifted VR floors from deep-bend leg inflation:**
   Never pin `lowerLegLength` blindly to `hmdHeight - torso - thigh`. On `user2` `001549` (`[0.0, 300.0] s`), Steam Frame's reported `Y = 0` floor sat `~15.5 cm` below the physical floor (standing headset `1.651 m` vs true `1.496 m` eye height; planted ankles hovering at `+0.147 m`). Solving leg lengths from *relative planted-bout displacements* cancels any constant floor shift algebraically, nails `user2`'s shin length within `1 mm` of tape measurement, and flags `floorMismatchDetected` without stretching legs underground. Conversely, deep-squat attenuation (`D2a`, smoothly down-weighting upper-arm residuals over `30..60 deg` chest tilt while locking Auto-Mount to live `k_sta = 1.0`) stops flat-chest bends from inflating legs or distorting arms, cutting `upper_arm` CV by `-49.1%` (`2.089% -> 1.063%`).
3. **Torso-IMU Auto-Mount & saturation-gated bent-elbow coresets:**
   Subtracting continuous headset yaw during Auto-Mount baked sideways UI glances straight into mounting offsets. Tracking whole-body turns from torso IMUs - anchored by two-evidence `StandLock` - eliminates head-glance skew completely, while a `720 deg` torso-travel gate prevents calm `< 60 s` captures from over-fitting arm drift. For upper arms, fast straight-arm spinning (`073346`, `124/168 = 73.8%` straight frames at median reach ratio `0.984`) previously crowded bent-elbow frames (`44/168 = 26.2%`, median reach ratio `0.554`) out of the arm coreset; saturation-gated stratification preserves bent-elbow coverage whenever the coreset fills up.
4. **Surviving stock `-Xmx128M` Electron heaps:**
   Stock SlimeVR Electron launches Java with a `128 MB` heap limit where G1GC treats any single array `> 512 KiB` as a humongous allocation. SHARK streams `200 Hz` calibration captures through paged `256 KiB` blocks (`<= 24,000` frames with zero-alloc `200 -> 100 -> 50 Hz` in-place compaction and a hard `5:00` auto-stop) and filters one tracker at a time (`d = 9`), keeping `-Xmx128M` ballast deltas below `1.1 MB`. *(Details: [design/06_calibration_swaps_and_phase2_roadmap.md](design/06_calibration_swaps_and_phase2_roadmap.md).)*

---

## Part 2 - One Frame in the Life of SHARK (`200 Hz` Sequential Walkthrough)

Every `~5 ms` (`160-200 Hz`, unlocked on Windows 11 by opting out of headless timer throttling), `HumanSkeleton.updatePose(nowNs)` walks a strict eight-stage sequence on the pose thread. Here is what happens on frame `t`:

### Stage 0 - Housekeeping & Per-Slot `StayAligned` Arbitration
Before SHARK touches anything, stock tap detection and user-height calibration tick. Next, SHARK arbitrates tracker ownership: for every operational body or upper-arm IMU controlled by SHARK, stock `StayAligned` is muted (`hideCorrection = true`, `0 deg`), while non-SHARK trackers (such as physical foot trackers on an `8T` rig) keep stock `StayAligned` active **fed with SHARK's corrected shin or chest yaw** so feet follow corrected legs instead of drifting behind.

### Stage 1 - `preUpdatePose(nowNs)`: Strictly Raw Perception & Estimation
Everything in Stage 1 runs **before** any bone is rotated, consuming strictly unfiltered `Tracker.getPhysicsRotation()` and `writeWorldAcceleration()`:
1. **Pause isolation:** If `pauseTracking` is active, every live estimator freezes immediately (keeping the `5:00` calibration auto-stop clock alive without ingesting paused frames) and Stage 1 returns early.
2. **Playspace & glitch gate (`HmdRecenterGuard`):** Inspects headset position/rotation continuity against live physical body IMUs and optional controllers. A wireless Link freeze (`072652` `56.3 ms` snap) enters stabilization hold with zero false yaw shift; a genuine playspace recenter (verified across the `90 ms` gravity-aligned `SE(2)` settlement window) shifts every physical tracker's yaw fix together and logs a zero-PII `"recenter_shift"` event.
3. **Shared front-end bus (`FrontEndSignalBus`) & `50 Hz` ring (`SharedRawPoseRing`):** Computes the `3.0 Hz` `SVF4` filtered accelerations/orientations and cervical neck pivot `p_neck` once for the whole stack (`0 B/tick`), detects sensor replacement bindings cleanly, and appends a `50 Hz` pre-heading sample to the shared ring.
4. **Posture & polarity rails (`PostureAndStandingState`, `TrackerAccelPolarityMonitor`):** Classifies standing/sitting/kneeling/lying and headset-off-head status (stored acyclically so turning heading off never breaks posture gating). The polarity monitor checks live `4-op R_z` accelerometer consistency against `user1`-style `< 22` flipped extension IMUs (`134508`).
5. **Straps & fast causal heading (`OTPE`, `HeadingActuator` ingest, async `Svf4FastObserver`):** `OTPE` updates 3D strap offsets and `[0.25, 0.90] Hz` CoM signals; `HeadingActuator` advances the `online[7]` fast trajectory and `SeatedLyingDriftEstimator` (`blk5` + paired `10 s` combiner + STFT veto) while dispatching the causal `BodyHeading` + `Svf4FastObserver` solve off-thread on `IkAux-Worker`.
6. **Coupled online mounting (`OnlineMountingEstimator`):** Consumes strictly pre-background `online[7]` heading on `slots 0..6` (arms excluded) during full-torso bends and indoor walking.
7. **Background smoother (`BackgroundReferenceEstimator`) & final heading arbitration (`stepHeading()`):** Pushes the `12 Hz`-anti-aliased `50 Hz` sample into the `5.95 MiB` ring (`0 B/tick`), picks up the latest lock-free `@Volatile` background result from the cooperatively paced EcoQoS worker, and runs `HeadingActuator.stepHeading()` to blend fast causal evidence, lagged 5-minute hindsight, seated 3D PCB drift, and zero-evidence `HOLD` into `applied[9]` (enforcing per-hand `armEpoch` checks, `0.25 s` pre-acceptance retirement on physical shoulder disagreement, and transient RF HOLD).
8. **Integrity monitors:** Steps `SessionShiftDetector` on the shared ring (catching mid-session strap twists like `001619` in `< 10 s`) and dispatches `LiveSwapMonitor` off-thread every `5 s` when enough motion has accumulated.

### Stage 2 - `updateTransforms()`: Stock Forward Kinematics Baseline
Stock SlimeVR builds the raw bone transforms from tracker orientations - enhanced with two safety rails: if `hipTracker` drops offline (`status.sendData == false`), the pelvis falls back seamlessly to live `waistTracker` instead of freezing; and all quaternion blends use shortest-hemisphere `interpR` / `lerpR` / `twinNearest` so `6T` waists never suffer `180 deg` double-cover flips.

### Stage 3 - `applyAutoHeadingDownstream(nowNs)`: The Downstream Firewall
Now SHARK applies its solved yaw (`applied[9]`) and online mounting conjugation (`Ry(psi + comp) * R * Ry(-mHat)`) strictly downstream onto the skeleton bones. Immediately afterward - before bone positions are finalized - SHARK runs two essential synchronization passes:
- **Post-heading extended recompute:** Re-evaluates extended knee, pelvis, and spine models using the corrected orientations so `85%`-shin-blended knees do not get twisted by `100%` thigh yaw.
- **Upper-chest shoulder sync:** Rotates derived shoulder bones (`upperShoulderBone` and untracked `shoulderBone`/fallback arm bones) to match the corrected `upperChestBone` so arms never hang off a stale drifted chest frame.

### Stage 4 - `updateBones()`: Pre-Constraint Snapshot & World Tree Walk
Before constraints run, `HumanSkeleton` snapshots unconstrained local rotations of 8 arm bones and 12 spine/lower-body bones into zero-allocation `FloatArray` scratch buffers, then runs `headBone.update()` (plus controller-driven hands) to compute initial world joint positions.

### Stage 5 - Pass-1 `headBone.updateWithConstraints(false)` & Pre-Spine Capture
Enforces anatomical joint twist/swing limits (skipped during `pauseTracking` so paused bones never accumulate rotational deltas), followed by `HighRateRecorder.capturePrePip()` if `~200 Hz` recording is active.

### Stage 6 - `applySpineIk(nowNs)`: Rigid 3D Cosserat Spine (`M2c`)
Unless paused, `AnalyticalSmoothSpine` reads the **pre-Pass-1 unconstrained spine rotations**, solves the closed-form 3D constant-arc-length Cosserat S-bow + C-lean spline (`0.000000 mm` stretch, eliminating floating feet like `074153`'s `+7.27 cm` lift), writes pure `SO(3)` bone rotations (preserving `rotationOffset` on offset-bearing chest bones), restores pre-Pass-1 lower-body and arm local rotations, and re-syncs derived shoulder bones.

### Stage 7 - Gated Pass-2 `headBone.updateWithConstraints(false)`
Runs **only** when `enforceConstraints && didSpineIkModifyBones()`. Because Stage 6 restored unconstrained lower-body and arm rotations before modifying the spine, Pass 2 evaluates every constraint at most once against the final curved spine - guaranteeing exact single-pass constraint equivalence (zero double-clamping) while saving `~7 us` and `10 KB/tick` whenever the spine is upright and idle.

### Stage 8 - Computed Trackers, `LegTweaks`, Recording & `4 Hz` UI Snapshot
`updateComputedTrackers()` publishes final bone positions and orientations to SteamVR/OSC. Unless `pauseTracking` is active, `LegTweaks` applies floor contact and skating corrections (smoothly disengaged during chair sitting, with lowest-foot floor-jump recovery) and `localizer.update()` runs. Finally, `HighRateRecorder.capturePostPose()` writes the zero-GC `SHARK-HRR-v1` telemetry frame, and `postUpdatePose(nowNs)` refreshes the `@Volatile` immutable `IkStatusSnapshot` at `4 Hz` for the Electron GUI and HTTP status endpoints.

---

## Where to Go Next

- **Architecture index & `v1 -> v2` scorecard:** [README.md](README.md)
- **Interactive animated signal explorer:** [explorer/index.html](explorer/index.html)
- **Deep-dive subsystem specs (`alpha/v2 @ ebd6b198b`):**
  - [01 - Front-End & Chaos Guards](design/01_frontend_and_guards.md)
  - [02 - Fast Observers & Straps](design/02_fast_observers_and_straps.md)
  - [03 - Seated Drift & Online Mounting](design/03_seated_drift_and_online_mounting.md)
  - [04 - Background Reference & Arms](design/04_background_reference_and_arms.md)
  - [05 - Actuator, Spine & Skeleton Output](design/05_actuator_spine_and_skeleton_output.md)
  - [06 - Calibration, Swaps & Phase 2 Roadmap](design/06_calibration_swaps_and_phase2_roadmap.md)
