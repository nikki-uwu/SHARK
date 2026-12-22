# SHARK microscope handbook

*Recovering tracker position, mounting, proportions and motion from a recording*

**Start with the quantity you want to know. Find movements that constrain it in different ways. Fit one body that explains them together. Use what you learn to revisit earlier motion. Predict something you kept out of the fit.**

A tracker can sit on the outside of a shin, face diagonally forward and travel sideways. Separate **location on the bone**, **board rotation on the bone** and **bone heading in the room**. Each has its own useful moments. A quiet frame may tell us about tilt while giving no new heading information.

Use this guide alongside the [Signal Debug Protocol](SIGNAL_DEBUG_PROTOCOL.md). Follow the physical question as far as the evidence takes you, even if live and reference agree. Choose methods by what they could reveal. There is no prescribed set of gestures or sequence of algorithms.

[Question](#1-pick-a-question) / [Whole recording](#2-follow-the-evidence-through-time) / [Signal quality](#3-find-the-useful-motion) / [Body connections](#4-connect-the-measurements) / [Confidence](#5-challenge-the-answer) / [Search terms](#6-method-index) / [SHARK sources](#7-reuse-shark-work) / [Calibration examples](#8-two-calibration-cases)

For a particular chain, jump to [legs](#leg-and-pelvis), [arms](#shoulder-arm-and-controller), [torso](#headset-and-torso), [proportions](#proportions-and-floor) or [quiet heading](#heading-through-quiet-motion).

## 1. Pick a question

Name the quantity, frame, time and physical scale that matter. What would two plausible explanations predict differently? Reserve an observation that can distinguish them.

| Question | Strong starting evidence | What to combine or challenge it with |
|---|---|---|
| Where is the tracker along and around the bone? | Fit the **sensor-to-joint lever arm** by matching the acceleration of a shared joint from both sides. Seek rotations about different axes. | Recover the other end of the same bone. Require one tracker position to explain both endpoints. A pure hinge leaves sliding along its axis ambiguous. [Seel et al.](https://www.mdpi.com/1424-8220/14/4/6891) |
| Which way is the board rotated on the bone? | **Functional sensor-to-segment calibration.** Fit a hinge or bend axis in board coordinates. Combine it with a second nonparallel anatomical direction, such as a shaft between joint centers. | Use the direction of motion to resolve signs. Gravity supplies vertical, with uncertainty from posture. Check for mirrored alternatives. [Olsson et al.](https://www.mdpi.com/1424-8220/20/12/3534) |
| Is the apparent error really room heading? | Match the direction of shared horizontal joint acceleration after correcting for lever arms. Estimate relative yaw and its evolution. | Use a validated optical trajectory for a room anchor. Compare the common body turn with the left-right difference. A virtual reset removes the starting angles by construction. [Kok et al.](https://arxiv.org/abs/2102.02675) |
| Are the proportions supported? | Fit one set of segment lengths to varied head, hand and supported-foot trajectories using **constrained inverse kinematics**. | Release the length under test, refit mounting, floor and adjacent lengths, then predict other movements. A fixed length cannot verify itself. [McGrath & Stirling](https://www.mdpi.com/1424-8220/20/23/6887) |
| Is the discrepancy physical movement of a strap? | Compare matched poses before, during and after the event. Test one constant mount against a step, slow slide and motion-dependent deformation. | A lasting change should predict later gestures. A discrepancy that reverses with posture also fits soft-tissue movement. Inspect packets and resets before claiming either. [SHARK attachment study](../results/research/OFFLINE_JOINT_ATTACHMENT_20261205.md) |
| Is the recording clean enough for this measurement? | Compare native packet timing, repeated values, raw rotations, acceleration and optical paths at the disputed instant and on either side. | Predict the same physical motion from an adjacent sensor or another chain. Check the effect of excluding the suspect stream locally. A clean signal can carry little information about this quantity. |
| Why did the pose go wrong here? | Reconstruct the physical event independently. Look for the last opportunity to get it right, the interval in between and the next chance to recover. | Trace the raw observation through selection, estimation, correction and delivery. A later walking correction can hide a wrong initial calibration. |

Ask the Knowledge Base for the relevant [lessons](../LESSONS_LEARNED.md), experiments, rejected explanations and known confounders. Search by **measurement and failure mode** as well as module name. A cue that failed as the only input to a live controller might disambiguate two offline solutions. Recover the conditions of that earlier test.

## 2. Follow the evidence through time

**One set of body dimensions across movements. One local attachment per stable wear interval, per tracker. One pose at each instant.** Test those assumptions. Keep a continuous account from the first to the last sample, including the places where several histories are possible.

Imagine the right knee looks wrong at minute two. A turn at minute five helps locate the thigh tracker. If the attachment was stable, use that result back at minute two. A bend there can now constrain the knee axis and shin. Return to the turn with the revised leg and see whether the hip and foot agree better. If the new placement spoils a previously well-explained bend, find where the disagreement begins.

### Build a timeline for the quantity

Start with the raw streams, the user's description, the saved profile and the reset history. Use narration and labels to find candidates and check the actual movement. Keep the system being evaluated and stored reference answers out of the independent estimate. A recorded calibration can be a comparison or an explicitly tested assumption. Trace any inherited alignment, lever, mask or starting value that could supply the answer indirectly.

Scan the whole timeline, including quiet stretches and transitions inside gestures. A useful view puts time across the page, one row per disputed component, with raw validity, local evidence, the first estimate, the combined estimate and uncertainty aligned. Zoom from a disagreement to the original samples. An interval table works too.

| What the time trace says | What justifies it |
|---|---|
| Observed here | Identify the measurement, direction it constrains, usable time and local uncertainty. A seated kick can inform one leg while the torso stays weak. |
| Inferred using other evidence | Name the supporting joints or earlier and later intervals, the assumption that connects them and the uncertainty after combining. |
| Held or assumed | Identify the last update, prior, fixed geometry or continuity assumption carrying the value. Preserve uncertainty when the graph draws a smooth line. |
| Unresolved | Show what other values or histories fit. Mark missing, corrupted or excluded inputs separately from clean but uninformative motion. |

A leg can have well-supported twist, posture-dependent roll and a poorly localized strap at once. The [reference yaw states](../tools/offline_pose_reconstructor.py) (`OBSERVED`, `BRIDGED`, `UNOBSERVABLE`) illustrate the idea. Derive support separately for each unknown.

### Let later evidence revise the earlier answer

Start where the measurements are strongest. A practical route is to estimate joint levers, build anatomical frames, check dimensions, then refine relative heading and drift. Refit the levers under the improved alignment and rebuild the observations. Offset, mounting, dimensions and heading can trade against each other. Solve jointly or iterate in the order that exposes those trades. Compare the first and revised estimates, uncertainty and predictions where they differ.

**Fixed-interval smoothing** uses later observations to estimate earlier states. **Batch state and parameter estimation** can revise both motion and calibration. Zero-phase filtering alone does neither kind of physical inference. To see what a later interval contributed, remove it and refit. Protect the independent test movement from both passes.

A software reset changes the coordinates used for comparison. Preserve the underlying 3D motion through it. A physical disconnect, handling event or suspected slip can interrupt a particular relationship. Compare one attachment against a step, a gradual slide and reversible deformation. Use disjoint time intervals, align heading between bouts and compare similar movements before and after. Keep unaffected trackers connected. If only the endpoints are supported, bracket the change. Leave the path through the gap open.

**Two SHARK examples.** On [the Dec 19 dance](../results/research/THIGH_ROLL_AND_UNSEEDED_REPLAY_20261219.md), the final thigh alignment helped late in the recording and overcorrected the start. In [the chest experiment on 231106](../results/research/OFFLINE_JOINT_ATTACHMENT_20261205.md), the reported upward change was 1.66 cm with the handling interval supplied and 0.02 cm blind. Detecting an event, estimating its direction and measuring its size are separate claims.

## 3. Find the useful motion

### Establish what each stream contains

Read the capture with its metadata, resets, actual tracker assignment, physical feet or controllers if present, profile provenance and clock. Verify units, handedness, quaternion order, rotation direction, gravity convention, acceleration polarity, origin and the meaning of raw vs adjusted data. Test a known direction or a synthetic rotation before trusting a field name. In the Dec 13-14 high-rate captures, `lin_acc` was already in each tracker's raw VQF world frame. Using the adjusted board rotation again mixes in mounting. Recheck the recorder contract for other formats.

Inspect native timestamps, unique update rates, jitter and repeated packets **separately for rotation and acceleration**. A zero-order hold can look like high-rate data. Check fresh-looking optical streams for bit-identical freezes, jumps, tracking swaps and recenters. Distinguish quantization at rest from a stuck stream by comparing time, neighbors and motion on both sides.

Mark broken samples before interpolation, filtering or differentiation. Propagate a bad input to the equations that depend on it. Keep unrelated joints usable. Align quaternion hemispheres, use shortest-arc SLERP for orientation and suitable interpolation for vectors, and anti-alias before downsampling. Keep filled bins marked as unobserved. Size support gaps from the stream's real cadence and trim the actual filter and derivative tails on both sides. Use robust weights for variation within clean signals. A large disagreement alone may be evidence against the model.

### Which half-second is valuable?

Look closely at the candidate frame and enough surrounding motion to establish its timing, derivatives and context. **Quality is specific to the unknown.** Ask what would change in the measured signal if the proposed value were slightly wrong. Would that change stand out above noise? Could a different unknown absorb it?

| Evidence to look for | What it can reveal | What could fool us |
|---|---|---|
| Rapid rotation and changes of angular speed about different axes | Joint lever components perpendicular to those axes | A violent heel strike can be mostly wobble. Repeated rotation about one axis leaves a weak direction. |
| Coherent horizontal joint acceleration from both sides | Relative heading after transport to the same point | Strong vertical motion gives little yaw information. Common horizontal translation may align yaw while leaving both levers unknown. |
| Signed relative angular velocity through flexion | Functional hinge and differential tilt | Near-extension rotation, deep-flexion skin motion, wrong yaw alignment or axis sign |
| Several distinct, even slowly reached, bent-arm positions | A local movement plane and a geometric check on twist | A thin trace with negligible angular span, a moving wrist or a nearly straight elbow |
| Quiet bilateral standing, repeated supports, or changes of stance | Gravity alignment, consistency of a floor or repeated geometry | Weight shift, slouch, a rocking foot, a swivel or many copies of one posture |

**Find complementary evidence.** Sweep overlapping windows at several durations and inspect transitions between them. Use raw movement descriptors that do not presuppose the disputed answer, such as angular speed, relative change of pose, shared horizontal power, headset displacement and hand motion relative to the head. Search less obvious intervals too. A high score is a hypothesis about usefulness.

Perturb the target in physical units, refit the other variables and inspect which predictions move. Compare [weak directions and uncertainty](#how-confident-can-we-be) before and after adding a window. A short rotation about a new axis can contribute more than another minute of the same motion. Count distinct bouts and elapsed support. Overlapping windows, duplicate packets and several residuals derived from one sensor share information.

Test the ranking. Compare strong and weak windows and their combinations against an independent observation or a different gesture. Look at signed bias, spread, coverage and failures **before** smoothing or acceptance gates hide them. Retain the rest of the clean recording to challenge the result. Inspect evidence rejected by every candidate, especially when eligibility depends on the mounting being tested.

**A real failure.** On [083107](../results/research/REFERENCE_REVISION_3D_MOUNTING_STORY_20261218.md), an initial thigh roll made useful flexion look like bad twist. The previous reference reduced 1,964 right-leg mid-flexion frames to 220, then 16, then zero accepted time bins. The walking hinge and bilateral standing difference agreed within 0.38 degrees. Controllers resting on the knees provided a separate check. The gates had hidden the evidence needed to correct the starting error.

### When the best-looking answer disagrees later

Plot the signed residual against time, movement phase, speed, direction, flexion and sensor freshness. Compare neighboring joints and the other side. Does the error reverse on the rise, recur at the same angle or persist after the gesture? A delay can create opposite errors on descent and ascent. Test it against posture-dependent motion by comparing the same angles at different speeds. Use [residual autocorrelation and input correlation](https://www.mathworks.com/help/ident/ug/what-is-residual-analysis.html) to find structure. Filtering and soft tissue can color the residual even with sound geometry.

**Timing.** Separate headset vs IMU, each controller vs IMU, one IMU vs another, and acceleration vs orientation within one device. State the sign by writing which stream is evaluated at `t + delay`. Compare on identical valid times. Use correlation and cross-spectral phase on coherent bands of the same physical motion. Check phase linearity, both halves of the recording, direction reversals and different gestures. Refit the geometry at each proposed delay and compare against zero shift on other motion. A lower residual alone cannot identify a device delay.

For headset timing, try the [two-lever neck fit](../results/research/UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md). For each time shift, solve the two three-component levers to the common neck point under the stated alignment. Check for plausible levers and a well-defined minimum. A flexible neck, head turn, repeating gait or wrist motion can move the peak. In the Dec 14 exploratory audit, a notch near 5.6 Hz and a phase reversal changed the sign of a broadband delay estimate. Recheck each capture. SHARK kept the diagnostic lesson and dropped automatic compensation after it worsened repeatability on all five dimensions in the reported trial.

**Filtering.** Compare native data, processed data and the final residual in time and frequency. Differentiating optical position twice multiplies sinusoidal amplitude by `(2*pi*f)^2`. Use matched linear operators on both sides of a rigid-body comparison. The [SHARK filter study](../results/research/UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md) used 3.5 Hz zero-phase SVF4 for mounting, two 4.2 Hz Butterworth passes for offset refinement, and 1.5 Hz for controller-derived elbow acceleration. The slower arm band suppresses wrist amplification but loses walking knee dynamics. Its edge contamination can extend beyond a second. Vary bandwidth and timing separately and compare predictions in the original units.

## 4. Connect the measurements

Let regional estimates disagree. Put their **measurements** into one numerical reconstruction with shared body parameters, joints and trajectories. Require each joint to agree from both sides and both the arms and legs to meet the same torso trajectory where present. Use a factor graph, constrained batch fit or alternating fits that exchange estimates and uncertainty. If workers split the body, one investigator owns the combined fit and checks what changed elsewhere.

| Connection | Combine these cues | How to challenge it |
|---|---|---|
| Headset - neck - chest | Move the headset trajectory back to the neck pivot with its full rotation and lever. Match translation and acceleration to the chest. | Compare head-only turns with whole-body turns. A glance changes gaze without turning the torso. |
| Chest - waist - pelvis | Put neck, waist and both shoulder attachments on the same chest frame. Compare straight, two-pivot and curved spine models. Allow different bend planes. | Predict an omitted bend and rise. Does the proposed curvature also improve waist, hip and foot agreement? Check slouch against mounting tilt. |
| Left hip socket - pelvis - right hip socket | Recover both socket centers in the **same pelvis sensor frame**. Their difference gives a candidate left-right axis. Combine with gravity and motion of both thighs. | Test it on pelvic rotations and bends. Straight walking alone can be weak. Estimate the spacing independently of the width prior. [Hip alignment](https://www.mdpi.com/1424-8220/19/23/5143) |
| Hip - thigh - knee - shin, separately on each side | Combine hip and knee centers, signed relative angular velocity, flexion plane and bilateral standing gravity. Compare walking with bending, lowering with rising, partial with deep flexion. | Can the same thigh mount explain both joints? Check hinge-axis variation, terminal knee rotation, muscle movement, toe-out and left-right asymmetry. [SHARK leg work](../results/research/REFERENCE_REVISION_3D_MOUNTING_STORY_20261218.md) |
| Headset - spine - pelvis - legs - ground | Predict a specified foot point by forward kinematics. Compare relative horizontal motion and height during credible single and double support with an unknown floor level. | Check heel lift, slip and foot roll. [Zero-velocity updates (ZUPT)](https://arxiv.org/abs/1903.07929) assume a stationary point. The shin can move over a planted foot. |
| Chest - shoulder - upper arm - elbow - controller | Combine shoulder acceleration, elbow acceleration reconstructed from the controller, bent-elbow plane and 3D reach. Fit the full 3D grip lever. | Compare arm sweeps with fixed-elbow curls. Check wrist flex, shoulder elevation and upper-arm skin twist separately. A controller can move relative to the forearm. [SHARK arm work](../results/research/UPPER_ARM_PHYSICS_AND_FOREARM_IMU_STORY_20261217.md) |

### The shared-joint equation

For a rigid attachment, let `u` point from sensor to joint in sensor coordinates and `R` rotate the sensor into a common world frame. With matching time and gravity conventions, solve over many instants.

`a_joint = a_A + R_A'' u_A = a_B + R_B'' u_B`

Here `a_A` and `a_B` are sensor accelerations in the common frame. The second derivative of rotation supplies tangential and centripetal acceleration. Filter acceleration and rotation with matched linear operators. For constant relative yaw over a window, rotate the whole prediction for each sensor and refit both levers for each candidate yaw. Equal norms give a weaker, heading-independent check. If alignment varies appreciably, differentiate the corrected physical orientation consistently. Never differentiate a software reset step as motion.

**Why the fit can mislead.** The equation contains no anatomical frame. Changing the assumed bone orientation while preserving the same sensor-frame levers can leave joint acceleration identical. [SHARK encountered this ambiguity](../results/research/REFERENCE_REVISION_3D_MOUNTING_STORY_20261218.md). In [Li et al.'s simulations (preprint)](https://arxiv.org/abs/2610.31156), relative orientation benefited from joint-center acceleration and sensor location from relative angular velocity.

During a slide, either model the additional derivatives of `R(t) u(t)` or fit the two stable stretches separately. Keep the arrow explicit. For `u` in meters from sensor to proximal joint and `B` mapping board to bone, the sensor position from that joint is `-100 B u` in cm. In the reference inspector, `B` is the transpose of that frame's `L_mount_ref` matrix.

### Leg and pelvis

Estimate vectors from the thigh sensor to hip and knee in the same board frame. Their difference gives the shaft vector, independent of where the sensor sits. Combine it with a functional knee axis to define a candidate anatomical frame. Check shaft length against independent measurements, allowing for ambiguity along the hinge. [Coupled hip and knee estimation](https://www.dfki.de/fileadmin/user_upload/import/8255_p51-salehi.pdf)

Estimate the functional axis from the signed relative angular velocity in both sensor frames. Challenge the relative heading with a full-circle search and test the other sign. A planar ski bend can support the hinge while leaving a mirrored heading or a lateral lever unresolved. Walking and pelvis turns add different directions. Check both hip sockets, then the headset-to-ground path during credible support.

For [the reference leg method](../tools/offline_leg_mount_3d.py), intermediate flexion (roughly 20-50 degrees in the original study) was a useful starting region. Compare near extension, deeper bends, descent and rise instead of pooling them blindly. The vector hinge and 3D flexion plane chiefly constrain twist and **differential** roll. Bilateral calm standing supplies a posture-dependent check on shared tilt. Single-leg weight shift, natural knee alignment and terminal tibial rotation (screw-home) can bias these estimates. Let the left and right sides disagree.

If the knee is wrong, compare thigh-only, shin-only, combined attachment change and real posture. A relative discrepancy is one piece of evidence. Count it once, even if both estimates change. Keep a previously supported knee lever fixed on a later bend, then release it to see which distinction disappears. Score knee and ankle separately. A good ankle can hide opposite errors higher up. A bowed shin, an outer-ankle tracker and the absence of a foot sensor make a casing location inferred from an effective lever particularly uncertain.

### Shoulder, arm and controller

A short sweep can constrain a shoulder lever. A later curl with a quiet wrist can expose an elbow axis. Combine both, hold the attachment fixed and predict the elbow path during a third gesture from the chest and upper arm. Check it against the controller-side estimate. Refit with different grip and shoulder assumptions. Which rotations still agree?

In the upper-arm frame, inspect the controller path relative to the elbow. Measure the actual bend span and thickness of its fitted plane. Separated slow positions can help even when there is little elbow acceleration. Check whether a controller axis projected toward the elbow gives a plausible wrist and forearm geometry. Treat this as a quality check. Derive the bend direction from motion and test it against the assumed board axis.

The [arm study](../results/research/UPPER_ARM_PHYSICS_AND_FOREARM_IMU_STORY_20261217.md) compares a controller-free shoulder observation, a chest-free elbow observation, reach geometry and a calibrated bend plane. They share inputs. Estimate the controller-to-elbow vector from vertical acceleration first when yaw is doubtful, then refine in 3D. Contrast quiet-wrist bends, walking swings, straight reaches and opposing bent-elbow sweeps. [Shoulder rise and skin rotation](../results/research/HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md) can explain the same apparent arm tilt in a T-pose. Watch whether an arm raise pulls the chest strap.

### Headset and torso

Put the headset at the neck and compare the neck, waist and shoulder predictions in the same frame. A head glance tests the proposed headset lever. A whole-body turn tests a different coupling. A straight spine can turn ordinary curvature into apparent mounting tilt. Compare a rigid spine, a static two-pivot model and a changing curve on the same held-out bends. Verify that the implementations actually produce different paths. SHARK's `CalibrationSig28` uses sagittal corrections, while `AnalyticalSmoothSpine` (M2c) handles curvature in 3D. A diagonal reach can mimic torso twist. Check walking, turns and both hips before deciding. A repeatable difference between two fitted pivot depths alone cannot establish anatomy.

### Proportions and floor

Pool varied motion slices under common lengths, with separate attachments when wear changes. Test the profile as supplied, then vary the disputed dimension over a range and refit the neighboring lengths, floor, mounting and other relevant variables. Watch whether only a sum is supported. A nearly upright shin can trade length against floor height during a squat. Check toe roll, ankle-to-sole height and the difference between eye and crown height. Name any measured scale, floor assumption, body ratio or default that sets the answer. Preserve the saved profile.

[SHARK's calibration experiments](../results/research/UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md) retained joint acceleration for mounting and offsets. Using noisy acceleration directly for primary lengths shortened the skeleton in a test.

### Heading through quiet motion

[Relative angles alone](../results/gyroscopic_bias_observer_research/ChatGPT/01_PHYSICS.md) leave a common turn free. Hip minus chest of -4 degrees fits both (-4, 0) and (0, +4). Seek an independent room observation through the neck or hands. Check for slow chair pivots, shuffles, breathing and genuine axial turns before treating stillness as a drift measurement. Compare whole respiratory cycles. A constant drift rate can fail on a turn reversal.

On [032604](../results/research/HEADING_EVIDENCE_AND_SEATED_DRIFT_20261216.md) the reference drew a nearly straight line across roughly 56 minutes between strong observations. The endpoints constrain net change far better than they date changes inside. A rate still displayed at 1,980 s had last updated at 610 s.

## 5. Challenge the answer

**What observation would have looked different if this answer were wrong?** Use the checks that distinguish the remaining explanations. Where timing, masking or geometry changes the result, explain the first difference.

### Protect the prediction

Distinguish consistency on fitted data, transfer to another gesture under stated assumptions, and an independent physical measurement. Say which inputs the prediction may use, which observation is scored and what may still adapt. Reserve complete gestures with both filter tails. Exclude the scored evidence and its derivatives from alignment, seeds, masks, parameter selection, smoothing and nuisance fitting.

**Foot example.** Freeze the attachment. Identify credible flat support separately. Predict displacement of a named sole point, withholding its stationarity from the fit, including any heading adjustment during the test. Compare relative motion or estimate the floor elsewhere. If only a shin is tracked, state the assumed foot geometry and test heel lift, roll and slip. The ankle can move while a contact point stays fixed. An independent ankle trajectory, when available, lets you test the ankle directly.

**Arm example.** Reserve the controller observation used to check the predicted elbow path. A lever derived from that same reference once made a [SHARK arm check](../results/research/UPPER_ARM_PHYSICS_AND_FOREARM_IMU_STORY_20261217.md) look stronger than it was.

### How confident can we be?

1. **Find weak directions.** Use singular value decomposition (SVD) on the noise-weighted, parameter-scaled Jacobian. Separate data from priors. Use a Schur complement to account for other parameters in local uncertainty. In a [profile likelihood](https://academic.oup.com/bioinformatics/article/25/15/1923/213246) or cost sweep, vary one parameter and refit the others. Try mirrored starts. Widely different answers with equal predictive accuracy expose ambiguity.
2. **Test combinations.** Compare regional fits, the coupled fit and the coupled fit with one cue removed. Refit each time. Remove derived copies of the cue too. Which prediction changes? Which other joint pays for the improvement?
3. **Vary assumptions.** Check posture, contact, floor, timing, filtering and uncertain lengths. Use block bootstrap or cluster-robust covariance for correlated frames. Distinguish repeatability from model sensitivity and held-out error. A small acceleration residual alone gives no accuracy in centimeters.
4. **Audit coverage.** For each cue, record the informative intervals, samples and weight actually used, effect of removal and any useful evidence left out. A cue studied separately may never have entered the combined fit.

Check why optimization stopped and whether a bound set the answer. Keep priors fixed across starting guesses. Inspect signed physical residuals before scaling, clipping or robust weights. Group correlated observations by physical bout or time across channels when resampling.

**When a promising answer fails**, return to the raw movement where the alternatives diverge. Try the strongest independent route, a better model of what moved or a method with different failure modes. If acceleration is noisy, can velocity or position closure resolve it? If a single joint is ambiguous, does another endpoint break the tie? A failed solver, an untested combination, a modeling uncertainty and two indistinguishable physical histories call for different conclusions.

### Review before calling it complete

For a substantial reconstruction, have a fresh reviewer try to overturn the main conclusion using the same recording. Give them the original question, the time trace, the actual combined fit and the withheld comparison. Which unused interval, dependency, earlier result or alternative method is most likely to change the answer? Follow up on material gaps. If a failed prediction shaped the revision, it became development evidence. Use fresh withheld data or label the revised conclusion conditional.

Stop when the conclusion holds at the physical scale of the question or you can explain why the surviving alternatives cannot be distinguished with the available evidence. State which useful approaches remain untried and what additional observation could settle the question.

### What to keep and what to tell Nikki

- **Keep the evidence.** Save the recording and version identifiers, profile, transforms, assumptions, time trace, comparisons, useful rejected approaches and the strongest remaining alternative. For a cue, show where it was available, where it entered the shared fit and what changed when removed. Save enough to reproduce the conclusion without the conversation.
- **For each relevant tracker**, give position in cm from a named joint, right/up/forward positive (SlimeVR `x, y, -z`). For azimuth use front 0 degrees, right positive, left negative, back 180 degrees. Distinguish position azimuth from board-normal facing. Preserve the full board-to-bone rotation and axis convention. Give facing, tilt and rotation about the normal in degrees. Give uncertainty by component and interval.
- **For dimensions**, give the independently supported range or combination, the anchor and sensitivity to the profile. For an event, give the time or bracket, the last credible state, the first contradictory evidence and the next supported state.
- **If comparing systems**, establish the microscope first. Match origins, signs, timestamps and processing stages. Compare to the original recording, a rerun of Auto-Mount, Proportions, the offline reference or live output as requested. Trace when each decisive cue was available and how it was used. Compare the correction requested with the pose delivered. See the [signal trace](SIGNAL_DEBUG_PROTOCOL.md#3-trace-the-evidence-through-the-system). Keep the full error curve.
- **Lead with the physical answer.** How consistent is it? How close can we place the tracker or reconstruct the event? Which movement convinced us? What remains uncertain, and could useful evidence still be extracted? Keep the detailed tables in the report.

## 6. Method index

Search for **self-calibrating inertial motion capture**, **functional sensor-to-segment calibration**, **joint state and parameter estimation** and **system identification**. Recovering a trajectory from noisy recordings is an inverse problem. Observability asks which states the motion can reveal. Identifiability asks which parameter values can be distinguished. [Smoothing](https://www.cambridge.org/core/books/abs/fundamentals-of-object-tracking/bayesian-smoothing-algorithms-for-object-tracking/8658A62379B03134745BCF086EC0404D) uses measurements after the instant being estimated.

Look up relevant implementations and primary studies when prior work leaves a consequential gap, including a confident answer that fails prediction. Check the sensor layout, motion assumptions and validation method before adapting a technique. Search by the unresolved ambiguity. The index is a starting point.

| Task | Techniques and use |
|---|---|
| Prepare the streams | [Timestamp and frame audit](#establish-what-each-stream-contains), zero-order hold detection, quaternion continuity, SLERP, anti-alias filtering. Derive angular rates from rotation increments with the **SO(3) logarithm** and actual time steps. |
| Find informative motion | **Sliding windows, change-point detection, pose-space coverage, information gain, optimal experimental design.** [Olsson et al.](https://www.mdpi.com/1424-8220/20/12/3534) select informative hinge samples. [Observability-aware calibration](https://arxiv.org/abs/2205.03276) and [informative motion segments](https://tisl.cs.toronto.edu/publication/201705-icra-vi_self_calibration/icra17-vi_self_calibration.pdf) offer selection methods from robotics. |
| Inspect frequency and timing | **Welch power spectrum** for persistent wobble, [STFT spectrogram](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html) for when it appears. **Cross-correlation, GCC-PHAT, cross-spectrum, [coherence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.coherence.html) and phase slope** test delay when channels share motion. Check multiple intervals. A peak from a head turn or repeating steps can mislead. |
| Fit offsets and rotations | **Weighted or bias-compensated least squares, errors-in-variables models, variable projection** for lever arms and yaw. **Principal component analysis (PCA), weighted Procrustes, [Wahba/Kabsch alignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.align_vectors.html)** for axes and rotation. [Hand-eye calibration](https://tisl.cs.utoronto.ca/publication/201709-fsr-hand_eye_calibration/fsr17-hand_eye_calibration.pdf) (`AX = XB`) needs the same rigid motion observed in two frames. |
| Reconstruct through time | **Fixed-interval smoothing, Rauch-Tung-Striebel (RTS) smoother, forward-backward hidden Markov model, [factor graphs](https://gtsam.org/tutorials/intro.html), spline trajectories, iteratively reweighted least squares (IRLS).** Compare local information, both time directions and combined uncertainty. |
| Combine the body | **Forward and inverse kinematics, multibody optimization, factor-graph MAP, Gauss-Newton, Levenberg-Marquardt, trust-region reflective least squares.** Fit a shared trajectory, smooth heading drift and plausible joint motion. Use Huber or Cauchy losses within clean data. Account for correlated cues. [Self-calibration](https://arxiv.org/abs/1606.03754) and [full-sequence fitting](https://arxiv.org/abs/1703.08014) |
| Challenge the method | [JointTracker](https://ore.eu/article/view/556) uses shared joint positions and velocities, useful when differentiation dominates noise. [Two-axis elbow models](https://www.mdpi.com/1424-8220/22/24/9850) separate flexion and forearm rotation, subject to wrist motion here. [OpenSense](https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim/pages/53084203/OpenSense%2B-%2BKinematics%2Bwith%2BIMU%2BData) supplies an orientation-based IK comparison after calibration. |

With independent 3D segment poses, [SCoRE](https://pubmed.ncbi.nlm.nih.gov/16293257/) estimates a common center and [SARA](https://pubmed.ncbi.nlm.nih.gov/17169365/) estimates a rotation axis. If those poses came from the same fitted skeleton, this checks internal consistency only.

### Where learning helps

[Deep Inertial Poser](https://arxiv.org/abs/1810.04703) learns pose sequences from sparse IMUs. [Physical Inertial Poser](https://arxiv.org/abs/2203.08528) couples learned kinematics and physical optimization. [Transformer IMU Calibrator](https://arxiv.org/abs/2506.10580) estimates rotational calibration and drift from diverse motion under short-term stability assumptions. A plausible pose alone cannot certify the location of a particular board.

A learned model can propose trajectories, rank informative intervals or estimate cue reliability. Compare with the learned prior removed and with simple physical baselines. Test on held-out people, wear sessions and hardware, including rare real turns and actual strap changes. Check whether training labels come from direct evidence. [SHARK's neural drift audit](../results/gyroscopic_bias_observer_research/Gemini/07_NEURAL_DRIFT_OBSERVER_RESEARCH_20261215.md) found 250 of 252 low-motion minutes without positive reference yaw support. Learning those smooth labels risks copying interpolation.

[Earlier motion priors](../results/EXTERNAL_REVIEW_HANDOFF_20261124.md) explored orientation-only fitting and synthetic IMU motion. A comparison changed when one method lost access to an uncorrupted angular rate. Match the available signals. [Simulating breathing and quiet holds](../results/research/SEATED_LYING_DRIFT_SUBSPACE_STUDY.md) improved detection of injected drift on real seated and lying data. Rate accuracy and the effect of applying the correction still needed separate evaluation.

## 7. Reuse SHARK work

*Research snapshot, 22 Dec 2026. SHARK `ec03574`, offline `ref_v5`, server `82cbc6d84`. Check the build, reference hash and enabled path for the run being analyzed.* Use the [Agent Brief](AGENT_BRIEF.md#3-system-map-and-existing-tools) for recording readers, replay, cache and comparison tools. [Project research index](../references/REFERENCES.md) and [inertial motion capture review](https://arxiv.org/abs/2607.16000) cover prior art.

| Starting point | What to reuse and what to inspect |
|---|---|
| Raw motion | [Recording reader](../tools/read_highrate_rec.py) and [window inspection](../tools/inspect_window.py). Check metadata and resets against `etalon/timelines/`. Preserve native times and index mappings through rejection and resampling. |
| Heading and levers | [Paired lever fit](../tools/forensic_reconstruct.py), `solve_strap_u`. Check priors, nominal fallbacks and bounds. [Reconstructor](../tools/offline_pose_reconstructor.py), `_reconstruct_span_pass2`, uses an initial forward-backward heading estimate to refit levers and re-extract observations. Disagreement across disjoint time directions can flag a relative yaw change. |
| Attachment history | [Attachment](../tools/offline_attachment.py) shares a board position across incident joints. `_blind_changes` tests steps against both no change and slides. Compare `data_only_sigma_pcb_m` to `sigma_pcb_m`. `_bridge_quiet_hip` can infer a reported location without changing the pose fit. Check `fit_torso_tilt`, off by default after spine confounding. Arms are fitted conditionally to protect torso heading. |
| Legs | [3D leg mounting](../tools/offline_leg_mount_3d.py) separates a provisional observation frame from physical mounting. Unsupported intervals can hold exactly. [Knee attachment](../tools/offline_knee_attachment.py) handles spin evidence. See [the earlier hinge tests](../results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md) for the limits of a live single-cue approach. |
| Arms | [Pass 2 circular HMM](../tools/arm_hmm_v4_4.py) combines guarded elbow acceleration and geometry for yaw. Check `_estimate_r_el_ctrl_yaw_invariant` and `_refine_r_el_ctrl_3d`. Yaw support does not establish a full arm mount. |
| Inspector | Compare decimated `insp_p1_*` and `insp_p2_*`. Position is local, mounting angles are relative to the starting mounting and yaw is unwrapped world drift. `edge_err` mixes joint acceleration (0-6, m/s^2) and optical reach (7-8, cm). Leg `obs_mount` reflects twist support and arm `obs_mount` is zeroed in this revision. |
| Body dimensions | [Nikki's profile](../etalon/user_proportions.json) and [audit](../results/research/CANONICAL_USER_PROPORTIONS_REPORT_20261210.md) distinguish fitted lengths from weak shoulder width, assumed hip dimensions and default feet and hands. The exported lower leg includes ankle height. [Slice cross-check](../tools/offline_proportions_crosscheck.py) reuses the Kotlin solver, so it tests repeatability. Compare `verify_proportions` with `recover_proportions` when testing profile dependence. |
| Live estimation | `OnlineTrackerPositionEstimator.kt` uses time-weighted normal equations, bias compensation and repeat evidence for slip. `KneeAcceleration.kt` tests an earlier lever on later movement. `BackgroundArmV2.kt` combines elbow motion and selected bends with a circular Kalman filter. Compare live decisions only against information available by that time. |

### What the calibration path actually uses

Kotlin paths start under `../SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/` from the SHARK root. See `CalibPreprocess.kt`, `CalibCoresets.kt`, `CalibMapResiduals.kt`, `CalibMapOptimizer.kt` and `CalibMapExport.kt`. Follow a cue all the way through.

- **R1** ties head motion to neck geometry. **R2/R3** use supported feet and floor. **R4** uses the arms. **R5** matches joint acceleration. **R6** uses the knee hinge. Walking can inform several terms even when it fails a quiet-standing test. Check masks per term and per tracker.
- Auto-Mount uses `StandLock` and constrains individual leg stance yaw toward the hip. Check `useCalibratedFixedRatios`. Saved calibrated dimensions can be frozen during the solve. Default lengths can be free internally and restored on export. Proportions estimates lengths, then refines mounting with fixed lengths and a bilateral mean constraint. Compare the chosen standing instant, chest and bend-plane priors, arm elevation scale, drift bounds and handling of spliced intervals.
- Head and lower-body sets can be subsampled above 2,400 candidates. R5 selects up to 180 representatives and the arm path up to 160 per side. Inspect what survived the working grid, excitation, weighting, quarantine and offset refinement. Compare the broader offline evidence against those actual selections. Separate solver output, export, applied skeleton and preview. `bowPosBias` affects the display.
- For a live comparison, preserve Normal replay. Equalize from frame zero seeds reference geometry and heading to isolate later drift. It cannot verify the initial calibration independently. Distinguish when an observation was made, arrived and reached the wearer. [Heading evidence](../results/research/HEADING_EVIDENCE_AND_SEATED_DRIFT_20261216.md) shows why finishing an earlier correction can look like new evidence during a hold.

## 8. Two calibration cases

These examples preserve the Dec 22 investigation design and reported regional observations. The physical explanations remain open. Use the paired recordings to test transfer and a different day to test generalization.

Use the canonical profile as the starting model. Label which conclusions depend on it. Fit the Dec 14 calibration `040657`. Freeze the mounting and predict the paired `040823` follow-up. Check for a change across the unrecorded gap using repeated movements. Score its walking turns, arm movements and three late ski bends separately. Only after scoring, refine with both recordings if the straps were stable. Dec 13 `091304` shares body dimensions but has its own mounting.

For these cases, establish consistency and confidence across all nine trackers first. Lead with chest, waist, hip, thighs and upper arms. Include both shins in the analysis. Keep the shin timing investigation separate. Compare with Auto-Mount only after the independent reconstruction, when requested.

**Why a different gesture matters.** The regional right-knee study on `040657` reported these joint-acceleration discrepancies at 3.5 Hz. Compare columns within a row. The refit shows how well the model can explain the target when allowed to see it.

| Motion used for the fit | Target motion | Transferred RMS (m/s^2) | Refit on target (m/s^2) |
|---|---|---:|---:|
| First ski bend | Second ski bend | 0.178 | 0.164 |
| Both ski bends | Straight walking | 2.662 | 1.120 |

Repeated bends hid a weakness revealed by walking. Check the mirrored yaw solution, lever uncertainty and movement-dependent changes before assigning a cause. These differences measure joint agreement. They do not measure tracker error in centimeters.

**What the regional work missed.** An early `040823` label called 8-30 s a bend. That interval contained walking and turns. The three late bends were around 80.5-83.7, 86.2-89.2 and 91.3-94.5 s. A separate raw scan found 28 candidate bursts with less than half their duration covered by an earlier window list. Investigate their marginal value. An early arm comparison used the azimuth of a position vector as board facing and inherited solver rotations. Reconstruct the physical axes before comparing. The initial head glance also changes the meaning of "forward".

**Reusing the experimental work.** The Dec 22 working files, when available, are `MICROSCOPE_RECONCILED_20261222.md`, `coupled_microscope_cues_and_pitfalls.md`, `calib_local_mounting_cues_inventory.md`, `w_a_signals_and_delays.md` and `cm_solver.py`. Their transferable lessons are included above. The prototype can couple the body with one fixed position and rotation per tracker, configurable dimensions and time-varying yaw. Inspect what actually varied, including drift, floor, grip and posture. A fit with fixed lengths cannot verify those lengths. A phase with yaw refitted using the scored observations measures conditional agreement. Treat experiments as starting points and re-establish claims from the recordings.
