# The SHARK Development Story

This is the plain-English story of how **SHARK** (State-space Heading, Alignment & Rigid Kinematics) grew off stock SlimeVR into a single-engine tracking stack that can go from resetting every ~15 minutes to dancing for two hours without a reset.

Every big turn in this project came from wearing it in real VR, spotting something obviously wrong with our own eyes in 3D replay, or running face-first into a law of physics. If you want exact numbers, commit logs, and benchmark tables, check [progress.md](progress.md). For physical limits and dead ends, see [LESSONS_LEARNED.md](LESSONS_LEARNED.md). For source layout and references, see [CODE_MAP.md](CODE_MAP.md) and [references/REFERENCES.md](references/REFERENCES.md).

---

## Oct - Nov 21: Great hardware still drifted and floated

SHARK did not start with bad sensors. Months of firmware work and bench calibration pushed nine custom 6-axis IMUs down near datasheet limits. Magnetometers could not save yaw indoors either: even at knee height in a normal room, desk steel and floor structure bend the magnetic field far more than pure motion tracking drifts.

Two problems still broke VR immersion:
- **Motion-dependent yaw drift:** Trackers wandered several degrees within ~15 minutes of active wear (and even faster while sitting), flipping direction with turns instead of ticking like a steady clock.
- **Floating feet on deep bends:** Once proportions matched real anatomy, stock SlimeVR's straight-stick torso lifted the hips and floated the feet roughly 8 to 13 cm off the floor whenever you folded forward.

## Nov 22 - 23: The orientation wall and the joint-acceleration click

The obvious first guess was orientation-only alignment: *"if a human can drag yaw sliders until the legs stop swinging crookedly, surely an optimizer or neural net can too."*

It hit a hard wall. Natural stance asymmetry, duck-footed toe-out, and torso twists look identical to small yaw drift if you only look at angles. Trusting headset gaze was even worse, dragging your body sideways every time you glanced at a monitor.

What unlocked the whole project was **3D linear acceleration across shared joints**. Compute knee acceleration from the thigh tracker and again from the shin tracker: they sit on the same physical joint, so their horizontal accelerations have to agree unless one tracker's yaw has drifted. Standing pigeon-toed or glancing sideways cannot fake dynamic acceleration.

Turning that insight into live tracking took three early foundations:
1. Mapping raw world-frame accelerations through the reset heading fix so joint accelerations lined up in room space instead of pointing backwards.
2. Learning each strap's real 3D skin offset online while filtering out soft-tissue wobble around 6 Hz.
3. Recording real sessions byte-for-byte at high rate so every future idea could be replayed on identical movement instead of guessing.

## Nov 23 - 26: Three tries to get a rigid 3D spine

Fixing butt lift took three completely different designs:
- **Attempt 1 (trashed in minutes):** Shifting vertical joint offsets fixed foot lift on paper, but stretched and compressed the spine by nearly 10 cm in VRChat. Instant verdict: *"feels like I have a spring inside me."* That created Hard Law #1: **zero bone stretch, rotations only, forever.**
- **Attempt 2 (trashed):** Pure rotations with a thresholded floor-contact switch stopped stretching, but popped awkwardly during bent side-steps.
- **Attempt 3 (kept):** Recurrent neural spines finally felt natural, until a reviewer asked whether a tiny closed-form curved-beam equation could do the same job. It matched or beat the network with zero training baggage. Upgrading it to a smooth 3D constant-arc-length spine curve handled forward folds, crouches, and side-leans cleanly.

## Nov 24 - 26: Killing hidden lag and going zero-phase

Two invisible platform quirks explained why VR still felt subtly sluggish:
- Stock tracker filtering delayed orientation through a FIFO while leaving linear acceleration raw, creating lag and foot overshoot. Defaulting **Filtering = OFF** kept both streams phase-locked.
- Windows 11 power throttling quietly capped the headless Java server around 70 Hz until we opted out and unlocked the full 160 to 200 Hz loop.

Calibration jumped ahead at the same time by switching from causal approximations to full zero-phase forward-backward filtering, fitting squat and bend planes robustly, dropping flat-floor assumptions so shifted Guardian floors stopped warping legs, and streaming one tracker at a time so long calibrations stopped crashing stock SlimeVR's 128 MB heap cap.

## Nov 25 - 28: Real-life chaos, the breathing trap, and MoCap checks

Long bedroom sessions surfaced every messy VR habit: leaving the headset on a desk, kneeling, Wi-Fi stalls, playspace recenters, and poking straps by hand.
- We replaced pairwise tree heading propagation with a joint circular factor graph anchored at the neck pivot (with a direct hip-to-chest chord and a gentle center-of-mass cue).
- We stopped decaying yaw back toward zero during sitting, lying, or weak motion. **If there is no evidence, HOLD.**
- **The breathing collider:** While sitting or lying still, frame-level stillness gates stumbled into a hilarious statistical trap. Slow asymmetric chest breathing acted as a collider and invented several degrees per minute of fake yaw drift. Integrating complete 5-second breath cycles fixed it across sitting, supine, and side-lying transitions.
- A permanent 120 Hz MoCap replay suite joined our checks to catch fast-swing lag that calm bedroom clips missed, while an analog disturbance filter replaced two failed earlier attempts that either froze trackers in bed or snapped hard on sofa drops.

That milestone also gave the project its name (**SHARK**) and its first guided First-Time Setup combining blind tracker Auto-ID, live swap alerts, mounting, and proportions.

## Nov 29 - 30: A sharper microscope and disciplined NO-GOs

Once coarse bugs disappeared, we needed honest eyes. We built a 3D/2D Replay Viewer showing dual avatars, signed yaw traces, and Equalize seeding from a shared starting pose, and froze a large multi-hour corpus on our second machine (DGX Spark) to test every change across real wear.

Inspecting a long live session where one knee drifted sideways solved standing sway (switching from 2D circular symmetry, which starved straight walking, to forward sagittal swing share) and unlocked torso strap learning during gentle bends. Just as important, corpus-scale replay killed several tempting ideas early:
- *Grounded-shin zero-velocity updates during active wear:* real standing shuffles and kneels buried gyro drift many times over.
- *Slow walking leg mounting:* indoor shuffling and natural toe-out dragged leg mounting crooked.
- *Live knee-hinge mounting:* worked great offline, but twisted hip yaw in a live closed loop and fed bad heading straight back into the legs.

## Nov 30 - Dec 1: Bringing hindsight live without frame stutters

A live filter can only see the past; an offline smoother sees both sides of a quiet gap. We brought that non-causal hindsight into live VR via **`BackgroundReferenceEstimator`**, running at 50 Hz over a rolling 5-minute window using tiny sub-millisecond cooperative slices on low-priority CPU threads so VR frame pacing never stutters.

Four sneaky wiring bugs caught on the full corpus showed why end-to-end replay beats unit tests alone (for example, live mounting reading post-background heading instead of pre-background heading). Fixing them nearly doubled heading lock rates while slashing gaze pulls. We also confirmed that VR treadmills work cleanly as long as stock Skating Correction is turned off, and cut both live pose-thread latency and background CPU sharply with clean zero-allocation primitive math.

## Dec 1 - 2: Circular-HMM arms, shoulder bones, and 6-minute frozen controllers

Opening the upgraded Replay Viewer with a local avatar turned visual debugging into a superpower:
- **Both mirror roots alive:** Offline arm reconstruction was throwing wild fake arm waves because a unimodal solver kept jumping between the two mirror elbow solutions. Switching to a circular forward-backward HMM kept both mirror roots alive until motion resolved them, silencing fake waves everywhere.
- **Unrotated shoulder bones:** Visually inspecting the rig caught a classic oversight - rotating chest and upper arms while leaving the shoulder bones stuck in between on drifted chest orientation. Fixing it started a standing rule: whenever you catch a bug pattern in one place, sweep every sibling module for the same mistake.
- **Live independent arm tracking:** Porting the circular HMM live ran into a real Quest Pro optical glitch - a **6-minute bit-identical controller freeze** that claimed to be connected and fresh right up until it teleported a meter back. Adding an 8-layer optical-fault guard stack with strict per-arm independence cut arm error sharply and got us past **1 to 1.5 hours in VR without recalibrating**.

A mid-session **thigh-spin torture test** (twisting one thigh over 100 degrees on purpose, putting it back, and re-running Auto-Mount) also caught five reset-order bugs, including a post-squat UI glance skew and a single line of code that unpaused the background estimator *before* stamping a mounting reset, leaking old spun-thigh history straight across it.

## Dec 2: Real friends break every tidy assumption

Putting SHARK on two experienced SlimeVR friends (`user1` and `user2` on 6-tracker Wi-Fi setups) changed how we thought about calibration overnight. Real users wear thighs upside-down, put shins on inner ankles, move hip straps front to back, turn trackers off mid-session, leave smoothing on, and mix firmware versions.

Those sessions surfaced gold:
- `user2`'s Steam Frame floor really *was* ~15 cm low, and SHARK caught it while matching tape-measured shin length within a millimeter.
- `user1`'s hip tracker had a mixed-firmware 180-degree acceleration flip that fired six false swap alerts and actually tricked them into swapping trackers. A full protocol audit proved it came from a hardcoded rotation on older auxiliary IMUs and is auto-detectable without reflashing ([hardware protocol audit](results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md)).
- Rigid calibration rules broke normal humans. That pushed the shift to continuous pose-cloud sampling (treating frames like evenly spaced balls on water so idle standing never drowns out brief bends), paired with a privacy-first recording format, safe defaults, a 5-minute auto-calib recorder, and simple support controls (master SHARK bypass, reset learned state, zero-PII support summary).

## Dec 3 - 8: Elbow pulls, continuous references, and Electron eating a full core

A short live conversation where an elbow swung outward while the hand stayed put taught us how subtle collinearity traps are: when the upper arm hangs almost straight, a tiny grip-distance wobble looks like an 11-degree arm turn. Comparing holding vs. turning under plausible grip distances stopped the false pull without slowing real rescues, and moving optical arm checks into a headset-anchored frame stopped chest drift from masquerading as arm drift ([optical arm anchor](results/research/OPTICAL_ARM_ANCHOR_20261205.md), [server port](results/research/OPTICAL_ARM_SERVER_PORT_20261205.md)).

After a live dance exposed discontinuities across software resets in our own offline yardstick, we rebuilt offline reference tracking to stay continuous in fixed PCB coordinates across software resets while isolating genuine physical strap moves ([joint attachment model](results/research/OFFLINE_JOINT_ATTACHMENT_20261205.md)). Adding a simultaneous Stock SlimeVR overlay to the Replay Viewer then revealed three crisp fixes: a yaw-reset/online-mounting double-apply jump, Auto-Mount pulling already-learned straps back toward bone centers, and bicep-curl collinearity dips ([Auto-Mount reuse & Schur guard](results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md)). On the tooling side, splitting our old compiled Python prototype behind clean seams cut rebuilds down to seconds ([Numba build optimization](results/research/NUMBA_BUILD_AND_SEAMS_OPTIMIZATION_20261208.md)).

Meanwhile, an unexpected desktop bug showed up in VR: the Electron GUI was burning over a full CPU core and climbing past 470 MB of RAM even while minimized. An A/B check proved over 99% of it was an upstream SlimeVR UI storm (unpaused packet feeds, global React re-renders, leaking WebGL buffers, pulsing CSS). Pausing feeds cleanly when hidden (while keeping VR overlays smooth) cut minimized usage down to a few percent CPU and zero GPU.

## Dec 8 - 10: Continuous observability, retiring `TinyOri`, and closing `alpha/v1`

Multi-day testing exposed a common theme: binary timers (sit, glance, unpause, arm expiry) created sluggish recoveries and sharp cliffs. Replacing them with smooth observability curves, curved-spine calibration, smooth background strap confidence, and bounded long-session seated drift cleaned up stubborn long-wear artifacts ([Dec 8-9 physics overhaul](results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md)).

Two big simplifications followed:
- **Retiring `TinyOri`:** Ablating our old neural orientation network showed pure physics now beat it across the whole corpus, dropping over 2.5 MB of weights and cutting replay complexity.
- **Fixing the arm protraction mirage:** High-energy dancing revealed that opposite-sign shoulder shifts across bins could cancel out in a global collinearity check, creating a mirage of heading observability. A per-bin block-Schur guard stopped the mirage cleanly.

A brief scare with silent arm update starvation forced an overhaul of verification itself: we stopped trusting masked averages and built continuous full-curve scoring in both **Normal** and **Equalize from `t = 0`** modes, backed by our standing [Signal Debug Protocol](engineering_review/SIGNAL_DEBUG_PROTOCOL.md) (inspect raw motion first before blaming math). One last couch test caught a 172 ms VRLink hitch masquerading as a recenter, fixed with a 90 ms gravity-aligned settlement filter, closing out `alpha/v1`.

## Dec 13 - 16: Clean-room `alpha/v2`, modular calibration, and finishing pending turns

Maintaining both a live Kotlin engine and a 40k-line compiled Python mirror had become pure friction. After fixing sideways-lying gimbal lock, repeat-calibration polarity survival, and elbow Auto-Mount consistency, we rebuilt the online stack from a clean room in Kotlin **`alpha/v2`** - trimming code size roughly 40%, retiring legacy filters and the old Python engine mirror, and keeping Python strictly for the Replay Viewer, offline ground truth, and continuous verification ([clean-room `alpha/v2` report](results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md)).

Right after that came three solid steps:
- **Modular calibration & chaos suite:** Rebuilt Unified Calibration into 10 clean acyclic bricks tested against a 76-case all-direction flip and chaos suite ([Phase 2B rebuild](results/research/PHASE2B_UNIFIED_CALIB_REBUILD_AND_CHAOS_20261213.md)).
- **Two-band Auto-Mount filtering:** Spotting a post-Auto-Mount leg skew proved a single filter cutoff was fighting itself - heavy filtering killed strap wobble at footfalls, but hid the faster motion needed to locate the tracker on the thigh. Splitting mounting and lever-arm polish into two linear bands solved it cleanly ([two-band R5 fix](results/research/AUTOMOUNT_R5_ZPSVF4_AND_SPINE_COPL_FIX_20261214.md)).
- **Quiet drift, neural dead ends, and unfinished turns:** We added wireless gap tolerance, independent lying-arm recovery, and bounded seated-drift tracking. We also tested standalone neural drift predictors and parked them as NO-GO when simpler physics generalized better across real wearers ([neural drift research](results/gyroscopic_bias_observer_research/Gemini/07_NEURAL_DRIFT_OBSERVER_RESEARCH_20261215.md)). On a long sit-and-kneel trace, checking every 5-second block exposed something delightfully human: SHARK had already worked out a hip correction right before a kneel, and stopped turning halfway through when HOLD kicked in. Letting supported pending turns finish cleanly while seated closed that gap ([heading evidence and seated drift](results/research/HEADING_EVIDENCE_AND_SEATED_DRIFT_20261216.md)).

## Dec 17 - 18: The VR controller is a forearm IMU

This was one of the biggest "aha!" moments in the entire project. Watching a 55-minute reset-free wear session in the Replay Viewer, Nikki asked why her calibrated left arm still sat starved when she had clearly bent her elbow right in front of the solver.

Peeling back the code to pure rigid-body geometry led to a simple analogy: **picture strapping a GoPro onto your upper arm looking straight down at your elbow.** In that local frame, the shoulder slide, chest drift, and clavicle wobble all disappear. And a **6-DoF VR controller is a zero-drift forearm IMU** sitting across the rigid elbow - we had been throwing away its rotation and acceleration purely out of habit from noisy bare-hand tracking!

Three real-world physics findings fell right out of that frame:
- **Wrist compliance at 2 to 4 Hz:** Double-differentiating controller motion at 3 to 4 Hz turned natural wrist flex into noisy bias. Dropping both streams to a matched linear **1.5 Hz** filter jumped elbow-acceleration correlation past 0.90 and cleaned the bias right up.
- **Biceps skin lag & the neutral safe pocket:** Twisting the humerus far away from resting neutral (like straight-ahead curls) leaves the upper-arm strap lagging behind by roughly two-thirds (`~65%`). Inside the calibrated neutral safe pocket, stationary bends stay honest with zero false pulls on desks or couches.
- **Four offline reference biases:** Triangulating four independent physical checks proved much of the old disagreement was actually desk-lock pinning, startup bias, high-G lag, and protraction bias inside our own offline yardstick.

Promoting the upgraded circular-HMM arm solver cut offline arm error roughly **80%**, and shipping **Live Arm v2** (with causal guards for circling, in-place gestures, and pre-sit holdoff, later upgraded to a clean non-overlapping **Circular-KF v3**) cut live arm error roughly **half** across the full corpus while keeping body tracking bit-for-bit untouched ([upper-arm physics story](results/research/UPPER_ARM_PHYSICS_AND_FOREARM_IMU_STORY_20261217.md)).

## Dec 18 - 19: Knock-kneed X-legs, 3D leg mounting, and a 2-hour reset-free dance

Right after fixing outer-shin visualizer flips, adding bilateral leg-mounting polish, and closing calibrated mounting creep/unwind (so live mounting holds steady when locked and unwinds cleanly when unsupported), real wear handed us another unmistakable eye test: in a fresh post-calibration session - and again the next day in a live dance - **both the live avatar and the offline reference drew the legs crossed inward like an X**, even when controllers sat physically on top of the knees.

Digging in revealed two matching blind spots:
- **Offline (`ref_v5` / `P8`):** Our offline reference had been locking leg pitch and roll to zero on every slot, and three chained 1D gates starved completely the moment a thigh carried roughly 9 degrees of initial roll. Replacing that with a full 3D `SO(3)` leg mounting solver (vector knee hinge, 3D flexion plane, bilateral calm standing gravity gauge, and per-tracker spin isolation) straightened the legs cleanly, matched held-out blind knee controllers, and kept zero-evidence sits rock solid - while keeping torso tilt strictly locked after proving free torso tilt fabricates fake S-spine dipoles ([3D leg mounting story](results/research/REFERENCE_REVISION_3D_MOUNTING_STORY_20261218.md)).
- **Live (`V4r`):** Live tracking only rotated thighs around room vertical, with no way to recover slow thigh tilt changes during wear. Our first attempt required both shins to look vertical together and stalled for huge stretches. The new **independent per-leg roll observer** checks each leg on its own across bending and straightening, requires repeated affirmative support, holds strictly on weak motion, and pairs with locked-lever knee acceleration checks (plus a raw packet filter that drops grossly corrupted non-unit orientation packets before they cause 40 to 120 degree snaps) ([thigh roll and unseeded replay](results/research/THIGH_ROLL_AND_UNSEEDED_REPLAY_20261219.md)).

Real wear validated it immediately: a 74-minute wear session and then an unbroken **2-hour reset-free dance** ran cleanly end-to-end with zero recorded resets and leg-roll recovery calmly holding off when no intervention was needed.

## Dec 20 - 21: Hardening for real users (50 Hz jitter, bursty drops, and the rightward turn)

Those real wear sessions also exposed two subtler calibration quirks that a single tidy lab test would never catch:

1. **`50 Hz` wireless sampling jitter and bursty packet drops:** A subtle height discrepancy between live setup and replay traced straight back to 40 Hz nearest-neighbor snapping and greedy representative-pose selection. Changing just the sampling phase on 50 Hz data could swap out enough descent-vs-ascent squat poses to swing eye height by over 3 cm. Stress testing also uncovered a nasty **pre-existing bursty packet-loss blowup** where dropped bursts tripled solver error and threw yaw wildly sideways. This release ships burst-drop gap bridging alongside derivative and stillness masking (keeping dropped gaps from turning into fake zero-slope or fake-still frames), completely eliminating those bursty packet-loss blowups. Smooth SLERP clean-resampling stays parked alongside greedy pose-cell clustering because both tripped a pre-existing two-valley cliff on edge-case chaos tests.
2. **The repeatable rightward Auto-Mount turn:** After clean dances, Nikki noticed Auto-Mount consistently settled a few degrees to the right. Our first theory blamed horizontal foot closure - and quickly died when freeing the other fit parameters moved Auto-Mounts *farther* right. Careful controlled tests separated headset gaze, room yaw, and bone mounting, and exposed the real culprit: a torso model assuming chest, waist, and hip all bend in one exact plane was pulling the lower torso right to reconcile real asymmetric bends. Relaxing the torso bend-plane model with careful regularization (`4 deg` prior, gated off on quarantined sensors) pulled Auto-Mount cleanly back in line while keeping held-out walking acceleration happier and preserving our 76/76 chaos suite. A companion bone-only freeze during calibrated Auto-Mount was caught by the full server suite failing against slightly mismatched default proportions, so it stays parked alongside SLERP and pose-cell clustering.

**Where release stands right now:** Shipped to `origin` (`alpha/v2` and `main`) after passing all 5 sharded `Model: "pro"` reviews plus hunk re-review (`APPROVE 0/0`), clean Tier-3 server build (`1,150/1,150` JUnit, `0` fail/err/skip), standalone soak (`13.104 / 15.340 us/tick`, `0.000000 mm` stretch), calibration eval (`21/21` real, `15/15` synth, `5/5` arms, `cv_prop_mean 3.731%`, `-Xmx128M` ballast `0.07 MB`), `12/12` user proportions, `27/27` CMU SIL, `187/187` Python tests, and the `48/48` (`18.61 hr`) continuous Normal + `Eq0` gate (`0` NaN, `0` lockups, `0` new flips on the `45/45` corpus, `405/405` continuous-curve cells unchanged). This release includes `V4r` independent leg-roll recovery with live `50 Hz` gap bridging, packet validity guards (`HID` and `UDP`), non-extended-knee offset and visualizer parity fixes, burst-drop gap bridging with derivative/stillness masking, gated torso bend-plane VarPro (`VP_b4`), and offline `ref_v5` / `P8` with dual-spin isolation (keeping SLERP clean-resampling, pose-cell clustering, and bone-only freeze parked).
