# When should SHARK finish a heading correction?

**16 December 2026.** On `023041`, the quiet observer accepted **zero** HIP measurements in 44 minutes. Yet a prototype cut the error after a kneel and a short sit by 3.3 degrees. The wearer had stopped moving with about 3.5 degrees of an earlier request still undelivered.

[SHARK now lets the avatar finish a limited part of that turn](https://github.com/nikki-uwu/SlimeVR-Server/commit/c6108798a66789a0c26bfa3b46d133047adb97da). The unresolved question is how much new drift accumulates while movement provides little heading information.

Nikki spotted the discrepancy in the Viewer and proposed the reversal and sliding-window tests. ChatGPT traced decisions and replayed alternatives. Gemini investigated the same mechanisms, reviewed the implementation and integrated the changes. This account continues the [neural experiments](../gyroscopic_bias_observer_research/Gemini/07_NEURAL_DRIFT_OBSERVER_RESEARCH_20261215.md) and [motion and stillness study](../gyroscopic_bias_observer_research/Gemini/08_UNIFIED_MOTION_STILLNESS_DRIFT_AND_AUDIT_20261216.md).

## What the comparison measures

The diagnostic baseline was `a9925535f`. [Equalize](../../tools/RefSeededReplayRunner.java) once at frame zero with canonical dimensions, reference mounting, strap geometry and initial heading. Keep subsequent resets. On matched frames, signed error is Stock minus reference plus delivered correction, wrapped at 180 degrees. Distinguish observation time, arrival and delivery.

A supported sample is valid with positive `obs_yaw` and uncertainty at most 6 degrees. This includes short bridges. The [offline reconstruction](../../tools/offline_pose_reconstructor.py) uses later motion. Observations around a gap constrain net change, with uncertainty, but cannot date each change inside it. Replaying a specific case requires the original private capture.

## The first release helped one long sit but missed the kneels

[Server a9925535f](https://github.com/nikki-uwu/SlimeVR-Server/commit/a9925535f960e7ff9c768eda83b2542ebd68a0d2) gave WAIST the torso gain rule and softened delivery of supported small corrections. The old seated estimator's 0.60 degree/min floor rejected false pulls but also suppressed persistent slow drift.

The new observer estimates a tracker-frame rate vector and the angle accumulated while the controller holds its last correction (HOLD). Gravity selects the yaw component. Joint covariance propagates its uncertainty into the angle, keeping entry error separate. Peers can veto shared turns in synchronized five-second blocks. The controller moves to the nearest point in the correction interval of 1.25 standard deviations.

The [control study](CONTROL_THEORY_HEADING_BIAS_RESEARCH.md) already described joint uncertainty. An [earlier five-state trial](STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md) bundled it with extra suppression and lost slow corrections. Separate tests of measurement, estimation and delivery revealed which part helped.

- **Long sit, `031027`.** At 2834 s, HIP improved from -23.99 to -13.30 degrees against the pre-release server. CHEST near 2838 s instead went from +23.37 to +23.95. Each tracker had different evidence.
- **Moving kneels, `023041`.** Of 535 complete HIP blocks, 532 failed motion checks, two resembled a shared turn and one awaited confirmation. In the short couch sit at 2425 s, four peers shared HIP's apparent +2 degrees/min turn. The next block was noisy and motion cleared it before confirmation. Most of the +7.26 degrees at 2422.84 s predated the sit.
- **WAIST, `232252` at 669 s.** Keeping the old seated estimator gave +8.87 degrees. Removing walking anchors gave +8.92. Removing quiet observations reproduced the new +14.64. Five early updates helped, but discarded samples kept renewing their lifetime. Refreshing only on actual updates gave +11.03.

### Could earlier movement predict what happened next?

The [VQF bias estimator](https://vqf.readthedocs.io/en/latest/ref_cpp_params.html) treats rest and motion differently. SHARK sees only the fused output. A world-yaw error can survive a tilt while its rate changes sign. Projecting one fixed chip vector into unseen postures performed worse than predicting zero in eight earlier cases.

Method B fitted fifteen minutes of joint-acceleration phase history. Omitting both kneels left HIP estimates near +1.1 degrees/min. Starting cold yielded +0.09 and +0.06. The Kotlin motion trial included entry uncertainty in its decision about new drift. Its 2.82-degree threshold suppressed 2.69 degrees of estimated change on the first kneel.

Across an unsupported gap and an 87-degree shin tilt, the fit misattributed thigh drift to the right shin (-2.37 degrees/min). Splitting the history at those gaps and fusing a qualified prior once at entry remain proposals.

For paired tests, rotate HIP orientation and world acceleration together after fusion. Freeze the original alignment. Change rate without jumping the angle. Subtract the unmodified run of the same build between matched endpoints.

| HIP perturbation on `023041` | Experimental response |
|---|---|
| Start +2 or +3 degrees/min at either kneel, 1993-2113 or 2287-2407 s | Both baseline and rate trial left the full extra 4 or 6 degrees. |
| Start +3 at 1387 s and continue | Fitting earlier accepted fast estimates removed 4.87 and 5.95 of the 6 degrees added per kneel. |
| Stop halfway through either kneel after that lead-in | An early combined angle-and-rate trial kept applying 2.44 and 2.97 extra degrees in the final minute. |
| Reverse to -3 halfway through | The same commands compounded the imposed 3 degrees, giving 5.44 and 5.97 degrees of net wrong-way change. |

When the switch happened at entry, the same command left +0.26 degrees at 2122 s for a stop and -6.19 for a reversal. The stop happened to cancel an inherited error. An offline 90-second HIP-WAIST and HIP-CHEST phase warning cut the extra pull on entry reversals from 4.87 to 0.79 and from 5.68 to 1.80 degrees. It was late for midpoint reversals, missed most stops and was blind to shared drift.

## Two places where useful information disappeared

### A correction that arrived late

After the first kneel the ordinary controller caught up with the experimental HIP correction. Then both held still, 0.16 degrees apart, as Stock minus reference rose by 0.99 degrees. That explains the second peak at 2265.725 s. The background observation for 2249.759 s arrived at 2265.505 s. A brief freshness interruption cost another 0.23 s. [Khosravian et al.](https://researchportalplus.anu.edu.au/en/publications/recursive-attitude-estimation-in-the-presence-of-multi-rate-and-m/) discuss delayed attitude measurements.

Horizontal movement was initially weak. At 2263 s HIP-CHEST correlation reached 0.946 with all 750 pairs present. The link scored 155.3 and could reach only 172.4 even with perfect alignment at that power. A per-link cutoff at 180 made the 135-180 gain range unreachable for HIP and WAIST. CHEST had a direct path. The rejected estimate suggested -23.77 degrees against -19.43 applied and -27.28 reference. The route through WAIST suggested -21.42.

Admitting coherent moderate torso evidence lowered the marked error by 0.78 degrees. The actual peak moved earlier and fell by only 0.41 over 2245-2270 s. The isolated fix kept full-strength leg admission and protected established background estimates.

### A correction that never finished

At 2286.72 s the HIP request was -26.37 degrees and the avatar had received -22.88. The request was retired just before the second kneel. Nikki proposed storing the destination and its uncertainty separately from the visible turn. [Command governors](https://merl.com/publications/docs/TR2016-102.pdf) address the separation between a requested target and admissible motion. The [qmt heading filter](https://qmt.readthedocs.io/en/latest/_modules/qmt/functions/heading_correction.html) provides a related example of rating relative heading estimates and tracking their rate separately.

The HIP-only trial retained 3.17 degrees without predicting a rate. At 2440.505 s, error fell from +7.78 to +4.46 degrees. Applying the same rule to the legs at 1601 s on `004611` improved left shin from -21.84 to -12.59 but worsened right thigh from -1.83 to -9.53. Both scored highly. The final thigh request lacked background support and its residual later changed sign.

Both estimators reuse sensor data. [Abu Bakr and Lee](https://www.mdpi.com/1424-8220/17/11/2472) explain the overconfidence risk. Requiring agreement on the latest eligible event protected the thigh while retaining most of the shin gain. It still cost 2.49 degrees on `230708` right shin. Requiring consecutive background confirmations everywhere sacrificed nearly all other gains.

## What shipped after review

ChatGPT reconstructed Gemini's conservative handoff on Spark and matched the eight pilot results. In wider testing on `231106`, a single fit from 0.25 s after reset pulled HIP and shin the wrong way. Requiring confirmation removed the failure. A synthetic HIP outage also falsely triggered sitting.

In `c6108798a` Gemini hardened the [fast observer](https://github.com/nikki-uwu/SlimeVR-Server/blob/c6108798a66789a0c26bfa3b46d133047adb97da/server/core/src/main/java/dev/slimevr/tracking/processor/ik/Svf4FastObserver.kt) and [actuator](https://github.com/nikki-uwu/SlimeVR-Server/blob/c6108798a66789a0c26bfa3b46d133047adb97da/server/core/src/main/java/dev/slimevr/tracking/processor/ik/HeadingActuator.kt) after the wider replay.

- Use tapered information consistently in the fit. Partial torso evidence can assist movement but cannot authorize a stored destination alone.
- Require background support. After a reset, accept corroboration by a full fast fit or by two distinct direct background observations pointing the same way, less than ten degrees apart. Track the first direction and clear pending confirmation on conflict.
- At entry require fresh HIP and CHEST, a goal at most 20 s old and over 0.5 degrees remaining. Check sideways gaze against both online and displayed CHEST. Protect existing corrections larger than 0.5 degrees against unwinding. Leave legs a margin of 1.25 aged standard deviations.
- Limit delivery to 0.15 degrees/s. Quiet correction takes priority. Count only movement delivered after torso limits, separately from quiet drift and mounting feedback.

The [continuous gate](../../tools/continuous_curve_eval.py) time-weights native data within eligible slots, then averages recording-slot means across 43 recordings. Its uncertainty masks are broader than the diagnostic cutoff. Each value links to the frozen baseline.

| Server | Normal mean absolute error | Equalized mean absolute error |
|---|---:|---:|
| Before both releases | [6.9937 deg](https://github.com/nikki-uwu/SHARK/blob/0e5efad39abb10b87d019546ffc0ef89592e0a35/etalon/baseline_shark_v2.json) | [2.1029 deg](https://github.com/nikki-uwu/SHARK/blob/0e5efad39abb10b87d019546ffc0ef89592e0a35/etalon/baseline_shark_v2_eq0.json) |
| Movement and quiet observer, `a9925535f` | [6.9646 deg](https://github.com/nikki-uwu/SHARK/blob/52d2b99fe0d01ee3adb3225839c0257c3ac523bd/etalon/baseline_shark_v2.json) | [2.0724 deg](https://github.com/nikki-uwu/SHARK/blob/52d2b99fe0d01ee3adb3225839c0257c3ac523bd/etalon/baseline_shark_v2_eq0.json) |
| Torso admission and carry, `c6108798a` | [6.9585 deg](https://github.com/nikki-uwu/SHARK/blob/aa22bc08b5898c3598c9cef19c34c82425ac7043/etalon/baseline_shark_v2.json) | [2.0703 deg](https://github.com/nikki-uwu/SHARK/blob/aa22bc08b5898c3598c9cef19c34c82425ac7043/etalon/baseline_shark_v2_eq0.json) |

The first row, frozen on `c022b153c`, was unchanged by `c9c2a4aef`. Against `a9925535f`, the pre-review build improved 136 of 161,806 supported one-second samples by at least one degree. None worsened that much. Of those gains, 117 came from the eight development recordings. The worst supported native setback was 0.69 degrees on `231106` CHEST during reacquisition.

The final implementation reproduced the Spark build's Equalize gate flags. Six concerned movement during HOLD or gaze and time near a zero target. One more concerned a WAIST excursion on `232252`. Time above ten degrees fell from 86.05 to 77.87 s. A brief improvement split a recovery event and the scorer classified the last 14.3 s as a separate clean excursion. Refreezing the baseline preserved these trade-offs.

Continuity tests now separate delivery of a confirmed angle from quiet-only movement. An old swivel fixture drove the headset sixty times too fast. `QuietMotionUnitsTest` checks matched slow rotation and bias stopping. A separate +5 to -5 degrees/min reversal after 300 s produced 3.515 degrees of further wrong-way travel on both baseline and candidate. That [open failure](../../BACKLOG.md) is outside the passing suite.

## The straight line on the long CHEST recording

At 1980 s on `032604`, the Viewer showed +9.71 degrees. The displayed +0.54 degrees/min came from projecting a rate last updated at 610 s. Its authority had expired. Only three updates survived between the first two taps and four between the next two. The quiet controller delivered zero.

After removing reset coordinates and fitted attachment corrections, the reference followed a nearly straight +0.38 degrees/min line for 56 minutes. The last strong observation at 404.50 s bridged to 407.50 s. Support resumed at 3772.22 s. At the cursor the estimated uncertainty was 15.38 degrees. From the first to third tap, unreset CHEST changed by about 18 degrees relative to the headset, close to the reference's 19 **if the tap poses were alike**. This checks total drift only.

Nikki proposed shifting a bank of ramp fits every 15 s, akin to [Rubiola et al.'s phase-slope estimator](https://arxiv.org/abs/1506.05009). Sum the world-vertical components of successive shortest quaternion rotations and fit a line by time-weighted least squares. For quiet fits, merge overlapping five-second intervals sampled each second (acceleration RMS under 0.30 m/s^2, vertical and transverse rate limits 0.9 and 1.2 degrees/s) and average individual bout slopes by duration. Each bout has its own intercept.

- At 1980 s, the 60, 120 and 180 s slopes were -6.78, -6.10 and -4.93 degrees/min. Quiet-only fits gave +3.27, +3.22 and +2.15. Disjoint 90 s halves disagreed (-0.42 and +3.95). At 3765 s all three window lengths reused the same 13 quiet seconds.
- When all slopes agree in sign, oppose the 180 s rate for the next 15 s, capped at 2.5 degrees/min. A stricter variant requires both halves to agree with at least ten quiet seconds each. At the return after the second tap, signed errors in degrees were +9.73 for baseline, +6.87 for simple agreement, +8.20 for strict agreement and +8.73 for cancelling completed quiet blocks. Shifting only the block origin moved the latter correction from -1.34 to +2.24 degrees.
- Gemini's relative variants confounded head turns or missed shared drift. Revisiting a familiar headset pose cannot exclude a chair pivot. A quiet lock cancelled both drift and an equivalent real slow turn. [Wahlstrom et al.](https://arxiv.org/abs/1903.07929) motivate testing the stationary hypothesis separately from estimating a rate conditional on it.

## Can ordinary seated movement supply a heading observation?

Pelvis shifts and spine curvature defeated the slow-lean fit to headset displacement. Instead we compared **horizontal acceleration at the neck** computed from the headset and chest, each with its own sensor-to-neck offset. This permits independent head turns. [Kok et al.](https://arxiv.org/abs/2102.02675) explain why motion geometry matters. Relative observability alone cannot establish room yaw.

Gemini screened `032604`, `031027`, `232252` and `023041`. Only 96 of 584 ten-second windows qualified. This used offline mounting and a whole-recording lever estimate.

ChatGPT then tested an offline overlay on Spark using only initial reference geometry, without posture labels. Filter both signals causally at 3 Hz. At 25 Hz require 175 valid samples per disjoint ten seconds, 12 with both accelerations at least 0.25 m/s^2, cross-power at least 25 and correlation at least 0.85. After the window closes, correct half the excess over three degrees, capped at five degrees per event and 0.15 degrees/s. Matching server motion consumes the offset, opposing motion cancels pending delivery and resets clear it. Feedback into the live solver remains untested.

At supported returns CHEST went from +9.729 to +3.435 degrees on `032604` and +23.858 to +17.385 on `031027`. The latter relied heavily on one late observation and missed an added positive ten-degree disturbance. On `065729` one return worsened by 0.50 degrees. The long lying interval produced no usable observations and neither sign of added yaw was recovered. This approach remains experimental.

### A separate reset-free recording

The 55-minute `174741` session followed setup `174504` on 16 December. This reset-free case used `a9925535f`, outside the frozen 43. Deliberate WAIST handling at 810.7-840.8 s produced over 35 degrees of movement relative to HIP. No new quiet update was accepted there. The offline fit allowed a local attachment change. Neither permanent slip nor a causal link to the later overshoot was established.

Compare median reference corrections on frames with positive observation weight at 440-478 and 1820-1960 s with the Equalize quiet-angle change five seconds inside each end of the 479-1812 s couch sit. Both columns give signed world-Y corrections. The spans differ, so this checks approximate direction and magnitude only.

| Tracker | Quiet correction | Change inferred from surrounding movement |
|---|---:|---:|
| HIP | -4.14 deg | -4.76 deg |
| Right thigh | -4.67 deg | -4.12 deg |
| WAIST | +5.96 deg | +0.55 deg |
| CHEST | +5.00 deg | -0.96 deg |

During the kneel at 2097-2579 s no slot received quiet correction. Gemini's acceleration screen accepted only five of 230 windows here. During a separate mirror check in Normal replay, left thigh and shin heading errors were just 1-2 degrees. Including mounting offsets put estimated upright yaw discrepancies near 9 and 12 degrees.

A rigidly co-mounted optical controller could show when drift accumulates while the wearer talks, turns or reclines. The recorder already stores controller orientation. Check for tracking freezes, relative movement of the two devices and playspace recenters before treating it as independent evidence.
