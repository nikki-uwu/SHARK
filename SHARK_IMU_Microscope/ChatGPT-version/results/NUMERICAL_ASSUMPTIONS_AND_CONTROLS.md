# Numerical assumptions and controls

SHARK IMU microscope · ChatGPT edition · December 2026

[Complete handbook](../SHARK_IMU_MICROSCOPE.md) · [Method and test ledger](METHOD_AND_TEST_LEDGER.md) · [Operator procedure](OPERATOR_PROCEDURE.md)

The following tables collect the fixed values that affect the interpretation. The first group distinguishes the offline reference, Auto-Mount and Proportions. The second covers this study’s choices. Some values are measured or calibrated inputs, others are defaults, assumptions, weights or gates. They have different consequences.


## What the three implementations assume

**Auto-Mount and Proportions already use stationary-foot evidence.** Both favor small horizontal motion during likely support. When both legs are present they compare a weighted average of the two predicted sole heights with one floor. With equal support, one side 2 cm high and the other 2 cm low gives zero error in that height term. The offline reference uses stance to judge observations and a moving skeleton to correct integrated positions. It does not keep two fixed ankle sites through a verified bend.

The 17 captures have nine IMUs and no foot trackers. None measures sole contact, heel height or load directly. The following source review uses SHARK `79715cf` and companion server `82cbc6d84`. Python paths are under `tools/`. Kotlin paths are under `server/core/src/main/java/dev/slimevr/tracking/processor/ik/` unless noted. **Ref** below means `offline_pose_reconstructor.py`.

### What actually enters the solve

| Path | Evidence and consequence | Source |
|---|---|---|
| Reference mounting | Bilateral calm upright posture helps establish tilt. Torso lean evidence includes a planted score based on shin uprightness, symmetry and a proxy vertical drop using **42 cm thigh and 51 cm shin**. Left-right drop disagreement fades that score from 4 to 9 cm. Walking uses separate progression and gait evidence. The two proxy lengths are used only for the score. | `offline_leg_mount_3d.py:1274-1324`, Ref 4091-4156, 4205-4354 |
| Reference motion and floor | Forward and backward integration uses a 0.5 s velocity time constant. The position called `landed` is drawn toward the moving forward-kinematic tracker position. That estimate can influence the two-link leg repair. The spine damper uses headset drop and knee bend. Upright foot heights inform posture and the exported floor estimate, including a fifth-percentile statistic. None of these supplies a stationary room position for the foot. | Ref 2884-2906, 2991-3029, 6807-6824, 6902-6924, 7498-7531, 7713-7724, 7817-7822. `forensic_reconstruct.py:284-300,519-548` |
| Both calibration modes | Shared preprocessing scores each side from a 0.18 s window of shin acceleration and angular speed, uprightness and validity. The acceleration scale is 1.15 m/s². The speed penalty starts above 0.85 rad/s with a 1.45 rad/s scale. Either side above 0.18 can qualify a lower-body row. The opening anchor is retained. The initial 24 by 24 leg heading search already uses side-specific support. | `CalibBatch.kt:64-88`, `UnifiedCalibrationSolver.kt:759-841`, `CalibCoresets.kt:416-461,729-852,1491-1546`, `CalibStage1Init.kt:463-508,687-745` |
| Horizontal support, R2 | For each side the solver estimates a moving horizontal anchor and penalizes both ankle-to-anchor separation and motion between successive anchors. The transition variance increases with movement, rocking, turns, outages and recording breaks. A deeply bent but quiet shin can retain support. Walking can keep a strong support leg while releasing the swinging leg. The base horizontal scale with waist is 1.6 cm. | `CalibCoresets.kt:823-852,923-1009`, `CalibMapResiduals.kt:1081-1118,1188-1195,2342-2359` |
| Height, R3 | At each selected time the left fraction is left support divided by total support. The corresponding sole-height average is scored against one estimated floor. If only one leg exists, its own height is scored. The 1.3 cm base scale increases with vertical speed. Hip roll can reduce weight. A 12 ms factor increases motion uncertainty without shifting timestamps. | `CalibMapResiduals.kt:1081-1118,1197-1207,1878-1894,2230-2239,2343` |
| Other motion | R5 matches acceleration transported to shared joints. R6 adds a knee hinge term and can add a separate foot term for physical foot trackers. A swing can therefore inform alignment without being treated as planted. The exported foot-slide score summarizes residuals. | `CalibMapResiduals.kt:750-778,2361-2388,3097-3102`, `CalibMapExport.kt:1911-1924` |

**Measured influence in saved Auto-Mount refits.** The instrumented baseline and original output JSON were byte-identical for each of the 17 captures. The saved lower-body selection contained 6,024 rows in labeled bends and 9,654 in travel. Those counts describe selected times, without establishing how much weight each foot received. For 062741 there were 424 and 604 rows respectively. Removing only the final R2 terms moved the fitted body heading by a median absolute **2.30 degrees** across files. The initial stance-based search remained active.

| Fitted body relative to quiet headset, right positive | Original | Without R2 | Without R3 |
|---|---:|---:|---:|
| 062741 | +2.73 | +4.94 | +2.49 |
| 011126 | +1.71 | +1.44 | unavailable |
| 072519 | +5.57 | +3.83 | +6.48 |

Both terms change the reported fit. The effects run in different directions. Proximity to gaze cannot establish correct body heading. The probes cover Auto-Mount. The Proportions conclusion above follows its shared code path. `assumptions/contacts.py` reproduces `contacts.csv` from the saved `scope17/probe` outputs, model window metadata and `joint22/am/effects.csv`. The intervention is recorded in `joint22/am/instrument.py:45-47`.

### Which dimensions and settings are fixed

| Quantity | Origin and practical effect | Source |
|---|---|---|
| Profile | Nikki's saved thigh is 41.45 cm and lower leg including ankle height is 49.49 cm. The 4 cm hip link and 25.74 cm hip span are assumptions. Shoulder width 32.82 cm was weakly observed. Hand and foot offsets are defaults. One shared length per segment type applies bilaterally. Separate poses and attachments can still differ. | `etalon/user_proportions.json:26-90`, `UnifiedCalibrationSolver.kt:54-67` |
| Auto-Mount | The initial search uses a nominal 1.62 m scale and 41.31 cm thigh and shin even with a calibrated profile. The calibrated final solve freezes the 13 internal dimensions. The lower leg is split by a **12.5% ankle-height rule**, giving 43.304 cm rotating shin and 6.186 cm vertical height. An uncalibrated fixed-length request can fit dimensions internally and restore the input on export. | `CalibStage1Init.kt:657-667`, `UnifiedCalibrationSolver.kt:508-526`, `CalibMapResiduals.kt:1418-1426,1532-1534`, `CalibMapOptimizer.kt:745-760`, `CalibMapExport.kt:1649-1656` |
| Proportions | The solver can vary both lengths. Internal bounds are 20-60 cm thigh, 20-58 cm shin and 2.5-10 cm ankle height. Generic ratio priors use 26%, 26% and 3.85% of a common scale. Export recombines shin and ankle. The first solve estimates floor with a weak 3 m prior. Proportions can then pull toward the supplied floor when standing height is 0.8-2.3 m and the discrepancy score is below 2.5 with usable covariance. Auto-Mount skips this last tie. | `CalibMapResiduals.kt:1133-1139,1371-1376,1482-1489,2986`, `CalibMapExport.kt:1575-1636,1663-1689` |
| Foot point | The deployed skeleton puts the lower endpoint 5 cm back and the next foot endpoint 5 cm forward. Those offsets cancel in depth if both share orientation. They do not measure heel length. The calibration residual uses the rotating shin plus a vertical ankle height with **no** foot shift. The microscope's 42 + 7.49 cm split is a research convention. The alternate 43.304 + 6.186 cm comparison changes the split while retaining 49.49 cm overall. | `../config/SkeletonConfigManager.kt:243-254`, Ref 2465-2472, `CalibMapResiduals.kt:2335-2345`, `fixed/body/rig.py:38-49`, `fixed/body/solve.py:95-104` |
| Torso and yaw | The hip rotates its own 4 cm link. Calibration uses a 61.54% chest share plus a fitted split correction and pitch corrections from the spine model. On continuous captures Auto-Mount softly ties individual leg stance yaw to hip yaw at 0.15 rad. The Proportions mounting polish instead ties the pair's mean to the hip so opposite toe-out can cancel. | `CalibMapResiduals.kt:1317-1335,2175-2222,3042-3057`, `CalibMapExport.kt:1857-1880,1968-1974`, Ref 2460-2468 |
| Levers and display | Calibration can export a different effective vector at each incident joint. Export limits include an 11 cm shin radius and 44 cm vector norm. A displayed center can be projected or clamped toward the board normal. Keep these separate from an estimated skin position. | `CalibMapExport.kt:571-643,1985`, `IkStatusSnapshotBuilder.kt:578-647` |
| Arm reach | For a wrist target R4 uses forearm length. For an unprojected controller it uses the hypotenuse of forearm plus hand Z and hand Y, **41.59 cm** at the profile defaults. This is a soft distance term. The acceleration channel can use a separate 3D vector. A calibrated grip export requires sufficient bent-arm observations and accepts distances between 20 and 55 cm. Arm elevation scale is fixed at 1 in Auto-Mount and can range from 0.91 to 1.04 in Proportions. | `CalibArmWristInit.kt:1018-1046,1107`, `CalibMapResiduals.kt:872-874,1861-1867,2406-2438,2468-2478`, `CalibMapExport.kt:225-249,272,345-352` |
| Reference arms | The scalar controller prior starts at forearm plus 9.5 cm, or 37.94 cm. A common distance is estimated from suitable bends. The later controller estimator first fits a vertical lever, then refines in 3D with limits of forearm minus 2 through forearm plus 14.5 cm for this profile. | Ref 4895-4910, 5242-5283, 7561-7590. `arm_hmm_v4_4.py:378-385,431-446,503-504,998-1000,1138-1145` |
| Signal selection | Calibration uses a 40 Hz working grid, shortest-arc interpolation and masks for gaps. The 0.15 s bridge allowance protects filter continuity while retaining observation flags. R5 uses 3.5 Hz, strap refinement two 4.2 Hz passes, and controller acceleration 1.5 Hz. Lower and head candidates above 2,400 are subsampled. R5 and each arm use representative sets near 180 and 160 respectively. Angle and drift bounds constrain weak motion. | `CalibPreprocess.kt:575-635,1805-1808,2397,3035`, `CalibCoresets.kt:416-432,1614,1790-1803,2013`, `UnifiedCalibrationSolver.kt:111-151`, `CalibMapResiduals.kt:1139-1179` |

### How the Gemini comparison changes the interpretation

- **Shin geometry.** In Gemini's `stage2/run_stage2_legs.py:371-415` the vertical case fixes 42 cm up. Its 5 cm case keeps 42 cm up, adds 5 cm forward and frees lateral position. This increases the length to at least 42.30 cm. Its free case estimates individual ankle and knee endpoints for each leg without fixing their separation. The reported lateral components use a common bend-derived forward convention. Rotate the endpoints into the optical room before comparing room width. These experiments show that the extra freedom helps. They cannot establish 13 cm of anatomical knee spread or assign 5 cm of the discrepancy to the skeleton setting.
- **Heading.** Lines 797-850 rotate the thighs relative to the hip and the shins relative to the thighs. The script explicitly records common yaw invariance. A minimum at zero supports internal alignment under those fitted levers. A common rotation preserves the lengths of those residuals, so this test cannot establish absolute room heading or zero drift.
- **Controller distance.** Gemini's `stage1/w2_arm/run_stage1_w2_arm.py:43-50` uses forearm plus 13.5 cm, or 41.94 cm. This matches the live `BackgroundArmV2.kt:549-563` fallback when learned grip history is unavailable. Gemini's next fit uses a forearm plus 8 cm prior with soft penalties outside 25-50 cm (`stage2/run_stage2_arms_torso_all18.py:432-460`). Each answers a different question from the calibrated R4 reach above. A controller-derived elbow can also absorb arm or wrist errors, so a curve crossing its own reconstructed origin cannot measure shoulder slide independently.

The project backlog records the open question under `Independent foot contacts during no-step bends`. Test whether giving each credible support its own site and height residual against a common floor improves predictions on a different gesture. Preserve real roll, slip, heel lift and steps. The offline reconstruction settings describe the separate analysis choices used for the numerical comparisons.

## Contact evidence by recording

The counts describe lower-body rows selected during the labeled motion. A selected row does not establish support on either foot. Headings are fitted body yaw in degrees right of the quiet headset. Each removal reruns the final optimization. The initial search still uses stance. A dash means that the intervention was unavailable. The two R3 measurements cannot support a frequency claim across all 17 recordings.

| File | Bend rows | Travel rows | AM body | Remove R2 | Remove R3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 133451 | 272 | 443 | −1.04 | +6.68 | — |
| 140054 | 440 | 737 | −1.00 | +3.04 | — |
| 051622 | 426 | 417 | +4.43 | +6.86 | — |
| 073346 | 202 | 819 | +2.18 | +4.48 | — |
| 091304 | 428 | 574 | +3.35 | +4.62 | — |
| 040657 | 443 | 617 | −0.81 | +0.93 | — |
| 075400 | 418 | 367 | +2.45 | +1.72 | — |
| 052646 | 479 | 553 | +0.77 | +0.98 | — |
| 055348 | 446 | 537 | −0.94 | +2.44 | — |
| 064238 | 264 | 623 | −2.04 | +0.98 | — |
| 064538 | 220 | 504 | −0.39 | +2.58 | — |
| 074143 | 242 | 607 | +0.60 | +3.02 | — |
| 011126 | 470 | 839 | +1.71 | +1.44 | — |
| 043807 | 232 | 402 | +2.86 | +0.38 | — |
| 043928 | 404 | 665 | +2.71 | +2.14 | — |
| 062741 | 424 | 604 | +2.73 | +4.94 | +2.49 |
| 072519 | 214 | 346 | +5.57 | +3.83 | +6.48 |

Across the 17 replays, removing R2 shifts the fitted angle right in 12 and left in five. The largest absolute change is 7.72° on 133451. The paired measurements show that contact evidence is active. How much to trust a particular inferred site remains a separate question.

**Revisit the implementation choices in groups.** For support, retain the original side-specific weights and compare individual height errors with their weighted mean. For dimensions, identify which values were measured, fitted weakly or defaulted before changing any of them. For the grip, compare the effective elbow-to-optical-origin vector with the fallback distance and wrist-target distance separately. For a gate, count the clean motion it excludes. Keep the same recording and masks while measuring the effect.

## Offline reconstruction settings

These are choices of the recording study. The implementation table above identifies runtime defaults separately. A fixed length defines the body model. A hard constraint pins a fitted quantity. A prior penalizes departures but can yield to data. A gate selects samples. A check tests an alternative while leaving the reported estimate intact. Keep each kind separate when changing an assumption.

### Body measurements and placement

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Wear interval | One 3D center and one board-to-bone rotation for each of nine sensors per recording. Hard. | Nikki’s requested test. Room alignment, movement and pose residuals may vary. | Compare phase-specific estimates and repeat after excluding an entire gesture. Keep a second estimate diagnostic unless a physical reattachment is established. |
| Segment geometry | 37.92 cm chest, 19.52 waist, 4.00 hip, 25.74 socket span and 41.45 thigh. Fixed profile. | Canonical Nikki profile, held identical in matched trials. Use the hip rotation for the 4 cm link. | Audit origins and endpoint convention. Joint residuals cannot measure the same imposed lengths independently. |
| Pivot and floor | 49.49 cm knee-to-floor split into a 42 cm rotating shank and a 7.49 cm vertical link in a plant. One height for both soles. | The total is fixed profile geometry. The split is a research convention. The inferred pivot differs from the shoe point and grid zero. | Compare both opening sites fixed, only height fixed, and a shared estimated height. Use the 42 cm link in the primary tests and the alternate split only in its identified comparison. |
| Wear information | 3 cm outside, 1.5 cm forward with a 3.5 cm soft scale. Inward and rearward disallowed. | Nikki supplied directions. The analyst chose the targets and sign bounds. | Remove targets and signs together. Check the lid projection in raw sensor axes. Mark boundary values. |
| Head and sockets | Neck 8.04 cm down and 12.65 cm back from the optical point, rotated by the headset. Shoulder centers ±16.41 cm across chest, 10.84 cm down. Hip sockets ±12.87 cm. Fixed in the main fit. | Profile geometry. The shoulder span is weakly observed. Gaze is free to rotate relative to the chest. | Compare rigid head, rotating offset and free two-lever neck models. Check shoulder movement alternatives without resizing the upper arm. |
| Upright reference | Per-file quiet stand, then gravity and functional axes. Arms use a separate 2.00–3.80 s stand in 140054. Low hold within 5 cm of the deepest head position in a verified bend. | Manually checked intervals. A level head does not establish a vertical trunk. A forward bend can include sideways motion. | Compare down, low, rise and return. Change the standing window. Do not assign an upright arm using the torso mask alone. |

### Input clocks and validity

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Measurement and timing | 100 Hz study grid, native timestamps retained, shortest-arc spherical rotation interpolation. Per-file optical shifts in the case records use optical time `t + shift`. | Analytical grid, separate from the server’s 40 Hz calibration grid. Changes of value identify repeated samples. | Repeat at native times. Sweep approximately −80 to +80 ms in 5 ms increments, fitting the levers at each shift on common times. Use the same candidate on another gesture. |
| Validity masks | IMU disconnect or age over 50 ms, roughly 0.5 s margins. Optical age or pause, 1 s margins. Per-sample jumps over 5 cm, 8° headset or 12° hand, 1.25 s margins. | Study gates sized for these recordings. The recorded age is a general update age. A repeated packet can still look fresh. | Count changed position, acceleration and rotation independently. Preserve rejected points in the raw plot. For another device re-estimate cadence before reusing thresholds. |
| Explicit exclusions | 051622 right shin masked at 22.50–23.70 s. Fill only 23.04–23.13 s for filtering. Exclude optical observations in 072519 at 19.70–22.70 s. Its optical correction changes from −50 ms to 0 at 21.36 s. | Trace-specific repairs. The simultaneous optical jump follows the diagonal reach. Filling avoids filter leakage but creates no measurement. | Widen each margin or interpolate on a diagnostic copy. Inspect the 064538 left controller around 17 s independently. |
| Frequency matching | Third-order Butterworth forward and backward. 3.5 Hz body, 2.5 Hz initial shoulder, 1.5 Hz arm and grip. Centered gradients 10 ms apart. Initial lever margins 0.72 s IMU, 0.75 s head, 1.30 s elbow. | Study filters chosen from prior SHARK checks. Double differentiation amplifies fast wrist motion, packet steps and impact vibration. | Recheck 1.5–5 Hz. Compare measured and modeled traces with the same operator, then use an independent differentiation method. The native arm audit also used a 200 Hz grid and 0.80 s squared-Hann integration. |

### Starting pose and alignment

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Initial axis selection | Knee angular rate smoothed at 4.2 Hz. Examine 20–50° of flexion, relative speed above 35°/s, separately from extension and deep loading. Seed shin position at 2.4 Hz. | Functional motion selection for the initial frame. A hinge weakly constrains translation parallel to its axis. | Use both sensor directions, raw gravity and the next bend. Repeat the seed at 1.8 and 3.0 Hz and the new pivot fit at 3.5 Hz. |
| Initial alignment | First search full-circle relative yaw, then ±65° around each branch at 0.5° spacing. Joint 36-parameter initialization keeps the full-file reference history. | Numerical search. An end-of-grid optimum needs branch expansion. The final body calculation inherits drift history. | Refit endpoint vectors at each trial. Compare the independent nine-turn test and common body rotations of −9° to +9° in 3° steps. Check both optical anchors and walking halves. |
| Initial subsampling | Knee-plane terms every fifth eligible frame, ski position every sixth, quiet standing every thirteenth and hand reach every eighth. Controller speed above 4.5 m/s uses 255- and 151-sample windows. | Initial calculation only. Acceleration retains all eligible pair data. Expanded early ski-position checks remove 0.17 s beside shank acceleration above 1.8 m/s². | Count retained motion by term. Compare with full native recomputation. Never infer that a missing residual removes a whole gesture. |
| Initial residual scales | Neck, spine, leg, shoulder, elbow 0.038, 0.060, 0.095, 0.070, 0.140 m/s². Socket 5/4/3 cm, shoulder 6/4/4. Shaft 3 cm, reach 6 cm, ski 3 cm. | Initial-fit weights. These are working scales for comparing inputs in different units. | Refit with the cue removed and with stronger scaling. The initial fit procedure lists angular scales and the version ledger lists the earlier variants. |

### Constraints and weighting

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Exact ski contact | Two constant 3D sites sharing vertical level from stand through the last bend plus 0.12 s. Release 040657 at 5.85–8.90 s and 075400 at 10.50–11.55 s. | Study constraint on a verified no-step sequence. An interrupted interval assumes the wearer returns to the same sites. | Inspect raw angular rates and held-out shin acceleration on both sides. A real step needs fresh sites. Compare fixes on each side with a model that permits rock or heel lift. |
| Initial site and support prior | Standing mean of knee minus 42 cm along shin up. Site scale 1.5 cm weighted by 0.08 times locked samples. Walking support 1.1 cm horizontally and 2 cm vertically, separate horizontal location per step. | Revision 3 assumption. The inferred floor can differ from optical room zero. Position is an integration constant. | Fix the previous sites, remove the prior, keep only the previous height and re-estimate both sites. Try removing all walking support terms. |
| Full pose weights | Rotation scale 1.5° hip, waist and thighs, 1.35° chest, 1° shins. Head position 3 mm. Amplitude, first and second sample differences weighted 1, 12, 18. | Regularization. A fixed board mount can still have an explicit measured-versus-reconstructed angular discrepancy. | Restore measured head or angles separately and compare a common re-fit of both methods. Check peak as well as mean departures. |
| Board acceleration scales | Stand and ski 0.15 hip, 0.18 waist and chest, 0.23 thighs, 0.09 shins. Elsewhere 0.30 torso, 0.42 thighs, 0.52 shins. Shoulder cue 0.30 m/s². | The trajectory fit allows more unexplained movement in fast gait. | Remove both shin accelerometers including support on held-out steps. Refresh the arm-to-shoulder observation and repeat without it. |
| Static refit | Skip margins of 0.75 s and terms below 15 samples. Equal squared weight to ski and travel, 0.25 to remaining movement. Direct and joint RMS floors 0.10/0.12 m/s² in ski and 0.22 elsewhere. Pivot 0.065 m/s² with squared weight 3. | Avoid long, quiet stretches dominating short useful evidence. The pose procedure gives the separate guided-path scales. | Test isolated motions and remove the pivot equation. Check the same sensor against both joints. |
| Static priors | Position 3.5 cm torso and thighs. Shin center prior on axis with 9/4/9 cm scales, retaining initial height. Rotation increment 3/5/3°. Pose agreement 1.5/2/1.5°. | Analyst choices. The wear-information term above is additional. | Widen the priors tenfold, then compare alternating one-second blocks, bends and travel, preserving the same trajectories. |
| Iteration and convergence | Up to six attachment updates and seven trajectory evaluations. Stop early only if the next proposal is below 0.03° and 0.07 mm. | Computational limit. All 17 primary fits reached the pass cap. | Report the remaining proposed step and alternative-start response. Recheck exact lengths and actual contact after nonlinear rotation updates. |

### Walking and inverse knee tests

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Walking support gate | 60 ms shank increment, 15 ms smoothing, below 50°/s for at least 0.20 s, median acceleration at most 1.5 m/s², opposite shank at least 50°/s. | Motion-derived support candidates. The initial comparison kept three or more eligible 50 ms samples. The later pose fit requires four valid 100 Hz samples. | Vary quiet margins and exclude overlaps. In 074143 only the opposite side gets extra soft support at 35.88–36.16 s and 37.00–37.22 s. |
| Swing and transfer gate | Swing starts above 55°/s with peak above 85°/s, bridging gaps under 0.17 s. Onset of disagreement uses a 13-sample RMS difference over 0.50 m/s² sustained for 0.12 s. | These are event markers. Contact time is inferred. | Sweep the onset criterion from 0.25 to 0.75. Split walking at its valid-time midpoint, using 0.20 s guards for the direction-transfer trials. Try both training directions. |
| Direct knee controls | 42 cm pivot-to-knee sphere and 41.45 cm thigh. 062741 velocity anchors use slow intervals. The separate integrated route uses 15 samples per slope, 2 cm radius scale and 6 cm horizontal increment scale. | Exact distances in the connected fit. The route that withholds the thigh direction uses the fixed radius as a soft target. | Shift velocity checks by 50 ms. Use 3 or 12 cm horizontal scales, vary height by 1 cm, then release it. Compare ±0.12, ±0.25 and ±0.35 s displacement differences against triangular integrals. |

### Arm and controller geometry

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Upper-arm geometry | Shoulder drop 10.84 cm, width 32.82 cm. Arm 31.43 cm, forearm 28.44 cm. Profile hand offset norm 13.46 cm from 3.5 and 13 cm components. | Locked body geometry. The hand offset is a default. One constant grip in controller axes uses forearm length ± hand allowance. | Vary the reach allowance by 2 and 4 cm only as a control. Compare actual elbow position and predicted acceleration before interpreting a thin plane. |
| Arm fit scales | Shoulder acceleration 0.15 m/s², elbow 0.45, controller closure 5 cm, hanging direction 3°. Three combined refinements. | Fits the upper arm and grip on the shared torso. The matched AM comparison estimates a separate grip from the opposite movement class, capped at 41.903 cm. | Relax hanging direction to 12° or effectively remove it. Compare missing elbow acceleration, opposite movement, ±2 cm shoulder shifts and a different hinge calibration. |
| Arm pose tests | Hinge plane from the first bend except the 24.40–26.14 s curl on 074143. Compare 70–110° bends with below 45°. Ideal plane rolls sampled every 0.25°. | The elbow-to-grip ray is a proxy for flexion. Tight width penalties of 0.5 cm and softer 2 cm apply only in the alternative fits. | Change the training gesture. Compare width and both optical origins. Report the 0.062 cm maximum half-grid wrist-motion allowance when claiming a lower bound. |
| Arm timing and motion tests | Native comparison ±40 ms at 5 ms spacing, paired near 90° within 3°. Extra motion screening above 35°/s total, split at 20°/s unexplained and 3.5 Hz smoothing. | These diagnostics test timing and extra angular motion. They cannot establish wrist lock. | Run timing separately for optical translation and rotation. Examine opening and closing, controller off-axis geometry and the 3D residual. |
| Fast versus slow movement | 4 Hz filtered rotation-ray phase. Continuous valid span ≥25 samples. Extrema prominence 10°, spacing 14 samples. Match 70/80/90/100/110° within 3° and speed above 15°/s, above 20°/s near 90°. Duration 0.06–1.5 s. | New event selection, separate from the original calibration. | Match the same recording, side and direction with speed ratio ≥1.5. Keep upper-arm elevation within 10° and chest pitch within 15°. Then tighten axial twist to 10°. Report loss of usable pairs. |
| Earlier diagnostic trials | Room yaw ±30°, drift ±25°/s, prior skin transmission hypothesis 35%, and the 2 cm shared-shoulder and 6° arm-swing caps were exploratory. | Alternate explanations. These were never default corrections in the fixed solution. | Require improvement on an untouched motion, across position and acceleration. See the earlier arm controls. |

### New controls and older trials

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Alternative direction tests | During the additional 17-file study, keep one freely fitted ski offset in board axes and a 42 cm shaft. Fix either zero or 6 cm lateral distance per side, or zero in both horizontal directions. | These are imposed comparisons. The 12 cm total width excess in the 6 cm trial follows from that equality. | Report fore-aft distance independently. Compare all 17 and the held-out late motion. Keep original floor height as a separate test. |
| Geometry optimizer | Up to 20 steps in the main batch, 26 in retries. Check the maximum rotation step against 0.0002 rad and contact closure against the recorded tolerance. The 062741 split control used up to 30 steps. | Numerical settings in `geometry/solve.py` and `geometry/length.py`. Damping changes step size. Satisfying contact to high precision does not establish a unique orientation. | Report pass-limited fits separately. Check alternate starts, step history and residual on a motion omitted from the new fit. |
| Jitter at deep hold | Third-order 3–6 Hz band pass of rotation increments and linear acceleration. The stricter calm subset trims 0.10 s at either end of the low hold, with 2 Hz filtered vertical head speed below 0.14 m/s and 1.5 Hz filtered shank rates below 18°/s. Require 12 samples. | Selection from `geometry/signal_check.py` for a matched bilateral diagnostic. | Repeat across standing and travel with common valid times. Changing a passband or selecting calm motion can change the ratio. |
| Historical transfer controls | Prefixes at 10.50, 16.65 and 23.35 s on 062741, at 9.95, 17.30 and 23.35 s on 072519. Reverse suffix at 9.364554 s on 062741. | Historical cuts selected by motion. They are separate from the 17 full-recording estimates. | Split the native clock before filtering. Keep equal support windows and both foot errors. For new recordings choose boundaries from the new signals. |

**How to revisit a value.** Preserve the starting recording, time masks and all unrelated assumptions. Change a single quantity first. Refit dependent motion and levers, retaining the original baseline. Check the same signal at the other end of the segment, on an omitted gesture and on a second day. Show whether the predicted change occurs, what worsens elsewhere and whether a boundary sets the result. A new constant is useful only within the conditions that support it.

[Complete handbook](../SHARK_IMU_MICROSCOPE.md) · [Method and test ledger](METHOD_AND_TEST_LEDGER.md) · [Operator procedure](OPERATOR_PROCEDURE.md)
