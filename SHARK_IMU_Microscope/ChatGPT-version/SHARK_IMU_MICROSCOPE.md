# SHARK IMU microscope

**Where the nine boards sat and what the motion supports**  
17 Auto-Mount recordings · 8–20 December 2026 · Fixed attachments, revision 3

**Open a chapter as its own file**  
[Method and test ledger](results/METHOD_AND_TEST_LEDGER.md) · [Numerical assumptions and controls](results/NUMERICAL_ASSUMPTIONS_AND_CONTROLS.md) · [Operator procedure for a new recording](results/OPERATOR_PROCEDURE.md)

The full text of each chapter also appears below. If a reader opens a document at the top instead of jumping to a heading, use Find with the exact heading, such as **Recording 011126**, **Recovering the knee on 062741** or **Knee direction across recordings**. A six-digit recording name keeps its leading zero.

**Within this handbook**  
[How the investigation developed](#how-the-investigation-developed) · [Limits on a new recording](#limits-on-a-new-recording) · [New knee directions](#knee-direction-across-recordings) · [Fast and slow arm motion](#why-a-fast-curl-can-look-less-radial) · [Numerical assumptions and controls](#numerical-assumptions-and-controls) · [Knee reconstruction](#recovering-the-knee-on-062741) · [Method and test ledger](#method-and-test-ledger) · [Operator procedure](#operator-procedure) · [Recording index](#recording-index)

**What the new checks change.** In 062741 the fitted knees stand about 6 cm **forward** of the ankle pivots but less than 2 cm **outward** on each side. Walking supports forward tilt more clearly than outward spread. The exact starting sites remain uncertain. On 074143 the controller really does travel farther to the side during the fast curl. With similar posture, the faster movement had a larger 3D gap in only 3 of 11 pairs. A controller point used to infer the elbow cannot then validate that elbow independently.

**What remains fixed.** The 17 individual records below preserve the original revision 3 solution. The separate direction and speed checks test the original model assumptions. Results from alternative geometries do not replace the original case records. A planted sole gives a contact reference. The modeled ankle pivot sits above it. Auto-Mount already uses soft horizontal support and a weighted mean foot height. Opposite height errors can cancel. The stronger per-foot constraint remains a research comparison.

**The clean-looking 011126 recording does show close torso alignment.** At the same standing instant, Auto-Mount puts the pelvis 1.63° right of the headset. The microscope puts it 1.61° right. **The near match hides two opposite changes.** Switching the room correction moves the pelvis 3.49° left. Switching the local board mount then moves it 3.46° right. The net difference, computed before rounding the two contributions, is 0.02°. That measures agreement between methods. True yaw error would require an independent observation of anatomical forward.

**The clearest placement evidence comes from different movements for different boards.** The chest is in front, the waist and hip are behind, and both thighs are in front, about 9 cm above the knees by the median estimate. The upper-arm boards sit about 17 cm below the left shoulder and 15 cm below the right. Their height is better supported than their exact twist. For shin position I would use the repeated planted bends, together with your description of outside, forward placement. The whole-body solution repeatedly reaches the limit we set on depth. Treat those zeroes as a warning.

**One fixed position and rotation per board explains much of the motion.** We kept every length fixed and reconstructed the whole recording, including walking. In this original fit, the same geometry leaves repeatable differences at the shins and elbows. In 062741 the shin disagreement grows when each leg swings, subsides in support and returns on the next step. The controller comes back almost vertically on the arm plot because the plot rotates with the upper arm. A real sideways gap remains.

**The original comparison changes once we use the planted feet to reconstruct the pose.** Using measured rotations directly, the microscope had smaller torso and leg acceleration errors in only 3 of 17 recordings during the bends. With both methods allowed to adjust the pose under the same contact and sensor constraints, it had smaller errors in all 17 and needed less rotation. During walking Auto-Mount had smaller errors in all 17 both ways.

| Seven torso and leg boards | Measured rotations, AM / M | Adjusted pose, AM / M | Angular adjustment, AM / M |
|---|---:|---:|---:|
| Ski bends | 0.224 / 0.232 | 0.093 / 0.073 | 1.50° / 0.98° |
| Travel and turns | 0.780 / 0.954 | 0.343 / 0.422 | 0.66° / 0.80° |

AM means Auto-Mount, M means microscope. Values are median 3D acceleration error in m/s² and angular adjustment in degrees. Each comparison freezes the two methods’ transforms at the same standing frame. The inputs use recorded orientations, with acceleration and predicted motion matched at 3.5 Hz. The recorded shin samples are also shown without filtering in the [first-swing plot](#where-the-offset-fails-on-062741).

Keeping the pivots fixed and fitting the motion required median headset shifts of 2.42 mm for AM and 2.25 mm for M in bends. The change includes both the contact information and the extra freedom to move the body. It cannot be credited to contact alone. When the last bend’s shin accelerations are hidden from the revision 3 fit, the stationary pivots still constrain their motion closely. Walking has no comparable anchor on the swinging leg. The difference there follows the chosen knee vectors more strongly than heading. The arm measurements also separate the questions. M better matches arm acceleration in travel, while AM usually places the optical controller closer.

[011126 map](#placement-on-011126) · [17 recording records](#recording-index) · [How to read them](#reading-the-tables) · [Where the shin estimate fails](#where-the-offset-fails-on-062741) · [Typical shin placement](#what-repeats-across-dates) · [Controller return](#read-the-vertical-return-on-062741) · [Procedure](#operator-procedure)

## How the investigation developed

This is the ChatGPT edition of the SHARK recording study. The recordings were made on six dates from 8 to 20 December 2026. The investigation began with a rightward appearance after calibration. Its central question was where each tracker actually sat and pointed. Three quantities matter independently, the sensor’s position relative to a joint, its rotation on the segment and the segment’s direction in the room. One can change while the others stay nearly unchanged.

| Stage | What prompted the next check | What carried forward |
|---|---|---|
| 1. Reconstruct the scene | The December 13 and 14 cases mixed changes of gaze, a left–right thigh split and the room frame. The 040657 calibration and 040823 live follow-up had an unrecorded application gap. | Return to the native signals and actual movement windows. Compare standing before walking, and keep later observations separate from what was available at calibration time. |
| 2. Compare independent routes | Knee-derived levers suggested the cases were behind the shins. A planted bend offered a second pivot. A controller offered position and rotation beyond the elbow. | Estimate vectors from both ends of a segment, first in board axes. A good acceleration match at one joint does not automatically locate the case on the skin. |
| 3. Check what later motion adds | The two December 20 recordings 062741 and 072519 allowed shortened-input trials. A clean bend and a later diagonal reach had different effects. | Cut native samples before estimating timing and geometry for a true prediction. Keep the whole recording, including travel and turns, when reconstructing what most likely happened. |
| 4. Expand to 17 calibrations | A repeatable method had to explain re-strapping, missing data and different motions. A displayed ankle lock could hide a poor signal prediction. | Hold the wearer’s lengths fixed. Fit both feet on a shared plane only through credible no-step intervals. Re-estimate placement and motion. Compare with the real Auto-Mount replay at the same input frame. |
| 5. Retain one attachment per sensor | Earlier analyses could carry a time-varying local frame or fit different effective points at adjacent joints. Intermediate checks also exposed a sign error in an acceleration equation. | The revision 3 baseline uses one position and one board-to-segment rotation for each tracker over the recording. The same point must predict all its signals. The 17 individual records are this baseline. |
| 6. Freeze the bend evidence | The walking knee and the planted pivot still suggested different locations. On 062741 the bend-derived sensor offset was held constant while walking supplied information about the knee. | Test an exact two-link leg and a second route that reserves the thigh direction for comparison. The inferred opening ankle site can move between fits even though it remains stationary throughout each accepted plant. |
| 7. Challenge the interpretation | Forward versus outward displacement, a fast controller arc and the role of existing contact constraints still needed separate checks. | Repeat across all 17 wearings. Hold width or floor separately. Match arm posture before comparing speed. Trace which foot and arm quantities the server and reference actually use. These additional tests leave the baseline records intact. |

The [method and test ledger](results/METHOD_AND_TEST_LEDGER.md) preserves the unsuccessful approaches and small effects alongside the retained calculations. The [settings reference](results/NUMERICAL_ASSUMPTIONS_AND_CONTROLS.md) separates profile measurements, engineering defaults, bounds, weights and sample-selection rules. The interactive display from an earlier stage is historical. Its estimates differ from revision 3. Use the plots and tables in this handbook for the later studies.

## Placement on 011126

![Proportional straight-stance projection of all nine centers, alternate hip and chest estimates and top views of the two ankle pivots](results/figures/01_011126_board_placement.png)

The three drawings use the same lengths and scale. The local elbow-hinge axes are laid straight for comparison, so the arm positions show their offsets before the shoulder turns. The dark lines are segment axes. Skin outlines and actual standing posture were not measured by this diagram. Arrows below show which way the lids face.

**What you supplied.** You described the shin boards as outside the ankles and toward the front, the thighs and chest in front, the hip and waist behind, and the arms generally toward the sides. The main shin fit explicitly uses your description of where those boards sat. The other regions use posture, functional axes, reference-derived starting estimates and the saved body dimensions. The choice of 3 cm outside and 1.5 cm ahead as soft targets is ours. We also required the fitted centers to stay on the stated side and at or ahead of the modeled pivot. Both 011126 shin estimates reach **0 cm forward**, the allowed minimum. The left reaches it in all 17 files, the right in three. The diagram and final pose use these same centers throughout the recording. The following pivot estimates are separate physical checks. Without the rule, the signals can favor a rearward offset.

**What the movement adds.** With those placement restrictions removed, the 011126 whole-file centers move 3.00 cm behind the left pivot and 1.71 cm behind the right. Fitting the planted signal by itself yields a different answer. Across the six dates, a typical starting point from the stationary-pivot test is **3.4 cm out, 5.4 up and 1.6 forward on the left**, and **2.1 cm out, 3.5 up and 3.5 forward on the right**. For a practical range, the middle half spans 2.66–3.78 cm out, 4.87–6.46 up, 1.12–2.06 forward on the left and 0.80–3.12 out, 2.16–4.35 up, 2.93–4.13 forward on the right. These distances refer to the model’s ankle pivot and describe repeatability across the recorded bends. In 011126 the two right bends disagree even about side. See the [transfer test](#what-repeats-across-dates).

**What Auto-Mount exported.** The isolated solve applied nine rotations and exported bounded vectors from each sensor to its neighboring joints. The replay had no live position estimator. We combined the exported vectors according to the server’s priorities before preview projection. The orange marks show those inferred effective centers. The purple diamonds use the mean of the socket estimates for the hip and the shoulder estimates for the chest. The hip gap drops from 8.20 cm to 1.95 cm. This changes which exported estimate we compare, without changing the board orientation.

### Was there a yaw error?

At the standing transition, native row 430 at about 2.648 s, the headset points +0.67° in the optical room. Its circular average over the calibration’s quiet anchor is +0.61°. Auto-Mount’s fitted body direction is +2.31° in the room, or **+1.71° relative to the quiet headset** before rounding. The headset can turn relative to the body. Room zero, gaze, the direction of a bend and anatomical forward need not coincide.

The right shin illustrates the distinction. Its **lid** points +80.57° in the room under Auto-Mount and +80.34° under the microscope. The two **shin forward axes** point +2.70° and −2.02° relative to the same headset. Replacing the room alignment alone contributes −0.22°. Replacing the local mounting contributes another −4.50°. At the hip, the room change of −3.49° almost cancels the local change of +3.46°. Nearly equal final yaw can hide different estimates of how a tracker sits.

**What was worn later.** The raw calibration records contain the previous mapping. A separate wear recording, 012334, begins 677.195 s after 011126 ends. Its recorded dimensions differ from the canonical dimensions used for this matched study. As a provenance check, applying the replay’s AM transforms to the first raw samples of that later recording gives 3D differences from its stored adjusted rotations of 0.96–2.24° on torso and legs, and about 8° on the arms. These differences include build, profile and any change during the gap. They cannot establish the exact live mapping or the instantaneous yaw error when calibration was applied.

[See all nine pairs for 011126](#recording-011126)

## How well one body explains the signals

The local board centers and rotations stay constant from start to finish within each recording. The pose moves. The optical headset supplies the room reference, and its rotation carries the neck offset. At planted times the same two ankle sites stay fixed on a common height. Walking releases those equalities. Each candidate support has its own horizontal location. The fit allows small departures from measured orientation and headset position to balance contradictory signals. Those departures are counted and shown separately.

**Three kinds of uncertainty.** Across different wears, position spread includes re-strapping. Within one file, changing which motion contributes reveals model sensitivity. Between methods, a disagreement tells us where to investigate and leaves open which solution is closer. These are different from accuracy against measured skin markers, which the files lack.

### How placement varies across recordings

Each cell gives the median and the middle half of the 17 fixed estimates in centimeters. For the shins, use the [separate unbounded pivot comparison](#what-repeats-across-dates) because the forward limits compress the apparent spread.

| Board · origin | Right cm | Up cm | Forward cm |
| --- | ---: | ---: | ---: |
| Chest · neck base | −1.1 (−1.8 to −0.4) | −19.3 (−21.0 to −18.6) | 10.8 (10.3 to 11.2) |
| Waist · hip midpoint¹ | 0.1 (−0.2 to 1.0) | 18.9 (17.8 to 20.1) | −11.6 (−12.0 to −11.0) |
| Hip · hip midpoint | 1.0 (−0.3 to 1.5) | 9.9 (8.9 to 10.7) | −13.7 (−14.4 to −12.4) |
| L thigh · knee | 0.4 (0.0 to 0.8) | 9.4 (7.0 to 10.5) | 6.6 (5.9 to 7.3) |
| R thigh · knee | −2.3 (−3.0 to −1.5) | 9.1 (8.0 to 10.1) | 6.3 (6.0 to 6.5) |
| L upper arm · shoulder | −4.3 (−5.1 to −3.7) | −16.8 (−17.2 to −15.7) | −5.6 (−5.8 to −4.9) |
| R upper arm · shoulder | 5.8 (5.2 to 6.3) | −14.6 (−14.9 to −14.0) | −5.0 (−5.4 to −4.4) |

### What changes inside one recording

Restricting the final attachment update to walking instead of the bends moves the centers by a median 0.72 cm at the hip, 1.16 cm at the waist, 0.38 cm at the chest, 0.96 / 0.75 cm at the thighs and 1.61 / 2.70 cm at the shins. Keeping the same paths while widening static prior scales tenfold moves the hip and waist by about 3.3 and 3.2 cm. Their exact depth depends on how strongly we trust the starting geometry. For the upper arms, using travel alone moves the sensor-frame lever about 0.76 cm median. Removing the hanging-direction assumption permits a 6.56° change in orientation.

One test omits both shin accelerometers from the new pose and attachment updates, then checks the missing measurements. The earlier alignment and starting geometry still contain whole-recording information. On the last bend, median residual over 34 shins changes only from 0.070 to 0.075 m/s². On late walking it changes from 0.624 to 1.242 m/s². The fixed contacts constrain missing bend motion strongly. During walking the fit relies much more on each shin’s own acceleration.

### Where Auto-Mount and the microscope differ

Below are medians across the 17 files. AM is the matched Auto-Mount replay. M is the final fixed-attachment reconstruction. The last two columns give the median of each file’s 3D position difference and full mounting rotation difference, measured separately. The shin forward results marked here reflect the imposed limits.

| Board · origin | AM center | M center | Gap cm | Gap ° |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 0.7, 9.9, −4.3 | 1.0, 9.9, −13.7 | 9.3 | 2.6 |
| Waist · hip midpoint¹ | −0.6, 16.5, −5.0 | 0.1, 18.9, −11.6 | 7.6 | 2.4 |
| Chest · neck base | −1.3, −23.1, 14.3 | −1.1, −19.3, 10.8 | 5.0 | 1.6 |
| L thigh · knee | 1.0, 11.4, 3.9 | 0.4, 9.4, 6.6 | 3.7 | 3.7 |
| R thigh · knee | −1.6, 11.1, 5.6 | −2.3, 9.1, 6.3 | 2.6 | 2.4 |
| L shin · pivot | 2.1, 6.9, −7.0 | −2.0, 5.0, 0.0 | 8.7 | 4.7 |
| R shin · pivot | −2.9, 7.3, −6.0 | 1.8, 3.9, 0.7 | 8.9 | 5.7 |
| L upper arm · shoulder | −3.1, −15.2, −4.5 | −4.3, −16.8, −5.6 | 2.7 | 7.3 |
| R upper arm · shoulder | 4.4, −13.5, −2.5 | 5.8, −14.6, −5.0 | 3.3 | 10.1 |

Both sets of shin lids point outward. The server’s knee-derived vector places the effective center inward on all 34 shins. This is a useful estimate for transporting acceleration to the knee in a fast step. The comparison with a stationary ankle contradicts that interpretation as a physical casing location. At the hip the AM priority rule uses one torso joint horizontally and both hip sockets vertically. Using the two sockets for all components instead reduces the median hip difference from 9.33 to 1.63 cm.

## Recording index

Select a recording for its local positions, angles, heading breakdown, evidence sensitivity and movement comparisons. HMD is the headset. Body minus quiet HMD uses the fitted Auto-Mount body. Hip and thigh columns give AM / M in degrees. Hip uses the instantaneous headset at the selected standing frame. The final column measures how much farther right the right thigh points than the left.

| File | Date | Bends | Body − quiet HMD | Hip vs HMD | R − L thighs |
| --- | --- | ---: | ---: | ---: | ---: |
| [133451](#recording-133451) | 08 Dec | 1 | −1.04 | −0.8 / +2.4 | +2.9 / +2.0 |
| [140054](#recording-140054) | 08 Dec | 2 | −1.00 | −1.1 / +0.1 | +0.9 / +0.5 |
| [051622](#recording-051622) | 13 Dec | 2 | +4.43 | +4.3 / +3.5 | +2.9 / −1.4 |
| [073346](#recording-073346) | 13 Dec | 1 | +2.18 | +1.2 / −2.9 | +4.9 / +1.7 |
| [091304](#recording-091304) | 13 Dec | 2 | +3.35 | +3.5 / +1.4 | +6.7 / 0.0 |
| [040657](#recording-040657) | 14 Dec | 2 | −0.81 | −1.3 / −2.6 | +4.2 / −2.5 |
| [075400](#recording-075400) | 18 Dec | 2 | +2.45 | +2.4 / −1.8 | +5.2 / +2.5 |
| [052646](#recording-052646) | 19 Dec | 2 | +0.77 | +0.6 / −1.9 | +2.8 / −2.6 |
| [055348](#recording-055348) | 19 Dec | 2 | −0.94 | −0.7 / +3.3 | +2.5 / −1.5 |
| [064238](#recording-064238) | 19 Dec | 1 | −2.04 | −2.5 / −1.5 | +3.0 / +3.0 |
| [064538](#recording-064538) | 19 Dec | 1 | −0.39 | −0.9 / +1.2 | +1.3 / −3.2 |
| [074143](#recording-074143) | 19 Dec | 1 | +0.60 | −0.1 / +0.6 | +2.0 / −0.4 |
| [011126](#recording-011126) | 20 Dec | 2 | +1.71 | +1.6 / +1.6 | +3.6 / +1.7 |
| [043807](#recording-043807) | 20 Dec | 1 | +2.86 | +2.0 / −2.3 | +4.0 / +1.0 |
| [043928](#recording-043928) | 20 Dec | 2 | +2.71 | +2.4 / +2.1 | +2.9 / −0.2 |
| [062741](#recording-062741) | 20 Dec | 2 | +2.73 | +3.1 / +6.6 | +4.2 / −0.3 |
| [072519](#recording-072519) | 20 Dec | 1 | +5.57 | +5.2 / −1.3 | +5.0 / +1.4 |

## Reading the tables

1. **Position.** Each triple is right, up, forward from the named origin in local segment coordinates. Negative right means the wearer’s left. ¹ The waist uses the hip midpoint in straight posture. In motion its offset follows the waist above the separate 4 cm hip link. The shin origin is a nominal pivot 42 cm below the knee. A star beside a forward value marks the limit of the allowed region. Without the wear cue, positions can cross that limit. The additional pivot-only test uses the shin signal and a fixed pivot. Its right and forward axes still come from the calibration.
2. **Local board angles.** The three numbers are lid facing, tilt and roll. Zero faces forward. Right is +90°, left −90°, back ±180°. Tilt is positive up. Roll is rotation of the board about the lid normal. The gap in degrees uses the shortest full 3D rotation. The position gap compares coordinates in the two estimated local frames. For the upper arm, the local forward direction follows the fitted elbow hinge. The arm can turn relative to the chest, changing the room-facing angle without changing the mount.
3. **Room and bone heading.** Raw board orientation starts in its sensor’s own world. Lid AM / M gives its outward normal after each solution’s room correction. Bone AM / M applies the local mount and subtracts the same instantaneous headset yaw. A positive Δ bone means M turns farther right. Δ room replaces the AM room alignment. Δ mount then replaces its local mounting. Their contributions add to Δ bone within rounding and wrapping. The effective AM angle α sets the initial sensor correction relative to fitted body yaw. A large α can coexist with a straight leg.
4. **Confidence checks.** AM σ is the solver’s own angular uncertainty estimate. It does not measure physical accuracy. The final two columns give **travel-only minus full motion**, with the three signed center shifts and magnitude of rotation change. On the first seven boards this is one attachment update on the same solved path with each sample selection. Arms refit their constants on travel with shared torso, hanging direction and hinge calibration. These are conditional sensitivity checks. The separate shin controls remove the placement cue or withhold the last bend’s acceleration.
5. **Motion.** Each cell is AM / M. RMS is the square root of the mean squared length of a 3D difference. In the first comparison, freeze both mappings at the standing frame, release contact and use the measured headset and rotations. Compare predicted and measured board acceleration, then two routes to a common joint. Use the same knee vectors to isolate room alignment. In the second comparison, allow both mappings identical pose adjustments and contact rules. *After travel* includes the remaining samples after the final labeled travel interval, which can include other gestures. The full-history result retains the time-dependent room correction.
6. **Units and signs.** Positions and controller errors are in cm, head shifts in mm, angles in degrees, acceleration in m/s². All headings wrap through ±180°. A dash means no valid result. Times are seconds from the first row. The displayed windows are nominal labels. A comparison uses only valid samples inside them.

### Recording 011126

**20 December 2026** · 51.01 s · library · recording build `v21.1.7-shark-alpha-v2-dirty` · input SHA-256 prefix `3b2355548744`

The two methods agree on pelvis heading to within a tenth of a degree. The right thigh and both shins show larger differences. Both fitted shin centers reach the forward limit.

**Windows in seconds.** Stand 1.85–4.40. Ski 4.50–10.55, 12.00–17.70. Travel 21.50–44.00. Optical shift −10 ms.

**Standing frame.** Native row 430 at 2.648242 s. The headset points +0.67° in the optical room. Auto-Mount uses +0.61° for the quiet headset and fits body forward at +2.31° (+1.71° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 1.2, 9.4, −5.4 | 1.0, 7.7, −13.4 | −179.0, 19.5, −2.9 | 177.6, 19.5, −2.8 |
| Waist · hip midpoint¹ | −0.8, 17.6, −5.1 | −0.3, 17.7, −11.1 | −177.6, −7.6, −1.4 | 179.3, −7.0, −0.9 |
| Chest · neck base | −0.8, −23.9, 14.3 | 0.0, −19.2, 11.8 | 1.1, 14.9, −1.3 | 0.6, 14.5, −1.0 |
| L thigh · knee | 1.0, 11.1, 3.9 | 0.2, 10.6, 7.3 | −8.6, −16.7, −3.6 | −10.7, −13.8, −4.2 |
| R thigh · knee | −0.3, 10.5, 5.8 | −1.5, 10.1, 6.5 | 3.3, −13.8, 3.2 | 4.3, −14.4, 3.9 |
| L shin · pivot | 4.8, 6.3, −7.9 | −2.0, 4.3, 0.0∗ | −75.8, −15.0, −1.8 | −81.2, −13.9, −3.7 |
| R shin · pivot | −4.2, 7.0, −6.0 | 1.1, 4.7, 0.0∗ | 77.0, −15.6, −0.7 | 80.7, −14.8, 2.0 |
| L upper arm · shoulder | −1.4, −16.9, −3.5 | −3.7, −17.7, −4.6 | −128.9, −4.4, −6.4 | −131.0, 1.1, −6.7 |
| R upper arm · shoulder | 3.4, −15.6, −0.8 | 4.7, −15.6, −3.8 | 129.4, −4.0, 6.3 | 134.6, 6.1, 4.8 |

**Other AM estimates from the same joints.** Using both hip sockets gives (0.5, 9.4, −12.7) cm, a 1.95 cm gap to M. The shoulders give a chest center of (0.5, −18.1, 14.5) cm, a 2.95 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | +61.4 | −176.8 / +179.8 | +1.63 / +1.61 | −3.49 | +3.46 | −0.02 |
| Waist | +93.8 | −175.0 / −177.1 | +1.93 / +2.83 | −2.12 | +3.02 | +0.90 |
| Chest | +55.0 | +3.2 / +2.8 | +1.45 / +1.62 | −0.43 | +0.59 | +0.16 |
| L thigh | −20.2 | −7.0 / −9.4 | +0.48 / +0.31 | −2.47 | +2.30 | −0.17 |
| R thigh | +144.6 | +7.8 / +6.8 | +4.08 / +1.97 | −0.99 | −1.12 | −2.11 |
| L shin | −147.0 | −74.8 / −78.4 | +0.49 / +2.72 | −3.65 | +5.88 | +2.23 |
| R shin | +119.2 | +80.6 / +80.3 | +2.70 / −2.02 | −0.22 | −4.50 | −4.73 |
| L upper arm | +126.3 | −92.6 / −89.4 | +35.51 / +40.96 | +3.23 | +2.23 | +5.46 |
| R upper arm | +59.7 | +107.0 / +100.1 | −22.59 / −35.07 | −6.86 | −5.62 | −12.49 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of −0.75°. The neck anchor alone favors 0.00° and the two hands alone −1.51°. Applying the proposed turns changes the unforced bend pivot error from 3.57 to 3.65 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 8.20 | 3.47 | 5.2 | −0.05, +0.01, −0.24 | 0.02 |
| Waist | 6.00 | 3.12 | 5.2 | −0.02, +0.41, −0.13 | 0.03 |
| Chest | 5.39 | 0.77 | 4.3 | +0.08, +0.28, +0.28 | 0.05 |
| L thigh | 3.53 | 3.74 | 3.6 | −0.20, −0.04, +0.52 | 0.01 |
| R thigh | 1.50 | 1.45 | 3.8 | +0.11, −0.25, +0.40 | 0.04 |
| L shin | 10.59 | 6.21 | 4.3 | +0.18, −0.08, 0.00 | 0.06 |
| R shin | 8.37 | 5.24 | 4.5 | +0.69, +0.03, 0.00 | 0.05 |
| L upper arm | 2.68 | 5.89 | 3.9 | −0.76, −0.48, +0.07 | 1.21 |
| R upper arm | 3.29 | 11.41 | 4.8 | +0.73, −0.37, +0.10 | 0.87 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the hip center most among the seven torso and leg sensors (3.43 cm). Comparing bend and walking updates moves the thigh centers 0.85 / 0.69 cm. On the arms, removing the hanging-direction prior changes the local mounting by 6.6 / 6.5° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−0.1, 4.6, −3.0) and (−0.4, 4.9, −1.7) cm. The stationary-pivot signal alone gives (−3.7, 4.2, 2.8) and (−0.1, 3.4, 0.2) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.13 / 0.65 cm and the mounts by 0.05 / 0.34°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +4.24 / +0.06 cm left / right, against −6.52 / −5.38 cm from the AM knee levers. Positive means toward the lid. The right value is indistinguishable from zero.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.048 / 0.049 | 0.056 / 0.058 | 0.066 / 0.067 | 0.020 / 0.020 | 8.32 / 8.15 |
| Ski 1 | 0.169 / 0.159 | 0.188 / 0.194 | 0.292 / 0.279 | 0.108 / 0.107 | 5.89 / 6.06 |
| Ski 2 | 0.170 / 0.161 | 0.211 / 0.218 | 0.319 / 0.311 | 0.115 / 0.121 | 5.82 / 6.02 |
| Travel | 0.388 / 0.377 | 0.813 / 0.825 | 1.037 / 1.241 | 0.240 / 0.204 | 5.26 / 5.72 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.156 / 0.164 | 0.209 / 0.195 | 0.204 / 0.204 | 0.082 / 0.104 | 0.251 / 0.253 |
| Travel | 0.729 / 0.706 | 0.739 / 1.068 | 0.624 / 0.625 | 0.202 / 0.167 | 0.644 / 0.531 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.112 / 0.078 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 3.23 / 3.48 cm. Across 26 likely walking supports, pivot scatter is 1.16 / 1.10 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.224 / 0.219 | 0.080 / 0.067 | 1.32 / 0.84 | 1.98 / 2.11 |
| Travel | 0.749 / 0.834 | 0.338 / 0.396 | 0.62 / 0.69 | 2.07 / 2.12 |
| After travel | 0.609 / 0.672 | 0.239 / 0.254 | 0.44 / 0.50 | 1.45 / 1.46 |

The full-history microscope fit has 0.286 m/s² residual over the seven body sensors for the whole recording, with 0.72° RMS pose adjustment. The paired arm model leaves 5.55 / 5.10 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

## Recovering the knee on 062741

**Yes. Locking the offset from the planted bends lets us use walking to estimate the ankle-to-knee direction.** There is still a choice of where the ankle started. Fitting one starting site per leg at a common height, without targeting the thigh, gives a 3D knee path 3.34 cm from the left thigh estimate and 3.90 cm from the right in walking. These RMS differences measure agreement between reconstructions. Absolute error remains unknown.

A stationary shin cannot locate the knee from acceleration alone. Fast swings make the board-to-knee displacement matter. To fit that displacement we need another estimate of knee motion or a constraint on its position. We tested the direction against the thigh’s estimate of knee acceleration. A separate route used only the distance to the hip socket to constrain the lower path, reserving thigh direction for comparison. Finally, we connected both segments in one body with both lengths exact.

The three main tests use one pivot-to-board vector per side from the two ski bends. In the original local shin axes those seed vectors are (−2.66, +4.92, +1.67) cm left and (+1.08, +2.90, +2.71) cm right, in wearer right, up, forward order. Each vector stays fixed in board coordinates. It can acquire different right and forward components when the assumed shank axis changes. The fitted board is still the same point relative to the pivot. This chapter is a separate 062741 investigation. The [main nine-board comparison](#recording-062741) remains intact.

[Original sites](#recovering-the-walking-knee-from-below-without-a-thigh-target) · [Refitted sites](#estimating-both-opening-pivot-sites-without-fitting-to-the-thighs) · [Earlier transfer test](#where-the-offset-fails-on-062741) · [All knee controls](#recovering-a-knee-with-the-board-fixed)

### What the fixed-length body had to change

Changing the **initial location** of the pivots makes a physical difference. In the opening headset frame the joint solution puts the two starting points 4.18 and 3.77 cm farther back than the previous estimates. In the optical room axes these shifts are 4.16 and 3.81 cm back. Both move up 0.53 cm. They then stay fixed through both bends. The knee can sit farther forward relative to the ankle while hardly changing its walking path in the room. The fit keeps every leg length and the ski-derived board vector fixed.

The table compares the same valid times on both legs. Shins and body give 3D RMS acceleration disagreement in m/s². Body pools the seven torso and leg sensors. Head is the fitted translation away from the optical measurement. Each row uses the same fixed ski offsets, so the first row differs from the original 17-file fit.

| Exact leg geometry | Shaft change L / R, ° | Walk shins | Walk body | Bend 2 body | Bend 2 head, mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original shaft direction | 0.00 / 0.00 | 0.708 | 0.478 | 0.077 | 2.45 |
| Refit direction, old sites | 1.23 / 1.19 | 0.643 | 0.449 | 0.078 | 2.08 |
| Refit direction, soft site prior | 5.16 / 4.84 | 0.481 | 0.380 | 0.078 | 2.51 |
| Retain height, refit horizontal sites | 4.93 / 4.54 | 0.488 | 0.383 | 0.078 | 2.97 |
| Refit direction and both sites | 6.76 / 6.41 | 0.443 | 0.365 | 0.079 | 2.78 |
| Walking thigh direction, old sites | 12.61 / 11.40 | 0.430 | 0.359 | 0.092 | 7.61 |

Holding only the previous floor height but freeing the horizontal sites gives 4.93° and 4.54° of direction change and moves the sites 2.99 and 2.71 cm back. The tendency survives at the old height. These two reported tilts changed by less than 0.001° between 16 and 40 steps. The largest adjustment elsewhere in the full state was still about 0.094° at the last step. Treat this as a sensitivity check.

A direction that explains walking well can pull the headset farther away during a bend. Compare the last two rows. The walking advantage in the last row comes with a larger bend cost. Holding the old pivot sites strongly limits how far the joint fit wants to turn the shaft. Its opening positions and directions cannot be read as independent anatomical measurements.

Read the two thigh comparisons separately. In the exact body, the shin and thigh **share one knee by construction**. Compare that knee with the path from the measured thigh rotation before pose adjustment. In the separate hip-distance test, the lower path does not use a thigh direction as its target. The remaining distance between those two estimates is a stronger challenge to the reconstructed knee.

### Freeze what the bends tell us

The two bends give 1,060 usable shin samples per side at 100 Hz, 4.25–9.50 and 11.00–16.35 s. Take the measured room board orientation W, without the fitted motion corrections. Let p point from the stationary pivot to the IMU and E from the pivot to the knee. Both are constant in board coordinates. If D is the second time derivative of W, then

- During planting, sensor acceleration is D p.
- At any time, pivot acceleration is sensor acceleration minus D p.
- Knee acceleration is sensor acceleration plus D (E − p).

The single vector going from the sensor to the knee is therefore E − p. No second placement is fitted at that end. The two measured accelerations and rotations use the same zero-phase 3.5 Hz filtering and 10 ms central differences. No outside, forward or radial bound is applied to p. The 42 cm pivot lies above the server’s 49.49 cm endpoint. The 7.49 cm sole link stays separate.

| Side | Frozen p, board x/y/z cm | Same point in previous shin right/up/forward cm |
|---|---:|---:|
| Left | −1.66 / +5.39 / +1.48 | −2.66 / +4.92 / +1.67 |
| Right | +2.70 / +3.02 / +0.75 | +1.08 / +2.90 / +2.71 |

### What walking alone suggests

Fit E on walking, first freely and then at exactly 42 cm. The primary target is the acceleration of the knee predicted by the measured headset, neck offset, chest, waist, hip socket and the measured thigh orientation with a fixed 41.45 cm thigh. The second target transports the thigh accelerometer independently to the same knee. A third route starts at the hip IMU. The primary target still uses thigh orientation. All routes share prior full-recording alignment, fixed upper-body and thigh geometry, and masks.

| Target | Free effective length L / R, cm | Fixed 42 cm direction change L / R | Left E in prior shin R/U/F, cm | Right E in prior shin R/U/F, cm |
|---|---:|---:|---:|---:|
| Headset down | 39.24 / 37.17 | 11.55° / 9.53° | +2.04 / 41.15 / +8.16 | −1.46 / 41.42 / +6.80 |
| Thigh IMU | 40.93 / 39.06 | 12.61° / 11.40° | −4.88 / 40.99 / +7.76 | +5.80 / 41.17 / +5.94 |
| Hip IMU | 39.28 / 37.09 | 10.93° / 8.75° | +1.23 / 41.24 / +7.87 | +1.44 / 41.51 / +6.22 |

The free lengths diagnose mismatch. They are never substituted for the saved proportions. The three routes agree better on the forward component than on sideways direction. Training on the first half of walking and scoring the second lowers headset-route knee disagreement from 1.682 / 1.658 to 0.983 / 1.290 m/s². Reverse training gives 0.970 / 1.053 against 1.476 / 1.354. The corresponding thigh-IMU transfer errors are 0.649 / 0.804 and 0.645 / 0.625. The split uses walking time midpoint 26.37 s with 0.20 s left out on each side.

A position check avoids both differentiating orientation and integrating a whole walking trajectory. Compare the centered position difference over ±0.25 s with the triangular integral of measured acceleration plus the corresponding orientation difference times E − p. The early headset-based direction reduces later error from 4.58 / 5.23 to 2.68 / 3.52 cm. This supports a different direction for the movement, without identifying a stationary point in the room.

### Why the opening site matters

Use both walking directions at the old ankle sites without changing the measured orientations. The headset-based knee lies 9.52 / 8.81 cm forward of the direct thigh-down estimate at stand. In the first low hold it would take socket-to-knee distances of 49.16 / 47.34 cm to reach those knees, and 47.81 / 45.52 cm in the second. These distances show that the two unadjusted paths disagree. The actual modeled thigh stays 41.45 cm. Translating the knees just once to agree at standing reverses the discrepancy, giving 38.60 / 37.26 cm at the second low.

Allow the best single stationary pivot for each side, with shared height, and keep the raw orientations fixed. The previous direction leaves 1.50 / 1.87 cm 3D knee disagreement across the fixed-contact interval. The walking-only headset direction leaves 2.13 / 2.11 cm. The joint solution's direction by itself leaves 1.72 / 1.89 cm. A new constant location alone cannot make the measured trajectories coincide exactly.

### One physically closed fit

Keep the ski-only p in the board frame. Fit two direction parameters per leg and a single site per foot on one floor, simultaneously with the entire motion. Require 42 cm and 41.45 cm at every frame. Require each pivot to stay at its site from 2.01 to just before 16.48 s. Retain the prior study's optical neck, shoulder inputs, measured orientations, acceleration weights, angular and headset-position penalties, and soft walking supports. The site coordinates are free in the main trial. No knee position is targeted. The earlier fit initializes the solver. Starting with uncorrected rotations and zero headset displacement or with the walking-only direction reproduces the same angles within 0.01°.

| Constraint | Axis change L / R | Pivot moved back L / R | Standing knee ahead of its own pivot L / R | Walking shin RMS |
|---|---:|---:|---:|---:|
| Old sites exact | 1.23° / 1.19° | 0 / 0 cm | 2.00 / 2.93 cm | 0.643 m/s² |
| Old floor exact, horizontal sites free | 4.93° / 4.54° | 3.00 / 2.72 cm | 4.69 / 5.31 cm | 0.488 m/s² |
| One new common floor | 6.76° / 6.41° | 4.16 / 3.81 cm | 6.02 / 6.63 cm | 0.443 m/s² |

This table uses the original room axes, positive forward = −Z. Standing is 2.01–3.80 s. The new floor rises 0.53 cm from the previous 4.51 cm above optical room zero. In the slightly rotated opening headset frame used by the plots, these sites move 4.18 and 3.77 cm back. The main free-height trial reached a maximum final angular update below 0.005°.

The new E in the **prior local shin frame** is left (−1.53, 41.71, +4.70) and right (+1.70, 41.74, +4.37) cm. Its change fixes the shaft direction but leaves axial rotation unobserved by the chord. With the minimum rotation taking the previous up axis onto E, the unchanged physical p reads left (−2.47, 5.16, +1.10) and right (+0.96, 3.21, +2.39) cm in the revised segment axes. The corresponding board facing / tilt / roll becomes −79.2° / −12.2° / −10.9° and +78.2° / −11.7° / +9.8°. The board has not been moved relative to its assumed pivot.

![Side views of both knee directions and the fixed sites through two bends](results/figures/02_062741_knee_sites.png)

### What the trade costs

Relative to the same frozen p with the earlier shaft directions, walking shin error falls from 0.708 to 0.443 m/s² and thigh error from 0.485 to 0.451. Bending shin error stays at 0.065, thigh error changes from 0.074 to 0.075, the RMS thigh correction increases from 1.01° to 1.34° and the fitted headset displacement from 2.20 to 2.51 mm. The pelvis moves 9.5 mm RMS from the previous whole-body reference in the bends. With the walking-only directions and the old sites forced together, the same bend requires 4.0–5.6° thigh corrections and over 5 cm pelvis displacement.

During swing the ankle pivots move 4.83 / 4.58 cm RMS from the previous solution while the knees move 0.15 / 0.14 cm. During walking supports these numbers are 4.98 / 4.71 and 0.05 / 0.05 cm. The knee positions are largely determined by the same upper-body signals and thigh orientations in both runs. The fit does not independently establish a 4 cm anatomical ankle error.

At the first large left shin-rate peak, 18.06 s, the new left knee in opening-headset right/up/forward axes relative to its old opening pivot is (2.71, 44.69, 71.23) cm. Its new instantaneous pivot is (2.76, 3.86, 61.39). The direct knee from above is (2.88, 44.65, 71.10). At the earlier right peak, 17.26 s, the corresponding values are (−1.97, 45.75, 25.92), (−4.77, 3.94, 23.08), and (−2.48, 45.86, 26.01).

### Checks on the direction and the site

Withhold both shin acceleration traces and their support updates during early walking. The joint direction predicts the withheld shins to 0.871 / 0.861 m/s², versus 1.274 / 1.189 with the previous axis. Withhold later walking instead, and the figures are 1.116 / 1.200 versus 1.591 / 1.571. The inferences keep measured rotations, the other IMUs and the inherited calibration. Those two omissions still shift the sites 3.51 / 3.28 and 2.98 / 2.75 cm back, respectively. Omitting the first or second bend's acceleration observations and contact equations gives 4.50 / 3.82 and 5.40 / 5.11 cm back. These last tests keep the frozen two-bend p. Removing all walking support updates leaves the main site changes essentially unchanged. The direction is more repeatable than the exact location.

![First swing trajectories and predictions without the early shin accelerations](results/figures/03_062741_first_swings.png)

Only the bottom row withholds both shin accelerometers and the corresponding walking supports. Measured orientations remain available. For the orange position path, integrate the shin signal transferred to the pivot with a zero-velocity condition at slower shank moments. Carry displacement continuously from the old opening site. Never reset position at a step. The accumulated walking position gap is 20.9 / 16.3 cm RMS against the upper route, falling to 14.0 / 11.1 after a single standing translation. Drift, rotation during support and velocity-boundary error make this a weak absolute reference. The stronger evidence comes from the repeated acceleration and short displacement checks. Possible explanations include a different effective ankle or knee center, segment-axis calibration and motion of the mounting relative to skin. A fixed bone curvature that preserves the same chord and board position cannot alter the rigid transport prediction.

### Repeat the exact-length inverse

At every training time stack the three rows of D and the target knee acceleration minus the recovered pivot acceleration. For the resulting matrix A and vector b, first solve ordinary least squares. For the physical direction solve `E = (AᵀA + λI)⁻¹ Aᵀb` with λ chosen so `‖E‖ = 0.42 m` on the positive-semidefinite branch. Score later motion without changing E or p. Compare different knee targets and the original standing geometry.

For the connected fit, add two constant directional coordinates per shin to the full-trajectory step in [the procedure](#5-refit-poses-and-local-attachments). From the shared knee subtract the rotated E to place the pivot. Add the rotated p once to place the board. Retain the five site variables for both horizontal locations and one height. Remove the site prior for the unconstrained-site trial while preserving exact contact during the bends. Repeat with the old sites fixed and then with only their height fixed. A synthetic rigid path checked the inverse equation. Finite differences checked the joint-axis derivatives. The [ledger](#recovering-a-knee-with-the-board-fixed) records omission, registration, integration and timing variants.

### Recovering the walking knee from below without a thigh target

**On 062741, the shin and the hip together predict a knee about 4 cm from the thigh prediction.** The current test excludes the thigh tracker from its target. The inherited alignment, torso and initial pivot sites have seen the whole recording. The headset, chest, waist and pelvis supply each hip socket. The predicted knee should be 41.45 cm from that socket. Walking helps locate it along that sphere, but several directions can give a good distance.

![Knee travel during the first right and left swings, with absolute disagreement through the walk](results/figures/04_062741_knee_from_below.png)

Both routes start at 16.56 s. Forward means room forward. Each displacement below starts at that route's own knee position. This removes any constant disagreement about the initial location. The lower plots keep the original positions.

| First step | Shin with only velocity and height constraints | Shin with hip distance added | Thigh from hip |
|---|---:|---:|---:|
| Right to 17.79 s | 42.50 cm | 39.10 cm | 46.68 cm |
| Left to 18.76 s | 112.32 cm | 106.06 cm | 104.62 cm |

The hip constraint improves the left step and worsens the right. Even before adding that constraint, the swing shapes agree more closely than the step endpoints. Subtract the straight line between each path's two support endpoints. The remaining 3D RMS difference on the first step is 1.72 cm right and 2.71 cm left. The corresponding medians over all complete support intervals are 2.76 and 2.45 cm. This check deliberately removes step distance.

**What the fit changes.** Freeze each shin's own pivot-to-board vector from both bends. Integrate the room-aligned board acceleration twice at 100 Hz and subtract the rotating offset. Between the 12 swings per side, estimate velocity as the straight-line slope of that pivot path over 15 samples in each slower interval. Assume the pivot is momentarily stationary there. Subtract a velocity correction varying linearly between those estimates and return to a common support height with a cubic correction. The foot can rock during these intervals. Horizontal travel still accumulates error.

Fit one 42 cm pivot-to-knee direction and one extra constant room yaw per shin across the walk. Allow a smooth horizontal displacement correction per support interval. Penalize socket-distance mismatch on a 2 cm scale and correction per interval on a 6 cm scale, balancing their mean squares. The corrections used are 2.35 / 1.61 cm RMS left / right. There is no per-step change in mounting. The shin route keeps its 42 cm length exactly. The comparison thigh keeps its 41.45 cm length exactly. The lower route uses that same 41.45 cm radius as a soft target. Its sphere residual measures how far it misses the radius.

| Comparison, left / right | 3D knee RMS against thigh |
|---|---:|
| Original direction and yaw, no horizontal correction | 14.87 / 15.30 cm |
| Add horizontal correction only | 7.34 / 9.20 cm |
| Refit shaft direction too, retain original yaw | 6.74 / 7.24 cm |
| Fit direction, yaw and horizontal correction | **4.36 / 3.98 cm** |
| Include planted times in the same socket-distance fit | 7.09 / 5.25 cm |

In the walking fit the two directions in the original local shin axes are **(-0.78, 41.77, 4.29)** and **(0.31, 41.91, 2.69)** cm right, up, forward. The extra yaw is +4.76 / -4.28 degrees. These adjustments can absorb integration errors. The 41.45 cm radius is met to 0.73 / 0.54 cm RMS. Against the thigh, the mean difference vector has length 1.95 / 0.75 cm. Removing that one mean from each comparison leaves 3.91 / 3.91 cm RMS. Aligning the launch positions alone gives 5.39 / 6.18 cm. The discrepancy changes through the step.

**How certain is the direction?** Moving the velocity checks by 50 ms either way gives 4.26-4.51 / 4.09-4.46 cm. Opposite starting tilts converge at the original floor. Raise the common height by just 1 cm and two left solutions put the knee 3.33 cm right or 7.21 cm left of the pivot in the original local axes. Both meet the radius within 0.78 cm RMS. They miss the thigh by 7.92 and 4.57 cm respectively. The thigh contributes real directional evidence.

Starting vertically below the standing sockets instead gives 4.52 / 4.29 cm. The walk runs to 35.27 s left and 34.70 s right, including transitions. The left thigh at 29.47-30.52 s is excluded from scoring. The shin signal continues. No optical knee position is available.

### Estimating both opening pivot sites without fitting to the thighs

**The second route also puts the pivot farther back and the knee ahead of it.** Keep the original common pivot height, freeze each ski offset in board coordinates and let each leg choose one horizontal starting site. Use the same hip-distance and integration test over the planted sequence and all 12 steps per side together. Each leg retains one 42 cm direction and one extra constant yaw. This new fit uses the thigh rotations only when scoring the result. The earlier alignment still used the whole recording. The room alignment and original floor still come from the earlier reconstruction.

![Room-forward knee paths from the shin and from the thigh, using one origin per side](results/figures/05_062741_common_height.png)

| 062741 | Left | Right |
|---|---:|---:|
| Pivot shift from the original, room forward | -5.17 cm | -2.22 cm |
| Knee from shin at rest, room right, up, forward from the new pivot | -1.00, +41.49, +6.47 cm | +0.12, +41.67, +5.29 cm |
| Knee from thigh at rest, same origin and axes | +0.20, +41.94, +4.82 cm | -0.64, +41.66, +2.53 cm |
| Planted 3D RMS gap | 2.18 cm | 2.19 cm |
| First swing 3D RMS gap | 3.06 cm | 2.26 cm |
| Full walking 3D RMS gap | 3.34 cm | 3.90 cm |
| Turns from 23.55 s, 3D RMS gap | 3.67 cm | 4.28 cm |

Opening averages cover 2.01-3.79 s. The first right swing spans 16.90-17.43 s and the left 17.48-18.53 s. Extra room yaw is +5.15 / -4.29 degrees left / right. Horizontal corrections are 1.55 / 1.32 cm RMS per interval. Opposite initial shaft tilts converge to the same solution. Moving support checks by 50 ms changes the walking gap to 3.28-3.35 / 3.98-4.90 cm. Raising the assumed height by 0.53 cm gives 3.13 / 4.53 cm. With height entirely free, it rises 6.63 cm and misses the thighs by 12.21 / 17.39 cm despite matching the required hip radius to roughly half a centimeter. This is why the floor matters.

**Cross-check of the other fitted sites.** Import the site and direction from the full-body acceleration fit. Its earlier use of the thigh makes this a conditional check. With the original directions and sites as baseline, allowing both versions to refit the same horizontal corrections and one yaw against hip distance gives walking gaps of 6.77 / 5.11 cm before and 4.51 / 2.98 cm after the change. Freeze the original corrections and yaw exactly and the new pair gives 7.16 / 3.87 cm. The right improves more consistently. The calculation uses the knee minus one 42 cm shaft vector for the pivot and adds the frozen board offset once. Neither the 5 cm rendering offset nor a second sole correction enters this path. Substituting only the server's 5.77 degree slope on the 42 cm shaft gives 5.46 / 3.99 cm with equal refitting.

## Knee direction across recordings

**These additional fits test a different assumption.** The 17 [original case records](#recording-index) retain revision 3 throughout. In those records the main estimate uses a wear-informed center and a primary shaft convention. The study below instead freezes the pivot-to-board vector estimated from the planted signal and asks what one shaft direction per leg would explain. Each trial keeps its own direction, center and bone lengths constant. No frame-by-frame remounting is allowed.

A bend tells us how the tracker moves around a stationary pivot. The pivot itself is **above** the point on the sole. Rotation about it says little about its absolute starting location in the room. A walking swing adds faster rotations and a second route to the moving knee. Compare it with the thigh and socket. Measure **forward** from the pivot separately from **outward**, and check both against the line joining the socket and pivot.

**For 062741, the six centimeters point forward.** In the simultaneous fit the left and right knees are 6.02 and 6.63 cm forward of their respective standing pivots, and 1.64 and 1.84 cm outward. Those are room projections of the same leg, measured from its own pivot. The knees are 23.15 cm apart and the pivots 19.67 cm apart. The total difference is 3.48 cm.

Project the two hip sockets straight toward their corresponding pivots and compare at knee height. The fitted knees lie just 0.22 and 0.27 cm outside those sloping lines. Relative to vertical lines through the knees, the left board sits 0.88 cm farther out and the right board 0.95 cm farther in. Both sit outside their own ankle pivots. A board can be outside an ankle and inside the knee’s vertical projection at the same time. Neither the projection nor a mechanical joint-to-joint line measures tibial curvature.

![Front and side projections of the same legs, with standing constraints and walking residuals](results/figures/06_knee_directions_17.png)

### Can the motion distinguish a vertical leg from a wide stance?

For each recording fit one sensor-to-pivot vector to the planted bends alone in board axes, without a side or front constraint. Hold that vector, the 42 cm pivot-to-knee distance and the 41.45 cm thigh throughout. Refit the two directions and one common-floor site per foot with the same trajectory penalties and contact schedule as the 062741 experiment. Only the opening mean of each direction is constrained in the comparison rows. The knee can move normally in the rest of the recording. The results are acceleration error in m/s², 3D RMS over both shins. The 17-file columns are medians, with one vote per recording.

| Standing constraint | 062741 bends | 062741 walk | 17 files, bends | 17 files, walk |
|---|---:|---:|---:|---:|
| Vertical in both projections | 0.065 | 0.714 | 0.065 | 0.849 |
| Zero outward, forward free | 0.065 | 0.447 | 0.065 | 0.495 |
| 6 cm outward per side, forward free | 0.065 | 0.453 | 0.065 | 0.484 |
| Both projections free | 0.065 | 0.443 | 0.065 | 0.469 |

Going from zero outward to 6 cm outward in 062741 changes mean standing knee width from 22.99 to 23.50 cm. Pivot width instead changes from 22.99 to 11.50 cm. A much narrower assumed foot spacing can absorb most of the proposed difference. Static lateral position is weakly observed. In contrast, requiring a vertical leg in both planes degrades walking across the cohort.

The free-height fit gives median 6.02 / 7.21 cm forward and 5.05 / 3.77 cm outward. Total knee-minus-pivot width has median 8.28 cm, ranges from −1.11 to +15.60 and is positive in 16 of 17. Requiring the previous floor height instead gives 3.48 cm median, with several fits reaching the iteration cap. The per-wear geometry is sensitive to site and floor. These repeated measurements share a wearer and model assumptions. They do not describe other people.

The original-axis control and joint fit both use the same bend-derived centers. Median walking thigh error changes from 0.456 to 0.401 m/s², shin error from 0.761 to 0.469. During bending the thigh changes from 0.077 to 0.079 and the shin remains near 0.065. The thigh orientation adjustment during bends rises from 1.17° to 1.44° RMS. Across 34 legs the median gap to the **unfiltered native** shins during travel goes from 2.283 to 2.165 m/s². Matching both at 3.5 Hz gives 0.761 to 0.480 per leg. The point-by-point native comparison retains impacts and repeated rows. It rotates measurements at their actual times and interpolates the prediction.

### What transferred?

The fixed sole during a bend is an input. For a more informative check, omit both shin acceleration traces and their walking-support updates during one half of walking, retain the measured rotations, and score the omitted signals with a 0.20 s guard. Earlier calibration and masks still use the full file. Compare the earlier directions and newly fitted directions under the same omission.

- Omit later walking — 16 stable runs, 16 improved, 1.546 → 1.045 m/s².
- Omit earlier walking — 17 stable runs, 17 improved, 1.412 → 0.962 m/s².

The 051622 later-omission fit retained a large final angular update after further iteration. Its score improved, but the inferred geometry kept changing. Exclude it from the stable subset. The stopping threshold for this check was 0.0002 rad (about 0.01146°). The rechecked 051622 fit still had a 0.069° final update and its shaft vector moved as much as 7.27 cm from the first calculation. The separate fit without later movement failed the strict update tolerance in all 17 and is not used to infer a unique width. The nearly identical bend scores in the table are more informative about what bends cannot resolve.

### Why the other reconstruction finds a wider stance

The supplied comparison’s free-shaft method subtracts separately fitted sensor-to-pivot and sensor-to-knee vectors in a shared bend-defined standing convention. They need not make a 42 cm chord. For 062741 the resulting left and right lengths are **38.20 and 42.28 cm**. Its own outward components are 5.07 and 3.83 cm, totaling 8.90 cm. Forward components are 11.87 and 10.34 cm. Its cohort result, around 13 cm wider in total, is an effective acceleration geometry. Forcing the same 062741 vector directions to 42 cm and refitting the common-floor trajectory yields 10.87 cm wider, at the cost of increasing walking shin error to 0.529 and bending thigh adjustment to 2.47°. The two approaches use different constraints.

**Which ankle?** The comparison above uses a pivot 42 cm below the knee, with 7.49 cm from that pivot to the sole. The nominal Auto-Mount calibration decomposition is 43.30375 + 6.18625 cm. In 062741 changing just this split and preserving the 49.49 cm total gives 1.15 / 2.06 cm outward and 6.11 / 6.70 cm forward. Sites move back 4.55 / 4.16 cm, compared with 4.16 / 3.81 cm originally. At the old floor height they move back 3.34 / 3.07 cm versus 3.00 / 2.72 cm. The server skeleton’s separate 5 cm posterior shift to a lower-leg endpoint is paired with a forward foot offset. It does not measure knee displacement. The Auto-Mount motion residual omits it. Adding 5 cm to one definition cannot be used to subtract 5 cm of anatomical flexion from another.

### Is the right shin noisier?

The 3–6 Hz variation is present in the recorded orientation. Differentiate consecutive measured rotations on the 100 Hz grid, apply a continuous zero-phase third-order band-pass, then compare the same valid low-hold samples on both sides. Use headset height within 5 cm of the bend minimum, trim 0.10 s at either end, require vertical speed under 0.14 m/s and both slow shin speeds under 18°/s. The right side exceeds the left in 16 of 17, with a median within-file ratio 4.66. The broader low-hold mask gives 4.74. The earlier 2.65 ratio used a different spectral estimator and sample selection. During walking the median ratio is 0.96. In 062741 it is 3.05 in calm holds and 1.16 during travel. No independent gyroscope or tissue measurement distinguishes muscle activity, strap motion, fusion response and vibration here.

### Same motion under the alternative assumptions

These are **standing knees relative to their own ankle pivots**, in optical room axes. The main columns use the newly estimated common height. Right is outward for the right knee, left for the left. A negative outward value means inward. Width is knee separation minus pivot separation, the sum of those signed outward components. The old-height column refits the horizontal sites but retains the revision 3 height. The last column compares walking shin RMS in m/s², first with the original direction, then with the fitted one. Both use the same bend-derived sensor offset.

| File | Forward L / R cm | Outward L / R cm | Width cm | Old height cm | Shin RMS before / after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 133451 | +6.36 / +6.86 | +6.29 / +7.67 | 13.96 | 6.62 | 0.737 / 0.453 |
| 140054 | +4.49 / +5.09 | +6.96 / +8.22 | 15.18 | 6.57 | 0.650 / 0.452 |
| 051622 | +5.48 / +7.11 | +7.85 / +7.75 | 15.60 | 4.31 | 0.808 / 0.538 |
| 073346 | +7.31 / +8.49 | +4.23 / +6.13 | 10.35 | 6.07 | 0.805 / 0.424 |
| 091304 | +7.00 / +8.86 | +4.74 / +5.74 | 10.48 | 5.82 | 0.865 / 0.465 |
| 040657 | +7.09 / +8.68 | +5.50 / +4.66 | 10.16 | 4.57 | 0.939 / 0.513 |
| 075400 | +4.03 / +4.53 | +4.52 / +3.77 | 8.28 | 4.69 | 0.704 / 0.550 |
| 052646 | +5.51 / +8.39 | +7.68 / +4.29 | 11.97 | 3.08 | 0.631 / 0.418 |
| 055348 | +7.40 / +7.21 | +3.14 / +6.43 | 9.57 | 3.55 | 0.761 / 0.474 |
| 064238 | +8.95 / +9.69 | +2.25 / −3.36 | −1.11 | −0.26 | 0.887 / 0.497 |
| 064538 | +4.13 / +8.89 | +6.85 / +1.07 | 7.92 | 3.24 | 0.708 / 0.453 |
| 074143 | +6.28 / +7.18 | +2.27 / +1.12 | 3.38 | 1.69 | 0.636 / 0.393 |
| 011126 | +5.73 / +5.83 | +4.23 / +2.49 | 6.71 | 3.48 | 0.671 / 0.469 |
| 043807 | +6.78 / +8.56 | +5.11 / +0.76 | 5.87 | 2.09 | 0.984 / 0.571 |
| 043928 | +5.41 / +7.79 | +5.25 / +0.12 | 5.36 | 2.47 | 0.831 / 0.501 |
| 062741 | +6.02 / +6.63 | +1.64 / +1.84 | 3.48 | 1.36 | 0.708 / 0.443 |
| 072519 | +4.12 / +6.61 | +5.05 / −0.32 | 4.72 | 3.39 | 0.806 / 0.563 |

The median values in the old-height column include four fits that did not meet the strict angular-step target, on 040657, 043807, 055348 and 091304. The unconstrained-height direction fit met that target on all 17. These numbers characterize sensitivity to the assumed floor level. They cannot establish bone curvature.

### Heading across the 17 calibration recordings

Use the original paired comparison at the same standing transition sample. The AM body parameter is reported relative to the quiet headset average. Both thigh columns are mean left/right projected forward relative to the **instantaneous** headset. The last two columns subtract left thigh heading from right. Positive is rightward. The microscope uses its fixed local mounts with the room corrections at that same instant. This comparison precedes the ankle-site sensitivity trials.

| File | AM body vs quiet headset | AM thighs | M thighs | AM R−L | M R−L |
| --- | ---: | ---: | ---: | ---: | ---: |
| 133451 | −1.04° | −1.16° | +3.11° | +2.85° | +2.00° |
| 140054 | −1.00° | −0.40° | +1.86° | +0.92° | +0.47° |
| 051622 | +4.43° | +4.30° | +2.40° | +2.87° | −1.37° |
| 073346 | +2.18° | +2.41° | −1.36° | +4.94° | +1.70° |
| 091304 | +3.35° | +4.67° | +2.06° | +6.67° | +0.02° |
| 040657 | −0.81° | −1.03° | −2.28° | +4.21° | −2.45° |
| 075400 | +2.45° | +4.65° | +0.38° | +5.17° | +2.47° |
| 052646 | +0.77° | +1.94° | +1.87° | +2.81° | −2.62° |
| 055348 | −0.94° | −1.34° | +1.33° | +2.47° | −1.54° |
| 064238 | −2.04° | −1.57° | −1.85° | +2.99° | +2.99° |
| 064538 | −0.39° | −0.41° | +0.54° | +1.27° | −3.16° |
| 074143 | +0.60° | +2.45° | +2.20° | +1.98° | −0.43° |
| 011126 | +1.71° | +2.28° | +1.14° | +3.60° | +1.66° |
| 043807 | +2.86° | +4.23° | −0.78° | +4.02° | +1.03° |
| 043928 | +2.71° | +3.27° | +1.07° | +2.90° | −0.16° |
| 062741 | +2.73° | +3.56° | +3.26° | +4.18° | −0.27° |
| 072519 | +5.57° | +6.08° | −1.36° | +5.02° | +1.39° |

AM’s fitted body is right of the quiet headset on 11 of 17, median +1.71°. Its thigh midpoint lies right of the microscope midpoint on 13 of 17, median paired difference +1.14°. Its right-minus-left split is positive on 17 of 17, median +2.99° against +0.02° in the microscope. The repeated split is clearer than a universal whole-body rightward error. The headset is a room reference but gaze can vary independently. With fixed transforms, the walking controller error favors AM in 13 of 17, walking support scatter favors the microscope in 13 of 17, and the median support difference is only 0.03 cm. Neither test establishes anatomical forward.

## Where the offset fails on 062741

**Follow the right shin until 17.01 s, then watch the left at 17.78 s.** When a leg rotates rapidly, the sensor’s distance from the knee matters. An error in that distance changes the predicted acceleration even when the measured rotation is correct. The discrepancy almost disappears when that foot supports the body. It returns on subsequent swings, including backward steps and turns. A single strap slip or steady yaw drift would have to explain this repeated recovery.

![First right and left swings with unfiltered measurements, the two predicted pulses and the reverse test on the first ski bend](results/figures/07_062741_shin_transfer.png)

The pale dots retain each recorded time, room-aligned without a low-pass filter. Dark blue shows the same acceleration on the 3.5 Hz comparison band. Teal uses the **one vector estimated from both bends**. Orange uses the opposite half of walking during the walk, and the full walk for the reverse test. The dotted traces use the final whole-file location. All three are held fixed within each test. The vertical marker uses the 3D error, which can grow even when the forward curves are close.

- **First right swing.** At 17.09 s the rolling 3D mismatch is 1.73 m/s² with the ski vector and 0.85 with the walking vector. The discrepancy starts before the nominal 17.10 s travel cut.
- **Weight transfer.** At 17.89 s the left reaches 2.43 versus 0.65. At that same instant the right has returned to 0.43 versus 0.42 m/s².
- **Walking back and turning.** The difference repeats. The last sustained differences end at 34.47 s on the right and 35.16 s on the left. The forward and reverse steps need no change of anatomical mounting to reproduce the pattern.
- **Run it backward.** Freeze the offset learned during walking, then reconstruct the accelerometer on the planted bends. Its largest excess over the ski prediction is at 5.36 / 5.44 s on the first bend and 15.97 / 13.08 s on the second, left / right.

The marker is the first 0.12 s for which the ski error exceeds the walking error by more than 0.50 m/s² using centered 0.13 s RMS. It is an operational threshold. At 0.25 the first crossings are 16.82 right and 17.52 left. At 0.75 the first right swing no longer meets the duration rule, so its first crossing moves to 18.49 s. The left changes to 17.80 s.

### The same point estimated from opposite ends

Both vectors are measured from the assumed pivot in right, up, forward cm. The primary fit uses one center throughout. Separate fits diagnose which signal each position explains.

| Fit | Left shin | Right shin |
| --- | ---: | ---: |
| Ski pivot only | −2.7, 4.9, 1.7 | 1.1, 2.9, 2.7 |
| Knee during travel | 2.6, 7.0, −5.9 | −3.0, 6.5, −3.1 |
| Whole file with placement cue | −2.4, 4.8, 0.0 | 1.3, 3.6, 0.7 |

In the table below each cell gives **left / right** 3D RMS in m/s². The two ski rows predict the board assuming a fixed pivot. Travel rows use the knee inferred from the thigh. The same shaft and thigh attachment are used in each comparison.

| Interval | Ski vector | Walking vector | Whole-file vector |
| --- | ---: | ---: | ---: |
| Ski 1 | 0.077 / 0.067 | 0.109 / 0.140 | 0.079 / 0.075 |
| Ski 2 | 0.079 / 0.080 | 0.116 / 0.131 | 0.079 / 0.085 |
| Forward, 17.10–19.50 | 1.301 / 1.174 | 0.580 / 0.575 | 1.103 / 0.927 |
| Backward, 19.90–23.20 | 1.239 / 1.086 | 0.654 / 0.482 | 1.062 / 0.855 |
| Turning, 23.55–34.90 | 1.494 / 1.328 | 0.624 / 0.588 | 1.261 / 1.061 |
| Likely support | 0.417 / 0.348 | 0.404 / 0.315 | 0.405 / 0.332 |

The separate vectors are 9.46 cm apart on the left and 7.93 cm on the right. The walking estimate shifts backward and inward. That location can compensate for an incorrect shaft direction or motion of the effective knee center. It cannot establish that the casing moved there. The primary fit instead compromises between the signals, the support assumptions and the known side of wear.

### What repeats across dates

Fit the pivot-to-board vector freely on each recording’s ski motion without constraining its signs. Re-express it in that recording’s fitted shin axes. The table gives the median and the middle half across 17 recordings, allowing different strap placements. The pivot itself is assumed 42 cm below the knee. The inference of right and forward still uses the fitted segment axes.

| Shin | Right cm | Up cm | Forward cm |
| --- | ---: | ---: | ---: |
| Left | −3.38 (−3.78 to −2.66) | 5.39 (4.87 to 6.46) | 1.55 (1.12 to 2.06) |
| Right | 2.14 (0.80 to 3.12) | 3.49 (2.16 to 4.35) | 3.53 (2.93 to 4.13) |

Exclude a recording’s entire date, then take the remaining recordings’ median for each component on that side. The six resulting left estimates range from 2.94–3.63 cm out, 5.31–6.01 cm up and 1.32–1.63 cm forward. Right estimates range from 1.41–2.58 cm out, 3.40–3.79 cm up and 3.48–3.69 cm forward.

On each held date, retain that file’s axes and timing. The other dates’ ski position predicts the bend at 0.0743 m/s² median across 34 shins, close to the local 0.0729. It beats a point on the axis at the same predicted height on 32/34. During travel, the other dates’ ski vector gives 1.353 m/s² knee disagreement versus 0.614 from their walking vectors. Across all legs, fitting the ski position on the same file gives 1.391 in travel versus 0.604 from the opposite walking half. In reverse the walking vector gives 0.112 in the bends versus 0.073 from the ski fit.

This tests a repeated position conditional on each recording’s alignment. It cannot independently verify the pivot or the board’s true distance from bone. **011126 right** is a useful exception. Bend one places the center 0.92 cm inward and 0.81 cm behind the assumed pivot. Bend two places it 2.05 cm outward and 2.01 cm forward. The worn side is known. The exact right shin coordinates are weak even here.

### Does the shin result depend on guessed heading?

**The ski bends favor a point toward the lid on both legs.** The check uses the board's own axes. Positive means horizontally toward its lid in the opening stance. The local +Z normal follows the project convention in `IkStatusSnapshotBuilder.kt` lines 602-608. Both calibrations orient that axis toward the outside on all 34 shins. Its horizontal projection points a median 12.0 degrees away from directly sideways in the fitted pelvis frame.

| Recording and side | Ski, cm | Bend 1 / 2, cm | Walk, cm | AM, cm |
|---|---:|---:|---:|---:|
| 062741 left | +3.00 | +4.86 / +2.26 | -3.31 | -4.47 |
| 062741 right | +1.59 | +1.71 / +1.29 | -3.28 | -4.26 |
| 011126 left | +4.24 | +4.42 / +3.78 | -4.69 | -6.52 |
| 011126 right | +0.06 | -0.95 / +2.42 | -3.58 | -5.38 |
| Median of 34 shins | +3.03 | | -2.70 | -4.02 |

Each entry projects a pivot-to-board vector onto the same horizontal direction for that shin. Ski uses its own raw IMU streams and a stationary pivot. Walk uses the fitted thigh vector, room alignment and nominal 42 cm shaft. AM uses the exported knee lever and the same nominal shaft. These are separate diagnostic estimates.

For 19 of the 20 shins with two bends, both bends favor the lid side. Reversing the signed component, refitting the other two components and predicting the opposite bend raises 3D RMS error in 38 of 40 directions, by a median 0.014 m/s². The two exceptions are **011126 right**. Its pooled value is too close to zero to choose the side from ski alone. Varying the cutoff from 1.5 through 5 Hz or shifting acceleration by up to 20 ms at 3.5 Hz preserves the positive sign on the other 33 shins. The direction is better supported than the distance. After the other two coordinates adjust, a median 1.20 cm change along the lid direction changes predicted acceleration by only 0.01 m/s² RMS.

**A test that removes room yaw.** Use only the vertical acceleration on each side of the walking knee and fit all six board-to-knee components freely. The horizontal projection of the knee-to-board vector points away from the lid on 33 of 34 shins, and on 31 in both walking halves. Early vectors predict later vertical motion better than a fit with zero lid component on 23 of 34. This is a recurring tendency with mixed individual support.

Adding the ski pivot-to-board vector and the walking board-to-knee vector gives a candidate pivot-to-knee axis. In quiet stance it would put the knee a median **6.49 cm toward the lid** from the pivot, with median shaft length 39.63 cm. Rescaling each direction to 42 cm for comparison gives 6.99 cm toward the lid, requiring at least 9.58 degrees of tilt from upright, against 1.25 cm in the fitted opening stance. The projection is diagonal. Along the modeled pelvis side axis the corresponding medians are 5.39 and 1.05 cm outward. On 062741 right, the candidate points 2.54 cm toward the lid yet 0.26 cm inward along the pelvis side axis. This contradiction survives removing heading from both lever estimates. It leaves the pivot assumption, the effective knee center, sensor errors and attachment motion in question. It does not show the actual knee moved by that amount.

**Reproduction.** `independent/normal.py` reads the saved 100 Hz `model` streams, `fixed/body` v3, walking masks from `lowerfollowup` and AM exports from `latest/am`. Rotation U maps board into each device's raw world. Mean standing row U[y,:] gives up in board axes. Remove that component from +Z and normalize. No fitted yaw, bone rotation or signed placement prior enters the ski estimate. The stand, ski and walk labels, contact intervals and per-sensor validity masks are inherited. Raw acceleration and rotations were independently deduplicated and interpolated. The masked 051622 right shin burst is interpolated only for filtering.

Apply the same third-order Butterworth filter forward and backward to linear acceleration and rotation entries at 3.5 Hz. Two centered gradients at 0.01 s spacing give U'' with weights [1, -2, 1] at offsets [-2, 0, 2] divided by 0.0004 s^2. Fit a = U'' p for ski and equal vertical components of a + U'' u for the two walking sensors by equal-weight least squares over valid times. p points from pivot to board and u from board to knee. Walking halves exclude 0.5 s on either side of the median valid travel time. Positive timing shifts use acceleration at t + delay.

## What the bends tell us about the torso

On **[011126](#recording-011126)** the headset averages +0.59° in the opening stand. The forward normal to the line between the controllers points +1.97°. During the two low holds, the chest pitches about 69° and 67°, the pelvis 33° on both, the headset only 9° and 6°. The head turns and pitches separately. During these holds the pelvis twists left relative to chest up by about 3.8° and 3.7°. The visible bend is much larger than the axial turn.

On **[062741](#recording-062741)** the standing hip is 3.12° right of gaze under AM and 6.57° right under M. The room correction shifts the hip 1.28° left and the local mount contributes 4.73° right. Their combined effect differs from 011126. During the folds the chest pitches 72° and 70° at the lows, the waist 70° and 73°, the pelvis 34° and 37°. The headset remains close to horizontal. Twist between pelvis and chest is only about 0.4° and 0.9° left. A projection of the two forward axes onto the floor can exaggerate their difference as either axis approaches vertical. A separate Auto-Mount diagnostic found only a 0.04° change from removing the level-chest term on this recording.

On **[072519](#recording-072519)** the hip goes from 5.15° right of gaze to 1.35° left when switching from AM to M at the same frame. The first low has a chest pitch of about 70° and pelvis pitch near 37°. At the subsequent diagonal reach around 16.11 s the right controller is 21.54 cm from the estimate based on a fixed upper arm and grip. Suppressing that reach only in the assumption of a level chest across the shoulders reduced the reproduced Auto-Mount body turn from +5.57° to +2.59° relative to the quiet headset. This isolates an influence on the calibration. It cannot certify the remaining direction. The later optical discontinuity is a separate event.

In **[074143](#recording-074143)** the low ski posture gives about 66° chest pitch, 71° waist and 40° hip with the headset almost level. The arm reversal at 25.35 s gives a different challenge. The right optical center is 12.34 cm to the side of the modeled elbow, while the grip predicts 12.57 cm in that same direction. Two paths can agree laterally here yet retain a 3.80 cm 3D gap. The later leg lifts are released from the ski constraints.

**Coverage.** A hard contact assumption does not create missing measurements. Across 21,618 locked 100 Hz instants, 1,926 have a masked torso or leg stream, often because of padding. At 062741 the waist mask includes 4.31–5.31 s. Excluded channels lose their acceleration term locally. The remaining sensors and the stated contacts still constrain the pose. There are 73 overlapping swing and support labels among 30,160 leg samples near boundaries. Omitting them moves median knee mismatch by at most 0.005 m/s². The walking feet are unobserved, and the modeled sole can fall below the fitted floor outside the hard lock. Treat candidate support times as approximate.

## How motion and attachment interact

### How much motion did the fit absorb?

The fixed board-to-bone rotation B and center p never change with a sample. The input orientation is the recorded raw board rotation U in its own world, brought into the optical room by Q(t). The directly observed segment estimate is Q(t) U(t) Bᵀ. The model may depart from that estimate, with an explicit penalty on angular size, first and second differences. The departure is an orientation residual. It measures the cost of making the observed motion fit a rigid attachment. Both joints share the same p. In the board frame the vector to the knee minus the vector to the pivot must equal Bᵀ times 42 cm along shin up. The identity was verified on every file.

- Start with the earlier combined alignment and body fit. Q(t) retains the full-file ref_v5 yaw and drift history plus earlier alignment. The inherited small time dependence of B is removed by taking one opening matrix. The present body fit retains that drift history. It alternates one trajectory solve with a static three-axis rotation and three-coordinate center update per board. Six attachment updates and a final trajectory pass left proposed changes below 0.09° and 0.19 mm. All results remain conditional on the earlier calibration and pose.
- The full trajectory uses fixed Nikki lengths, the headset rotated neck offset, seven board accelerations and a weak shoulder signal from the two arm IMUs. The shoulder input was refreshed after the first arm fit. A further refresh at fixed attachments changed the modeled shoulders by a median 0.010 mm RMS and chest orientation by 0.0023°. Dropping the cue gave 0.34 mm and 0.09°.
- Require the two ankle pivots to stay at fixed sites with one shared height during the accepted ski interval, including the returns. Release candidate foot movements in 040657 at 5.85–8.90 s and 075400 at 10.50–11.55 s. Outside that interval, each walking support has its own horizontal location and soft residual scales of 1.1 cm horizontally and 2 cm vertically. Swing is free. The two high lifts in 074143 receive soft support only on the opposite leg.
- The fit compares discrete trajectory curvature with measured acceleration after a 3.5 Hz forward/backward Butterworth filter. Reported motion comparisons apply the same filter to the prediction as to the measurements. The two measures differ, especially on impacts. On the frozen microscope walking trial the training-style error is 0.387 m/s² and the matched error 0.422. The comparisons below use the matched result.

| Seven-board error, median over 17, m/s² | Measured rotations | Adjust root only | Adjust angles only | Both | Orientation RMS | Room yaw RMS |
|---|---:|---:|---:|---:|---:|---:|
| Ski | 0.232 | 0.219 | 0.114 | 0.073 | 0.98° | 0.38° |
| Walk / turn | 0.955 | 0.942 | 0.471 | 0.421 | 0.80° | 0.30° |

The middle columns restore the other component to its measured value after the joint fit. Room yaw RMS is the vertical-axis part of the angular pose adjustment. Both use the same fitted trajectory. With both shin accelerometers omitted from the new last-bend solve, median shin error changes from 0.070 to 0.075 m/s². On the second half of walking it changes from 0.624 to 1.242. In 062741 the corresponding walking change is 0.664 / 0.626 to 1.338 / 1.319, left / right. Much of the walking agreement depends on the shin measurements themselves. Earlier calibration, input rotations and masks still see the whole recording.

![062741 measured and reconstructed shin acceleration with the later-walk omission](results/figures/08_062741_shin_acceleration.png)

### What does a different mounting estimate change?

Freeze the two methods at the same native transition frame. Each acceleration mismatch is in m/s². Each row gives the three selected inputs in order, raw-to-room yaw, local board rotation and local center. Auto-Mount uses exported bounded edge levers before preview adjustment. Both methods get identical pose freedom, support schedule, shoulder observations, angular penalties and fixed proportions. The reported median 3D RMS is across seven body boards. Only the placements and orientations change between input combinations.

| Source of yaw / mount / center | Ski measured → fitted | Walk measured → fitted |
|---|---:|---:|
| AM / AM / AM | 0.224 → 0.093 | 0.780 → 0.343 |
| Microscope / AM / AM | 0.224 → 0.093 | 0.777 → 0.344 |
| AM / microscope / AM | 0.224 → 0.094 | 0.771 → 0.356 |
| AM / AM / microscope | 0.239 → 0.074 | 1.042 → 0.458 |
| Microscope / microscope / microscope | 0.232 → 0.073 | 0.954 → 0.422 |
| AM with alternative socket, shoulder and knee origins | 0.228 → 0.090 | 0.804 → 0.339 |

Substitute only AM’s two shin points in the microscope chain. The walking residual falls from 0.422 to 0.347 m/s², close to the all-AM 0.343. The bend residual rises to 0.081. The movement-specific advantage largely follows the effective point. It does not establish an inward physical placement.

**Can a plausible physical placement be used?** Holding both shins at the other dates’ planted-bend medians gives 0.073 during bending and 0.495 during walking. Shin-only swing residual rises from 0.761 to 0.946 and the required shin angular adjustment from 0.97° to 1.12°. For 062741 those other-date positions are left 2.94 cm outward, 6.01 up, 1.32 forward and right 2.58 outward, 3.45 up, 3.66 forward. They fit the bend reasonably and cost about 0.16 m/s² on the walking shins. They are a useful illustration of the stated wear with uncertainty. Replacing the shin points with other dates’ walking levers gives 0.079 and 0.334 m/s² for ski and walking over the seven boards. The geometry is held constant throughout each alternative. Better knee transfer does not verify casing location.

### What changes in swing?

Use measured rotations and acceleration to transport the thigh and shin observations to the same knee. Fit alternatives on the first half of walking, leave a 0.20 s gap on each side of the midpoint, and score the later half. The median effective position moves 5.68 cm rearward. Substituting just that coordinate takes the median discrepancy from 1.159 to 0.770 m/s². Lateral alone gives 1.105, vertical alone 1.094, and all three 0.628. In 062741, left / right start at 1.279 / 1.117. Fore-aft alone gives 0.748 / 0.857. Transporting instead from the hip IMU through the sockets and thighs gives 1.423 / 1.328. Following the optical headset down the chain gives 1.482 / 1.396. The conflict persists with either upstream route.

Across legs, horizontal RMS is 1.028 versus vertical 0.523 m/s². The error peaks in short pulses. In high-speed swing the median forward component of thigh minus shin is −0.67 m/s² averaged over the selected frames. The unadjusted whole-swing value is −0.09. The largest disagreement follows the fore-aft lever and movement speed.

- A fixed two-axis shaft tilt up to 3° reduces later walking RMS to 0.938, moving the opening sites by 2.2 cm. At 6° it reaches 0.790 with 4.4 cm movement. At 12° it reaches 0.670 with 8.8 cm movement. These trials preserve 42 cm, one board center in the segment and the rest of the chain. They measure site motion without reimposing contact. A visibly bowed bone with unchanged joint-to-joint chord and lever would produce the same rigid kinematics. These measurements do not identify anatomical bow.
- In the 20–55° flexion band, bend versus swing has median shin speed 17 versus 146°/s, 5th–95th percentile relative axial twist spans 5.65° versus 21.02°, and knee mismatch 0.15 versus 1.55 m/s². In 062741 the two deep holds reach about 94°/92° and 93°/91° flexion L/R. Knee spacing grows by about 3.1 and 2.4 cm. Left shank axial angle changes by about 4.4° and 3.5° from stand, right by 4.2° and 3.5°. These angles are in the segment frame. Toe direction was unobserved.
- Within swing, match bins of 45°/s angular speed, 20° flexion and five angular-curvature thresholds. Require 30 matched samples per leg. Median within-leg RMS ratios are 1.00 for turning versus straight, 1.00 for high versus low axial twist, 0.98 for turnout and 1.02 for high-frequency shock. Forward versus backward gives 1.09 on 29 legs. Only one leg had enough overlap to judge extreme sideways splay. Turns alone do not account for the reversal.
- A ±50 ms relative shift search in 5 ms increments gives 1.089 m/s² on later walking when shifting both shin signals, 1.107 for acceleration alone and 1.095 for rotation alone. Reversing acceleration polarity gives 8.73 m/s². At 1.5 Hz the walking lever still lies 4.49 cm back. The recorder saves linear acceleration rotated by the simultaneous raw orientation, before runtime polarity normalization. There is no independent gravity or gyro channel. Packet age uses the last general data tick. Projecting gravity through the observed-to-fitted angular residual gives 0.121 m/s² median, a size check against the horizontal mismatch. It cannot rule out shared fusion errors.
- For a check without differentiating orientation, integrate the raw acceleration at the board between slower boundaries and correct velocity linearly to end at rest. Subtract the measured displacement of the rotating offset. Over 320 accepted walking events the median 3D endpoint difference from measured-angle geometry is 10.89 cm. These are approximate velocity boundaries. The test does not impose final height.

![The walking gain from a static shank-axis change versus the displacement at the ankle](results/figures/09_shank_axis_17.png)

### Which part of rightward yaw is visible?

The headset and hands constrain motion in the optical room without making gaze equivalent to anatomical front. Rotate the measured-angle body rigidly around the optical neck while preserving local geometry. Score the observed controller centers using the same rigid grips. Separately predict the measured neck displacement from both opening supports. The latter requires stationary feet and is restricted to the bends. The changes below are imposed rightward rotations in degrees. The gaps are in centimeters.

| File | Controller error −6° / 0° / +6° | Best added yaw | Neck error −6° / 0° / +6° | Best added yaw |
|---|---:|---:|---:|---:|
| 011126 | 6.16 / 5.40 / 6.22 | −0.11° | 4.46 / 3.48 / 4.71 | −0.39° |
| 062741 | 6.55 / 5.60 / 6.30 | +0.49° | 3.87 / 2.73 / 4.38 | −0.66° |
| 072519 | 8.30 / 7.73 / 8.34 | −0.10° | 4.80 / 3.55 / 4.75 | +0.06° |

A common 6° offset generally hurts both routes. A 3° change often costs only a few millimeters. The estimates share alignment, controller and body inputs with the original solution. These tests reject some gross global rotations more clearly than they identify a unique body-forward convention. A leg-only change leaves the controller route untouched.

In 072519 at the same native transition the chest is +8.20° in Auto-Mount and +3.09° using the fixed microscope mount. The −5.12° change splits into −1.51° of room correction and −3.61° of local mounting. Hip +5.41° versus −1.09° instead splits into −7.74° of room correction and +1.24° local. Over the quiet interval the hands and headset are both within 0.2° of room forward. During the low hold, projected hip-to-chest direction is about 8° left while chest-relative axial twist is about 4° left. A projected heading on a steep chest is fragile. Opening, return and walking estimates differ, especially during the diagonal reach.

An earlier controlled AM rerun isolated a specific dependency. Excluding only the chest roll penalty during the diagonal reach at 15.10–17.40 s moved the fitted body from +5.57° to +2.59° relative to quiet headset. This explains part of that solver's rightward fit. It does not explain the remaining angle or justify applying −3° on every wear.

![072519 optical headset and body inclinations, with measured versus modeled chest, waist and hip signals](results/figures/10_072519_diagonal_reach.png)

### Ground and model limits

The standing and ski support constraint is exact on its accepted frames. The virtual walking sole is different. Its front point extends 49.49 cm down the shank and its rear point is 5 cm behind in that rotating frame. Actual foot roll is unmeasured. Walking support is soft. The front point falls more than 5 mm below the ski plane in 15.8% of valid walking foot-samples, more than 10 mm in 6.25%, worst −2.73 cm. In 062741 the left/right exceed 5 mm for 2.45/0.38 s out of 16 valid seconds.

Keeping all orientations fixed, a constrained smooth vertical root adjustment can bring both points above the same plane. It raises median headset error from 1.43 to 6.62 mm and body acceleration error from 0.421 to 0.459 m/s². The resulting single static update changes the most affected board by a median 0.89 mm per recording, maximum 1.77 mm. This conservative root-only control does not measure actual floor contact or establish that a different shoe model would need the same correction.

### Would re-estimating each room correction change the result?

This check fits one additional yaw per board over the entire file. Positive is right relative to the retained estimate at every instant. Keep B, the 3D centers, geometry, controller grips and existing drift histories fixed. Start from the measured rotations, without the fitted pose corrections or prescribed gaze. Rotate acceleration and orientation together. Match the horizontal accelerations at the rotated optical neck, the two spine links, both hip sockets, knees and shoulders, then both elbow routes from optical controllers. Normalize each link by its mean horizontal energy. No pose-dependent extra yaw is allowed.

| File | Hip | Waist | Chest | L / R thigh | L / R shin | L / R arm | Walking knee RMS, m/s² |
|---|---:|---:|---:|---:|---:|---:|---:|
| 011126 | −0.75° | −1.41° | −0.50° | −1.26° / −0.30° | −2.81° / +0.51° | +2.73° / −3.47° | 1.069 → 1.068 |
| 062741 | −0.87° | −1.32° | +0.37° | −2.40° / −0.89° | −0.54° / +3.19° | +1.19° / −0.72° | 1.104 → 1.094 |
| 072519 | +0.07° | −1.27° | −0.21° | −0.95° / +1.31° | −2.53° / +3.08° | +1.48° / −0.22° | 1.112 → 1.111 |

Across recordings the median absolute correction is 0.37° at the chest and 0.79° at the hip. The right-minus-left shin heading widens on all 17 files, by a median 5.61°. Separate first- and second-half walking fits widen it in 15 and 16 files, but the individual shin corrections differ between halves by median absolute 2.67° left and 3.87° right. This limits confidence in the exact split between shin headings. There are no independent foot rotations.

This diagnostic keeps the existing drift history, so its baseline differs slightly from the tables with room corrections frozen at the standing frame. The all-motion adjustment changes median walking knee disagreement only from 1.105 to 1.098 m/s². Using first-half corrections on the later half gives 1.188 to 1.182. The same full-recording correction worsens free bend-pivot displacement on 16 of 17 files, median 3.57 to 3.72 cm after re-centering each standing position. The updated yaw does not resolve the walking lever discrepancy or support a large common torso correction in 072519. This diagnostic shares earlier alignment, levers and data masks with the main estimate. It is not applied to the primary results.

## Upper arms and controllers with one mounting per recording

**The boards sit on the outer upper arms, about 16.8 cm below the left shoulder and 14.6 cm below the right.** Their outward normals point roughly sideways when the arms hang quietly. In the fitted elbow-hinge frame the same boards sit somewhat behind the shaft. Height and side are better supported than exact anatomical twist. The arm is unmarked, so the two elbow positions below are reconstructions.

| Shoulder to board, left / right | 17-recording medians | 011126 |
|---|---:|---:|
| Down the arm, cm | 16.8 / 14.6 | 17.7 / 15.6 |
| Outward and backward in hinge axes, cm | 4.3 out, 5.6 back / 5.8 out, 5.0 back | 3.7 out, 4.6 back / 4.7 out, 3.8 back |
| Board facing in hinge axes, degrees | -129 / +130 | -131 / +135 |
| Board facing relative to the quiet chest, degrees | -92 / +97 | -91 / +98 |

Forward is 0 degrees, with positive angles to the right. The elbow flexion plane defines the local forward axis. The chest-relative direction also includes rotation at the shoulder. Changing the arm's axial convention rotates the board coordinates and hinge together without moving a single predicted board in space.

### Read the vertical return on 062741

![The controller return from above and from the side in the same moving upper-arm frame](results/figures/11_062741_elbow_return.png)

At 8.90-9.50 s the optical point stays 15-17 cm right of the modeled elbow. The apparent vertical stroke is a **19.7 cm reduction in arm-forward distance**. About 13.2 cm comes from the rotating arm axes. Controller movement and elbow movement account for the remainder. The controller drops only 2.0 cm in the room. The side view reveals a 17.3 cm change along the arm that the top view hides. The projection uses the full upper-arm rotation, including twist.

At 9.50 s the optical controller is 15.38 cm right and 8.96 cm forward. Its modeled counterpart is 8.06 right and 8.75 forward. The inferred wrist is a different point. The optical gap is 7.66 cm in 3D, including **7.32 cm sideways**. The measured point is 41.24 cm from this elbow while the fixed grip is 36.94 cm. With that elbow fixed, no rotation can clear the 4.31 cm length difference. Matching the point by the grip alone would require both a length change and a direction change of 9.3 degrees.

The return repeats. Fitting a constant right grip only to the last 0.60 s of the first rise reduces the RMS position gap there from 6.87 to 1.81 cm and on the second rise from 5.51 to 2.12 cm. On the walking turn at 25.15-27.33 s, the same change worsens it from 6.02 to 9.89 cm. These are diagnostic substitutions, keeping the arm and torso fixed. The reported primary estimate retains one full-recording grip.

### Can a moving shoulder or a different grip remove that gap?

![Shoulder width inferred from the hands versus the width required by the profile, with the corresponding elbow errors](results/figures/12_062741_shoulder_width.png)

Work backward from each optical center through its rotated 3D offset and the measured upper arm. For the primary arm directions and grips, the resulting shoulder centers are 34.37 cm apart at 8.50 s, 39.83 at 8.90 and **42.49 at 9.50**, against the profile's 32.82 cm. The implied span shrinks to 22.72 cm at 25.55 s and grows to 42.31 cm at 26.40 while walking. Those are distances the model would require. There is no direct shoulder-width measurement.

At 9.50 s even a freely translated and rotated shoulder pair with that fixed width leaves at least **4.84 cm RMS error per side**. The closest pair shares the width difference equally, so the bound is half the absolute width discrepancy. Over each interval take its RMS. This gives 4.57 cm on the first exit, 4.19 on the second and about 3.6 during the turn. Changing individual shoulder positions independently, board alignment or grip changes the bound. The selected 074143 curl at 25.35 s gives a smaller 1.93 cm limit. The 072519 reach at 16.11 s gives 8.43 cm.

Across recordings, when **both arms** are between 70 and 110 degrees of estimated flexion during a ski movement, the median RMS width discrepancy is 2.39 cm. Below 45 degrees it is 5.77 cm. The 90-degree hypothesis has support, with imperfect retracing. This angle comes from the rotation-derived elbow-to-controller ray. An eccentric tracking point can rotate around the shaft even when the shaft itself does not move.

| 062741 whole-file alternatives | Width RMS, cm | Elbow gap, cm | Arm vs controller acceleration, m/s² |
|---|---:|---:|---:|
| Fixed full-motion fit | 6.41 | 5.55 | 0.47 |
| Refit constant mount, sensor and grip, 2 cm width scale | 4.92 | 6.91 | 0.50 |
| Same with stronger 0.5 cm scale | 2.68 | 12.64 | 0.76 |
| Optimize just the two grips for width | 2.48 | 18.24 | 1.03 |

The last row turns the two grips by 22 and 26 degrees. It matches one distance more closely while putting the elbow pair in the wrong place. Across all 17, the strong width condition reduces the median width error from 4.42 to 2.51 cm but increases the paired elbow gap from 5.14 to 7.31 cm. The gentler condition gives 3.26 cm and 5.04 cm, with a higher acceleration mismatch. No alternative removes the discrepancy across the full motion.

### A test that ignores any room-yaw error

Let S denote a modeled shoulder, P an optical controller center and O its measured rotation. Let U denote the raw upper-arm board rotation. With a fixed attachment, the vertical component of P minus S must equal the upward row of U times a constant vector to the elbow, plus the upward row of O times a constant grip vector. Any yaw about room vertical leaves that equation unchanged. Solve by ordinary least squares at the same valid times on both arms. Even release both length constraints. Subtract the left equation from the right and allow all twelve coefficients to change. **Every common translation cancels**, including a moving neck or shared shoulder translation. Chest roll remains through the modeled shoulder separation.

On 062741 the most favorable unrestricted vertical fit over the file still misses by 1.76 / 2.16 cm RMS for the individual arms, and 1.28 cm for hand separation. Matching both sides at 1.5 Hz leaves 1.18 cm for separation. Even allowing independently shifted controller position and orientation up to 40 ms leaves 1.24 cm unfiltered. Across 17 recordings the median bilateral residual is about 0.89 cm. Releasing the entire constant shoulder-baseline vector in chest coordinates still leaves about 0.82 cm. Unknown changing torso roll, independent shoulder motion, soft tissue, wrist motion, optical errors and noise can all enter this mismatch.

This rejects an exact rigid explanation of the **whole measured file** by yaw or static mounting alone. It does not explain the 7.32 cm sideways component of a particular frame. Allowing new unconstrained vectors just for the 0.60 s exit brings the right vertical residual to 0.06 cm. The paired width and length tests above address the specific sideways discrepancy.

### What constrains the fit

Use the calibrated 31.43 cm upper arms, 28.44 cm forearms, 32.82 cm shoulder span and 10.84 cm drop. Use the same chest and shoulder trajectory as the leg and torso reconstruction. For each upper arm start from the previous room alignment, keeping its reference-derived heading history. Estimate one additional room yaw, one local board rotation and one shoulder-to-board vector. Fit one fixed 3D controller offset in controller axes. Match the upper-arm acceleration transported to the shoulder against the mean of the chest and head routes. Then solve the two routes to the elbow using optical position, rotation and acceleration, and jointly refine all constants. Use scales of 0.15 and 0.45 m/s² for shoulder and elbow, 5 cm for endpoint closure and 3 degrees for the hanging-arm prior. These are modeling choices. The direct vector residuals reproduce the compressed fit objective. The hinge frame is estimated from the first bend, except for 074143's wider 24.40-26.14 s curl. The roll axis fits the controller orientation under a hand-reach bound. It is not observed anatomy.

The body uses an earlier arm-to-shoulder acceleration estimate as a weak 3.5 Hz cue. The final arms are then refitted on the resulting torso. Keeping the sensor attachments and refitting the body pose **without** this arm cue changes median full-file acceleration mismatch at 1.5 Hz from 0.132 to 0.147 m/s². It stays below the controller route's 0.402 on all 34 arms. This checks direct reuse in the pose fit. The attachments and alignment still share observations. The change between the last two estimates of the shoulder cue was 0.0034 m/s² median against a 0.30 scale.

**Sensitivity of one static arm estimate.** Refitting only travel moves the sensor-frame lever by 0.76 cm median relative to all motion. First and second bends alone move it by 2.81 and 3.12 cm. A 2 cm fore-aft perturbation of both shoulders preserving width and neck distance changes it by about 0.5 cm. Removing elbow acceleration changes it by 0.42 cm. Removing the hanging-direction prior permits a 6.56 degree change in local orientation while the sensor-frame lever moves only 0.13 cm. Fitting the hinge on bend two instead changes its angle by 4.1 degrees median and its lateral coordinate by 0.36 cm. Travel alone is weak for the hinge, changing the angle by 24 degrees median. These differences measure sensitivity to the chosen evidence. Absolute anatomical errors remain unknown.

The arm signals favor a repeatable, posture-dependent discrepancy. No separate marker tracks humeral rotation, scapular translation or the anatomical wrist. A gain learned from another person's or another motion's skin deformation would not identify which one moved here. A clean 90-degree return is useful for calibration, but a full-file fit still needs the return, extension and travel checks.

### Does an ideal hinge work if we let the hand rotate?

**Near 90 degrees, often yes. Across the return, one fixed plane is too restrictive for this reconstruction.** Keep the same modeled elbow. Use only bend two near 70-110 degrees to choose a straight-through-elbow direction for 062741. The upper-arm axis and that direction define a plane. Let the wrist land anywhere on a 28.44 cm circle in the plane. Let the optical origin point in any direction from the wrist, independently at every sample. This is more freedom than one rigid grip offers. The near-90 reference is a test plane from the measured controller path, not an independently observed anatomical axis.

![Minimum wrist-to-controller reach across a bend, walking turn and curl](results/figures/13_hinge_reach.png)

The **13.46 cm allowance** is the length of the profile's default hand-offset vector, computed from the 3.5 and 13 cm components in etalon/user_proportions.json. The hand offsets are defaults. There is no measurement placing the optical tracking origin exactly that far from Nikki's wrist. Treat the number as an explicit assumption. All larger allowances below are diagnostic only. The body dimensions in the fit stay fixed.

- On the first bend the points at 70-110 degrees stay within this allowance on both sides. At 9.50 s the left and right optical positions are 11.77 / 13.89 cm out of the reference planes. Including displacement within the plane, the nearest possible wrists require 16.79 / 17.35 cm of reach. The excess is 3.33 / 3.89 cm. An extra 2 cm leaves 1.33 / 1.89 cm. An extra 4 cm clears that frame. On 074143 at 25.35 s a plane from the preceding ski bend requires just 11.79 / 10.86 cm.
- **At 9.50 s alone**, the best plane can pass through the controller vector. The minimal reach is simply its length minus the forearm length. On the right that is 12.80 cm. The point can fit by rotating the plane to +59.8 degrees instead of the earlier +8.5 degrees. On the left it is 13.66 cm at -53.2 degrees, only 0.19 cm over the allowance. That small excess is too sensitive to hand geometry to interpret. The right-hand conflict at that instant comes from keeping the earlier plane.
- **Across all valid times**, even the best single roll on 062741 leaves at least 1.32 / 1.25 cm RMS reach excess. Adding 2 cm leaves lower bounds of 0.53 / 0.47 cm. Adding 4 cm reduces both to about 0.13 cm RMS, with individual misses of at least 2.11 / 2.04 cm somewhere in the file. The remaining average is small. This rules out exact agreement for that elbow path and plane model, without isolating the anatomical cause.

To repeat, compute the shortest wrist-to-point distance as the hypotenuse of the perpendicular distance to the plane and the difference between the projected radius and forearm length. For each fixed plane calculate the RMS of positive excess over the allowance. Sweep all distinct rolls in 0.25 degree increments. Subtract the maximum wrist motion over half a grid step, about 0.062 cm, for the conservative bounds. This even permits backward flexion. An effective carrying angle, a different upper-arm direction or a moving elbow can relax the result.

As a separate test, fit a constant shaft direction in controller coordinates and a fixed centered hinge plane to rotations throughout each file, retaining one grip offset. Project that shaft into its nearest in-plane direction while keeping the rotation-derived wrist-to-controller offset. Across 34 arms this attempted correction increases median controller-position RMS from 5.10 to 6.24 cm and the controller-route board acceleration mismatch from 0.40 to 0.51 m/s². The motion near 90 degrees is useful guidance. Making all poses follow a perfectly centered plane is unsupported.

### Did the filter create the arm disagreement?

**The sensor supports the shoulder path more closely during the disputed movements.** All 110,484 native rows were checked against the capture hashes. The recorder reported no dropped rows across these 17 files. On 062741 the 8.90-9.50 s return had 97 optical updates and 86 changing right-arm rotations. That return, the 25.15-27.33 s walking turn and 074143 at 25.17-26.14 s all retain complete support. On 011126 the first walk has a brief stale-arm event near 25.82 s. The stricter mask leaves 19.99 s left and 21.49 s right out of 22.50 s of travel.

![Raw arm accelerometer readings and two predictions compared with a local integral](results/figures/14_arm_native_acceleration.png)

The lower row uses the original irregular timestamps. Predict the board position once down from the shoulder and once up from the controller with the same fixed grip and arm geometry. Average measured acceleration in a 0.80 s squared-Hann window and apply the discrete second derivative of that weight to positions. This follows integration by parts. It avoids subtracting near-identical positions to form noisy instantaneous accelerations. Each window includes evidence up to 0.40 s either side. The two routes share measured rotations and full-recording estimates. The arm IMU also contributed to the upper-arm offset and to the torso fit. The lower-row values are RMS magnitudes of 3D acceleration error at the board, shoulder route first and controller route second. This tests consistency, without providing an independent measurement of the shoulder. The upper row shows the controller-derived prediction carried all the way to the same board at 1.5 Hz.

The shoulder prediction has smaller three-dimensional error in all 34 arms during travel and all 20 arms on a second bend. During travel its median RMS error is 0.16 m/s² against 0.46 from the controller. At 062741's right-arm exit the controller route requires a forward pulse near 9.1 s and a reversal near 9.4 s that the sensor does not support at that amplitude.

- **Matched bands.** Resample the native signals on a 200 Hz grid by shortest-path SLERP and linear interpolation. Keep the saved per-record optical timing. Compare raw room-aligned board samples to a band-limited shoulder prediction, then filter both with the same third-order Butterworth forward and backward. At 1.5 Hz first-bend median RMS is 0.32 m/s² raw and 0.10 matched. Travel is 1.09 and 0.16. The matched controller-versus-arm elbow gap rises from 0.46 to 1.19 m/s² as bandwidth widens from 1.5 to 3.5 Hz. The mismatch is present even in the smoother band.
- **Timing.** Retain the supplied masks and remove 1.25 s around stale or disconnected samples, pauses, optical jumps, prolonged freezes and file boundaries. Shift each optical signal independently and together by -40 to +40 ms in 5 ms steps. Positive evaluates that stream later. The whole-controller shift minimizing first-bend elbow error makes travel worse on 20/34 arms. Shifting orientation alone worsens 25/34. No additional shift was applied.
- **Reversal.** Match descending and rising samples by the angle between the upper arm and the controller-rotation ray, within 3 degrees of 90. On 32 first-bend pairs the median absolute lateral change is 3.11 cm. The modeled change from the rotating off-axis part of the grip is only 0.57 cm. At 70-110 degrees, arm-versus-controller acceleration error is larger while opening in 25/33 first-bend pairs, but only 7/19 walking pairs. The first-bend median position gap is 3.75 cm at 70-110 degrees and 5.06 cm below 45 degrees.
- **Wrist check.** Screen controller angular velocity relative to the arm for motion outside both the elbow hinge and the inferred shaft. Require at least 35 deg/s total and compare below versus above 20 deg/s extra motion, with 3.5 Hz orientation smoothing. The quieter group agrees better at the elbow on 8/12 comparable first-bend arms and 11/18 walking arms. The screen does not prove a locked wrist. A wrong hinge, upper-arm twist and a moving wrist can all affect this comparison.

As a separate yaw-independent check, fit 12 unconstrained coefficients to the vertical hand separation minus vertical shoulder separation, using the upward rows of both raw IMU and controller rotation matrices. The residual is 0.89 cm median before filtering and 0.79 cm after 1.5 Hz matching. 062741 gives 1.28 / 1.18 cm, 011126 gives 0.89 / 0.83 cm. Even this relaxed fit leaves a measurable inconsistency.

## Why a fast curl can look less radial

**The fast curl is genuinely farther to the side in the elbow camera. Speed alone does not explain it.** On 074143 the right controller crosses an estimated 90° while opening at 11.43 s in the ski rise and 25.52 s in the curl. Its optical center is 5.79 and 16.82 cm to the right of the modeled elbow. The upper arm is also in a different pose, about 69° versus 12° away from vertical.

![Right arm opening through the same estimated bend during a ski rise and a faster curl, with optical center, rotation prediction, inferred shaft and filtering check](results/figures/15_074143_curl_speed.png)

The plotted optical samples are unsmoothed. For each native sample, subtract the modeled elbow and undo the full upper-arm rotation, including twist. The figure uses the existing 074143 clock alignment of optical time t minus 50 ms, with the modeled elbow and rotation interpolated to the corresponding instant. Shifting controller positions a further ±50 ms at fixed arm times still leaves at least 9 cm between the two lateral readings. No additional shift is applied.

### What would a perfect hinge draw?

In a camera rigidly following the true upper arm, whole-arm rotation cancels. With the hinge axis exactly left-right, a forearm flexing in a plane through the elbow traces a radial line when viewed down the upper arm. A controller mounted off the shaft at fixed roll can trace a **parallel, displaced line**. An incorrect fixed roll of the camera turns that line but cannot straighten a curve. Rotation about the forearm can move an off-axis controller without changing the shaft direction. A tilted hinge, variation between strap and bone, an erroneous elbow origin and wrist movement can also change the projection.

A tangent far from zero is possible if the projected direction changes at nearly constant radius. Constant elbow bend and whole-arm twist alone cannot draw that arc after exact compensation. Gemini's 074143 left “90° pocket” pooled three disjoint intervals with estimated flexion from 61° to 120°. The tangent therefore combines several poses.

On the right curl return, 25.17–26.14 s, the native path's free line runs almost parallel to forward at −1.0°, about 15.7 cm to the side. A line forced through the elbow reads +34.2° with 6.22 cm perpendicular RMS. At the two 90° crossings the 11.03 cm lateral difference decomposes under one grip fit into 5.98 cm along the inferred shaft extended to grip depth, 1.61 cm from its rotating perpendicular offset and 3.44 cm unexplained. Only the sum is fixed by the optical positions and the chosen elbow frame. The shaft remains a model estimate.

### Separate movement speed from pose

Use the angle between the upper-arm direction and the rotation-derived grip ray to find complete 70–110° passages. Use a 4 Hz forward-backward filter for finding crossings only. Compare the same arm, file, flexion direction and five angle targets in 10° steps, with at most 3° mismatch per target. Measure speed as 40° divided by crossing time. Keep the highest speed ratio of at least 1.5 per arm and direction.

- **56 matched pairs in 16 of 17 files** gave median speeds 76 and 190°/s. The absolute lateral offset at 90° was 7.1 versus 11.3 cm, but median upper-arm elevation also changed from 53° to 8°. The five-angle 3D controller gap was larger in 38 pairs.
- **11 closer posture matches in five files** remained after requiring upper-arm elevation within 10° and chest inclination within 15°. The median paired increase in absolute lateral offset was just 0.21 cm. The 3D gap increased in only 3 of 11. Matching on the position-derived bend or inferred shaft instead leaves small groups and changes the lateral estimate. None shows a larger median 3D gap for the faster motion. This is limited coverage, particularly for very fast movements in the same posture.
- The apparent shortening of the rotated grip at the 90° sample increased in **11 of 11** posture matches. The peak shortening within the passage increased in 9 of 11. At the illustrated fast crossing a 1.5 Hz average of the rotating world vector loses 3.8 cm of length. This affects smoothed geometry. It cannot create the sideways displacement already present in native positions. Keep the linear filter for matched acceleration and use the original rotations for geometry.

**Changing the crossing definition.** Below, each difference is the faster movement minus the slower one, in cm. Use the same angle criterion on both passages. Pose matches elevation and chest inclination. The stricter comparison also matches axial twist. The lateral column uses absolute sideways distance from the modeled elbow at the crossing. The last column uses the full 3D discrepancy at all five angular targets. The groups overlap and are small.

| Angle from | Matching | Pairs / files | Δ lateral | Δ shortening | Δ 3D gap |
| --- | --- | ---: | ---: | ---: | ---: |
| Grip ray | Pose | 11 / 5 | +0.21 | +1.87 | −0.35 |
| Grip ray | Pose and twist | 10 / 5 | +1.38 | +2.30 | −0.34 |
| Optical point | Pose | 9 / 4 | +2.09 | +1.91 | −0.24 |
| Optical point | Pose and twist | 8 / 4 | +2.86 | +2.70 | −0.56 |
| Fitted shaft | Pose | 13 / 7 | +0.15 | +2.22 | −0.36 |
| Fitted shaft | Pose and twist | 11 / 6 | +0.94 | +1.86 | −0.78 |

### Check the controller lever and the shoulder claim

Across the 34 arms, evaluate one constant elbow-to-optical-origin vector per hand, using the same body, masks and 1.5 Hz acceleration comparison. Medians use all valid motions in each recording.

| Vector used in the same arm reconstruction | Length, cm | Optical gap, cm | Elbow acceleration gap, m/s² |
|---|---:|---:|---:|
| Position-only least squares | 40.03 | 5.05 | 0.432 |
| Combined fit used in this handbook | 39.78 | 5.10 | 0.402 |
| Acceleration-only least squares | 38.43 | 6.47 | 0.378 |
| Gemini stage 2 vector substituted here | 37.11 | 7.84 | 0.407 |
| Combined direction with 41.94 cm length | 41.94 | 5.47 | 0.429 |

The 41.94 cm value is a fallback. Gemini stage 1 adds 13.5 cm to the 28.44 cm forearm. Stage 2 starts from 36.44 cm and uses soft penalties outside 25–50 cm. The controller point is not a measured wrist. The effective length depends on the criterion. A high filtered correlation can coexist with poor position closure.

On 062741 the right-hand return from 8.90–9.50 s has a 6.87 cm position gap. Its rotating-vector shortening peaks at only 0.12 cm. On the walking turn, 25.15–27.33 s, the gap is 6.02 cm and peak shortening 2.17 cm. The cited Gemini bend-one fit stops at 8.88 s, just before the disputed return.

In Gemini's reverse camera, subtracting the elbow computed from that same controller position cancels the position algebraically. The resulting position trace equals the rotation ray on every sample of all ten supplied stage-one arms. The distance from a fitted line to zero cannot measure a clavicle slide. Even the stand-relative forward residuals in those files are +4.93 / +0.63 cm on the 062741 bend and +3.99 / +4.05 cm on 074143. On our 074143 fit, the corresponding change points backward, −5.63 / −4.09 cm. The direction is sensitive to the assumed mounting, grip and shoulder route. **The reported 8–22 cm forward shoulder movement is unproven.**

### The lower left hand

Using native optical positions on common valid times, the left controller is lower in all 17 standing intervals and all 17 bends, and in 16 of 17 travel intervals. Median left-minus-right heights are −1.51, −2.65 and −2.41 cm. The remaining travel difference is +0.04 cm on 064238. Gemini's paired 040823 “stand” value of −54.45 cm is not comparable to two hands hanging down. During bends the inferred wrist and elbow asymmetries in our reconstruction are only +0.20 and −0.17 cm at the median. Those points are modeled. The real optical height difference cannot identify static leg asymmetry, pressure on either foot or shoulder position by itself.

**What is resolved?** The upper-arm attachment and gross motion have useful support. The exact humeral twist, wrist path and source of every remaining centimeter do not. For a repeat check retain the moving-frame optical point, the rotation prediction and their difference separately. Use the same angle and movement direction, then repeat with arm elevation controlled before attributing any difference to speed.

The matched events, alternative grips and controller checks are recorded in `fastarms/crossings.csv`, `fastarms/pairs.csv`, `fastarms/routes.json`, `fastarms/controls.json` and `fastarms/gemini_audit.json`. The [settings appendix](#offline-reconstruction-settings) lists the exact crossing criteria.

## Method and test ledger

**This is the record of what we tried, including the small effects and the paths we dropped.** Follow the [operator procedure](#operator-procedure) to reconstruct a new recording. Use this ledger when deciding what to vary, which signal could settle a disagreement and what an earlier result actually tested.

[Inputs and frames](#inputs-and-frames) · [Earlier calibrations](#earlier-calibrations) · [Auto-Mount tests](#auto-mount-tests) · [Torso and heading](#torso-and-heading) · [Planted and moving legs](#planted-and-moving-legs) · [Shoulders and arms](#shoulders-and-arms) · [New geometry and arm controls](#additional-geometry-and-arm-controls) · [Version decisions](#version-decisions)

**Used** means the final reconstruction includes that operation or assumption. **Check** means a separate diagnostic, with the original solution retained. **Earlier** marks a result from a different fit, geometry or test period. **Rejected** describes a calculation or inference that failed its intended test. Historical numbers below reproduce the reasoning at that stage. Only the fixed-attachment revision supplies the [17 recording records](#recording-index). No earlier comparison is a second vote for an absolute physical location.

### Inputs and frames

| Test | How to repeat it | What changed and what to keep |
|---|---|---|
| Used · Recording identity | Match raw-file hashes, dates, native times, device roles, lens poses, software version, reset counters and saved dimensions. Deduplicate library, scratch and portable copies. | Twelve library and five context-identified copies give 17 distinct calibrations on six dates. A file and its later wear session validate different things. No recorder rows reported lost. That alone says nothing about repeated sensor values. |
| Used · Packet continuity | Count updates separately for quaternion, acceleration and optical channels. Inspect packet age, gaps, non-unit rotations and simultaneous optical jumps before resampling. Retain the native index. | A short stale waist interval overlaps the first descent in 062741. The 064538 left controller has a local discontinuity. Affected signals lose their own weights while neighboring clean motion remains usable. |
| Earlier · Impulse and padding | For the 051622 right shin inspect the roughly 89.5 m/s² impulse at 23.08 s. Replace 23.04–23.13 s for filtering only. Keep the 22.50–23.70 s mask and expand margins by 0.5 and 1 s as controls. | With the earlier alignment fixed, the narrow replacement barely changed the additional fit. Widening by 1 s moved a standing direction by up to 0.95° and a position component by 0.68 cm. Masks can remove real information. |
| Used · Signal conventions | Inspect stationary and changing axes. Use xyzw quaternions, shortest-arc interpolation and independent update times. Rotate raw-world linear acceleration by the room correction only. Check both quaternion signs, reset boundaries and the lid normal. | A bone-frame rotation applied twice or a differentiated software reset invents motion. No independent gyro or gravity channel exists in these captures. Preserve raw visual traces and the matched-frequency comparison. |
| Check · Timing and bandwidth | Vary optical position, optical rotation and both together, refitting relevant vectors over identical times. Vary shin signals relative to thigh. Compare native results with matched low-pass bands and a weighted integral over native times. | One sharp reversal can favor a shift that worsens travel. The [arm filter test](#did-the-filter-create-the-arm-disagreement) and [leg timing checks](#what-changes-in-swing) give the signed tests. Retain the estimated per-file clock alignment. No universal extra delay was inferred. |
| Earlier · Clock and frequency traps | Inspect acceleration and rotation step spectra, signed residuals and coherence before trusting broadband timing. Check both directions of movement and the longest uninterrupted interval. Repeat at nearby cutoffs. | The earlier spectral view resampled to 100 Hz and could alias fast motion. The reported short-interval spectrum was a diagnostic. Agreement after stronger smoothing can reflect deleted movement. |
| Rejected · Comparing different points | Re-express board-to-joint vectors from the same joint, transpose the mount if necessary and reverse the back coordinate. Distinguish an inferred sensor center, the lid’s facing, a preview marker, the optical tracking origin and the end of a hand. | The early arm map used a position angle as board facing. A shoulder-relative arm coordinate also changes when the elbow-axis convention changes. The current comparison uses signed local coordinates and raw AM exports before the separate display projection. |

### Earlier calibrations

These tests used **shortened raw inputs** for Stock, the then-current Auto-Mount replay and the offline reference. The current reconstruction uses the whole recording, including later motion. Its movement-removal tests share starting estimates. Keep these two protocols separate.

| Test | How to repeat it | What changed and what to keep |
|---|---|---|
| Earlier · Native prefixes | Cut native samples before loading, masks, interpolation, timing and fitting. For 062741 end at 10.50, 16.65 and 23.35 s. For 072519 end at 9.95, 17.30 and 23.35 s. Freeze the last valid transforms from training. | A single bend gave plausible torso alignment and unstable shin directions. After one bend in 062741 the reference’s extra local leg rotations stayed at initialization while the two shin room corrections moved about −15° and +25°. More motion exposed different axes. |
| Earlier · Reverse transfer | Train on the chronological suffix of 062741 from 9.364554 s and predict the first bend. Move the initial cutoff by ±0.25 s. Retain the timing and pose actually selected for the new stand. | The suffix included walking and a less clean stand. It is a different training set. Early Auto-Mount offsets near 20° survived the small cutoff shift and a second bend alone. Travel materially changed the result. |
| Earlier · Cold versus seeded reference | Clear adjusted trajectories and prior corrections on private copies. Run both native reference passes from raw inputs, then repeat with separately estimated local frames. Compare room alignment, local matrices, evidence flags and applied changes separately. | On an early 062741 cut the shin directions depended strongly on initialization. With walking through 23.35 s the two starting points agreed within about 0.1° on torso and legs. A full-file 072519 arm disagreement remained largely local. Convergence depends on the segment and movement. |
| Rejected · Reset-only Stock | With SHARK disabled, perform a real standing full reset **and** a ski mounting reset. Repeat with default and wearer-side presets and alternative reset instants. Check the transforms on moving frames. | An earlier comparison used only a full reset and the same mounting quaternion for every slot. It could not test mounted Stock. A single tilted-up direction can give a good forward estimate in a clean fold while providing no estimate of the casing’s lever. |
| Earlier · Identical unseen walking supports | Compare first and last 60 ms of each support. Train through the last bend, then include early gait. Score the same 164 later supports, weighting each file once. | Before an extra shin adjustment, mean horizontal motion changed from 6.47 to 3.07 cm for Auto-Mount and 3.74 to 3.45 for the reference. Stock stayed at 3.21. Timing or endpoint choices can reverse small differences. These numbers concern the virtual foot under that protocol. |
| Earlier · Prefix controller and joint transfer | Freeze each shortened fit. Score the later arm centers, knee and hip accelerations using vectors learned only in training. Check both optical hands separately. | The late 062741 turn gave controller RMS 11.18 cm Stock, 6.27 AM and 6.72 reference. All three missed the right hand by about 22 cm on the 072519 asymmetric reach after the shortest training. The early shin lever of about 20–23 cm expanded to 35–36 with walking. |
| Earlier · Yaw-only ankle intervention | Keep geometry, mounting and thigh motion fixed. Fit one common shin room turn, then two separate turns minimizing 3D pivot motion. Freeze on bend one, test bend two and later gait. Repeat with different endpoint radius and rear offset. | In the early 062741 reference case separate turns brought second-low spacing from 17.35 to 25.99 cm. A common turn left 17.35. Across ten repeat files, separate turns improved spacing and later walking in nine. Once gait was already available, only 6/17 improved on a common later support set. Keep as a limited control. |
| Rejected · Midpoint as sole validation | Reconstruct the headset from both held feet. Also retain each endpoint’s vector, the pair midpoint and separation vector. Check the previous stand and the next step. | In the early 062741 second low, opposite horizontal movements of about 5 and 4 cm still gave 1.84 cm head RMS. Head agreement can conceal two wrong leg paths. |
| Earlier · Reference eligibility | Inspect weighted mid-flexion samples and accepted time bins before and after the standing, twist, prone and speed gates. Separate the moving elbow likelihood from calibrated neutral bends. | The early reference leg pass lacked enough useful motion despite ample standing. The smoothed arm heading flag and live neutral-pocket screen answer different questions. A missing update can coexist with a useful manual bend axis. |

### Auto-Mount tests

For the following earlier controlled replays, hold the build and canonical dimensions fixed and change one residual group or one interval at a time. Values in the middle two columns are fitted body yaw in degrees right of the circular quiet headset. They are **new fits for each row**. Differences cannot be added as independent causes.

| Controlled replay | 062741 | 072519 | Interpretation |
|---|---:|---:|---|
| Unchanged calibration | +2.73 | +5.57 | Starting point. The comparison frame uses the instantaneous headset separately. |
| Remove level-chest term everywhere | +2.77 | +2.26 | A 0.04° change on one recording and a large change on the other. |
| Remove only the 15.10–17.40 s reach from that term | — | +2.59 | The diagonal reach competes with the first true ski bend. Keep its acceleration and other observations. |
| Remove only the ski bend from that term | — | +7.10 | The clean ski was opposing the reach. Halving or doubling the whole term’s amplitude gave +3.90° or +6.74°. |
| Remove horizontal foot terms | +4.94 | +3.83 | Opposite responses across files. The same change is unsuitable as a general correction. |
| Remove the knee hinge | +1.69 | +4.57 | Right-minus-left thigh split changes from +4.18° to −1.11° and +5.02° to −0.82°. Sign reversal does not validate the reversed stance. |
| Remove joint acceleration | +2.41 | +6.20 | A modest shift in fitted direction. Shared acceleration still informs the offsets. |
| Remove spine coplanarity | +2.54 | +5.97 | Small compared with the reach effect. |
| Remove the leg-to-hip standing tie | +2.62 | +5.32 | Small body change, while the thigh split rises to +5.53° and +6.07°. |

- **Initial conditions and arm stage.** Separately remove controllers, suppress arm terms, shift initial body yaw by ±5°, or bypass the consistency gate. Both fitted body headings stayed within 0.01° of baseline. The reach affected the lower solve before arm fitting.
- **Optical discontinuity.** Interpolate positions and spherically interpolate optical rotations across 21.25–21.45, 21.12–21.46 and 21.00–21.50 s on copies of 072519. Repeat with headset alone and controllers alone. Keep native times and IMUs intact. The largest body change was 0.31°. Replacing only the hands in the middle interval left +5.57°. Exclude the bad samples without attributing the whole turn to them.
- **Movement masks and cost.** On 062741 remove the ski section or the later circles from all relevant body terms. The +2.73° fit becomes +2.03° or +3.89°. Short distributed masks gave +2.46° to +2.96°. On 072519 the reach-only change improved one walking displacement check from 1.85 to 1.80 cm but worsened 3D separation on the ski from 3.70 to 4.08 cm. A change to a likely source of bias still has to work elsewhere.
- **Origins and preview.** Reconstruct centers from each bounded warm-start edge, repeat using the socket and shoulder means and the thigh-to-knee route, and change waist edge separately. Keep the same raw quaternion, applied room transform and local mount. The nonuniform distances explain much of the apparent hip disagreement. No live position estimator received these centers in the isolated replay. The comparison cannot certify the graphical preview.

### Torso and heading

| Test | How to repeat it | What changed and what to keep |
|---|---|---|
| Earlier · December 13 and 14 local reconstructions | Rebuild positions from incident joint pairs and both ends of each long bone. Compare the 040657 calibration with the later 040823 movement at fixed attachment, plus a separate mounting on 091304. Check motion labels against the headset and both arms. | The 8–30 s interval of 040823 was walking and turns. The comparable ski bends came late. Reusing an alignment supplied by the method under test made early checks conditional. The current movement labels and provenance checks retain these lessons. |
| Earlier · Mirror discrepancy | Inspect the actual 040823 adjusted tracker orientation before walking, align to hip, then to the instantaneous headset. Compare still 0–3 s with the start of motion and note the 30.408 s gap after 040657. | A headset glance exceeded 30° from the chest. Thigh headings were roughly 4.9° on either side of the hip. The larger apparent right-thigh numbers came from another frame and moving gaze. Adjusted tracker orientation does not record final avatar bone orientation. |
| Rejected · Wrapped travel median | Sign a principal axis of horizontal headset positions toward outbound travel. Reverse the return vector or fold direction errors onto the same axis before comparing legs. Exclude turns, reaches and early unilateral controller lifts. | In one 091304 selection, 354 of 813 samples went more than 90° from headset forward. Taking an ordinary median across the wrap near ±180° made the apparent errors too small. Body forward and travel direction remain distinct. |
| Earlier · Independent forward cues | Compare hand-line normal, shoulder and hip lines, head motion, motion of the rotated neck offset, motion relative to hand midpoint and the fitted corridor. Compare still, down, low, rise and return. Sweep a common ±5° change while refitting vectors away from the test action. | Holding both endpoints of an IMU joint in a common frame makes their discrepancy norm insensitive to a common yaw. The optical routes favored the existing room alignment broadly, with small costs for some alternatives. A glance alone did not settle the December 13 conflict. |
| Earlier · Headset rotation and neck length | Fit a rigid head, a rotating head around the canonical neck offset and free 3D vectors on travel. Test the bends. Compare acceleration, 0.30 s velocity changes and centered position differences. Vary headset depth and lateral offset, then fit a flexion-dependent moving neck vector on one bend and predict the other. | The earlier rotating model reduced median acceleration disagreement from 0.198 to 0.128 m/s². Free vectors gave 0.131. A moving neck center produced negligible average gain across the two-bend checks. Keep the rotating offset. These observations cannot locate individual vertebrae. |
| Used · Trunk axes and pitch | Compare the forward projection on the floor with the actual relative rotation about chest up. Recover both hip sockets in the same frame and compare knee lead in room, initial gaze and instantaneous pelvis axes. | Steep bending shortens the horizontal forward projection. On 062741 the apparent several-degree turn is much larger than the sub-degree twist at both lows. Select the comparison axis before interpreting asymmetry. |
| Earlier · Spine alternatives | Compare a rigid segmented trunk with a blended-tangent sensitivity and the separate server curvature model. Inspect when curvature and floor gates actually activate. Try loosening torso mounting tilt. | The simple blend and the server’s three-dimensional curve are different implementations. Neither supplied a measured spine shape. Free torso tilt can absorb posture and create opposing segment tilts. The adopted profile uses fixed link lengths with data-driven rotations. |
| Check · Global and individual yaw | Rotate the complete measured-angle chain about the neck. Score both hands and bend neck motion at −9° to +9° in 3° increments. Then allow one extra yaw per IMU with fixed levers and drift, comparing both optical anchors, either alone, absolute or normalized energy, both gait halves and cross-gesture transfer. | Common shifts of about 6° usually cost more than small rotations. The [nine separate corrections](#would-re-estimating-each-room-correction-change-the-result) changed median walking knee RMS only from 1.105 to 1.098 m/s² and worsened free bend-pivot displacement on 16/17. Keep the original room history. |
| Earlier · Independent forward/backward alternatives | For each applied pose swap only Q, then only B, between the manual and reference solutions. Compare local frame direction with actual shaft travel and the 3D plane. | Both Q and B could change the apparent thigh split. Rotating local forward can change a reported yaw without moving the shaft. This motivated the matched-frame Δ room and Δ mount columns in each recording. |

### Planted and moving legs

| Test | How to repeat it | What changed and what to keep |
|---|---|---|
| Earlier · Exact definition of the foot | From the same opening stand project separately to a 42 cm pivot, a 49.49 cm sole point and the posterior endpoint 5 cm behind it. Invert from each point with its matching offsets. Deliberately omit the return shift once. | At the old 062741 second low the apparent socket-to-knee distances were 35.30, 37.87 and 38.26 cm. Mixing the shifted and unshifted endpoints gave 33.37. The matched shift accounted for 0.39 cm. The earlier 41.68 cm was another analysis’s median across bends. Neither value changed the adopted 41.45 cm thigh. |
| Earlier · Reconcile the other reconstruction | Repeat that comparison using the supplied external rotations, then transfer the last 4 cm trunk link from hip to waist and shorten the scoring window. | The 38.26 cm calculation moved to about 38.96, 41.14, then 41.27 cm. Changing the link convention mattered more than the matched shoe shift. The original implementation rotates the hip link with the hip. Reproducing an alternative definition cannot validate its anatomy. |
| Earlier · Length and tilt substitutions | Freeze standing pivots, fit on one bend and predict the other. Try timing alone, independent thigh or shin tilt, pelvic rotation, and varying shared length groups. Repeat with the standing sites recalculated. | On the earlier first-to-second comparison, thigh tilt reduced knee gap 3.99 to 3.76 cm and shin tilt to 2.53 cm. The latter damaged standing. Re-centering changed the ranking. Several length variants hit bounds. No change to body proportions entered the fixed fit. |
| Rejected · Display-only locking | Hold the original upper body and solve a two-link knee circle down to each fixed foot. Choose the closest admissible knee and raise unreachable anchors by the minimum needed. | This illustrated contact but did not re-estimate the sensor positions or explain their measurements. The original signal traces still belonged to the old motion. The primary method instead recalculates the entire trajectory and attachments. |
| Earlier · Height and acceleration from opposite ends | Decompose left-minus-right height into socket roll, projected thigh, projected shin and endpoint terms. Compare the shin’s observed vertical acceleration with a fixed or a moving pivot, each fitted on one bend and transferred to the other at 1.5, 2.4 and 3.5 Hz. | At 2.4 Hz the fixed vertical pivot won all 40 directional leg tests in the earlier ten two-bend files. Common trunk translation cancels in the bilateral height difference. The test did not constrain slow horizontal slip or absolute floor height. |
| Earlier · Descent versus rise | Freeze walking levers, match 1,405 down/up pairs by shin tilt within 2° and speed within 5°/s, and repeat matching headset speed within 0.12 m/s. Compare complete phases before matching. Remove only the 3.5 minus 1.5 Hz rotation contribution. | Faster right-shin rotation often increased the disagreement on descent. In 062741 the most conspicuous event was instead on the second rise at 15.20 s. Removing the fast rotation term there cut the old discrepancy from 0.804 to 0.210 m/s². It could also remove real motion. Do not silently drop the last rise. |
| Earlier · Zero offsets, sign, cutoff | Fit the lever on travel, leave a gap before bends and compare with zero, the opposite sign, timing shifts and a sweep from 1.5 to 3.5 Hz. | The earlier 3.5 Hz right-knee result beat zero offsets in only 3/17, rising to 16/17 at 1.5 Hz. Left improved throughout. Lower bandwidth also suppresses genuine swing dynamics. A better slow fit is insufficient grounds for one common cutoff. |
| Earlier · Full placement versus tighter anchors | Compare equal-flexibility planted and free trajectories, static changes alone, common versus separate sole heights, omitted travel, wider noise allowances, a bounded 1 cm pivot motion, and withheld right thigh or shin. | In the earlier seven-board comparison planting strongly helped the omitted shin, inconsistently helped the thigh and altered walking support scatter slightly. Re-estimating pose supplied much of the gain. Allowing millimeters of pivot motion was a response to the residual. It did not measure actual shoe motion. |
| Used · Whole-file pose and fixed attachment | Hold one B and center per tracker, reconstruct a common head-to-sole path, refit constants and repeat. Keep support equalities only at verified ski times and put soft walking supports at their own sites. | The final angular and root adjustments are visible in every record. Removing the accelerometers from the new fit on the last bend has little effect compared with removing them on late walking. Neither omission erases the shared earlier alignment. |
| Check · Cause of the walking mismatch | Use the [same two centers through both movements](#where-the-offset-fails-on-062741). Swap only right, height or forward, use hip or headset instead of the thigh, reverse acceleration sign, vary timing, match speed, flexion and curvature, then compare turns, direction, shock, twist and splay. | Forward leverage gives the largest change. In matched swing bins, turn, axial twist and shock ratios remain near one. Only one leg had enough overlap to judge extreme sideways splay. The data do not establish the result for a deliberate wide-knee squat. |
| Check · One shaft and one length | Rotate the assumed shank axis at fixed 42 cm and fixed local center. Test allowed tilts of 0°, 3°, 6°, 12° and 20° on later walking, opening site and free bend-pivot motion. Compare the [direct knee experiment](#recovering-the-knee-on-062741) separately. | The first test changes the axis carrying the local point. The direct inverse freezes the ski-derived sensor vector in **board coordinates** instead. A tilted axis can help the knee at the cost of the standing ankle. A curved outline with unchanged endpoints has the same rigid kinematics. |
| Check · Integration and landing | Transport board acceleration to the pivot or integrate the board then subtract the rotating offset. Correct velocity to zero at quiet boundaries, vary boundaries and leave landing height free. Check complete high lifts separately. | The earlier high-step checks agreed on direction and approximate peak timing. The current event test retains sizable endpoint uncertainty. Integrating between two assumed stops cannot supply an independently measured position. |
| Check · Wear and transfer | Repeat without the shin sign constraints, reflect one lateral component, fit only a fixed pivot and hold out the entire date. Test the alternate points in the complete body and repeat directly in raw board axes with vertical-only walking evidence. | The [lid test](#does-the-shin-result-depend-on-guessed-heading) preserves a repeated sign without room alignment. The right side in 011126 is weak. Across dates, ski positions transfer better to ski and walking vectors to walking. A single physical center remains in the adopted model. |
| Rejected · Forcing the virtual foot above the floor | Inspect the front and rear shoe points, amount below the fitted plane and contiguous violations. An angular penalty oscillated. Repeat conservatively by adjusting only a smooth vertical root path and re-evaluate static changes. | Exclude the nonconverged trial. The root-only test cleared both points but increased headset RMS from 1.43 to 6.62 mm and body error from 0.421 to 0.459 m/s². Real shoe roll is unobserved, so retain soft walking support. |

### Recovering a knee with the board fixed

These checks apply only to **062741**. They exercise a new hypothesis without replacing the 17 primary fits. Compare [the full knee experiment](#recovering-the-knee-on-062741). The reference shaft is 42 cm and the socket-to-knee length is 41.45 cm throughout the physical fits. A free-length diagnostic can reveal an inconsistency but cannot change those lengths.

| Test | How to repeat it | What changed and what to keep |
|---|---|---|
| Check · Direct inverse | Freeze the stationary-bend pivot-to-board vector in board coordinates. Form knee acceleration from the thigh, headset-down chain or hip route. Fit the pivot-to-knee vector from walking on a sphere of radius 42 cm. Also inspect the unconstrained optimum, exact sphere optimum, first half against second, reverse direction and the cost on the original bend. | A fixed offset lets motion identify a candidate direction. Using a knee acceleration from one route makes agreement with that same route a fit result. Report what another route, later motion and standing locations say. |
| Check · Change the knee reference and bandwidth | Repeat the 42 cm inverse with the headset-down knee, thigh acceleration and hip route. For each of 1.5, 2.5, 3.5, 4.2 and 5 Hz re-estimate the sensor vector on either or both bends. | With both bends, the headset route points 10.1–11.5° away from the original shaft on the left and 8.4–9.5° on the right. The thigh route spans 8.2–12.6° and 8.7–12.1°. The direction of the correction has evidence. Its size depends on the route and band. |
| Check · Avoid differentiating the angle | Replace second derivatives with centered position differences at ±0.12, ±0.25 and ±0.35 s. Integrate acceleration against the corresponding triangle. Fit a 42 cm vector early, score later walking. | At ±0.25 s the nominal vector leaves 4.58 / 5.23 cm and fitting the displacement equation leaves 2.57 / 3.66 cm. This corroborates a directional discrepancy without establishing absolute position. |
| Check · Site, standing reference and velocity reset | Compare the earlier sites with sites derived from opening, one bend, or all support. During integration compare quiet minima, interval centers, earlier and later boundaries, or integrating the board first. Compare absolute paths and paths after removing a constant shift. | Under the headset-acceleration direction these velocity-only variants leave about 20–21 cm left and 16–20 cm right over the walk. Removing a constant registration still leaves substantial error. This integration lacks the later hip-radius and horizontal constraints. |
| Check · Whole-body closure | Use the same plant-derived board vector. Hold one constant shaft direction per leg and exact leg lengths. Fit two stationary sites at one height and the full motion jointly. Compare the nominal direction, directions obtained from separate routes, two different starting directions, and a fit with the old sites fixed. | Allowing the sites to move between solutions yields about 6–7° of shaft change. A second start reached the same solution. Holding the previous sites gave about 1.2°. Holding only their height gave about 4.93° / 4.54° with small residual changes elsewhere in the fit. Standing positions and shaft direction trade against each other. The sites are stationary during every individual plant. |
| Check · No thigh target | Integrate the measured shin board trajectory, remove the rotating offset and fit interval corrections, one shaft and one yaw to socket distance. Retain the thigh for comparison. Add the planted samples to the objective, use separate bends, change starting position, use a derivative-based route and shift the velocity windows by ±50 ms. | The walking-only result is 4.36 / 3.98 cm disagreement left / right. Using bend one alone to estimate the offset gives 4.44 / 3.70 cm and bend two gives 4.44 / 4.11. The derivative route gives 4.42 / 4.18. Enforcing the radius on planted times too gives 7.09 / 5.25. None measures true knee error. |
| Check · Dependence on integration drift | Remove the horizontal correction, free only yaw or shaft with it, then tighten or loosen the correction scale from 6 cm to 3 or 12 cm. Refit from opposite tilt seeds at the nominal floor and with a 1 cm floor change. | Removing the correction while fitting direction and yaw leaves 12.74 / 11.13 cm. Holding direction but allowing yaw and correction gives 6.77 / 5.11. Tightening versus loosening gives 4.94 / 4.46 versus 3.76 / 3.95. At a raised floor two directions fit similar radii. The thigh supplies extra directional evidence. |
| Check · Release the opening horizontal sites | Re-estimate one horizontal starting position per leg while preserving the original common height. Keep the same board vector, one direction, one yaw and the same sequence of support corrections. Then change height or allow it to float. | The walking comparison improves to 3.34 / 3.90 cm. Freeing the common height lets the setup rise 6.63 cm and misses the thighs by 12.21 / 17.39 cm. The assigned floor height matters even though the shin acceleration alone cannot establish one. |
| Check · Transfer the whole-body solution | Import its sites and shaft directions into the hip-distance comparison. Try the old horizontal corrections and yaw, then refit both equally. Compare a separate slope suggested by the server’s endpoint convention. | With equal refits the new pair reduces walking differences to 4.51 / 2.98 cm. With old corrections held, the change helps the right and worsens the left. The server-slope alone gives 5.46 / 3.99 cm. The origin and adjustment rule affect the result. |
| Check · Withhold walking measurements | Hide both shin accelerometers for the early or late part of travel. Remove support intervals intersecting that part and leave 0.20 s on each side of the midpoint. Refit with the original direction, a new direction at fixed sites, or free direction and sites. | On later walking, left / right shin RMS in m/s² goes from 1.591 / 1.571 to 1.521 / 1.511 to 1.116 / 1.200. On the early part it goes from 1.274 / 1.189 to 1.207 / 1.129 to 0.871 / 0.861. The gain transfers under shared alignment. Keeping the original sites limits it. |
| Check · What fixes the shaft? | Repeat the joint fit from measured rotations and zero root displacement. Drop walking support cues. Remove one bend at a time, remove the early acceleration evidence while preserving contact, or retain exact contact only during standing. Compare soft versus fixed site priors. | Changing the start and dropping walking supports separately left the direction close to the original joint solution. Releasing bend contact allowed about 9.2° / 8.4° of tilt. Soft site priors gave 5.2° / 4.8°. The site assumption materially changes the answer. |
| Limit · Remove all later motion evidence | Omit body and arm acceleration terms from 16.48 s onward and remove walking supports. Retain the underlying rotation observations, initialization and the two earlier bends. Inspect the final proposed angular step. | This control needed extra numerical damping and reached the pass limit. Its final increment was about 0.033°, larger than the normal stopping target. Use it as a sensitivity warning only. |

### Shoulders and arms

| Test | How to repeat it | What changed and what to keep |
|---|---|---|
| Used · Shoulder and elbow from both ends | Reconstruct the shoulder from the rotated neck and from transported chest acceleration. Estimate the arm lever and additional room turn. From the optical pose fit the full three-component grip. Compare shoulder, elbow and optical center with a common arm length. | The fitted location along the arm is steadier than the rotation about it. One grip per wearing remains in the main estimate. A hand tip drawn from default lengths does not measure the optical origin. |
| Earlier · Shoulder line | Estimate each shoulder lever using IMU pairs without controllers, then compare all motion, travel, ski and deep holds. Refit relative yaw, repeat using only vertical acceleration, and impose equal depths. | The line often pointed a few degrees right relative to the selected chest bend axis. Its inferred width shrank sharply on deep samples. Equal depths cost less than 1% in an earlier acceleration fit. This leaves true asymmetry, motion and axis choice entangled. No fixed heading correction was added. |
| Earlier · Shoulder movement versus skin | Fit displacement proportional to one minus cosine of chest inclination on descent. Predict the rise. Repeat with a moving effective lever on the arm, common forward or backward displacement and narrowing alone. | A moving shoulder and a changing arm lever both reached about 0.120 m/s² versus 0.135 fixed. The large backward movement inferred by simply following the controllers worsened every rise. The experiment could not identify which tissue or joint moved. |
| Earlier · Grip and shoulder leverage | Compare geometry-based and acceleration-based grip fits, using vertical-only followed by 3D refinement. Refit a constant tilt, estimate the lever on another gesture, and shift controller orientation and position independently. | A different grip could improve acceleration while worsening 3D reach. An arm tilt learned on the first ski of 074143 degraded travel on both arms. Keep both error measures and demand cross-gesture evidence. |
| Earlier · Reverse the rigid grip | Recover each elbow from the tracked controller and one grip vector. Let the upper-arm direction change to the closest point on the fixed shoulder sphere. Refit the arm lever, then separately allow common shoulder motion and smooth arm swings. | The sphere gap became smaller because two transverse directions were free. Sensor acceleration agreement worsened on all 34 arms. Moving both shoulders together helped little and could not explain the one-sided 072519 reach. |
| Check · Projection and straightening | Plot the measured optical point, the rotation-derived grip and inferred wrist separately after subtracting the elbow and undoing the full upper-arm rotation. Compare a line through the elbow with a line through the centroid. Inspect both views at matched instants. | A displaced cloud can have a near-forward free slope while its mean ray points diagonally. A local change of axes rotates the whole cloud. The [062741 return](#read-the-vertical-return-on-062741) shows the component hidden in a top view and the remaining physical gap. |
| Earlier · Reconcile the supplied alternative | Compare the same optical points and time masks across the other reconstruction’s passes. Then truncate raw input after the first bend and predict bend two and travel. Check the effect of a soft 5 cm scale on sideways deviation of the rotation-derived grip. | One striking straight-line improvement compared observed optical position with a different, regularized point. In a separate same-input test the soft plane helped travel on 28/34 arms but worsened repeat bends on 19/20. Keep the plane diagnostic. No uniform plane penalty was adopted. |
| Earlier · Unknown arm yaw and drift | Rotate room orientation and measured acceleration together, recompute elbow position, then optimize the straight line. Allow ±30° midpoint yaw and ±25°/s drift. | The old 062741 turning interval wanted opposite yaw limits on the two arms. The thinner lines came with worse 3D controller agreement. The current [vertical check](#a-test-that-ignores-any-room-yaw-error) also removes yaw algebraically. |
| Earlier · Axial skin response | Match controller approach and return near 90°. Compare phase differences with offset rotation and timestamp shifts. Learn a constant plus gain on chest-relative axial twist during descent, test ascent, then reverse training and try a fresh movement. | A gain suggested by earlier 35% strap transmission worsened ascent. The learned negative gain and a free plane predicted ski better, but transferred inconsistently to walking and the 074143 curl. The moving axes enter both signals. No biological gain was established or applied. |
| Check · Fixed span and free wrist | Infer both shoulders backward. Refit only grip or all arm constants with a 2 cm or 0.5 cm width scale. Separately permit the wrist anywhere on a forearm circle in a plane learned near 90°, test larger optical reach allowances, and search all fixed plane rolls. | Tighter width could increase the elbow gap. One arm direction can fit a single instant while failing the whole file. The 13.46 cm allowance comes from default hand offsets. The [ideal-hinge test](#does-an-ideal-hinge-work-if-we-let-the-hand-rotate) is conditional on that assumption and elbow path. |
| Check · Turn-independent vertical residual | Fit unrestricted upward-row coefficients on both arms and both optical rotations. Difference the vertical hand equations, release the fixed shoulder baseline, and repeat with timing shifts and matched filtering. | Even relaxed vertical fits leave disagreement over the whole file. A short local fit can be excellent. A vertical residual cannot explain the entire sideways miss at one instant. |
| Check · Competing acceleration paths | Compare both routes all the way to the arm board at matched frequencies. Repeat on native times with a 0.80 s squared-Hann integral. Screen quiet versus rapid extra angular motion, straight versus bent arms and opening versus closing. | The shoulder route better predicts the observed board acceleration during travel. The mismatch survives the timing and filtering controls. This does not isolate wrist motion, skin deformation or scapular motion. |
| Check · Feedback and quiet direction | Use the arm IMU cue to refine the torso, remove it and refresh it again. With the resulting torso compare whole, travel-only, bend-only and no-elbow-acceleration fits. Weaken or release the hanging-direction assumption. | The last refresh barely moves the torso. Removing the hanging-direction assumption allows a 6.56° median local rotation change while the sensor-frame lever moves only about 0.13 cm. A stationary torso need not mean quiet arms, especially in 140054. |

### Additional geometry and arm controls

This round compares new hypotheses against the **same 17 data sets**. Keep the prior board tables as the revision 3 baseline. Each geometry variant fits one direction per shank and a single pair of stationary opening sites under its stated conditions. Each arm test retains the original full-file reconstruction unless a row explicitly substitutes a controller lever. The [numerical assumptions](#numerical-assumptions-and-controls) identify which choices come from the server.

| Test | What to change while keeping the other inputs matched | Evidence and decision |
|---|---|---|
| Check · Active support in calibration | Confirm the original Auto-Mount replay agrees with an instrumented baseline. Remove final R2 horizontal terms only. Repeat without R3 weighted height where available. Keep the initial stance search. | The 17 full runs show a 2.30° median absolute R2 effect on fitted body yaw. The two R3 interventions also move that estimate. These are separate changes to available evidence. They do not measure yaw accuracy or demonstrate that two individual foot heights were checked. |
| Check · Hip link and foot endpoints | Verify which segment rotates each link. Compare the lower-leg end, shoe endpoint and ankle pivot on the same origin. On 062741 change the split from 42 + 7.49 to 43.304 + 6.186 cm, retaining the 49.49 cm total. | The 5 cm posterior and forward shifts cancel in depth at equal orientation. The alternate split still places the knees about 6.11 / 6.70 cm ahead of the pivots at a freely estimated floor. The shift cannot by itself identify an anatomical knee direction. |
| Check · Per-recording shaft | Fit each pivot-to-board vector on planted bends in its own board axes. Carry it through all walking on the original direction, then refit a direction at exactly 42 cm with the contact equalities retained. Repeat with the old height. | Across 17 recordings, a free common height gives 8.28 cm median excess of knee spacing over pivot spacing. Retaining the old height gives 3.48 cm. A width difference includes stance and the inferred sites. This variation limits how much lateral knee position can be assigned to anatomy. |
| Check · Lateral versus forward | Constrain the opening mean shaft to vertical, to zero outward with forward free, or to 6 cm outward per side with forward free. Keep the same 42 cm length. Separately test a fixed outward direction and its inward counterpart on 062741. | Median walking shin mismatch is 0.849 m/s² when vertical, 0.495 with zero outward, 0.484 with 6 cm outward and 0.469 with both components free. Zero beats 6 cm in 9/17 individual files. Forward motion is informative. The tiny difference between the two prescribed widths does not choose a universal lateral offset. |
| Check · Later motion withheld | Omit both shin accelerometers and overlapping support terms on later motion while retaining earlier alignment. Compare the same late samples with the previous axis or one learned from the available motion. Repeat without post-plant acceleration evidence. | The new direction helps on the late window in all 16 stable fits. Exclude 051622 because its geometry remained unstable. The reverse omission improves in all 17. The complete removal of later motion leaves weaker numerical convergence. Use that control for sensitivity only. It retains full-record starting estimates. |
| Check · Supplied endpoint vectors | Subtract each supplied ankle vector from that side’s knee vector in board coordinates. Compare the supplied projections with a shared optical room frame. Normalize to 42 cm before testing a direction in the common body. Repeat on 062741 with both supplied endpoint information and the same hard length. | The two supplied vectors have individual endpoints and share a bend-derived forward convention. In 062741 the implied lengths are 38.20 and 42.28 cm, with 5.07 and 3.83 cm outward under that convention. A normalized direction and a free pair of vectors answer different questions. |
| Check · Oscillation at low hold | Filter the rotation increments and acceleration separately at 3–6 Hz. Compare standing, low holds, the stricter calm subset and travel, matching valid left and right times. | Right angular-rate RMS is larger in 16/17 low holds by recording and 8/17 travel windows. The median right-to-left ratio is 4.74 at low hold and 0.96 in travel. The effect depends on phase. It does not identify a particular strap or hardware fault. |
| Check · Elbow crossing speed | Select 70–110° passages. Match file, side and direction. Add elevation and chest limits, then an axial-twist limit. Repeat with a position-based angle and the inferred forearm axis. | The apparent relationship weakens when posture is matched. Of 11 closer pairs, only three have a larger five-angle 3D gap at higher speed. Matched counts become small. No universal speed correction follows. |
| Check · Averaging a rotating grip | Compare the length of the original rigid vector with the length after 1.5 Hz filtering in the room. Keep unsmoothed optical positions in the arm-frame comparison. Test a further ±50 ms shift. | Apparent shortening at the central crossing increases in 11/11 posture-matched pairs. The peak over the passage increases in 9/11. This describes filtering of a vector. It cannot explain the entire raw sideways difference. |
| Check · Position versus acceleration | Substitute one vector per hand from position only, acceleration only, the combined fit, the supplied stage-two fit and a 41.94 cm fallback along the fitted direction. Hold arm motion and masks fixed. | Over 34 arms, optimizing acceleration alone lowers the acceleration gap but raises the controller position gap to 6.47 cm. The combined fit gives 5.10 cm, the supplied vector 7.84 cm. A single fallback length is unsuitable as a measured grip. |
| Rejected · Reverse-camera proof | Reconstruct the elbow from the same controller point and a fixed rotation-derived vector. Subtract that elbow from the original point. Check the algebra and repeat on the supplied data. | The original position cancels. The curve then follows the rotated grip by construction. A close approach to the origin cannot independently measure shoulder displacement. |
| Check · Lower left controller | Compare both tracked heights at the same valid times. Recheck standing, bending and travel separately. Compare the implied wrist and elbow asymmetries under the fixed model. | The left optical point is lower in 17/17 stands and bends and 16/17 travel intervals. The wrist and elbow differences are much smaller. Neither hand height nor a virtual foot excursion proves which leg bears more weight. |

### Version decisions

| Version or control | What was actually done | Decision |
|---|---|---|
| Earlier regional and coupled prototypes | Separate regions sometimes inherited calibration rotations. One experimental whole-body iteration had disputed knee, timing, drift, masking and validation assumptions. Its next source revision was not rerun on the original three files. | Historical leads only. The word “revision” here does not identify the later fixed-attachment solver. No unsupported prototype result supplies the current tables. |
| Earlier full-motion initialization | Use raw two-pass reference history, one extra room turn and three local rotation components per board. Compare 18 variants on each file. Omit arms, span and shaft geometry, ground, torso axis, arm axis, knee plane, leg axis, or shaft and plane jointly. Also try stronger plane, functional-axis, body-acceleration or ground weights, weaker ground or neck acceleration, both directions of reference weighting, a 42 cm endpoint and a curved trunk. | All 306 earlier variants solved numerically. Their spread was conditional on the same initial reference and masks. These trials informed starting geometry and sensitivity design. They are superseded for reporting. |
| Earlier planted solution | Compare four attachment passes with a longer continuation, independent versus shared floor, and the original unforced motion. The initial local matrix could retain small time changes and full trajectory adjustment focused on the initial contact sequence. | Keep starting information only. The fixed revision takes one opening local matrix per board and uses one attachment and a continuous full-file pose, including travel. |
| Rejected intermediate edge calculations | In the first new implementation the second board’s vector had the wrong sign in the shared-joint residual and its normalization. The next corrected only the normalization. Test both against direct differences of board path accelerations and synthetic rigid motion. | Neither intermediate set is an alternative calibration. Revision 3 uses the same signed joint-to-board vectors in the residual and its scale. The earlier regional refit had an equivalent overall sign convention and was not the source of this error. |
| Used · Correct shared-joint algebra | If Cᵢⱼ is the contribution of segment j to board i, evaluate `[Dᵢ, −Dⱼ] [Cᵢᵢ − Cⱼᵢ, Cⱼⱼ − Cᵢⱼ]ᵀ` consistently. Test random rigid rotations and accelerations as well as direct differentiated paths, with nonzero local orientations. | The direct numerical discrepancy stayed within 8.6 × 10⁻¹² m/s². This checks signs and transforms. It cannot certify the physical levers. |
| Used · One fixed attachment | Hold positions and local board transforms constant, preserve the room drift history, alternate fitted trajectories with six static updates, then refit arms on the common torso. Check the final proposed step, all rigid link identities, merged shoulder paths and the two exact support sites. | The proposed updates were small but every run reached the selected pass cap. Stability under a further step is different from anatomical accuracy. The conditional changes and alternatives are reported for each recording. |
| Check · Fair comparison | At the same raw standing frame freeze both calibrations. Score directly and again after giving both the same pose freedom and support conditions. Try all eight combinations of room turn, mounting and center source, the alternative AM origins, shin-center swaps and other dates’ centers. | The [factor comparison](#what-does-a-different-mounting-estimate-change) separates a location effect from a heading effect. Measured-angle and adjusted-pose conclusions can differ even with the same constants. |
| Check · Residual and omission accounting | Score the fit with the solver’s second differences and matched filtering separately. Restore measured head or rotations one at a time after the fit. Compare even and odd seconds, ski and travel, tenfold weaker priors, and withheld shin accelerometers. | Removing the shin measurements is much more costly in walking. Restoring one component diagnoses how the joint fit spent its freedom. Overlapping signals, shoulders estimated from the same arms and retained initialization prevent an independent error bar. |

**What remains unmeasured.** The exact casing contact on skin, changing joint-center locations, true anatomical forward, instantaneous sole pressure and independent wrist motion have no direct marker here. Deliberately varied knee splay, a measured optical-to-wrist vector and simultaneous independent knee positions would discriminate some remaining explanations. Those are possible future measurements. They are not additional results in these recordings.

**Finding the historical checks in this archive.** Read the following as logical paths within the archived study. Use the script and data inventories in the project package to find the matching files. The early transfer comparisons used `withheld/server`, `withheld/offline`, `withheld/score`, `withheld/pivots` and `withheld/expanded` under `nikki_scope_22`. The AM term and optical controls used `joint22/am` and `latest/am/optical`. Earlier leg and arm trials are under `scope17/lock`, `descent`, `lowerfollowup`, `armfollowup`, `cross_shin` and `cross_arm`. The main case comparisons use the corrected `fixed` data. Additional controls are identified in their own sections. The numerical settings and comparison rules above are included so the investigation can be repeated without those scripts.

[Operator procedure](#operator-procedure) · [Recording index](#recording-index)

## Operator procedure

Use this sequence on a new recording even if no scripts from the study remain. Keep the signal, the reconstructed motion and the tested calibration separate until the comparison. The numbers below reproduce this investigation’s settings. Estimate cadence, noise, intervals and geometry again for a different wearer or device.

[Signals](#1-preserve-the-recorded-signals) · [Geometry](#2-establish-the-geometry) · [Joints](#3-solve-each-joint-from-both-sides) · [Full history](#4-use-the-full-motion) · [Planting](#5-refit-poses-and-local-attachments) · [Arms](#6-solve-the-arms-from-both-ends) · [Transfer](#7-challenge-the-result-on-other-motion) · [Auto-Mount](#8-compare-auto-mount-on-the-same-frame) · [Reporting](#9-report-evidence-and-uncertainty)

### Start with a new recording

1. **Identify the wearer and the available evidence.** Keep the original binary, metadata and reset history together. Record tracker roles and which optical points are actually tracked. Look up the wearer’s calibrated dimensions. The numbers in this handbook belong to the stated profile and captures. For another wearer, keep their known lengths and report any unmeasured dimension that can change the answer.
2. **Choose the question and its timing.** For a post-calibration turn inspect the selected standing frame before any walking correction. For a suspected remount bracket the event with comparable gestures. To locate one tracker, identify two nonparallel motions that move it around different joints. Keep an independent observation if available.
3. **Mark motion from the signals.** Check the raw headset, hands, torso and each leg together. Delimit quiet stands, descent, hold, rise, return, outward and reverse travel, turns and reaches. Use the work below to estimate one body on each stable wearing. If a foot steps or rocks, release its contact locally. A single moving leg does not invalidate the other sensors.
4. **Choose the right kind of test.** To reconstruct the whole recording, use later movement to refine earlier estimates. For a prediction, reserve a complete movement before timing, initialization, alignment, calibration and filtering. If the calibration already saw that interval, describe the result as an omission or sensitivity check. Document which parameters remained free and which were held.
5. **Leave a record another investigator can use.** Save the input identity and versions, named origins, signed positions, rotation convention, observed and excluded times, numerical settings, before and after poses, separate residuals and strongest competing explanation. Retain failed checks and their reasons. Report the first visible disagreement and the next confirming or contradictory movement.

### Limits on a new recording

| If the new file lacks this evidence | What remains uncertain | What can still be checked |
|---|---|---|
| A credible no-step bend | The sensor relative to a stationary ankle pivot. A moving or rolling shoe can imitate a changed offset. | Report the walking knee lever and the assumed endpoint explicitly. Use only supported contact intervals. |
| Travel, turns or another rotation axis | A quiet or nearly single-axis fold can leave lateral placement, axial heading and shaft direction weak. | Report the components that transfer between descent and rise. Show held values, priors and alternative directions. |
| A moving optical reference | A common room turn cancels between two IMUs when both routes rotate together. Gaze alone need not define anatomical forward. | Estimate relative alignment, then test room orientation if an optical path becomes available. |
| Reliable controller pose or a usable elbow sweep | The wrist and hand lever, hinge direction or arm twist can trade against shoulder motion. | Compare upper-arm and chest acceleration at the shoulder. Keep left and right answers independent and identify the unobserved components. |
| Independent measurements of the skin, joints and floor | Numerical convergence cannot establish absolute location accuracy, pressure distribution, limb curvature or a unique tissue-motion explanation. | Give the range across credible fits, motion and sensor exclusions. Distinguish changes across wearings from uncertainty within a single file. |

### 1 Preserve the recorded signals

1. Read the capture, metadata, device assignments, reset log and saved proportions. Record binary hash, build, wearer provenance, clock, duration, frame count and physical reattachments. Preserve raw motion through software resets. Start a new local mounting only for a supported change of wear.
2. Before interpolation, draw one shared timeline of native quaternion increments, linear acceleration, age and connection per tracker, then optical positions, orientations, age, pause and reset transitions. Show even excluded native samples with a distinct marker. Count changed vectors and changed quaternions separately. Retain the native index and an observed/interpolated flag for every resampled value. A high-rate recorder can repeat slower sensor packets.
3. For SHARK-HRR-v1 use `nano_time`, `imu_raw_rot`, `imu_lin_acc`, `imu_age_ms`, `imu_connected`, `native_pos`, `native_rot`, `native_age_ms`, `native_connected`, `pause_tracking` and `reset_counter`. Seconds are elapsed nanoseconds divided by 10⁹. Verify xyzw quaternions, right/up/back coordinates and signs. The linear acceleration already has gravity removed and is expressed in each sensor’s raw world. Apply its room correction once. Never multiply by the local mount to align that acceleration.
4. Identify jumps, held optical packets, recentering, non-unit quaternions, age spikes, dropouts and repeated values. Mark affected signals before filtering. Keep unrelated sensors. In these files IMU age over 50 ms or disconnect cost roughly 0.5 s on either side. Optical age or pauses had 1 s margins. A one-sample jump over 5 cm, 8° headset or 12° controller had 1.25 s margins. Exclude 051622 right shin at 22.50–23.70 s, filling 23.04–23.13 only for filtering. Exclude 072519 optical terms at 19.70–22.70 s. Inspect 064538 left controller near 17 s.
5. On a 100 Hz grid interpolate each stream between its own changed samples, using shortest-arc spherical interpolation for rotation. For optical time evaluate at `t + shift`. Try −80 to +80 ms in 5 ms increments on the same valid times, refitting both neck levers. Compare with zero shift, the opposite direction and a different gesture. Assess controller position and rotation separately. Use the per-file shifts below to reproduce this study. A narrow minimum in one movement alone can reflect the model.
6. Keep native, aligned unfiltered, matched-band, predicted and signed difference traces distinct. Use a third-order Butterworth forward and backward on each component, including rotation matrix entries. For the main checks apply two centered gradients at 0.01 s spacing. Compare at 3.5 Hz on torso and legs, 2.5 Hz for initial shoulder location and 1.5 Hz for the final arm comparisons. Preserve impact spikes in the raw plot. Avoid file ends by at least 0.72 s for IMU pairs, 0.75 s for head and 1.30 s for elbow in the initial fit. Inspect the tails on both sides of any gap. Split before filtering or reserve both tails for a blind comparison.
7. Mark quiet stand, descent, low hold, rise, return, outward and reverse travel, turns, arm sweeps, curls, reaches and final stand. Cross-check headset height and tilt with both hand heights and shin angular speed. The low hold here lies within 5 cm of the minimum headset height for that bend. Inspect high-disagreement intervals and the intervening clean motion too. Body stillness need not imply hanging arms.

### 2 Establish the geometry

Use column vectors and SI units internally. Let U rotate board axes into the raw IMU world, Q align that world with the optical room, B map the board into its segment, and R map the segment into the room. Then `W = Q U` maps board to room and `R = W Bᵀ`. Use right-positive heading `atan2(x, −z)`. For a sensor-to-joint vector u in board axes, board position from that joint is `−B u`. Convert meters to cm and negate the last coordinate to report forward. For the lid normal `B[:,2]` compute facing with the heading formula, tilt with `asin(B[1,2])` and roll with `atan2(B[1,0], B[1,1])`, zero-based indices. Bone forward is `−R[:,2]`.

| Link in Nikki’s locked profile | Construction |
|---|---|
| Headset to neck | Rotate the offset 8.04 cm down and 12.65 cm back by the headset orientation. |
| Neck to hip midpoint | Go 37.92 cm down chest up, 19.52 cm down waist up, then 4.00 cm down hip up. |
| Hip to each knee | Move ±12.87 cm along hip right into the socket. Go 41.45 cm down the thigh. |
| Knee to ground | Use a rotating 42 cm shank and a 7.49 cm sole link. Keep the 5 cm heel and tip offsets paired on the shoe. |
| Neck to shoulders | Move ±16.41 cm across chest and 10.84 cm down. |
| Arm | Use 31.43 cm upper arm, 28.44 cm forearm and 13.46 cm modeled hand reach. The optical origin may be off the shaft. |

The 42 cm split is a model of the pivot, preserving the saved 49.49 cm lower-leg-to-floor dimension. Fit the common sole height independently of room zero. Constant translation cannot be recovered from acceleration. In motion, represent the waist origin as the hip midpoint plus 4 cm times the difference between hip up and waist up.

### 3 Solve each joint from both sides

Use the equation `a_joint = filter(Q a_raw) + D u`, with `D = d² filter(W) / dt²`. The second term accounts for acceleration of an offset point as the board rotates. Differentiate the continuously aligned orientation. A software reset changes the coordinate system. Keep that step out of angular derivatives.

1. For each relative yaw trial rotate the child’s entire prediction. Fit the two three-component levers by least squares over the same good samples using columns `[D_parent, −D_child]` against `a_child − a_parent`. For an optical endpoint differentiate its position plus the rotated offset. Search the full circle first, check the opposite sign, refine near minima, and save the residual curve against yaw. Vertical-only fits help separate lever evidence from heading. Common yaw cancels in a purely relative comparison.
2. Work from both ends of each segment. Use the neck, chest–waist junction, waist–hip junction and both sockets. In one pelvis board frame the socket difference estimates a right axis. In each thigh board frame the hip-to-knee vector follows from subtracting its two joint levers. A lateral slide along an ideal hinge is weakly observed. Look for rotation about another axis.
3. Compare the signed knee relative angular velocity in each board with a 3D flexion plane. For this pass smooth rates at 4.2 Hz and inspect 20–50° of flexion above 35°/s relative speed. Use the dominant axis perpendicular to quiet up, sign it toward right and compare descent, rise, deeper flexion, extension and travel. Recheck bilateral standing gravity. Preserve inward knee motion and unequal left and right angles.
4. Estimate the ankle end independently. On each credible bend solve `a_shin = D p` in board coordinates for pivot-to-sensor p. The original seed used demeaned 2.4 Hz signals with bends filtered separately. Compare 1.8 and 3.0 Hz and mirrored or centered alternatives. The later transfer study uses the 3.5 Hz uncentered equation and a common opening frame. These estimates and the final regularized center serve different purposes.
5. Treat the headset as freely rotating around the neck lever. Check it against a rigid head and a freely fitted two-lever alternative. An earlier travel-to-bend control favored a rotating headset. Use it as a lead. Compare descent with ascent at matched chest inclination before attributing a changed head angle to a delay. A rotating head alone cannot identify neck curvature.

### 4 Use the full motion

1. Reconstruct from the raw streams on the locked profile. For reference v5, clear saved skeleton positions and corrections in a private input copy, substitute raw rotations for adjusted ones and require raw batch mounting initialization. Use its forward and backward heading passes, refitted levers and three-dimensional leg mounting. Separate direct observations from interpolation and holds. The arm HMM version 4.4 is part of reference v5. Arm heading support appeared during travel on 32/34 arms and during the first ski bend on none. The arm mount observability field is zero by design. Manual hinge geometry still gives information in the bend.
2. The preliminary reference fit uses the time variation of Q₀ and B₀ as initialization. Only the time-varying room alignment carries into the final model. Each local B becomes a single matrix. For this reference, the right-positive room correction is `−degrees(psi_seg_rad) − yaw_drift_deg` and B₀ is the transpose of `L_mount_ref`. Interpolate unwrapped yaw. Preserve the native time map. The original 062741 and 072519 used the next native mount sample. The other 15 used spherical interpolation of every tenth native mount plus the last. Native refits moved standing headings by less than 0.0002°.
3. For each of nine boards solve one constant additional room turn and one 3D local mounting correction. This is a joint 36-parameter fit. At every trial relative yaw, refit both sensor vectors. After the full-circle branch check, sample ±65° around the seed every 0.5°. Interpolate the vectors and signed square root of the excess squared error above the best sample. Investigate boundary minima.
4. Combine shared acceleration, torso bend axes, socket and shoulder lines, thigh shaft, knee planes, hand reach, quiet gravity, soft initial ski endpoints and candidate walking supports. Keep acceleration data through walking and turns. Compare hand positions with one fixed optical grip vector per hand. The initial acceleration-derived arm vector is separate. Use the same evidence in both time directions and inspect where the answer changes. The first reconstruction only seeds the constrained fit below.
5. For the matching run use all valid paired accelerations, every fifth eligible knee-plane frame, sixth ski frame, thirteenth standing frame and eighth hand position. Exclude controller speed over 4.5 m/s with centered windows of 255 samples for elbow acceleration and 151 for hand positions. In the 15 expanded files suppress only the early soft ski-position term within 0.17 s of shank acceleration above 1.8 m/s². Keep all other informative motion.
6. Normalize each group by the square root of its vector count and by the scales below. Minimize with Levenberg–Marquardt, starting at zero extra rotation, fractional cost tolerance 10⁻⁶. Refit after removing one group at a time. Try stronger or weaker ground and reference priors, alternative trunk curvature, alternate shaft and hinge assumptions, and reversed directions. Store signs, residuals, active bounds and termination. These scales specify model preferences.

| Quantity | Working scales for the initial fit |
|---|---|
| Excess acceleration at neck, spine, leg, shoulder, elbow | 0.038, 0.060, 0.095, 0.070, 0.140 m/s² |
| Socket and shoulder geometry by component | 5, 4, 3 cm and 6, 4, 4 cm |
| Thigh length consistency, hand reach scatter, ski endpoint | 3, 6, 3 cm |
| Walking support, horizontal and vertical | 1.1 and 1.8 cm |
| Knee plane | 3.5° after multiplying each axis dot product by 180/π |
| Functional torso, leg, arm axes | (5,4,5), (6,5,6), (10,8,10)° |
| Extra room yaw and local rotation | 12° room. Local (6,12,6)° torso, (5,12,5)° legs, (12,22,12)° arms |

### 5 Refit poses and local attachments

**Initialize one body.** Use the standalone shoulder, knee and ankle estimates as starting points. For a close replication of the starting path, alternate the seven torso and leg attachments with a planted-interval pose fit before the whole-file solve. Use the same geometry, a 2.4 Hz planted lever check, 3.5 Hz outside and a position prior of 1–1.5 cm for the shins, 2–2.5 cm elsewhere. Return the updated chest to the arm solve. Retain the opening local matrix on each board as the basis for one constant rotation. A starting value from the complete recording carries evidence into subsequent tests.

1. **Anchor the pivots.** Initialize each site from the standing mean of knee minus 42 cm along shin up. Hold both fixed in all three coordinates from quiet standing to 0.12 s after the last ski interval, sharing one height. The lower 7.49 cm is vertical in contact. Release the two suspect gaps in 040657 and 075400 listed in their records, assuming return to the same sites. In walking give each likely support its own horizontal location with soft scales 1.1 cm horizontally and 2.0 cm vertically about the common height. Keep swings free. Include the two brief opposite-leg supports on 074143 at 35.88–36.16 s left and 37.00–37.22 s right.
2. **Fit the full pose.** With fixed local matrices and positions, jointly adjust the seven segment rotations at each sample and allow small headset translation with optical rotation preserved. Compute board and shoulder positions from those same joints. Compare their second differences at 100 Hz with 3.5 Hz measured accelerations and upper-arm accelerations transported to the shoulders. Use equality constraints for the two fixed pivots and a shared height. Linearize in rotation increments, solve with the constraints, apply true rotations and recompute actual distances. Never scale a bone. Track the headset displacement and angular cost of enforcing contact.
3. **Use consistent regularization.** For hip, waist, chest, left and right thigh, left and right shin, use angular scales of 1.5, 1.5, 1.35, 1.5, 1.5, 1.0, 1.0° and a 3 mm headset scale. Weight amplitude, first and second sample-difference terms in the ratio 1, 12, 18 in squared cost. Set a weak 1.5 cm site prior about the current opening estimate with multiplier 0.08 times the number of hard-contact samples. Acceleration scales during the early stand and ski sequence are 0.15, 0.18, 0.18, 0.23, 0.23, 0.09, 0.09 m/s² per component. Elsewhere use 0.30 for the torso, 0.42 for thighs, 0.52 for shins and 0.30 for shoulder evidence where available.
4. **Refit 42 attachment parameters.** For each of the seven boards fit a single rotation increment β about the opening mount and one local three-component position. Use B = exp(−β) B₀. Keep a single position in every forward and reverse path. Use the full path from the measured headset, the adjacent-joint differences, the measured shin rotating about a planted pivot, and each fitted board path from step 2. Normalize each route by its usable sample count. Give ski and travel equal group weight and remaining clean motion one quarter weight. Exclude 0.75 s at file ends and skip terms with fewer than 15 samples. Recompute the rotation and offset on the shared chain.
5. **Use the recorded weights explicitly.** For the direct path and paired joint terms use their starting RMS, floored for ski at 0.10 and 0.12 m/s² respectively and elsewhere at 0.22. The pivot term has 0.065 m/s² scale with squared weight 3. The path guided by the adjusted pose uses 0.16, 0.18 and 0.08 for torso, thighs and shins in ski and 0.28, 0.36 and 0.45 elsewhere. Penalize β on scales 3°, 5°, 3° and its difference from the average inferred pose adjustment on 1.5°, 2°, 1.5° scales, averaging contact and walking means equally.
6. **Expose the wear assumptions.** Use 3.5 cm position scales around the starting centers of the torso and thighs. On each shin the base prior is centered horizontally on the axis, retaining starting height, with 9, 4, 9 cm scales. The wear-informed variant adds horizontal targets of 3 cm out and 1.5 cm forward with a 3.5 cm scale and hard nonnegative outward and forward coordinates. Also solve without those targets and sign restrictions. Compare the resulting signals and note coordinates on a boundary. This alternative retains the earlier initialization and other priors.
7. **Iterate.** Refit the entire trajectory with those constants and repeat. The recorded run allowed six applied attachment updates, seven pose evaluations and a final proposed update for diagnosis. The early stopping rule required both a proposal below 0.03° and below 0.07 mm. All 17 reached the iteration cap. The final proposed steps range from about 0.054° to 0.085° and 0.045 to 0.184 mm. A small remaining step can occur even when several solutions are plausible. Check actual 3D pivot equality, one floor, exact lengths and a constant board matrix throughout. Check the sensor-to-knee vector minus the sensor-to-pivot vector against the same 42 cm shaft in board coordinates.
8. **Challenge coupling.** Refit the arm constants on the revised torso. Repeat the pose update without the shoulder cue and with the refreshed one. Omit both shin accelerometers for the last bend plus 0.75 s margins, then separately for the second half of travel. Omit them from both pose and static evidence. Report how the missing sensor prediction changes. For comparison of attachments only, freeze the fitted path and take one static update with alternating one-second blocks, only ski, only travel or tenfold wider priors.

### 6 Solve the arms from both ends

1. Start with the revised neck and chest. Move a fixed shoulder with the chest. Let S be its position, A the arm rotation, b the shoulder-to-sensor vector, h the 31.43 cm shoulder-to-elbow vector, O the optical orientation, P the optical point and g the constant elbow-to-controller vector in controller coordinates. Then the elbow from above is `S + A h` and from below `P − O g`.
2. Fit an arm room-yaw adjustment and b by matching `a_board − (A b)″` to the average shoulder acceleration from the headset path and the chest sensor. Fit h and g from `S + A h + O g − P`. Add the elbow comparison `a_board + (A(h − b))″ − (P − O g)″`. Rotate the measured arm acceleration together with A for each room-yaw change. Differentiate in room space with matched 1.5 Hz filtering first. Rotate into a moving display frame afterward.
3. Refine the combined objective three times with scales 0.15 m/s² at the shoulder, 0.45 at the elbow, 5 cm at the controller and 3° for the verified hanging direction. Bound the fixed grip length by forearm length ± hand reach. Recheck the hanging interval, weaken it to 12° and remove it. Compare the same arm fit on planted and free torso trajectories. The floor affects the arms through the neck and shoulders. The lower-body estimates stay fixed during this final arm fit.
4. In the moving arm view, use `Aᵀ(P − E)` from the modeled elbow E and overlay `Aᵀ O g`. Plot right versus forward and forward versus along-arm. Fit both a line through E and a line through the centroid. Report their lateral RMS and sweep span. For a candidate shaft f in controller axes estimate a hinge normal n so `n·Aᵀ O f` is nearly constant, with wrist-to-controller reach at most 13.46 cm. Rotate the viewing axes to this hinge. This rotation alone cannot alter the 3D endpoint error. Use the 24.40–26.14 s curl in 074143 and the first bend elsewhere. A uniform first-bend calibration hit the hand bound on 34/34 arms. Treat wrist direction as conditional.
5. Compare matched bend angles on approach and return. Shift optical position, orientation and both together by ±40 ms, refitting the grip each time. For skin motion, compare a constant correction with a gain times measured axial twist relative to the chest. Learn it on descent, predict ascent and a new gesture. For the moving-frame endpoint q = Aᵀ(P − E), decompose the change exactly using midpoint averages, `Δq = ΔAᵀ mean(P − E) + mean(Aᵀ)(ΔP − ΔE)`.
6. Work back from the two optical poses to both shoulders. Compare required separation against 32.82 cm. If both shoulder locations are otherwise free, half the absolute width discrepancy bounds per-side RMS at that instant. Test the vertical component using the raw upward rows, which cancel room yaw. For a plane learned near 90° in another gesture, challenge the result with the nearest admissible 28.44 cm forearm circle. The [arm measurements](#read-the-vertical-return-on-062741) give the tests and limits.

### 7 Challenge the result on other motion

- **Wear and location.** Freeze one vector in board coordinates. Compare the next bend with its mirror and an on-axis fit. Then exclude the whole recording date from each side’s median and predict that date with the opening rotation retained. Count legs and dates, not correlated frames. Test more than one direction of rotation.
- **Ski to walking.** With `E` now the pivot-to-knee vector in the shin board and `p` the pivot-to-sensor vector, estimate p on ski from `D p = a_shin`. On walking use `D p = a_shin − a_knee + D E`, with knee acceleration from the thigh. Keep the thigh lever fixed first. Use matched 3.5 Hz signals, valid paired samples and the opening mean mount. Fit both directions and score each half of walking against a vector trained on its opposite half. For onset, scan the valid interval after the last bend rather than waiting for the travel label. Compare centered 13-sample RMS traces at 100 Hz and require a 0.50 m/s² difference for 12 successive samples. Report how 0.25 and 0.75 change the answer.
- **Why the error grows.** Substitute right, height and forward separately. Repeat with the headset-down knee, released thigh lever, relative timing and yaw, lower cutoff and impact exclusions. Separate tangential from centripetal acceleration. Test an alternative shaft at unchanged length against standing foot locations and planted movement. Report the first failing interval, recovery and subsequent repeats.
- **Walking support and swing.** For likely support, use a 60 ms shin rotation increment smoothed at 15 ms, rate below 50°/s for at least 0.20 s, median acceleration at most 1.5 m/s² and opposite shin rate at least 50°/s. The initial grid retained 303 of 317 candidates with at least three eligible 50 ms samples. For swing, cross 55°/s, bridge gaps under 0.17 s, require a peak above 85°/s and quieter flanks. Compare the body path against integrated pivot acceleration with zero initial and terminal velocity, subtracting a constant acceleration bias over the bout. Leave endpoint height free. Inspect merged lifts and reverse steps by eye. Report the effect of shifting boundaries.
- **Arms and torso.** Freeze a grip from one movement class and predict the other. Compare position and acceleration separately at elbow and shoulder. Test a rigid head, rotating head, fixed and moving shoulder and a moving effective arm lever. An earlier descent-to-rise test found that allowing a shoulder shift or a changing arm lever gave similar improvement. The data did not distinguish those causes. Compare pelvic twist about chest up with a horizontal projection and plot socket and knee height by side. Do not equate hand spacing with shoulder width.
- **Protect a blind prediction.** For a new prospective test reserve the whole gesture before *any* orientation history, alignment, mask selection, delay, tuning or smoothing, with both filter tails. A shortened motion label can still leave future data in acceleration terms. State explicitly which parameters were shared whenever full-file estimates were reused.

### 8 Compare Auto-Mount on the same frame

1. Solve each complete raw file separately through its final sample using a shared, calibrated profile. For this series the isolated replay used server `82cbc6d84`, all nine IMUs and both controller streams. It applied nine **rotations** and exported eight pairs of bounded sensor-to-joint vectors for initializing the position estimator. That estimator was absent from the replay. The comparison reconstructs AM centers from the exports using server priorities before preview projection. All vectors were present, minimum edge gamma 0.726. The export does not distinguish every final position refinement from a fallback.
2. For each edge negate its sensor-to-joint vector in segment coordinates and add the joint’s offset from the requested origin. Take hip right and forward from the hip–waist edge E0, height from the mean of the socket edges E2/E3. Take waist and chest from the waist–chest edge E1, thighs from E2/E3, shins from knee edges E4/E5 and arms from shoulder edges E6/E7. In straight posture the E1 junction lies 23.52 cm above the hip midpoint and 37.92 cm below the neck. For each shin subtract 42 cm from both reported heights if using the knee as origin. Repeat with alternative incident joints. Preserve the inferred center before the preview applies any additional display transform.
3. Match the exact raw quaternion in the original transition out of standing. The transition can differ from the center of the quiet interval. Freeze the final applied AM transform and interpolate the two neighboring 100 Hz microscope transforms onto that one native time. Use `B_AM = transpose(right_mount_xyzw)` and `Q_AM = whf`. Compute both segment rotations before the extra server shin pitch. Applying local `Rx(−5.76905°)` once to the AM shin reproduces the skeleton snapshot. The final dynamic pose adjustment is excluded from the fixed comparison.
4. Save the optical headset yaw at this frame separately from its circular quiet anchor. In the historical export `−hmd_yaw_stand_ccw_deg` is the fitted body direction. In right-positive degrees use `α_eff = wrap(phi_ccw_deg)`, `α_mount = wrap(α_eff − stance_dy_ccw_deg)` and `Q_start yaw = wrap(body − α_eff)`. Add the signed `end_drift_ccw_deg` to recover the applied room correction. These signs reproduce all 153 room transforms within 0.00002°. The opening value is a parameter of the completed solve.
5. For each bone compute the headings of `Q_AM U B_AMᵀ`, `Q_M U B_AMᵀ` and `Q_M U B_Mᵀ`. The first difference is Δ room, the second Δ mount. Wrap them into ±180°. Subtract the same instantaneous headset from the first and last. For the 011126 hip, the changes of −3.49° and +3.46° nearly cancel. For the right shin the mounting contribution dominates.
6. Release the feet in both fixed comparisons and use identical masks, body dimensions, measured headset and samples. Compare board path acceleration to measurements. Compare adjacent joints first with one center per board, then both original AM edge vectors, then identical sensor-frame vectors for both methods. Estimate a separate diagnostic grip for each method on the opposite movement class, capped at 41.903 cm. Reverse each leg from the standing pivot to the headset, retaining both individual errors and the mean. For each walking support measure scatter about its own center.
7. If a cue appears to turn the model, reproduce the baseline first. Remove that movement only from the suspect equation and rerun with every other term intact. The torso-level term examines the vertical component of chest right during forward lean, with weight increasing over sine of lean 0.18–0.36. Compare before the arm stage, at export and at the snapshot. Record any worsening at another joint. Preserve the distinction between Auto-Mount and Stock. A Stock comparison must run both full reset and mounting reset with matched side presets. A reset-only baseline cannot answer the mounting question.

### 9 Report evidence and uncertainty

Give the physical conclusion first. State which position, rotation or heading the data constrain, the strongest movements, the weakest direction and an alternative that survives. Show signed component values from the same origin and timestamp. Distinguish time-local evidence, values inferred from another movement, quantities held fixed and unresolved alternatives. Log the prior, what changed when removed, and whether the same movement was used to fit and score it.

For a new file, keep raw input identity, profile, stream masks, chosen intervals, timing sign, 3D rotations, lever vectors, solver status, visible exclusions, event traces and before/after predictions. Plot the raw samples first, then matched signals and a separate residual. Include what happens after the apparent failure. If evidence for local attachment survives while room yaw changes, report those two findings separately. Never infer the pose delivered to the wearer across an unrecorded application gap.

## Source trail

The 17 files contain 110,484 native rows, 27 verified ski bends and 263 s of travel including turns. Input stems follow `autocalib_mounting_2026-12-DD_HHMMSS.slimebin`. Twelve have library provenance. Three working copies and two portable copies use wearer identity inferred from neighboring captures, tracker layout, headset and dimensions. Dates, original builds and hash prefixes appear in each record. Treat repeated recordings on one date as potentially sharing a placement. Live follow-ups 040823 and 012334 are outside the calibration set.

**Version identity.** This edition uses one fixed local orientation and one fixed local center per board in each revision 3 solution. All nine share the fitted neck and trunk. Only the optical-room corrections and physical pose vary with time. The previous reconstruction supplies initialization and time masks. The reference source is `ref_v5` hash prefix `52de526ffc6b`, including the v4.4 arm model. The replay uses the common calibrated Nikki profile from `etalon/user_proportions.json`, server `alpha/v2` build `82cbc6d84` and JAR SHA-256 `D2CB041691A367613224CE88646A18D27FD5E33FE9F124DF47543E2514BB44B6`.

**Where to look in the project.** `tools/offline_pose_reconstructor.py` links the heading and attachment passes. `offline_leg_mount_3d.py` uses angular velocity, flexion planes and standing gravity. `arm_hmm_v4_4.py` and `BackgroundArmV2.kt` separate the moving acceleration cue from low-twist bend evidence. In this server, `UnifiedCalibrationSolver.kt` lines 307–349 and 675 and `ContinuousMountingCalibrator.kt` lines 224–243 and 427–430 connect α and the body reference. `CalibMapExport.kt` lines 1018 and 1056 and `IkStatusSnapshotBuilder.kt` lines 293–555 distinguish the exported vectors and location priorities from the display projection starting at 599. The diagnostic `LocalMountDump.java` line 303 supplies no live position estimator.

**Earlier work used to choose the checks.** The SHARK arm study of December 17 motivated the rigid grip and 1.5 Hz comparison. Its tissue-rotation percentage came from other gestures. This fit uses no universal tissue correction. The December 18 reference revision motivates the 3D knee axis and bilateral standing checks. The December 19 thigh work separates slow tilt from heading. The December 21 calibration study motivates separate motion bands, raw packet inspection and length locking. Treat a prior experiment as a lead unless its input and comparison are matched here.

**Measurement records.** The paths below are relative to the archived study root `nikki_scope_22/scope17/fixed`. In the complete project package these records are indexed under `results/data`, and the script collection is indexed under `scripts`. This handbook and its figures open without restoring the working directories. The main sources are `body/slots.csv`, `body/alternative_origins.csv`, `body/motion.csv`, `body/paired.csv`, `body/whole.csv`, `body/fair.csv`, `body/factor.csv`, `body/omissions.csv`, `body/sensitivity.csv`, `arm/estimates.csv` and `arm/vertical.csv`. The separate transfer and date checks are in `editor/transfer.csv`, `editor/phases.csv` and `editor/bends.csv`. The 062741 knee investigations use the separate `knee062741` and `knee_independent` calculations in that directory. The reading ZIP contains this complete handbook, three direct-open chapter copies and the figures. Source recordings are separate.

## Other recording results

[Start with 011126](#recording-011126) · [Choose a recording](#recording-index) · [Read the confidence columns](#reading-the-tables)

These revision 3 baseline records are chronological. The new [17-recording direction study](#knee-direction-across-recordings) leaves these original estimates unchanged. Each uses the identical origin, signs and comparison stage as the worked example. All AM centers are inferred from the bounded per-joint exports. The heading tables use its applied rotations.

### Recording 133451

**08 December 2026** · 36.31 s · library · recording build `ce01ed38` · input SHA-256 prefix `4618b521ca74`

The left thigh changes from left of the headset to right. Both thighs shift farther right than the chest. A second ski bend is unavailable for transfer.

**Windows in seconds.** Stand 2.00–4.90. Ski 5.00–11.80. Travel 13.50–25.35. Optical shift −40 ms.

**Standing frame.** Native row 556 at 3.428668 s. The headset points −2.38° in the optical room. Auto-Mount uses −2.12° for the quiet headset and fits body forward at −3.16° (−1.04° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | −0.3, 8.9, −3.3 | −0.5, 8.9, −12.3 | −179.0, 20.8, 1.2 | 179.2, 20.6, 1.3 |
| Waist · hip midpoint¹ | 1.1, 14.0, −5.1 | 1.2, 17.7, −11.0 | −179.5, −6.8, −1.5 | 179.4, −6.3, −1.1 |
| Chest · neck base | −1.3, −25.7, 16.1 | −0.8, −20.3, 11.3 | 2.1, 9.7, −1.5 | 2.3, 9.4, −0.9 |
| L thigh · knee | −0.2, 12.9, 2.5 | −0.3, 10.5, 5.9 | −6.9, −14.5, −6.6 | −8.1, −12.7, −7.3 |
| R thigh · knee | −0.6, 10.6, 5.6 | −2.3, 9.5, 6.3 | −3.4, −13.6, 6.7 | −4.0, −14.5, 7.9 |
| L shin · pivot | 2.0, 6.2, −7.1 | −2.2, 5.1, 0.0∗ | −75.1, −15.7, −3.7 | −78.2, −14.2, −5.6 |
| R shin · pivot | −2.4, 7.1, −7.3 | 1.5, 3.9, 0.0 | 82.1, −15.8, 0.7 | 88.7, −13.7, 4.6 |
| L upper arm · shoulder | −3.0, −12.9, −4.8 | −4.2, −15.5, −5.4 | −132.0, −1.9, −8.2 | −141.5, 2.3, −11.4 |
| R upper arm · shoulder | 3.6, −13.5, −2.9 | 6.9, −14.7, −3.3 | 126.2, 1.1, 4.3 | 118.3, 8.0, 5.0 |

**Other AM estimates from the same joints.** Using both hip sockets gives (−0.2, 8.9, −12.3) cm, a 0.31 cm gap to M. The shoulders give a chest center of (0.1, −19.6, 14.7) cm, a 3.55 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | −146.4 | +177.6 / +178.9 | −0.82 / +2.36 | +1.30 | +1.89 | +3.19 |
| Waist | −22.6 | +177.9 / +178.2 | −0.27 / +1.14 | +0.35 | +1.06 | +1.41 |
| Chest | −158.5 | −1.3 / +0.4 | −0.92 / +0.69 | +1.72 | −0.11 | +1.61 |
| L thigh | +8.2 | −11.4 / −8.1 | −2.59 / +2.11 | +3.29 | +1.41 | +4.70 |
| R thigh | +69.5 | −5.8 / −2.1 | +0.27 / +4.12 | +3.62 | +0.23 | +3.85 |
| L shin | +163.9 | −80.1 / −77.6 | −2.45 / +3.62 | +2.44 | +3.62 | +6.07 |
| R shin | −124.8 | +80.3 / +87.5 | +0.45 / 0.00 | +7.19 | −7.64 | −0.45 |
| L upper arm | −118.0 | −103.5 / −102.0 | +30.91 / +41.89 | +1.46 | +9.52 | +10.98 |
| R upper arm | −136.2 | +97.4 / +91.5 | −26.28 / −24.38 | −5.89 | +7.80 | +1.91 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of −2.08°. The neck anchor alone favors −1.35° and the two hands alone −2.83°. Applying the proposed turns changes the unforced bend pivot error from 4.69 to 5.47 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 9.02 | 1.90 | 6.1 | −0.03, −0.06, −0.08 | 0.01 |
| Waist | 6.91 | 1.21 | 6.0 | +0.01, +0.20, +0.01 | 0.03 |
| Chest | 7.32 | 0.67 | 4.5 | 0.00, +0.16, +0.11 | 0.03 |
| L thigh | 4.20 | 2.35 | 4.8 | −0.26, −0.04, +0.25 | 0.03 |
| R thigh | 2.19 | 1.49 | 5.0 | +0.20, −0.03, +0.49 | 0.07 |
| L shin | 8.33 | 4.29 | 5.7 | +0.12, −0.17, 0.00 | 0.06 |
| R shin | 8.87 | 8.70 | 5.6 | −0.11, −0.03, −0.03 | 0.14 |
| L upper arm | 2.90 | 10.85 | 5.5 | +0.30, +0.96, −1.11 | 1.70 |
| R upper arm | 3.55 | 10.61 | 5.5 | +0.29, +0.28, −1.40 | 1.78 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the hip center most among the seven torso and leg sensors (2.85 cm). Comparing bend and walking updates moves the thigh centers 0.81 / 0.82 cm. On the arms, removing the hanging-direction prior changes the local mounting by 11.2 / 6.5° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−0.6, 5.5, −4.0) and (0.5, 3.8, −0.7) cm. The stationary-pivot signal alone gives (−4.3, 5.7, 1.6) and (2.5, 3.6, 2.9) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.30 / 0.25 cm and the mounts by 0.77 / 1.39°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +4.70 / +2.72 cm left / right, against −3.64 / −3.31 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.059 / 0.057 | 0.062 / 0.068 | 0.140 / 0.159 | 0.034 / 0.035 | 8.68 / 9.36 |
| Ski 1 | 0.111 / 0.105 | 0.120 / 0.125 | 0.204 / 0.217 | 0.078 / 0.080 | 4.35 / 6.04 |
| Travel | 0.278 / 0.259 | 0.703 / 0.729 | 1.010 / 1.285 | 0.204 / 0.170 | 2.82 / 5.02 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.140 / 0.143 | 0.157 / 0.168 | 0.146 / 0.145 | 0.065 / 0.080 | 0.192 / 0.200 |
| Travel | 0.730 / 0.704 | 0.787 / 1.107 | 0.659 / 0.642 | 0.178 / 0.138 | 0.444 / 0.375 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.109 / 0.055 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 3.97 / 4.20 cm. Across 14 likely walking supports, pivot scatter is 1.17 / 1.16 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.146 / 0.151 | 0.069 / 0.062 | 1.50 / 1.19 | 1.77 / 1.95 |
| Travel | 0.683 / 0.808 | 0.319 / 0.387 | 0.59 / 0.70 | 1.08 / 1.13 |
| After travel | 0.433 / 0.471 | 0.169 / 0.181 | 0.35 / 0.37 | 1.08 / 1.06 |

The full-history microscope fit has 0.273 m/s² residual over the seven body sensors for the whole recording, with 0.80° RMS pose adjustment. The paired arm model leaves 5.43 / 4.55 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 140054

**08 December 2026** · 52.88 s · library · recording build `ce01ed38` · input SHA-256 prefix `6bc43908a00d`

The body stands upright at 8.41–12.30 s while both arms move through a large sweep. The arm fit uses the earlier quiet 2.00–3.80 s interval for the hanging direction and preserves the later sweep as motion.

**Windows in seconds.** Stand 8.40–12.30. Ski 12.60–18.55, 20.55–25.60. Travel 26.80–46.00. Optical shift 0 ms.

**Standing frame.** Native row 513 at 3.142534 s. The headset points +5.07° in the optical room. Auto-Mount uses +5.23° for the quiet headset and fits body forward at +4.23° (−1.00° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 0.1, 9.0, −3.5 | 1.4, 9.2, −11.6 | −179.6, 19.3, 0.9 | 178.3, 19.5, 0.8 |
| Waist · hip midpoint¹ | 0.3, 17.2, −5.3 | 2.2, 18.2, −10.7 | −179.6, −6.6, −1.3 | 178.2, −5.9, −0.7 |
| Chest · neck base | −2.5, −19.7, 14.9 | −2.0, −18.4, 10.8 | 1.9, 18.5, 0.2 | 0.5, 16.7, −0.4 |
| L thigh · knee | 2.1, 11.4, 3.9 | 1.1, 9.2, 6.4 | −8.2, −14.5, −7.7 | −10.8, −13.0, −7.4 |
| R thigh · knee | −0.4, 10.8, 5.6 | −4.2, 9.1, 6.0 | −3.4, −12.0, 7.2 | −4.5, −13.8, 10.6 |
| L shin · pivot | 4.1, 6.2, −6.8 | −2.1, 5.6, 0.0∗ | −73.2, −14.1, −6.5 | −77.5, −12.9, −7.4 |
| R shin · pivot | −5.7, 8.0, −5.9 | 2.7, 4.5, 2.0 | 82.6, −15.1, 1.6 | 86.4, −14.4, 4.5 |
| L upper arm · shoulder | −2.3, −14.0, −5.8 | −2.9, −15.8, −5.8 | −142.1, −1.4, −6.5 | −144.2, 0.4, −9.7 |
| R upper arm · shoulder | 4.7, −12.0, −2.3 | 4.4, −14.0, −5.1 | 133.4, −0.2, 5.7 | 138.9, 6.3, 5.7 |

**Other AM estimates from the same joints.** Using both hip sockets gives (1.4, 9.0, −12.4) cm, a 0.81 cm gap to M. The shoulders give a chest center of (−0.8, −16.3, 14.7) cm, a 4.56 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | −140.6 | −175.9 / −176.8 | −1.08 / +0.07 | −0.90 | +2.05 | +1.15 |
| Waist | −57.0 | −175.1 / −175.8 | −0.68 / +0.84 | −0.68 | +2.19 | +1.51 |
| Chest | −129.6 | +5.7 / +6.6 | −1.39 / +0.77 | +0.94 | +1.22 | +2.16 |
| L thigh | +21.8 | −3.7 / −3.7 | −0.86 / +1.62 | −0.04 | +2.52 | +2.48 |
| R thigh | +105.5 | +1.5 / +3.3 | +0.06 / +2.10 | +1.83 | +0.21 | +2.04 |
| L shin | +169.4 | −70.2 / −70.6 | −1.96 / +2.11 | −0.42 | +4.48 | +4.06 |
| R shin | −126.3 | +88.9 / +92.5 | +1.13 / +0.13 | +3.57 | −4.57 | −1.00 |
| L upper arm | −119.9 | −100.3 / −96.3 | +36.66 / +42.84 | +4.01 | +2.18 | +6.18 |
| R upper arm | −125.0 | +113.6 / +103.0 | −24.71 / −40.94 | −10.56 | −5.67 | −16.23 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of +0.89°. The neck anchor alone favors +0.36° and the two hands alone +1.42°. Applying the proposed turns changes the unforced bend pivot error from 4.49 to 4.87 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 8.18 | 2.06 | 5.7 | 0.00, −0.10, +0.03 | 0.01 |
| Waist | 5.85 | 2.39 | 5.6 | +0.13, +0.70, +0.33 | 0.07 |
| Chest | 4.27 | 2.26 | 4.4 | +0.02, +0.07, −0.27 | 0.02 |
| L thigh | 3.45 | 2.93 | 4.0 | −0.16, −0.06, +0.46 | 0.02 |
| R thigh | 4.22 | 3.85 | 4.3 | +0.03, −0.21, +0.42 | 0.03 |
| L shin | 9.24 | 4.68 | 4.7 | +0.23, −0.47, 0.00 | 0.07 |
| R shin | 12.11 | 5.36 | 4.9 | −0.71, +0.52, −2.04 | 0.21 |
| L upper arm | 1.90 | 4.24 | 4.6 | −0.56, +2.07, −1.04 | 0.87 |
| R upper arm | 3.44 | 8.44 | 4.4 | −0.01, −0.68, −1.07 | 1.51 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the waist center most among the seven torso and leg sensors (2.43 cm). Comparing bend and walking updates moves the thigh centers 0.71 / 0.77 cm. On the arms, removing the hanging-direction prior changes the local mounting by 9.6 / 8.6° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−0.8, 6.0, −2.0) and (2.6, 4.5, 2.2) cm. The stationary-pivot signal alone gives (−3.5, 6.5, 1.1) and (3.7, 4.2, 3.9) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.13 / 0.37 cm and the mounts by 0.04 / 0.20°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +3.87 / +3.94 cm left / right, against −5.83 / −6.28 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.158 / 0.158 | 0.184 / 0.184 | 0.183 / 0.183 | 0.223 / 0.183 | 7.98 / 9.54 |
| Ski 1 | 0.145 / 0.134 | 0.188 / 0.197 | 0.285 / 0.352 | 0.095 / 0.085 | 6.56 / 5.34 |
| Ski 2 | 0.164 / 0.153 | 0.200 / 0.211 | 0.323 / 0.351 | 0.094 / 0.079 | 6.61 / 5.89 |
| Travel | 0.286 / 0.274 | 0.679 / 0.703 | 0.986 / 1.258 | 0.224 / 0.158 | 6.52 / 5.51 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.183 / 0.189 | 0.222 / 0.282 | 0.202 / 0.201 | 0.073 / 0.073 | 0.198 / 0.184 |
| Travel | 0.665 / 0.655 | 0.711 / 1.064 | 0.599 / 0.597 | 0.205 / 0.152 | 0.449 / 0.327 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.195 / 0.071 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 4.75 / 4.32 cm. Across 21 likely walking supports, pivot scatter is 0.97 / 1.01 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.216 / 0.236 | 0.091 / 0.073 | 1.50 / 1.06 | 2.42 / 2.14 |
| Travel | 0.667 / 0.791 | 0.293 / 0.369 | 0.58 / 0.66 | 1.10 / 1.10 |
| After travel | 0.506 / 0.622 | 0.171 / 0.220 | 0.39 / 0.46 | 0.48 / 0.53 |

The full-history microscope fit has 0.249 m/s² residual over the seven body sensors for the whole recording, with 0.79° RMS pose adjustment. The paired arm model leaves 3.94 / 5.67 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 051622

**13 December 2026** · 42.12 s · library · recording build `35f21d17` · input SHA-256 prefix `73261e737246`

The two hip estimates both point right. The right upper arm has the largest disagreement in standing arm heading in this set. The right-shin impulse near 23.08 s is excluded from that leg’s travel comparison.

**Windows in seconds.** Stand 1.70–5.10. Ski 5.25–11.20, 12.40–17.10. Travel 18.00–29.30. Optical shift −20 ms.

**Standing frame.** Native row 450 at 2.799566 s. The headset points −1.84° in the optical room. Auto-Mount uses −1.97° for the quiet headset and fits body forward at +2.46° (+4.43° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | −0.5, 8.0, −5.1 | −0.5, 7.9, −11.0 | −178.6, 18.9, 1.9 | 177.5, 19.3, 1.1 |
| Waist · hip midpoint¹ | −0.9, 18.8, −5.0 | 0.5, 16.4, −10.4 | −177.3, −8.9, −1.8 | 179.2, −7.4, −1.3 |
| Chest · neck base | −0.1, −21.5, 13.0 | −1.1, −18.2, 9.9 | 0.9, 16.8, −1.2 | 1.6, 15.4, −0.5 |
| L thigh · knee | 1.0, 13.3, 5.0 | 0.5, 10.3, 6.7 | −0.9, −13.4, −3.7 | −2.2, −11.1, −4.2 |
| R thigh · knee | −1.7, 11.2, 4.7 | −3.0, 9.9, 6.2 | 8.0, −14.6, 7.8 | 9.5, −16.0, 8.0 |
| L shin · pivot | 4.4, 7.0, −7.2 | −1.8, 6.2, 0.0∗ | −78.2, −17.4, −1.8 | −82.4, −16.3, −2.8 |
| R shin · pivot | −5.2, 7.8, −7.2 | 2.2, 3.5, 1.6 | 88.2, −17.1, −2.8 | 91.2, −16.9, 0.4 |
| L upper arm · shoulder | −3.8, −15.1, −4.1 | −4.7, −17.2, −4.7 | −118.4, −3.2, −6.5 | −129.1, 0.9, −8.4 |
| R upper arm · shoulder | 3.9, −12.9, −1.9 | 4.4, −14.6, −5.1 | 127.4, 0.9, 5.7 | 145.1, 7.0, 5.3 |

**Other AM estimates from the same joints.** Using both hip sockets gives (−0.8, 8.0, −10.5) cm, a 0.56 cm gap to M. The shoulders give a chest center of (0.0, −17.4, 12.3) cm, a 2.80 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | −152.9 | −176.6 / +179.1 | +4.26 / +3.50 | −4.36 | +3.60 | −0.76 |
| Waist | +178.1 | −174.8 / −177.9 | +4.36 / +4.69 | −3.09 | +3.42 | +0.33 |
| Chest | −48.3 | +2.2 / +2.0 | +3.11 / +2.49 | −0.12 | −0.50 | −0.63 |
| L thigh | −35.6 | +0.4 / −0.9 | +2.87 / +3.08 | −1.28 | +1.49 | +0.21 |
| R thigh | −127.3 | +11.6 / +9.1 | +5.74 / +1.72 | −2.50 | −1.52 | −4.03 |
| L shin | +104.5 | −76.1 / −77.9 | +4.24 / +6.91 | −1.82 | +4.49 | +2.67 |
| R shin | +62.6 | +93.9 / +94.3 | +7.30 / +3.68 | +0.32 | −3.95 | −3.62 |
| L upper arm | +23.8 | −92.5 / −91.8 | +27.66 / +39.19 | +0.71 | +10.82 | +11.52 |
| R upper arm | −76.8 | +112.3 / +104.4 | −13.09 / −38.91 | −7.94 | −17.88 | −25.82 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of −1.63°. The neck anchor alone favors −1.04° and the two hands alone −2.23°. Applying the proposed turns changes the unforced bend pivot error from 3.60 to 4.12 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 5.87 | 3.68 | 6.0 | +0.06, 0.00, +0.07 | 0.03 |
| Waist | 6.10 | 3.76 | 6.0 | +0.05, +0.05, +0.03 | 0.06 |
| Chest | 4.68 | 1.66 | 4.5 | −0.01, +0.52, +0.13 | 0.03 |
| L thigh | 3.49 | 2.78 | 4.1 | −0.08, −0.29, +0.21 | 0.03 |
| R thigh | 2.37 | 2.03 | 4.5 | −0.05, −0.20, +0.34 | 0.06 |
| L shin | 9.49 | 4.70 | 5.2 | −0.14, −0.47, 0.00 | 0.08 |
| R shin | 12.22 | 4.95 | 5.5 | −0.30, +0.60, −1.62 | 0.21 |
| L upper arm | 2.39 | 11.75 | 4.0 | −0.26, +0.83, −0.64 | 3.89 |
| R upper arm | 3.63 | 18.73 | 4.0 | −0.41, −0.53, −0.29 | 6.19 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the hip center most among the seven torso and leg sensors (2.10 cm). Comparing bend and walking updates moves the thigh centers 0.42 / 0.63 cm. On the arms, removing the hanging-direction prior changes the local mounting by 1.6 / 3.9° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−0.4, 6.2, −1.7) and (1.8, 3.4, 1.6) cm. The stationary-pivot signal alone gives (−2.8, 7.3, 1.1) and (3.2, 3.3, 4.2) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.04 / 0.93 cm and the mounts by 0.12 / 0.25°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +3.05 / +2.99 cm left / right, against −5.71 / −5.34 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.051 / 0.052 | 0.095 / 0.103 | 0.105 / 0.102 | 0.041 / 0.037 | 9.61 / 9.98 |
| Ski 1 | 0.110 / 0.106 | 0.148 / 0.149 | 0.217 / 0.263 | 0.089 / 0.088 | 4.83 / 5.68 |
| Ski 2 | 0.127 / 0.125 | 0.177 / 0.186 | 0.325 / 0.435 | 0.129 / 0.113 | 4.92 / 4.79 |
| Travel | 0.298 / 0.304 | 0.801 / 0.819 | 1.071 / 1.624 | 0.226 / 0.192 | 4.73 / 5.47 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.151 / 0.153 | 0.192 / 0.274 | 0.177 / 0.176 | 0.070 / 0.076 | 0.235 / 0.219 |
| Travel | 0.787 / 0.793 | 0.703 / 1.385 | 0.638 / 0.631 | 0.218 / 0.191 | 0.645 / 0.547 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.199 / 0.084 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 3.76 / 3.30 cm. Across 8 likely walking supports, pivot scatter is 0.90 / 0.86 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.175 / 0.205 | 0.078 / 0.065 | 1.87 / 1.08 | 2.37 / 2.12 |
| Travel | 0.741 / 0.992 | 0.321 / 0.436 | 0.62 / 0.80 | 1.18 / 1.26 |
| After travel | 0.351 / 0.397 | 0.124 / 0.138 | 0.29 / 0.32 | 1.09 / 1.07 |

The full-history microscope fit has 0.237 m/s² residual over the seven body sensors for the whole recording, with 0.77° RMS pose adjustment. The paired arm model leaves 5.84 / 4.90 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 073346

**13 December 2026** · 41.82 s · library · recording build `35f21d17` · input SHA-256 prefix `2fe378011142`

Changing the fit moves both thighs left, especially the right. The chest shifts slightly right instead. A common room turn cannot produce this pattern. The second travel interval supplies useful motion after the first walk.

**Windows in seconds.** Stand 1.80–5.10. Ski 5.10–10.15. Travel 11.00–26.20, 30.80–37.00. Optical shift −40 ms.

**Standing frame.** Native row 544 at 3.368422 s. The headset points +2.59° in the optical room. Auto-Mount uses +2.38° for the quiet headset and fits body forward at +4.56° (+2.18° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 1.0, 7.0, −4.1 | 0.4, 6.6, −12.1 | −178.2, 15.9, −0.2 | −179.3, 15.9, −0.3 |
| Waist · hip midpoint¹ | −0.6, 15.8, −5.2 | −0.1, 15.9, −10.8 | −176.7, −10.8, −0.8 | −179.6, −9.7, −0.5 |
| Chest · neck base | −1.0, −21.1, 13.8 | −0.9, −18.5, 9.5 | 1.6, 13.9, −2.3 | 0.8, 12.5, −2.7 |
| L thigh · knee | 0.7, 11.8, 5.2 | 1.1, 9.6, 7.4 | −0.1, −12.9, −3.5 | −0.7, −9.9, −4.5 |
| R thigh · knee | −1.0, 11.5, 5.9 | −3.2, 8.2, 6.1 | 6.4, −12.6, 7.5 | 8.0, −15.2, 9.5 |
| L shin · pivot | 2.1, 6.9, −8.2 | −1.7, 4.4, 0.0∗ | −79.1, −16.7, −1.2 | −82.6, −16.1, −2.1 |
| R shin · pivot | −4.0, 7.4, −7.9 | 1.8, 4.9, 0.3 | 89.1, −15.8, −4.0 | 87.9, −16.1, −1.7 |
| L upper arm · shoulder | −4.4, −16.8, −4.3 | −5.3, −17.2, −5.5 | −122.7, 0.6, −6.8 | −123.3, 2.6, −7.9 |
| R upper arm · shoulder | 4.1, −14.9, −3.5 | 5.7, −14.9, −6.0 | 131.0, 1.3, 2.6 | 134.8, 6.6, 5.1 |

**Other AM estimates from the same joints.** Using both hip sockets gives (0.8, 7.0, −13.6) cm, a 1.63 cm gap to M. The shoulders give a chest center of (−0.6, −16.5, 14.5) cm, a 5.40 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | +109.1 | −174.6 / −179.8 | +1.22 / −2.90 | −5.17 | +1.06 | −4.12 |
| Waist | +70.9 | −173.0 / −176.6 | +1.16 / +0.29 | −3.65 | +2.77 | −0.88 |
| Chest | −132.0 | +5.6 / +6.2 | +1.47 / +2.81 | +0.64 | +0.70 | +1.34 |
| L thigh | −105.6 | +2.8 / −0.3 | −0.06 / −2.21 | −3.06 | +0.91 | −2.16 |
| R thigh | +103.1 | +13.6 / +10.3 | +4.88 / −0.52 | −3.32 | −2.07 | −5.40 |
| L shin | +149.6 | −73.2 / −80.1 | +3.36 / +0.31 | −6.82 | +3.78 | −3.04 |
| R shin | −18.1 | +96.4 / +96.0 | +4.52 / +4.57 | −0.45 | +0.50 | +0.05 |
| L upper arm | −28.8 | −89.5 / −84.7 | +30.69 / +35.96 | +4.74 | +0.54 | +5.27 |
| R upper arm | +75.7 | +114.7 / +104.2 | −18.98 / −33.23 | −10.53 | −3.73 | −14.25 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of +0.79°. The neck anchor alone favors +0.55° and the two hands alone +1.03°. Applying the proposed turns changes the unforced bend pivot error from 2.76 to 3.14 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 8.05 | 1.06 | 5.0 | −0.01, −0.05, −0.08 | 0.02 |
| Waist | 5.58 | 3.02 | 5.0 | −0.03, 0.00, −0.09 | 0.02 |
| Chest | 4.97 | 1.60 | 4.0 | +0.02, +0.42, +0.09 | 0.02 |
| L thigh | 3.15 | 3.21 | 3.8 | −0.11, −0.27, +0.39 | 0.04 |
| R thigh | 4.01 | 3.87 | 3.9 | +0.08, −0.23, +0.50 | 0.04 |
| L shin | 9.35 | 3.93 | 4.2 | +0.13, −0.25, 0.00 | 0.07 |
| R shin | 10.34 | 2.34 | 4.5 | −0.30, −0.17, −0.31 | 0.15 |
| L upper arm | 1.58 | 2.32 | 4.0 | −0.26, −0.01, 0.00 | 0.80 |
| R upper arm | 2.98 | 6.87 | 7.0 | +0.11, −0.27, −0.22 | 0.51 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the hip center most among the seven torso and leg sensors (1.68 cm). Comparing bend and walking updates moves the thigh centers 1.25 / 1.16 cm. On the arms, removing the hanging-direction prior changes the local mounting by 5.0 / 6.1° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−0.3, 4.8, −3.0) and (1.0, 4.9, −0.3) cm. The stationary-pivot signal alone gives (−2.7, 4.9, 1.2) and (3.1, 5.0, 3.4) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.42 / 0.62 cm and the mounts by 0.70 / 0.63°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +2.93 / +3.21 cm left / right, against −3.52 / −3.95 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.051 / 0.050 | 0.059 / 0.062 | 0.077 / 0.083 | 0.036 / 0.033 | 7.90 / 8.97 |
| Ski 1 | 0.146 / 0.136 | 0.177 / 0.186 | 0.256 / 0.273 | 0.124 / 0.116 | 6.11 / 6.92 |
| Travel | 0.366 / 0.317 | 0.787 / 0.782 | 0.972 / 1.439 | 0.300 / 0.208 | 5.24 / 5.46 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.176 / 0.185 | 0.179 / 0.189 | 0.161 / 0.160 | 0.091 / 0.096 | 0.356 / 0.352 |
| Travel | 0.823 / 0.730 | 0.689 / 1.299 | 0.568 / 0.572 | 0.210 / 0.178 | 0.732 / 0.567 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.144 / 0.083 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 2.58 / 2.29 cm. Across 23 likely walking supports, pivot scatter is 1.13 / 1.17 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.192 / 0.198 | 0.092 / 0.073 | 1.75 / 1.05 | 2.69 / 2.23 |
| Travel | 0.710 / 0.900 | 0.331 / 0.423 | 0.65 / 0.78 | 1.41 / 1.39 |
| After travel | 0.461 / 0.532 | 0.175 / 0.189 | 0.37 / 0.42 | 0.96 / 0.99 |

The full-history microscope fit has 0.330 m/s² residual over the seven body sensors for the whole recording, with 0.75° RMS pose adjustment. The paired arm model leaves 5.08 / 5.70 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 091304

**13 December 2026** · 35.35 s · library · recording build `35f21d17` · input SHA-256 prefix `6fbcd1a4aa24`

Auto-Mount puts the right thigh about 8° right of the headset and the left about 1°. The microscope puts both near 2°. The disagreement is concentrated in the right leg. The standing headset itself is a few tenths of a degree from optical zero.

**Windows in seconds.** Stand 1.20–3.80. Ski 3.70–9.60, 10.00–14.80. Travel 15.30–30.70. Optical shift −34 ms.

**Standing frame.** Native row 413 at 2.557772 s. The headset points +0.58° in the optical room. Auto-Mount uses +1.35° for the quiet headset and fits body forward at +4.70° (+3.35° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 0.6, 10.3, −3.7 | 0.9, 9.8, −13.0 | −178.2, 17.9, 0.4 | 179.0, 17.6, 0.7 |
| Waist · hip midpoint¹ | −0.7, 17.6, −5.1 | 0.1, 18.4, −11.6 | −177.4, −8.0, −1.0 | −179.3, −7.3, −0.7 |
| Chest · neck base | 0.1, −20.2, 14.2 | −0.3, −19.1, 10.0 | 0.6, 14.2, −1.0 | 1.2, 12.8, −0.9 |
| L thigh · knee | 1.1, 10.0, 3.7 | 0.6, 9.0, 6.8 | −1.7, −13.6, −2.7 | −4.5, −9.7, −3.3 |
| R thigh · knee | −1.3, 9.3, 4.5 | −3.3, 8.0, 6.0 | 6.4, −14.1, 7.0 | 7.5, −15.2, 8.5 |
| L shin · pivot | 0.6, 7.2, −8.3 | −2.0, 4.9, 0.0∗ | −78.3, −16.3, −0.7 | −82.1, −15.4, −2.4 |
| R shin · pivot | −4.0, 8.3, −8.9 | 2.0, 4.2, 0.1 | 86.3, −16.1, −4.7 | 89.8, −16.2, −0.8 |
| L upper arm · shoulder | −3.3, −14.7, −4.9 | −3.6, −17.0, −7.1 | −123.5, −2.8, −4.9 | −128.3, −0.6, −6.5 |
| R upper arm · shoulder | 4.7, −12.9, −3.0 | 5.2, −14.5, −6.4 | 127.8, 0.4, 3.9 | 130.3, 5.5, 5.0 |

**Other AM estimates from the same joints.** Using both hip sockets gives (1.1, 10.3, −13.5) cm, a 0.70 cm gap to M. The shoulders give a chest center of (0.1, −17.1, 13.9) cm, a 4.37 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | +59.9 | −174.3 / −179.2 | +3.45 / +1.44 | −4.93 | +2.92 | −2.01 |
| Waist | +40.8 | −173.6 / −176.9 | +3.13 / +1.76 | −3.27 | +1.90 | −1.37 |
| Chest | −164.1 | +4.5 / +3.5 | +3.28 / +1.66 | −0.97 | −0.65 | −1.62 |
| L thigh | −106.2 | +0.5 / −1.8 | +1.34 / +2.05 | −2.26 | +2.97 | +0.71 |
| R thigh | +24.9 | +14.4 / +10.0 | +8.01 / +2.07 | −4.45 | −1.48 | −5.93 |
| L shin | −120.3 | −74.3 / −78.7 | +3.70 / +3.60 | −4.45 | +4.35 | −0.10 |
| R shin | −87.1 | +95.3 / +96.7 | +8.13 / +4.85 | +1.36 | −4.65 | −3.28 |
| L upper arm | −82.5 | −88.4 / −88.3 | +34.39 / +39.34 | +0.11 | +4.84 | +4.95 |
| R upper arm | −37.1 | +107.1 / +105.0 | −21.24 / −25.89 | −2.09 | −2.56 | −4.64 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of −0.69°. The neck anchor alone favors +0.38° and the two hands alone −1.81°. Applying the proposed turns changes the unforced bend pivot error from 3.57 to 4.19 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 9.33 | 2.97 | 5.4 | −0.02, 0.00, −0.01 | 0.04 |
| Waist | 6.55 | 2.03 | 5.4 | +0.04, +0.57, +0.05 | 0.03 |
| Chest | 4.36 | 1.53 | 4.3 | −0.03, +0.29, +0.11 | 0.06 |
| L thigh | 3.26 | 4.90 | 3.7 | −0.05, −0.46, +0.30 | 0.06 |
| R thigh | 2.85 | 2.37 | 3.8 | +0.10, −0.26, +0.39 | 0.07 |
| L shin | 9.01 | 4.72 | 4.6 | +0.35, −0.38, 0.00 | 0.09 |
| R shin | 11.49 | 5.91 | 4.6 | −0.46, −0.12, −0.07 | 0.17 |
| L upper arm | 3.18 | 5.53 | 4.7 | −0.71, −0.32, +0.60 | 1.58 |
| R upper arm | 3.81 | 5.74 | 4.9 | −0.14, −2.10, +0.07 | 1.10 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the hip center most among the seven torso and leg sensors (2.54 cm). Comparing bend and walking updates moves the thigh centers 1.12 / 0.95 cm. On the arms, removing the hanging-direction prior changes the local mounting by 9.0 / 4.4° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−1.0, 5.0, −2.2) and (1.4, 4.2, −0.5) cm. The stationary-pivot signal alone gives (−3.1, 5.3, 1.5) and (3.1, 4.6, 3.2) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.29 / 0.30 cm and the mounts by 0.14 / 0.12°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +3.42 / +3.11 cm left / right, against −2.21 / −4.34 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.057 / 0.059 | 0.070 / 0.073 | 0.080 / 0.078 | 0.035 / 0.034 | 6.22 / 6.53 |
| Ski 1 | 0.137 / 0.125 | 0.200 / 0.211 | 0.323 / 0.348 | 0.118 / 0.113 | 7.41 / 7.54 |
| Ski 2 | 0.167 / 0.154 | 0.190 / 0.197 | 0.309 / 0.335 | 0.133 / 0.132 | 7.76 / 7.86 |
| Travel | 0.317 / 0.304 | 0.828 / 0.837 | 1.076 / 1.552 | 0.200 / 0.167 | 5.90 / 6.09 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.207 / 0.203 | 0.223 / 0.253 | 0.211 / 0.209 | 0.104 / 0.125 | 0.382 / 0.363 |
| Travel | 0.873 / 0.796 | 0.782 / 1.320 | 0.617 / 0.623 | 0.168 / 0.170 | 0.641 / 0.573 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.181 / 0.090 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 2.95 / 3.18 cm. Across 19 likely walking supports, pivot scatter is 1.08 / 0.99 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.222 / 0.232 | 0.103 / 0.083 | 1.75 / 1.16 | 2.92 / 2.74 |
| Travel | 0.755 / 0.963 | 0.345 / 0.444 | 0.66 / 0.83 | 1.14 / 1.18 |
| After travel | 0.569 / 0.717 | 0.212 / 0.265 | 0.41 / 0.49 | 1.15 / 1.18 |

The full-history microscope fit has 0.323 m/s² residual over the seven body sensors for the whole recording, with 0.93° RMS pose adjustment. The paired arm model leaves 6.85 / 5.47 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 040657

**14 December 2026** · 55.19 s · library · recording build `db4a69d1` · input SHA-256 prefix `8d52df842012`

The mean thigh direction is left of the headset in both solutions. The apparent spread reverses sign between solutions. Contact is released at 5.85–8.90 s. The separate 040823 live follow-up is outside this set of calibrations.

**Windows in seconds.** Stand 2.40–5.90. Ski 9.35–15.55, 16.20–21.10. Travel 33.30–50.90. Optical shift −7 ms.

**Standing frame.** Native row 472 at 2.915499 s. The headset points +5.11° in the optical room. Auto-Mount uses +5.34° for the quiet headset and fits body forward at +4.53° (−0.81° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 0.8, 7.2, −6.1 | −0.5, 6.8, −12.4 | 179.0, 17.7, −0.4 | 178.0, 18.5, −0.8 |
| Waist · hip midpoint¹ | 0.1, 19.3, −5.0 | −0.3, 17.8, −9.8 | −177.4, −9.7, −1.1 | −179.7, −8.8, −1.0 |
| Chest · neck base | −0.2, −21.8, 15.0 | −0.1, −20.7, 11.1 | 1.4, 18.7, −0.9 | 0.1, 18.2, −0.1 |
| L thigh · knee | 0.8, 11.7, 5.2 | 0.4, 10.6, 7.4 | −2.4, −12.1, −5.0 | −5.8, −9.2, −5.6 |
| R thigh · knee | −0.4, 11.3, 6.0 | −0.4, 10.2, 6.5 | 9.8, −14.1, 6.0 | 15.0, −15.4, 5.8 |
| L shin · pivot | 1.8, 7.2, −7.7 | −2.5, 5.8, 0.0∗ | −81.4, −19.4, 1.0 | −84.9, −18.6, 0.3 |
| R shin · pivot | −1.6, 7.4, −6.0 | 2.6, 4.5, 1.2 | 80.3, −18.7, −2.2 | 85.2, −18.6, 0.1 |
| L upper arm · shoulder | −4.3, −13.2, −4.6 | −5.2, −15.5, −4.9 | −123.6, 1.4, −7.5 | −129.1, 5.3, −10.5 |
| R upper arm · shoulder | 4.4, −12.4, −3.1 | 5.7, −13.6, −4.4 | 127.0, 1.3, 6.2 | 131.2, 8.8, 8.4 |

**Other AM estimates from the same joints.** Using both hip sockets gives (−1.2, 7.2, −12.9) cm, a 0.90 cm gap to M. The shoulders give a chest center of (−0.3, −18.8, 14.0) cm, a 3.41 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | −103.5 | −177.4 / −179.6 | −1.27 / −2.59 | −2.26 | +0.94 | −1.33 |
| Waist | −24.6 | −172.8 / −174.7 | −0.51 / −0.09 | −1.88 | +2.30 | +0.42 |
| Chest | +32.0 | +6.1 / +6.0 | −0.36 / +1.08 | −0.08 | +1.51 | +1.44 |
| L thigh | +145.0 | −0.1 / −1.5 | −3.13 / −1.05 | −1.44 | +3.52 | +2.08 |
| R thigh | +46.8 | +15.4 / +16.0 | +1.08 / −3.51 | +0.57 | −5.15 | −4.59 |
| L shin | −125.1 | −80.0 / −81.9 | −3.38 / −1.54 | −1.89 | +3.73 | +1.85 |
| R shin | −99.2 | +89.1 / +89.6 | +3.29 / −1.86 | +0.52 | −5.67 | −5.15 |
| L upper arm | +169.4 | −90.9 / −87.4 | +27.75 / +36.66 | +3.57 | +5.34 | +8.92 |
| R upper arm | −168.4 | +115.2 / +108.2 | −16.86 / −28.04 | −6.99 | −4.19 | −11.17 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of +0.17°. The neck anchor alone favors −0.13° and the two hands alone +0.48°. Applying the proposed turns changes the unforced bend pivot error from 2.89 to 2.98 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 6.43 | 1.27 | 6.0 | −0.09, −0.05, +0.17 | 0.03 |
| Waist | 5.00 | 2.46 | 5.8 | −0.02, +0.55, +0.27 | 0.03 |
| Chest | 4.04 | 1.75 | 4.6 | +0.05, +0.10, +0.42 | 0.03 |
| L thigh | 2.45 | 4.58 | 3.8 | −0.12, −0.07, +0.30 | 0.06 |
| R thigh | 1.19 | 5.35 | 3.9 | +0.13, −0.12, +0.28 | 0.05 |
| L shin | 8.94 | 3.86 | 4.8 | +0.43, −0.18, 0.00 | 0.10 |
| R shin | 8.84 | 6.04 | 4.7 | −0.56, +0.29, −1.22 | 0.20 |
| L upper arm | 2.46 | 7.30 | 4.2 | +0.08, −0.44, −0.46 | 0.09 |
| R upper arm | 2.14 | 8.82 | 4.2 | −0.09, −0.59, −1.63 | 0.78 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the hip center most among the seven torso and leg sensors (1.72 cm). Comparing bend and walking updates moves the thigh centers 0.81 / 0.75 cm. On the arms, removing the hanging-direction prior changes the local mounting by 11.1 / 9.3° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−2.1, 6.1, −2.9) and (2.4, 4.4, 1.1) cm. The stationary-pivot signal alone gives (−4.4, 6.3, 2.1) and (3.9, 4.3, 4.6) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.09 / 0.53 cm and the mounts by 0.23 / 0.09°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +4.74 / +4.24 cm left / right, against −2.80 / −2.42 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.040 / 0.040 | 0.036 / 0.037 | 0.062 / 0.091 | 0.031 / 0.031 | 7.64 / 8.74 |
| Ski 1 | 0.146 / 0.128 | 0.141 / 0.146 | 0.265 / 0.304 | 0.123 / 0.116 | 6.56 / 6.60 |
| Ski 2 | 0.110 / 0.091 | 0.162 / 0.163 | 0.246 / 0.272 | 0.100 / 0.088 | 5.70 / 6.01 |
| Travel | 0.313 / 0.307 | 0.771 / 0.784 | 0.914 / 1.469 | 0.224 / 0.194 | 5.74 / 5.83 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.180 / 0.178 | 0.205 / 0.246 | 0.199 / 0.199 | 0.079 / 0.076 | 0.287 / 0.287 |
| Travel | 0.755 / 0.745 | 0.581 / 1.281 | 0.521 / 0.521 | 0.170 / 0.136 | 0.579 / 0.503 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.147 / 0.073 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 2.70 / 2.76 cm. Across 17 likely walking supports, pivot scatter is 0.75 / 0.75 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.182 / 0.192 | 0.083 / 0.066 | 1.52 / 0.87 | 2.94 / 2.76 |
| Travel | 0.671 / 0.912 | 0.369 / 0.484 | 0.62 / 0.79 | 1.17 / 1.26 |
| After travel | 0.290 / 0.349 | 0.115 / 0.133 | 0.25 / 0.29 | 0.58 / 0.59 |

The full-history microscope fit has 0.292 m/s² residual over the seven body sensors for the whole recording, with 0.65° RMS pose adjustment. The paired arm model leaves 5.09 / 5.80 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 075400

**18 December 2026** · 35.90 s · library · recording build `33dd4330-dirty` · input SHA-256 prefix `d8fd93347762`

A possible step between bends releases contact at 10.50–11.55 s. The model assumes a return to the same sites. Hip heading crosses headset forward between the two fits, while the two shin headings move in opposite directions.

**Windows in seconds.** Stand 1.70–4.25. Ski 4.35–9.80, 12.10–17.10. Travel 22.80–33.20. Optical shift −30 ms.

**Standing frame.** Native row 454 at 2.789607 s. The headset points +2.39° in the optical room. Auto-Mount uses +2.46° for the quiet headset and fits body forward at +4.91° (+2.45° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 0.6, 9.8, −4.7 | −0.3, 10.7, −13.9 | 179.5, 19.6, −1.0 | 177.6, 19.9, −1.1 |
| Waist · hip midpoint¹ | −1.0, 15.6, −3.8 | 0.1, 20.7, −11.5 | −179.1, −7.9, −1.4 | 179.9, −6.7, −0.3 |
| Chest · neck base | 0.3, −23.1, 14.8 | −0.8, −19.3, 10.8 | 3.6, 18.7, 0.3 | 4.4, 18.3, −0.4 |
| L thigh · knee | 5.2, 10.1, 3.3 | 0.0, 8.8, 6.6 | −4.8, −17.5, −10.5 | −9.8, −14.3, −8.1 |
| R thigh · knee | −0.7, 14.3, 4.1 | −0.3, 9.0, 5.3 | 4.2, −16.7, 2.4 | 8.4, −16.9, 2.1 |
| L shin · pivot | 1.3, 7.2, −4.4 | −1.9, 6.4, 0.0∗ | −61.6, −17.2, −6.2 | −72.4, −14.8, −6.8 |
| R shin · pivot | −1.5, 7.3, −4.8 | 2.5, 2.9, 1.7 | 73.1, −18.9, 2.5 | 78.6, −16.9, 4.2 |
| L upper arm · shoulder | −4.3, −15.5, −4.5 | −5.1, −15.9, −5.8 | −121.8, −0.2, −6.1 | −126.7, 4.1, −7.3 |
| R upper arm · shoulder | 5.6, −13.6, −1.7 | 6.6, −13.6, −3.0 | 114.3, 1.5, 1.8 | 106.1, 7.4, 0.2 |

**Other AM estimates from the same joints.** Using both hip sockets gives (1.2, 9.8, −12.3) cm, a 2.36 cm gap to M. The shoulders give a chest center of (−0.1, −17.9, 14.5) cm, a 3.98 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | +113.4 | −175.8 / +178.1 | +2.43 / −1.78 | −6.10 | +1.90 | −4.20 |
| Waist | +116.1 | −174.3 / −178.0 | +2.46 / −0.39 | −3.70 | +0.84 | −2.85 |
| Chest | +134.7 | +6.8 / +5.5 | +0.72 / −1.57 | −1.28 | −1.01 | −2.29 |
| L thigh | +132.0 | 0.0 / −7.3 | +2.06 / −0.85 | −7.36 | +4.45 | −2.91 |
| R thigh | −30.8 | +13.4 / +11.9 | +7.23 / +1.62 | −1.51 | −4.11 | −5.62 |
| L shin | −19.3 | −57.0 / −65.3 | +2.26 / +5.01 | −8.32 | +11.08 | +2.76 |
| R shin | +156.4 | +79.5 / +78.4 | +3.84 / −3.24 | −1.02 | −6.06 | −7.08 |
| L upper arm | +70.7 | −82.3 / −83.9 | +37.08 / +40.36 | −1.61 | +4.89 | +3.28 |
| R upper arm | +68.3 | +92.2 / +86.9 | −24.25 / −21.56 | −5.29 | +7.99 | +2.69 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of +0.44°. The neck anchor alone favors +0.91° and the two hands alone −0.04°. Applying the proposed turns changes the unforced bend pivot error from 3.68 to 3.75 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 9.26 | 1.93 | 6.1 | −0.01, +0.20, −0.17 | 0.02 |
| Waist | 9.24 | 1.76 | 6.1 | +0.02, +1.22, +0.07 | 0.04 |
| Chest | 5.60 | 1.26 | 4.7 | +0.01, +0.08, +0.14 | 0.07 |
| L thigh | 6.28 | 5.85 | 4.2 | −0.37, +0.18, +0.48 | 0.09 |
| R thigh | 5.49 | 4.13 | 4.5 | +0.05, −0.11, +0.29 | 0.04 |
| L shin | 5.48 | 11.32 | 5.1 | +0.03, −0.09, 0.00 | 0.06 |
| R shin | 8.81 | 6.53 | 5.6 | +0.17, +0.52, −1.75 | 0.18 |
| L upper arm | 1.57 | 6.55 | 5.3 | −1.07, 0.00, +0.21 | 1.17 |
| R upper arm | 1.62 | 10.13 | 7.1 | +0.39, −0.91, +0.24 | 1.11 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the waist center most among the seven torso and leg sensors (4.91 cm). Comparing bend and walking updates moves the thigh centers 1.26 / 0.40 cm. On the arms, removing the hanging-direction prior changes the local mounting by 11.9 / 5.2° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−0.2, 6.6, −2.5) and (2.2, 2.9, 1.8) cm. The stationary-pivot signal alone gives (−2.3, 6.5, 1.1) and (2.2, 1.5, 4.0) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.07 / 1.34 cm and the mounts by 0.11 / 0.09°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +2.84 / +2.92 cm left / right, against −3.18 / −2.72 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.058 / 0.057 | 0.067 / 0.077 | 0.101 / 0.105 | 0.035 / 0.034 | 6.52 / 6.99 |
| Ski 1 | 0.155 / 0.144 | 0.196 / 0.202 | 0.350 / 0.378 | 0.087 / 0.080 | 5.20 / 5.23 |
| Ski 2 | 0.168 / 0.152 | 0.223 / 0.235 | 0.323 / 0.329 | 0.108 / 0.100 | 5.49 / 5.27 |
| Travel | 0.315 / 0.321 | 1.101 / 1.118 | 1.196 / 1.491 | 0.212 / 0.195 | 3.63 / 3.95 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.184 / 0.203 | 0.260 / 0.274 | 0.240 / 0.240 | 0.080 / 0.086 | 0.376 / 0.386 |
| Travel | 1.062 / 1.048 | 0.767 / 0.966 | 0.517 / 0.522 | 0.170 / 0.166 | 0.602 / 0.512 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.145 / 0.091 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 3.59 / 3.57 cm. Across 14 likely walking supports, pivot scatter is 1.06 / 1.04 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.237 / 0.243 | 0.093 / 0.077 | 1.11 / 0.84 | 2.07 / 2.10 |
| Travel | 0.893 / 1.018 | 0.390 / 0.419 | 0.78 / 0.87 | 1.13 / 1.13 |
| After travel | 0.417 / 0.473 | 0.165 / 0.159 | 0.33 / 0.36 | 0.68 / 0.66 |

The full-history microscope fit has 0.240 m/s² residual over the seven body sensors for the whole recording, with 0.77° RMS pose adjustment. The paired arm model leaves 5.34 / 4.93 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 052646

**19 December 2026** · 40.81 s · working copy, wearer inferred · recording build `v21.1.6-shark-alpha-v2-dirty` · input SHA-256 prefix `1843d950f29c`

The chest estimates are on the same side of headset forward. The hip changes sides. The differing signs at the hip and chest call for a check of relative trunk rotation before assigning one heading to the whole body.

**Windows in seconds.** Stand 1.75–4.80. Ski 5.05–11.52, 14.90–20.40. Travel 21.30–35.60. Optical shift 0 ms.

**Standing frame.** Native row 434 at 2.645118 s. The headset points −6.26° in the optical room. Auto-Mount uses −6.12° for the quiet headset and fits body forward at −5.35° (+0.77° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 0.2, 10.6, −4.3 | 1.8, 10.7, −14.6 | −178.5, 19.6, −2.7 | 178.2, 19.6, −3.0 |
| Waist · hip midpoint¹ | −0.8, 16.5, −4.7 | 1.0, 19.3, −11.9 | −177.8, −7.2, −2.0 | 179.7, −5.8, −1.4 |
| Chest · neck base | −1.6, −23.2, 14.0 | −1.2, −21.5, 11.2 | 0.8, 12.5, 0.0 | 1.3, 11.7, 0.3 |
| L thigh · knee | 1.4, 10.7, 3.3 | 0.8, 6.6, 5.7 | −2.0, −18.7, −10.8 | −4.7, −17.1, −11.7 |
| R thigh · knee | −2.8, 11.1, 4.6 | −3.2, 7.2, 5.6 | −1.5, −12.3, 10.6 | −0.3, −13.7, 10.0 |
| L shin · pivot | 1.9, 6.4, −5.5 | −2.4, 6.5, 0.0∗ | −73.2, −14.6, −3.3 | −75.9, −13.1, −5.0 |
| R shin · pivot | −1.1, 7.7, −5.5 | 1.7, 3.3, 0.5 | 76.2, −16.6, 2.2 | 79.1, −14.4, 4.4 |
| L upper arm · shoulder | −4.7, −12.8, −3.9 | −3.9, −15.6, −5.6 | −120.6, 0.8, −6.3 | −129.1, 4.6, −8.3 |
| R upper arm · shoulder | 5.3, −13.5, −2.3 | 5.2, −14.8, −5.2 | 121.6, 1.4, 4.0 | 122.9, 7.5, 3.4 |

**Other AM estimates from the same joints.** Using both hip sockets gives (0.5, 10.6, −14.0) cm, a 1.47 cm gap to M. The shoulders give a chest center of (−0.4, −17.8, 14.3) cm, a 4.89 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | −171.8 | +175.7 / +170.0 | +0.58 / −1.94 | −5.76 | +3.24 | −2.53 |
| Waist | +19.3 | +177.3 / +175.1 | +1.44 / +1.59 | −2.21 | +2.37 | +0.15 |
| Chest | −45.6 | −5.0 / −3.9 | +0.57 / +1.24 | +1.13 | −0.47 | +0.67 |
| L thigh | +149.5 | −7.3 / −7.6 | +0.53 / +3.18 | −0.35 | +3.00 | +2.65 |
| R thigh | −167.8 | −4.6 / −6.3 | +3.34 / +0.56 | −1.68 | −1.11 | −2.78 |
| L shin | +179.1 | −78.7 / −79.8 | +0.97 / +3.02 | −1.16 | +3.21 | +2.05 |
| R shin | +37.6 | +70.8 / +70.6 | +0.56 / −3.20 | −0.23 | −3.53 | −3.76 |
| L upper arm | +178.4 | −95.2 / −92.7 | +31.81 / +42.71 | +2.53 | +8.38 | +10.91 |
| R upper arm | −136.7 | +94.8 / +86.5 | −20.31 / −30.11 | −8.35 | −1.45 | −9.81 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of +1.99°. The neck anchor alone favors +2.46° and the two hands alone +1.51°. Applying the proposed turns changes the unforced bend pivot error from 3.09 to 3.36 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 10.35 | 3.24 | 5.8 | +0.05, −0.07, −0.20 | 0.08 |
| Waist | 7.87 | 2.80 | 5.6 | +0.10, +0.86, −0.20 | 0.08 |
| Chest | 3.37 | 1.00 | 4.3 | +0.05, +0.03, +0.12 | 0.01 |
| L thigh | 4.82 | 3.46 | 4.1 | −0.23, −0.12, +0.17 | 0.02 |
| R thigh | 4.07 | 1.88 | 4.5 | +0.14, −0.04, +0.45 | 0.06 |
| L shin | 6.94 | 3.83 | 4.7 | −0.06, −0.30, 0.00 | 0.05 |
| R shin | 7.94 | 4.62 | 5.1 | +0.52, +0.31, −0.51 | 0.10 |
| L upper arm | 3.27 | 9.35 | 5.0 | −0.54, −0.37, +0.15 | 0.32 |
| R upper arm | 3.24 | 6.22 | 4.8 | +0.30, −1.85, −0.01 | 1.79 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the waist center most among the seven torso and leg sensors (4.32 cm). Comparing bend and walking updates moves the thigh centers 0.41 / 0.48 cm. On the arms, removing the hanging-direction prior changes the local mounting by 10.0 / 6.1° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−0.6, 6.8, −2.7) and (0.2, 3.4, −0.4) cm. The stationary-pivot signal alone gives (−2.5, 7.5, 1.7) and (0.7, 1.7, 3.0) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.23 / 0.75 cm and the mounts by 0.05 / 0.09°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +3.14 / +1.31 cm left / right, against −3.28 / −2.30 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.054 / 0.056 | 0.068 / 0.076 | 0.085 / 0.085 | 0.040 / 0.040 | 4.46 / 4.75 |
| Ski 1 | 0.124 / 0.121 | 0.183 / 0.186 | 0.301 / 0.320 | 0.109 / 0.099 | 2.59 / 3.22 |
| Ski 2 | 0.133 / 0.129 | 0.180 / 0.183 | 0.214 / 0.218 | 0.099 / 0.086 | 2.11 / 3.55 |
| Travel | 0.319 / 0.327 | 0.948 / 0.973 | 1.083 / 1.318 | 0.196 / 0.157 | 2.95 / 4.02 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.173 / 0.174 | 0.203 / 0.211 | 0.194 / 0.193 | 0.070 / 0.063 | 0.173 / 0.166 |
| Travel | 0.923 / 0.928 | 0.589 / 0.814 | 0.491 / 0.492 | 0.175 / 0.122 | 0.368 / 0.302 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.105 / 0.075 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 3.22 / 2.84 cm. Across 18 likely walking supports, pivot scatter is 1.09 / 1.04 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.191 / 0.196 | 0.081 / 0.071 | 1.46 / 0.98 | 2.75 / 2.39 |
| Travel | 0.797 / 0.901 | 0.298 / 0.344 | 0.66 / 0.75 | 1.84 / 1.89 |
| After travel | 0.454 / 0.505 | 0.157 / 0.164 | 0.36 / 0.40 | 0.76 / 0.72 |

The full-history microscope fit has 0.212 m/s² residual over the seven body sensors for the whole recording, with 0.80° RMS pose adjustment. The paired arm model leaves 2.85 / 3.91 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 055348

**19 December 2026** · 41.40 s · working copy, wearer inferred · recording build `v21.1.6-shark-alpha-v2-dirty` · input SHA-256 prefix `fbf13f74296e`

The capture starts with the reset counter at one. No further reset occurs. The microscope moves both thighs right and reverses the order of their headings. Stale data between bends reduce the evidence for uninterrupted contact.

**Windows in seconds.** Stand 1.50–3.70. Ski 3.90–9.70, 11.30–16.70. Travel 19.20–34.00. Optical shift −10 ms.

**Standing frame.** Native row 369 at 2.263718 s. The headset points −0.73° in the optical room. Auto-Mount uses −0.89° for the quiet headset and fits body forward at −1.83° (−0.94° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 0.7, 11.2, −4.2 | 2.4, 11.9, −15.4 | −179.3, 18.5, −2.9 | 178.2, 18.9, −2.8 |
| Waist · hip midpoint¹ | −0.5, 18.7, −5.2 | 1.0, 20.1, −13.5 | −178.1, −7.1, −2.1 | −179.9, −6.0, −1.9 |
| Chest · neck base | −1.6, −22.2, 15.1 | −0.4, −21.5, 11.3 | 0.5, 11.8, 0.2 | 0.5, 10.3, 0.6 |
| L thigh · knee | 1.6, 11.8, 3.1 | 1.0, 5.8, 5.4 | 0.2, −17.9, −11.4 | −2.8, −17.2, −11.7 |
| R thigh · knee | −3.7, 9.6, 6.1 | −2.4, 6.7, 5.6 | −1.1, −12.6, 11.1 | 0.1, −14.4, 10.6 |
| L shin · pivot | 0.7, 6.9, −6.0 | −2.6, 5.1, 0.0∗ | −72.1, −14.4, −2.6 | −75.8, −12.9, −4.2 |
| R shin · pivot | −4.1, 6.8, −5.7 | 1.5, 2.5, 1.0 | 77.7, −16.6, 1.9 | 81.7, −14.3, 4.4 |
| L upper arm · shoulder | −4.5, −13.9, −4.9 | −4.3, −15.7, −5.4 | −122.5, −0.2, −5.5 | −126.9, 2.9, −7.2 |
| R upper arm · shoulder | 5.3, −13.0, −2.2 | 6.2, −14.0, −5.0 | 116.9, 1.6, 3.9 | 119.5, 8.1, 3.6 |

**Other AM estimates from the same joints.** Using both hip sockets gives (0.6, 11.2, −15.4) cm, a 1.99 cm gap to M. The shoulders give a chest center of (−1.1, −18.1, 15.2) cm, a 5.17 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | +165.6 | +179.0 / −179.5 | −0.74 / +3.31 | +1.50 | +2.55 | +4.05 |
| Waist | −63.4 | −179.3 / −178.4 | −0.45 / +2.25 | +0.90 | +1.80 | +2.70 |
| Chest | −2.8 | −1.5 / −0.3 | −1.14 / +0.03 | +1.12 | +0.06 | +1.18 |
| L thigh | +141.7 | −2.6 / −1.0 | −2.57 / +2.11 | +1.58 | +3.10 | +4.68 |
| R thigh | −157.9 | −2.1 / −0.4 | −0.11 / +0.56 | +1.72 | −1.05 | +0.67 |
| L shin | −162.1 | −73.1 / −72.2 | −0.16 / +4.94 | +0.97 | +4.14 | +5.11 |
| R shin | +32.1 | +74.4 / +78.4 | −2.77 / −3.55 | +3.95 | −4.73 | −0.78 |
| L upper arm | +174.2 | −89.1 / −85.8 | +34.27 / +41.82 | +3.26 | +4.30 | +7.56 |
| R upper arm | −132.1 | +97.4 / +91.7 | −18.68 / −27.02 | −5.65 | −2.69 | −8.34 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of −1.97°. The neck anchor alone favors −2.50° and the two hands alone −1.45°. Applying the proposed turns changes the unforced bend pivot error from 4.11 to 4.68 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 11.34 | 2.58 | 5.3 | +0.05, +0.14, −0.42 | 0.03 |
| Waist | 8.57 | 2.11 | 5.3 | +0.14, +1.17, −0.39 | 0.02 |
| Chest | 4.02 | 1.48 | 4.3 | +0.03, −0.03, +0.27 | 0.03 |
| L thigh | 6.42 | 3.18 | 4.1 | −0.31, +0.06, +0.31 | 0.03 |
| R thigh | 3.14 | 2.18 | 4.3 | +0.15, −0.03, +0.48 | 0.02 |
| L shin | 7.03 | 4.65 | 4.7 | 0.00, −0.22, 0.00 | 0.07 |
| R shin | 9.75 | 5.74 | 4.7 | +0.25, +0.83, −0.97 | 0.14 |
| L upper arm | 1.84 | 5.50 | 4.7 | −0.30, +0.49, −0.06 | 0.34 |
| R upper arm | 3.07 | 6.95 | 4.7 | +0.49, −0.52, +0.31 | 0.35 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the waist center most among the seven torso and leg sensors (5.16 cm). Comparing bend and walking updates moves the thigh centers 0.70 / 0.72 cm. On the arms, removing the hanging-direction prior changes the local mounting by 6.2 / 3.5° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−1.5, 5.3, −2.3) and (0.7, 2.5, 0.7) cm. The stationary-pivot signal alone gives (−3.4, 5.3, 3.3) and (1.2, 1.4, 3.5) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.26 / 0.45 cm and the mounts by 0.02 / 0.22°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +4.27 / +1.73 cm left / right, against −2.34 / −5.14 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.043 / 0.045 | 0.073 / 0.082 | 0.099 / 0.098 | 0.025 / 0.027 | 5.15 / 5.67 |
| Ski 1 | 0.181 / 0.178 | 0.189 / 0.184 | 0.332 / 0.364 | 0.103 / 0.093 | 3.87 / 4.67 |
| Ski 2 | 0.171 / 0.165 | 0.225 / 0.235 | 0.372 / 0.403 | 0.111 / 0.094 | 3.31 / 4.81 |
| Travel | 0.347 / 0.370 | 1.152 / 1.216 | 1.375 / 1.696 | 0.191 / 0.160 | 3.77 / 4.72 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.193 / 0.207 | 0.296 / 0.319 | 0.278 / 0.278 | 0.072 / 0.065 | 0.184 / 0.182 |
| Travel | 1.139 / 1.149 | 0.695 / 0.980 | 0.557 / 0.559 | 0.177 / 0.145 | 0.503 / 0.378 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.152 / 0.092 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 4.38 / 3.87 cm. Across 17 likely walking supports, pivot scatter is 1.16 / 1.08 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.250 / 0.263 | 0.100 / 0.085 | 1.35 / 1.06 | 2.77 / 2.50 |
| Travel | 0.985 / 1.141 | 0.334 / 0.389 | 0.80 / 0.89 | 1.82 / 1.90 |
| After travel | 0.405 / 0.443 | 0.144 / 0.152 | 0.32 / 0.34 | 0.52 / 0.57 |

The full-history microscope fit has 0.266 m/s² residual over the seven body sensors for the whole recording, with 0.87° RMS pose adjustment. The paired arm model leaves 3.78 / 4.26 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 064238

**19 December 2026** · 37.82 s · working copy, wearer inferred · recording build `v21.1.6-shark-alpha-v2-dirty` · input SHA-256 prefix `884fe99be488`

The two fits nearly coincide in thigh heading despite markedly different torso depths. The left arm differs substantially in yaw. With one bend, use travel to challenge any shoulder or ankle interpretation.

**Windows in seconds.** Stand 2.00–4.50. Ski 4.60–11.20. Travel 12.40–29.40. Optical shift −40 ms.

**Standing frame.** Native row 469 at 2.894659 s. The headset points +8.35° in the optical room. Auto-Mount uses +8.34° for the quiet headset and fits body forward at +6.30° (−2.04° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 1.0, 12.4, −4.5 | −1.0, 15.5, −17.0 | −176.6, 19.5, −2.6 | 179.8, 19.2, −2.4 |
| Waist · hip midpoint¹ | −1.1, 13.8, −5.0 | −2.0, 23.7, −14.5 | −177.1, −10.2, −1.6 | 179.5, −9.0, −0.9 |
| Chest · neck base | −1.3, −23.7, 14.2 | −2.2, −18.5, 9.5 | 1.0, 14.6, −2.6 | −0.2, 12.6, −2.0 |
| L thigh · knee | 7.9, 8.1, 2.0 | 0.7, 5.2, 5.6 | 1.0, −20.4, −12.6 | −0.6, −17.9, −10.2 |
| R thigh · knee | −0.4, 11.6, 4.5 | −1.7, 5.4, 4.4 | −1.2, −15.2, 9.3 | −2.4, −15.9, 9.9 |
| L shin · pivot | 1.2, 7.6, −7.1 | −1.7, 5.9, 0.0∗ | −72.4, −15.8, −0.8 | −80.3, −12.5, −2.4 |
| R shin · pivot | −2.7, 8.1, −6.4 | 1.8, 1.5, 1.1 | 78.4, −17.2, 0.7 | 80.7, −15.0, 3.8 |
| L upper arm · shoulder | −2.1, −17.5, −5.9 | −6.2, −17.4, −4.2 | −136.6, −0.7, −2.5 | −119.1, 2.2, −7.5 |
| R upper arm · shoulder | 3.9, −16.8, −2.9 | 7.4, −15.9, −3.2 | 127.1, 0.0, 1.6 | 112.1, 8.6, 2.2 |

**Other AM estimates from the same joints.** Using both hip sockets gives (0.0, 12.4, −15.6) cm, a 3.63 cm gap to M. The shoulders give a chest center of (−0.5, −16.6, 11.7) cm, a 3.31 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | +136.7 | −170.8 / −173.5 | −2.46 / −1.50 | −2.67 | +3.63 | +0.96 |
| Waist | +167.0 | −170.6 / −171.6 | −1.77 / +0.48 | −1.03 | +3.28 | +2.25 |
| Chest | +68.0 | +7.1 / +9.4 | −2.13 / +1.50 | +2.29 | +1.33 | +3.63 |
| L thigh | +154.5 | +6.9 / +5.7 | −3.07 / −3.34 | −1.24 | +0.97 | −0.27 |
| R thigh | −131.1 | +6.8 / +5.6 | −0.08 / −0.35 | −1.25 | +0.98 | −0.27 |
| L shin | −134.5 | −64.2 / −68.3 | 0.00 / +4.39 | −4.06 | +8.45 | +4.39 |
| R shin | +15.2 | +84.0 / +83.8 | −2.94 / −6.38 | −0.23 | −3.21 | −3.44 |
| L upper arm | +178.7 | −81.6 / −81.8 | +46.84 / +28.96 | −0.19 | −17.69 | −17.88 |
| R upper arm | −123.3 | +103.3 / +96.3 | −31.88 / −24.12 | −7.06 | +14.81 | +7.76 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of −1.17°. The neck anchor alone favors −0.27° and the two hands alone −2.06°. Applying the proposed turns changes the unforced bend pivot error from 3.57 to 3.28 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 13.00 | 3.64 | 5.3 | −0.01, +0.23, −0.41 | 0.05 |
| Waist | 13.76 | 3.51 | 5.3 | −0.21, +1.07, −0.50 | 0.05 |
| Chest | 7.06 | 2.48 | 4.3 | +0.02, +0.10, +0.28 | 0.03 |
| L thigh | 8.59 | 3.49 | 4.3 | −0.13, −0.04, +0.32 | 0.02 |
| R thigh | 6.41 | 1.38 | 4.3 | +0.08, −0.19, +0.27 | 0.03 |
| L shin | 7.89 | 9.12 | 4.6 | −0.08, −0.18, 0.00 | 0.07 |
| R shin | 10.93 | 4.87 | 4.7 | +0.79, +0.68, −1.09 | 0.12 |
| L upper arm | 4.46 | 18.53 | 6.1 | −0.12, 0.00, +0.16 | 0.73 |
| R upper arm | 3.71 | 17.39 | 6.7 | +0.11, +0.04, +0.19 | 0.46 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the waist center most among the seven torso and leg sensors (7.46 cm). Comparing bend and walking updates moves the thigh centers 0.76 / 0.52 cm. On the arms, removing the hanging-direction prior changes the local mounting by 1.5 / 6.0° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (1.1, 6.2, −4.0) and (0.8, 1.5, 0.7) cm. The stationary-pivot signal alone gives (−1.1, 6.9, 2.3) and (0.8, −0.4, 3.8) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.24 / 1.88 cm and the mounts by 0.75 / 1.12°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +1.92 / +1.31 cm left / right, against −3.24 / −3.89 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.048 / 0.049 | 0.070 / 0.083 | 0.094 / 0.087 | 0.033 / 0.034 | 7.70 / 7.66 |
| Ski 1 | 0.118 / 0.123 | 0.160 / 0.166 | 0.268 / 0.310 | 0.085 / 0.084 | 3.28 / 4.29 |
| Travel | 0.352 / 0.380 | 1.495 / 1.558 | 1.665 / 2.213 | 0.239 / 0.211 | 4.00 / 4.85 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.154 / 0.158 | 0.232 / 0.268 | 0.220 / 0.219 | 0.058 / 0.065 | 0.146 / 0.144 |
| Travel | 1.443 / 1.462 | 0.880 / 1.163 | 0.532 / 0.536 | 0.230 / 0.187 | 0.604 / 0.584 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.142 / 0.088 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 3.42 / 3.21 cm. Across 22 likely walking supports, pivot scatter is 1.20 / 1.13 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.184 / 0.204 | 0.077 / 0.073 | 1.36 / 1.03 | 2.66 / 2.00 |
| Travel | 1.218 / 1.468 | 0.391 / 0.460 | 0.98 / 1.08 | 1.63 / 1.79 |
| After travel | 0.363 / 0.408 | 0.136 / 0.138 | 0.29 / 0.31 | 0.91 / 0.90 |

The full-history microscope fit has 0.315 m/s² residual over the seven body sensors for the whole recording, with 0.91° RMS pose adjustment. The paired arm model leaves 4.08 / 5.42 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 064538

**19 December 2026** · 29.84 s · library · recording build `v21.1.6-shark-alpha-v2-dirty` · input SHA-256 prefix `1da27902e01a`

The headset is about 20° left of room zero. Auto-Mount stays close to that gaze. A left-controller discontinuity around 17 s breaks its evidence. Other sensors can still contribute across this interval.

**Windows in seconds.** Stand 1.70–4.10. Ski 4.30–9.80. Travel 10.60–17.20, 18.70–26.30. Optical shift 0 ms.

**Standing frame.** Native row 506 at 3.097756 s. The headset points −19.51° in the optical room. Auto-Mount uses −19.61° for the quiet headset and fits body forward at −20.00° (−0.39° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 0.6, 11.8, −4.6 | 1.1, 11.4, −15.7 | −178.9, 19.0, −1.7 | 178.6, 19.5, −2.4 |
| Waist · hip midpoint¹ | −0.6, 15.5, −3.9 | 0.3, 20.8, −13.0 | −177.9, −8.7, −1.5 | −179.7, −7.4, −1.4 |
| Chest · neck base | −1.6, −23.1, 15.4 | −1.8, −19.5, 11.1 | 1.2, 15.7, −0.7 | 2.4, 13.4, 0.2 |
| L thigh · knee | 0.0, 10.4, 4.2 | 0.4, 7.0, 5.8 | −2.0, −18.4, −3.5 | −5.4, −17.1, −4.7 |
| R thigh · knee | −4.4, 9.8, 5.7 | −2.1, 8.5, 6.3 | 6.1, −14.9, 5.6 | 7.0, −17.2, 4.5 |
| L shin · pivot | 3.0, 7.3, −5.8 | −1.9, 5.0, 0.0∗ | −74.9, −16.0, −3.2 | −79.4, −14.0, −5.2 |
| R shin · pivot | −1.5, 6.5, −5.3 | 2.0, 2.7, 2.8 | 76.3, −16.8, 2.9 | 81.3, −14.4, 5.8 |
| L upper arm · shoulder | −2.4, −17.2, −4.5 | −4.6, −15.7, −5.7 | −133.2, −0.8, −6.4 | −126.7, 3.5, −9.6 |
| R upper arm · shoulder | 5.4, −15.4, −2.5 | 7.3, −14.2, −5.4 | 125.0, 2.8, 2.5 | 115.0, 9.8, 4.2 |

**Other AM estimates from the same joints.** Using both hip sockets gives (−0.6, 11.8, −16.1) cm, a 1.78 cm gap to M. The shoulders give a chest center of (−0.8, −18.3, 14.4) cm, a 3.63 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | +109.4 | +160.4 / +160.2 | −0.92 / +1.19 | −0.18 | +2.29 | +2.11 |
| Waist | +132.1 | +162.4 / +161.5 | −0.20 / +0.65 | −0.97 | +1.82 | +0.86 |
| Chest | +42.0 | −18.9 / −18.9 | −0.39 / −1.45 | −0.06 | −1.00 | −1.07 |
| L thigh | +129.8 | −22.0 / −22.5 | −1.05 / +2.12 | −0.56 | +3.73 | +3.17 |
| R thigh | −155.1 | −13.5 / −14.3 | +0.22 / −1.04 | −0.80 | −0.47 | −1.26 |
| L shin | −156.4 | −94.3 / −94.2 | +0.20 / +5.44 | +0.11 | +5.12 | +5.23 |
| R shin | −13.8 | +56.5 / +58.3 | −0.49 / −4.55 | +1.76 | −5.82 | −4.06 |
| L upper arm | +150.7 | −108.1 / −110.7 | +44.70 / +35.54 | −2.63 | −6.52 | −9.16 |
| R upper arm | −145.0 | +64.1 / +62.7 | −41.32 / −32.70 | −1.42 | +10.04 | +8.62 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of −0.20°. The neck anchor alone favors −0.45° and the two hands alone +0.05°. Applying the proposed turns changes the unforced bend pivot error from 3.86 to 4.07 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 11.10 | 2.46 | 5.0 | +0.07, +0.09, −0.25 | 0.06 |
| Waist | 10.56 | 2.26 | 5.3 | +0.02, +1.19, −0.48 | 0.06 |
| Chest | 5.56 | 2.65 | 4.2 | +0.10, +0.11, +0.52 | 0.03 |
| L thigh | 3.74 | 4.06 | 4.0 | −0.50, −0.18, +0.41 | 0.10 |
| R thigh | 2.63 | 2.64 | 3.9 | +0.18, −0.12, +0.42 | 0.06 |
| L shin | 7.96 | 5.75 | 4.5 | −0.27, −0.03, 0.00 | 0.14 |
| R shin | 9.57 | 6.80 | 4.3 | −0.10, +0.59, −2.78 | 0.20 |
| L upper arm | 2.90 | 8.46 | 4.0 | +0.01, +0.63, +0.08 | 0.19 |
| R upper arm | 3.75 | 12.45 | 4.6 | +0.11, +0.51, +0.10 | 0.58 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the hip center most among the seven torso and leg sensors (4.78 cm). Comparing bend and walking updates moves the thigh centers 1.14 / 0.64 cm. On the arms, removing the hanging-direction prior changes the local mounting by 8.2 / 4.1° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−1.5, 4.9, −0.3) and (1.7, 2.6, 3.1) cm. The stationary-pivot signal alone gives (−1.9, 4.1, 0.8) and (2.6, 2.2, 5.1) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.21 / 2.96 cm and the mounts by 0.88 / 1.40°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +2.18 / +3.38 cm left / right, against −4.29 / −2.66 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.038 / 0.039 | 0.065 / 0.072 | 0.107 / 0.118 | 0.030 / 0.030 | 11.89 / 12.00 |
| Ski 1 | 0.178 / 0.170 | 0.226 / 0.233 | 0.374 / 0.427 | 0.119 / 0.101 | 6.59 / 6.54 |
| Travel | 0.386 / 0.400 | 1.001 / 1.013 | 1.178 / 1.503 | 0.185 / 0.169 | 6.95 / 7.17 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.217 / 0.222 | 0.297 / 0.352 | 0.291 / 0.291 | 0.065 / 0.058 | 0.269 / 0.259 |
| Travel | 0.961 / 0.920 | 0.691 / 1.053 | 0.595 / 0.599 | 0.134 / 0.119 | 0.636 / 0.591 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.207 / 0.091 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 4.39 / 3.59 cm. Across 16 likely walking supports, pivot scatter is 1.18 / 1.10 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.261 / 0.283 | 0.109 / 0.088 | 1.68 / 1.05 | 3.86 / 3.35 |
| Travel | 0.864 / 1.004 | 0.343 / 0.411 | 0.72 / 0.81 | 2.19 / 2.25 |
| After travel | 0.429 / 0.511 | 0.131 / 0.144 | 0.35 / 0.42 | 0.62 / 0.62 |

The full-history microscope fit has 0.308 m/s² residual over the seven body sensors for the whole recording, with 0.82° RMS pose adjustment. The paired arm model leaves 6.18 / 5.27 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 074143

**19 December 2026** · 40.40 s · library · recording build `v21.1.6-shark-alpha-v2-dirty` · input SHA-256 prefix `123a27a72d52`

Both hip estimates are within a degree of headset forward. The clean right-hand reversal around 25.35 s and later high leg lifts test very different parts of the model. The two lifts are free of the ski constraint.

**Windows in seconds.** Stand 3.40–6.45. Ski 6.45–12.50. Travel 14.10–21.70, 26.00–34.20. Optical shift −50 ms.

**Standing frame.** Native row 362 at 2.257814 s. The headset points −1.98° in the optical room. Auto-Mount uses −1.53° for the quiet headset and fits body forward at −0.93° (+0.60° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 0.3, 14.1, −4.2 | 2.5, 12.8, −13.7 | −178.8, 20.1, −3.4 | 179.2, 18.9, −3.2 |
| Waist · hip midpoint¹ | −0.6, 17.2, −4.8 | 2.0, 21.0, −11.9 | −178.3, −8.6, −1.9 | −179.8, −7.3, −2.0 |
| Chest · neck base | −2.3, −23.5, 15.3 | −1.5, −21.0, 10.7 | 0.5, 6.9, −2.0 | 0.9, 5.2, −0.9 |
| L thigh · knee | 1.0, 10.7, 2.7 | 1.5, 5.3, 6.4 | 1.6, −19.3, −12.3 | −0.6, −15.3, −12.8 |
| R thigh · knee | −3.1, 8.7, 4.4 | −2.7, 6.7, 6.3 | 4.3, −16.3, 11.1 | 6.9, −15.7, 10.5 |
| L shin · pivot | 1.3, 7.8, −6.9 | −2.4, 4.8, 0.0∗ | −74.5, −15.0, −0.8 | −76.8, −13.4, −2.7 |
| R shin · pivot | −0.9, 6.7, −6.7 | 1.4, 6.3, 0.0∗ | 75.6, −16.5, 0.3 | 78.0, −14.9, 3.3 |
| L upper arm · shoulder | −0.7, −14.5, −5.6 | −2.0, −17.4, −6.2 | −160.7, −3.9, −6.3 | −160.0, −3.8, −10.3 |
| R upper arm · shoulder | 5.6, −13.0, −2.9 | 6.1, −14.7, −5.6 | 119.6, 1.2, 3.1 | 124.6, 8.0, 5.0 |

**Other AM estimates from the same joints.** Using both hip sockets gives (1.4, 14.1, −14.4) cm, a 1.88 cm gap to M. The shoulders give a chest center of (−1.1, −17.4, 14.7) cm, a 5.39 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | +119.1 | +179.2 / +177.8 | −0.12 / +0.60 | −1.42 | +2.14 | +0.72 |
| Waist | +39.4 | −180.0 / −180.0 | +0.28 / +1.83 | +0.02 | +1.54 | +1.56 |
| Chest | +107.8 | −0.5 / −0.4 | +0.91 / +0.78 | +0.14 | −0.27 | −0.13 |
| L thigh | −179.6 | +1.6 / +0.1 | +1.46 / +2.42 | −1.52 | +2.48 | +0.95 |
| R thigh | −102.5 | +5.6 / +6.7 | +3.44 / +1.99 | +1.02 | −2.48 | −1.45 |
| L shin | −108.4 | −74.5 / −76.6 | +2.09 / +2.78 | −2.06 | +2.74 | +0.68 |
| R shin | −14.0 | +74.0 / +75.9 | +0.27 / −1.06 | +1.96 | −3.29 | −1.33 |
| L upper arm | +165.0 | −130.7 / −126.8 | +31.82 / +35.18 | +3.89 | −0.53 | +3.36 |
| R upper arm | −140.9 | +91.3 / +84.4 | −26.34 / −38.17 | −6.93 | −4.90 | −11.83 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of +1.92°. The neck anchor alone favors +0.40° and the two hands alone +3.51°. Applying the proposed turns changes the unforced bend pivot error from 3.09 to 3.27 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 9.83 | 2.46 | 5.1 | +0.03, +0.08, −0.27 | 0.03 |
| Waist | 8.42 | 2.05 | 5.1 | +0.08, +1.41, −0.27 | 0.07 |
| Chest | 5.27 | 2.05 | 4.1 | +0.03, +0.05, −0.15 | 0.02 |
| L thigh | 6.53 | 4.68 | 3.8 | −0.22, −0.16, +0.77 | 0.06 |
| R thigh | 2.76 | 2.60 | 3.6 | +0.17, +0.11, +0.49 | 0.04 |
| L shin | 8.44 | 3.68 | 4.4 | +0.02, −0.02, 0.00 | 0.06 |
| R shin | 7.07 | 4.65 | 4.2 | +0.47, −0.07, 0.00 | 0.12 |
| L upper arm | 3.20 | 4.06 | 4.5 | −0.06, −0.23, −0.17 | 0.49 |
| R upper arm | 3.27 | 8.58 | 4.3 | +0.65, −1.69, +0.16 | 2.52 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the hip center most among the seven torso and leg sensors (3.92 cm). Comparing bend and walking updates moves the thigh centers 1.48 / 0.94 cm. On the arms, removing the hanging-direction prior changes the local mounting by 9.6 / 6.6° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−1.1, 5.0, −3.7) and (0.6, 6.4, −0.9) cm. The stationary-pivot signal alone gives (−3.5, 4.7, 1.0) and (0.8, 6.0, 1.1) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.15 / 0.47 cm and the mounts by 0.83 / 0.60°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +3.83 / +1.13 cm left / right, against −3.07 / −2.54 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.054 / 0.052 | 0.058 / 0.059 | 0.061 / 0.061 | 0.036 / 0.036 | 7.10 / 7.59 |
| Ski 1 | 0.158 / 0.150 | 0.248 / 0.262 | 0.304 / 0.280 | 0.124 / 0.125 | 5.70 / 6.27 |
| Travel | 0.336 / 0.334 | 1.063 / 1.127 | 1.272 / 1.483 | 0.217 / 0.166 | 4.59 / 4.90 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.247 / 0.263 | 0.184 / 0.154 | 0.163 / 0.162 | 0.084 / 0.095 | 0.407 / 0.393 |
| Travel | 1.069 / 1.085 | 0.752 / 0.925 | 0.545 / 0.547 | 0.196 / 0.164 | 0.541 / 0.449 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.113 / 0.071 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 2.94 / 2.99 cm. Across 18 likely walking supports, pivot scatter is 1.33 / 1.16 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.234 / 0.227 | 0.101 / 0.076 | 1.40 / 0.93 | 3.54 / 3.17 |
| Travel | 0.913 / 1.019 | 0.333 / 0.390 | 0.78 / 0.85 | 1.32 / 1.39 |
| After travel | 0.723 / 0.697 | 0.361 / 0.266 | 0.57 / 0.56 | 1.21 / 1.22 |

The full-history microscope fit has 0.276 m/s² residual over the seven body sensors for the whole recording, with 0.74° RMS pose adjustment. The paired arm model leaves 4.95 / 4.81 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 043807

**20 December 2026** · 29.84 s · library · recording build `v21.1.7-shark-alpha-v2-dirty` · input SHA-256 prefix `247d832a503c`

Both thighs and the hip move left under the microscope. The right shin moves much farther, while chest heading changes very little. Only one ski bend is available to check the pivot.

**Windows in seconds.** Stand 3.80–6.30. Ski 6.40–12.20. Travel 14.50–26.50. Optical shift −40 ms.

**Standing frame.** Native row 843 at 5.175870 s. The headset points +1.47° in the optical room. Auto-Mount uses +1.05° for the quiet headset and fits body forward at +3.91° (+2.86° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 1.8, 10.6, −4.6 | 1.9, 9.9, −14.4 | −179.3, 19.5, −2.7 | 178.1, 19.7, −2.7 |
| Waist · hip midpoint¹ | −1.1, 15.2, −4.8 | −0.2, 19.2, −11.6 | −177.8, −7.0, −1.3 | 179.1, −6.1, −0.6 |
| Chest · neck base | −0.5, −26.4, 14.1 | −1.1, −21.5, 10.5 | 0.3, 14.9, 0.1 | −0.5, 13.9, −1.0 |
| L thigh · knee | 0.8, 10.8, 3.4 | −0.5, 11.4, 7.4 | −6.0, −16.2, −4.6 | −7.2, −12.5, −6.3 |
| R thigh · knee | −1.6, 11.4, 5.2 | −1.3, 10.2, 6.3 | 2.2, −12.7, 3.7 | 4.3, −13.4, 1.8 |
| L shin · pivot | 2.7, 6.3, −7.0 | −1.9, 4.3, 0.0∗ | −77.0, −14.6, −1.5 | −83.1, −13.6, −2.9 |
| R shin · pivot | −3.9, 7.5, −5.6 | 2.1, 3.2, 1.0 | 79.1, −15.9, −0.5 | 84.2, −14.9, 1.7 |
| L upper arm · shoulder | −3.7, −15.2, −4.2 | −4.3, −17.1, −6.0 | −126.1, −0.8, −9.7 | −136.8, 2.9, −9.5 |
| R upper arm · shoulder | 4.1, −13.1, −1.4 | 4.9, −15.0, −4.9 | 123.6, 0.6, 8.1 | 134.0, 7.9, 5.6 |

**Other AM estimates from the same joints.** Using both hip sockets gives (1.7, 10.6, −15.4) cm, a 1.30 cm gap to M. The shoulders give a chest center of (−0.1, −21.0, 14.8) cm, a 4.47 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | −36.4 | −176.0 / +177.1 | +2.02 / −2.25 | −6.89 | +2.62 | −4.27 |
| Waist | +113.6 | −174.2 / −178.9 | +2.15 / +0.41 | −4.72 | +2.98 | −1.74 |
| Chest | −23.0 | +3.6 / +2.9 | +1.89 / +1.80 | −0.68 | +0.59 | −0.09 |
| L thigh | −31.9 | −1.9 / −7.1 | +2.22 / −1.29 | −5.21 | +1.70 | −3.51 |
| R thigh | −178.9 | +9.7 / +4.8 | +6.23 / −0.26 | −4.90 | −1.60 | −6.50 |
| L shin | −117.6 | −73.4 / −80.7 | +2.25 / +1.36 | −7.35 | +6.46 | −0.90 |
| R shin | +100.1 | +84.2 / +77.2 | +3.41 / −9.31 | −7.00 | −5.72 | −12.72 |
| L upper arm | +87.8 | −98.9 / −95.4 | +25.66 / +39.97 | +3.55 | +10.76 | +14.31 |
| R upper arm | +117.4 | +112.8 / +102.1 | −11.89 / −33.32 | −10.67 | −10.76 | −21.43 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of −0.65°. The neck anchor alone favors −0.29° and the two hands alone −1.02°. Applying the proposed turns changes the unforced bend pivot error from 3.03 to 3.92 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 9.80 | 2.63 | 5.3 | −0.03, +0.07, −0.18 | 0.03 |
| Waist | 7.99 | 3.20 | 5.6 | +0.13, +1.05, −0.27 | 0.06 |
| Chest | 6.10 | 1.58 | 4.4 | +0.10, −0.15, +0.01 | 0.00 |
| L thigh | 4.28 | 4.31 | 4.4 | −0.28, +0.01, +0.48 | 0.04 |
| R thigh | 1.62 | 2.58 | 4.4 | +0.13, −0.20, +0.31 | 0.09 |
| L shin | 8.59 | 6.65 | 5.0 | +0.38, −0.20, 0.00 | 0.05 |
| R shin | 9.89 | 6.16 | 5.1 | −0.07, +0.23, −0.98 | 0.15 |
| L upper arm | 2.68 | 11.33 | 4.5 | −0.55, +0.85, −0.42 | 0.26 |
| R upper arm | 4.15 | 13.02 | 6.0 | −0.03, −1.24, −0.64 | 1.05 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the waist center most among the seven torso and leg sensors (3.32 cm). Comparing bend and walking updates moves the thigh centers 1.21 / 0.68 cm. On the arms, removing the hanging-direction prior changes the local mounting by 8.9 / 1.6° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−0.3, 4.7, −3.4) and (1.7, 3.2, 0.8) cm. The stationary-pivot signal alone gives (−3.8, 5.4, 2.3) and (2.1, 3.5, 4.4) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.69 / 1.06 cm and the mounts by 0.80 / 0.92°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +4.17 / +2.60 cm left / right, against −4.10 / −4.85 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.047 / 0.049 | 0.052 / 0.053 | 0.086 / 0.103 | 0.040 / 0.042 | 5.19 / 5.89 |
| Ski 1 | 0.156 / 0.146 | 0.205 / 0.212 | 0.338 / 0.361 | 0.103 / 0.105 | 5.87 / 5.42 |
| Travel | 0.408 / 0.394 | 0.902 / 0.897 | 1.097 / 1.561 | 0.236 / 0.191 | 3.81 / 3.65 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.209 / 0.214 | 0.244 / 0.274 | 0.241 / 0.242 | 0.099 / 0.097 | 0.373 / 0.354 |
| Travel | 0.909 / 0.860 | 0.854 / 1.350 | 0.713 / 0.702 | 0.187 / 0.149 | 0.795 / 0.545 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.149 / 0.080 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 2.72 / 2.91 cm. Across 15 likely walking supports, pivot scatter is 0.82 / 0.91 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.235 / 0.244 | 0.095 / 0.076 | 1.56 / 0.82 | 2.18 / 2.21 |
| Travel | 0.805 / 0.996 | 0.456 / 0.522 | 0.73 / 0.87 | 1.64 / 1.71 |
| After travel | 0.366 / 0.401 | 0.146 / 0.156 | 0.25 / 0.28 | 0.77 / 0.73 |

The full-history microscope fit has 0.345 m/s² residual over the seven body sensors for the whole recording, with 0.74° RMS pose adjustment. The paired arm model leaves 3.99 / 4.25 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 043928

**20 December 2026** · 39.61 s · library · recording build `v21.1.7-shark-alpha-v2-dirty` · input SHA-256 prefix `b8a7c60fb846`

Hip, waist and chest agree closely in heading. Auto-Mount leaves the right thigh farther right than the left. The microscope gives almost equal thigh headings. There are stale samples between bends.

**Windows in seconds.** Stand 2.00–5.00. Ski 5.15–10.15, 10.70–15.80. Travel 16.00–21.80, 23.00–36.00. Optical shift −40 ms.

**Standing frame.** Native row 616 at 3.806391 s. The headset points −13.62° in the optical room. Auto-Mount uses −13.84° for the quiet headset and fits body forward at −11.12° (+2.71° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 1.2, 9.9, −4.9 | 1.3, 9.6, −13.7 | 179.6, 19.1, −2.9 | 176.4, 18.9, −2.7 |
| Waist · hip midpoint¹ | −0.3, 16.4, −4.6 | 0.0, 18.6, −11.7 | −179.2, −7.2, −1.3 | 178.5, −6.5, −0.7 |
| Chest · neck base | −1.8, −25.0, 15.8 | −2.1, −21.3, 11.1 | −1.1, 14.3, −0.6 | −0.9, 13.9, −0.5 |
| L thigh · knee | −0.5, 12.0, 4.3 | −0.1, 10.7, 6.8 | −6.2, −15.5, −4.1 | −7.9, −12.6, −5.4 |
| R thigh · knee | −1.6, 11.2, 5.6 | −2.0, 10.5, 6.9 | 3.6, −14.1, 3.3 | 4.8, −13.5, 3.3 |
| L shin · pivot | 2.9, 6.5, −8.0 | −2.4, 4.7, 0.0∗ | −78.8, −14.7, −0.3 | −83.1, −13.9, −1.9 |
| R shin · pivot | −3.9, 7.2, −6.2 | 1.7, 4.4, 0.0∗ | 79.5, −16.0, −1.3 | 81.6, −15.0, 1.0 |
| L upper arm · shoulder | −3.1, −17.0, −3.7 | −4.3, −16.8, −5.6 | −125.5, −2.2, −11.0 | −135.1, 1.5, −10.1 |
| R upper arm · shoulder | 4.7, −14.7, −1.0 | 5.8, −14.0, −4.7 | 121.6, 1.9, 8.5 | 131.3, 7.8, 5.3 |

**Other AM estimates from the same joints.** Using both hip sockets gives (0.0, 9.9, −14.3) cm, a 1.43 cm gap to M. The shoulders give a chest center of (−1.3, −20.7, 15.0) cm, a 4.00 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | −52.4 | +168.3 / +164.8 | +2.36 / +2.13 | −3.48 | +3.25 | −0.23 |
| Waist | +99.9 | +168.5 / +166.0 | +1.26 / +1.06 | −2.45 | +2.26 | −0.20 |
| Chest | −38.8 | −12.6 / −12.9 | +2.08 / +1.71 | −0.28 | −0.09 | −0.37 |
| L thigh | −47.3 | −17.5 / −20.2 | +1.82 / +1.15 | −2.69 | +2.01 | −0.67 |
| R thigh | +167.3 | −5.7 / −8.3 | +4.72 / +0.99 | −2.60 | −1.13 | −3.73 |
| L shin | −132.2 | −89.1 / −93.2 | +3.45 / +3.98 | −4.11 | +4.64 | +0.52 |
| R shin | +87.0 | +69.7 / +66.4 | +3.65 / −2.30 | −3.23 | −2.73 | −5.95 |
| L upper arm | +72.6 | −112.6 / −108.4 | +26.44 / +40.36 | +4.24 | +9.68 | +13.92 |
| R upper arm | +105.1 | +92.5 / +83.6 | −15.02 / −34.11 | −8.89 | −10.21 | −19.10 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of −0.49°. The neck anchor alone favors −1.14° and the two hands alone +0.17°. Applying the proposed turns changes the unforced bend pivot error from 3.09 to 3.15 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 8.72 | 3.26 | 4.9 | +0.08, +0.11, −0.12 | 0.01 |
| Waist | 7.50 | 2.43 | 5.0 | +0.05, +0.95, −0.17 | 0.04 |
| Chest | 5.98 | 0.43 | 4.1 | +0.13, −0.07, −0.08 | 0.01 |
| L thigh | 2.90 | 3.68 | 3.5 | −0.36, +0.08, +0.53 | 0.05 |
| R thigh | 1.52 | 1.26 | 3.4 | +0.17, −0.11, +0.45 | 0.04 |
| L shin | 9.78 | 4.92 | 4.1 | +0.49, −0.33, 0.00 | 0.05 |
| R shin | 8.80 | 3.60 | 3.9 | +0.08, −0.19, 0.00 | 0.10 |
| L upper arm | 2.32 | 10.33 | 4.1 | −0.20, +0.26, −0.15 | 0.29 |
| R upper arm | 3.86 | 12.06 | 4.1 | +0.03, −0.02, −0.47 | 0.45 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the hip center most among the seven torso and leg sensors (3.19 cm). Comparing bend and walking updates moves the thigh centers 1.13 / 1.07 cm. On the arms, removing the hanging-direction prior changes the local mounting by 8.7 / 2.9° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−1.6, 4.9, −2.9) and (0.5, 4.5, −0.8) cm. The stationary-pivot signal alone gives (−4.2, 5.6, 1.6) and (1.6, 4.0, 2.9) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.09 / 0.40 cm and the mounts by 0.12 / 0.29°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +4.48 / +2.07 cm left / right, against −4.34 / −4.88 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.055 / 0.053 | 0.047 / 0.049 | 0.051 / 0.051 | 0.041 / 0.042 | 7.21 / 8.10 |
| Ski 1 | 0.208 / 0.191 | 0.206 / 0.210 | 0.280 / 0.280 | 0.128 / 0.122 | 5.12 / 5.70 |
| Ski 2 | 0.194 / 0.178 | 0.207 / 0.216 | 0.336 / 0.333 | 0.127 / 0.120 | 5.01 / 5.66 |
| Travel | 0.371 / 0.355 | 0.858 / 0.860 | 1.089 / 1.438 | 0.228 / 0.180 | 3.11 / 3.69 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.242 / 0.247 | 0.217 / 0.204 | 0.207 / 0.207 | 0.092 / 0.096 | 0.326 / 0.323 |
| Travel | 0.847 / 0.802 | 0.784 / 1.268 | 0.678 / 0.676 | 0.182 / 0.143 | 0.635 / 0.462 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.125 / 0.074 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 2.66 / 3.02 cm. Across 24 likely walking supports, pivot scatter is 0.87 / 0.81 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.238 / 0.233 | 0.106 / 0.081 | 1.16 / 0.89 | 2.28 / 2.48 |
| Travel | 0.780 / 0.925 | 0.392 / 0.463 | 0.70 / 0.79 | 1.42 / 1.42 |
| After travel | 0.331 / 0.362 | 0.147 / 0.151 | 0.28 / 0.29 | 0.81 / 0.77 |

The full-history microscope fit has 0.347 m/s² residual over the seven body sensors for the whole recording, with 0.78° RMS pose adjustment. The paired arm model leaves 4.71 / 4.63 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 062741

**20 December 2026** · 38.42 s · portable copy, wearer inferred · recording build `v21.1.7-shark-alpha-v2-dirty` · input SHA-256 prefix `7bd3657659e2`

The two thigh headings nearly coincide under the microscope. The right and left shins instead diverge. The first swing reveals an acceleration disagreement that returns on later swings. A stale waist interval overlaps the first descent.

**Windows in seconds.** Stand 2.00–3.80. Ski 4.25–9.50, 11.00–16.35. Travel 17.10–19.50, 19.90–23.20, 23.55–34.90. Optical shift −10 ms.

**Standing frame.** Native row 447 at 2.782908 s. The headset points −1.60° in the optical room. Auto-Mount uses −1.23° for the quiet headset and fits body forward at +1.51° (+2.73° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 1.0, 10.2, −3.5 | 1.5, 10.5, −14.0 | −179.6, 19.1, −1.2 | 175.6, 19.6, −1.6 |
| Waist · hip midpoint¹ | −0.6, 16.8, −4.9 | 1.0, 19.2, −12.0 | −178.7, −6.4, −2.2 | 178.4, −5.4, −2.1 |
| Chest · neck base | −1.2, −22.5, 13.4 | −0.1, −18.8, 11.6 | 1.1, 18.1, −2.3 | −0.1, 17.2, −2.2 |
| L thigh · knee | −1.0, 13.0, 4.6 | −0.2, 10.3, 6.4 | −5.3, −13.7, −5.3 | −7.1, −11.3, −5.7 |
| R thigh · knee | −2.2, 9.9, 5.5 | −1.5, 10.8, 6.9 | 3.1, −12.4, 4.0 | 4.7, −13.1, 3.5 |
| L shin · pivot | 3.0, 7.1, −6.6 | −2.4, 4.8, 0.0∗ | −76.1, −16.3, −3.4 | −80.6, −15.4, −4.7 |
| R shin · pivot | −2.9, 6.7, −5.1 | 1.3, 3.6, 0.7 | 72.1, −16.1, 1.5 | 79.4, −15.2, 4.2 |
| L upper arm · shoulder | −2.3, −17.1, −4.3 | −5.1, −16.7, −4.9 | −135.9, −2.4, −7.5 | −128.3, 3.3, −9.2 |
| R upper arm · shoulder | 3.8, −14.9, −2.7 | 6.3, −14.0, −4.6 | 138.6, 0.8, 6.3 | 130.1, 8.5, 5.4 |

**Other AM estimates from the same joints.** Using both hip sockets gives (−0.1, 10.2, −13.5) cm, a 1.70 cm gap to M. The shoulders give a chest center of (−1.0, −18.6, 13.9) cm, a 2.53 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | −70.7 | −178.3 / −179.6 | +3.12 / +6.57 | −1.28 | +4.73 | +3.45 |
| Waist | +106.3 | −177.5 / −178.4 | +2.83 / +4.78 | −0.88 | +2.84 | +1.95 |
| Chest | −69.1 | +2.9 / +2.4 | +3.45 / +4.20 | −0.46 | +1.21 | +0.75 |
| L thigh | −47.3 | −5.0 / −5.0 | +1.47 / +3.40 | 0.00 | +1.93 | +1.92 |
| R thigh | +173.5 | +7.0 / +5.9 | +5.65 / +3.12 | −1.04 | −1.49 | −2.53 |
| L shin | −124.2 | −74.3 / −74.0 | +3.45 / +8.69 | +0.29 | +4.95 | +5.24 |
| R shin | +84.4 | +73.8 / +75.4 | +3.26 / −3.28 | +1.59 | −8.13 | −6.54 |
| L upper arm | +72.8 | −94.6 / −90.3 | +42.80 / +39.66 | +4.30 | −7.44 | −3.14 |
| R upper arm | +75.8 | +108.8 / +104.7 | −27.90 / −23.81 | −4.14 | +8.23 | +4.09 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of −0.87°. The neck anchor alone favors −1.86° and the two hands alone +0.12°. Applying the proposed turns changes the unforced bend pivot error from 2.93 to 3.22 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 10.48 | 4.76 | 5.4 | +0.10, +0.12, −0.16 | 0.04 |
| Waist | 7.62 | 3.03 | 5.5 | +0.10, +0.91, −0.21 | 0.04 |
| Chest | 4.24 | 1.47 | 4.3 | +0.05, −0.05, +0.08 | 0.05 |
| L thigh | 3.40 | 3.12 | 3.8 | −0.33, −0.05, +0.24 | 0.08 |
| R thigh | 1.83 | 1.73 | 3.9 | +0.21, −0.15, +0.44 | 0.04 |
| L shin | 8.90 | 5.16 | 4.6 | +0.04, −0.15, 0.00 | 0.08 |
| R shin | 7.83 | 8.57 | 4.5 | +0.35, +0.30, −0.75 | 0.15 |
| L upper arm | 2.83 | 9.67 | 4.8 | +0.07, −0.25, −0.11 | 0.14 |
| R upper arm | 3.21 | 11.46 | 4.8 | +0.03, −0.39, −0.05 | 0.09 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the hip center most among the seven torso and leg sensors (3.67 cm). Comparing bend and walking updates moves the thigh centers 0.96 / 1.14 cm. On the arms, removing the hanging-direction prior changes the local mounting by 5.7 / 11.4° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−1.8, 5.0, −2.4) and (0.6, 3.6, 0.5) cm. The stationary-pivot signal alone gives (−2.7, 4.9, 1.7) and (1.1, 2.9, 2.7) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.21 / 0.19 cm and the mounts by 0.28 / 0.25°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +3.00 / +1.59 cm left / right, against −4.47 / −4.26 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.034 / 0.036 | 0.040 / 0.040 | 0.044 / 0.045 | 0.030 / 0.030 | 9.73 / 8.93 |
| Ski 1 | 0.185 / 0.177 | 0.193 / 0.200 | 0.300 / 0.309 | 0.109 / 0.104 | 6.98 / 5.96 |
| Ski 2 | 0.226 / 0.212 | 0.235 / 0.237 | 0.332 / 0.340 | 0.109 / 0.105 | 5.46 / 4.89 |
| Travel | 0.364 / 0.382 | 0.822 / 0.842 | 1.012 / 1.335 | 0.234 / 0.217 | 6.66 / 6.14 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.200 / 0.193 | 0.223 / 0.230 | 0.213 / 0.212 | 0.085 / 0.096 | 0.304 / 0.276 |
| Travel | 0.782 / 0.754 | 0.681 / 1.095 | 0.577 / 0.575 | 0.176 / 0.154 | 0.755 / 0.663 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.143 / 0.080 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 2.84 / 2.73 cm. Across 22 likely walking supports, pivot scatter is 0.72 / 0.66 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.247 / 0.247 | 0.094 / 0.073 | 1.47 / 0.87 | 2.30 / 2.25 |
| Travel | 0.737 / 0.880 | 0.359 / 0.422 | 0.63 / 0.75 | 1.96 / 2.03 |
| After travel | 0.353 / 0.450 | 0.155 / 0.169 | 0.26 / 0.33 | 0.75 / 0.75 |

The full-history microscope fit has 0.297 m/s² residual over the seven body sensors for the whole recording, with 0.75° RMS pose adjustment. The paired arm model leaves 5.52 / 5.59 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

### Recording 072519

**20 December 2026** · 31.47 s · portable copy, wearer inferred · recording build `v21.1.7-shark-alpha-v2-dirty` · input SHA-256 prefix `d34aaa010938`

The single ski bend is followed by a diagonal reach. Treating that reach like a level forward fold biases the fitted body right. The later optical discontinuity is separate and excluded at 19.70–22.70 s.

**Windows in seconds.** Stand 2.00–3.80. Ski 3.90–9.25. Travel 10.50–15.00, 17.30–20.95, 21.85–23.10. Optical shift −50 → 0 at 21.36 s ms.

**Standing frame.** Native row 437 at 2.665458 s. The headset points +0.25° in the optical room. Auto-Mount uses +0.69° for the quiet headset and fits body forward at +6.26° (+5.57° relative to that quiet anchor).

**Local mounting.** AM / M means Auto-Mount / microscope. Read position in cm as right, up, forward and angles in degrees as facing, tilt, roll. An asterisk marks a **bound** on forward depth.

| Board · origin | AM position | M position | AM angles | M angles |
| --- | ---: | ---: | ---: | ---: |
| Hip · hip midpoint | 1.0, 8.3, −4.2 | −0.2, 10.7, −14.0 | −179.9, 22.3, −0.6 | 178.5, 22.2, −1.4 |
| Waist · hip midpoint¹ | −0.4, 14.6, −5.7 | −0.8, 18.9, −12.5 | 179.9, −6.2, −2.1 | 179.7, −5.1, −1.2 |
| Chest · neck base | −3.2, −19.7, 14.2 | −2.9, −18.6, 10.3 | −4.1, 18.7, −2.0 | −0.4, 17.0, −1.6 |
| L thigh · knee | 0.8, 12.4, 4.7 | 0.4, 9.4, 7.9 | −4.5, −14.4, −6.5 | −7.0, −11.4, −6.1 |
| R thigh · knee | −2.6, 11.6, 5.6 | −2.5, 9.7, 6.9 | 2.0, −12.0, 3.7 | 5.2, −13.4, 2.8 |
| L shin · pivot | 3.1, 6.6, −6.6 | −1.9, 4.0, 0.0∗ | −75.3, −16.8, −2.9 | −81.2, −14.7, −4.0 |
| R shin · pivot | −2.5, 6.4, −5.6 | 1.6, 4.9, 0.5 | 71.6, −16.1, 1.8 | 76.9, −14.7, 4.3 |
| L upper arm · shoulder | −1.5, −16.8, −5.3 | −3.4, −17.6, −6.9 | −149.1, −4.3, −6.3 | −149.4, −1.9, −8.6 |
| R upper arm · shoulder | 3.4, −15.5, −4.0 | 5.8, −15.9, −5.7 | 133.4, 0.2, 1.6 | 128.6, 5.3, 6.8 |

**Other AM estimates from the same joints.** Using both hip sockets gives (−0.6, 8.3, −14.2) cm, a 2.45 cm gap to M. The shoulders give a chest center of (−2.3, −18.3, 13.5) cm, a 3.22 cm gap to M. Both use the origins above.

**Heading in degrees.** Lid directions use room zero. Bone headings use the headset at this frame. The final three columns show the change from AM to M.

| Board | AM α | Lid AM / M | Bone AM / M | Δ room | Δ mount | Δ bone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hip | −86.2 | −175.0 / +177.3 | +5.15 / −1.35 | −7.74 | +1.24 | −6.50 |
| Waist | +94.8 | −174.2 / +179.9 | +5.64 / −0.06 | −5.88 | +0.18 | −5.70 |
| Chest | −129.8 | +4.0 / +2.5 | +7.95 / +2.83 | −1.51 | −3.61 | −5.12 |
| L thigh | −56.6 | −0.4 / −8.5 | +3.57 / −2.05 | −8.14 | +2.51 | −5.63 |
| R thigh | +170.7 | +10.6 / +4.4 | +8.59 / −0.66 | −6.21 | −3.04 | −9.25 |
| L shin | −130.3 | −67.9 / −78.3 | +7.18 / +3.08 | −10.38 | +6.29 | −4.10 |
| R shin | +80.1 | +76.1 / +68.9 | +4.09 / −9.11 | −7.22 | −5.97 | −13.19 |
| L upper arm | +46.0 | −107.0 / −107.6 | +41.61 / +41.50 | −0.60 | +0.49 | −0.12 |
| R upper arm | +58.7 | +103.4 / +100.8 | −30.54 / −28.08 | −2.59 | +5.05 | +2.46 |

**Heading sensitivity.** Keeping the local geometry fixed and allowing a separate constant yaw change per sensor, the joint accelerations favor a hip adjustment of +0.07°. The neck anchor alone favors −0.09° and the two hands alone +0.25°. Applying the proposed turns changes the unforced bend pivot error from 3.61 to 3.72 cm. The primary fit keeps its original heading history.

**Agreement and sensitivity.** The gaps compare AM with M. The last two columns give changes from the full M estimate under the [evidence test](#reading-the-tables).

| Board | Gap cm | Gap ° | AM σ ° | Δ right, up, forward cm | Δ 3D ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hip | 10.15 | 1.45 | 5.0 | −0.05, −0.01, −0.21 | 0.03 |
| Waist | 8.07 | 1.39 | 5.1 | +0.08, +1.11, −0.34 | 0.04 |
| Chest | 3.97 | 3.97 | 4.0 | +0.04, +0.12, +0.16 | 0.03 |
| L thigh | 4.45 | 3.87 | 3.9 | −0.36, −0.11, +0.32 | 0.04 |
| R thigh | 2.33 | 3.46 | 3.7 | +0.19, −0.02, +0.38 | 0.06 |
| L shin | 8.66 | 6.67 | 4.6 | +0.41, −0.21, 0.00 | 0.06 |
| R shin | 7.46 | 6.57 | 4.4 | +0.11, +0.21, −0.50 | 0.16 |
| L upper arm | 2.61 | 3.36 | 3.9 | −0.44, −0.60, −0.23 | 0.51 |
| R upper arm | 2.96 | 8.82 | 3.8 | −0.35, −1.45, −0.46 | 0.55 |

**Which components are sensitive?** Widening the starting position and rotation scales tenfold moves the waist center most among the seven torso and leg sensors (3.20 cm). Comparing bend and walking updates moves the thigh centers 1.29 / 0.95 cm. On the arms, removing the hanging-direction prior changes the local mounting by 9.1 / 12.7° left / right. These checks keep earlier pose information.

**Without the wear cue.** The whole-file fit places the left and right shin centers at (−0.6, 4.5, −3.6) and (0.7, 5.0, 0.1) cm. The stationary-pivot signal alone gives (−3.9, 4.6, 0.6) and (0.5, 6.1, 4.1) cm. On the last bend, omitting both shin accelerometers moves the two centers by 0.75 / 0.53 cm and the mounts by 0.80 / 1.15°.

**Signal without the room heading.** Project the pivot-to-board distance onto the horizontal lid direction using only the shin’s own orientation, acceleration and a stationary pivot. The result is +4.10 / +1.52 cm left / right, against −4.64 / −4.12 cm from the AM knee levers. Positive means toward the lid. Across the collection the sign repeats more reliably than the exact distance.

**The same motion with both mappings frozen.** Feet are free. Each cell gives AM / M. Board acceleration errors are in m/s². The hands column gives the 3D controller gap in cm.

| Phase | Torso | Thighs | Shins | Upper arms | Hands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 0.052 / 0.053 | 0.054 / 0.056 | 0.059 / 0.060 | 0.034 / 0.033 | 10.27 / 10.38 |
| Ski 1 | 0.182 / 0.170 | 0.249 / 0.267 | 0.352 / 0.355 | 0.107 / 0.102 | 7.49 / 7.15 |
| Travel | 0.381 / 0.390 | 1.041 / 1.025 | 1.188 / 1.382 | 0.217 / 0.200 | 7.28 / 6.92 |

**Two routes to each joint.** AM / M in m/s². The shared-lever check uses the same two knee vectors in board axes.

| Phase | Hip socket | Knee | Shared lever | Shoulder | Elbow |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ski | 0.222 / 0.233 | 0.223 / 0.212 | 0.204 / 0.204 | 0.088 / 0.105 | 0.333 / 0.325 |
| Travel | 0.999 / 0.910 | 0.803 / 1.111 | 0.637 / 0.629 | 0.161 / 0.170 | 0.872 / 0.789 |

**Contact.** Without locking the feet, apparent pivot acceleration in the bends is 0.111 / 0.068 m/s² (AM / M). Reconstructing the headset upward from the opening pivots leaves 3.91 / 3.55 cm. Across 9 likely walking supports, pivot scatter is 0.84 / 0.80 cm.

**When both fits can adjust pose.** Same freedom and contact rules for both, fixed local attachments. Board RMS in m/s² averages the seven torso and leg sensors. Angles are departures from measured orientation. Head shift is in mm.

| Phase | Before AM / M | After AM / M | Angle ° AM / M | Head mm AM / M |
| --- | ---: | ---: | ---: | ---: |
| Ski | 0.259 / 0.262 | 0.100 / 0.078 | 1.59 / 0.94 | 2.34 / 2.27 |
| Travel | 0.880 / 0.954 | 0.430 / 0.478 | 0.76 / 0.82 | 1.66 / 1.73 |
| After travel | 0.409 / 0.437 | 0.157 / 0.164 | 0.33 / 0.34 | 1.02 / 1.02 |

The full-history microscope fit has 0.299 m/s² residual over the seven body sensors for the whole recording, with 0.74° RMS pose adjustment. The paired arm model leaves 6.34 / 8.81 cm at the controllers, left and right.

[Recording index](#recording-index) · [Reading the tables](#reading-the-tables) · [Procedure](#operator-procedure)

## Numerical assumptions and controls

The following tables collect the fixed values that affect the interpretation. The first group distinguishes the offline reference, Auto-Mount and Proportions. The second covers this study’s choices. Some values are measured or calibrated inputs, others are defaults, assumptions, weights or gates. They have different consequences.

[Runtime and reference behavior](#what-the-three-implementations-assume) · [Dimensions and settings](#which-dimensions-and-settings-are-fixed) · [Recorded contact checks](#contact-evidence-by-recording) · [Study settings](#offline-reconstruction-settings)

### What the three implementations assume

**Auto-Mount and Proportions already use stationary-foot evidence.** Both favor small horizontal motion during likely support. When both legs are present they compare a weighted average of the two predicted sole heights with one floor. With equal support, one side 2 cm high and the other 2 cm low gives zero error in that height term. The offline reference uses stance to judge observations and a moving skeleton to correct integrated positions. It does not keep two fixed ankle sites through a verified bend.

The 17 captures have nine IMUs and no foot trackers. None measures sole contact, heel height or load directly. The following source review uses SHARK `79715cf` and companion server `82cbc6d84`. Python paths are under `tools/`. Kotlin paths are under `server/core/src/main/java/dev/slimevr/tracking/processor/ik/` unless noted. **Ref** below means `offline_pose_reconstructor.py`.

#### What actually enters the solve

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

#### Which dimensions and settings are fixed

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

#### How the Gemini comparison changes the interpretation

- **Shin geometry.** In Gemini's `stage2/run_stage2_legs.py:371-415` the vertical case fixes 42 cm up. Its 5 cm case keeps 42 cm up, adds 5 cm forward and frees lateral position. This increases the length to at least 42.30 cm. Its free case estimates individual ankle and knee endpoints for each leg without fixing their separation. The reported lateral components use a common bend-derived forward convention. Rotate the endpoints into the optical room before comparing room width. These experiments show that the extra freedom helps. They cannot establish 13 cm of anatomical knee spread or assign 5 cm of the discrepancy to the skeleton setting.
- **Heading.** Lines 797-850 rotate the thighs relative to the hip and the shins relative to the thighs. The script explicitly records common yaw invariance. A minimum at zero supports internal alignment under those fitted levers. A common rotation preserves the lengths of those residuals, so this test cannot establish absolute room heading or zero drift.
- **Controller distance.** Gemini's `stage1/w2_arm/run_stage1_w2_arm.py:43-50` uses forearm plus 13.5 cm, or 41.94 cm. This matches the live `BackgroundArmV2.kt:549-563` fallback when learned grip history is unavailable. Gemini's next fit uses a forearm plus 8 cm prior with soft penalties outside 25-50 cm (`stage2/run_stage2_arms_torso_all18.py:432-460`). Each answers a different question from the calibrated R4 reach above. A controller-derived elbow can also absorb arm or wrist errors, so a curve crossing its own reconstructed origin cannot measure shoulder slide independently.

The project backlog records the open question under `Independent foot contacts during no-step bends`. Test whether giving each credible support its own site and height residual against a common floor improves predictions on a different gesture. Preserve real roll, slip, heel lift and steps. The [offline reconstruction settings](#offline-reconstruction-settings) describe the separate analysis choices used for the numerical comparisons.

### Contact evidence by recording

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

### Offline reconstruction settings

These are choices of the recording study. The implementation table above identifies runtime defaults separately. A fixed length defines the body model. A hard constraint pins a fitted quantity. A prior penalizes departures but can yield to data. A gate selects samples. A check tests an alternative while leaving the reported estimate intact. Keep each kind separate when changing an assumption.

#### Body measurements and placement

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Wear interval | One 3D center and one board-to-bone rotation for each of nine sensors per recording. Hard. | Nikki’s requested test. Room alignment, movement and pose residuals may vary. | Compare phase-specific estimates and repeat after excluding an entire gesture. Keep a second estimate diagnostic unless a physical reattachment is established. |
| Segment geometry | 37.92 cm chest, 19.52 waist, 4.00 hip, 25.74 socket span and 41.45 thigh. Fixed profile. | Canonical Nikki profile, held identical in matched trials. Use the hip rotation for the 4 cm link. | Audit origins and endpoint convention. Joint residuals cannot measure the same imposed lengths independently. |
| Pivot and floor | 49.49 cm knee-to-floor split into a 42 cm rotating shank and a 7.49 cm vertical link in a plant. One height for both soles. | The total is fixed profile geometry. The split is a research convention. The inferred pivot differs from the shoe point and grid zero. | Compare both opening sites fixed, only height fixed, and a shared estimated height. Use the 42 cm link in the primary tests and the alternate split only in its identified comparison. |
| Wear information | 3 cm outside, 1.5 cm forward with a 3.5 cm soft scale. Inward and rearward disallowed. | Nikki supplied directions. The analyst chose the targets and sign bounds. | Remove targets and signs together. Check the lid projection in raw sensor axes. Mark boundary values. |
| Head and sockets | Neck 8.04 cm down and 12.65 cm back from the optical point, rotated by the headset. Shoulder centers ±16.41 cm across chest, 10.84 cm down. Hip sockets ±12.87 cm. Fixed in the main fit. | Profile geometry. The shoulder span is weakly observed. Gaze is free to rotate relative to the chest. | Compare rigid head, rotating offset and free two-lever neck models. Check shoulder movement alternatives without resizing the upper arm. |
| Upright reference | Per-file quiet stand, then gravity and functional axes. Arms use a separate 2.00–3.80 s stand in 140054. Low hold within 5 cm of the deepest head position in a verified bend. | Manually checked intervals. A level head does not establish a vertical trunk. A forward bend can include sideways motion. | Compare down, low, rise and return. Change the standing window. Do not assign an upright arm using the torso mask alone. |

#### Input clocks and validity

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Measurement and timing | 100 Hz study grid, native timestamps retained, shortest-arc spherical rotation interpolation. Per-file optical shifts in the case records use optical time `t + shift`. | Analytical grid, separate from the server’s 40 Hz calibration grid. Changes of value identify repeated samples. | Repeat at native times. Sweep approximately −80 to +80 ms in 5 ms increments, fitting the levers at each shift on common times. Use the same candidate on another gesture. |
| Validity masks | IMU disconnect or age over 50 ms, roughly 0.5 s margins. Optical age or pause, 1 s margins. Per-sample jumps over 5 cm, 8° headset or 12° hand, 1.25 s margins. | Study gates sized for these recordings. The recorded age is a general update age. A repeated packet can still look fresh. | Count changed position, acceleration and rotation independently. Preserve rejected points in the raw plot. For another device re-estimate cadence before reusing thresholds. |
| Explicit exclusions | 051622 right shin masked at 22.50–23.70 s. Fill only 23.04–23.13 s for filtering. Exclude optical observations in 072519 at 19.70–22.70 s. Its optical correction changes from −50 ms to 0 at 21.36 s. | Trace-specific repairs. The simultaneous optical jump follows the diagonal reach. Filling avoids filter leakage but creates no measurement. | Widen each margin or interpolate on a diagnostic copy. Inspect the 064538 left controller around 17 s independently. |
| Frequency matching | Third-order Butterworth forward and backward. 3.5 Hz body, 2.5 Hz initial shoulder, 1.5 Hz arm and grip. Centered gradients 10 ms apart. Initial lever margins 0.72 s IMU, 0.75 s head, 1.30 s elbow. | Study filters chosen from prior SHARK checks. Double differentiation amplifies fast wrist motion, packet steps and impact vibration. | Recheck 1.5–5 Hz. Compare measured and modeled traces with the same operator, then use an independent differentiation method. The native arm audit also used a 200 Hz grid and 0.80 s squared-Hann integration. |

#### Starting pose and alignment

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Initial axis selection | Knee angular rate smoothed at 4.2 Hz. Examine 20–50° of flexion, relative speed above 35°/s, separately from extension and deep loading. Seed shin position at 2.4 Hz. | Functional motion selection for the initial frame. A hinge weakly constrains translation parallel to its axis. | Use both sensor directions, raw gravity and the next bend. Repeat the seed at 1.8 and 3.0 Hz and the new pivot fit at 3.5 Hz. |
| Initial alignment | First search full-circle relative yaw, then ±65° around each branch at 0.5° spacing. Joint 36-parameter initialization keeps the full-file reference history. | Numerical search. An end-of-grid optimum needs branch expansion. The final body calculation inherits drift history. | Refit endpoint vectors at each trial. Compare the independent nine-turn test and common body rotations of −9° to +9° in 3° steps. Check both optical anchors and walking halves. |
| Initial subsampling | Knee-plane terms every fifth eligible frame, ski position every sixth, quiet standing every thirteenth and hand reach every eighth. Controller speed above 4.5 m/s uses 255- and 151-sample windows. | Initial calculation only. Acceleration retains all eligible pair data. Expanded early ski-position checks remove 0.17 s beside shank acceleration above 1.8 m/s². | Count retained motion by term. Compare with full native recomputation. Never infer that a missing residual removes a whole gesture. |
| Initial residual scales | Neck, spine, leg, shoulder, elbow 0.038, 0.060, 0.095, 0.070, 0.140 m/s². Socket 5/4/3 cm, shoulder 6/4/4. Shaft 3 cm, reach 6 cm, ski 3 cm. | Initial-fit weights. These are working scales for comparing inputs in different units. | Refit with the cue removed and with stronger scaling. The [initial fit procedure](#4-use-the-full-motion) lists angular scales and the [version ledger](#version-decisions) lists the earlier variants. |

#### Constraints and weighting

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Exact ski contact | Two constant 3D sites sharing vertical level from stand through the last bend plus 0.12 s. Release 040657 at 5.85–8.90 s and 075400 at 10.50–11.55 s. | Study constraint on a verified no-step sequence. An interrupted interval assumes the wearer returns to the same sites. | Inspect raw angular rates and held-out shin acceleration on both sides. A real step needs fresh sites. Compare fixes on each side with a model that permits rock or heel lift. |
| Initial site and support prior | Standing mean of knee minus 42 cm along shin up. Site scale 1.5 cm weighted by 0.08 times locked samples. Walking support 1.1 cm horizontally and 2 cm vertically, separate horizontal location per step. | Revision 3 assumption. The inferred floor can differ from optical room zero. Position is an integration constant. | Fix the previous sites, remove the prior, keep only the previous height and re-estimate both sites. Try removing all walking support terms. |
| Full pose weights | Rotation scale 1.5° hip, waist and thighs, 1.35° chest, 1° shins. Head position 3 mm. Amplitude, first and second sample differences weighted 1, 12, 18. | Regularization. A fixed board mount can still have an explicit measured-versus-reconstructed angular discrepancy. | Restore measured head or angles separately and compare a common re-fit of both methods. Check peak as well as mean departures. |
| Board acceleration scales | Stand and ski 0.15 hip, 0.18 waist and chest, 0.23 thighs, 0.09 shins. Elsewhere 0.30 torso, 0.42 thighs, 0.52 shins. Shoulder cue 0.30 m/s². | The trajectory fit allows more unexplained movement in fast gait. | Remove both shin accelerometers including support on held-out steps. Refresh the arm-to-shoulder observation and repeat without it. |
| Static refit | Skip margins of 0.75 s and terms below 15 samples. Equal squared weight to ski and travel, 0.25 to remaining movement. Direct and joint RMS floors 0.10/0.12 m/s² in ski and 0.22 elsewhere. Pivot 0.065 m/s² with squared weight 3. | Avoid long, quiet stretches dominating short useful evidence. The [pose procedure](#5-refit-poses-and-local-attachments) gives the separate guided-path scales. | Test isolated motions and remove the pivot equation. Check the same sensor against both joints. |
| Static priors | Position 3.5 cm torso and thighs. Shin center prior on axis with 9/4/9 cm scales, retaining initial height. Rotation increment 3/5/3°. Pose agreement 1.5/2/1.5°. | Analyst choices. The wear-information term above is additional. | Widen the priors tenfold, then compare alternating one-second blocks, bends and travel, preserving the same trajectories. |
| Iteration and convergence | Up to six attachment updates and seven trajectory evaluations. Stop early only if the next proposal is below 0.03° and 0.07 mm. | Computational limit. All 17 primary fits reached the pass cap. | Report the remaining proposed step and alternative-start response. Recheck exact lengths and actual contact after nonlinear rotation updates. |

#### Walking and inverse knee tests

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Walking support gate | 60 ms shank increment, 15 ms smoothing, below 50°/s for at least 0.20 s, median acceleration at most 1.5 m/s², opposite shank at least 50°/s. | Motion-derived support candidates. The initial comparison kept three or more eligible 50 ms samples. The later pose fit requires four valid 100 Hz samples. | Vary quiet margins and exclude overlaps. In 074143 only the opposite side gets extra soft support at 35.88–36.16 s and 37.00–37.22 s. |
| Swing and transfer gate | Swing starts above 55°/s with peak above 85°/s, bridging gaps under 0.17 s. Onset of disagreement uses a 13-sample RMS difference over 0.50 m/s² sustained for 0.12 s. | These are event markers. Contact time is inferred. | Sweep the onset criterion from 0.25 to 0.75. Split walking at its valid-time midpoint, using 0.20 s guards for the direction-transfer trials. Try both training directions. |
| Direct knee controls | 42 cm pivot-to-knee sphere and 41.45 cm thigh. 062741 velocity anchors use slow intervals. The separate integrated route uses 15 samples per slope, 2 cm radius scale and 6 cm horizontal increment scale. | Exact distances in the connected fit. The route that withholds the thigh direction uses the fixed radius as a soft target. | Shift velocity checks by 50 ms. Use 3 or 12 cm horizontal scales, vary height by 1 cm, then release it. Compare ±0.12, ±0.25 and ±0.35 s displacement differences against triangular integrals. |

#### Arm and controller geometry

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Upper-arm geometry | Shoulder drop 10.84 cm, width 32.82 cm. Arm 31.43 cm, forearm 28.44 cm. Profile hand offset norm 13.46 cm from 3.5 and 13 cm components. | Locked body geometry. The hand offset is a default. One constant grip in controller axes uses forearm length ± hand allowance. | Vary the reach allowance by 2 and 4 cm only as a control. Compare actual elbow position and predicted acceleration before interpreting a thin plane. |
| Arm fit scales | Shoulder acceleration 0.15 m/s², elbow 0.45, controller closure 5 cm, hanging direction 3°. Three combined refinements. | Fits the upper arm and grip on the shared torso. The matched AM comparison estimates a separate grip from the opposite movement class, capped at 41.903 cm. | Relax hanging direction to 12° or effectively remove it. Compare missing elbow acceleration, opposite movement, ±2 cm shoulder shifts and a different hinge calibration. |
| Arm pose tests | Hinge plane from the first bend except the 24.40–26.14 s curl on 074143. Compare 70–110° bends with below 45°. Ideal plane rolls sampled every 0.25°. | The elbow-to-grip ray is a proxy for flexion. Tight width penalties of 0.5 cm and softer 2 cm apply only in the alternative fits. | Change the training gesture. Compare width and both optical origins. Report the 0.062 cm maximum half-grid wrist-motion allowance when claiming a lower bound. |
| Arm timing and motion tests | Native comparison ±40 ms at 5 ms spacing, paired near 90° within 3°. Extra motion screening above 35°/s total, split at 20°/s unexplained and 3.5 Hz smoothing. | These diagnostics test timing and extra angular motion. They cannot establish wrist lock. | Run timing separately for optical translation and rotation. Examine opening and closing, controller off-axis geometry and the 3D residual. |
| Fast versus slow movement | 4 Hz filtered rotation-ray phase. Continuous valid span ≥25 samples. Extrema prominence 10°, spacing 14 samples. Match 70/80/90/100/110° within 3° and speed above 15°/s, above 20°/s near 90°. Duration 0.06–1.5 s. | New event selection, separate from the original calibration. | Match the same recording, side and direction with speed ratio ≥1.5. Keep upper-arm elevation within 10° and chest pitch within 15°. Then tighten axial twist to 10°. Report loss of usable pairs. |
| Earlier diagnostic trials | Room yaw ±30°, drift ±25°/s, prior skin transmission hypothesis 35%, and the 2 cm shared-shoulder and 6° arm-swing caps were exploratory. | Alternate explanations. These were never default corrections in the fixed solution. | Require improvement on an untouched motion, across position and acceleration. See the [earlier arm controls](#shoulders-and-arms). |

#### New controls and older trials

| Quantity | Value and status in this study | Source and what the choice affects | How to challenge it |
|---|---|---|---|
| Alternative direction tests | During the additional 17-file study, keep one freely fitted ski offset in board axes and a 42 cm shaft. Fix either zero or 6 cm lateral distance per side, or zero in both horizontal directions. | These are imposed comparisons. The 12 cm total width excess in the 6 cm trial follows from that equality. | Report fore-aft distance independently. Compare all 17 and the held-out late motion. Keep original floor height as a separate test. |
| Geometry optimizer | Up to 20 steps in the main batch, 26 in retries. Check the maximum rotation step against 0.0002 rad and contact closure against the recorded tolerance. The 062741 split control used up to 30 steps. | Numerical settings in `geometry/solve.py` and `geometry/length.py`. Damping changes step size. Satisfying contact to high precision does not establish a unique orientation. | Report pass-limited fits separately. Check alternate starts, step history and residual on a motion omitted from the new fit. |
| Jitter at deep hold | Third-order 3–6 Hz band pass of rotation increments and linear acceleration. The stricter calm subset trims 0.10 s at either end of the low hold, with 2 Hz filtered vertical head speed below 0.14 m/s and 1.5 Hz filtered shank rates below 18°/s. Require 12 samples. | Selection from `geometry/signal_check.py` for a matched bilateral diagnostic. | Repeat across standing and travel with common valid times. Changing a passband or selecting calm motion can change the ratio. |
| Historical transfer controls | Prefixes at 10.50, 16.65 and 23.35 s on 062741, at 9.95, 17.30 and 23.35 s on 072519. Reverse suffix at 9.364554 s on 062741. | Historical cuts selected by motion. They are separate from the 17 full-recording estimates. | Split the native clock before filtering. Keep equal support windows and both foot errors. For new recordings choose boundaries from the new signals. |

**How to revisit a value.** Preserve the starting recording, time masks and all unrelated assumptions. Change a single quantity first. Refit dependent motion and levers, retaining the original baseline. Check the same signal at the other end of the segment, on an omitted gesture and on a second day. Show whether the predicted change occurs, what worsens elsewhere and whether a boundary sets the result. A new constant is useful only within the conditions that support it.

[Return to the worked cases](#placement-on-011126) · [Method and test ledger](#method-and-test-ledger) · [Operator procedure](#operator-procedure) · [Recording index](#recording-index)
