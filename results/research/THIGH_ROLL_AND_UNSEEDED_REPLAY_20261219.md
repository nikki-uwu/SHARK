# Recovering thigh tilt during wear

The 19 December Contain recording reproduced the inward-knee problem seen on the opposite leg on 18 December. The sensor tilt relative to the leg continued to change after calibration. It was already changing during the first Auto-Mount. The live heading solver could rotate the leg around room vertical but had no way to change the calibrated thigh roll.

## How we distinguished tilt from heading

Changing the heading of a tracker leaves the direction of gravity in its local frame unchanged. During comparable upright stances, the left thigh's inward tilt relative to its shin grew from about 1 degree at the opening calibration to about 10 degrees late in the dance. The right side reached about 6 degrees. Moving knee flexion and extension showed the same mismatch. Independent joint acceleration fits supported a changing thigh alignment, especially on the left. The sensors cannot tell us exactly how much came from strap slip, changing muscle shape, fabric or posture.

At the final Auto-Mount the local roll changed by about 8 degrees on the left thigh and 5 degrees on the right, with much smaller changes on both shins. The physical sensors hardly turned in the frame that applied the reset. Before this event, substituting only the contemporary thigh roll in the old replay restored almost all the missing knee spacing. Copying that final mounting back to the start overcorrected the stance.

## What the server does

LegRollObserver samples gravity in the calibrated, uncorrected leg frames at 10 Hz. It retains up to 1,200 eligible samples spanning at most four minutes. Every five seconds it tests whether one local thigh tilt explains the shared knee-axis measurements across bending and straightening. It fits the effects of axial twist separately, checks support from straight bilateral stances and both shins, and compares a change in sensor tilt with an alternative anatomical explanation. If a window appears to mix two alignments, a bounded second fit uses the recent part. A larger adjustment needs affirmative support across repeated fits. Those fits use overlapping data.

The output rotates the upper leg locally before the knee model is evaluated. It moves at most half a degree per second in ordinary tracking and is measured from the calibrated orientation on every update. There is no preferred knee width and no return path from the corrected leg to the observer. The server holds through weak motion. A yaw-only reset keeps the estimate, while a new mounting clears it. Replacing a leg sensor requires fresh calibration. Starting uncalibrated or without four physical leg IMUs leaves this observer inactive. Explicit calibration temporarily bypasses the correction, including the usual slew limit.

## Unseeded replay

Run the following command from the workbench with the companion server JAR and local capture data available.

```powershell
python tools/check_leg_roll_replay.py
```

The check uses the real Java runner, the recorded starting geometry, and no Equalize seed. It ignores software yaw taps only. A matching calibration stream is required to reproduce the suspended interval in 064735. The first two sessions have affirmative calibration evidence. The two older recordings lack that metadata, so additional stress runs enabled calibrated mode on both builds while keeping the same starting geometry.

The table reports mean absolute 3D inter-knee distance difference against the revised offline reconstruction. This is a separate diagnostic from the executable replay assertions. It excludes the final calibration interval. Recorded knee positions and the reconstruction both depend on the IMUs. Neither is an external optical measurement.

| Capture | Ignored yaw taps | Original | With roll recovery |
|---|---:|---:|---:|
| 064735, 19 Dec Contain | 0 | 8.06 cm | 1.76 cm |
| 083107, opposite thigh | 0 | 6.85 cm | 2.80 cm |
| 062454, earlier Contain | 6 | 1.12 cm | 1.12 cm |
| 023041, 44-minute session | 2 | 1.41 cm | 1.41 cm |

![Observed knee spacing and estimated thigh tilt through the two affected sessions](roll_20261219/knee_spacing.png)

The 064735 standing check at 3244-3247 s precedes the final calibration capture. Median knee spacing went from 14.97 to 24.52 cm against 24.37 cm in the reference. The correction started after about 91 seconds and needed several minutes of motion to settle. The prototype preserved all 3.87 seconds where the reference showed the ankles crossed by more than 5 cm along the pelvis axis. Opposite-order frames when the reference showed the ankles clearly apart fell from 5.61 to 0.11 seconds. The long sit still showed a mean spacing difference of 5.52 cm. At 1985.64 s the controllers were frozen and the reference had little support for absolute thigh heading.

The older files stayed unchanged even in the forced-calibrated comparison. The skipped yaw taps caused no abrupt leg turns. On 023041, mean body bone heading error was about 4.3 degrees for either SHARK build and 21.9 degrees for Stock. On 062454 the two SHARK builds shared a right-shin error that the aggregate heading score obscures. Before the final remount, the right shin disagreed with the reference by about 11 degrees. A raw motion analysis supported an axial mounting mismatch. Stock's heading error partly canceled it. The final Auto-Mount remained active and brought the shin closer to the reconstructed orientation.

![Actual bone heading and applied correction error tell different stories on the earlier Contain session](roll_20261219/heading.png)

A separate offline experiment used two completed 90-second windows to estimate slow axial shin rotation. It improved the earlier dance, but in an upright 10-second interval of 023041 it increased right-shin orientation error from 6.04 to 13.61 degrees. Changing a window start by a second could also remove a 10-degree request in 083107. The live observer leaves axial shin rotation alone.

## Tracker position and visual continuity

The existing position estimator continues checking offsets after it first locks. Differences in activity can look like changes in sensor location. Matching windows by angular speed and acceleration reduced apparent several-centimeter changes along the shin to around a centimeter or less in the two dances. No extra offset feedback was added. The new roll observer corrects a different quantity.

The viewer now uses each skeleton's own heading to draw tracker boards. At the final reset the blue waist marker's apparent displacement fell from 115.35 mm to 0.37 mm without changing the reference knee coordinates. The viewer can infer successful overlapping Auto-Mount windows from the matching stream and recorded reset. It suspends pre-pose updates and output corrections for those frames. It continues normal skeleton and floor processing. The replay still differs from recorded postprocessing by about 1.2 cm at 3260.75 s.

The revised ref_v5 reconstruction rejects grossly non-unit raw orientation samples before normalization can hide the fault. The HID reader rejects the invalid Q15 packet before updating orientation, acceleration or freshness. Both Java replays preserve the last valid measurement and its original receipt time. The viewer hides the invalid board on every avatar. The raw recording remains available for diagnosis. A short corrupted hip interval at 1991 s is distinct from the much longer loss of useful acceleration during sitting. When two reliable, compatible hip positions bracket a weak interval dominated by literal zero acceleration, the solver can interpolate the physical attachment and reduce observation credit. The interpolation is applied after pose solving. An earlier experiment fed it into the robust pose fit and changed a right-arm orientation by 4.75 degrees in 032604. With the fit isolated, the original bone positions, orientations and robust weights in that recording were reproduced exactly. The inferred path through the gap cannot establish true strap movement. A separate torso limitation remains: on 064735, the final calibration supplied a fixed chest pitch that is less consistent with the early motion than the opening calibration. The leg observer leaves torso tilt alone.

## Limits

The estimator cannot distinguish every change in sensor attachment from a genuine lasting change in alignment. On synthetic controls, none of 128 anatomical changes caused a correction over one degree. It detected 96 of 96 simulated slips at noise levels through 0.25 degrees and 6 of 32 at 0.5 degrees. A noisy or unexcited session can retain a wrong estimate. The tests cover real replay and simulated long wear. Physical wear verification remains open.

## Release verification

The December 19 candidate used JAR `84727e9e` and reference source `4b2fdc1e8750`. The two live builds used the same packet handling in the four-case comparison above. The packet change was checked separately against the original readers and live code.

The four raw Q15 components of one 230708 upper-arm sample had a quaternion norm of 0.608. The 064735 hip sample had a norm of 1.331 and its values persisted across 53 frames. Ignoring the invalid packet and aging the last good input reduced the arm jump from 118.86 to 0.04 degrees and the hip jump from 39.02 to 0.12 degrees. An acceleration-only fault paired with a valid rotation can still pass this check. There is no new accelerometer magnitude cutoff.

The 45-recording gate ran in Normal and Equalize-at-zero modes, each covering 8,251,877 frames. It retained its original settings, including yaw taps. All 405 continuous comparisons in each mode stayed within their original tolerances. Against the frozen baseline, the final JAR and runners reduced the number of large steps by four in both modes. Normal had one improved metric, Equalize had two, and neither had a new regression or trade-off by the existing thresholds. Mean yaw error across the 375 scored slots remained 6.205 degrees in Normal and 1.900 degrees in Equalize. The ordinary Normal run alone does not establish that the roll observer activated, which is why the explicit calibrated checks above matter.

The absolute spike gate still exited with `SPIKE-FOUND` on both builds. It reported the same 35 unexplained spikes in Normal and 26 in Equalize, with 28 pre-existing Equalize flips. The separate six- and nine-tracker event suite covered all 46 wear recordings. Of 1,902 labeled checks, 1,596 passed, 60 warned and 246 failed on each build. These checks are still open. No baseline, event threshold or test tolerance was changed to obtain a pass.

The final source passed 1,135 JVM tests including the separate soak, 153 Python tests, 27 CMU software-in-the-loop clips, the per-user proportion checks and the real, synthetic and arm calibration comparisons. All 73 reference files were rebuilt and matched by SHA-256 across the two machines. Interpolation reduces the time counted as direct hip-position evidence by about 10.85% across the 46 wear captures. This changes which samples contribute to attachment metrics, so differences in that metric alone cannot establish improved accuracy.
