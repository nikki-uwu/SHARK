# A first V3 experiment

**Keep the chest check for further testing. Do not adopt the knee change on this evidence.** The chest check reduced the turn on one diagonal reach with little effect elsewhere. The knee change made thigh headings look more alike while increasing the absolute shin difference in 11 of 17 recordings. It changed reconstructed joint motion very little.

This is an isolated Kotlin experiment on server 82cbc6d84 with fixed Nikki proportions. The broader V3 design remains a proposal. All four fits for each of the 17 files use the same initial conditions, controller inputs and standing sample. The four modes were fixed before testing. No recording labels, prior microscope geometry or target angles enter the solve.

| Applied bone headings, median degrees | Hip vs quiet headset | Thigh mean vs quiet headset | Thigh R minus L | Shin R minus L |
|---|---:|---:|---:|---:|
| Original | +1.43 | +2.35 | +2.99 | +1.05 |
| Chest check | +1.42 | +2.35 | +2.99 | +1.05 |
| Knee change | +1.49 | +2.67 | +1.24 | -2.68 |
| Both | +1.48 | +2.70 | +1.24 | -2.68 |

![Paired standing measurements on 17 recordings](paired.png)

## Two separate hypotheses

**Chest.** The original model favors a level chest right axis whenever the torso tilts. The trial asks whether both legs support a bend and how much the hip is turning. For each continuous episode above the existing tilt onset, divide the integrated squared horizontal angular speed by the integrated squared total angular speed of the hip. Multiply the original chest residual by the square root of that fraction times both support probabilities, all under the root. Keep the original normalization. This uses filtered sensor rates and support scores fixed before the solve. The guard has no access to the estimated body direction.

On 072519 the chest check retained 96% of the original chest term's local twist sensitivity in the ski bend but only 27% in the turning reach, evaluated at the same original pose. The hip moved from +4.71 to +2.86 degrees relative to the quiet headset. The change comprised -1.49 degrees local mount and -0.37 room correction. The torso and all four leg headings moved left by about 0.9 degrees or more. The split held at +5.08 against +5.02 originally. The nominal bend pivot discrepancy worsened slightly from 3.99 to 4.06 cm, while travel support scatter fell from 0.84 to 0.83 cm.

There is no second reach of comparable influence here. On the other 16, absolute hip change was 0.012 degrees median and 0.066 maximum. Neither shin moved more than 0.032 degree. Only one of 112 torso and leg headings moved over 0.1 degree, the chest on 074143. Some clean bends lost weight too. A one-sided bend or an intentional turning squat could lose valid evidence. Another wearer and a different diagonal movement are needed before adoption.

**Knee.** Keep both original angular-rate residuals. Replace the orientation row X_thigh dot Z_shin with two rows using the same base weight and noise scale. The first is cos(flex) times the original row. The second is sin(flex) times X_thigh dot Y_shin, a measure of how far the shaft bends outside the thigh plane. Flex is the angle between the two estimated up axes. It is frozen during each inner optimization and refreshed between robust iterations. This is a proposed allocation of evidence. The two projections are correlated and the extra row changes the confidence calculation.

Against the chest check alone, adding the knee change turns the thigh mean right in all 17 and reduces both signed leg differences in all 17. Five thigh splits reverse. The absolute difference shrinks in 15 of 17 for the thighs and in 6 of 17 for the shins. Four thigh reversals appear only after [including the end drift](DIAGNOSTICS.md#when-did-the-thigh-difference-reverse). Median absolute thigh difference falls from 2.99 to 1.30 degrees while the absolute shin difference increases from 2.10 to 2.68. The 072519 signed shin difference is -3.08 in the original fit, -3.03 with the chest check alone and -6.63 with both changes. Across 34 legs in bends, comparing original and combined, the out-of-plane residual falls from 2.76 to 2.19 degrees RMS but the original cross-axis residual rises from 3.80 to 5.80. Neither rewards independently verified anatomy.

## What moved and what failed

- The combined change shifts reconstructed knees by median 3.1 mm RMS in bends and 1.8 mm in travel. Reverse neck displacement disagreement during bends goes from 2.92 to 2.93 cm. Knee acceleration disagreement during travel remains 0.826 m/s^2 to three decimals. Short nominal support scatter goes from 0.98 to 0.98 cm during turns and 0.89 to 0.90 cm during straighter travel. These tests use one frozen room correction and mount per board, common levers and the same sensor data. They are conditional consistency checks.
- Left and right upper-arm applied rotations change by medians 0.055 and 0.061 degrees with both changes, maximum below 0.95 degree. Against fixed grip vectors, the median paired change in walking controller discrepancy is below 0.01 cm in magnitude on each side.
- All 68 full runs and eight short runs accepted all nine trackers. The original 17 JSON exports matched byte for byte. All 23,590 lower-body samples per full mode survived the consistency check. Six recordings rejected only head episodes in each mode.
- **Short recordings exposed a missing check on common heading.** Stop 0.30 seconds after the first labeled ski bend on 072519, 062741, 133451 and 043807. The existing tail trim omits about 0.20 seconds of the bend. All four original fits put the hip 20.75 to 22.71 degrees right of quiet gaze. With both changes the range is 21.36 to 23.12. All eight still applied every tracker. Later walking stayed out of these fits. The next prototype should test whether the calibration can recognize missing heading evidence before applying it.

[Per-record headings](data/headings.csv) | [Local and room changes](data/slots.csv) | [Chest signal](data/guard.csv) | [Knee signal](data/knee.csv) | [Arms](data/arms.csv) | [Motion](data/motion.csv) | [Short tests](data/prefix_headings.csv) | [Audit](data/audit.csv) | [Reproduction](../../scripts/unified-v3/README.md)


[Study verdict](README.md) | [Proposed design](DESIGN.md) | [Microscope diagnostics](DIAGNOSTICS.md)
