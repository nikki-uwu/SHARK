# Unified Calibration V3 | What worked in the first isolated test?

**Take the chest change forward for testing. Keep the existing knee model for now.** On a deep turning reach, Auto-Mount treated a tilted chest as if the wearer were bending straight ahead. Letting the chest tilt more freely in that movement moved the hip 1.86 degrees left. Across the other 16 recordings the largest hip change was 0.07 degree. That is a promising result for this kind of reach. We still need more examples.

The knee change reduced the signed right-minus-left thigh angle in all 17 recordings. The absolute difference shrank in 15 of 17 for the thighs and only 6 of 17 for the shins. Five reversed direction, and two of those ended farther apart. The shin difference also reversed at the median, the mean thigh direction moved farther right, and later walking showed no corresponding advantage. I would leave both the knee change and the combined version out of a general fix.

[Read the design](DESIGN.md) | [Inspect the experiment](TRIAL.md) | [Open the microscope checks](DIAGNOSTICS.md) | [Reproduce the trial](../../scripts/unified-v3/README.md)

## What I would keep, change or defer

| Decision | Why |
|---|---|
| Keep one fixed mounting per board, the saved body dimensions, walking and the existing export path. | A bend constrains a different part of the attachment from a step. Both movements happened with the same tracker. |
| Change how a bend influences the chest fit when the wearer turns or moves their feet. | Keep the movement for acceleration, contact and arm evidence. Reduce only the assumption that the chest's left-to-right axis stays level. |
| Defer the replacement knee geometry and exact ankle locking. | A smaller thigh gap can conceal a new shin discrepancy. Forcing both ankles to the same height previously turned the pelvis farther right in all 17 files. |
| Develop a shared physical model for the next prototype. | Carry the same board position and orientation through both ends of a limb, check what the movement can actually identify, and test the result on a different gesture. |

## How to see which version won

We ran the existing Kotlin solver, the chest change alone, the knee change alone and both together on the same 17 full recordings. These are 68 matched fits, each applying nine tracker transforms to the same original standing sample for that file. No production code or wearer settings changed. This experiment tests two parts of the proposed design. A complete V3 solver has yet to be built.

**Start with 072519.** Between 15.10 and 17.40 seconds the headset dropped 74.6 cm as the hip turned about 95 degrees. At the original standing sample the ordinary fit pointed the hip +4.71 degrees right of the quiet headset. Chest alone gave +2.86, knee alone +4.93, both +3.12. The chest change also moved the hip closer to the resting hand direction and the path of the neck into the earlier bend. The cost was a small increase in reconstructed bend displacement of the recovered pivot, 5.08 to 5.13 cm, and left-right separation error, 3.22 to 3.47 cm. Those cues can disagree with anatomical forward. [See the original movement](../auto-mount/signals.png)

**Then check the legs across all files.** Values are median degrees. Positive means right. The fitted stance is an internal parameter. Applied headings include the end-of-calibration drift correction, the actual standing posture and the skeleton offset. A split is the right side minus the left. Both sides can point right at the same time.

| Fit | Body vs quiet headset | Hip vs quiet headset | Fitted thigh split | Applied thigh split | Applied shin split |
|---|---:|---:|---:|---:|---:|
| Existing | +1.71 | +1.43 | +3.99 | +2.99 | +1.05 |
| Chest | +1.71 | +1.42 | +3.99 | +2.99 | +1.05 |
| Knee | +1.90 | +1.49 | +2.17 | +1.24 | -2.68 |
| Both | +1.91 | +1.48 | +2.17 | +1.24 | -2.68 |

The unchanged group median hides the chest effect in 072519. The knee change moved the mean thigh direction right in all 17, by a median +0.38 degree, while reducing the signed thigh difference. The paired median changes in thigh and shin split were -2.17 and -3.59 degrees respectively. Small differences in group medians and the median change within each file answer different questions.

**Finally ask for a prediction.** We shortened four recordings to the first bend and fit the existing and combined versions again. All eight fits accepted all nine trackers. Yet the applied hip pointed 20.75 to 23.12 degrees right of the quiet headset. A successful solve can leave the direction badly underconstrained. The combined version did slightly better on bend pivot displacement but slightly worse on later walking support and knee acceleration in all four. That check compares existing and combined fits. It cannot say which individual change caused the difference. Some scoring geometry still comes from the full recording. Treat the result as a warning against selecting a winner by standing angles alone.

The 17 files represent repeated calibrations of one wearer. The new comparison is offline. It cannot establish how the wearer would see any of these variants live. The [historical reset checks](../auto-mount/kb/NOTES.md) distinguish observed tracker rotations from post-processed positions and unrecorded gaps.

[Original microscope](../../SHARK_IMU_MICROSCOPE.md) | [935 earlier Auto-Mount runs](../auto-mount/README.md) | [222 ankle and contact runs](../auto-mount/shin-lock/TRIALS.md)
