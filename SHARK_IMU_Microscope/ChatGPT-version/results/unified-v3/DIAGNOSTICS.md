# Microscope appendix | Which assumption moved the answer?

[Study verdict](README.md) | [What was tested](TRIAL.md) | [Proposed physics](DESIGN.md) | [Reproduction](../../scripts/unified-v3/README.md)

**Start with the same physical sample.** Compare one column for the ordinary fit, one for each change and one for both together. Keep the standing interval and native board rotations identical across the four columns. Then move to the bend, its return and a step. An apparent improvement can move from a thigh into a shin, from a local mount into room alignment or from a position discrepancy into a temporary pose correction.

This appendix links the saved tests and proposes additional views. It leaves the original viewer and the 17 fixed-attachment estimates intact.

## Checks available now

| Question | Evidence | What it distinguishes |
|---|---|---|
| Did the solver actually take the intended path? | [Audit](data/audit.csv), [acceptance](data/health.csv), [short run acceptance](data/prefix_health.csv) | Match the original export digest, sample count, active channels, validity, per-slot uncertainty, rejects and applied count. All 17 full controls matched and all 68 fits applied nine. |
| Did the body turn, or did the legs diverge? | [Headings](data/headings.csv), [individual transforms](data/slots.csv), [earlier reference comparison](../auto-mount/kb/reference.png) | Keep fitted body, quiet headset, instantaneous headset, actual bone headings, mean and signed split separate. Track drift at export and the local orientation change independently. |
| What did the reach contribute? | [Measured chest sensitivity](data/guard.csv), [time series](data/guard_trace.csv) | In 072519, 85 active reach samples contribute 48.1% of the original chest term's squared sensitivity. The new weighting retains 26.9% of that reach contribution and 95.8% of the ski contribution, at the same original pose. These fractions describe that term alone. |
| Did the knee change help both movements? | [Both knee projections](data/knee.csv), [movement checks](data/motion.csv) | Across 34 legs, the median original cross-axis RMS in bends rises from 3.80 to 5.80 degrees with knee alone. The plane RMS falls from 2.76 to 2.19. In travel both improve modestly, from 7.03 to 6.87 and 2.48 to 2.02. Both quantities appear in or are closely related to fitted terms. |
| Did it displace the problem elsewhere? | [Arm comparison](data/arms.csv), [applied standings](data/headings.csv) | Compare a common grip with a separate grip fitted on bends. With both changes the median arm rotation change is only about 0.06 degree. The signed thigh split reverses on 052646, 055348, 064238, 064538 and 140054. Its absolute size grows on the last two. |
| Does one bend suffice? | [Cut times](data/prefix_inputs.csv), [short headings](data/prefix_headings.csv), [later travel](data/prefix_motion.csv) | The four single-bend prefixes pass existing acceptance, even though their hip angles are far from the full fits. A high score for individual mounts can coexist with a weak common direction. |

**Which angles?** In headings.csv the hip_quiet column compares to the circular headset average. HIP compares to the headset at the native standing transition. The fixed shin pitch is present. In the shortened tables the d columns refer to the unshortened ordinary fit. Compare the two actual prefix rows in each file for the effect of the change. Use guard.csv for exact active rows. The alternate chest eligibility calculation in the scoring script uses a different 100 Hz approximation.

**Why all nine can pass.** The current confidence calculation tests local mounting azimuth. Its uncertainty uses the combination of each sensor's world yaw, the fitted body direction and its individual stance (CalibMapExport.kt, lines 1842-1848 at 82cbc6d84). A common change in world yaw and body direction can cancel in that combination. The acceptance threshold in UnifiedCalibrationSolver.kt, lines 635-642, therefore cannot certify the whole body's orientation in the room. Even the short runs had maximum reported mounting uncertainty of 12.42 degrees and minimum confidence factor 0.874 across the nine trackers. For the four ordinary prefixes versus their full fits, the applied hip change ranges from +17.99 to +22.65 degrees, of which the room contribution ranges from +13.46 to +19.50 and the local contribution from +3.14 to +4.54. See [prefix transforms](data/prefix_slots.csv). Check local mounting, common room heading and bilateral stance separately before applying a result.

**What was held out?** Four native cuts occur 0.30 s after the labeled end of the first bend. Filter trimming removes roughly the last 0.20 s of the bend. The solver receives no later samples. Travel is entirely outside those fits. The bend score covers every labeled bend, including the second on 062741. Full-file masks and separately fitted lever estimates still enter scoring. These are conditional checks. They do not establish that a new lever can be learned from the prefix alone.

| File | Hip, original / combined vs quiet headset, degrees | Later support scatter, cm | Later knee acceleration disagreement, m/s^2 |
|---|---:|---:|---:|
| 133451 | +21.56 / +22.03 | 2.673 / 2.719 | 1.1900 / 1.1975 |
| 043807 | +21.74 / +22.04 | 2.201 / 2.234 | 0.9645 / 0.9681 |
| 062741 | +20.75 / +21.36 | 1.804 / 1.806 | 0.9245 / 0.9248 |
| 072519 | +22.71 / +23.12 | 1.805 / 1.846 | 0.9071 / 0.9117 |

All pairs use the same order. Support scatter uses the recovered pivot and each support's own mean. The largest increase is under half a millimeter. The common direction and the individual support positions have different evidential strength. These small changes offer little reason to choose the combined version.

## When did the thigh difference reverse?

In the combined fit five recordings have a negative right-minus-left thigh angle at the standing sample. Four still have a positive angle if we subtract the end-of-calibration drift contribution from the applied rotations. This calculation holds the fitted local mount, room alignment and original sample fixed. It does not rerun the solver with drift disabled. The fitted stance and the actual standing frame also differ slightly.

| Recording | Fitted stance | Standing sample before end drift | End drift contribution | Applied |
|---|---:|---:|---:|---:|
| 140054 | +1.028 | +1.372 | -2.623 | -1.251 |
| 052646 | -0.376 | +0.092 | -0.423 | -0.331 |
| 055348 | +0.299 | +0.181 | -0.858 | -0.677 |
| 064238 | +0.911 | +0.774 | -1.213 | -0.440 |
| 064538 | -1.362 | -1.093 | -0.206 | -1.300 |

All entries are degrees, rounded separately. In [headings.csv](data/headings.csv), select variant both and 140054. Add no_end_split and end_split to recover thigh_split. Only 064538 remains negative at the standing sample before that contribution. A smaller fitted stance split leaves more opportunities for the existing drift estimate to change its sign.

**A large heading change can accompany very little change in the shaft.** On 075400 the combined change shifts thigh split by -3.60 degrees and shin split by -4.86. In [slots.csv](data/slots.csv), the two local shin mounts change 3.52 and 3.06 degrees in 3D while their standing long axes move only 0.29 and 0.22 degree. Read the direction of the bone and rotation about it separately.

## Earlier controls worth keeping

- [935 matched cases](../auto-mount/README.md) include ordinary paths, term and motion omissions, overlapping effects and [failed or excluded comparisons](../auto-mount/data/failed.csv). Moving the quiet headset seed alone by five degrees changed the fitted body by at most 0.035 degree. Making the stance priors 100 times wider on 072519 changed the fitted body from +5.57 to +0.15 while the applied hip relative to the instantaneous headset changed from +5.15 to +5.13. The fitted scalar can move without the visible pose. Removing both acceleration and knee evidence can lose enough confidence to fall back on individual legs.
- [222 ankle and contact cases](../auto-mount/shin-lock/TRIALS.md) include all 13 conditions, the repeated diagnostic, separate length and lever changes, horizontal-only locking, finite and exact 3D locking, the alternative hinge basis and no hinge. Changing only the shin acceleration lever left the hip near its original value, +1.38 against +1.43. With recovered geometry, horizontal contact gave +1.64. Adding separate foot height penalties gave +5.68. Exact contact with recovered geometry and no hinge gave a tempting +0.02 median thigh difference but +5.69 hip, with a -18.13 degree right thigh drift contribution in 133451. The shifted pose paid for successful contact.
- [Earlier microscope ledger](../METHOD_AND_TEST_LEDGER.md) records omitted gestures, time shifts, sign errors in discarded fits and limits of the rigid-arm assumptions. In 062741 fitting the grip to one bend exit reduced the next exit gap from 5.51 to 2.12 cm but worsened a walking turn from 6.02 to 9.89. A single good gesture is weak evidence for a new attachment.

## What I would add to the microscope

1. **One synchronized time cursor.** Show native board and optical samples, ages, masks and filters. Align the measured, inferred, contact-adjusted, exported and delivered positions. Mark unrecoverable gaps. Show what remained when a rejected or inactive term was removed. Distinguish a board's outward normal, its location, a segment's forward projection and its axial twist.
2. **Two explanations for each disputed joint.** At the knee, compare acceleration from both boards. At the pelvis, compare the two socket estimates and their height difference. At the elbow show shoulder-to-elbow and controller-to-elbow paths, with the controller origin and assumed wrist visibly distinct. Plot each discrepancy before and after the allowed pose correction. Plot both the average and difference of the left and right errors.
3. **A confidence check for each quantity.** Show the change in each physical prediction when the disputed parameter moves and the rest refit. Mark which measurement or prior resists the change. Track stability across first bend, second bend, walking, turn, reach and return. Mark unresolved alternatives, confidence fallbacks and the effect of the fitted drift at application. An accepted tracker should never imply that every parameter is known.
4. **An independent prediction panel.** Cut raw packets before any resampling, timing choice, filtering, evidence selection or fitting. Learn lever geometry and masks using training data only, then freeze them. Predict a disjoint bout and reverse the split. Report timing and hand assumptions, and flag anything reused for both fitting and scoring. Recompute the final retained fit after all alternative sign trials. Compare actual export and live application where present. Use separate wearers for confidence calibration.

An internal joint mismatch is unchanged by a simultaneous room yaw. The two endpoints of a shaft can be unchanged under a local twist with a compensating board offset. For either ambiguity, an external observation must distinguish the alternatives before an absolute angle deserves a confidence claim. A simultaneous tracked pelvis and independent knee positions would test more than another comparison to headset direction.

[Read the design](DESIGN.md) | [Return to the study](README.md)


