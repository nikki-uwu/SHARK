# Optical arm heading between background updates

**Python research decision, 5 December 2026.** Keep MAIN’s qualified background arm estimate, guard the first unsupported outward pull, and allow a repeated optical hand pose to update the arm before the next background estimate arrives. The selected algorithm demonstrated a small correction in the right direction on a blind test and preserved the original elbow fix. Its worst supported heading errors across the ordinary corpus stayed unchanged.

The comparison baseline was SHARK commit `57211438d476c559abbd0196f1e8a0a68c5132e2`. The frozen optical research patch has SHA-256 `ba93747db9d918f05bd9e069aa3c28f7f380d045eba11b10bbd3f90f924f0a50`. The bounded donor-map change described below was evaluated separately.

## What the two original fixes solved

The wearer reported elbows moving sideways while holding controllers. The 529.41 s cold replay of `085001` reproduces the **right** outward movement. MAIN first applied more than 0.01° of correction at 450.53 s and reached +11.11° at 480.50 s. The left arm never acquired a target. The recording lacks the preceding live state needed to reproduce the bilateral onset.

The parallel research team’s `KNEEL_C0` changed the background estimator. It allowed a range of elbow-to-grip distances, discounted repeated hand positions and admitted kneeling observations. It removed the pull. On `075537`, after an imposed ±12° drift, it regained lock in 152/156 s versus MAIN’s 335/347 s. On `065729`, however, it delayed a useful roughly +20° correction by 210 s. Across six recordings tested in both drift directions, MAIN had lower total incremental error. C0’s faster recovery on particular movements warranted investigating which component produced it.

ChatGPT’s **Guard B** kept the raw estimator and tested the first one-arm correction before either arm had an anchor. A controller measures the hand. Changing the assumed elbow-to-grip distance can make several arm headings fit. Guard B holds only if the move is within its reported uncertainty, radius accounts for most heading sensitivity, some plausible radii favor holding or turning the other way, and turning fits no better than holding under both original and pose-discounted weights. Guard B removed the `085001` pull while preserving MAIN’s useful `065729` correction and all 28 ordinary pose streams byte-for-byte. It also suppressed a genuine ±5° step imposed at reset in the same ambiguous pose. The other team staged Guard B for an independent comparison. This investigation retained it as the acquisition rule and tested later drift recovery separately. [Background per-arm controller geometry](LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md)

## Estimating change after acquisition

A controlled reversal exposed the time-scale trade-off. At 21 common solve times, comparing two mirrored disturbances on identical movement recovered the imposed change with **0.55° mean absolute error** from the latest 30 s of hand geometry, **4.23°** from five minutes, and **4.56°** from the published target. Yet the short-window likelihood maximum jumped from 41° to 12° between two consecutive solves on the original clean recording. A single short window could sense a change while giving a poorly determined absolute angle. Correcting a separate diffusion-grid discretization error improved some recoveries, but also widened uncertainty enough to discard previously useful targets near the 10° publication threshold.

The selected observer samples at 5 Hz and compares completed eight-second movement blocks. When hand position, controller orientation and motion recur, the change in upper-arm tracker orientation provides a relative yaw observation. A previous chest-relative version mistook isolated chest-tracker drift for arm movement. The selected observation uses the horizontal optical direction from the modeled neck to the hand, retains gravity-relative chest tilt, and discounts poorly resolved geometry such as a short horizontal lever. Reusing the same earlier pose replaces the previous observation in that donor family. [Optical measurement](../../shark_py/shark/optical_ray.py) · [Donor selection](../../shark_py/shark/shared_donor.py)

Each arm stores its absolute anchor at the time the background estimate **represents**. When an estimate arrives late, only the supported change after that time is carried forward. The overlap covariance assigns uncertainty to an observation that straddles the anchor time. Sensor generation and epoch checks invalidate stale observations. The normal actuator slews toward the revised heading. One control starts from the displayed angle when a gap begins. A second preserves observation timing and variance while setting the measured change to zero. [Time and uncertainty model](../../shark_py/shark/arm_track.py) · [Actuator handoff](../../shark_py/shark/arm_transport.py)

## What moved in replay

| Test | Result |
|---|---|
| Original `085001` | Selected poses matched Guard B for all 85,336 frames. Right correction stayed at 0°. On 212.7 s of broader reference support, peak yaw error fell 10.62→1.94°, peak elbow position error 4.17→1.60 cm, and peak wrist error 7.64→1.70 cm. There was no strict right-arm yaw support. |
| Known right-arm drift on `075537` | The selected actuator moved about 1° cumulatively while the native arm-publication mask was clear. Known-response integral fell 3,530→3,496 and 3,989→3,957 °·s for the two signs. The positive strict absolute yaw integral worsened by 1.7 °·s; the negative improved by 22.9 °·s. |
| Chest-only ±6° control | Both arms and optical inputs were byte-identical to clean. Additional right-arm movement beyond Guard B fell from 0.70/0.78° for the chest-relative version to about 0.001° for optical. The left peaks fell from 1.51/0.98° to 0.075/0.034°. |
| Preregistered `023041`, left arm | Both signs gave an additional correction of about 0.05° in the required direction by 1033.8 s, after subtracting clean behavior and the zero-change control. The next native publication arrived at 1050.5 s. |
| Same blind trial, right arm after a real reset | Nineteen reporting blocks produced no consistent optical match in the 150 s publication gap. Output matched Guard B throughout the gap. A diagnostic supplying the known between-visit changes through the same actuator reached about 4.9° before reacquisition. The ordinary candidate’s modest gain came later. |

Across **28 ordinary recordings and 5,992,214 frames**, 17 entire pose streams matched MAIN exactly. The offline reconstruction is a proxy for actual anatomy. Strict yaw support covered seven recordings for the left arm and eight for the right. Integrals use adjacent supported samples in the same reset epoch. Lower values mean less error carried over time.

| Candidate minus MAIN | Left | Right |
|---|---:|---:|
| Strict yaw error integral, °·s | −30.0 | −58.5 |
| Broader yaw error integral, °·s | −680.5 | −65.1 |
| HMD-relative elbow error integral, cm·s | −116.3 | +1.1 |
| HMD-relative wrist error integral, cm·s | −232.5 | −1.9 |

Most of the broader left improvement came from `031059`. The candidate reduced error by 644.27 °·s, almost exactly the 644.24 °·s reduction with measured changes set to zero. Both reached −21.78° near 786.5 s while MAIN held −8.04°. Restored authority allowed a previously accepted correction to finish. This recording had no strict left-arm reference support. On that same recording an arm-only expiry moved a shared solver update by one tick, with a maximum non-arm endpoint difference below 0.0004 mm. The other 27 recordings preserved non-arm bone poses exactly.

## Test status and integration boundary

On the frozen optical patch, all 11 temporal/state checks, the lifecycle check and all 27 CMU motions passed. The full 66-case suite returned **62 passed, 4 failed, 0 skipped** against the unchanged Kotlin goldens. Three failures covered `023041` at 300 s, 600 s and end of recording. The fourth was full-length `065729` target yaw, first differing chunk 0.03084° against 0.01° tolerance. Field audits on those two recordings located differences in arm bones and applied/target arm yaw. Full one- and three-thread replays matched on `085001` and signed `075537`, including the tested in-gap prefixes. Shortening a raw file can change the inherited replay feeder’s whole-epoch reset-gauge estimate. Holding that calibration fixed restored exact prefix parity.

The **bounded donor-map follow-up** has SHA-256 `176cecedfd8d2afae087b84ee1064765e87ae786eda3540858840893df695ec8`. It discards endpoint-map keys once their source block leaves that arm’s 75-block feature bank. In a six-hour synthetic sequence, all 2,700 block decisions, 675 observations and 337 replacement links matched the frozen version. The original map ended at 338 keys. The bounded map peaked at 10 on this sequence. On real `075537`, all 101 observations, 57 replacement links and generation states matched across 283 polls. The corpus and golden results above describe the frozen optical patch. The follow-up received the focused lifetime and observer-equivalence checks.

In the integrated viewer, the relative observer consumes the same complete frames and skeleton dimensions as the replay loader. This preserves the loader's handling of incomplete trailing records. Recordings with missing or unusable arm dimensions skip the optical supplement. The normal full-rate, background-enabled 9-tracker Python path uses optical transport. Guard B checks first acquisitions in the shared background publication path.

On the Python workstation the selected observer/state callback took 1.05 ms median and 12.05 ms p95, nominally every 3.5 s and at background events. Replay measurements do not establish server latency. A live port must supply timestamped role samples and real identity/reset events, preserve independent per-arm expiry, and measure latency and memory on its target hardware. A wear test that records the lead-up to the original bilateral onset remains open.
