# 1. Physical limits and useful measurements

15 December 2026 | [Volume guide](README.md) | [Trends](02_TRENDS_AND_FORECASTS.md) | [Movement and shadow evidence](03_MOVEMENT_AND_SHADOW.md) | [Proposed tests](04_OBSERVER_AND_TESTS.md)

**A small steady drift can be visible far below the noise of one sample.**
The difficult part is deciding whose rotation it is. Suppose the hip
tracker reports a turn of 10 degrees in five minutes. It could have
drifted while the wearer sat still. The chair could also have turned
while the wearer kept looking at the same screen. Both can happen at
once. Averaging may give a very precise answer of 2 degrees per minute
for their sum.

A detachable observer can use earlier good measurements to suggest a
rate. To test that rate, it needs a fresh measurement that would look
different if the hypothesis were wrong. **A larger, persistent bias is
a promising case. Matching nikki's warm tracking performance on other
devices remains an open experimental question.**

This chapter explains the physics behind the studies at server
`bf8715616`. The worked examples are calculations, separate from the
recorded findings. Here `deg/min` or `dpm` denotes a rate. A positive
tracker error calls for a negative correction about world up.

## What should the knee and ankle agree on?

Imagine two dots painted on a rigid shin, one just below the knee
and the other just above the ankle. If the shin turns, both dots
ride through the same rotation. They can travel very different
distances. Swing the shin about a stationary knee and the lower dot
moves quickly while the upper dot barely moves. Spin it about the
line through the dots and neither dot has to move.

The trackers usually called knee and ankle in this discussion ride
on the **thigh and shin**. They straddle a joint. The wearer can flex
that joint. Neither equal rotation nor equal acceleration at the two
straps is required. What both segments can describe is the motion of
the **same knee center**. This is the useful part of nikki's intuition.

For a point fixed on a rigid segment, the acceleration at the modeled
joint follows from the acceleration at the sensor and the rotation of
the segment.

```text
a_joint = a_sensor + alpha x r + omega x (omega x r)
```

All vectors use the same frame and instant. Here `x` means cross product,
`r` points from the sensor to the joint in meters, `omega` is angular
velocity in rad/s, and `alpha` is angular acceleration in rad/s^2.
The two additions in m/s^2 account for speeding up the swing and
turning along an arc. Estimate this point from both sides with compatible
timing, filtering and gravity treatment. The difference is a test of
the proposed alignment. Simply integrating each acceleration gives
a change of velocity in m/s. Integrating a rotation rate gives an angle
for a fixed axis. There is no equality between those two areas.

A foot sensor, where present, offers a different pair at the ankle.
A shin sensor alone cannot tell whether the foot is fixed. Even a
stationary contact point can permit pivoting. The leg can twist, the
ankle can articulate and the shoe can slide. In the [earlier SHARK
kneel investigation](../../research/023041_HEADING_AND_STILLNESS_AUDIT_20261130.md),
shuffles and pivots defeated the assumption that a grounded shin had
zero angular rate.

### Why the type of joint matters

- An ideal hinge provides a second check. Both segments predict the same
  physical hinge axis, up to a consistent sign. With known local axes,
  its horizontal projection can constrain relative heading even during
  gentle motion. A vertical axis gives no such direction. Learning the
  axes from unknown mounting requires informative motion of its own.
  [Seel, Raisch and Schauer (2014)](https://www.mdpi.com/1424-8220/14/4/6891)
  describe joint-axis and position estimation for gait.
- A biological knee also twists and its effective center moves.
  [Jeon and Hong (2021)](https://pubmed.ncbi.nlm.nih.gov/33554884/)
  measured differences in tibial rotation during active and passive
  extension. [Ancillao and colleagues (2021)](https://pubmed.ncbi.nlm.nih.gov/34509901/)
  found substantial errors in knee-axis estimates from skin markers
  compared with fluoroscopy during gait in people with knee replacements.
  Neither experiment establishes a universal bend-angle cutoff for VR.
  SHARK's [restricted hinge trial](../../research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md)
  helped in selected motion but regressed in closed-loop replay.
- The spine can flex, bend sideways and twist. A person sitting diagonally
  can face a screen with the chest and pelvis pointing elsewhere.
  A model allowing all three rotations supplies no exact hinge equation
  inside the allowed range. Anatomical limits can exclude extreme poses.
  They usually leave many plausible small twists, especially in bed or
  in yoga. The model of a shared point along a flexible torso is itself
  approximate.

In their 2022 paper in *Control Engineering Practice*,
[Kok, Eckhoff, Weygers and Seel, Theorem 1](https://arxiv.org/pdf/2102.02675#page=8)
give a sufficient condition for observing **relative orientation**
without imposing a hinge. At a given instant it suffices that the joint
center's specific force (acceleration minus gravity) and the time
derivative of its acceleration be linearly independent in a common
navigation frame. This concerns the full relative rotation in their
rigid-segment model. Other conditions can also suffice.
SHARK can ask a narrower question when tilt is already known. It can
compare just the horizontal directions. The [Li and colleagues
preprint (2026)](https://arxiv.org/abs/2610.31156) also distinguishes
motion useful for relative orientation from motion useful for locating
sensors. It was submitted for review. Its dynamic lower-body study
leaves quiet VR heading unresolved.

## How much signal can a slow turn produce?

Suppose a tracker travels around a vertical chair axis at a radius
of 20 cm. At 2 deg/min, the angular speed is about 0.000582 rad/s.
In five minutes it travels nearly 3.5 cm, yet at constant speed its
inward acceleration is only

```text
r * omega^2 = 0.20 * (0.000582)^2 = 0.000000068 m/s^2.
```

There can be a stronger tangential pulse when the turn starts or stops.
That depends on how quickly the wearer changes speed. Slow a fixed turn
down by a factor of ten, including the start and stop, and both
acceleration terms fall by a factor of a hundred. The angle stays the
same. On the axis itself the lever vanishes. A sufficiently precise
independent position measurement off the axis could still see the arc.

A different calculation tells us whether *other* movement, such as a
fidget, can expose a heading error. With known tilt, a yaw error of
`d` radians turns a horizontal joint acceleration of magnitude `a_h`
through a chord of length `2 a_h sin(abs(d)/2)`. The table shows this
change for a 5 deg error.

| Horizontal acceleration | Change in predicted vector |
|---:|---:|
| 0 m/s^2 | 0 m/s^2 |
| 0.03 m/s^2 | 0.0026 m/s^2 |
| 0.40 m/s^2 | 0.0349 m/s^2 |
| 1.00 m/s^2 | 0.0872 m/s^2 |

Vertical acceleration alone is unchanged by yaw. A tilt error of
just 0.1 deg can leak about `9.81 sin(0.1 deg) = 0.017 m/s^2` of
gravity into the horizontal plane. This is an example of scale, with
no assumption that the actual leak is fixed or independent between
trackers. A moving strap or wrong lever arm can introduce an error
synchronized with the movement. Repeating it can reinforce the wrong
answer.

In three [sit and lie comparisons](03_MOVEMENT_AND_SHADOW.md),
median one-second acceleration magnitudes were about 0.017 to
0.046 m/s^2. Brief bursts could carry much more information than
minutes of quiet. The numbers in the table are examples of sensitivity.
No acceleration level alone guarantees a usable measurement. A moving
kneel can defeat a stillness test and also provide too little coherent
motion to locate the hip in the room.

## What fixes direction in the room?

### The hip and its neighbors

Suppose a movement supports a change of **-4 deg in HIP relative to
CHEST**. Each row below predicts exactly that difference.

| HIP correction change | CHEST correction change | HIP minus CHEST |
|---:|---:|---:|
| -4 deg | 0 deg | -4 deg |
| -3 deg | +1 deg | -4 deg |
| 0 deg | +4 deg | -4 deg |

A close match across the hip and waist could also mean that both need
the same correction. Testing HIP alone against a fixed WAIST can then
reject a useful change. A well-observed knee can still leave the
whole leg poorly tied to the pelvis.

For a fit using only differences `psi_i - psi_j`, adding the same angle
to every member of a connected group changes no measurement. Nine
trackers give at most eight independent differences at an instant.
Disconnected groups each retain their own free rotation. The same
ambiguity applies to a common slope in a fit using only differences
of slopes. A penalty can select one answer by assuming, for example,
that the average drift is zero. Such a choice introduces a prior.

This symmetry belongs to those **relative measurements**. A physical
rotation varying in time can also cause forces, angular rates and
optical displacements. The chair calculation explains when these
additional clues may be too small or ambiguous. A shared *constant*
heading offset and a real *turn* are different physical questions.

### Headset and controllers

The headset supplies a room-referenced position and orientation.
Turning the head moves the headset even if the chest is fixed.
SHARK estimates a point near the neck from the headset pose and
compares its motion with that predicted from the chest tracker.
An informative horizontal movement can tie the chest to the room
and, through other reliable links, the hip. A sideways glance supplies
no instruction to turn the chest. A rise, lean or step can help
wherever it occurs. Errors in the headset pivot, chest depth, clock
alignment, tracking or neck model weaken that link. Two static poses
may reveal directions while leaving the sensor-to-neck distance
unknown.

A tracked hand gives a position. With an estimated shoulder, upper-arm
direction and length, each candidate yaw predicts an elbow. Check
whether its distance to the hand fits the effective forearm and grip
length. Two mirror solutions can fit. A nearly vertical upper arm
barely moves its elbow when yaw changes. Varied bent-elbow motion
can discriminate between alternatives, provided the shoulder is
credible. [Laidig, Weygers and Seel (2022)](https://www.mdpi.com/1424-8220/22/24/9850)
studied a related two-axis elbow model with sensors on **both** arm
segments. SHARK's upper-arm tracker and hand controller supply
different measurements.

The shoulder moves relative to the chest, as [Ludewig and colleagues
(2009)](https://pubmed.ncbi.nlm.nih.gov/19181982/) measured directly
during arm elevation. At a 20 cm horizontal shoulder offset, a 5 deg
chest yaw error shifts the modeled shoulder by about 17 mm. A similar
shift in the shoulder can conceal the error. A good forearm fit alone
cannot certify chest yaw. Lying on a tracker can also change the
attachment. Gravity helps identify the likely loaded side but cannot
measure pressure. Per-arm confidence, the right to learn, and the
right to resume a previous command must stay separate. See [the
recorded arm and neck cases](03_MOVEMENT_AND_SHADOW.md).

A future independent direction could come from a stable local magnetic
field. [Wittmann, Lambercy and Gassert (2019)](https://www.mdpi.com/1424-8220/19/6/1312/pdf?version=1553764430#page=10)
used repeated returns to a designated rest pose. A differential hold
in an arbitrary chair would still need evidence that the local field
remained stable. A horizontal field rotation can preserve both magnitude
and dip.

## What a quiet tracker actually measures

At known physical rest, a changing reported orientation exposes a
residual error directly. SHARK receives **fused orientations**. Even
the rotation called raw on the server has already passed through the
tracker. The quiet test uses small changes in those rotations. It can
estimate the remaining vertical rate under a stillness assumption.
It cannot recover an unknown starting heading from rest alone.

Let `R` map the physical board axes into the room, `up` be the unit
world vertical, and `b` be an effective residual bias in board axes.
A useful local model in deg/min is

```text
g_board = R^T up
z = wearer rate about up + strap rate about up + g_board dot b + error
```

Here `z` is the measured vertical component of angular velocity. On a
general three-dimensional path its integral need not equal the change
of a projected facing angle. Near a vertical facing direction that
angle can be undefined. The vector `g_board` remains defined even
upside down and is unchanged by a room yaw offset.

- **A fixed board bias can reverse in the room.** With
  `b = (+2, -1, 0) deg/min`, an upright board whose second axis points
  up contributes -1 deg/min. Roll until its first axis points up and
  the contribution becomes +2. Five minutes upright can estimate the
  second component very well and teach us nothing about the first.
  A fit that fills an unseen component with zero must retain uncertainty
  there. To predict an angle, integrate the projection over the actual
  tilt history.
- **Even a fixed posture can have changing bias.** Temperature,
  motion-dependent sensor errors and onboard compensation can alter the
  residual. [Niu and colleagues (2013)](https://www.mdpi.com/1424-8220/13/9/12192)
  measured temperature dependence of multiple inertial sensor errors.
  [Laidig and Seel's VQF paper (2023), section 2.4 and Appendix C](https://arxiv.org/pdf/2203.17024#page=6)
  describes distinct rest and motion updates. [CEVA's BNO08X datasheet,
  section 3.1.3](https://www.ceva-ip.com/wp-content/uploads/BNO080_085-Datasheet.pdf#page=38)
  warns that slow turns about gravity can confuse zero-rate calibration.
  The recordings do not establish which firmware update occurred. A
  near-zero rate is evidence against continuing a particular prediction,
  subject to possible real motion. It does not time a firmware lock.
- **Peers can cancel a shared turn.** Their difference still contains
  real relative twist and both residual rates. If two boards keep a
  fixed relative orientation `C` mapping B to A, their bias difference
  is `g_A dot (b_A - C b_B)`. Even tilting that pair in every direction
  reveals at most three combinations of six coefficients. A separately
  justified rest interval or sufficiently varied relative configurations
  can add information.

### Why time and selection matter

A five-second block covers 1.25 cycles of 0.25 Hz breathing. It need
not cancel the breath. Keeping just the quietest part can repeatedly
retain one direction and discard the return. Uniform time integration
preserves the net scalar angle when the whole path is observed.
Changing the weights can suppress specific frequencies while favoring
one side of a real reversal. A wireless gap can hide that reversal.

For a shared rate `c(t)`, comparing two averages leaves a spurious
difference `sum((w_A - w_B) * c)` unless the normalized time weights
match or the mismatch happens to cancel. Compare the same instants,
holes and durations. Repeated packets add no independent observations.
A common mask can cancel shared motion on its retained times. It
does not reconstruct the missing motion. [Chapter 2](02_TRENDS_AND_FORECASTS.md)
shows a sign reversal when one window ended just 1.12 seconds earlier.

## What transfers from other fields?

The [December 14 feasibility study](../../research/SEATED_LYING_DRIFT_BGREF_AND_CROSS_DISCIPLINARY_STUDY_20261214.md)
explored these connections. Its initial recommendations preceded the
later replay and timing audits. The sources below establish methods
and their assumptions. The conclusions for SHARK are engineering
judgments based on those assumptions and the recorded studies.

| Origin | Useful idea and its limit here |
|---|---|
| ADCs and weak signals | [Analog Devices AN-1549](https://www.analog.com/en/resources/app-notes/an-1549.html) describes input dither. Noise before quantization can make the distribution of output codes informative. Adding noise to already recorded values cannot restore lost information. |
| Radar and estimation | [Rife and Boorstyn (1974)](https://ntrs.nasa.gov/citations/19740062423) derive bounds for a noisy single tone. A coherent history helps if the model remains valid. A peak in a slope histogram has a different noise distribution. A cutoff in dB alone establishes neither a constant false-alarm rate nor a physical ceiling. |
| Biomedical sensing | [Angelucci and Aliverti (2023)](https://pubmed.ncbi.nlm.nih.gov/36849621/) use multiple IMUs to estimate breathing rate. Breathing can itself be measurable. Filtering, spectral decomposition or adaptive cancellation still need a distinguishing feature to separate two slow contributions in the same channel. |
| Geodesy and clocks | [Langbein (2008)](https://pubs.usgs.gov/publication/70236956) studied temporal correlations in GPS time series. [NIST SP 1065](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1065.pdf#page=120) describes Allan and Hadamard variance. Compare stability across durations. A second difference of equally spaced rates cancels a linear ramp of either physical origin. |
| Navigation and redundant sensors | [Skog and colleagues (2010)](https://pubmed.ncbi.nlm.nih.gov/20667801/) evaluated foot-mounted zero-velocity detectors. [Trainotti, Giorgi and Guenther (2022)](https://elib.dlr.de/138651/) separated detecting a clock fault from identifying the clock. A detector can warn of disagreement without naming a faulty board. Limbs have independent motion that a rigid sensor array does not. |
| Sequential decisions | [Wald (1945)](https://doi.org/10.1214/aoms/1177731118) studied sequential tests and [Page (1954)](https://academic.oup.com/biomet/article-abstract/41/1-2/100/456627?login=false) cumulative evidence for change. Compare frozen predictions with new data. A few competing scores do not implement [Blom and Bar-Shalom's interacting multiple-model filter (1988)](https://research.tudelft.nl/en/publications/the-interacting-multiple-model-algorithm-for-systems-with-markovi/). Calibrate repeated decisions on whole sessions. |

For independent, equally noisy samples of a constant rate, the standard
error of the mean falls as `1/sqrt(N)`. Correlated measurements can
yield far less improvement. In the December 14 study's **assumed**
30-second covariance model the predicted uncertainty changed from
1.7050 to 1.7032 deg/min when sampling increased from 10 to 200 Hz.
That is a calculation for one noise model. It says little about
capturing fast bursts, packet timing or another wearer. A Cramer-Rao
bound depends on the observation model and parameter being estimated.
An empty set of forecasts after tightening a threshold measures
coverage under that rule.

## If drift doubles

A sustained 1 deg/min becomes 5 deg in five minutes. At 2 deg/min the
same interval produces 10 deg. With unchanged uncertainty the signal
amplitude doubles, a gain of about 6 dB. Double the noise amplitude as
well and that advantage disappears. A random rate change, a step
after sitting down and a smooth warm-up curve can have the same total
error and require different predictions. Doubling a common error leaves
every purely relative angle unchanged.

There is **no demonstrated universal biological floor** in deg/min.
Performance depends on the motion, board axis, time horizon and
measurements available. A replay starting with unknown strap positions
tests geometry learning. It supplies no evidence about a physically
cold chip. A valid comparison doubles a known injected component while
preserving real motion, then checks the result against ordinary SHARK
on the same motion. Actual cold devices need independent measurements.

For the observer, keep three questions separate. How well was the
earlier heading measured? How consistently did those readings support
a rate? What evidence says it still applies now? Date each estimate
to the motion it describes and use it only after receipt. A five-minute
history cannot yet contain the next walk. The offline reference can
use that walk, so a smooth line through an unobserved sit remains an
inference. A blocked or unfinished command supplies no new measurement.

[Chapter 4](04_OBSERVER_AND_TESTS.md) turns these limits into a
controlled comparison. Accounting can tell us exactly how much extra
angle the observer contributed to the heading command. Only evidence
about the motion can tell us whether those degrees helped.
