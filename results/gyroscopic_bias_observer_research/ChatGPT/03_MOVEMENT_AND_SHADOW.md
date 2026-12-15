# 3. What moved, what held, and what the next observation could tell us

[Overview](README.md) | [Physics](01_PHYSICS.md) | [Forecast experiments](02_TRENDS_AND_FORECASTS.md) | [Observer and tests](04_OBSERVER_AND_TESTS.md)

**Two different opportunities came out of the HIP graph.** For a moving
kneel, a better-timed correction *before* kneeling could reduce the error
carried in. For a quiet sit, fresh measurements may tell us to stop adding
a previously useful correction. The second idea has the cleaner experiment.
It would have done little for the two kneels that prompted it.

- **HIP** - [comparing versions](#1-why-the-curves-really-could-coincide), [two kneels](#2-a-timeline-of-the-two-kneels), [alternative corrections](#3-three-different-ways-to-reduce-that-endpoint-error).
- **Silent tests** - [A. New motion](#4-channel-a-can-motion-during-the-next-gap-verify-the-rate), [B. Quiet rate](#5-channel-b-is-an-existing-quiet-correction-still-supported), [C. Previous episode](#6-channel-c-does-a-previous-success-authorize-the-next-gap).
- **Other sources of error** - [chest motion](#7-a-useful-chest-measurement-can-still-fail-to-reach-the-avatar), [neck geometry](#8-why-the-chest-to-neck-offset-mattered), [lying arms](#9-lying-arms-show-why-memory-and-permission-must-be-separate).
- [Decision and confidence](#10-decision-and-confidence)

The comparison point is 15 December 2026, server `bf8715616` and SHARK
`e538b0d`, including studies of earlier versions and isolated prototypes.
All numbers below are from prior work. No new replay was run for this volume.

## 1. Why the curves really could coincide

In the Viewer, Equalize at zero (Eq0) initializes from the offline solution
including attachment, alignment and, for this comparison, canonical body
dimensions. Use one world-up sign convention. If `a` is the correction
applied and `q` is the correction estimated by the offline reference, the
plotted signed disagreement is `wrap(a - q)`. Wrapping takes the shortest
angle. Here Stock applied zero. Subtracting Stock's curve from SHARK's
and wrapping again therefore reveals `a`. It cannot reveal how much the
real hip board turned. A positive residual drift of 1 degree per minute
(dpm) calls for a *negative* correction of 1 dpm.

On the 30 November capture `023041`, compare `34571a31c`, intermediate
`e9be2e054`, and the three shipped stages `337fab45a`, `0572efe2f`,
`bf8715616` using the same Viewer seed. Across **78,502 native frames at
1989.91-2478.43 s**, HIP agreed within 0.000002 deg. The signed difference
from the reference went from about +2.22 to +1.28 deg. The largest value,
+8.42 deg at 2222.76 s, was upright between kneels.

nikki expected a small change in a continuous estimator to propagate.
The early history shows exactly that tendency, followed by its limits.
Internal rate estimates differed by 215 s. Applied corrections first differed
around 705 s, by at most 0.075 deg near 707 s. A yaw reset at 1150.03 s
erased the remaining angular difference. Learned board bias can survive
that reset. The old projected rate reached zero before the selected interval.
Neither version applied seated HIP compensation there. The upright HIP solver
was unchanged. Thus a real earlier change and a matching late trajectory
are compatible.

### What the tests could see

- The historical HIP yaw score included 22,029 of those 78,502 frames.
  All 40,265 knee frames inside the selection had zero reference yaw
  observation score. So did the upright peak, despite a reported 5.47 deg
  uncertainty. The kneel checks E918/E920 measured movement during HOLD.
  A perfectly still correction can inherit an error. The separate seated
  comparison selected chair or lying episodes. There was no new HIP
  regression to catch in this interval, but these tests could miss one.
- Whole-clip Eq0 HIP had 213,328 scored frames of 430,327. The scored mean
  absolute error (MAE) changed from 2.1185 to 2.1150 deg. A smaller peak in
  the score than on the graph follows directly from masking. Report both
  valid and scored time. Zero immediate support also need not mean zero
  physical signal. Later attachment fitting can still use physical samples.
- The Viewer supplied reference dimensions. Some other Eq0 paths at this
  revision omitted the override, giving 4.810 vs 5.397 deg HIP MAE in the
  selected window (waist length about 0.275 vs 0.195 m). On `062454` the
  same server binary with different runner/seed geometry changed right
  upper-arm scored p95 from 5.23 to 10.40 deg. Compare matched inputs before
  attributing a change to the estimator.
- Keep Normal acquisition and Eq0 divergence separate. On `065729` WAIST
  at 200-620 s, the same change from +1.55 to +6.84 deg of applied motion
  cut valid-time MAE from 3.43 to 1.56 deg in Normal and raised it from
  0.43 to 1.90 in Eq0. Entry errors were -2.05 and +1.06 respectively.
  Only 15.90 of 419.90 valid seconds were scored. The trade-off persisted
  into the next minute. On `004611` WAIST at 420-660 s, 10.08 deg of the
  apparent improvement was present at entry.
- All 42 recordings in the frozen set had some annotation, 29 continuous
  activity timelines. The later 43-recording comparisons and smaller
  diagnostic sets have different denominators. A walking label can include
  the rise itself. None of the reviewed examples firmly established a clean
  stand followed immediately by stillness without intervening steps.

## 2. A timeline of the two kneels

Here is the native replay in the Viewer convention. Times of posture
labels, actuator permission and filtered seated mode differ. The first
cursor and the first part of the kneel precede the requested plot interval.

| Recording seconds | What was actually available or applied |
|---|---|
| 1985.93 | Stock error +19.53, applied -17.36, SHARK error +2.17 deg. |
| 1986.537 | A fast target near -18.23 received about 0.036 s of motion, delivering -0.0037 deg. |
| 1988.41-2121.49 | First kneel. Applied stayed near -17.37. The reference changed by -2.60. Error rose +2.20 to +4.80. A background result representing 1979.758 arrived at 1995.507, too late to move before kneeling. |
| 2122-2222 | 99.60 upright seconds, no accepted fast HIP result and no direct background publication. Two interpolated results delivered -0.335 in 6.48 s. |
| 2222.76 | Peak. Applied -17.70 vs reference -26.12. At 2222.766 motion and gaze allowed progress toward -19.87. |
| 2265.505 | Direct result 151, angle -27.27 and reported sigma 3.76 deg. Represented 2249.759, data through 2264.989. |
| 2265.731-2280.505 | First usable fused target -25.65 from applied -19.43. Seven bursts delivered -2.36 deg. |
| 2280.505-2286.749 | Result 152 replaced 151 with a bridged estimate of -27.58. Three bursts delivered another -1.10 deg. |
| 2286.722 | Fused target -26.341, applied -22.874, reference -26.204. Remaining requested move -3.467 deg. |
| 2286.743-2288.134 | Last move, loss of upright permission at 2286.749, then seated mode retired commands through 152. |
| 2287.63-2406.36 | Second kneel. Applied held at -22.885. Error rose +3.32 to +6.49 as reference changed by -3.17. |
| 2460.507-2478.43 | First resumed HIP move on direct result 164 toward -28.92, then a later fast fit. Applied reached -29.10, error about +1.28. |

**3.47 deg remaining in a command and 3.32 deg disagreement on entry are
different quantities.** About half of the 6.49 deg endpoint difference
already existed. The rest is change against the shared reference while
holding. The similar slopes themselves are partly a property of that
reference. On interiors 1993-2111 and 2295-2400 s, the initial offline
heading fit implied +0.72 and +1.91 dpm of apparent drift. The subsequent
attachment refinement brought these to +1.34 and +1.56 dpm. Neither is an
independent measurement of gyro bias.

The HIP up component had a median of 0.998 in both kneels. HIP angular
speed medians were 6.68 and 5.40 deg/s, RMS 12.89 and 11.67. Of 3,076
and 2,844 overlapping fresh five-second windows, only 0 and 61 passed
even the transverse and short vertical speed screens. All 61 clustered
at 2340.31-2348.07. Admission also depends on timing, acceleration, gaps
and other vetoes. A stable pose label does not mean the board was still.

### Where did the time go?

The background estimator places information on half-second grid points.
A direct publication requires support at the represented point. A bridge
can draw on observations within 20 cells either way given acceptable
posture and uncertainty. All these points are in data already received
by solve time. The background publications 142-150 lacked accepted room
information at the center. Some had useful nearby observations. For 152
the center supported CHEST alone, with nine nearby HIP cells. Its
permission superseded 151.

Of 28 fast results in 2122-2222 s, 20 fell below 0.20 m/s^2 mean horizontal
chest excitation. Eight lacked a reliable path through the body to the room.
At 2151.036 the HIP-WAIST link scored 182 information units but WAIST-CHEST
134 and HIP-CHEST 158, below the 180 edge criterion. The direct link later
scored 171 at 2266.540 and 235 at 2270.037. These are estimator choices.
They do not prove a physical absence of information.

The final 21.244 s from receipt of 151 split into five parts.

| First blocking reason or permission | Seconds |
|---|---:|
| HIP path recovery after ages above 50 ms | 0.226 |
| Head versus corrected chest angle beyond 18 deg | 10.027 |
| Clear angle but still in the 0.40 s release delay | 4.072 |
| Direct command permitted | 4.717 |
| Bridge permitted | 2.202 |

All 1,117 permitted updates moved at -0.50 deg/s. The speed increase uses
the *fused* remaining angle relative to uncertainty. Its ratio reached
1.657, below the start of the ramp at 2. Using the raw direct angle would
suggest a different answer. At 2281.004 the target read as applied, with
48 ms left on the display timer. The bridge resumed at 2281.056. The
online and display gaze flags disagreed for 2.66 s. Finally right thigh
up fell from 0.6511 to 0.6435, crossing 0.65. The alternate single-leg
support conditions failed too. The HIP and chest themselves stayed up.
The halt in correction followed the controller policy. No unused authorized
tick was found in that interval.

The 1 Hz archive used by several studies marked a new fast estimate by a
strap revision. Multiple solves share one such revision. During 1900-2287 s
the archive marked 18 new results and 5 accepted HIP observations. Logging
actual samples and receipts found 71 and 20. A cycle-end snapshot could
also precede receipt. The applied and target fields still matched Viewer
within 0.000003 deg in the main window. **An accurate output trace can
have an inaccurate measurement history.** For replication, the native
replay used frame-zero initialization, warm straps, 21 canonical offsets,
seated and lying enabled, and 0.5 s deterministic replay latency. Real
wall-clock delivery can vary.

## 3. Three different ways to reduce that endpoint error

**Forecast forward.** In a retrospective calculation, keep distinct
pre-slew commands from the previous 600 s in one reset epoch, newest first,
at least 32 s apart. Take the median pair slope for separations of at least
60 s. This gave -1.07 and -0.84 dpm, predicting -2.37 and -1.65 deg.
[Chapter 2](02_TRENDS_AND_FORECASTS.md) compares alternatives on
other recordings.

| Endpoint calculation in degrees | First kneel | Second kneel |
|---|---:|---:|
| Held as recorded | +4.80 | +6.49 |
| Add only that forecast | +2.43 | +4.84 |
| Complete only earlier target | +3.94 | +3.04 |
| Do both | +1.57 | +1.38 |

With only 300 s of history the second forecast instead gave -6.56 deg.
It nearly erased the entire error by accidentally absorbing the entry
offset too. Adding the earlier correction then overshot by 3.52 deg.
Score the predicted *change* separately even when the endpoint looks ideal.

**Complete the last request during HOLD.** In a separate comparison
across eight nikki recordings, moving at 0.5 deg/s to the pre-hold target
changed hard-hold gap MAE from 4.824 to 4.827 deg, with a 3.14 deg loss
on `065729` CHEST. Remembering the last direct estimate within 60 s with
at least 2 deg left gave 4.863, with a 4.01 deg loss on `230708` left shin.
A direct estimate can be stale, superseded or blocked for good reason.
A favorable comparison on one wearer or one joint cannot lift those limits.

**Deliver earlier while permitted.** Hold the observed permissions and
commands fixed and recalculate only already authorized steps with full
strap weight and sigma at most 4 deg. Raising the cap to at least 1 deg/s
for direct results changed second-kneel exit from +6.49 to +4.25.
The 2.24 deg advantage dwindled to 0.13 by 2478.43 s as ordinary correction
resumed. The same rule worsened `231106` CHEST by 0.27 deg at cutoff.
Doubling existing qualifying speeds there worsened HIP by 1.84 deg.
Shortening only the release delay for a recently used, otherwise unchanged
direct command bought just 0.685 s or 0.34 deg on `023041`.

A wider 13-capture survey found only 21 of 275 hard holds entering with
at least 2 deg left from a recent direct result. Twelve were gaze blocked
and only three were classified as unblocked speed bottlenecks. At the
second kneel, a larger HIP move looked favorable while allowing the CHEST
move risked about 2.4 deg of additional disagreement. This leaves an
interesting local timing question. No general speed increase, gaze bypass
or change to the background cadence follows. These alternatives were
calculated on saved decisions. A changed trajectory could affect later
agreement, clipping and authority.

## 4. Channel A. Can motion during the next gap verify the rate?

nikki's proposal was to keep an earlier rate as a silent hypothesis. In
a new episode, predict the same starting angle under zero, the earlier
rate and its opposite. Leave the avatar alone. Ask which hypothesis better
explains fresh physical data. Measuring whether one's own corrected line
looks flatter would be circular.

### A relative test on the second kneel

The old archive gave fast and background HIP correction rates of -1.17
and -2.19 dpm across the first kneel **and surrounding activity**. On the
new matched trace, fast samples representing 1948.01 and 2277.01 s gave
-1.23. Background knots 1979.76 and 2249.76 gave -2.14. But the first
knot used some kneeling data. Taking the last direct result actually
received before the first kneel (representing 1934.76) gave -1.88 HIP
and +0.52 CHEST, hence **-2.40 dpm HIP minus CHEST**. The different
observers share sensors and can reuse data.

The separate signal analysis used only earlier geometry and raw
recorded motion to evaluate the hypothesis. For each sensor reconstruct
the acceleration of the same joint by adding the second time derivative
of the rotated tracker-to-joint vector to the measured linear acceleration.
Fit pair-specific effective vectors on the first 300 s (60 on `232252`),
using vertical closure and alternating ten-second horizontal phase fits
with a shared 3D vector fit. Freeze them. A flexible torso can still
violate that model.

Use the latest frame on a 200 Hz grid. Check freshness for rotation and
acceleration, hold inputs through missing measurements and exclude the
following second. Compare strict rejection of long repeats with accepting
repeated zero accelerations where other checks pass. The recording does
not explain all zeros. Filter matrix elements and acceleration alike
(six causal first-order poles at 4 Hz in this diagnostic), form aligned
second differences and sample at 50 Hz. This filter differs from the
server. For the headset link reconstruct the optical neck pivot first.

Represent horizontal vectors as `x - i*z`. In each second sum
`peer * conjugate(HIP)` into `z_j`. For trial relative correction rate
`h` in dpm and elapsed midpoint `t_j` in seconds compare

    C(h) = magnitude(sum_j z_j * exp(-i*pi*h*t_j/10800))
    improvement = (C(h) - C(0)) / sum_j magnitude(z_j)

The magnitude allows an unknown constant entry phase. Two separated
bursts can discriminate a rate. A single instantaneous burst cannot.
A positive score is evidence about relative fit under this model.
It has no calibrated probability interpretation. The parallel 50 Hz
check used a fixed energy denominator and agreed on the main sign.

- In 2295-2400 s the strict first and last thirds indicated -5.82 deg
  alignment change vs -3.22 predicted between their weighted times.
  Including zeros gave -4.94 vs -3.16. Over the full 105 s the prediction
  was -4.20 relative vs -4.05 on the offline curve, a different comparison.
  Twice the predicted slope also beat holding in the physical fit. The
  model difference was only 0.0085 m/s^2 RMS against 0.148 RMS mismatch
  under hold.
- Much of the preference arrived around 2397-2398 s. The sign at 2325 s
  changed with the zero policy. Omitting 2383-2398 could reverse the
  matched result. Neither thigh socket gave robust confirmation of
  the larger HIP-only change. The waist and chest links reuse sensors.
- Add +1.88 dpm to every body prediction and HIP now holds while CHEST
  gets +2.40. Every body pair fits equally well. The optical comparison
  favored holding HIP at 2385 s under the inclusive mask, then favored
  the original split at 2400 s. This is precisely where a room anchor
  could help and where neck geometry, time and contact matter.
- Signed perturbations of both rotation and acceleration on the real
  signal shifted the score curve as expected. After removing the known
  differential shift the residual change was within 2.7 millionths
  on five probes. That verifies sensitivity to the added component.
  The original underlying bias remains unknown.

Across six recordings from one wearer, nine HIP-CHEST pairs in five
recordings qualified. Require at least 15 sampled seconds of seated mode
without pause or headset removal in one reset epoch. Use direct background
results bracketing the previous episode, both received before the new
one and both trackers supported at the same instants. Score interiors
six seconds after entry to eight before exit, capped at five minutes,
with the two specified kneel interiors. All nine predictions were negative.

| Retrospective choice | Votes for change | Mean absolute change error vs reference, deg | Gains / losses above 1 deg |
|---|---:|---:|---:|
| Hold | 0 | 1.55 | - |
| Always predict | 9 | 1.75 | - |
| Positive score, strict | 7 | 1.75 | 2 / 3 |
| Positive score, include zeros | 5 | 1.31 | 2 / 1 |

Remove `023041` and 0.80 deg holding becomes 1.92 or 1.36.
On `031027` at 888-1067 s a strong vote favored -4.03 vs -0.16 deg
reference change. Extending to 1075 reversed the vote. The table credits
a whole interval using its eventual score. A causal observer could only
act after receiving enough evidence.

### A broader test of one tracker at a time

Gemini's parallel study used 13 canonical Eq0 recordings (6.21 hours).
The eight 9-tracker ICM-45686 recordings were `023041`, `031027`,
`062454`, `065729`, `134932`, `230708`, `231106`, `232252`.
The other five were BNO085 captures, `060210-01/02/03` for user1 and
`000218`, `001549` for user2. The analysis used active body and leg
slots, excluding mirrored and absent channels. A tracker gap, a seated
tracker episode and a gap between accepted anchors select different
intervals. Counts across A, B and C cannot be added.

For 1,071 tracker gaps of at least 15 s, the study compared an added
constant correction slope, zero and the reverse. Its diagnostic
`H_TRUE` fitted a line through the origin to the change in offline angle
*within the gap*. It therefore asked whether the physical score would
even favor a hindsight slope. The test summed mismatch across adjacent
joints with squared or robust Cauchy costs. A normalized cost reduction
scaled by sample count divided by 50 served as a likelihood score.
The effective sample count is an assumption.

| Robust comparison | Hindsight slope wins | Hold wins | Reverse wins |
|---|---:|---:|---:|
| All 1,071, recorded neighbors | 55.7% | 15.0% | 29.2% |
| 140 with at least 3 deg reference change, recorded neighbors | 53.6% | 36.4% | 10.0% |
| Same 140, neighbors set to reference | 75.0% | 17.9% | 7.1% |
| Same 140, also cancel target entry error | 76.4% | 21.4% | 2.1% |

The large-change subset used future data. These diagnostic comparisons
cannot establish a live false-alarm rate. In 1955-2265 s HIP and
WAIST reference changes were -9.91 and -8.70 deg. Changing only HIP
spoiled their agreement. Giving the neighbor its reference angle reversed
the verdict. This wider window includes recovery and is distinct from
the first kneel. Elsewhere entry error or cushion deformation can make
the opposite slope look better. The two A studies are compatible. One
profiles out constant phase on individual links and compares **differences**
of predicted rates. The other changes one tracker against its neighbors.

In three sitting/lying examples 78-83% of seconds fell below 0.15 m/s^2,
with medians 0.017-0.046. Brief movements dominated the comparison.
The headset-to-chest link alone favored the hindsight slope in 17 of 20
large-change chest cases and the reverse in none. Across all 169 chest
gaps the reverse won 23.1%, or 1.2% with a margin above 1. The optical
headset can supply room information, subject to tracking, pivot and timing
errors. It is not a fixed extension of the chest.

As a selector of prior weighted slopes, requiring a score margin above
1 reduced 34 candidates to 18. Duration-weighted disagreement was 3.775
deg for the control, 3.681 ungated and 3.761 gated. A wrong-direction
`031027` WAIST candidate still passed at +40.1, costing 2.25 deg.
Like the first A table, this used the whole gap to choose its trajectory.
Keep a joint, headset-anchored estimate of total angle during informative
bursts as a separate question.

## 5. Channel B. Is an existing quiet correction still supported?

This is the most useful **observer experiment**. The criterion for leaving
an existing correction alone differs from the criterion for starting a
new one. When fresh blocks disagree with a quiet rate, compare reducing
*future increments* with continuing the ordinary controller. When a new
anchor-based prediction has no authority, let it wait for affirmative
evidence. Neither decision says how much accumulated angle to unwind.

### What was actually measured

The 13-recording study has 316 seated-mode tracker bouts covering 66,390
slot-seconds, many simultaneous. Each bout lasted at least 15 s in one
reset count without a pause and had at least 15 valid one-second rows.
Weighted MAE below averages each bout's mean absolute wrapped disagreement
over fresh, globally valid samples, weighted by bout duration. These
are proxy scores including weakly observed times. The control called
`LIVE` is the recorded ordinary Eq0 replay. `HOLD` here means a separate
replay with seated correction disabled. Other heading corrections still
operate and entry states can differ.

The server normally derives a vertical rate from changes in fused
orientation. A real slow turn and a residual sensor rate can look alike.
The study had 1 Hz summaries of angular motion, projected seated estimate,
applied seated angle and admitted block count. Its blocks are **proxies**.

1. Search five consecutive rows. Accept if all rows are fresh and valid
   with transverse RMS at most 1.2 deg/s and vertical RMS at most 0.9 deg/s,
   **or** if the live admission count increased anywhere in those rows.
   Require absolute mean vertical rate at most 18 dpm. Advance five rows
   on success, one on failure. This does not reproduce the exact staggered
   40 ms support, 200 ms vertical screen, paired admissions or other vetoes.
2. Compare the mean vertical rate `y` with the mean projected prediction
   `r` over those rows. For ordinary seated correction this can include an
   estimate already updated by the data being scored. Freeze the prediction
   **before** the next observation in a prospective test. For a new 3D
   hypothesis freeze the fitted vector at entry, projecting it on the
   changing vertical in board coordinates.
3. For each candidate mean `m` use the Student-t score with four degrees
   of freedom, dropping common constants,

       L(m) = -2.5 * log(1 + ((y - m)/s)^2 / 4)

   The study chose scale `s = 2` dpm for torso and 1 for legs. It skipped
   updates below 0.30 dpm predicted magnitude. On windows reconstructed
   around admission markers with near-zero local reference rates,
   scaled median absolute deviations were 4.12 dpm for chest, 1.76 for
   hip and 0.45 for left thigh. Chest p90 absolute residual was 8.56 dpm.
   Heavy tails motivate a robust score. These scales and thresholds have
   no calibrated hardware-wide significance.
4. The three-way trial started enabled. Set `d = max(L(0), L(-r)) - L(r)`.
   Accumulate evidence against the rate as `max(0, previous + d)` and
   for it as `max(0, previous - d)` in separate sums. Suppress at 2,
   restore at 3. Its opponent can switch each block and support from
   before suppression can survive into restoration. Explicitly compare
   against two fixed rivals and demand fresh evidence before restarting.
   The simpler two-way K2 and K3 used only zero as rival, thresholds 2
   or 3 and restoration one higher.
5. The separate confirm-first branch started disabled, accumulated
   `L(r) - L(0)` to 2 and revoked on the reverse contrast at 2.5. In
   the detailed 46-bout calculation this was **two-way**, despite a
   three-way description in the summary. A three-state probability
   model using zero, predicted and opposite was another comparator.

The saved calculation changed the ordinary angle by subtracting the
cumulative withheld fraction of recorded seated increments within each
bout. It assigned a block's decision from the last row of that block,
potentially changing the increment ending there. New 3D carry was instead
subtracted as integrated drift from the seated-disabled trajectory.
The comparison never recomputed later live estimates, ownership or
feedback after those changes. It restarted at each bout. A prospective
test must begin with the next increment and trace through reacquisition.

### Detection and correction are separate outcomes

For the detailed review, select at least 30 rows with projected magnitude
at least 0.35 dpm, then take the span from first to last such row (possibly
interrupted). Compare with the negative endpoint slope of the offline
correction over that span. Restart the latency calculation at that
selection's first active row. Full-bout error uses the whole episode.
The labels below describe apparent rates. The firmware rest flag and
internal bias update time were unavailable.

- **Near-zero reference rate** (magnitude at most 0.35 dpm, four or
  more proxy blocks). Three-way suppression triggered in 4 of 10,
  at 11, 39, 87 and 132 s. Median **63 s among those four**. K2 triggered
  in 3 of 10 with 87 s median. The six three-way misses matter. The
  3,600 s in the ordinary estimator is a forgetting time constant for
  information. Detection latency for the baseline was never measured.
  Fresh observations,
  shrinkage, validity and age can alter output much sooner. No speedup
  factor or firmware-lock detection rate follows.
- **Opposite sign** (reference magnitude at least 0.60 dpm, at least
  four blocks). Three-way suppression triggered in two of three, at
  29 and 43 s. The respective full-bout errors moved from 2.91 to 2.80
  and 5.00 to 4.92 deg. Trigger time alone overstates the benefit.
- **Same sign** (reference magnitude at least 0.80 dpm). Of 12 cases,
  six had at least four blocks. None of those six fell **below** mean
  block weight 0.5 under the three-way rule. One, `230708` right shin
  around 5325 s, reached exactly 0.50 and worsened from 14.71 to
  15.33 deg. The phrase "zero false kills" misses this cost.
  Confirm-first on the existing correction fell below that threshold
  in four of six. On `232252` WAIST, four blocks supported an ordinary
  gain from 6.93 HOLD to 4.71 LIVE. Waiting to confirm yielded 6.36.

### Controls and the evidence behind the headline

| Existing rate, all 316 bouts | Duration-weighted MAE, deg | Equal-bout MAE | Worst bout increase vs LIVE |
|---|---:|---:|---:|
| HOLD | 4.856 | 3.546 | 4.744 |
| LIVE | 4.835 | 3.543 | 0 |
| Two-way K2 | 4.799 | 3.539 | 0.407 |
| Two-way K3 | 4.801 | 3.538 | 0.021 |
| Three-state probability weight | 4.815 | 3.538 | 0.914 |
| Confirm before allowing existing rate | 4.836 | 3.542 | 1.655 |

On `031027` left thigh the three-way rule reduced 7.39 to 5.78 deg,
still behind HOLD at 4.05. On `230708` left thigh around 952 s an
11 s detection worsened 1.56 to 1.80. Across the 33 nikki bouts with
mean absolute seated estimate at least 0.2 dpm, LIVE was 4.855, K2
4.876 and K3 4.851. Small gains change with weighting and selection.
The two other wearers had zero active seated rate seconds in these
traces. Unchanged results there are abstentions. The moving HIP kneels
had no useful quiet-rate intervention either.

The loose 3D candidate used at least two past spans of 15 s or longer,
a 2.5 dpm prior scale, three robust fitting passes, projected magnitude
at least 0.45 dpm, directional ratio at least 1.2 and no deletion check.
Projection was clipped to +/-8 dpm. See [the forecast comparison](02_TRENDS_AND_FORECASTS.md)
for why nominal signal-to-noise ratios require controls. This fit used
the archived observation flags, dated the background angle by the trace
row, and allowed historical span differences across reset counts without
an explicit frame conversion. Those risks also apply to Channel C.

| 46 eligible loose-prior bouts, 8,878 slot-s | Weighted MAE, deg | Equal-bout MAE | Worst increase vs HOLD |
|---|---:|---:|---:|
| HOLD | 5.807 | 4.091 | 0 |
| LIVE | 5.115 | 4.032 | 0.459 |
| Loose prediction always on | 9.008 | 4.357 | 17.802 |
| Start enabled, three-way suppression | 4.072 | 3.701 | 2.488 |
| Three-state probability weight | 3.841 | 3.681 | 1.301 |
| Confirm first | 4.273 | 3.859 | 0.485 |

A long `230708` left-thigh sit was reported at 10.39 LIVE vs 3.89 deg
with confirmation. An unconfirmed prediction took `031027` right shin
from 8.62 HOLD to 26.42 deg. Those cases justify controls for both
missed corrections and false starts.

**What remains unverified.** Gemini's synthesis also reports 4.795 deg
for three-way suppression, 4.678 for loose confirmed carry alone and
4.693 combined vs 4.835 LIVE across all 316. The retained aggregate
calculation covers two-way suppression and a stricter 3D fit. The
detailed calculation supplies three-way episode examples and the loose
subset. They do not establish the combined selection and ownership rules
row by row. The reported all-bout maximum of +0.348 vs HOLD and the
subset's +0.485 cannot describe the same maximum on unchanged rows
under an identical policy. Check variant, eligible rows and denominator
before combining them. The reported all-bout loose-carry maximum vs
**LIVE** was +4.74. Zero losses over 1 deg against HOLD in the subset
does not establish zero harm against ordinary SHARK.

## 6. Channel C. Does a previous success authorize the next gap?

Use consecutive high-quality anchors within one reset count, at least
15 s apart, no pause and at least ten valid rows. Background required
a new direct result with sigma at most 3.5 deg and matching reset count.
Otherwise a new accepted fast observation needed information at least
180 and no posture pause. A closing anchor supplies a noisy estimate
of the previous change. Unlock a later forecast when that estimate has
magnitude at least 2 deg, agrees in sign and differs from prediction
by less than 75% of that magnitude. Revoke on a miss, including a large
overprediction on a small observed change.

Across 659 gaps (585 nikki, 26 user1, 48 user2), a 3D rule requiring
directional ratio 2 and stability under dropping each span acted 24
times without prior confirmation. Five gaps gained and two lost over
1 deg vs HOLD. Requiring a previous hit and retaining permission across
reset counts cut this to 16, three gains and no such losses. Clearing
permission on a reset left 13. Only `023041` and `232252` supplied the
16 calls. The equal-gap MAE rounded to 1.88 deg, also 1.88 for LIVE and
1.90 for HOLD. Each non-call used HOLD in this calculation.

On HIP a missing eligible first prediction could block the useful second
one. On WAIST the first useful prediction had to be sacrificed to arm
the next. Looser priors allowed a 2.29 deg loss on `031027` WAIST and
two-point variants lost over 6 deg on `231106` despite prior success.
The gate also used gaps whose eventual length and closing anchor are
known in retrospect. Past success is worth recording as calibration data.
It gives little basis for automatic continuation here.

## 7. A useful chest measurement can still fail to reach the avatar

nikki's stand-up example generalizes to a lean, step or any motion that
constrains heading. The headset's optical neck pivot and the chest sensor
can see related horizontal acceleration while head and body face different
directions. Purely vertical motion contributes no such direction.
The question is whether keeping the current angle becomes implausible.

An early diagnostic on ten selected rises saw chest disagreement of 2.60
deg with cold geometry, 1.37 with a vertical-only prefit and 0.55 with
offline geometry. This measured the isolated observation. A subsequent
prototype replaced the whole lever fit and changed weighting and lock
rules. Its vertical equation was invariant to yaw, but omitted chest and
neck motion could still correlate with pitch. Vertical residuals were
4.4 and 7.8 times the modeled rigid terms on two clips. The first lever
variant alone reproduced nine flagged Normal slot regressions in seven
recordings. A revised 3D version combined with the new motion path still
had five flagged slots. Neither comparison isolated the motion path
alone against unchanged Phase 3.

The discarded motion prototype could lose a pending vote on seated exit.
It rebuilt a room-connection mask, cleared it during transition, then
consumed the vote without setting a usable target. It could also reject
a large return toward zero because its test used the absolute fitted angle
instead of the distance from the held angle. Its roll screen would likely
exclude both good and bad opportunities. Standard replay omitted immediate
dispatch. These are specific limitations of that prototype. Their real
frequency was not established.

### Can a competing angle explain the same motion?

A separate rolling two-second analysis examined 25,601 scheduled
endpoints across nine recordings. Of 25,405 valid endpoints, 779 had
energetic correlated motion, 566 survived head-speed and impact screens
and 330 survived vertical consistency. Windows overlapped by 90%.
At 71 of 330 cold estimates differed from the reference by over 5 deg.

| End time on 031027 | Held | Motion vote | Reference | Correlation | Best / held unexplained horizontal motion, mm RMS |
|---|---:|---:|---:|---:|---:|
| 2833.003 | +20.41 | -3.75 | -3.18 | 0.978 | 7.34 / 21.85 |
| 1092.402 | +20.89 | +13.45 | +24.92 | 0.992 | 3.75 / 4.10 |

Both reference values were bridged. At 2833 s, seated mode ended 1.23 s
later. The first sampled baseline move was 20.61 s later. How much time
could actually be saved remains unknown. With only a two-second vote
lifetime and 3 deg/s ceiling the prototype could deliver at most 2.32 deg
after that release without another vote. At 1092 s stronger correlation
pointed the wrong way. On a third movement at 821 s a partial positive
move helped while the full move worsened disagreement from 2.30 to
5.32 deg.

To reproduce the displacement comparison, form the filtered optical
pivot path and the twice integrated filtered chest acceleration plus the
rotated lever over this short window. Remove constant, linear and quadratic
terms from both horizontal paths to allow unknown position, velocity
and constant acceleration error. For residual paths `a,b` set
`z = mean(a * conjugate(b))`. The least RMS mismatch squared at angle
`theta` is the minimum squared mismatch plus
`4 * magnitude(z) * sin((theta - arg(z))/2)^2` (radians). The minimizing
angle need not equal the acceleration vote. Both use the same inputs.

An illustrative 10 mm RMS allowance excluded the held angle at 2833 s
but included it at 1092 s. A 22 mm allowance admitted both. Changing
the allowed tilt error could also re-admit hold. There is no verified
universal budget. Measure actual board and thorax orientation separately,
freeze earlier geometry, and compare a real vote with a hold-valued vote
on the same dispatch schedule. Include head turns, rolls, failed rises,
immediate stops and walking. Log receipt, permission and motion separately.

## 8. Why the chest-to-neck offset mattered

A rotating chest swings a tracker through space. Averaging cannot fix a
wrong lever arm that produces a repeatable error on every turn. Two
static poses can constrain directions. Estimating a signed distance still
requires a placement assumption or informative motion.

At the frozen revision, `UnifiedCalibration` fitted a 3D chest-to-neck
vector internally. The export path skipped this headset edge, which has
no ordinary body-strap index. No evidence established that an intentional
physical rejection caused the omission. The fast observer separately used
the online vector in both its 3 Hz and lower-frequency bands. Background
estimation fitted its own. Several paths could leave the fast vector
inconsistent with the optical pivot.

- Verifying the other body straps could lock fast learning immediately
  after Auto-Mount or setup, before a single new neck sample.
- Following an ordinary cold lock, applying proportions without mounting
  could restore zero depth but keep the lock. A warm start could instead
  preserve a stale vector as headset dimensions changed. A yaw tap kept
  the lock. Full or mounting resets could reopen verification.
- Recalibration could overwrite the cold learned vector before rotation.
  Transport could rotate the estimate while leaving its prior behind.
  For solved and applied right-side mounting matrices the needed mapping
  is `u_live = transpose(M_live) * M_solved * u_solved`. A left room yaw
  change cancels. A real placement change requires revalidation.
- The batch fit could optimize head shift and neck length then export
  the original dimensions. The reported medians of the discrepancies
  were 13.8 and 12.4 mm, maxima 51.1 and 34.0. Exporting an unmodified
  vector would preserve the wrong geometry in some cases.

### What changed after closing the loop?

In 237 overlapping windows on one wearer, the isolated comparison went
from 3.16 deg at startup geometry to 1.55 when given 10 cm of depth.
In a later 457-window comparison, zero depth gave 2.90, retained online
geometry 2.05, reversed learned depth 5.67, a wearer-informed 10 cm
guess 1.80 and an earlier independent fit 1.73. A stand/ski comparison
gave 2.44 vs 2.45 with stand and board direction alone. The simple guess
supplied most of that signal.

Gemini subsequently reported 116 calibration solves including synthetic
placements and 179 closed-loop replays (68 baseline and background
comparisons plus 111 prototype, ablation and stress runs). These counts
reuse recordings. In a separate 13-clip Eq0 baseline comparison, forcing
zero depth vs the reference vector raised mean chest MAE from 1.612 to
1.682 deg. In seven clips without full/mount resets the corresponding
values were 1.107 and 1.242, with reversed depth at 1.489. On `023041`
and `031027`, enabling the BackgroundReferenceEstimator reduced the
zero-depth penalty from about 1.00 to 0.18 and 0.44 to 0.05 deg.
The often quoted 82-89% attenuation belongs to those contrasts.

| Prototype | Post-Auto-Mount Eq0, 11 clips, chest MAE / p95 | Normal, 8 clips, chest MAE / p95 | Normal total above 10 deg |
|---|---:|---:|---:|
| V0, stranded depth in Eq0, ordinary baseline in Normal | 1.7828 / 4.062 | 2.8426 / 7.481 | 159.53 s |
| VS, depth from board normal | 1.7872 / 4.123 | 2.8231 / 7.461 | 172.36 s |
| VA, independent online learning | 1.7529 / 4.105 | 2.8007 / 7.484 | 132.77 s |
| VB, calibration seed plus VA | 1.7725 / 4.146 | 2.7814 / 7.374 | 129.92 s |
| Reference vector control | 1.7417 / 3.989 | - | - |

**VA** separated the neck lock from body verification, reopened on
changed optical dimensions, repaired transport and added robust 3D fitting
and spin/impact limits. It locked across the reported 11 Eq0 and eight
Normal runs in 39.4-165.2 s. Its 72.8% of the Eq0 reference-vector gain
means 0.0299 of 0.0411 deg. Eq0 p95 rose slightly. Normal reduced time
over 10 deg by 26.76 s. On `023041` early Eq0 (0-300 s) the prototype
went from 2.270 to 1.670, while the reference vector gave 1.384. The
larger reference-vector difference should not be attributed to VA.

A synthetic back mount and an inward-facing front mount on `040823`
shared the same board normal but opposite physical depth. VS helped the
back mount yet worsened the inward front from 1.023 to 1.371 deg.
VA learned -10.59 and +9.14 cm respectively. Two constructed placements
cannot establish invariance across all wearers. **VB** used
seeds fitted on other clips of the same wearers, with axis-dependent
precision and continued online refinement. Its stronger startup result
makes it an option if early error matters. A full export path would need
a fit at the actually exported headset dimensions, adequate per-axis
excitation, matching mounting and fresh placement verification.
Neither the prototypes nor the historical data justify blind cross-day
reuse. This branch improves a measurement used to anchor heading. It
does not explain the two HIP slopes.

## 9. Lying arms show why memory and permission must be separate

At `bf8715616` the lying path can use a credible chest anchor and
controller position to correct a free upper arm. Gravity in chest
coordinates provides a side/prone screen independent of room yaw.
It cannot sense pressure. A bed-pressed arm on `065729` once fit within
1.1 cm yet suggested a 20.6 deg wrong pull. In a perturbation, 15 deg
of chest error induced about -11.5 deg of apparent free-arm error
with only 1.3 cm distance residual. Shoulder motion can conceal chest
yaw. Keep the inference one way from chest to arm.

Across 43 Phase 3 comparisons all 301 body slot summaries were unchanged.
On `072652` the left and right applied differences while lying reached
-5.714 and +3.775 deg. Those differences were still present after rising.
Left upper-arm scored p95 fell from 39.11 to 33.86 deg and wrist p95
from 13.26 to 11.80 cm. **Zero seconds of lying yaw were scored.** Four
post-lying excursions explained about 99.7% of the left scored error-area
gain. No inference about true arm yaw on the mattress follows.

The source review found a reachable permission gap. A muted side can
retain a previously accepted optical command. With unchanged sensor
identities, valid uncertainty and a credible chest, release plus arm motion
can resume it without a new hand measurement. If neither hand produces a
valid result the old publication can survive. A right-only success can
replace the pair and disarm the left. A later receipt can still contain
only pre-roll support. This describes a path in the frozen code.
No harmful recorded occurrence was established.

Preserve reusable calibration and the angle already applied. Treat
eligibility to move as a separate decision for each hand. Compare delayed
pre-roll data with genuinely informative post-release measurements, both
roll directions, a short wireless loss, a changed controller, and identical
left data with and without a right publication. Track which evidence was
actually scored. A new timestamp cannot prove freshness. A muted optical
command also need not mute chip prediction. Test proposals from a common
pre-tick angle and account for one applied increment per side.

## 10. Decision and confidence

**High confidence in the replay chronology and the separation of causes.**
An unspent target, a rate prediction, an entry offset and permission to
move are four different quantities. Waiting, more aggressive control and
forecasting each have different failure cases.

**Moderate confidence in the narrow research priority.** The current
quiet-rate contribution is worth challenging on the next independent
block. Compare against identical ordinary control, including no-action
cases. The evidence would weaken if an exact prospective comparison lost
the apparent gains or removed legitimate slow corrections. A validated
early room-anchored burst would separately reopen the moving-kneel
question. Until then keep both experiments silent. See
[the proposed test plan](04_OBSERVER_AND_TESTS.md).
