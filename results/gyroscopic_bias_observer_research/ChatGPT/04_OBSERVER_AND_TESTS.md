# A detachable drift observer and a test for higher drift

15 December 2026 | Research proposal | [Overview](README.md) | [Earlier observer results](03_MOVEMENT_AND_SHADOW.md)

**Yes, a separate observer can remember exactly how much it changed the heading command.**
The harder question is when to remove that difference. Suppose the ordinary controller
keeps correcting a thigh after the drift has stopped. If the observer saves two degrees by
stopping that correction, fading back to ordinary SHARK while it is still wrong would give
away those same two degrees.

**Test that case first.** Can fresh quiet measurements tell us when to reduce an existing
correction without sacrificing a useful one? Keep the rate predictor, its learning and the
ordinary movement permissions intact. A new prediction for a tracker that SHARK left alone
is a separate, higher-risk test.

The source notes below refer to server `bf8715616` and SHARK `e538b0d`. This chapter
proposes experiments. No new implementation or tests were run.

## What nikki's box would see

The original idea was to listen to successive heading estimates and their confidence,
remember rates across gaps and ask whether applying one would make **new physical
measurements** more consistent. A strong historical peak can supply a candidate. The same
candidate can run silently beside zero and a deliberately reversed prediction. A control
experiment could then let it ask for a small change at the last point where SHARK chooses
yaw.

```text
fresh samples, bindings and resets
    |
    +--> ordinary SHARK estimates --> permitted ordinary step ---> B
    |             |                                                |
    |             v                                                |
    +--> observer with read-only history + quality                  |
                  |                                                |
           optional proposal                                       |
                  |                                                |
                  +------------> one heading decision <------------+
                                         |
                             limited actual correction A
                                         |
                          existing mounting and skeleton path
```

In silent replay the proposal goes only to a log. The ordinary output must be identical
with and without the observer. The diagram shows the later **isolated overlay** design. An
alternative for the first test is to give the existing seated controller a weight on its
own step, as described below.

Keep three records per physical tracker. Key them by binding, mounting, reset and solve
generations so a late answer cannot refer to a different board.

- **Measurement.** Preserve the accepted fast angle, information and room connection, and
  the background angle, uncertainty and direct, bridged or absent support. Save sample
  identity, contributing interval, represented time, arrival time, strap validity and reset
  frame. Filter by what had arrived *before* selecting or thinning history. A strap
  revision can cover several measurements. Count shared samples once. Fast information and
  background uncertainty use different scales.
- **Decision.** Preserve the current permitted source, target before speed limiting, quiet
  rate, requested step, limiting reason and actual step. A flat trace can mean HOLD, a
  blocked proposal or zero estimated drift. A target can be overwritten by HOLD. The HIP
  target at 2286.722 s in 023041 was -26.341 deg and the applied correction -22.874 deg.
  Their -3.467 deg difference was unfinished movement. It supplied neither a new rate nor
  permission to move during the kneel.
- **Evidence since the prediction.** Use the actual accepted quiet block with its timing,
  support, tilt and vetoes, or an independently informative movement. Cached targets, a
  smoother avatar and the correction already applied cannot confirm the prediction. Without
  a fresh discriminating signal the observer abstains. A box limited to two historical
  output curves can forecast but cannot perform the quiet test below.

### Where a decision can safely enter

At this revision `HeadingActuator.predictSeated` reads tracker orientation and runs
`SeatedLyingDriftEstimator.stepTick`. A positive estimated drift rate `r` in degrees per
minute proposes a negative correction `-r * dt_seconds / 60`. For body slots the estimator
copies this eligible prediction for the causal online path **before** the torso limiter can
reduce the display step. The actuator advances `online` and `applied` separately. During a
seat the upright body servo is suspended, yet this seated prediction can still advance.
Blocking new learning can leave an earlier prediction active. The body and leg freshness
limit is 360 s since the last admitted quiet block.

This ordering matters. The estimator integrates the bins that close a quiet block **after**
producing that tick's step. A block closing now can govern only a later step. The torso
limit reads current displayed yaw and proposed peer steps. After standing, `acceptFast`,
`blendBody` and `backgroundStep` also use the current applied angle. The lying arm check
depends on chest agreement. Adding yaw to a rendered bone after these checks could bypass
the limit and leave the rest of the skeleton inconsistent.

Source anchors in the companion server are `HeadingActuator.kt` lines 584-643, 741-773,
793-927, 972-1003, 1065-1164 and 1209-1259, and `SeatedLyingDriftEstimator.kt` lines
101-118, 960-1089 and 1234-1294. See also the
[earlier feedback and handoff failures](../../../LESSONS_LEARNED.md) in section 16.

## How to account for every degree

### Isolated overlay

Work in degrees about world up within one reset frame. Here `wrap` gives the shortest
signed angular difference. Apply the mounting yaw compensation once when converting between
the actuator and comparison frames. The following are **correction angles**, separate from
the wearer's raw orientation.

| Quantity | Meaning |
|---|---|
| `T` | Ordinary target at this decision, if authorized |
| `B` | What ordinary SHARK actually applies now, after its constraints |
| `A` | What the final heading controller actually applies with the proposal |
| `D = wrap(A - B)` | Extra signed angle still present, bounded well inside a half turn |
| `wrap(T - B)` | Ordinary remaining request, owned by SHARK |

For an output-only experiment keep ordinary state running untouched on the same input.
Start with `D = 0`. Use the previous actual output as the starting angle. Select one
permitted total step, respecting both the ordinary safety envelope and a tighter bound on
extra angle and its rate of change. Recompute `D` **after** clipping. Within a continuous
frame its change is the final step minus the ordinary step. Discard denied increments. Log
requested and actual changes, clipping reason and remaining offset. Never build up a
backlog while blocked.

With no valid proposal and no existing difference, pass ordinary SHARK through
unchanged. A direct proposal should name the affected tracker, signed increment,
support interval, confidence, expiry and any ordinary component it would replace.
Reject incompatible or non-finite proposals before changing state. Keep the final
controller responsible for the offset even if the observer stops.

**Illustration.** Both outputs start at -5.00 deg. The ordinary target is -6.00 and
ordinary SHARK reaches -5.08. The observer asks for another -0.05, but the total permitted
motion over this example interval is 0.10 deg. The final output reaches -5.10. The observer
owns -0.02, while SHARK still has -0.92 pending. If SHARK next reaches -5.10 and that is
also the supported final angle, the observer's difference falls to zero with no visible
movement. Undoing the full request here would overshoot. These numbers illustrate
accounting only.

### What changes when the observer steps aside

- **Confidence falls.** Stop requesting new increments. If a credible ordinary correction
  is available and movement is permitted, smoothly converge to the current ordinary
  trajectory with the same shared limits. Recompute remaining distance from `A` on every
  tick. If the ordinary controller catches up, spend the overlap once. Never append its
  full pending movement to the observer's earlier advance. For example, suppose the
  actual offset is still -0.02 and an authorized ordinary target is now steady at
  the base angle. Two limited +0.01 steps remove just that offset. A moving target
  requires recalculating the difference every time.
- **Protected HOLD, stale baseline or missing data.** Freeze the protected correction and
  discard unsupported requests. Time passing supplies no permission to fade. If both paths
  hold, the difference remains constant. If only one path moves, remeasure it. Give the
  protected output priority if the two limit sets conflict and flag that design failure. An
  ordinary seated step and permission for a new independent correction are separate
  decisions. Resume only on current evidence. Test both a long wait and no reacquisition
  before the recording ends.
- **Reset, remount or change of tracker.** Retire pending proposals. Follow SHARK's
  alignment event for both angles. Clear the difference on a common yaw reinitialization or
  replacement of that tracker. Transport directly comparable angles together on a known
  frame change. A mounting-only change need not erase yaw. Keep any continuous applied
  angle under the normal controller, withhold new authority until compatibility is
  established and never transfer a previous board's offset to its replacement.
- **Detaching.** The observer can stop immediately. The controller must keep any
  outstanding difference until a permitted handoff or a true reinitialization. Test
  enabling, disabling and enabling again during a hold. A fresh observer cannot inherit a
  pending command.

Exact `D` requires a truly unaffected ordinary path. Keep final yaw out of physical
observations, online mounting, strap learning, calibration and reference generation. Check
every display-dependent guard on the actual output as well. If a changed angle feeds the
controller's next choice, a separate ordinary replay is needed to know the total difference
from an untouched run. A local step log still measures the direct intervention. It cannot
reconstruct all later consequences. Neither quantity alone measures the change in final
joint position after constraints.

## Should the existing correction continue?

**Why this first?** In the [quiet-block study, Channel B](03_MOVEMENT_AND_SHADOW.md),
Gemini's two-way test of reducing recorded seated increments changed duration-weighted
disagreement from 4.835 to 4.799 deg over 316 tracker episodes. Gemini reported 4.795 deg
for the three-way test. Section 5 of that chapter explains the gap in the supporting
calculations for that aggregate. The detailed three-way review found four detections in ten
episodes selected for low reference slope. The reported 63 s median describes those four
detections, measured from estimated activity onset. The 3600 s baseline parameter discounts
older measurements. It is not a measured stopping delay. The recordings contain no direct
firmware lock signal.

Those results came from changing saved trajectories. Five one-second rows could pass a
proxy screen or contain a live admission anywhere. Averaging the rate estimate over the
same rows risks using the update being tested. The decision could already change the
closing interval. Repeating the calculation on the actual causal stream could erase the
gain.

### Minimal controller comparison

Start with physical thighs and shins, which avoid the coupled torso limiter. First log
silently. Then compare a separate replay in which the observer can request only a weight
`0 <= w <= 1` on the next permitted seated **display** increment. Use the existing owner
inside the heading path. Default to `w = 1` when absent or invalid. Preserve the online
prediction, estimator updates and all normal rejection checks. In a subsequent torso
trial apply the weight before the coupled limit,
evaluate the limit with all actual proposals together and record every affected tracker.
Respect mirrored or absent slots. Leave arms and external optical trackers outside this
intervention.

A blind final offset cannot distinguish a seated increment from a room correction, a limit
or a reset. For an isolated leg and unchanged permissions, the same one-step effect can be
simulated by requesting `(w - 1) * ordinary_seated_step` **only** when that step is known.
The owner can do this directly, without solving any history again.

For example, a +1.2 deg/min estimate requests -0.02 deg in a permitted second. At half
weight the leg receives -0.01 deg and its signed difference from ordinary SHARK is +0.01
deg. At full weight next second both move -0.02 deg. The difference remains +0.01.
**Restoring the rate does not require repaying a withheld angle.** Return control to the
ordinary servo from where the avatar actually is. An absolute observation may later remove
that difference. Fading it out unconditionally would undo the very benefit under test.

### A causal decision rule to challenge

1. At the start of each candidate block, save the existing estimate and its uncertainty.
   Predict the signed vertical rate `r` from that earlier state over the incoming board
   orientations, using the same time support as the measurement. Record the separate shrunk
   and capped step offered for display. Flag cases where the physical prediction and
   command differ. A vanishing or poorly constrained projection earns no intervention.
2. At block close, use the actual `wyBlkMean` in deg/min derived from fused rotations. Keep
   the existing 125 bins of 40 ms, valid duration, missing-bin mask, quiet checks, slouch
   and spectral vetoes. An increment of the admission counter can mean a noisy measurement
   was saved for pairing. If using the paired update, freeze before the first block and
   score the pair once when complete. Never score a constituent again. Exclude support
   crossing an incompatible change.
3. Compare continuation `H1 = r`, stopped `H0 = 0` and reversed `Hminus = -r` on exactly
   these samples. For each rival accumulate its own excess log likelihood over
   continuation, resetting negative totals to zero. This keeps one alternative consistent
   across blocks. Picking the larger rival likelihood afresh on each block can assemble a
   spurious win from alternating noise. Compare a robust Student-t model with a simple
   signed block average and a two-way zero test. Estimate scales on other recordings,
   accounting for slot, valid support, prior uncertainty and correlated breathing.
4. Start with ordinary SHARK active. Only sustained contradictory evidence can reduce
   future same-direction steps, smoothly toward zero. A reversed winner never commands a
   reverse pull. Clear evidence for resumption when entering suppression. Require new
   support for continuation to restore full weight. Cancel a stale veto on a material
   change in the underlying estimate, sensor, direction or regime. Missing blocks
   contribute no votes. Bound evidence lifetime using held-out persistence data, returning
   weight control to the ordinary owner without generating any catch-up.
5. Freeze the rule before held-out scoring. Calibrate intervention and release against
   false suppressions per whole session, including repeated looks, multiple trackers and
   selected quiet periods. Report the curve of useful coverage versus harm. Nominal
   likelihoods under independent noise cannot supply this guarantee.

Use 031027 left thigh as a suspected stale-rate case, 232252 waist as the useful correction
to protect, and 230708 right shin as a warning about partial suppression. Include the
023041 HIP kneels as a negative control for coverage. With no seated HIP step to reduce,
this candidate cannot fix those ramps.

**Only after that comparison**, try a dormant three-dimensional prior learned from earlier,
time-aligned anchors. Demand independent later confirmation before its first step. The new
estimate must replace the corresponding share of the existing rate, or act where that rate
has no applied contribution and permission is independently established. Test it separately
against ordinary SHARK and the reduction-only version. Keep it silent under ambiguity. Do
not revive an expired upright request to help it.

## Can higher drift come down to nikki's level?

A larger persistent bias can be easier to detect in the same noise. It also accumulates
more error before detection. At 4 deg/min, one minute of delay costs 4 deg. Stopping the
rate then leaves those 4 deg until an angle observation or reset resolves them. A larger
error can also trip a motion veto, exceed the prediction cap, or be indistinguishable from
a slow real turn. The first experiment can prevent a wrong correction from continuing. It
cannot supply a missing correction on a dormant channel.

Define success as **comparable tracking on the same motion and time horizon**. Compare
higher-drift input plus the candidate with ordinary SHARK on the original input. Use
separately measured board heading to establish physical accuracy, and measure the body
segment separately where strap motion matters. Without that reference, a matched replay can
test rejection of the added disturbance. It cannot certify another tracker's absolute
performance.

### What to inject

Make two copies of the same motion with the same initial conditions. Keep the original
unchanged. On the other, vary only the declared perturbation. Use both signs and a
zero-amplitude control. For example, compare +1 and +2 deg/min over five minutes, adding +5
and +10 deg respectively. That doubles a **known component**. Also double the amplitude of
an entire warm-up curve at fixed timing. Adding +1 deg/min to a real recording with unknown
drift is a +1 deg/min test. Doubling a recorded rotation or a fitted reference error would
also change motion or inherit the reference's assumptions.

| Stage | Perturbation | Question it can answer |
|---|---|---|
| Observer alone | Perturb quiet block rates on a fixed admission schedule | Can the decision rule distinguish continuation, stop and reversal? |
| Command alone | Apply a known signed proposal to the heading controller | Are ownership, limits, HOLD and release correct? |
| Recorded tracker after onboard fusion | Add known world yaw before server estimation, with matching acceleration and replay frames | Does the entire server reject an added residual error? |
| Gyroscope before onboard fusion | Add a known chip-frame rate vector to raw gyro samples, run the same fusion and transport as the control, keep physical accelerometer input unchanged | Does the effect survive actual rest detection, bias learning and motion? |

For the third row, define `phi(t) = integral(r(t) dt) / 60` in degrees for time in seconds.
With sensor-to-world rotation `R`, rotate on the left about world up, `R' = Y(phi) R`.
The logged linear acceleration of an ordinary reset-capable IMU is already in its unaligned
world frame. Co-rotate it, `a' = Y(phi) a`, so `R'^T a' = R^T a`. A sensor-local
acceleration stays unchanged. Keep the physical movement, HMD and controllers unchanged. A
useful additional approximation is `r(t) = dot(R(t)^T up, b_chip(t))`. It isolates the
vertical projection of board bias during a roll while omitting fusion dynamics.

Check the raw and adjusted rotation paths, polarity processing and any Equalize
reconstruction from raw and mounting transforms. Rebuild dependent inputs consistently,
applying the yaw once in each representation. Preserve packet times, repeats,
disconnections, flags, pauses and reset events. A held packet stays held while the
simulated clock advances. Match the perturbation to the next true sample. Keep the sensor
error continuous across software resets and recompute the alignment they would establish.
If only recorded reset transforms are available, start with reset-free spans and label
fixed-transform tests separately. Check what the estimator actually reads.

Source anchors are `HighRateRecorder.writeImu`, `Tracker.getRawAcceleration` and
`TrackerResetsHandler.getReferenceAdjustedAccel` in the companion server, plus
[Equalize ingestion](../../../tools/RefSeededReplayRunner.java#L1215-L1327) and
[ordinary ingestion](../../../tools/EtalonReplayRunner.java#L2070-L2112). The recorded raw
rotation is already fused. Testing the fourth row needs upstream samples or a physical
simulator and the relevant fusion implementation. Confirming hardware behavior needs real
cold and warm runs with temperature, bias and rest-state logging where available.

### Smallest useful set of paired trials

- **Start with identical history.** First verify that ordinary SHARK is applying a nonzero
  quiet step. Continue a constant bias, let it decay during warm-up, stop it abruptly or
  reverse it. Include a smooth ramp and a curve such as
  `rWarm + (rCold - rWarm) * exp(-t / tau)`. Vary change time relative to admission and
  block boundaries. Select amplitudes and time constants from independent device data or
  label them stress inputs. Plot actual rate and integrated angle. A true stop or
  reversal should reduce wasted action. Persistent bias should keep its useful
  correction. A zero-amplitude edit must reproduce the unedited input and output
  for the same controller.
- **Test attribution.** Perturb one tracker, paired neighbors, then the whole body. Repeat
  with fixed board bias through changes of tilt, including an unseen axis. Compare
  stationary truth with genuine slow swivels and relative twists at matching apparent
  rates. Generate real turns with consistent joint and optical motion or record them
  independently. A yaw-only sensor edit is no substitute for a physical turn.
- **Break favorable conditions.** Include breathing, gradual slouch, fidgets, moving
  kneels, lying rolls, strap motion, sideways glances, abrupt stops and resumed walking.
  Repeat with reduced 50 and 90 Hz delivery, noise, quantization, gaps at block edges,
  pauses, resets, rebindings and no later anchor. Change one factor first. For transport
  stress use the same new delivery schedule on both copies. Keep admission decisions free
  to change downstream.

### Comparison and stop rules

Use the real engine with canonical dimensions, identical mounting, seeds, clock and source
versions within each comparison. Run Equalize from zero and ordinary startup separately.
Include unchanged SHARK, shadow-only, reduction-only, and a seated-disabled diagnostic.
Compare with sham vetoes matched in count and duration but shifted independently of
changes in bias. This tests whether merely making fewer moves explains the result. A control given the true stop time isolates the benefit of immediate suppression.
Removing the known added error at input tests the injection and scoring pipeline. Keep this
privileged information out of every candidate.

Score all four combinations of ordinary and candidate controller, original and perturbed
input. Use a fixed room frame and score the corrected orientation, including the injected
rotation and any reset transport. Comparing the actuator correction alone would penalize
ideal cancellation. In a yaw-only interval, ignoring unchanged mounting terms, the
additional error of controller `X` is

```text
extra_X(t) = wrap(phi(t) + correction_X_perturbed(t) - correction_X_original(t))
```

A value near zero means the controller rejected the added yaw. Also compare both runs to an
independent reference, or to the same frozen clean offline estimate with its support
clearly marked. A poor original output can still reject the injection perfectly. Never
refit the scoring reference on the contaminated stream. Report entry error at the actual
sample time, change since entry, time-weighted absolute error, signed bias, p95, worst
excursion, exit and subsequent recovery. Count time unobserved, abstained, vetoed, clipped
and actually moved. Count detection misses alongside latency from the known change, lost
useful correction, false interventions per hour, maximum offset, re-entry oscillations and
time until handoff.

Keep identical scoring windows and masks chosen before comparison. Show failures and
dropouts separately. Split by whole recording, wearer and hardware, keeping every synthetic
variant with its source. Withhold the motivating recordings in turn. Estimate uncertainty
across independent sessions. Overlapping ticks would exaggerate the sample size. A group
with zero eligible actions provides no evidence of recovery.

**Advance only** if the targeted error falls repeatedly on unseen motion, real turns
survive, the unchanged inputs retain useful corrections and reacquisition preserves the
benefit or returns to parity without overshoot. Require exact silent parity and no
unauthorized step, duplicate correction or reset jump. Investigate every new loss over the
project's 1 deg review band and smaller systematic harms. Stop if the effect depends on a
proxy block, a future sample, a single session, changed scoring coverage or a handoff that
creates the next error.

For the stronger claim about matching nikki, set a practical equivalence margin before
testing, based on the clean system's repeatability and the application. Require the paired
uncertainty interval to fit that margin for both typical error and tails across the
intended conditions. Synthetic recovery is evidence for the tested disturbance. Only
independent high-drift hardware trials can establish transfer.
