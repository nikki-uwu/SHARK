# Gyroscopic bias observation in SHARK

**ChatGPT research volume | 15 December 2026 | SlimeVR alpha/v2**

**Yes, a detachable observer is feasible.** Let it read SHARK's
measurements, their quality and their history. Let it predict in silence.
If a later experiment gives it authority, keep a separate record of the
angle it actually contributed. When it steps aside, return control to
ordinary SHARK from the current angle. Only retire an extra offset when
the ordinary correction has caught up, a supported handoff can move the
avatar, or a reset establishes a new alignment. A timer alone cannot tell
whether giving those degrees back is safe.

**The first experiment should challenge a correction that SHARK is
already applying.** Freeze the current quiet-rate prediction. Use the
next genuinely new, accepted block of rotation data to ask whether that
rate still fits better than zero or the opposite sign. Initially log the
answer without affecting tracking. Then, in a controlled replay, let the
observer reduce only the next permitted quiet increment. Compare with
the same ordinary controller through the next movement. A previously
silent tracker and a moving kneel need separate experiments.

This conclusion grew out of a graph that seemed to show the same mistake
twice. The graph did contain a recurring trend. It also contained
**an unfinished correction, a period without permission to move, and
an offline estimate informed by later movement**. Those have different
remedies. Treating them all as gyroscope bias would make it easy to
correct the same angle twice.

## Where to start

| Question | Read |
|---|---|
| Can an ankle, hip, head or controller expose a very slow turn? What changes if drift doubles? | [1. Physical limits and useful measurements](01_PHYSICS.md) |
| Could a simple two-point estimate, a weighted histogram or a 3D bias estimate predict the next interval? Which old claims changed? | [2. Trends and forecasts](02_TRENDS_AND_FORECASTS.md) |
| Why was HIP identical? When did SHARK know enough to move? What did the silent tests, neck and arm investigations find? | [3. Movement and shadow evidence](03_MOVEMENT_AND_SHADOW.md) |
| Where could a removable observer connect? How would we test its contribution, including stronger drift and warm-up? | [4. Observer and proposed tests](04_OBSERVER_AND_TESTS.md) |

For the short version, read [how the evidence changed the decision](#how-the-evidence-changed-the-decision)
and [what to try next](#what-to-try-next-and-when-to-stop).

For a specific comparison, go straight to the relevant evidence.

- **HIP** - [the actual ticks](03_MOVEMENT_AND_SHADOW.md#2-a-timeline-of-the-two-kneels), [the unfinished target](03_MOVEMENT_AND_SHADOW.md#3-three-different-ways-to-reduce-that-endpoint-error) and [the paired slope estimates](02_TRENDS_AND_FORECASTS.md#a-simple-baseline-first).
- **Forecast confidence** - [peak selection](02_TRENDS_AND_FORECASTS.md#confidence-in-the-peak), [false alarms](02_TRENDS_AND_FORECASTS.md#pairs-and-repeated-searches), [the 0/42 claim](02_TRENDS_AND_FORECASTS.md#which-rule-actually-had-zero-large-losses) and [the observation clock](02_TRENDS_AND_FORECASTS.md#a-future-receipt-erased-an-earlier-observation).
- **Quiet correction** - [Channel B controls](03_MOVEMENT_AND_SHADOW.md#controls-and-the-evidence-behind-the-headline), [separate angle accounting](04_OBSERVER_AND_TESTS.md#how-to-account-for-every-degree) and [stronger drift tests](04_OBSERVER_AND_TESTS.md#what-to-inject).
- **Geometry** - [the calibration results](03_MOVEMENT_AND_SHADOW.md#what-changed-after-closing-the-loop) and [arm commands after a roll](03_MOVEMENT_AND_SHADOW.md#9-lying-arms-show-why-memory-and-permission-must-be-separate).

## The question behind the graph

SHARK uses body-worn inertial trackers and an optically tracked headset,
sometimes with hand controllers. A tracker can slowly misreport its
heading about gravity. The server sees a fused orientation and linear
acceleration. It can estimate residual heading error, but cannot read
the bare gyro bias or the onboard filter's private state out of these
recordings. A **bias observer** here means an estimator of the part of
that residual error which can be predicted or recognized from available
evidence. The distinction matters when a strap moves, a wearer twists,
a board tilts or a tracker changes its internal correction.

nikki's starting intuition was that a persistent component buried in
noise should become easier to see over time. An embedded rest detector
can compare short averages with the expected reduction of white noise.
A receiver can find a faint recurrent signal even when the data arrive
in interrupted bursts. Why should a controller that repeatedly estimates
the correction, and remembers minutes of motion, be unable to do the same?

It sometimes can. The useful distinction is between **weak information**
and **two explanations that make the same measurement**. A larger,
persistent error can stand out against the same clutter. A body turning
as a unit and a shared yaw error can still look identical to purely
relative measurements. A static diagonal couch pose can be valid. A head
facing forward need not imply a forward chest. The way out is a physical
measurement that separates the alternatives, or an explicit decision to
keep the current correction. An activity label alone supplies no heading.

## How the evidence changed the decision

### 1. What had actually shipped before the HIP question?

The December 14 study examined sitting, quiet standing, bed rolls, twisted
poses and motion on getting up. Its early recommendations were candidates
for trials. The 15 December baseline includes three subsequent server
changes.

| Revision | In the baseline | What remained uncertain |
|---|---|---|
| `337fab45a` | Restored the hold when gaze projection degenerates, improved wireless quiet-block admission, rejected some cancelling turns and replaced the persistent torso lockout with a display limiter. | Seven of eight BNO085 captures in one comparison admitted some blocks. There was no measured seated correction on those runs. A gap can still conceal a real return turn. |
| `0572efe2f` | Added a quiet-only check for slow changes in gravity direction over about 20 s. | It can stop new learning. An old body rate may still operate for up to 360 s since the last admitted block if other checks permit. |
| `bf8715616` | Allowed a free arm to use the controller while lying with a credible chest anchor. Added independent side and prone protection. | The measured `072652` arm gains came after rising. A pre-roll optical command could remain eligible after release. Harm in a recording was unproved. |

The five-second uniform quiet blocks remained. Ten-second Hann weighting,
a lagged Hadamard variance estimate, a peer chair-turn veto, a vertical-only
neck lever and an extra short chest-motion path did not ship in this
baseline. Some improved isolated measurements. Coverage, breathing,
wireless gaps, anatomically biased motion or a flawed handoff changed
the decision when tested more closely. The underlying questions remained
worth separating.

### 2. Did the HIP get worse?

On the 30 November `023041` recording, nikki compared the hip tracker
after equalizing the start. Across **1989.91-2478.43 s**, five revisions
agreed within 0.000002 deg over 78,502 native frames. The early rate and
angle did differ. A previous reset erased the small applied difference,
and no seated HIP correction reached the selected interval. The main
upright estimator was unchanged. This answered the regression question.

It also exposed a weakness in the test. Only 22,029 of those frames entered
the historical HIP yaw score. The two kneels and even the +8.42 deg peak
while upright between them were outside it. A check that the commanded
angle held still could pass while disagreement increased. The offline
curve can use subsequent walking and the same measurements. No independent
board yaw was recorded through either kneel.

### 3. Was some information already going unused?

The next review separated recording setup, movement, quiet drift and
calibration. Replay proportions alone could move an arm score by over
5 deg with an unchanged server. A new chest measurement sometimes
appeared well before ordinary recovery. A stronger correlation elsewhere
pointed the wrong way. Comparing two staggered quiet windows could turn
common sway into apparent differential drift. Paying back half an
estimated missed correction on supported quiet time changed mean exit
error by less than 0.001 deg across 182 tracker episodes under one rule.

The neck investigation found something more concrete. The batch solver
could estimate a chest-to-neck offset without handing it to the fast
observer. Other straps becoming trusted could prevent even one new
neck sample. A simple front-depth guess helped in one placement but
could reverse on another. An isolated prototype giving this vector its
own learning and validity checks reduced Normal chest time above 10 deg
from 159.53 to 132.77 seconds on eight recordings. Mean chest disagreement
fell by only 0.042 deg. Background estimation already fitted a separate
vector. This is a credible calibration lead with its own scope.

### 4. Could the sawtooth disclose a hidden slope?

nikki suggested looking across interruptions, comparing short and long
pairs, then weighting by endpoint quality and elapsed time. The radar
analogy led to testing peak strength, competing peaks, quantization,
deleting influential readings and stricter cutoffs. The simple baseline
was a line between two good measurements.

The hypothesis about the **past** worked on HIP. On the earlier archive,
the weighted peaks before the kneels were -1.05 and -1.10 degrees per
minute in correction coordinates. The two-point estimates were -1.11 and
-1.05. Forecasting **persistence** was harder. On 85 eligible gaps the
mean error in predicted change was 2.226 deg weighted, 2.230 accounting
for time alone and 1.900 for ordinary archived correction. Stricter
selection concentrated the large wins on `023041`. Removing it exposed
a 4.70 deg loss on another recording. Good measurements and a clear
peak in their history are only the first two confidence questions.

### 5. Would modeling the chip in 3D solve it?

A fixed bias on a circuit board can project differently onto vertical
yaw as the board rolls. Modeling that projection is physically sensible.
It cannot infer an unmeasured component or guarantee that the bias
survived the change of activity. The matched audit also changed three
earlier interpretations.

- The apparent benefit of the early background-only trend depended on
  which gaps entered the score. That analysis also mistook bridges for
  direct observations, required a missing strap flag and double-counted
  mounting compensation in one path.
- A reported rise in correlation from 0.354 to 0.842 compared 223 gaps
  with 17 selected gaps. The two-point comparison on those same 17
  reached 0.837. Both got 16 signs right.
- The reported **0 losses above 1 deg in 42 calls** belonged to a different
  control and stability test. Three of those exits still worsened by
  over 1 deg. The moving-only 3D overlay called M4 acted in 47 of 776
  gaps, with two such gap-mean losses and six exit losses relative to
  ordinary replay. Restricting history by actual receipt before thinning
  it changed decisions again. See chapter 2 for the clock and reset
  audits. Neither result establishes general safety.

### 6. What if we checked the old rate against new motion in silence?

This was the decisive change in the question. A rate learned across one
sit can be a hypothesis for the next. What new observation would
make us reject it **now**? The investigations split by evidence source.

| Check | What survived |
|---|---|
| A. Do neighboring sensors agree better if we apply the old rate? | A late movement favored the predicted HIP-to-CHEST difference. Holding HIP and assigning the difference to CHEST fit the body links equally well. The headset comparison was sensitive to the last few seconds. A single-tracker vote was unreliable. |
| B. Do new quiet rotation blocks still support the current prediction? | Strongest next observer experiment. A three-way screen signaled in four of ten selected near-zero-rate cases, median 63 s among those four. The ordinary filter's one-hour memory constant is not its detection delay. One useful rate was partly suppressed. |
| C. Did it work last time we had a closing anchor? | A stricter rule acted in only 16 of 659 gaps across just two recordings. Whole-set mean error rounded to the same 1.88 deg as ordinary SHARK. |

The parallel quiet study reported a combined drop from 4.835 to 4.693
deg across 316 seated tracker episodes. That number combines suppressing
existing corrections and authorizing new ones on reconstructed traces.
The detailed calculations do not fully document the combined rule.
The simpler two-way suppression comparison went to 4.799. A stricter
two-way version reached 4.801 with a smaller worst loss. No closed-loop
tracking benefit has been established. Chapter 3 preserves the exact
comparators, eligibility, timing, adverse examples and provenance limits.

### 7. Why the initiating case needs a different answer

At 2286.72 s SHARK already wanted about **3.47 deg more correction**.
The second kneel began 3.32 deg away from the offline estimate. The
reference moved another 3.17 deg while SHARK held, leaving 6.49.
During the preceding 21.24 s, gaze protection and its release delay
used 14.10 s, and sensor recovery 0.23 s. The hip moved on every one
of the 1,117 permitted updates. A later posture change ended permission.

That leaves a separate experiment in earlier delivery while movement
is still authorized. In a calculation with commands held fixed, raising
the direct speed cap reduced the exit gap by 2.24 deg. Only 0.13 remained
after reacquisition. Another recording got worse. Completing old requests
through HOLD also produced harmful cases. Keep those protections.
A quiet-rate veto has no step to suppress on this HIP example.

## What to try next and when to stop

1. **Establish silent parity.** Keep the original output unchanged. Record
   the actual observation, its represented and receipt times, confidence,
   reset frame, which source could move and the increment delivered.
   Test on the next disjoint block. A prediction must never confirm itself.
2. **Reduce only an existing quiet step.** Start on legs to isolate the
   effect. Compare ordinary continuation, a simple two-way check, the
   three-way alternative and a control that suppresses equally often
   without looking at the evidence. Include genuine turns and useful
   slow corrections. Count misses, false stops and losses after resuming.
3. **Test stronger bias on the same motion for each wearer.** Double
   a known added component and vary warm-up curvature, direction, tilt,
   packet delivery, sudden stops and reversals. Keep the original motion
   and clean reference fixed. Compare both controllers on both inputs.
   A larger persistent bias may be easier to detect. Whether it can be
   brought down to the original performance, especially on different
   hardware, remains open.
4. **Only then consider new 3D carry.** Require affirmative evidence and
   explicit ownership. If gains vanish on unseen sessions, depend on
   future observations, erase real turns, remove useful corrections or
   reappear as errors on handoff, keep the observer silent. For moving
   kneels the separate lead is a joint estimate of total heading during
   informative motion with a reliable connection to the room.

## Scope of this record

The comparison point is server `bf8715616`, SHARK `e538b0d` and
`ref_v4_3` (`224af55e7e3f`). Older studies used `9fe70225f`. The
parallel work on evaluation logging, independent neck learning and
lying-arm permission was reported in progress and is outside these
results. This is a synthesis of recorded studies, source reviews and
prototype results, including Gemini's parallel work. Reusing the same
recordings, scripts or reference does not add independent replications.
No observer was implemented, replayed or enabled for this publication.

For historical context see the [December 14 feasibility study](../../research/SEATED_LYING_DRIFT_BGREF_AND_CROSS_DISCIPLINARY_STUDY_20261214.md),
[biomechanics survey](../../research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md)
and [project lessons](../../../LESSONS_LEARNED.md). Early proposals in
those documents predate the later comparisons here.

**Confidence.** The HIP decision history and the distinction between
common and relative motion are well supported. The practical choice to
test quiet-rate suppression first is a research judgment. The gain,
transfer to higher-drift hardware and a safe active overlay remain open.

