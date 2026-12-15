# 02. Can earlier heading estimates predict the next correction?

[Volume guide](README.md) | [Physics](01_PHYSICS.md) | [Motion and fresh evidence](03_MOVEMENT_AND_SHADOW.md) | [Observer and proposed tests](04_OBSERVER_AND_TESTS.md)

**Yes, a recurring slope was visible before both HIP kneels in 023041.** A line through the first and last good measurements found almost the same slope as a smooth, confidence-weighted histogram. Both predicted the direction the offline estimate would take. On a different recording, two estimators agreed within 0.05 deg/min and both pointed the wrong way. On a third, a tracker rolled through 92 deg in ten seconds. These are three different problems for an observer. It needs to estimate a trend, check whether it still applies and account for what SHARK has already corrected.

This chapter records the December 14-15, 2026 experiments and their subsequent audits. All calculations, historical replays and synthetic controls described below predate this publication. No new runs were made for this chapter. The later matched comparisons take precedence where early summaries combined different populations or controllers.

### Find an experiment

- [1. Read the HIP graph](#1-read-the-hip-graph-in-the-systems-coordinates) and [2. Examine quiet blocks, peers and catch-up](#2-what-the-quiet-experiments-had-established-before-the-slope-question).
- [3. Audit the original trend study](#3-reopen-the-ten-minute-trend-experiment) and [4. Compare simple slope estimates](#4-estimate-the-recurring-slope-directly).
- [5. Weight the histogram](#5-weight-by-confidence-lag-and-stability) and [6. Challenge confidence with synthetic controls](#6-what-the-synthetic-controls-say-about-confidence).
- [7. Compare 3D methods](#7-the-canonical-3d-comparison-and-the-timing-audit), [check the clocks](#a-future-receipt-erased-an-earlier-observation) and [assess transfer to other wearers](#what-transferred-to-other-wearers).
- [8. Confidence and decisions](#8-confidence-and-decisions)

## 1. Read the HIP graph in the system's coordinates

Let `a` be the applied room-yaw correction including latched mounting compensation, `r` the correction estimated by offline `ref_v4_3`, and `wrap` reduce an angle to a signed turn in [-180,180) degrees. The signed Viewer error is `wrap(a - r)`. In this example Stock applied zero. Subtracting Stock's signed error from SHARK's and wrapping cancels the shared reference. It recovers SHARK's applied angle. The unknown physical sensor error remains unknown.

A rising error during a hold means the reference requests increasingly negative correction. Throughout this chapter **forecast rates are correction rates**, in degrees per minute (dpm). A sensor reporting positive drift needs a negative correction. The quiet estimator's logged drift rate has the opposite sign. Angles and angle errors in tables are degrees unless otherwise marked.

### Why the graph stayed the same

On `rec_2026-11-30_023041`, Equalize at zero (Eq0), the Viewer comparison held the seed, geometry and reference fixed across server revisions `34571a31c`, `e9be2e054`, `337fab45a`, `0572efe2f` and `bf8715616`. The versions agreed within 0.000002 deg over 78,502 native samples in the requested 1989.91-2478.43 s. A change to a continuous system can leave an entire interval unchanged. Here some earlier measurements entered the estimator differently from about 215 s. The first applied difference appeared near 705 s, reached 0.074835 deg around 707 s and decayed to about 0.001 deg by the yaw reset at 1150.03 s. The reset erased that **angle** difference. The old **rate** survived the reset but reached zero before the chosen stretch. The seated HIP contribution and rate were zero during both kneels. Changes to block admission, limiting, slow slouch and lying arms left the main upright HIP solver intact.

| Viewer Eq0, seconds | Stock error | Applied | SHARK error |
|---|---:|---:|---:|
| 1985.93, first cursor | +19.53 | -17.36 | +2.17 |
| 1988.41-2121.49, first kneel | +19.57 to +22.17 | -17.37 held | +2.20 to +4.80 |
| 2222.76, upright between kneels | +26.12 | -17.70 | **+8.42** |
| 2265.73 | +27.39 | -19.43 | +7.97 |
| 2286.72, second cursor | +26.20 | -22.87 | +3.33 |
| 2287.63-2406.36, second kneel | +26.21 to +29.38 | -22.88 held | +3.32 to +6.49 |
| 2460.50 | +30.40 | -22.88 | +7.51 |
| 2478.43 | +30.38 | -29.10 | +1.28 |

The requested endpoints interpolate to +2.225 and +1.275. Between cursors Stock rose 6.67 deg and SHARK applied -5.51. From the peak to the second cursor SHARK moved -5.17 while the reference changed only -0.08 net. This is the correction that made the apparent sawtooth fall.

Two qualifications matter for every later result.

- **Where the score exists.** Only 22,029 of those 78,502 frames entered the historical HIP accuracy score. The mask omitted all 40,265 knee frames within the selected stretch and the upright peak. Separate knee checks measured movement while holding. A successful hold can coexist with a growing reference discrepancy. The reference uses later activity and shared signals. Its lack of a scored sample does not rule out every physical cue. On 1993-2111 and 2295-2400 s the apparent positive rates were +1.34 and +1.56 dpm. Removing the saved Stage 5 room-yaw refinement left nearly straight Stage 2 lines at +0.72 and +1.91. Part of the apparent repetition came from the offline model itself.
- **Which start was equalized.** The Viewer used canonical body dimensions in its seed. A historical runner omitted them. On the same HIP stretch this gave about 5.397 vs 4.810 MAE. On 062454 a runner change honoring those dimensions with the same server binary shifted right-arm p95 by 5.17 deg. Compare matched runs within each mode. Normal starts with the recording's alignment history. Eq0 benefits from offline initialization. Neither guarantees correct anatomical alignment. See the [proportions record](../../research/CANONICAL_USER_PROPORTIONS_REPORT_20261210.md), [reference solver](../../../tools/offline_pose_reconstructor.py) and [attachment fit](../../../tools/offline_attachment.py).

The raw fused orientations showed upright HIP, median up-Y 0.998 in both kneels, and median three-axis angular speeds 6.68 and 5.40 deg/s using short rotations at roughly 40 ms spacing. Of 3,076 and 2,844 overlapping fresh five-second windows, zero and 61 passed even the transverse and vertical rotation screens alone. All 61 fell within 2340.31-2348.07 s. Calling this whole activity still, or inferring the tracker's internal rest detector from speed, would be unjustified.

### How much was new?

At 1985.93 the target equaled applied. A short fast request around 1986.54 left -0.856 deg undelivered. At 2286.72 the background target was -26.34, applied -22.87 and reference -26.20. The -3.47 remainder was already present **before** the second rise. By 2286.755 the visible target equaled applied again. The last target minus applied at knee entry would have been -3.456. The controller had no standing order to finish it.

One early diagnostic took distinct changed targets different from applied, thinned newest first to 32 s spacing over the previous 600 s within a reset, and used the median slope of pairs separated by at least 60 s. Targets already include blending and permission. These are endpoint substitutions, with no servo or feedback.

| Kneel | Commands / pairs | Rate | Predicted / reference change | Exit held | Forecast only | Finish earlier request only | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| First | 13 / 68 | -1.07 | -2.37 / -2.60 | +4.80 | +2.43 | +3.94 | +1.57 |
| Second | 10 / 39 | -0.84 | -1.65 / -3.17 | +6.49 | +4.84 | +3.04 | +1.38 |

Shortening the second history to five minutes left three targets and two pairs. They forecast -6.56 deg. The forecast missed the new change by 3.39 deg yet produced an almost perfect -0.06 deg exit because it covered the entry error. Spending the earlier request as well overshot by 3.52 deg. This is why every comparison needs both **change error** and **absolute final error**.

For a proposed total increment `p` from entry 0 to exit 1, use

    change error = abs(wrap(p - (r1 - r0)))
    final error  = abs(wrap(a0 + p - r1))

A literal freeze sets `p=0`. The ordinary controller uses `wrap(a1-a0)`. A replacement substitutes the forecast for that whole increment. An overlay adds the forecast to it. Later tables use both designs and name the parent in each case. MAE averages absolute errors. RMSE takes the square root after averaging squared errors. A large win or loss means an absolute error difference strictly exceeding 1 deg, unless a rate test specifies different units. This is a reporting threshold.

## 2. What the quiet experiments had established before the slope question

The [December 14 study](../../research/SEATED_LYING_DRIFT_BGREF_AND_CROSS_DISCIPLINARY_STUDY_20261214.md) examined quiet rate estimation, peer comparisons and trend transfer. Some early recommendations changed after paired audits and prototype work. A five-minute `BackgroundReferenceEstimator` history can revisit measurements already received. On 031027, CHEST had zero formal reference yaw observations over three long sits of 168, 193 and 1,750 s. Later walking can shape an offline bridge. During the sit the live opportunity comes mainly from checking whether an observed rate is compatible with negligible physical rotation.

### Breath, gaps and smoothing

The server receives fused rotations. Its five-second `blk5` integrates angular increments into 125 bins of 40 ms and screens block support and motion. The body model uses three board-axis coefficients plus a walking term and an intercept. Informative room anchors also enter it. There is already an estimator to compare against. A five-second window covers roughly one to two typical breaths. Exact cancellation requires the right path and support.

| Question | Historical measurement | What survived |
|---|---|---|
| Can a turntable-style rest screen select very short calm samples? | Keeping the quietest half of 50-sample slices on a long 031027 sit gave -2.43 to -2.73 dpm against a +0.973 proxy. Longer 5-10 s windows gave +0.87 to +0.97. | Selection within asymmetric breathing can keep one direction preferentially. Stillness needs support over whole movements. |
| Does tapering suppress respiration? | At 0.30 Hz a five-second uniform window passes about 21% in amplitude. Ten-second Hann windows every five seconds reduced CHEST rate RMSE from 3.84 unshrunk or 1.93 with approximate shrinkage to 0.40 dpm, with outputs in five of nine bouts. Longer consensus gave 0.21-0.32 on three of nine. | A real filter effect with limited coverage. These are conditional rate estimates. They do not measure display error. |
| Does a clean frequency response survive missing samples? | Deleting 12 central bins from a 250-bin Hann and renormalizing changed response at 0.25 Hz from -32.19 to -17.64 dB. A uniform ten-second window with that hole gave -21.46 dB. Reweighting reduced windows above 5% leakage from 16/1,848 to zero in a separate check, yet shifted one BNO085 estimate by 7.56 dpm. | Measure the actual mask and cancellation. A hole can hide the return of a genuine turn. |
| Can a taper alter a slow excursion? | On 232252 WAIST, the same 250 valid bins ending 84.45 s gave +2.646 vs -2.632 dpm with uniform vs Hann weighting. Both shrank to zero there. | Uniform weighting on complete scalar increments preserves every zero-net change. A taper can weight the return differently. Neither sign was independently known. |
| Can a variance estimate ignore a linear warmup? | A second difference cancels an equally sampled linear rate. Sampling five-second averages at 0.2 Hz aliases 0.25 Hz respiration to 0.05 Hz. At lag two the normalized gain reaches `4/sqrt(6)`. A test reported 8.07 deg residual against 6.5 allowed. | The lag-two Hadamard variant was dropped. Combined with slow slouch it regressed 11 Normal and one Eq0 KPI keys, with no continuous-curve slot crossing the regression threshold. Slouch alone removed the flags. |

The broad claim that every good respiratory taper must satisfy a particular total-variation bound failed a counterexample. A symmetric 250-sample Hamming window gave `N * total variation = 3.716` including endpoint jumps, below the proposed 4, with a -43.64 dB peak over 0.20-0.40 Hz. That leaves the scalar uniform-integration argument intact. Adjacent overlapping windows reuse data. Four disjoint triples of ten-second windows take 120 s. A five-second hop can produce four overlapping lag-two triples in 45 s.

A model for one 30 s colored-noise interval gave 1.7050 dpm standard deviation for the optimal linear estimate at 10 Hz, 1.7032 at 200 Hz and 2.0831 for a 30 s Hann at 10 Hz. The often quoted 22% difference concerns that single model. A separate 600 s calculation used sway parameters chosen to match quiet data. Neither establishes the efficiency of gated ten-second medians or a device-independent minimum drift. The same caution applies to warmup. The injected +1 to +6 dpm ramp had a fitted median slope +0.487 dpm/min over minutes. The shift between long halves was 1.91 dpm. Adjacent 30 s halves would differ by only 0.24 dpm. A local threshold of 1.5-2 would miss it.

### What changed in the server

At `337fab45a` the wireless screen accepted at least 107/125 weighted bins with a bounded 12-bin gap, kept the transverse 1.20 deg/s limit, added HIP fallback and checked vertical RMS over 0.20 s submeans below 0.90 deg/s. The latter catches some opposing turns whose signed average vanishes. It can still miss a coherent 5 Hz reversal. Display limiting was separated from the causal mounting input and the persistent twist lockout removed. At `0572efe2f` the quiet-only slow-slouch screen checked gravity change over about 20 s. Blocking new learning can leave an earlier projected rate active. The lying-arm changes at `bf8715616` preserved the body yaw summaries. The proposed broad 2.50 deg/s relaxation, Hann replacement and peer veto stayed out.

The strict earlier screen had admitted no blocks in the original five BNO085 recordings. A later eight-recording Normal check admitted some in seven, no measured correction. The separate canonical five-recording archive counted 19 admitted blocks across slots and episodes, with no measured seated application. A nominal Q14 rounding bound of about 0.35 deg/s for a 40 ms difference cannot by itself explain the 1.85 deg/s transverse RMS in a calm selected standing example. Real motion and fusion remain possible contributors. Wireless coverage and accurate compensation are separate results.

### What a peer veto measured

The original leave-one-out rule (1.25 dpm variant) looked for coordinated motion in the other torso and thigh trackers over six overlapping ten-second windows spanning 35 s. Its purpose was to withhold suspect blocks. The headset could corroborate. A head held toward a screen can stay still during a chair turn. Of 686 blocks defined as candidates by peer agreement, 442 passed the single-sensor spectral screen. These were proxy labels. On the 159-row ICM comparison reconstructed from five recordings, each row represented one torso tracker over up to 185 s. Errors below are rate RMSE in dpm.

| Same rows | Zero rate | Single-sensor screen | With peer veto |
|---|---:|---:|---:|
| All 159 | 0.624 | 1.776 | 1.006 |
| Both produced estimates, 92 | 0.589 | 0.966 | 1.192 |
| Peer estimate withheld, 67 | 0.670 | 2.491 | 0.670 |

Only 791/2,278 blocks survived the peer rule vs 2,275 for the single-sensor screen. The 67 rows with zero or one surviving block were assigned zero. Keeping the original estimates on the other 92 and assigning zero on those same 67 would score 0.854. Thus the reported 43.4% RMSE reduction came largely from declining difficult cases. Zero throughout scored better still against this quiet reference. A live veto could keep an earlier estimate active and continue turning the avatar. Continuous subtraction also transferred neighbors' motion. With two peers their midpoint can agree with neither. With two torso trackers there is just one torso peer per target. The operating policy needs to specify what happens to previously authorized rate.

### Why matching clocks matters even for relative rates

A shared rotation `c` leaves a residual `sum((wA-wB)*c)` in a difference of two normalized averages. It cancels for every common path only when the time weights match. On 230708 at 5920 s, synchronous five-second HIP minus CHEST was -0.47 minus -6.03, or +5.56 dpm. Moving the CHEST window 28 bins (1.12 s) earlier changed it to +8.27, giving -8.74 dpm relative. The change in integrated CHEST rotation was just 1.19 deg. This modeled the stagger in the server's block schedule. The server did not directly subtract those two staggered outputs.

Across 447 complete quiet pair-blocks the median absolute shift was 1.51 dpm and p90 5.25. Adding a common 0.5 deg, 0.10 Hz sinusoid changed synchronized differences by less than 0.00001 dpm and staggered ones by +7.76. Removing 11 central bins on only one stream left -0.865 dpm with uniform weighting and -0.900 with Hann. Applying the same mask on both canceled this synthetic common component. The missing path was still unknown.

A separate forecast held a fitted relative rate for the next minute. Use the last 30 complete ten-second blocks before a ten-second guard, at least four accepted. Both trackers required full support, transverse RMS below 1.2 deg/s, 200 ms vertical RMS below 0.90 deg/s, acceleration RMS below 0.30 m/s^2 and departure from mean up below about 6 deg. Use matching weights for angular increments and board-up vectors. Fit `[g_A, -g_B]` to relative rates by six Huber reweightings at scale 2.5 dpm with unit ridge. Freeze coefficients before the test minute. Use up directions as they become available. Evaluate only the quiet support, equally weighting minutes.

Of 1,095 intact torso-pair minutes from eight ICM recordings (031027, 065729, 230708, 032604, 004611, 232252, 072652 and 023041), 56 had enough history and at least one later qualifying block. HIP-WAIST supplied 45, and 031027 supplied 33. No held-out block in these 56 had positive yaw scores for both trackers. The sensor target includes real articulation. The reference target uses negative relative correction change over the same support.

| Rate predictor | Later measured difference RMSE | Later reference proxy RMSE |
|---|---:|---:|
| Zero | 2.148 | 1.072 |
| Last endpoint difference | 2.689 | 2.129 |
| Board fit on endpoint twists | 2.203 | 1.070 |
| Board fit on uniform averages | 2.202 | 1.075 |
| Board fit on Hann averages | 2.220 | 0.800 |
| One scalar difference on Hann history | 2.219 | 0.815 |

Removing 031027 left 23 rows and reversed the proxy gain, 0.762 zero vs 0.862 Hann. Moving the training grid by 0, 2, 4, 6 or 8 s changed the sign on 24/46 common forecasts. A fixed-support +/-3 dpm injection produced 0.239 dpm RMS response error on a 2.879 dpm RMS signal. A matching real twist gives the same scalar measurements. The median second-to-first eigenvalue ratio of the design information was 0.0036. Tilting two boards together at fixed relative orientation constrains at most three combinations of six components. The later 13-recording study with different screens found 14/15 eligible pair-minutes on 031027 and only 12/77 large torso discrepancies classed as clean single-tracker outliers. Keep synchronized contrasts for diagnosis. Assigning blame requires additional evidence.

### Can we recover the angle that accumulated before learning?

The early 199 tracker-episode study reported mean exit gains of 0.07-0.12 deg for some back-integration rules, with 4.00-12.37 deg adverse spikes. Only 15 episodes both drifted at least 4 deg by the proxy and acquired the estimate mid-sit. A later, narrower Normal check used 27 seated-mode runs of at least 60 s across six recordings. Seven invalid exits left 182 body-slot episodes. Of these, 78 had sampled motion of the correction, 35 had a supported quiet block in the previous 300 s at first motion.

The six Normal recordings were 031027, 230708, 072652, 232252, 065729 and 023041. The proposed half payment was half the shortfall between the projected correction over a qualifying ten-second block and the same-direction amount already applied. Require consistent sign with the raw rate, up direction within 2 deg, no previous payment on that block and existing permission to move. With another quiet ten seconds required, only 21 endpoints changed. Mean absolute change error at exit was 2.9567 frozen, 2.9409 retaining the entry scalar for up to 360 s, 2.8507 archived and 2.8498 with half payment. The largest extra 0.083 deg worsened 065729 WAIST, already +6.844 against a +3.032 proxy change.

Even granting perfect sign and ignoring prior payments, the additional angle at **first sampled movement** is bounded by `abs(rate_dpm) * supported_seconds / 120`. It averaged under 0.0143 deg and peaked below 0.264 here. This only bounds that rule on the archived rates. For a scalar bias random walk with initial variance `s0^2`, growth `qT` and one end measurement with noise variance `R`, the linear coefficient on its innovation for the past average is `(s0^2 + qT/2)/(s0^2 + qT + R)`. It approaches half when growth dominates both other variances. A precise measurement of a constant unknown rate can give nearly one. A filtered posterior after a roll or rate step is a different problem. Half catch-up, half **forward** prediction and completing a pending target must remain separate.

## 3. Reopen the ten-minute trend experiment

nikki's question went beyond averaging stillness. Could the changes SHARK repeatedly **asks** for reveal the hidden rate, even across interrupted observations? Differentiating applied yaw mostly measures holds, rate caps and catch-up. The useful data lie before those operations. They include sparse estimates from `Svf4FastObserver` (fast) and `BackgroundReferenceEstimator` (background). The old study already tested pre-slew fits. Pairing nonconsecutive estimates over several lags and asking whether a rate recurs was a distinct proposal.

### Which evidence belongs together?

- **Earlier archive.** Server `9fe70225f`, Eq0 with fitted initial yaw, mounting and straps, recording or fallback proportions, approximately 1 Hz observer outputs. Six nine-tracker ICM-45686 recordings from nikki were 230708, 031027, 023041, 065729, 232252 and 134932. Three six-tracker BNO085 segments from user1 (060210, parts 1-3) and two from user2 (000218 and 001549) supplied other-wearer checks. Body slots were HIP, WAIST, CHEST, left and right thigh, left and right shin. Exclude absent WAIST on six-tracker setups. Arms were outside the forecast test.
- **Newer archive.** Server `bf8715616` with canonical dimensions added 231106 and 062454, making 13 captures and three modes per capture. LIVE includes ordinary seated drift, HOLD disables that estimator while other corrections can still move, and cold straps removes the warm strap seed. Cold straps says nothing about chip temperature. The separate native Viewer and per-tick reconstructions use higher time resolution. The later one-second archive loses some fast measurements, detailed below.
- **Reference.** Both use `ref_v4_3`. Eq0, the retrospective choice of intervals and a reference curve informed by later motion all limit inference. A forecast may use only received measurements after initialization while the study population still depends on future events. All scores on wearers measure disagreement with this proxy, even where an angle is supported. A positive observation weight can include a bridge. No independent board yaw, temperature history or firmware branch trace certifies a particular cause.

### Part A. Did the reference tend to continue?

The original calculation compared a line fitted to earlier reference angles with a later endpoint rate every 15 s. It set differences at reset crossings, gaps over 5 s and jumps over 5 deg to zero. History could span resets. It required 20 earlier good samples spanning at least half the lookback and reference uncertainty at most 8 deg at the decision and end. The active group had less than 20% valid sitting or lying in each window, allowing quiet standing and kneeling. Future activity and the large-sign screen were retrospective.

| Previous 600 s to next interval, old ICM active | Correlation | Same sign, all | Same sign after requiring past magnitude >=0.5 and future >=0.2 dpm | Both endpoints positive | Crossed reset |
|---|---:|---:|---:|---:|---:|
| 60 s | 0.567 | 1149/1605 | 678/804 | 700 | 915 |
| 300 s | 0.883 | 917/1025 | 606/627 | 391 | 659 |
| 600 s | 0.930 | 777/826 | 532/532 | 251 | 716 |

The long correlation exists in the fitted reference. Even dropping 023041 left 0.935 on 231 overlapping rows. But 595/826 rows originally came from that recording, and only 46 survived positive endpoints plus no reset. The 100% sign claim selects on the future. A smooth bridge can correlate the two slopes. The often cited -0.04 in [Lessons Learned, section 27](../../../LESSONS_LEARNED.md) instead concerns successive quiet gaps. Those are different comparisons.

Gemini's later canonical analysis used a different activity screen and time grid. Its overlapping 600-to-600 comparison gave 0.929 on 437 rows, all crossing resets. Within each reset it also scanned equal past and future lengths `W` with stride `2W`, fitting the past by least squares. It required below 20% inactive time in each half, less than 10% bad samples per half, usable boundaries and adequate past span. Adjacent pairs can share a boundary. Wearer, physical inputs and reference model remain shared.

| Same reset, later eight ICM recordings | Rows | Correlation | Zero / extrapolated change MAE |
|---|---:|---:|---:|
| 60 to 60 s | 326 | 0.082 | 1.00 / 1.39 |
| 120 to 120 s | 108 | 0.476 | 1.64 / 1.58 |
| 120 to 120 s excluding 023041 | 72 | 0.394 | 1.45 / 1.51 |
| 300 to 300 s | 21 | 0.611 | 3.18 / 3.20 |
| 300 to 300 s, positive observation at all three boundaries | 7 | 0.306 | 2.99 / 3.94 |
| 600 to 600 s | 0 | unavailable | unavailable |

The 60 s result uses a shorter past than the first table. These changes do not isolate overlap alone. At 300 s, using endpoint differences for the past gave 0.809 on 20 rows with its own eligibility screen. The short same-reset 60 s comparison for user1 and user2 had only 12 and six rows. Conclusions about different IMUs would confound wearer, reset schedule and activity.

### Part B. Did live estimates transfer?

The early V1 fitted a weighted linear trend with reset-specific intercepts. Alternatives included quadratic warmup, a shorter history, deadbands, damping and V3 using background alone. The older schedule treated seated or posture-held rows and periods over 10 s without a qualifying observation as gaps. It capped the rate at 3.5 dpm, the added angle at 25 deg and multiplied that angle by 0.7 on reacquisition rows. Resets cleared the angle. A past-reference comparison used different eligibility. The original 7.52 deg quadratic result and 3.70 deg heavily damped result describe those settings. Extrapolating an unconstrained quadratic from noisy estimates is a poor test of recovery from a known thermal process.

The audit changed four material interpretations.

1. Background state 2 was observed, 1 bridged. V3 selected 1 while calling it direct. A bridge can be useful for control while providing little new measurement information.
2. V3 required a clean E8 bit for HIP and CHEST. The strap replacement mask set only bits 0-5. None of 1,104 ICM, 106 user1 or 88 user2 publications had bit 8. This disabled V3 on HIP and CHEST. It made no change on either BNO085 wearer.
3. In the exported applied-angle coordinates use `wrap(fast + yc)` and background `psi` unchanged. Here `yc` is latched mounting yaw compensation. At 1171.005 s on 023041 right shin, background -18.1757 and `yc=-18.0631` became -36.2388 under double addition. Centering one source cancels a constant within an epoch. Mixing sources can introduce a large artificial step. Raw recorder and background reset counters can also differ.
4. The comparison changed which samples were called gaps. Each method sometimes judged itself on a different population. On identical rows the apparent V3 advantage disappeared.

| Earlier ICM, MAE over one-second body-slot rows | All | Own gap rows | HOLD on own rows | Method on own rows | Method on fixed 98,839 V1 rows |
|---|---:|---:|---:|---:|---:|
| Seated disabled (HOLD) | 3.424 | 98,839 | 3.812 | 3.812 | 3.812 |
| Default | 3.327 | 98,839 | 3.812 | 3.699 | 3.699 |
| Past-reference slope | 3.466 | 69,600 | 4.552 | 4.630 | 3.863 |
| V1 | 3.703 | 98,839 | 3.812 | 4.145 | 4.145 |
| V3 | 3.519 | 112,307 | 3.522 | 3.622 | 3.875 |

The often quoted 3.81 to 4.63 crosses masks. The 023041 claim of a 0.41 deg ceiling likewise compared incompatible rows. On 14,048 V1 rows across body slots, HOLD, past reference and V1 scored 2.325, 2.218 and 2.159. On 4,696 past-reference rows HOLD and past reference scored 2.221 and 1.914. A specified fit to past reference points is neither an optimal future prediction nor a physical bound. Earlier percentages of worse frames also filtered for moves of at least 0.5 deg.

Gemini independently confirmed all four issues on newer traces. On the original six recordings with the new setup, the old V3 logic scored 3.645 vs 3.566 HOLD on its own 112,308 rows, or 3.888 vs 3.848 on 100,010 fixed rows. Across eight captures, correcting source, compensation and strap eligibility gave 4.195 vs 3.717 on 106,955 fixed rows. Heavy damping and a 2.5 ratio screen brought it to 3.681. **Repairing the comparison left the reason to reject broad extrapolation intact.**

One possible explanation is a rate change when the wearer settles. In 63 of 132 earlier bouts selected for an early magnitude of at least 0.5 dpm, 39.7% dropped by more than half and 28.6% flipped sign. Those percentages can overlap. Selection on large early values, real motion, board tilt and firmware adaptation can all contribute. The fused rotations cannot identify how often firmware rest learning caused it.

## 4. Estimate the recurring slope directly

### A simple baseline first

Use only observations received by the decision. For the earlier fast stream require a changed take counter, motion, no seated posture or glance, node information at least 180 and trusted straps without suspected slip. Individual acceptance bits were unavailable. Fast timestamps approximate first saved receipt of a fit over the preceding 30 s. For background, separately require a new sequence, observed state 2, sigma at most 6.5 deg and represented time within the previous 25 s at receipt. Background windows share up to 300 s plus prior information.

Cut history at resets, relevant counter changes, compensation steps over 0.01 deg, dirty straps, pause, stabilization or sample gaps over 1.5 s. Start sources at least 31 s into the epoch. Retain the newest estimates first in 600 s, spaced at least 32 s by source time. Require span at least 90 s and latest age at most 120 s. Unwrap within that history. For each earlier-later pair form `s_ij=(y_j-y_i)/L` with separation `L` in minutes. Independent 0.5 deg endpoint errors alone imply 0.71 dpm standard deviation at one minute and 0.14 at five. Longer separation also averages over changes in the underlying rate.

Compare the latest two at least 60 s apart, oldest to newest, early and late mean angles at mean times, least squares and the median of pair slopes (Theil-Sen). For means use equal halves by count and omit a middle point. Except for two-point controls require four observations. Give every pair one vote in bins centered on multiples of 0.5 dpm. Abstain on ties. Use the median slope in the winning bin. The repeated rule further requires one winning pair to end strictly before another begins. Clip forecasts to +/-3.5 dpm. A compact histogram still needs enough history to expire old votes and remove all pairs using a bad endpoint.

| Older Eq0 fast measurements before kneel | 1988.006 s | 2287.001 s |
|---|---:|---:|
| Points / pair slopes | 11 / 55 | 7 / 21 |
| Newest age | 39 s | 9 s |
| Latest two, dpm | -0.87 | -1.17 |
| Oldest to newest | -1.11 | -1.05 |
| Early and late means | -1.02 | -1.19 |
| Straight line | -0.97 | -1.10 |
| Median pair slope | -1.09 | -1.07 |
| Repeated histogram | -1.05 | -1.07 |
| Weighted smooth peak, next section | -1.05 | -1.10 |
| Weighted forecast / reference change to 2121.000 or 2406.004 s | -2.33 / -2.61 | -2.18 / -3.16 |

Six points recur in both histories. The only new retained fast point before the second kneel arrived at 2278.002 s, 329 s after its predecessor. At 45 s thinning the first repeated peak became -0.34 and at 60 s it disappeared. On these older traces the weighted substitution changed exits from +4.64 to +2.31 and +5.78 to +3.60. The Viewer values in section 1 use different geometry and endpoints.

### Which intervals were eligible?

The earlier gap schedule used the default seated flag or more than 20 s without fresh fast or background evidence on the seated-disabled trace. Start arithmetic at the preceding saved row, end at the last gap sample or about 300 s, require at least 30 s, valid endpoints, no pause or stabilization and unchanged recorder reset count. Intervening sensor holes could remain. The trigger would only become known on the next sample. The scoring schedule can therefore credit about one second before a possible trigger.

Of 360 scheduled ICM tracker intervals, 305 survived at 67 recording/start combinations. The separate seated schedule gave 182/189 and the fixed two-minute grid 819/945. These are overlapping views. The 182 here are **earlier Eq0** rows, unrelated to the equally sized Normal catch-up sample. Five other-wearer recordings provided 51 valid gaps, 42 seated rows and 24 grid rows, with no qualifying four-point forecast.

On 69/305 gaps with a unique histogram winner, matching signs with the reference fell from 56/69 at the same past instants to 39/69 in the future. Correlation fell from 0.72 to 0.25. Requiring repetition left 32 gaps at nine starts. Future correlation rose to 0.59 with 25/32 matching signs. Only seven had formal support at both ends. On the same 32, change MAE was 2.944 frozen, 2.681 default, 3.169 latest two, 2.066 oldest to newest, 2.160 two means, 2.094 least squares, 2.059 median pairs, 2.134 histogram and 2.288 half histogram.

Replacing the archived increment only on those 32 and retaining default elsewhere changed final MAE on 305 from 2.143 to 2.082. Ten endpoints improved and five worsened by over 1 deg. On the 819 fixed intervals 40 replacements moved 3.435 to 3.427. Shifting bins by 0.25 dpm produced a worst loss of 6.41 deg in the gap comparison. At least seven observations alone selected 41 gaps where a straight line beat freezing 1.75 to 2.32. The main question became whether peak shape selects better histories than simple span, count and quality.

## 5. Weight by confidence, lag and stability

nikki proposed weighting votes by the product of the two measurement confidences and comparing the winning peak with its rivals, as in radar. The archived quality indicators have different units. For fast information `I` use `q=I/(I+180)`. For background uncertainty `sigma` use `q=1/(1+(sigma/6.5)^2)`. Both rank accepted measurements from 0.5 toward 1. Their product specifies vote mass. There is no measured probability of correctness attached to either.

Let `A` be age of the later endpoint in minutes, `L` the pair separation, `d` the exported angle step, `sigma_a` an assumed angle noise scale and `rho` a rate random-walk scale. The ChatGPT calculation spread each pair over a normalized Gaussian of width `h`. Search the density on a 0.05 dpm grid covering at least +/-12 and padding the observed extrema.

    h^2 = 2*(sigma_a^2 + d^2/12)/L^2 + rho^2*(A + L/3)
    H(b) proportional to sum over pairs of
         q_i*q_j * exp(-0.5*((b - s_ij)/h)^2) / h

The first term includes two independent angle errors and uniform rounding. Integrating a rate random walk gives the `L/3` term from the average of `min(u,v)` over a square of side L. Further aging adds A. With illustrative `sigma_a=1 deg`, `d=0.0001 deg` and `rho=0.2 dpm/sqrt(min)` a fresh pair has widths 1.42, 0.38 and 0.39 dpm at 1, 5 and 10 min. The mathematical minimum near 6.7 min depends on those assumptions. Shared endpoints, mounting errors and genuine rate shifts invalidate a naive independent-pairs interpretation.

| Same 85 fast-eligible gaps at 16 starts | Change MAE | Final MAE |
|---|---:|---:|
| Freeze | 2.038 | 2.274 |
| Archived default | **1.900** | **2.019** |
| Oldest to newest | 2.389 | 2.402 |
| Straight line | 2.244 | 2.272 |
| Quality-weighted line | 2.235 | 2.273 |
| Fixed width 0.25, equal votes | 2.296 | 2.369 |
| Fixed width plus quality | 2.452 | 2.529 |
| Time-dependent width, equal votes | 2.230 | 2.308 |
| Time-dependent width plus quality | 2.226 | 2.297 |

Mean fast quality ranged only 0.55-0.72 across eligible histories. Adding quality changed 30 time-aware peaks, none by more than 0.10 dpm. Half rate gave 1.996 change MAE. Retaining default outside these 85 gave 2.221 final over all 305 vs 2.143 default. The weighted estimate matched past sign 65/85, future sign 43/85. Background alone on a different 91 eligible gaps gave change MAE 1.926 default, 1.866 weighted, 1.840 linear and 1.760 median. At 301 s separation only two background points fit in ten minutes.

### Confidence in the peak

Compare the strongest competing local maximum and the density at zero with the peak, ratios `r2` and `z`. Set `r2=0` if absent. Measure contiguous full width at half height `W`, maximum shift `D` deleting one point and all its pairs, and difference `S` between modes in early and late halves. At the peak distribute half each pair's contribution to each endpoint. With normalized shares `u_i`, define `nEff=1/sum(u_i^2)`. This measures concentration, with no independence guarantee.

The first fixed rule required six points, `r2,z <= 0.5`, `abs(rate) >= W/2`, `D <= abs(rate)/2` and `S <= abs(rate)`. Of 85 eligible gaps it selected nine at six starts. Six large wins all came from HIP and WAIST at three starts in 023041. The other three calls worsened, two by over a degree. Averaging the called rows gave a 0.848 deg gain. Weighting the six starts equally gave **0.363 deg harm**. Requiring a fresh qualifying estimate 32-300 s after exit would drop every loss. That condition uses the future.

A separate study ranked eligible histories by

    score = (1-r2)*(1-z)*sqrt(nEff)/(0.5 + W + D + S)
    joint = min(score_fast, score_background)/(1 + abs(b_fast-b_background)/0.5)

The joint rule required nonzero equal signs and used the fast rate. The 0.5 scale is in dpm. Learn each cutoff from eligible 120 s grid histories in the other five recordings using a linearly interpolated quantile, include ties and require a positive score. The grid begins at 120 s and advances every 120 s. Apply the same cut to the held-out recording and, separately, to its seat and gap schedules. The percentages describe training ranks. They do not specify false alarms or guarantee the same coverage on the next recording.

| Unadjusted ranking on 819 grid rows at 117 starts | Calls / starts | Final wins / losses >1 | Worst loss | Mean gain over 819 |
|---|---:|---:|---:|---:|
| All fast | 122 / 22 | 21 / 34 | 4.98 | -0.060 |
| Top 25% fast | 34 / 13 | 12 / 9 | 4.22 | -0.005 |
| Top 10% fast | 19 / 7 | 9 / 3 | 2.43 | +0.011 |
| Top 5% fast | 12 / 6 | 8 / 1 | 1.90 | +0.012 |
| Top 2% fast | 11 / 6 | 8 / 1 | 1.90 | +0.013 |
| Top 1% fast | 9 / 5 | 7 / 1 | 1.90 | +0.011 |
| Above training maximum | 1 / 1 | 1 / 0 | 0 | +0.002 |
| Top 2% joint | 4 / 2 | 4 / 0 | 0 | +0.008 |
| Require no large training losses plus mean gains against both controls | 1 / 1 | 0 / 1 | 1.90 | -0.002 |

On the same 19 fast calls the oldest-newest and weighted estimates both scored 1.728 final MAE to three decimals, vs 2.206 default. Early and late means did better on change, 1.064 vs 1.196 weighted. Seventeen calls and all nine large gains came from 023041. All four joint wins were HIP and WAIST at 1920 and 2040 s around **one kneel**, reusing eight of ten observations in each second history. None of the 11 fast or four joint top-2% calls had formal yaw support at both ends. Across the 11, 94 observation uses reduced to 52 distinct tracker-time measurements.

### Try to break the apparent win

- **031027 WAIST, 881-1181 s.** Fast and background predicted -1.35 and -1.40 dpm. The fast peak had no competitor, `z=0.158` and `D=0.20`. The next proxy change was +0.69 deg. Replacing the default -0.38 with -6.75 cost 6.37 deg. Both endpoints lacked formal yaw support. The sources share sensor inputs and geometry.
- **065729 left thigh.** At 1080 s the fast and background rates were +0.95 and +0.90. The board-up direction was already 84 deg from prior windows. A two-minute substitution cost 1.90 deg. Starting at 1070 s, the initial difference was only about 5 deg but changed by 92 deg in ten seconds. Through 1371 s the loss reached 4.77. Removing one point moved the peak only 0.05 dpm. Removing the later cluster moved it 0.50.
- **232252 CHEST, 937-1043 s.** Default already moved +2.97 toward +3.00. The forecast of +2.12 lost 0.85 deg despite the correct direction.

After seeing these misses, a diagnostic scaled each subsequent one-second increment by `max(0,dot(current_board_up, historical_up))`. The historical direction averaged normalized means over the 30 s preceding each retained fast receipt. Existing accumulated angle remained. This models a bias along the earlier mean up with a conservative cutoff on negative alignment. It only uses the new orientation as it arrives. On 065729 the long loss dropped to 0.55 vs 4.75 with entry tilt alone. On the top 2% grid the same 11 calls now had eight large gains, zero large losses and one small loss. Every large gain came from 023041. Final MAE over 819 went from 3.435 to 3.420. Reversing sign gave 3.475. Using just the sign at 1 dpm gave the same eight large wins and zero large losses on the separate nine selected gaps.

An independent reconstruction of the selection score and cutoffs matched the original decisions and found no future receipt among 13,539 retained sample rows. **Remove 023041 from both threshold formation and evaluation**, and the top 2% fast rule selected two of 679 grid rows, both worse, one by 0.001 deg. It selected five of 227 gaps, moving 1.987 to 1.999. The 031027 WAIST score of 0.731 had missed 0.835 but cleared the revised 0.420. Tilt adjustment still forecast -5.08 deg and cost 4.70. The joint rule admitted it too. Even the original joint rule admitted this loss if the lower neighboring order statistic replaced the interpolated cutoff.

Finally, let the extra effect survive contiguous grid boundaries. Resetting to the archive at each start gave 8/0 large wins/losses. Clearing it on a qualifying receipt in an abstained interval gave 8/1. Keeping subsequent archived increments unchanged gave 8/7 with a 5.04 deg worst loss. HIP on 023041 gained 4.49 deg at 2400 s and lost 4.49 at 2640 s. These stress calculations demonstrate why a detachable contribution needs explicit accounting through reacquisition. A real feedback controller can respond differently.

## 6. What the synthetic controls say about confidence

### Resolution and dither

The ADC analogy raised two separate questions. Quantization can create spurious peaks. Repeated noisy measurements can also recover a real sub-step signal if the rounding process permits it. The historical tests simulated estimated correction angles. They never measured the internal ADC resolution.

- In 1,000 wrapped histories per condition with a +0.5 dpm trend, a hard 0.5 dpm histogram scored 0.105 dpm mean absolute error when centered on the trend and 0.216 when shifted half a bin, counting ties as zero output. Rounding the same inputs to the archive's 0.0001 deg export step left weighted error unchanged at 0.10145. Halving the search grid from 0.05 to 0.025 dpm on the real 85 moved change error from 2.226 to 2.222 deg.
- With noiseless +0.25 dpm ramps, random phase and deliberately coarse 2 deg quantization, the median pair slope was zero in 2,655/5,000 first looks. The smooth weighted mode averaged 0.242 dpm. Uniform +/-1 deg dither **before** quantization brought the mean to 0.250 while worsening absolute error from 0.051 to 0.084. This gives no reason to add noise to saved rotations.
- In the synthetic +0.5 dpm test the time-aware peak gave 0.103 dpm error, adding quality gave 0.101 and weighted least squares 0.099. A +5 deg outlier at the lowest quality improved from 0.138 to 0.125 with weighting. At the highest quality the same weighting worsened 0.143 to 0.162. For `y=0.5*t + 0.07*(t-8.75)^2` with t in minutes, the final slope at 8.75 min is +0.5. The weighted mode averaged -0.104 and the weighted line -0.145. Even precise long-baseline estimates can point away from the current rate.

### Pairs and repeated searches

For n independent equal-variance angle errors, all pair differences together have rank at most n-1. The mean pair slope weighted by squared separation equals ordinary least squares. The identity `sum_{i<j}(t_j-t_i)^2 = n*sum_i(t_i-mean(t))^2` shows that pretending those pairs are independent gives only `2/n` of the true variance. In 50,000 Gaussian histories a nominal two-sided 1% test fired 19.72% vs 0.98% with correct variance at n=8, and 36.27% vs 1.03% at n=16. This identity concerns the mean. The mode needed a separate calibration.

The null study used eight points per look, nominally 75 s apart, each 6-24 s early with uniform jitter. Twelve looks share seven of eight points at adjacent opportunities, giving 19 unique points per session. Quality q was uniform from 0.51 to 0.99. Gaussian angle noise had standard deviation `sqrt(0.75/q)` deg. The colored alternative used correlation `exp(-lag_minutes/3)` before scaling. The P0 comparisons used 5,000 calibration and 5,000 separately generated evaluation sessions. Score `P0=10*log10(H_peak/H_zero)` after searching the full curve. Use the maximum across 12 looks for session calibration. Pass when `(1 + count of calibration scores at least as large)/5001 <= 0.01`.

| Calibration and evaluation | P0 cutoff, dB | False first looks / 5,000 | False sessions / 5,000 |
|---|---:|---:|---:|
| Independent first look, independent evaluation | 0.729 | 47 | 459 |
| Independent session, independent evaluation | 1.212 | 2 | 51 |
| Independent session, colored evaluation | 1.212 | 72 | 551 |
| Colored session, colored evaluation | 2.134 | 6 | 54 |

Under independent zero drift **4,978/5,000 first looks had no second peak**. The first cutoff yielded 0.94% false first calls and 9.18% false sessions. A signal-to-noise ratio measured across simulations answers a different question. For a known +0.5 dpm, squared mean output shift divided by null variance gave 11.74 dB for the mode and 12.19 for weighted least squares under independent errors, 9.31 and 9.61 with correlation. Neither calibrates one observed peak.

### Compare the slope with a jump

A step shifts every pair crossing it. A useful rival was two constant levels with a break at any of the seven possible splits. Let `C` be the residual sum of squares around the weighted mean with weights `q/0.75`.

    J = min_split [ C(y_before) + C(y_after) ] - C(y - b*t)

Positive J favors a line of proposed slope b. With the larger 1% session cutoff of the independent and colored families, a random 2-6 deg jump caused at least one P0 call in 2,608/5,000 sessions. J with the histogram reduced that to 145 and J with weighted least squares to 146. Cluster offsets still fooled it. On the real nine fixed-rule histories the line fit better than a jump even on all three misses.

A stricter sweep used the maximum per-method threshold over six calibration families including jumps, four-point offsets, 10% additive outliers of 4 deg standard deviation and alternating branches. At 1%, J with the histogram selected 3,646/5,000 first looks at +1 dpm and just 129 at +0.5. **Keep the entire past fixed and branch the future.** The same 3,646 calls helped when +1 continued and each cost over 1 deg in two minutes if it stopped or reversed. Across all 5,000, continuation gained 1.316 deg over freezing and a stop or reversal lost 1.503. Better historical detection cannot answer this last question.

## 7. The canonical 3D comparison and the timing audit

The [earlier anchor proposal](../../../LESSONS_LEARNED.md) joined confident walking measurements to infer a board-fixed bias through gaps. The recorded prior work reported 7.8 to 1.6 deg on stronger 5-10 dpm cases and considered an Allan-based deadband around 2.2 dpm. Keep those as historical design leads. The current recordings do not establish that a real cold BMI270 would reach a warm ICM result. A new measurement of temperature or bias evolution would change the prediction problem.

[Gemini's later study](../Gemini/02_RECURRING_SLOPES_AND_CFAR_RESULTS.md) used the 13-capture canonical archive described in section 3. The audit below separates the published 0/42 and 0/273 results from the moving-only comparison and checks the proposed 79% attribution. Its branch called Analysis F supplied the eight-recording ICM comparison. ChatGPT's audit reconstructed its controls and clock ordering. These are offline arithmetic on replay traces. The server never ran this M4 overlay.

### Reconstruct the comparison

1. **Fix the population first.** For Analysis F, retain valid one-second rows with fresh slot, no global bad flag, pause or headset off. Find same-reset runs at least 15 s long without qualifying direct evidence. Outside posture hold, direct means valid background state 2 within 20 s of its represented time or a qualifying fast result in the last five seconds. A posture hold can therefore keep a gap open through a direct receipt. This yielded 776 tracker gaps at 188 starts and 108,193 rows. Future duration, offline freshness and alignment help define the evaluation mask. They cannot authorize a live forecast.
2. **Form anchors.** Keep new observed background solves with matching epoch, strap weight at least 0.9 and sigma at most 6 deg, floored at 1. Keep accepted new fast observations outside posture hold with the same strap minimum and information `I>=180`. Use `clip(60/sqrt(I),2.5,6)` deg uncertainty for fast. Merge fast points over up to 20 s using inverse-variance weighted circular angle and weighted time, last receipt for availability and block sigma floored at 2 deg. Thin background estimates at 30 s, then the combined stream at 20 s, keeping the smaller sigma on close neighbors. Unwrap within a 600 s represented-time history. **Truncate by receipt before grouping or thinning.** This last requirement corrects the original ordering.
3. **Fit controls.** Use two endpoints at least 60 s apart, weighted and ordinary lines, median pair slopes (M1), discrete and smooth modes (M2). In this study smooth pairs required lag at least 30 s, magnitude at most 12 dpm and at least three eligible pairs. On the -8 to +8 grid with 0.05 dpm steps, refine the peak by a local parabola. The variable-width version used `h=max(0.15,sqrt(sig_i^2+sig_j^2+0.25^2+0.75^2*L)/L)` and vote area `c_i*c_j/h^2` with `c=1/(1+(sig/3)^2)`. L is minutes. These working scales differ from section 5. The 0.25 deg term is an assumption.
4. **Check the mode.** The second-level M2 rule required peak-to-rival and peak-to-zero ratios at least two, a rival at least 0.75 dpm away if present, and `abs(mode)/max(0.15,FWHM/2.355)>=1.5`. Require agreement in at least two and at least 60% of successive intervals at least 30 s long. These can share endpoints. Leave one anchor out (LOAO) in turn, requiring at least four initially, no sign change and shift at most `max(0.50 dpm,0.40*abs(mode))`. This checks stability of the **one-dimensional** peak.
5. **Fit the board vector (M3).** With R mapping board to room, `g=R^T eY` is room up in board coordinates. Normalize each one-second mean direction and integrate it over elapsed minutes to form `phi`. Model unwrapped correction `y_i = c0 + phi_i^T b + residual`, where b has correction sign. With at least three anchors spanning at least 45 s, center both y and phi under the current weights to remove c0. For n anchors over T minutes start with `w_i=1/(sig_i^2+0.75^2*T/n)`. Use five weighted ridge solves with Huber reweighting at 3 deg and isotropic prior scale 2.5 dpm. Cap the vector norm at 6 dpm.
6. **Project and compare.** With centered design X, weights W and `lambda=1/2.5^2`, define `A=X^T W X`, `P=(A+lambda*I)^-1` and `C_null=P A P=P-lambda*P^2`. Project `v=g^T b` and screen `abs(v)/sqrt(max(1e-12,g^T C_null g))`. Actual M4 required ratio at least 2.5 and angular RMS above 1.2 deg/s, with no deletion test. Freeze the fit at entry. Apply the last completed bin's increment `v*dt/60` to the next sample on top of LIVE. Withholding stops new increments and retains the offset. Each gap starts anew. A call in the audit means an actual nonzero offset on at least one scored row.

Along an eigenvector with measured information `a`, the null variance is `a/(a+lambda)^2`. As information vanishes this tends to zero while posterior variance `1/(a+lambda)` tends to the **full prior variance**. The null ratio measures fitted fluctuations under a particular fixed-weight noise model. It cannot certify an unmeasured axis, independence of overlapping anchors or future persistence. This is especially important after a roll. The older server work on bounded posture history already recognized the danger of dropping posterior uncertainty.

### What the original threshold sweep measured

The original sweep varied several gates together. For 1D, a nominal amplitude score used `20*log10(abs(mode)/SE)` with a weighted-line error model including random walk. Peak-to-rival and peak-to-zero density ratios used `10*log10`. For 3D use `20*log10` of the directional ratio. The table gives selected counts out of 776 and increases in **gap-average** absolute error over the seated-disabled parent, before the clock audit.

| Historical screen | Calls | Losses >1 | Worst mean loss |
|---|---:|---:|---:|
| 1D, 6 dB with rival/zero margins 3/1.5 dB | 49 | 5 | 9.21 |
| 1D, 9 dB with margins 6/3 | 28 | 3 | 2.25 |
| 1D, 11 dB with margins 6/3, deletion and interval checks | 8 | 1 | 2.25 |
| 1D, 15, 18 or 20 dB with stricter margins | 0 | unavailable | unavailable |
| 3D, 6 dB | 73 | 3 | 7.35 |
| 3D, 8 dB | 46 | 2 | 1.19 |
| 3D, 8 dB plus 1D deletion | 42 | 0 | 0.61 |
| 3D, 11 dB | 19 | 0 | 0.36 |
| 3D, 14 dB | 5 | 0 | 0.32 |
| 3D, 17 or 20 dB | 0 | unavailable | unavailable |

The 11 dB 1D miss was 031027 WAIST. The loss of coverage at high thresholds describes these histories, scales and screens. It supplies neither a calibrated constant false-alarm rate nor a universal 11-14 dB Cramer-Rao limit.

The reported M2 correlation increase from 0.354 to 0.842 changed the population from 223 to 17 gaps. On those same 17 of at least 45 s at 13 starts, first-last gave 0.837 correlation and 0.632 dpm MAE, two means 0.819 and 0.655, weighted mode 0.842 and 0.617, and ungated 3D at entry 0.849 and 0.587. Each got 16/17 signs and all 13 moving signs. Eleven moving cases survived the additional future-magnitude screen. With receipt filtering first, first-last and mode gave 0.729 and 0.727 on 19 selected cases. Dating background measurements correctly gave 0.751 and 0.791 on 18.

The original moving-bout decomposition used 1.56 deg zero change error, 1.30 extrapolating the previous fitted reference slope and 0.33 fitting a line through the **future** reference changes. The reported `79%` is `(1.30-0.33)/(1.56-0.33)`. It measures the fraction of this particular hindsight improvement left unrealized. Attribution to irreducible nonstationary hardware drift would require ruling out model, selection, timing and reference error. Similarly, a hindsight board fit scored 2.57 vs 2.77 for an in-gap line on tilted bouts, while fitting 3D only to past reference increments gave 5.54 vs 4.30 HOLD. A good retrospective fit need not transfer.

### Which rule actually had zero large losses?

| Historical calculation on same 776 gaps | Parent | Calls | Pooled MAE including abstentions | Gap wins / losses >1 | Worst mean loss | Exit losses >1 |
|---|---|---:|---:|---:|---:|---:|
| OP2b, 8 dB plus 1D deletion, no motion filter | HOLD | 42 | 3.6450 to 3.6000 | 9 / 0 | 0.609 | 3 |
| M4, moving, ratio 2.5, no deletion | LIVE | 47 | 3.6223 to 3.5814 | 9 / 2 | 1.185 | 6 |
| Combine 8 dB, deletion and motion | LIVE | 42 | 3.6223 to 3.5797 | 9 / 0 | 0.614 | 3 |

The **0/42** figure cited with 0.609 deg worst mean loss belonged to OP2b and counted gap means. Ten of those means still worsened slightly. All three rows had a worst exit loss of 3.826 deg. The original 18.1% worse figure compared M4 with HOLD on 5,530 samples in called gaps. Against its actual LIVE parent 929/5,530 worsened, 267 by over 1 deg. A literal freeze at LIVE entry gives 3.8231 over all 108,193 rows. The controller used as parent changes the question.

### A future receipt erased an earlier observation

| M4 against LIVE on fixed ICM rows | Calls | Pooled MAE | Change MAE | Gap losses >1 | Exit losses >1 | Worst exit loss |
|---|---:|---:|---:|---:|---:|---:|
| LIVE alone | - | 3.62233 | 1.95493 | - | - | - |
| Original ordering | 47 | 3.58145 | 1.92186 | 2 | 6 | 3.826 |
| Cut by receipt first | 48 | 3.62228 | 2.12215 | 2 | 7 | 13.663 |
| Also use LIVE observations | 48 | 3.62228 | 2.12215 | 2 | 7 | 13.663 |
| Also date background at represented knot | 52 | 3.62357 | 2.12356 | 2 | 7 | 13.865 |

At 1085 s on 031027 right shin a fast estimate of +18.32 from 1082.004 was available. A background estimate of +17.20 represented 1079.771, used inputs through 1095.002 and appeared at 1096.007. Thinning by quality over the whole recording removed the earlier fast point. The receipt test then removed the later point too. Four observations survived, with maximum directional ratio 1.41. Cutting by receipt first correctly kept five and raised the ratio to 3.46. It exposed a bad forecast the original arithmetic had hidden. A separate intercept-plus-three-axis reconstruction reproduced it.

That one frozen fit lasted through 2850 s. The gate admitted 443 of 1,765 increments in 148 bursts, median length two seconds. Of those increments 434 were in seated mode. The seated estimator's counter rose from 23 to 204. The extra angle stayed through quiet periods, then resumed accumulating. LIVE moved +3.39 against -0.63 reference change. A +21.34 overlay turned signed exit disagreement from -3.84 to +17.50. Only 17/1,766 rows had positive reference support. Median board tilt from entry was 57.65 deg, contradicting the original assumption of a vertical unchanged shin. No firmware rest state was logged.

Across the archive, cutting by receipt first changed 54 histories and seven M4 exit offsets. Dating background at the represented instant instead of the window end changed 476 histories and six admission decisions. Dropping offline validity flags from anchor screening changed no eligible receipt lists. The duration mask still uses hindsight. Waiting 15 s before fitting left 51 calls and an 11.51 deg right-shin exit loss. Limiting accumulation to 120, 300 or 600 s after entry left +2.91, +4.98 or +9.20 deg on the shin. Each improved pooled absolute error while worsening change error. Paying down an unrelated inherited discrepancy can reward the wrong rate.

### Hold the gate fixed and swap only the rate

On M4's admitted seconds, use the same LIVE parent, same integration times and same withholding. Average over **all seconds of the called gaps**, including quiet seconds inside them. Columns differ in population. The last three columns use receipt-first, LIVE input and represented background times.

| Rate | Original 47 MAE | Receipt-first 48 MAE | Corrected 52 MAE | Corrected change MAE | Corrected gap / exit losses >1 |
|---|---:|---:|---:|---:|---:|
| LIVE | 4.000 | 4.271 | 4.165 | 2.768 | - |
| First-last | 3.211 | 3.525 | 3.350 | 3.964 | 2 / 8 |
| Early and late means | 3.222 | 3.246 | 3.131 | 3.393 | 2 / 7 |
| Weighted 1D peak | 3.204 | 3.191 | 3.139 | 3.455 | 2 / 7 |
| First-last times positive alignment with past mean board-up | 3.215 | 3.164 | 3.110 | 3.300 | 1 / 7 |
| M4 | 3.200 | 4.270 | 4.182 | 5.089 | 2 / 7 |
| Reverse M4 | 5.001 | 7.853 | 7.684 | 4.939 | 15 / 27 |

Reversing sign strongly hurt final agreement. Direction carried some information. The original methods nearly tied. After clock correction the simpler estimates often covered more inherited error, but every listed forecast increased pooled change error over LIVE on these 52. Only 25/52 had positive reference weight at both ends. Thirty had ordinary LIVE movement over 0.5 deg net. These were gaps in a particular observation screen, frequently with other control active.

### Now let each method select its own opportunities

Use the corrected clocks, retained one-second archive and all 776 gaps with LIVE fallback. Here the difference includes the selector. The 3D deletion variant refits with each anchor removed, requiring at least four initially and unchanged projected sign within the larger of 0.5 dpm or 40% of the original magnitude on each proposed step. The posterior variant additionally requires the directional ratio computed with P to reach 2.5.

| Method | Calls | Pooled MAE | Change MAE | Gap wins / losses >1 | Exit losses >1 | Worst exit loss |
|---|---:|---:|---:|---:|---:|---:|
| LIVE | - | 3.622 | 1.955 | - | - | - |
| Moving first-last | 426 | 3.757 | 2.504 | 39 / 47 | 96 | 30.70 |
| Moving stable 1D peak | 35 | 3.543 | 1.893 | 7 / 3 | 7 | 5.25 |
| First-last on those 35 calls | 35 | 3.542 | 1.890 | 6 / 3 | 7 | 4.30 |
| Moving one-axis ridge along historical up | 51 | 3.554 | 1.938 | 10 / 3 | 9 | 6.07 |
| 3D with motion screen only | 390 | 3.525 | 2.184 | 26 / 16 | 44 | 18.58 |
| 3D with directional ratio only | 52 | 3.966 | 2.479 | 10 / 2 | 7 | 50.92 |
| M4 | 52 | 3.624 | 2.124 | 9 / 2 | 7 | 13.87 |
| M4 plus 1D deletion | 48 | 3.581 | 1.927 | 9 / 1 | 6 | 4.31 |
| M4 plus 3D deletion | 49 | 3.582 | 1.927 | 9 / 1 | 6 | 4.31 |
| M4 plus posterior check | 46 | 3.571 | 1.957 | 7 / 0 | 5 | 2.53 |

The posterior check is exploratory. It removed large **mean** losses on these rows while retaining five large **exit** losses. Deletion blocked the 031027 shin failure. With 023041 removed, M4 plus 1D deletion still made 27/638 calls and moved 3.851 to 3.831 with three large exit losses. The receipt-first result without deletion changed 3.851 to 3.879 without 023041, but 3.158 to 3.114 without 031027. Long recordings and a small set of repeated starts dominate the result.

### Return to 023041 with actual receipts

The fast new-result flag in the one-second research export followed a strap revision. Over 1900-2287 s it marked 18 results and five HIP acceptances. The per-tick trace found 71 distinct results and 20 acceptances. The broad comparisons above still inherit this thinning. Native replacements were available for selected 023041 intervals. They change anchor history while retaining the one-second motion and application grid.

| HIP, each window restarted at entry | 1988-2121 s | 2287-2406 s |
|---|---:|---:|
| Original M4 entry rate, dpm | -1.08 | -1.36 |
| Native M4 entry rate | -1.07 | -1.13 |
| Native first-last rate | -0.99 | -1.22 |
| Native M4 extra angle | -2.35 | -2.15 |
| Reference change | -2.61 | -3.16 |
| LIVE signed exit to M4 overlay | +4.81 to +2.46 | +6.48 to +4.33 |

The original **4.71 to 1.92** HIP result spans 1955-2265 s, including upright recovery. First-last scored 1.86. With native receipts M4 scored 1.97 and first-last 2.17. Later in the same recording, restarting at 2577 s after the last qualifying fast receipt aged out, the independent reconstruction found all 96 steps through 2673 passed the 3D deletion test. A background bridge had already moved LIVE in the same direction. The extra prediction made HIP 1.05 deg worse on average and 2.14 worse at exit. Stable historical evidence can still duplicate an existing correction.

### What transferred to other wearers?

The separate six-tracker analysis counted 137 user1 and 136 user2 gaps, requiring at least 15 s since an anchor and excluding observed background rows. Its strict 3D rule **acted zero times**. The shorthand 0/273 means no interventions to assess. At a looser ratio of 1.0, user2 had 11/136 calls with two mean losses above 1 deg. An unfiltered smooth 1D rule made 27/136 calls, with four such losses and a worst gap loss of 9.46. Short reset epochs, frequent activity and limited quiet data reduce history even with larger apparent drift.

Applying the corrected Analysis F definition to the same other wearers yielded zero calls on 141 user1 gaps and one on 154 user2 gaps. On 000218 HIP, 469-490 s, three anchors led to +1.20 added against -2.15 reference change, costing 0.59 mean and 1.20 at exit. Deletion or posterior screening removed the call. Neither population gives a useful safety estimate.

The cold-strap comparison had seven captures with actual convergence and six dormant ones. On 429 unguarded converging pairs the median and p90 discrepancy from reference slope were 1.01 and 4.64 dpm. An unguarded 3D variant incurred up to 5.60 deg harm. Requiring strap weight at least 0.9 retained 351 of 452 anchors and removed measured harm for the gated 3D variant on this sample. The simple and raw smooth forecasts still caused losses. This tests leakage from changing geometry, with no evidence about thermal startup.

## 8. Confidence and decisions

**Established in these traces.** The HIP sawtooth had both a pre-existing correction discrepancy and later change. Earlier fast and background measurements contained a recurring direction before the two kneels. Comparing fast estimates from 1948.01 and 2277.01 s in the canonical reconstruction gave -1.23 dpm. The background pair known before and after the first kneel represented 1934.76 and 2249.76 s and gave -1.88. These span the kneel and upright motion. Earlier claims of independent corroboration overstated what two solvers sharing sensors provide.

**Useful as a hypothesis.** Score a previously estimated rate against holding, reversing and simple alternatives on **new physical evidence**, starting at the same angle. The [movement and shadow study](03_MOVEMENT_AND_SHADOW.md) found late support for a relative direction on the second kneel. It could not reliably assign the turn to HIP or establish the magnitude. Scoring a completed gap after reacquisition and trusting the next gap also had little coverage. A strict 3D variant acted on only 16 of 659 gaps and tied LIVE to two decimals. A clean prior alone cannot choose whether to continue a correction.

**Decision for the next test.** Retain the simple controls and clock checks. Keep automatic forecast carry, blanket completion of old targets and retroactive catch-up out of the proposed first intervention. Check silently whether the **currently applied quiet correction** remains supported. Compare reducing stale influence with the same unmodified LIVE trajectory through the next real acquisition, including the cost of withdrawing a useful rate. The [observer plan](04_OBSERVER_AND_TESTS.md) separates that test from authorizing a new 3D contribution and from the proposed stronger signed bias, doubled drift and curved warmup controls. Independent yaw and firmware measurements are needed to distinguish real movement, board bias and tracker-side adaptation. No result here establishes a universal floor, a safe release law or a deployment threshold.
