# Signal Debug Protocol

**What happened physically, what could the system infer, and where did its response first depart from the evidence?** Use the same reasoning to investigate a failure or evaluate a new idea. Choose the comparison that answers Nikki's question.

## 1. Define the question and check prior work

- Identify the behavior, the quantity being estimated and the point in the process that matters. Separate the observation from proposed explanations. What would each explanation predict, and which observation could distinguish them?
- Ask the Knowledge Base (KB) about prior attempts, rejected explanations and constraints. If KB is unavailable, divide searches of `LESSONS_LEARNED.md`, `progress.md`, project docs and research reports among read-only Workers according to the volume of material.
- Look for the same behavior in other recordings. Check why earlier tests missed it and whether another module already solves the problem.

## 2. Reconstruct the physical event

When verification depends on what the recording can reveal about signal quality, motion, tracker placement, body dimensions or heading, use the [SHARK microscope handbook](MICROSCOPE_HANDBOOK.md). Follow the disputed quantity through the whole recording, including when live and reference agree. Show what the motion establishes locally, what other joints or earlier and later movements add, and what remains uncertain. Choose the methods and depth that could change the answer.

1. **Start with the recording.** Check raw signals and metadata before, during and after the event. Distinguish genuine motion, physical contact or strap movement, dropouts, recording artifacts and intentional bad resets. Use narration and labels as clues, check them against the signals and record the cleaned narration and any new findings in the timeline.
2. **Check the body model.** Confirm that the correct profile is saved and that the proportions actually used are consistent with the wearer and the recording. The verified `nikki`, `user1` and `user2` profiles in `etalon/user_proportions.json` are part of the reference hash. Keep them intact unless a change is requested. Consult `etalon/user_proportions_segments.json` and [the canonical audit](../results/research/CANONICAL_USER_PROPORTIONS_REPORT_20261210.md). For new users, follow Section 3 of that audit with `tools/check_user_proportions.py` to verify and save the profile.
3. **Check the reference.** Inspect mounting rotation, local strap offset and full 3D continuity across software resets. Test the disputed quantity against an independent physical observation wherever possible. Live and reference can share an error. State what the observations constrain and what remains ambiguous.

## 3. Trace the evidence through the system

Work in an isolated copy unless directed otherwise. Reproduce the original conditions first. Compare versions on the same motion, inputs, starting state and processing stage. Change one relevant factor at a time to distinguish competing explanations.

- **Available signals.** Which signals could distinguish the possible physical states, and when? Consider each affected quantity separately. A live estimator can use evidence up to that instant. An offline reconstruction or batch calibration can also use later samples in its recording.
- **Evidence used.** Follow the cue through sampling, filtering and selection. What survived, what was rejected or never extracted, and why? Check the raw evidence even when both versions rejected it.
- **Applied result.** Compare the underlying estimate, the correction after smoothing or gating and the pose actually delivered. Locate the first divergence and trace its effect forward. Test the proposed cause by changing it in isolation and checking whether the predicted effect follows.

For live tracking, keep the Normal replay. Equalize from `t = 0` to isolate divergence and recovery from a common start. Replay with software resets ignored to separate drift from reset effects, then inspect each original reset transition. Compare with raw IMU, Stock and holding the previous estimate. Judge the fix under the original conditions.

## 4. Classify the cause and choose where to act

Distinguish **Noise**, **Bad Data / Artifact**, **Unobservable Physical Limit**, **Bad Test / Masked Metric** and **Real Physics Bug**. If the evidence cannot yet distinguish them, identify the missing observation. Change production math to fix a demonstrated physics bug or to implement an agreed algorithmic improvement supported by physical evidence.

| Finding | Where to act |
|---|---|
| An equation or filter breaks a physical invariant | Correct the equation or coordinate representation in that block. |
| A quantity lacks usable evidence | Hold that component cleanly in the decision layer while allowing supported updates elsewhere. |
| Input freshness, units or validity are wrong | Enforce the sensor or transport contract at the input boundary. |
| A test rewards the wrong behavior or hides the failure | Correct the test or metric against independent evidence. |
| A new capability is needed | Record it as a separate design decision. |

## 5. Verify the effect and judge its significance

For an offline reconstruction, [challenge the answer](MICROSCOPE_HANDBOOK.md#5-challenge-the-answer) with an observation kept out of the fit where possible. Before relying on a substantial investigation, have an independent reviewer look for missed evidence or an alternative explanation that could change the result. Revisit material gaps even when no code change is planned. If independent evidence runs out, state which conclusions remain conditional.

Prototype an agreed fix in isolation. Prefer continuous physical control and simpler equations. Justify thresholds from the signal. Avoid timing workarounds, stacked flags and tuning to one clip. Check sibling modules for the same failure mechanism.

- Start with the smallest case that exposes the problem. Show that the same check detects the original failure and measures the candidate's effect for the expected reason. Expand to other movements, recordings and users, including cases outside the design examples.
- For full verification, inspect continuous `Online - Ref` curves across the entire corpus in Normal and Equalized modes. Retain the full error, then examine when each version could have prevented or corrected it. Explain every worsening and distinguish regression from a previously hidden error.
- For example, a long interval without usable evidence can amplify the cost of an earlier mistake. Compare the last opportunity to get the angle right, the behavior while evidence was absent and the speed and accuracy of recovery when it returned.
- Apply [Agent Brief Section 2](AGENT_BRIEF.md#2-signal-first-engineering-workflow) for physical scale, measured uncertainty and acceptance. Add a regression check where coverage failed. When the evidence establishes a physical limit, state exactly which quantity and interval it affects. Stop trying to extract that information there and continue where the evidence supports it. Ask Nikki when a trade-off needs a decision.

## 6. Report the answer

Save the evidence, measurements, rejected explanations, limitations and decisions in the requested location or `to_delete/`. Send the report path and a short summary to the responsible manager and active KB so relevant findings reach other teams.

Answer Nikki's original question in plain physical terms. Explain what changed for the wearer, which evidence supports the explanation and what remains unresolved. Use only the numbers needed to understand the result.
