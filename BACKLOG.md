# SHARK backlog

## ref_v5 arm evidence during deep ski bends (Dec 22, 2026)

Investigate deep ski holds classified as lying by the posture check in `tools/forensic_reconstruct.py` near line 1647. In the Dec 20 Auto-Mount recordings, the affected windows are 5.52-8.23 s and 12.67-15.14 s in `062741`, and 5.18-7.83 s in `072519`. The two-second margin in `tools/arm_hmm_v4_4.py` extends the exclusion into the surrounding transitions.

Check matched upright-to-ski swings, returns and genuine lying cases separately. Clearing the posture flag alone still left the short recordings below the arm estimator's speed and acceleration thresholds. Distinguish evidence for local mounting from evidence for a room yaw update. Verify any change on held-out motion while preserving genuine lying protection.

## Independent foot contacts during no-step bends (Dec 22, 2026)

Test whether a stationary site for each supported foot and separate heights against one shared floor improve mounting and tracker offsets during verified no-step bends. In ref_v5, `tools/offline_pose_reconstructor.py` uses stance cues and reanchors integrated positions to moving forward kinematics. Auto-Mount and Proportions already use soft horizontal anchors in R2 and a support-weighted mean height in R3 (`CalibCoresets.kt`, `CalibMapResiduals.kt`). Equal and opposite height errors can cancel in that mean.

Compare both routes on the two bends in `062741`, then predict walking swings and turns with the attachments held fixed. Distinguish the stationary contact point from a moving ankle. Allow heel lift, roll, pivots, slip and real steps. Check both legs independently before treating apparent lift as evidence of mounting error.

## Deterministic incremental builds

The direct-call release can reuse stale native code after a cross-file physics edit. A manager-only rebuild measured 88-124 s. Finish the content-hash build guard and the source, incremental-build, full-rebuild and compiled-run commands.
The experimental AutoHeading and arm-HMM compile boundaries remain unshipped. Verify edit and revert on Windows and Spark while retaining the direct-loop replay timings.

## Passive tracker-swap warning on recording 065729

Full replay of `rec_2026-11-27_065729` exposes two five-second decisions, starting at 1460 s and 1520 s, where Kotlin `0b6adc1a4` raises the passive tracker-swap warning and Python leaves it off. This warning has no effect on reconstructed pose. One- and three-thread Python replays produce identical output.

The observer ranks nearly tied leg-tracker assignments. A small difference in score ordering can select a different pair for the warning check. Matching Kotlin's input rounding removed three earlier discrepancies. The 1460 s discrepancy appeared on that rerun. The 1520 s discrepancy also occurs in the older Python reference `c97d071`.

On 2026-12-04 Nikki accepted these two warning intervals for the compiled-loop release. To close this item, reproduce the decisions on the saved recording, match the pinned Kotlin evaluator across the full clip, and retain pose parity. Check the per-frame Kotlin dump directly. Its warning total also differs from the frozen KPI summary.

The same observer also raised a warning on Windows at 560-565 s of `rec_2026-11-26_231106` while Kotlin and Python `c97d071` left it off. Only the warning counters changed. Through that interval the applied and target headings stayed within 0.00000024 degrees of the earlier Python output. Include this recording when verifying the repair.

One separate packet-level check for the raw-mount override is a raw XYZW quaternion of `[0.75, 0, 0, 1]`, an inverse left mount of `[-0.75, 0, 0, 1]` and an identity right mount. Java rounds the normalized raw packet to Float before applying the mounts. Python's observer rounds after the mount operation. Check this order when comparing the warning evaluator. Its effect on the recorded warning intervals has not been established.

## Split Windows + DGX Spark corpus runner (idea from nikki)

Because the Windows PC (`9950X3D`, `64 GiB` RAM) and DGX Spark (`GB10`, ARM64, `128 GB` unified RAM) mirror the exact same codebase and produce matching verification outputs, a future coordinator script should split the `29`-clip corpus dynamically across both machines at once - putting the largest multi-GB recordings (`230708`, `032604`, `072652`, `031027`, `023041`, `004611`, `065729`) on high-RAM DGX Spark (measured ~2x faster than 64 GiB Windows under 3-way mega-clip load) while Windows `9950X3D` rips through the medium/short clips in parallel, merging partial JSON results into one unified report.

## Offline Reference: Unified Continuous Model & CFAR / Continuous SNR Quality Surface (idea from nikki)

Replace the stacked legacy stages (`ref_v4_1`) with one unified continuous forward-backward factor graph and a continuous **CFAR / Fisher-information SNR quality surface** per tracker (no brittle `0.48 m/s` straight-walk cliffs):
- Stage 1 (physical clutter rejection): block known systematic-bias regimes (non-upright sit/kneel/lie, `< 20 deg` knee screw-home, `> 50 deg` quad bulge, high axial twist, rigid `CH -> UA` shoulder accel).
- Stage 2 (continuous SNR / Hessian weighting): score every surviving window continuously by its SVD anisotropy / 2x2 Seel Hessian `lambda_min` (`Olsson SEQAD`) for leg mounting, 3D lever `minEig` for offsets, and geometric leverage x Schur `sch` for arms - honestly holding the Auto Mount anchor when no clean peaks rise above the noise floor.
- Keep torso `Pitch/Roll` anchored by gravity (calibrated mounts + quiet upright windows before/after yaw taps), never unconstrained straight-stick joint acceleration.

## Open Dec 6-7 Live Forensic Issues (`results/research/DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md`)

*(Note: Wave 3 Unified Calibration, Wave 4A+4B + Ch2, `BgRef` 15 s throttled free-run cadence, the 6 Dec 6-7 live-event bugfixes, and clean portable startup migration are all merged and shipped in `SHARK 203716f` / `SlimeVR-Server 6158423a9`.)*

1. **Pre-`BgRef` online `R_UA` wrong-direction pull (`003517` `t = 60..150 s`):** On clean standing motion before `BgRef` acquires arms, online arm auto-heading pulled `R_UA` to `-24.3 deg` vs true `+9.4 deg` (`-33.7 deg` error) before `BgRef` + Ch2 rescued it at `t = 570-645 s` (`3.66 deg` MAE for the remaining 57 min). Also review two minor `003517` items: `5` seated non-committing `LiveSwap` FP evaluations and `R_UA` Ch2's brief initial `m_deg_R = +15.8 deg` overshoot (`t = 645..700 s`).
2. **Equalize seeding bug (`shark_py/io/replay_runner.py:1189`):** `seed_online_from_reference` hard-locks `cal_edge_yaw[:] = 0.0` (`cal_edge_info[:] = 1000.0`), discarding physical `SVF4` shoulder-accel edge biases (`-20.6 / +26.4 deg` on `232252`) and poisoning Equalize `SVF4` across `rc=0`.
3. **Channel 2 Pass-1 `m_ua_eff` starvation & sit/stand `d_eff` shift (`232252`):** `bg_reference_estimator.py:4064` runs Ch2 calibration with `use_ep = False` and `BM_SIGLOC <= 8.0 deg`, starving Ch2 (`0/40` solves) on sparse Ch1 windows even with `6,088` clean bent-elbow frames; meanwhile, a `6-8 cm` sit/stand reach shift (`0.325..0.368` vs `0.401..0.425 m`) pulls `BgRef Ch1` to `-20..-22 deg` vs `-1.32 deg` true drift. Also check Waist quiet-stand `BgRef` lag (`seq=5` `+2.64 deg` lag nudge, `seq=7` `22 s` motion wait).
4. **Async `stopAndSolve()` in `SlimeVR-Server` (`001316` `t = 401.45 s`):** Move `PhysicsProportionsCalibrator.stopAndSolve` and `FirstTimeSetupCalibrator.stopAndSolve` (`IkHeadingManager.kt:1325, 1454`) onto a background executor with a monotonic generation counter for `cancelCapture()` to eliminate the `1.26 s` synchronous pose/recorder stall.
5. **Minor Wave 3 geometry & UX follow-ups:** Review post-Apply `L_UA`/`R_UA` `slouch_xz` `~5-6 deg` local tilt bias (`001316` T-pose forward elbow bow; note undoing `R_UA slouch_xz` hurts `R_UA` RMS) and canonical `61.54%` spine-split prior vs stock `54.1%`; consider nikki's optional *"enter/confirm known eye height to recalculate"* UI control for `2-4 cm` Quest Guardian floor bias inside the IMU noise floor, plus a future detector for a controller resting on the wearer's body with gentle breathing/tremor at plausible forearm reach (`30-45 cm`).

## Optional Wave 2 Maintainability Cleanup (`SlimeVR-Server`)

Non-blocking refactor backlog retained from the Wave 2 cleanup audit (note: the `ContinuousMountingCalibrator.kt` corridor item was already superseded and removed by Wave 3):
- Simplify `TrackerAccelPolarityMonitor.kt` (`1,954` L 4-stage/`O_24`/peeling state machine) and remove `BlindTrackerAutoId.kt:isExplainedByInPlaceAccelPolarity` + `polBackupSlotA` mutation plumbing if firmware/4-op `R_z(k*90)` suffices (also trimming `IkDefaults.kt` `O24_PERM` tables).
- Unify `OnlineTrackerPositionEstimator.kt` dual SVF4 path (`stepContiguousSteadySvf4` vs `stepSlotSvf4`), remove redundant `Tracker.kt:physCacheLock`, simplify `TrackerResetsHandler.kt` dual lock/composite caches (`fixWriteLock`), deduplicate `HighDisturbanceTrackerFilter.kt` display-residual math (`fastHypotNonNeg` -> `sqrt`), and split monolithic `Wave2DropInsAndProtocolP0Test.kt` (`2,705` L).

## Open Dec 9 Visual Replay Observations

- **`Contain` (`rec_2026-12-05_062454`) Equalized `L_Arm` `-10 deg` offset across resets:** Observed visually by nikki after Equalizing on the integrated 5-track build - `L_Arm` repeatedly pulls toward `-10 deg` across every reset (investigate root cause later; not touched in the Dec 8-9 integration wave).
- **18.5 s Auto-Mount Choreography UI prompts/wizard copy:** Backend `missingMotionHints` and statistical saved-strap fit verification are already shipped; update GUI setup instructions and animations after live testing.

## Parked Future `ref_v4_3` Offline-Reference Candidate (`tools/offline_pose_reconstructor.py`)

Keep the `55/55` frozen `ref_v4_2` (`e375ddac`) reference caches untouched until the next planned reference rebuild. Two verified low-LOC improvements (`+19` net prod LOC) are parked for `ref_v4_3`:
- **Continuous Empirical-Bayes Hill zero-prior precision on sparse leg `obs_mount` flashes (`+18` net LOC):** Compute bout-capped leg evidence `e_bout = sum(min(w_sum, 0.25))` and continuous precision ratio `prior_ratio = min((0.40 / max(e_bout, 1e-3))^4, 1e6)` around the dominant-gauge zero-mount anchor in `_fit_rts_mount_track` / `_solve_rts_1d_segment` (with honest `q_acc_50 /= (1.0 + prior_ratio)` and `prior_ratio = 0.0` on torso slots). Isolated verification shrank `user1` `060210-03` `m_ref[R_TH]` `+6.89 -> +0.45 deg` (`obs_mount` `0.034% -> 0.000%`, `R1..R5` `max_m_phys_step = 0.00011 deg`, `0.000000 mm` stretch) while holding `<= 0.264 deg` max leg diff (`0.00000000 deg` torso) across all 5 active-walk flagships (`023041`, `134932`, `001316`, `095834`, `065729`).
- **1-line `6T` absent-arm `yaw_drift` zeroing (`+1` net LOC):** Zero `yaw_drift[:, 7:9] = 0.0` for absent arms in `_stitch_stage2`, eliminating fake `179.994 -> 0.000000 deg` absent-arm drift (`t=0` `+176.202 -> 0.000 deg`) on `6T` Equalize replays.

## Adaptive / Per-User Humeral STA & Clavicle-Rise Transfer Curve (idea from nikki)

Direct `2026-12-13` straight-arm abduction measurements on `autocalib_mounting_2026-12-13_051622`, `073346`, and `091304` quantified live T-pose droop: raw upper-arm IMU elevation compresses to **`k_sta = 0.73..0.81`** (`051622`: `0.783 L / 0.801 R`; `073346`: `0.812 L / 0.727 R`; `091304`: `0.810 L / 0.745 R`, reading `~66-73 deg` IMU at a true `90 deg` T-pose, `-13.1..-20.4 deg` lag, `dy = -5.4..-9.1 cm` downward elbow droop and `dz = +3.7..+8.3 cm` backward shift in chest frame). Meanwhile, batch `UnifiedCalibration` hard-clamps `ARM_KSTA_LB = 0.91` (`N(0.955, 0.025^2)`) only as an internal length-fitting nuisance variable and discards it at runtime (`HumanSkeleton` renders live at `k_sta = 1.0`).

Peer-reviewed biomechanics literature on scapulohumeral clavicle elevation (`de Groot & Brand 2001`, `Klopcar & Lenarcic 2006/2007`, `Ludewig et al. 2009`) and proximal deltoid soft-tissue artifact (`Ludewig et al. 2002`, `Cutti et al. 2005/2006`, `Hamming et al. 2012`, `Blache et al. 2017`, `Zabat et al. 2019`, `Hoglund et al. 2021`) plus first-principles observability establish two hard constraints before shipping any live transfer curve:
- **Clavicle rise + deltoid lag collinearity at `90 deg`:** Scapulohumeral rhythm elevates the true glenohumeral joint center `~3-8 cm` (`~10 deg` apparent elbow droop on a rigid-chest skeleton) on top of proximal deltoid skin sliding; at horizontal T-pose (`90 deg`), both shift elbow height strictly vertically (`+Y`) and are 100% collinear without a clavicle tracker. Straight-arm T-pose sphere distance is also quadratically blind (`O(delta_theta^2)`) and sign-ambiguous, whereas bent-elbow (`~90 deg`) goalpost-up vs scarecrow-down sweeps yield `+-0.49 cm/deg` while cancelling `d_eff`/`L_ua` to first order.
- **Day-2 strap-placement fragility (`Hoglund et al. 2021`):** Upper-arm IMU elevation slope shifts sharply (`2.5-2.7x` sensitivity) across `2-4 cm` proximal-vs-distal strap placement changes (whereas a distal lateral cuff above the epicondyle cuts pure humeral elevation error to `0-4 deg`, `Hamming et al. 2012`). Persisting an unclamped multi-knot `0..100%` LUT/spline across days risks `+10..+17 deg` overshoot on Day 2.

Safe phased future design (only if `> 5-8 deg` droop persists after distal-lateral strap placement guidance):
1. Keep `Tracker.getPhysicsRotation()`, `OTPE`, `SVF4`, and `AutoHeading` 100% raw/unwarped (zero upstream feedback).
2. Separate a **generic smooth `C^1` vertical/medial clavicle-rise prior** `Delta_p_sh,y(theta_e)` (not the falsified constant-forward `M2_Prot3D`) from a **tightly clamped session-local 1-2 parameter downstream pure-`SO(3)` upper-arm elevation curve** (`<= 8-10 deg` max lift, re-verified on Auto-Mount via bent-elbow opposing elevation sweeps, matched inside `BgRef` Ch1 only if proven across the full continuous corpus).
3. Explicit `NO-GO`s: no persistent multi-knot cross-day LUTs, no straight-arm-only T-pose calibration, and no attempt to absorb axial `Cutti 20-48%` humeral twist STA into a 1D elevation curve.

## Lying-Down Relative-to-Chest Arm Heading Recovery (`alpha/v2+` study)

On `rec_2026-12-13_100657` (`36.46 s` supine lying with continuous `0..146 deg` bilateral elbow curls and a `t = 26.1085 s` `TapDetection` yaw reset), live arm recovery stayed at `0.000 deg` across four lockout layers (`BgRef` `up_cnt < 25` idle exit, `SFLAG_LIE` hard frame skip, `chestCredible` requirement, and `PAUSED_POSTURE` hold).

This separates an unbreakable physical limit from a clean future observability window:
- **Blocked by physics (pre-reset motionless torso):** While lying still without a recent anchor, world chest yaw is strictly unobservable (`0` acceleration -> `0%` upright `SVF4`/`CoM` observability). Running world-anchored arm HMM against an arbitrarily drifted supine chest would bake chest yaw error straight into both upper arms.
- **Clean future `alpha/v2+` opportunity (post-yaw-reset chest-relative bent-elbow recovery):** Right after a supine `resetYaw()` (`26.1085 s`), `CHEST` aligned within `3.1 deg` of body axis and `ref_v4_3` solved supine bent-elbow arm yaw cleanly against 6-DoF controllers (`R_UA` `3.29 cm` residual, `d_eff = 42.0 +- 2.01 cm`). Once Fix A stops `resetYaw()` from applying standing world-Y `yawResetOffsetRad` to horizontal lying arms, a future `alpha/v2+` study can evaluate a tightly bounded chest-relative bent-elbow arm observer during post-reset lying, gated on a fresh aligned torso anchor, bent-elbow observability, and zero regression on `065729` / `031027` / `085001` reclined controls.
- **Body-roll + PCB-mounting-normal-vs-gravity bed-contact guard (idea from nikki):** Lying recovery must NEVER assume both arms are free when the wearer rolls off their back onto a side. Combine two continuous physical checks per arm:
  1. **Chest/body roll angle relative to gravity:** Classify supine back-lying vs left-side / right-side roll so side-lying immediately identifies the body-pinned down-side shoulder/arm vs the free up-side shoulder/arm.
  2. **Learned upper-arm tracker PCB mounting normal vs downward gravity (`-g`):** Transform each upper-arm tracker's learned physical PCB face normal (outward/inward strap-face direction from mounting/strap state) into world coordinates via its live orientation and test alignment against downward gravity. Whenever body roll or downward PCB-face alignment indicates mattress/pillow contact pressure on an arm tracker, automatically **HOLD / skip** the mattress-pressed down-side arm (preventing cushion torque and strap squishing from corrupting heading) while allowing the **free up-side arm** to continue recovering cleanly relative to the anchored chest.

## Partial Retroactive Accumulated-Error Undo During Sitting/Lying (`future idea from nikki`)

Parked after Wave-2 testing ([SEATED_LYING_DRIFT_BGREF_AND_CROSS_DISCIPLINARY_STUDY_20261214.md](results/research/SEATED_LYING_DRIFT_BGREF_AND_CROSS_DISCIPLINARY_STUDY_20261214.md) Sec 4.4.2, where full retroactive undo was `NO-GO` on current real sessions due to fidget-burst drift, mid-sit drift-rate drops, and slow chair turns, while fixed-lag smoother theory noted `~0.5x` optimal fraction for random-walk drift). Kept in backlog verbatim per nikki:

> "I am as a stupid nikki still think that maybe we can have some amount of retroactive accumulated error to be applied during the sitting only or laying down. As soon as we learned some amount of drift after the laying down, for example we're laying down for ten minutes and I do not know what is the change for right now, what would be the implementation. We can try to compensate for like let's say half of it. This is just an assumption, this is just a thing, let's see in the future. Right now we will not apply retroactive error handling yet."

## Pre-Existing `Stage2QuietObserver` Mid-Sit Reversal Overshoot & Optional `SLIMELV2` Carry Attribution (`c6108798a`, 2026-12-16)

- **`QuietMotionUnitsTest.biasReverses()` (`+5 -> -5 dpm` mid-sit reversal `3.515 deg` overshoot):** Under an abrupt mid-sit bias-sign reversal (`+5 -> -5 dpm`), `Stage2QuietObserver` / STFT-veto coasting overshoots by `3.515 deg` before unwinding. Verified identically on both `a9925535f` and `c6108798a` (pre-existing behavior, excluded from Tier-1 `QuietMotionUnitsTest` which promotes `slowRigidSwivelAndReversal` and `biasStops`). Tracked for future Stage-2 reversal-unwinding / STFT-veto coasting hardening without regressing steady-drift or slow-turn controls.
- **Optional `SLIMELV2` `carry_applied_deg` telemetry attribution:** Under untouched `SLIMELV2`, seated carry-to-HOLD handoff delivery inside hold windows counts inside `KPI-7 F_pull(hold)`. In a future planned `SLIMELV2` schema revision, adding an explicit `carry_applied_deg` channel will let `KPI-7` separate intentional bounded carry handoff from spurious hold pulls directly.

## Arm strap twist must not start at zero (2026-12-17, from nikki)

On rec_2026-12-16_174741 the uncommitted arm prototype seeds the upper-arm strap twist as a hard-coded 0 (RefSeededReplayRunner.java and the live server seed call), not a calibrated value. On the real server the twist must start from what calibration solved (proportions / Auto-Mount); without a new calibration it must start from what was learned last session and then converge from movement. Equalize and the reference-seeded replay must seed the same real value.
