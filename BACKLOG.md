# SHARK backlog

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
