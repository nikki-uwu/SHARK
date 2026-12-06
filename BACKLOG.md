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

## Parked Track: Wave 3 (Unified Continuous Calibration)

Paused cleanly on `2026-12-05 00:40` at a 100% green Python checkpoint (`68/68` Wave 3 tests, `42/42` existing suites, `calib-eval 20/20 + 15/15`, `27/27` CMU SIL, Card-6 closed via `CS_c065_sb07_q60`, `35`-case golden saved, idiomatic rewrite worktrees staged) so Elbow Fix and the Dec 5 field issues could be resolved first.

- **Story & continuity map (read first):** `to_delete/WAVE3_WAVE4_CONTINUITY_HANDOFF_20261206.md`
- **Authoritative Wave 3 handoff:** `to_delete/SESSION_HANDOFF_20261205_0040/02_WAVE3_HANDOFF.md`
- **Isolated Python clone & rewrite staging:** `to_delete/wave3/SHARK/` (`branch: wave3/python-unified-calib`, `HEAD: 76fb0e3`), `to_delete/wave3/golden_wave3_py_v1.json`, `to_delete/wave3/WAVE3_REFACTOR_PLAN.md`, `to_delete/wave3/wt_{ref,A,B,C}/`
- **Parked Kotlin clone (Phase C after Python):** `to_delete/unified_sysid_isolated/SlimeVR-Server` (`branch: wave3/rebased-alpha-v2`)

## Parked Track: Wave 4 (Wave 4A Heading / Anti-Unwind / Arm `d_eff` / Soft-Hint Yaw + Wave 4B `M3`/`M4a` Strap Re-Anchor)

Fully implemented, locally verified (`830` JUnit, soak, `27/27` CMU SIL), and independently PR-approved (`0 P0 / 0 P1 / 0 P2`) in an isolated Kotlin clone on `2026-12-03`, waiting to rebase after Wave 3 lands. Note: Wave 4A Item 2 (`BgRef` arm `d_eff`) was built atop `0b6adc1a4` before the Dec 5 optical-arm commits (`ae1e07ae6..b79e8ba4a`) and will need explicit reconciliation with those arm changes during rebase.

- **Story & continuity map (read first):** `to_delete/WAVE3_WAVE4_CONTINUITY_HANDOFF_20261206.md`
- **Authoritative Wave 4 handoffs:** `to_delete/wave4_isolated/WAVE4_COMPLETE_SESSION_HANDOFF_20261203.md` and `to_delete/wave4_isolated/WAVE4_REBASE_READY_HANDOFF.md`
- **Isolated Kotlin clone & logs:** `to_delete/wave4_isolated/SlimeVR-Server` (`branch: wave4-isolated`, `HEAD: ad2c462e5`), `to_delete/wave4_isolated/replay_results/`
- **Source blueprints:** `to_delete/wave4a_heading_research/WAVE4A_HEADING_BLUEPRINT.md` and `to_delete/wave4b_strap_creep_research/WAVE4B_STRAP_CREEP_REPORT.md`
