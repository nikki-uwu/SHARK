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
