# Optical arm heading in SlimeVR-Server

The JVM implementation ports the Python replay algorithm at `9d1477e` to the server's live tracking pipeline. It was developed on the `alpha/v1` server at `0b6adc1a4`. Python remains the behavioral reference, including its response to ambiguous motion. [Python algorithm and original validation](OPTICAL_ARM_ANCHOR_20261205.md)

Server source: `091b27aec8d6b1729c6250afe4a12b4f0f6a6bbc`. Packaged Spark JAR SHA-256: `10f307ab112e422cf1247f610c0ff91bcb8d68f88d6adef188a864d63c36f79b`. This was a desktop JVM build with a separate Java replay-runner adaptation in SHARK. Windows runtime, Android packaging and a live wear trial were outside this Spark validation.

## What changed in the live tracker

The background reference estimator evaluates whether turning the arm fits the hand path better than holding an existing heading for the first single-arm acquisition. The native solver supplies its qualified pose bins and the applied heading sampled at dispatch. The guard reuses solver scratch. Its consumer decision travels with the exact native publication and epoch so the underlying estimator keeps its original priors.

The live optical observer reads HMD, controller, chest and upper-arm tracker values into bounded storage on the pose thread. The existing background worker compares previously completed hand poses in the optical frame and computes change in upper-arm heading. Each arm has its own tracker-identity and freshness checks, donor history and anchor. The background heading applies at the time its estimate represents. Only supported change since that time contributes to the current target. The normal heading actuator retains its slew, pause and ownership checks. The pose thread uses a nonblocking, generation-checked result handoff.

The normal replay runner can exercise the same live capture adapter. It checks for the new entry point when loading the JAR so the historical server can still be replayed. A three-worker replay runs the background solve on the very estimator that the pose thread consumes. A dispatch barrier protects the source frame, applied arm heading and reset state from advancing while that solve is in flight. The original deterministic publication delay remains in force. [Replay entry point](../../tools/EtalonReplayRunner.java)

## Trace-led checks

- **Reported outward elbow pull, 085001.** The stock JVM applied +11.1134° to the right arm. The ported JVM and Python applied zero throughout all 85,336 frames on both arms. The recorded cold replay reproduces the right-side symptom.
- **Useful first correction, 065729.** Both implementations acquired the right arm and slewed through roughly +1.75°, +4.74°, +9.74° and +14.99° at 814, 820, 830 and 845 seconds. Suppressing the original false pull preserved this useful acquisition.
- **Movement during a publication gap, 075537.** In a period with no native right-arm publication, the port retained the separate optical response to opposite signed disturbances. On the full signed recordings, known-response error integrals fell from about 3,530 to 3,496 and 3,989 to 3,957 degree-seconds. This is the smaller, chest-independent response selected in Python.
- **Post-reset timing, 023041.** The first JVM version admitted a source block beginning at 1152 s. Python waits until its first observer poll in the new gauge, so the first complete eligible block begins at 1160 s. The extra block generated a spurious −15° observation. The corrected port still invalidates old observations immediately, then admits only complete blocks starting after that first poll. All 255 accepted source/target pairs matched Python on the positive blind trial. In the 150 s right-arm gap the port abstained, exactly as Python did. The earlier, genuine left-arm correction on the same challenge also survived the port.
- **Reference and runtime effects.** Changes in a single frame of a fast joint or skeleton constraint can produce a large global maximum. Compare the stock JVM with the stock Python implementation at that same frame and measure the *additional* effect of the port. The frozen offline reconstruction is a separate yardstick for physical tracking quality.

## Resource checks

The tracker adapter packs rotations and positions into caller-owned arrays. Testing the whole live capture path on Spark exposed 288 bytes per pose tick in the original implementation despite an allocation-free observer; the allocations came from boxed tracker rotations and positions. The port uses primitive accessors that preserve tracker filtering, reset adjustments, prediction and smoothing. The optical and covariance history is bounded. Optical matching, covariance updates and the acquisition check run with cooperative pacing. The live tracker uses the existing background worker. JVM performance figures refer to Spark ARM64; Windows and headset wear timing are separate checks.

On the shipping build, capture allocated zero bytes across 10,240 measured pose ticks, active optical fusion allocated zero over 10,000 ticks, and bilateral worker updates allocated zero over 1,350 blocks after warmup. The isolated optical object graph occupied 2,497,192 bytes at `-Xmx128m`. Controller lookup originally used a case-insensitive substring helper that allocated ranges without JIT escape analysis. An indexed comparison now preserves the resolver's matching semantics in the interpreter as well. In the inspected compiled classes, all 2,178 methods were below HotSpot's 8,000-byte huge-method threshold.

## What differed across languages

The ordinary comparison covered 5,992,214 frames on 28 recordings. On the right arm, the largest direct difference in applied heading between the new JVM and Python replays was 0.00230°; on the left it was 0.000078°. Comparing the change from each language's own baseline isolates the effect of the port. The largest disagreement in that change was 0.000020° of applied heading and under 0.00076 mm in bone position. Both languages reproduced the small increase in ordinary right-elbow position error alongside the improved cumulative heading error.

| Change in time-integrated error against the offline reconstruction | JVM left | JVM right | Python left | Python right |
|---|---:|---:|---:|---:|
| Strict arm heading (degree-seconds) | −29.98 | −58.54 | −29.98 | −58.54 |
| Broader arm heading (degree-seconds) | −680.52 | −65.12 | −680.53 | −65.12 |
| Elbow position (cm-seconds) | −116.29 | +1.11 | −116.29 | +1.11 |
| Wrist position (cm-seconds) | −232.51 | −1.95 | −232.51 | −1.95 |

Some individual skeleton frames differ substantially across languages. At 79.18 s on `034031` the right foot briefly differed by 191 mm during automount. At 6794.38 s on `230708` the upper chest took a near-180° longitudinal roll one frame apart. On `074153`, a 120° upper-arm bone roll occurred one tick apart with both applied arm corrections at zero. Stock and ported outputs matched within each language at these events. A separate small non-arm change on `031059` was attributable to the port: arm eligibility changes the shared solver's refresh time. Against the stock JVM its maximum non-arm endpoint change was 0.000614 mm. The other 27 ordinary recordings preserved all non-arm bone poses exactly.

## Final desktop gates on Spark

The final JAR was replayed on the 28 ordinary recordings, 085001 and six signed controls. True three-worker output matched the complete serial pose bytes on 085001, the positive 075537 disturbance and the post-reset positive 023041 disturbance. The active 075537 recording also produced the same 158,843 frames at a 128 MiB JVM heap limit.

The functional partition ran 813 core cases (one optional recording absent) and 15 desktop cases. Timing-sensitive methods were run separately after the replay jobs exited. All five timing cases passed on quiet runs, including an unchanged 25-case background-estimator suite, and all three standalone soak tests passed. An initial run of the direct-ingest allocation test in a fresh JVM reported 1,464 bytes across 5,000 calls. Both stock and ported standalone runs showed a small first-invocation cost followed by two exact-zero runs. The final Gradle class run reported zero bytes across 5,000 calls and zero across 294 background slices. The 50,000-tick soak retained approximately 0.02 MiB with zero measured bone stretch. Spotless passed. No test tolerance was widened.

Calibration passed on 19 real and 15 synthetic cases. The 45 MiB ballast check originally sampled retained memory while its calibration rig could still be referenced by the test method's JVM frame: both stock and ported JARs reported about 11 MiB against a 6 MiB limit. The companion runner now constructs and shuts down the rig in a separate method which returns before measurement. Stock and ported JARs both measured 0.96 MiB retained with the original limit. The standard 27-clip CMU motion-data SIL gate also passed.
