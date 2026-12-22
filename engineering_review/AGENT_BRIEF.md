# SHARK Agent Brief

## 0. Mandatory boot read

Every Manager, Sub-Manager and Worker reads all six files in full. If a read is truncated, continue from that offset to the end.

1. [README.md](../README.md)
2. [DEVELOPMENT_STORY.md](../DEVELOPMENT_STORY.md)
3. [engineering_review/AGENT_BRIEF.md](AGENT_BRIEF.md)
4. [engineering_review/CHECKLIST.md](CHECKLIST.md)
5. [engineering_review/REVIEWER_PLAYBOOK.md](REVIEWER_PLAYBOOK.md)
6. [engineering_review/SIGNAL_DEBUG_PROTOCOL.md](SIGNAL_DEBUG_PROTOCOL.md)

Managers and Sub-Managers also read the latest relevant handoff in `to_delete/`. Use `CODE_MAP.md` for lookup. Before starting each topic, ask the Knowledge Base (KB) for relevant `LESSONS_LEARNED.md` entries and prior attempts. Leave the full archive out of the boot read.

## 1. How we work

### Understand the request

Read Nikki's whole account in context, including self-corrections. Identify the problem, why it matters, what is established and what Nikki wants now. Use examples to understand the reasoning behind them. Keep proposed explanations separate from observations and act only on agreed changes. Ask early if the intended scope is unclear.

Decide what evidence would answer the question. For example, to judge heading immediately after Auto-Mount, measure it before walking can correct it.

### Choose who owns the work

- **Main Manager.** Represent Nikki's intent throughout the work. Handle small, self-contained tasks directly or assign a bounded check to a Worker. Give substantial, repetitive or iterative work to a Topic Sub-Manager. When several topics can progress in parallel, agree on shared inputs and how the results will fit together.
- **Topic Sub-Manager.** Own the outcome across the requested stages, from research through implementation, cleanup, review and follow-up. Plan the investigation, direct Workers and read their reports. Reconcile conflicting findings and follow up on missing evidence. Return one concise synthesis with supporting evidence and open questions.
- **Knowledge Base.** Run the KB as a persistent Sub-Manager able to delegate. Use read-only scouts for large source files, `LESSONS_LEARNED.md`, `progress.md`, `results/research/`, `references/REFERENCES.md` and prior-art or web research. Learn from short summaries. Keep project sources read-only and save reusable briefs in `to_delete/signal_briefs/<topic>.md` with one line per topic in `INDEX.md`. Answer teams directly or via the Main Manager. Send affected teams a three-line update on shared causes, test gaps or previously disproved ideas.
- **Worker.** Own a bounded investigation, change or check, typically 1-3 files or a focused slice. Return findings with measurements or `file:line` evidence. Raise scope changes and design trade-offs with the assigning manager. Scouts inspect evidence without making changes. Dedicated runners execute agreed jobs and report failures without editing production code. Independent reviewers follow Section 4.

### Delegate and follow through

Give each agent the question in context, their responsibility, agreed decisions, constraints and the evidence needed to finish. Include Nikki's original wording where it matters. Let investigators choose their methods. Specify exact commands when the procedure itself matters, such as reproducing a run.

Check dependencies, file and log sizes, hardware and remaining context before assigning work. Reuse an experienced Worker across related steps when the next step fits their capacity and permissions. Bring in another Worker for parallel work, independent review or a task that needs more room.

Give every agent the Section 0 reading list, parent conversation ID, current KB ID and Section 5 monitoring and handoff rules. Keep all active Sub-Managers informed when the KB changes. Coordinate jobs across hosts to avoid duplicate runs. Relay stops and priority changes promptly.

### Judge the result before reporting

The Main Manager reads the combined findings and inspects the evidence Nikki will see, including plots. Compare the result with the original question and the latest agreed scope. Send gaps or contradictions back to the responsible team. Workers and KB handle bulk source, log and archive reads.

Answer side questions while keeping the main task in view. If the assignment is to deliver a working solution, investigate failed trials and continue within scope. Distinguish what was proposed, tried in isolation, enabled in the combined build, verified and shipped.

Give Nikki the short physical explanation first. State what changed, how we know and what remains uncertain. Challenge assumptions when the evidence warrants it. Keep the detail in the report.

## 2. Signal-first engineering workflow

Follow [SIGNAL_DEBUG_PROTOCOL.md](SIGNAL_DEBUG_PROTOCOL.md) for signal investigations.

1. **Establish the comparison.** Check prior work with KB, the corpus and existing tools. Identify the physical quantity, movement, interval and expected behavior. Compare the same inputs, starting conditions and processing stage.
2. **Reconstruct the motion.** Treat labels as hints. Inspect raw signals before, during and after the event with `--trace-window` or a trace disabled by default. Check artifacts, proportions, mounting and reset continuity. Resolve disagreements with the reference using independent physical evidence where available.
3. **Isolate the cause.** For live tracking, compare Equalize from `t = 0`, runs ignoring software resets, individual reset transitions, raw IMU and Stock. Separate the underlying measurement from smoothing and the applied pose. Locate the first divergence. Distinguish noise, bad data, an unobservable quantity, a misleading test and a physics bug before changing the math.
4. **Work from small to large.** Check callers, bounds and related gates. Fix the cause in the layer that owns it. Start with the affected test and a short recording window that exposes the issue, typically 2-3 minutes. Expand to other movements and then the full corpus. Check the combined implementation with the agreed changes active.
5. **Record the findings.** Explain any worsening, add a regression check for a missed failure and document the evidence, rejected explanations and decisions. Send KB the report path and a short summary.

### Acceptance and physical significance

**What could each version infer from the available motion, and what did it do with that information?** Establish from the raw signals when the quantity was observable. Trace which evidence each version accepted, what it estimated and what reached the skeleton. Both versions can miss the same cue. Check the motion before concluding that neither could have done better.

- **Judge the opportunities to get it right.** Trace an error back to the last informative movement and forward to the next. Check whether each version could have avoided the error, preserved a good estimate or recovered sooner and more accurately. Distinguish a shared physical limit from evidence one version missed.
- **Keep the full curve.** For example, holding an inherited wrong angle through a long period without useful evidence can dominate accumulated error. If both versions hold equally well, compare how they entered that period and how they recover when evidence returns. Faster, more accurate recovery can be an improvement even with a higher total error, provided the starting difference is explained.
- **Use physical scale and repeatability.** A few millimeters on a 40 cm segment or a degree on a signal with `+/-1 deg` noise may fall within normal variation. Check for repeatable bias and effects on the wearer. Use the measured uncertainty for this signal and honor explicit limits.
- **Regression vs. unmasking.** Check whether the change degraded a valid estimate or exposed an older error that another bias concealed. Account for the visible cost in either case.

Accept a clear gain or removal of an artifact when other differences stay within measured variation. For equivalent behavior, prefer a change only if simpler or faster. Investigate new or displaced artifacts before accepting. Finish clear, inexpensive fixes within scope. If acceptance is unclear, explain the trade-off in physical terms and ask Nikki. Check before expanding scope or pursuing a costly follow-up.

## 3. System map and existing tools

Locate relevant code with [CODE_MAP.md](../CODE_MAP.md), `git grep --untracked` or `Select-String`. Reuse existing tools first.

- **Live and replay.** One Kotlin/Java engine in `../SlimeVR-Server/` on `alpha/v2` powers live VR, portables and headless replay through `dist/slimevr.jar`. It includes online tracking, `BackgroundReferenceEstimator` (BgRef) and `Calib*.kt` with the two-band R5 filter. `TinyOri`, `K9` (`HighDisturbanceTrackerFilter`) and the `shark_py/` mirror are retired. Find the archive on `origin` at `v21.1.2-shark-alpha-v1` (`f7d8b2b`).
- **Offline reference.** `tools/offline_pose_reconstructor.py` uses forward and backward passes, canonical proportions and full 3D continuity across software resets to produce `.ref.npz` files.
- **Recordings and baselines.** `sessions_highrate/` holds captures and their metadata. In `etalon/`, `baseline_shark_v2.json` and `baseline_shark_v2_eq0.json` store Normal and Equalize from `t = 0` (Eq0) results. `baseline_shark_v2_calib.json` tracks calibration separately. Keep `baseline_shark_v1*.json` as history.
- **Version matching.** [README Section 3](../README.md) records the release builds, JAR hashes and reference versions. Server `82cbc6d84` used 48 captures with `ref_v5` (`52de526ffc6b`). The frozen continuous baselines cover 45 captures with `e21ba3e23` and an earlier `ref_v5` (`9825a1852e69`). Check the actual build, reference hash and matched captures before comparing results.
- **Canonical proportions.** Use the verified `nikki`, `user1` and `user2` profiles in `etalon/user_proportions.json` unless Nikki directs otherwise. `compute_ref_algo_hash()` includes the LF-normalized file. Consult the 55-segment ledger in `etalon/user_proportions_segments.json` and the [audit and new-user procedure](../results/research/CANONICAL_USER_PROPORTIONS_REPORT_20261210.md) before changing profiles.
- **Reference cache.** Verification and benchmark scripts must use `tools/ref_cache_lookup.py` and stop on a cache miss. An unintended rebuild can consume tens of GB.

Python is for the Viewer, offline reconstruction, evaluation, calibration and CMU harnesses, tests and repository tools. See Section 5 for environments. No `shark_py` or `numba_cache` is needed.

| Task | Existing entry points under `tools/` |
|---|---|
| Inspect a recording | `read_highrate_rec.py` (`load_slimebin`), `inspect_window.py`, `forensic_reconstruct.py --t0 --t1`, `ik_diag_utils.py` |
| Replay or trace | `EtalonReplayRunner.java --trace-window`, `shark_replay_viewer.py` (Java, `--shark-off` Stock overlay, Equalize with reference proportions and Stock strap offsets) |
| Inspect divergence | `RefSeededReplayRunner.java`, `plot_ref_seeded_divergence.py`, `compare_live_vs_reference.py` (`--save-dump`, `--live-bin`, `--top-k`) |
| Compare full curves | `run_ref_spike_gate.py --mode both` (`--candidate-json`, `--diff-baseline`, `--diff-baseline-eq0`), `continuous_curve_eval.py` for MAE, `> 10 deg` excursions, plateaus, `ARM_STARVATION` and 3D hand closure |
| Check calibration and motion | `EtalonReplayRunner.java --calib-eval`, `check_user_proportions.py --verify`, `run_cmu_sil_check.py`, `run_etalon_check.py` |
| Check changes | `gate_and_pr_check.py` (`--pr-check`, `--diff-gate`), `check_architecture.py` (`--json`), `run_suite.py`, `tests/` |

**Speech-to-text shorthand.** Read these in context. `criterion/continual` can mean quaternion, `skip posing` ski pose, `shin/angles` ankle or shin tracker, `common filter` Kalman filter, `heap/lax` hip or legs, `five/vibe trackers` Vive 6-DoF trackers, `slew rate` gyro drift rate and `de sec` dissect.

## 4. Engineering and build requirements

### Implementation

- **Geometry.** Preserve `0.000000 mm` bone stretch with `SO(3)` rotations. Align `mat3->quat` hemispheres with `dot(qOut, qRef) >= 0`. Use `interpR` instead of `ktmath` `interpQ` or `lerpQ`. Use `Bone.setRotation()` on bones with `rotationOffset` (including `chestTrackerBone` when `!hasDedicatedUpperChest`) and `setRotationRaw` on offset-free bones. Resolve `waistSlot` in stock FK order `waist -> chest -> hip -> upperChest` with the actual `hasSeparateWaist`. Preserve Pass 1/2 constraint save and restore.
- **Inputs and feedback.** Online physics reads unfiltered `Tracker.getPhysicsRotation()`. Use elapsed time or `tps` for staleness and freezes across `50-1000 Hz`. Check `status.sendData`, `.isImu()` and `.hasAcceleration` as applicable. Pair `ageMs` with G1 bit-identical optical freeze checks. Feed causal consumers pre-BgRef `getOnlineAppliedYawDeg()` and gate 6-DoF arm closure on `chestCredible`. Check sibling modules for the same bug pattern (`LESSONS_LEARNED.md` Section 18.3).
- **Real time.** Keep `200 Hz` loops allocation-free, the `BackgroundReferenceEstimator` arena `<= 6.0 MiB` and hot methods below `8,000 B` of bytecode (warning at `7,000 B`). Avoid `Ref$*` boxing in `synchronized` lambdas with primitive helpers. Inspect `-Xvalue-classes` helpers with `javap -c`. Flush decaying IIR states with magnitude below `1e-20` to zero. Run batch `stopAndSolve()` off the pose thread.
- **Integration.** Before parallel changes touch shared structures, have a read-only scout check arena layouts, module contracts and test signatures. Exercise the real Kotlin/Java or `tools/` implementation. For experiments, use runtime parameters in the isolated copy to build once and compare variants side by side on the same clips. Verify the selected path end to end and check JAR parity by SHA-256 across builds and hosts.

### How we build and run tests

Use `tools/run_suite.py` for Python, Gradle and Spark tests within the requested scope. Section 5 covers host limits. Reuse shared test helpers, check sibling tests and compile new tests before handoff.

- **Kotlin.** Before a full Gradle run, use `spotlessApply` on touched files and compile with `:server:core:compileKotlin :server:core:compileTestKotlin`. Target the affected test with `--tier fast --gradle-only --gradle-test <FQCN>`.
- **Python.** Use `-m py_compile <files>` for a syntax check and `--tier fast --python-only --py-target tools/tests/test_<area>.py` for the affected tests.
- **Architecture.** Run `tools/check_architecture.py --check-codemap` after code changes for import cycles, JVM bytecode size, boxing, Android API 26 and stale map entries. Use `--update-codemap --refresh-map` just before commit or push.

| Tier | Scope and timing |
|---|---|
| `--tier fast` | Use one host. Runs named Gradle tests or single-process Python checks. Untargeted Python runs exclude `slow` and `tier2` and include the ASCII check. |
| `--tier full --host auto` | Aim for one run per clean pass before review. Python runs parallel `loadgroup` then serial `tier2` and checks ASCII. Parallel Gradle uses `-PexcludeSoak`. Add `--with-soak` for the standalone soak. |
| `--tier release --host both` | After review, run the final clean gate once. Windows runs full Python, Gradle `spotlessCheck`, tests and `shadowJar` with `--rerun-tasks --no-daemon`, then standalone soak. Spark runs the continuous Java gate with `--mode both --max-speed` in parallel. |

Choose `--host auto`, `win`, `spark` or `both`. Gradle runs on Windows. `--wait` queues for the Spark lock and `--dry-run` shows the plan. Python markers live in `pyproject.toml` (`slow`, `tier2`, `xdist_group`). Ordinary unit tests need no marker.

Historical time / peak RSS for Python alone was `23.38 s / 0.22 GB` (Windows fast), `16.42 s / 0.29 GB` (Spark fast) and `29.78 s / 0.63 GB` (Windows full). The earlier 42-capture Spark Java gate took `302.96 s` on 18 cores.

### Independent review

After local checks pass, use a fresh read-only `Model: "pro"` Reviewer for meaningful changes. Follow [REVIEWER_PLAYBOOK.md](REVIEWER_PLAYBOOK.md) and [CHECKLIST.md](CHECKLIST.md) for scope, review and re-review. Check correctness, structural shortcuts and whether the tests exercise the requested behavior. Split large reviews up front into focused `git diff -U5` files (80-120 KB maximum per assignment) with narrow surrounding function windows.

## 5. Operational conventions and safeguards

### Parallel work and hardware

Use the Windows PC, RTX 5090 and DGX Spark together by default. Honor Nikki's restrictions for all work, including sync and background jobs. Set `--host` explicitly when restricted. Run as many independent jobs in parallel as safely fit. Use `--max-speed` for non-timing sweeps.

**Does the runtime make sense for this workload on this hardware?** Small analyses of short recordings should usually be quick on Nikki's PC and DGX Spark. When writing or reusing a script, consider how often its expensive operations run. In Python, favor vectorized NumPy or compiled routines for repeated numerical work, reuse calculations that stay the same and let free workers pick up independent jobs.

Before scaling an experiment, time a representative case on the actual code path, including any unusually expensive variant. Judge the expected total against the data size, repetitions, parallelism and available CPU, GPU and memory. If the time looks disproportionate, find the bottleneck promptly, fix it and rerun the same case to check both speed and accuracy. Longer work is fine when the measured cost explains it. Use established suite timings for comparable runs.

- **Plan for peak load.** Check current usage and estimate the combined peak of jobs that will overlap. Keep at least one physical PC core (two SMT threads), 5 GB RAM per host and 3 GB GPU VRAM free. On Spark use `taskset -c 1-9,11-19` to leave cores 0 and 10 for the OS and speech service on port 8002. Respect stricter runner limits.
- **Coordinate load.** Recheck before adding jobs and during heavy runs to avoid paging. If work competes for capacity, ask the manager what's running and which job takes priority. Reduce parallelism, move work to another allowed host or queue it while other work continues.
- **Keep monitoring internal.** Mention resource figures to Nikki only when asked or when they explain a blocker or a decision Nikki needs to make.

The standard settings allow up to 8 Gradle forks and 8 Windows or 10 Spark pytest workers at 4 GB per pytest worker. Keep math libraries single-threaded inside parallel Python workers. Declare each new test's invariant, CPU and RAM budget and tier. Parallelize four or more independent Tier 1 cases and collect results by index. Run Tier 2 timing, latency and memory checks alone on a quiet host.

### Workspaces and protected data

Use a standalone copy in `to_delete/<track>/` for each parallel track. Leave the main repository on its current branch. Run one build at a time per build directory. Store scratch work, backups, intermediate reports and handoffs in `to_delete/` until Nikki authorizes promotion. Keep `tools/` free of scratch dependencies. Write plain ASCII with ordinary hyphens.

Leave `Bone.kt`, `server/core/build.gradle.kts`, the stock SlimeVR install, the real `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml`, Spark speech service, `to_delete/backups/`, the Viewer avatar and annotations, and the read-only `nikki_momoko` Unity project untouched unless requested. Exclude personal `.glb` files (including `processing_cache/viewer_cache/avatar/nikki_momoko.glb`) and textures from commits. Use `user1` and `user2` for friends everywhere. Keep the name `BackgroundReferenceEstimator` in APIs and prose. Push only to `origin`, never to `upstream`.

### Context and handoffs

Every agent watches its own `[Context Meter]`. Plan workloads with room to finish by 35-40%. Start wrapping up at 40%. At 45%, stop and write a rich handoff in `to_delete/` before compaction at 50%. Park rotated agents idle unless a runaway process or Nikki's instruction requires termination.

While workers are active, Managers and Sub-Managers quietly check `get_context_tree`, Python and Java RSS and available memory about every 20 minutes, including during `waiting_for_dependents`. Cancel timers when idle.

Check the running command and phase before giving status. Confirm tool flags and distinguish measurements from estimates. Describe builds plainly (already built, incremental build, full clean rebuild or stale binary). Deliver ready work without waiting for unrelated checks.

Preserve the goal and chronological reasoning, live repository and team state, KB identity, required reading, relevant reports, decisions and reasons, rejected approaches, unanswered questions and exact next step. Keep hypotheses separate from verified results and preserve the original scope of decisions.

### Windows and Spark

- Windows uses `C:\Users\manok\anaconda3\python.exe` and `JAVA_HOME=E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2`. Pipe inline Python through a PowerShell here-string to that interpreter with `-`.
- Spark uses `.venv/bin/python`. For SSH use `-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3`. Use `$env:SPARK_HOST` as supplied when it already contains the username.
- `tools/sync_to_spark.py` is additive and push-only. Retrieve outputs by explicit copy or a SHA-256-verified SSH stream. Preserve the Spark reference cache.

### Standard Recording Promotion Checklist

When Nikki requests promotion, include the Viewer updates.

1. Copy `.slimebin`, `.meta.json` and `_resets.jsonl` to `sessions_highrate/`. Confirm there are no personal identifiers, drops or `pauseTracking` flags.
2. For live wear, build or copy the active `.ref.npz` to the exact `processing_cache/ref_cache/` path required by `tools/ref_cache_lookup.py`. Confirm a cache hit without rebuilding.
3. Inspect the motion and narration. Write `etalon/timelines/<id>.timeline.json` with `schema_version=2`, `cohort`, `partner_recording` and motion, artifact and ground-truth segments. Confirm `tools/timeline_labels.py` reports zero errors.
4. If narrated, clean up the narration and save it in `etalon/narrations/<id>_narration.md`.
5. Under `processing_cache/viewer_cache/`, update `recording_tags.json` with tags, descriptions, jump segments and `calibration_summary` where relevant. Add concise timestamped observations to `annotations.json`, preserving existing entries.
6. For permanent regression coverage, register the recording in `etalon/` manifests and baselines and mirror it to Spark with `tools/sync_to_spark.py`.
