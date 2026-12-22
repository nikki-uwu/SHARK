# SlimeVR IK Engineering Reviewer Playbook

An independent reviewer answers two questions. **Is the change correct? Does the evidence show that it achieves Nikki's objective?**

Use the [Agent Brief](AGENT_BRIEF.md) for the mandatory boot read, delegation, KB, build commands, hardware scheduling and handoffs. Use the [Signal Debug Protocol](SIGNAL_DEBUG_PROTOCOL.md) to investigate physical behavior and the [Checklist](CHECKLIST.md) to assess the change. This playbook covers review, re-review and release.

## 1. When to run an independent review

Use a fresh, read-only `Model: "pro"` Reviewer for multi-file changes, new features, IK or signal processing, concurrency or lock changes, performance optimizations and pre-merge review into `alpha/v2`.

Keep exploratory prototypes moving. Review once the design stabilizes, before relying on it or merging it. Trivial local edits such as a typo, an isolated cosmetic constant or one line of UI styling can skip review. A small edit that changes physical behavior still needs review.

## 2. From the first check to release

Apply the stages within the requested scope. The responsible manager coordinates evidence, fixes and review for the whole change.

1. **Reproduce the behavior.** Identify what should change, when it should change and what must remain intact. For a fix, show that the check detects the original failure. Compare the candidate under the same conditions. For a new feature, establish an independent way to tell whether it works.
2. **Check the affected code first.** Inspect callers and sibling tests, reuse shared test helpers, format touched Kotlin with `spotlessApply` and compile new tests before handoff. Use `py_compile`, `:server:core:compileKotlin :server:core:compileTestKotlin` or `npx tsc --noEmit` as applicable. Aim for 1-10 seconds for syntax checks and under 30 seconds for the targeted check. Pass the fully qualified JUnit class name to `--gradle-test` and confirm `tests > 0` in the XML.
3. **Prepare the candidate.** Follow [Agent Brief Section 4](AGENT_BRIEF.md#4-engineering-and-build-requirements) for `tools/run_suite.py`. Aim for one `--tier full` run per clean pass before review. Include `--with-soak` (`PerformanceAndLeakSoakTest`) and `Round2AuditFixesTest` for posture, height or hot-path edits. Include `spotlessCheck` and `pnpm run lint` where applicable. For calibration, compare `--calib-eval` with `etalon/baseline_shark_v2_calib.json` and run `compare_live_vs_reference.py` on two relevant local captures, such as `043013` and `020547` for elevated Guardian floors.
4. **Review independently.** After local checks pass, give the reviewer the evidence in Section 3 and the assignment in Section 6. Reconcile findings across files and teams. If a necessary comparison is missing, return it to the responsible team. Keep release-only checks pending until the release run.
5. **Fix and re-review.** Resolve every `FIX NEEDED` item and document the measured cost of each `ACCEPTED` trade-off. Repeat affected checks. Give a fresh independent `Model: "pro"` Reviewer the changed hunks and new or modified regression tests. Check assertions, signs and time-window boundaries. Aim for a focused re-review under four minutes.
6. **Run the final release gate** in Section 4 after review fixes pass. Confirm the result on the combined build with the intended changes active. The Main Manager checks the combined evidence against the original request and follows up on any gaps before reporting completion.

### When a check fails

For a signal discrepancy, inspect raw motion before, during and after the event, including joint angles, headset motion and dropouts. Treat labels as clues and record newly identified blind spots or broken intervals. Establish what was observable and whether the test is valid before changing math, priors or tolerances. A solver statistic alone cannot settle the cause.

## 3. Prepare the evidence and divide the review

Give every reviewer the original question, agreed scope, expected behavior, baseline and candidate identity, and the evidence relevant to their assignment. Include the point in time and processing stage at which the outcome matters.

- **Diffs.** Generate `git diff -U5` per file or review assignment, within the [Agent Brief review limits](AGENT_BRIEF.md#independent-review). For a committed range use `git -C "[REPO_PATH]" diff -U5 [BASE_REF]..[HEAD_REF] -- <file>`. Include any relevant working-tree changes and new files outside the range. For re-review start at `[PRE_FIX_REF]`. Read narrow function windows around each hunk and follow affected callers.
- **Large changes.** Split reviews in parallel when the change reaches roughly 6-8 files, crosses repositories or touches large physics files such as `BackgroundReferenceEstimator.kt` or `UnifiedCalibrationSolver.kt`. Divide by domain or Checklist lens. Cover all relevant lenses and assign shared interfaces explicitly.
- **Pre-checks.** Supply `tools/check_architecture.py --check-codemap` and `tools/gate_and_pr_check.py --pr-check` output. Include Python import cycles, `javap` boxing and method sizes, API 26, ASCII and JUnit results. Include relevant benchmarks (`BenchE1`, `IkHotPathBench`, soak), replay traces, plots and `--diff-gate` comparisons. Refresh `CODE_MAP.md` with `--update-codemap --refresh-map` before commit or push.
- **Repository conventions.** Use the Windows Python, JDK 17, search and Spark transfer instructions in the Agent Brief. The server uses CRLF and tabs. `server/build.gradle.kts` overrides `.editorconfig` and sets `max_line_length` to `off`. Respect these settings when reviewing style.

## 4. Execution tiers and release evidence

Use [Agent Brief Section 5](AGENT_BRIEF.md#5-operational-conventions-and-safeguards) for host selection, parallelism and capacity. Overlap independent work across hosts while keeping timing measurements isolated.

- **Tier 1. Parallel checks.** Use incremental Gradle with `-PexcludeSoak` and pytest `--dist loadgroup -m "not tier2"`. Run independent physics checks, calibration, CMU SIL and replay sweeps in parallel where safe. The runner uses `tools/gradle_parallel_tests.init.gradle.kts` so `server/core/build.gradle.kts` stays untouched.
- **Tier 2. Isolated measurements.** Run `@pytest.mark.tier2` tests serially (`-n 0 -m tier2`). Run `PerformanceAndLeakSoakTest` and `IkHotPathBench` separately on a quiet host. Check the `< 30.0 us/tick` budget, memory growth, `p95` and `p99` latency without contention.
- **Tier 3. Final release.** Run `tools/run_suite.py --tier release --host both` once after review when both hosts are allowed. The two-host run combines full Python checks, a clean Gradle run (`spotlessCheck`, parallel tests, `shadowJar`, `--rerun-tasks --no-daemon`), standalone soak and the Spark Java Normal and Eq0 gate. With `--host auto`, check the selected hosts in the runner plan. If Nikki restricts a host, explicitly select the permitted host and identify any outstanding checks. Repeat the clean gate if the code changes afterwards.

Verify `dist\slimevr.jar` by SHA-256 (`Get-FileHash` on Windows). Incremental `generateBuildConfig` in `server/desktop/build.gradle.kts` can leave `GIT_COMMIT_HASH` stale because it does not track `.git/HEAD`. Match the JAR, reference hash, replay modes and captures using [Agent Brief Section 3](AGENT_BRIEF.md#3-system-map-and-existing-tools) and Checklist L5.2. Report matched baseline results separately from additional captures.

## 5. Build and review roles

Reuse an experienced Worker across investigation, edits and verification when permissions and context allow. The following assignments are available when the work benefits from separation. Keep review independent.

| Assignment | Use |
|---|---|
| `scout-mapper` | Read-only mapping of symbols, callers, consumers and `file:start-end` ranges. Before parallel changes share an arena or interface, check layouts, module contracts and test signatures. |
| `surgical-editor` | Inspect target functions and callers, then edit in an isolated copy. Use `EDIT-ONLY` when the exact edits and locations are known. Skip builds in that role. |
| `zero-read-runner` | Run the supplied commands in order without unnecessary source reads. On failure, return the exit code, relevant metrics and failing lines to the editor. Leave production code untouched. |
| `self` | Open-ended investigation, physics research or orchestration. Use a separate read-only `Model: "pro"` instance for independent review. |

Serialize coupled builds in a shared directory. Use separate `to_delete/<track>/` copies for parallel builds. In a shared folder, limit parallel edits to known, independent changes in separate locations. Assign diagnosis to someone who can inspect the code and evidence.

## 6. Independent reviewer assignment

Fill in the bracketed fields for each reviewer. Give all reviewers the same objective, even when they inspect different parts of the change.

```text
You are a fresh, independent, read-only Engineering Reviewer (Model "pro").
Parent conversation ID [PARENT_CONVERSATION_ID]. Current KB [KB_ID].
Follow engineering_review/AGENT_BRIEF.md Sections 0, 1 and 5 for the mandatory
reading, coordination and handoff.

Original objective and agreed scope [QUESTION AND DECISIONS]
Expected outcome and what must remain intact [BEHAVIOR, CONDITIONS AND STAGE]
Change under review [REPO, BRANCH, BASELINE AND CANDIDATE]
Your responsibility [FILES, INTERFACES AND CHECKLIST LENSES]
Inputs [DIFF PATH, PRE-CHECKS, TESTS, BENCHMARKS AND TRACES]
Review the changed hunks and relevant callers. Apply the server style settings
from Section 3 of this playbook.

1. Use engineering_review/CHECKLIST.md. Assess each applicable item in the
   assigned lenses (1-5) as PASS, N/A, ACCEPTED (trade-off + measured cost)
   or FIX NEEDED. Cite file:line and measured evidence.
2. Check whether the implementation and tests demonstrate the requested
   outcome under the stated conditions. Flag missing evidence for applicable
   claims and identify the check that would resolve each gap.
   For signal changes, assess whether the team followed engineering_review/SIGNAL_DEBUG_PROTOCOL.md.
   Use L5.1, L5.7, L5.10 and L5.11 to judge what reached the wearer and why.
3. Check correctness and simplicity. Flag unnecessary state, wrappers,
   duplicated solvers and substitute tests that bypass the real path.
4. Inspect the three largest runtime latency and allocation outliers and three
   largest tracking anomalies individually where applicable. Use the
   measurements and raw motion to explain each cause and its impact.
5. Check ASCII in changed files, permanent docs for scratch links, attribution,
   verified citations, licensing (including NC/NC-ND), Android API 26,
   Spotless and packaged Electron file:// assets where applicable.

Send the parent a concise report via send_message.
- State what the evidence establishes about the objective and any gap.
- Give a compact table of assigned lens statuses with one reason each.
- Summarize the outlier findings and measured effects.
- For each FIX NEEDED or ACCEPTED item give the checklist ID, file:line,
  defect or trade-off, measured impact and necessary action. Identify any
  measurement still missing.
```

## 7. Maintain the review

When a new failure mechanism, verification gap or proven optimization has wider relevance, refine an existing Checklist question or add one with its origin (`[commit_sha]` or `[capture_id]`). Preserve the reasoning and put the specific reproducer in a permanent unit, soak or continuous replay test. Promote useful local checks into JUnit or `--calib-eval` as appropriate.

Merge overlapping questions to keep the Checklist around 120-200 lines. Keep both review files in plain ASCII with ordinary hyphens.
