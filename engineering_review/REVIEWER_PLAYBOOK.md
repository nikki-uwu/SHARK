# SlimeVR IK Engineering Reviewer Playbook

Start every delegated worker (or Sub-Manager when a task is genuinely multi-part) with [AGENT_BRIEF.md](AGENT_BRIEF.md) (our short shared team/role guide paired with 3 concrete lines: role, exact file/recording scope + done condition, and monitoring window). Keep the **Builder** fast during initial implementation, follow the workflow practices below, and run a fresh `Model: "pro"` **Reviewer** subagent before trusting or merging meaningful changes.

> **Core Workflow Practices (Every Subagent & Manager - see also [AGENT_BRIEF.md](AGENT_BRIEF.md)):**
> 1. **Strict Scope, Summary-Only Managers & Proactive Handoffs (Sec 5):** Execute only the exact task asked; match delegation to scope (1 direct worker for bounded tasks; Sub-Manager only for genuinely multi-part work); Main Managers and Sub-Managers read concise worker summaries only (never raw logs/reports/diffs/source files directly, except files `nikki` points them to); Sub-Managers monitor & report both workers' and their OWN context size proactively (preventing silent manager compaction) and require a concise verified handoff before transferring a tight-context worker.
> 2. **Fast Dev Builds & No Overlapping Builds (Sec 4 & Sec 5):** Use fast incremental parallel Gradle during edit/debug loops; reserve `--rerun-tasks --no-daemon --max-workers=1` strictly for the SINGLE final clean release/packaging gate (and standalone soak). Do not run concurrent Gradle commands in the same `SlimeVR-Server/server/core/build/`. Prefer sequential runs for coupled work, or give truly independent parallel tasks their own worktree (`workspace: "share"`); avoid blind test debugging without direct access to a fast check.
> 3. **Physical-Data-First Diagnosis & Non-Binding Labels (Sec 2):** On any test, metric, or solver failure, NEVER diagnose solely from solver internals (`chi2`, `llGam`, `rawOff`, KPI summaries) or propose loosening tests/priors first - ALWAYS inspect raw physical motion before/during/after the window first (HMD drop, joint angles, dropouts) to classify valid data vs broken capture vs physical blind spot. Check existing recording segment labels first as non-binding orientation hints (spot-check raw frames, since newer algorithms may solve windows that broke older ones) and record descriptive hint labels for newly uncovered blind spots or broken windows.
> 4. **Tests Always Upfront (Sec 2):** `Edit -> Fast <30s Local Pre-Gate -> PR Review (per-file diffs) -> Fix/Hunk Re-Review -> Single Heavy Gate`. Dedicated runners report failures instead of silently editing production source files.
> 5. **Zero Mechanical Retries & Fresh Line Maps (Sec 3):** Refresh `CODE_MAP.md` on commits; use `git grep --untracked` / `Select-String` (not `rg`), `@'...'@ | C:\Users\manok\anaconda3\python.exe -`, exact FQCN `--tests` + XML `tests > 0`, and `sync_to_spark.py --pull` (not ad-hoc `scp`).

---

## 1. When to Run the Reviewer

- **Run the Reviewer (`Model: "pro"`) for:**
  - Any multi-file change, new feature, IK/signal-processing change, concurrency/lock edit, or performance optimization pass
  - Pre-merge review before landing a branch into `alpha/v1`
- **Skip the Reviewer for:**
  - Trivial localized fixes (single-file typo/copy edit, isolated constant tweak, one-line UI styling adjustment)
  - Exploratory scratch work during initial prototyping (keep the Builder moving fast first; review once the design stabilizes)

---

## 2. Tests Always Upfront (`Edit -> Fast <30s Local Pre-Gate -> PR Review -> Fix/Hunk Re-Review -> Single Heavy Gate`)

1. **Fast `<30s` Local Pre-Gate FIRST (before any read-only PR review, `--rerun-tasks`, or Spark `28/28` run):**
   - Fast incremental parallel Gradle build + targeted JUnit with exact FQCN `--tests` AND asserting XML `tests > 0` (so Gradle cannot fake-pass with 0 tests run); auto-include `PerformanceAndLeakSoakTest` & `Round2AuditFixesTest` on posture/height edits, plus `spotlessCheck` / `pnpm run lint`. Never burn `--rerun-tasks --no-daemon --max-workers=1` inside edit/debug loops.
   - `--calib-eval` vs `baseline_shark_v1_calib.json` + local 2-capture `compare_live_vs_reference.py` (e.g., `043013`, `020547` for elevated-Guardian checks).
   - **Physical-data-first failure diagnosis (MANDATORY) & non-binding labels:** Whenever a test, metric, or solver fails, NEVER diagnose solely from solver internals (`chi2`, `llGam`, `rawOff`, KPI summaries) and NEVER propose loosening a test or tweaking a prior first. Check existing segment labels first to orient quickly, ALWAYS inspect raw physical motion before/during/after the window (HMD drop, joint angles, dropouts) to establish valid data vs broken capture vs physical blind spot, record a descriptive non-binding hint label whenever a real blind spot or broken segment is uncovered (always spot-checking raw frames, since newer algorithms may solve windows that broke older ones), and ONLY THEN fix the solver or annotate/remove the test.
   - **Promote real-bug catchers:** Good local tests that catch real bugs go into permanent JUnit / `--calib-eval` suites.
   - **Runners never edit prod code:** `zero-read-runner` NEVER silently edits production source files; fail fast and return the failure log so fixes go through `editor -> test -> review`.
2. **Pre-Bundled PR Review (`Model: "pro"`) Right After Pre-Gate:** Run independent `pro` PR review before `--rerun-tasks --no-daemon --max-workers=1` (so the heavy gate runs only once unless review requires fixes). Supply `CHECKLIST.md`, **per-file `git diff -U5`** (avoid whole-PR diffs that truncate), pre-check output (`javap` boxing + `> 8,000 B` method size, pure-ASCII, API 26, test summary - optionally via `tools/gate_and_pr_check.py --pr-check`), and upfront style notes (`.editorconfig` `max_line_length` is overridden to `off` in `server/build.gradle.kts`; repo uses CRLF/tabs). Shard `> 10k` diffs via Section 3; Reviewers drill **Top-1 -> Top-2 -> Top-3** runtime and tracking outliers.
3. **Fix, Pre-Gate & `<4 min` Hunk Re-Review:** Fix every `FIX NEEDED` item, verify `ACCEPTED` trade-offs have measured numbers, re-run the fast `<30s` pre-gate, and run a fresh `Model: "pro"` Reviewer on per-file `git diff [PRE_FIX_REF]..HEAD` (+ new/edited regression tests) to catch subtle assertion or sign/window edge flaws.
4. **Single Final Heavy Gate (Section 4):** Once pre-gate and review fixes pass, run the SINGLE `--rerun-tasks --no-daemon --max-workers=1` clean release/packaging test run (plus standalone soak and any required Spark sweep); re-run only if code changes afterwards.

---

## 3. Zero Mechanical Retries, Fresh Line Maps & Large-Diff Sharding

- **Zero Mechanical Retries & Fresh Line Maps:**
  - Refresh `CODE_MAP.md` line anchors on commits.
  - **Search:** Always use `git grep --untracked` or `Select-String` (or `findstr`); `rg` is NOT installed on Windows.
  - **Inline Python:** Pipe via `@'...'@ | C:\Users\manok\anaconda3\python.exe -` (never inline `pwsh -c` quotes; never assume bare `python`).
  - **JUnit:** Exact FQCN `--tests` + assert XML `tests > 0`.
  - **Spark pulls:** Always use `sync_to_spark.py --pull` (never ad-hoc `scp`).
  - **JDK 17 & Parent ID:** Set `JAVA_HOME=E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2` explicitly (never scan disks for `javac.exe`) and pass exact `[PARENT_CONVERSATION_ID]` to every subagent.
  - **Per-File Diffs & Style Notes:** Pass per-file `git diff -U5` to avoid truncation, and note upfront that `.editorconfig` `max_line_length` is overridden to `off` in `server/build.gradle.kts` (CRLF/tabs).
  - **JAR Identity & Pre-Check Helper:** Verify `dist\slimevr.jar` by SHA-256 (not `GIT_COMMIT_HASH`) when comparing against a frozen baseline JAR (Section 4); `tools/gate_and_pr_check.py` (`--pr-check` / `--diff-gate`) automates ASCII, `javap` boxing + `> 8,000 B` bytecode size, API-26, JUnit XML `tests > 0`, and gate-JSON diff summaries.
- **Shard `> 10k` Line Diffs (4 Parallel `Model: "pro"` Scouts):** Split `L1` and `L2` so single scouts do not compact context: (1) `L1 Geometry & Coordinate Frames`, (2) `L2 Signal Processing & Control`, (3) `L3/L4 Real-Time 200 Hz Runtime, Memory & Lifecycle`, (4) `L5 Verification, GUI, API 26 & Build`.
- **Dynamic Full-Speed SIL Execution:** `run_ref_spike_gate.py`, `run_etalon_check.py`, and `run_cmu_sil_check.py` auto-scale instead of hardcoded `8-10` caps: safe default keeps `>= 2` physical cores (`4` SMT on Windows, `>= 2` on Spark) and `>= 6 GB` RAM/VRAM free; `--max-speed` uses full CPU (`os.cpu_count()` on Windows, `19/20` on Spark, leaving `speech-to-text` port `8002` untouched).

---

## 4. Gradle Build, Packaging & Soak Verification Speedups

- **Fast incremental parallel Gradle in edit/debug loops:** Always use fast incremental parallel Gradle (default daemon + parallel workers) during edit, debug, and local pre-gate loops. Reserve `--rerun-tasks --no-daemon --max-workers=1` strictly for the SINGLE final clean release/packaging gate below (and standalone soak).
- **Combine `--rerun-tasks` test + `shadowJar` run (once after PR review):** Once pre-gate and PR review fixes pass, combine formatting, JUnit tests, and fat-JAR packaging into a single Gradle invocation instead of running separate clean builds:
  ```powershell
  ./gradlew spotlessApply spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1
  ```
  This saves a full Gradle daemon startup + compilation cycle and bypasses incremental `generateBuildConfig` caching (`server/desktop/build.gradle.kts` does not track `.git/HEAD`, so incremental `shadowJar` can embed a stale `GIT_COMMIT_HASH`).
- **Verify `dist\slimevr.jar` by SHA-256 (not `GIT_COMMIT_HASH`):** Incremental `generateBuildConfig` can leave stale commit hashes on dirty JARs; always check SHA-256 (`Get-FileHash`) when comparing against a frozen baseline JAR.
- **Run `PerformanceAndLeakSoakTest` standalone when isolating timing:** Inside a long multi-hundred-test `--rerun-tasks` worker, `PerformanceAndLeakSoakTest`'s `30.0 us/tick` active-reset wall-clock gate can transiently spike due to JVM warmup and OS scheduling noise. Keep fast targeted test classes in edit loops, and whenever a full-suite run hits borderline soak jitter, re-run `PerformanceAndLeakSoakTest` standalone on an otherwise quiet workstation:
  ```powershell
  ./gradlew :server:core:test --tests "*PerformanceAndLeakSoakTest" --rerun-tasks --no-daemon
  ```

---

## 5. Sub-Manager Dispatch, Isolated Builds & Fast-Feedback Contract

- **Attach `AGENT_BRIEF.md` on Every Delegation:** Point every worker (and Sub-Manager for genuinely multi-part work) to `engineering_review/AGENT_BRIEF.md`, paired with 3 lines: (1) exact role, (2) exact file/recording scope and done condition, and (3) 5-min watchdog / check-in window.
- **Strict Task Scope & Summary-Only Managers:** Execute ONLY the exact task asked (no unrequested side audits or extra sweeps; mention optional follow-ups in 1 line after delivering). Main Managers and Sub-Managers do NOT read raw logs, reports, diffs, or source files directly (except files Nikki explicitly points them to); delegate reads to workers and work only from the concise summaries workers return.
- **Match Delegation to Task Scope (Do NOT Force Sub-Managers or Parallel Workers):**
  - **Direct Worker:** Default for bounded tasks (single file/doc set, targeted bug/audit, or 1 serialized build/test/Spark command). Do NOT add a Sub-Manager layer or parallel workers when 1 focused worker owns the job cleanly.
  - **Sub-Manager:** Use ONLY for genuinely multi-file, multi-step, or multi-stage work; orient from concise worker summaries, coordinate scoped workers (`workspace: "share"` or `EDIT-ONLY` only when tasks are truly independent), and keep builds serialized.
- **No Overlapping Builds:** Do not run concurrent Gradle commands in the same `SlimeVR-Server/server/core/build/` directory. Prefer sequential builds for coupled changes, or give truly independent parallel tasks their own isolated worktree (`workspace: "share"`). Only use edit-only delegation for known pre-located edits in parallel within one folder - never debug failing tests or runtime behavior blind.
- Workers jump via `CODE_MAP.md`, `git grep --untracked`, or `Select-String` instead of scanning 3,000-line files; trace callers and downstream consumers (e.g., `HumanSkeleton`) before changing constants, offsets, or interfaces.
- Run the 1-10 s syntax/compile gate first via the serialized runner or inside `workspace: "share"` (`py_compile`, `:server:core:compileKotlin :server:core:compileTestKotlin`, `npx tsc --noEmit`), then the `<30s` pre-gate (Section 2).

### 3-Role `define_subagent` Contract

- `scout-mapper` (read-only): locates symbols, callers/consumers, and `file:start-end` ranges via `CODE_MAP.md`, `git grep --untracked`, or `Select-String`; never edits.
- `surgical-editor` (`EDIT-ONLY` or `workspace: "share"`): reads target functions + callers/consumers and applies clean edits; `EDIT-ONLY` applies only known pre-located edits with zero Gradle calls (use `workspace: "share"` for compile/debug loops).
- `zero-read-runner` (serialized run-only): the single serialized runner touching `server/core/build/`; executes exact supplied commands without unnecessary source reads and **NEVER silently edits production source files** - on failure, fails fast and returns exit code, key metrics, and failing log lines so fixes follow `editor -> test -> review`.
- `self` subagents: open-ended reasoning, physics research, multi-part orchestration, or `Model: "pro"` Engineering Reviews (Section 6).

### Clear Stop-on-Pass & Proactive Context Monitoring

- **Stop on pass & keep replies concise:** Declare pass criteria upfront (e.g., compile + exact FQCN JUnit with XML `tests > 0`); stop on pass rather than running unrequested probes (such as lower `-Xmx` limits after `-Xmx128M` passes). Diagnose further only on failure or unverified assumptions, and redirect verbose stdout to log files.
- **Proactive Context Monitoring & Verified Handoff (Do NOT Blindly Kill Workers):** Managers run concrete 5-min worker watchdogs to check progress and transcript size before stalls or compaction hit, rotating proactively before ~50% context (~350-400 KB) so zero workers compact. **Sub-Managers must also monitor & report their OWN context size (not only workers')** on every check-in/status report to avoid silent manager compaction, rotating or handing off cleanly before hitting ~50% context. If a worker approaches that ceiling, decide whether it can finish cleanly right now or transfer the task to a fresh worker; before transferring, require a concise verified handoff (exact findings, files/lines already checked, files touched, checks run, and exact remaining step) so the next worker continues directly instead of re-reading the same files and compacting in a loop.

---

## 6. Fresh `pro` Reviewer Subagent Invocation Template

Copy and customize the bracketed fields (and scope to a single lens when sharding a `> 10k` diff) when invoking a `Model: "pro"` Reviewer subagent:

```text
You are an independent Engineering Reviewer (`Model: "pro"`). Do NOT modify source files.
Parent caller conversationId for `send_message`: `[PARENT_CONVERSATION_ID]`.
Review [SCOPE / LENS ASSIGNMENT] for [BRANCH / COMMIT RANGE / PR DESCRIPTION] against:
- `E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\engineering_review\CHECKLIST.md`

Windows & style notes:
- Pipe inline Python via `@'...'@ | C:\Users\manok\anaconda3\python.exe -` (never inline `pwsh -c` quotes or bare `python`).
- `rg` is NOT installed on Windows; use `git grep --untracked`, PowerShell `Select-String`, or `findstr`.
- `.editorconfig` `max_line_length` is overridden to `off` in `server/build.gradle.kts` (repo uses CRLF and tabs); do not flag long lines or CRLF/tabs.

Inputs to inspect:
1. Inspect attached per-file `git diff -U5` (or run `git -C "[REPO_PATH]" diff -U5 [BASE_REF]..[HEAD_REF] -- <file>`) plus surrounding context of modified functions (pass per-file diffs to avoid truncation).
2. Review attached pre-check (`javap` boxing, pure-ASCII, API 26, test summary), benchmark (`BenchE1` / `IkHotPathBench` / `PerformanceAndLeakSoakTest`), and trace (`run_ref_spike_gate` / `run_etalon_check` / `run_cmu_sil_check` / `compare_live_vs_reference`) outputs.

Required workflow:
1. Audit every applicable question across assigned Lenses (1-5) of `CHECKLIST.md`, assigning one status per lens/item: `PASS`, `N/A`, `ACCEPTED (trade-off + measured cost)`, or `FIX NEEDED`.
2. Drill the Top-1 -> Top-2 -> Top-3 runtime latency/allocation outliers AND Top-1 -> Top-2 -> Top-3 continuous tracking spikes/anomalies individually using physical-data-first inspection (verify raw physical motion before/during/after any failure - HMD drop, joint angles, dropouts - before classifying solver bug vs broken data vs physical blind spot; treat recording segment labels as non-binding hints to spot-check against raw frames).
3. Verify zero non-ASCII bytes in changed lines, zero temporary-scratch directory links in permanent docs, clean attribution with zero unverified external links/citations (and zero `NC`/`NC-ND` assets), and `:server:core` Android API 26 / Spotless / Electron `file://` compliance where touched.

Return to `[PARENT_CONVERSATION_ID]` via `send_message` a concise report (keep parent context slim):
- **Lens Status Table:** Assigned lens overall status + 1-line rationale each.
- **Outlier Drill (Runtime + Tracking):** Top-1 / Top-2 / Top-3 classification and measured impact.
- **Actionable Items ONLY:** List every `FIX NEEDED` and `ACCEPTED` item with `file:line`, checklist ID (e.g. `L3.2`), concrete defect/cost, and exact fix/guard needed. Omit passing boilerplate.
```

---

## 7. Living Maintenance Rule

Whenever live testing, Spark verification, or code review catches a **genuinely new bug class, verification trap, or winning optimization trick**:

1. Append **one crisp question bullet** (or refine an existing bullet) in `CHECKLIST.md` with its 1-tag origin (`[commit_sha]` or `[capture_id]`).
2. Add a permanent **regression test** (unit, soak, or continuous replay gate) covering that exact failure mode so the check stays automated.
3. Keep `CHECKLIST.md` around ~120-200 lines by merging overlapping bullets whenever new lessons are added.
4. Keep `CHECKLIST.md` and `REVIEWER_PLAYBOOK.md` strictly pure ASCII (`0` bytes > 127) with plain hyphens `-`.
