# SlimeVR IK Engineering Reviewer Playbook

Start every delegated worker (or Sub-Manager when a task is genuinely multi-part) with [AGENT_BRIEF.md](AGENT_BRIEF.md) (our short shared team/role guide paired with 3 concrete lines: role, exact file/recording scope + done condition, and monitoring window). Keep the **Builder** fast during initial implementation, follow the workflow practices below, and run a fresh `Model: "pro"` **Reviewer** subagent before trusting or merging meaningful changes.

> **Core Workflow Practices (Every Subagent & Manager - see also [AGENT_BRIEF.md](AGENT_BRIEF.md)):**
> 1. **Strict Scope, Summary-Only Managers & Proactive Handoffs (Sec 5):** Execute only the exact task asked; match delegation to scope (1 direct worker for bounded tasks; Sub-Manager only for genuinely multi-part work); Main Managers and Sub-Managers read concise worker summaries only (never raw logs/reports/diffs/source files directly, except files `nikki` points them to); Sub-Managers monitor & report both workers' and their OWN context size proactively (preventing silent manager compaction) and require a concise verified handoff before transferring a tight-context worker.
> 2. **Three Execution Tiers, Parallel Everywhere & Hardware Headroom (Sec 4 & Sec 5):** Run Tier 1 tests (98% of tests: logic, physics, sweeps, `--calib-eval`, CMU SIL, Spark) at full parallel speed ALWAYS via warm cached incremental Gradle (`--init-script "...\tools\gradle_parallel_tests.init.gradle.kts" -PexcludeSoak`), `--max-speed` for Python/Java gates, and internal parallelization of independent loops (`>= 4` solves/clips/child-JVMs) with deterministic index-ordered assertions. Respect `1 physical core free` (`2` SMT threads on x86 -> up to `30` threads / `14..15` JVM forks; `1` core on ARM64 Spark no-SMT -> `19/20`, `:8002` untouched), `>= 6 GB` free RAM & `>= 6 GB` free VRAM, and `OMP_NUM_THREADS=1`/`OPENBLAS_NUM_THREADS=1` inside parallel Python workers. Run Tier 2 timing/latency tests (`PerformanceAndLeakSoakTest`, `IkHotPathBench`) standalone on a quiet CPU, and reserve Tier 3 `--rerun-tasks --no-daemon` strictly for the SINGLE final clean release/packaging gate (still passing `--init-script ... -PexcludeSoak` + standalone soak). Do not run concurrent Gradle commands in the same `SlimeVR-Server/server/core/build/`.
> 3. **Physical-Data-First Diagnosis & Non-Binding Labels (Sec 2):** On any test, metric, or solver failure, NEVER diagnose solely from solver internals (`chi2`, `llGam`, `rawOff`, KPI summaries) or propose loosening tests/priors first - ALWAYS inspect raw physical motion before/during/after the window first (HMD drop, joint angles, dropouts) to classify valid data vs broken capture vs physical blind spot. Check existing recording segment labels first as non-binding orientation hints (spot-check raw frames, since newer algorithms may solve windows that broke older ones) and record descriptive hint labels for newly uncovered blind spots or broken windows.
> 4. **Python-First Canonical Reference (`shark_py/`) & Tests Always Upfront (Sec 2):** For new algorithmic features/fixes, follow **`Python-First Canonical Reference (shark_py/) -> Full-Dataset Parity Gate -> 1-to-1 Kotlin Port`** (`python -m shark_py verify-clean`, `pytest shark_py/tests`, `calib-eval`, `cmu-sil`, `--engine python` `28/28` Spark) before porting 1-to-1 to Kotlin. Always run `Edit -> Fast <30s Local Pre-Gate -> PR Review (per-file diffs) -> Fix/Hunk Re-Review -> Single Heavy Gate`. Dedicated runners report failures instead of silently editing production source files.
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
   - **Tier 1 cached incremental parallel Gradle (mandatory default):** Run warm cached incremental Gradle with `--init-script "E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\tools\gradle_parallel_tests.init.gradle.kts" -PexcludeSoak` (parallelizing across test classes while leaving `server/core/build.gradle.kts` untouched; use exact FQCN `--tests` + assert XML `tests > 0` for fast targeted loops, and `--rerun` on test tasks only when forcing re-execution without recompiling). Auto-include standalone **Tier 2** `PerformanceAndLeakSoakTest` & `Round2AuditFixesTest` on posture/height/hot-path edits, plus `spotlessCheck` / `pnpm run lint`. Never burn `--rerun-tasks --no-daemon` inside edit/debug loops.
   - `--calib-eval` vs `baseline_shark_v1_calib.json` + local 2-capture `compare_live_vs_reference.py` (`--max-speed` default for non-timing Python/Java gates, e.g. `043013`, `020547` for elevated-Guardian checks).
   - **Physical-data-first failure diagnosis (MANDATORY) & non-binding labels:** Whenever a test, metric, or solver fails, NEVER diagnose solely from solver internals (`chi2`, `llGam`, `rawOff`, KPI summaries) and NEVER propose loosening a test or tweaking a prior first. Check existing segment labels first to orient quickly, ALWAYS inspect raw physical motion before/during/after the window (HMD drop, joint angles, dropouts) to establish valid data vs broken capture vs physical blind spot, record a descriptive non-binding hint label whenever a real blind spot or broken segment is uncovered (always spot-checking raw frames, since newer algorithms may solve windows that broke older ones), and ONLY THEN fix the solver or annotate/remove the test.
   - **Promote real-bug catchers:** Good local tests that catch real bugs go into permanent JUnit / `--calib-eval` suites, declaring exact invariant, Tier 1 parallel-safe vs Tier 2 standalone timing, and core/RAM budget.
   - **Runners never edit prod code:** `zero-read-runner` NEVER silently edits production source files; fail fast and return the failure log so fixes go through `editor -> test -> review`.
2. **Pre-Bundled PR Review (`Model: "pro"`) Right After Pre-Gate:** Run independent `pro` PR review before Tier 3 `--rerun-tasks --no-daemon` (so the clean release gate runs only once unless review requires fixes). Supply `CHECKLIST.md`, **per-file `git diff -U5`** (avoid whole-PR diffs that truncate), pre-check output (`javap` boxing + `> 8,000 B` method size, pure-ASCII, API 26, test summary - optionally via `tools/gate_and_pr_check.py --pr-check`), and upfront style notes (`.editorconfig` `max_line_length` is overridden to `off` in `server/build.gradle.kts`; repo uses CRLF/tabs). Shard `> 10k` diffs via Section 3; Reviewers drill **Top-1 -> Top-2 -> Top-3** runtime and tracking outliers.
3. **Fix, Pre-Gate & `<4 min` Hunk Re-Review:** Fix every `FIX NEEDED` item, verify `ACCEPTED` trade-offs have measured numbers, re-run the fast `<30s` pre-gate, and run a fresh `Model: "pro"` Reviewer on per-file `git diff [PRE_FIX_REF]..HEAD` (+ new/edited regression tests) to catch subtle assertion or sign/window edge flaws.
4. **Single Final Tier 3 Release Gate (Section 4):** Once pre-gate and review fixes pass, run the SINGLE `--rerun-tasks --no-daemon` clean release/packaging build (still running the 40 non-soak classes in parallel via `--init-script "...\tools\gradle_parallel_tests.init.gradle.kts" -PexcludeSoak`), followed immediately by standalone Tier 2 `PerformanceAndLeakSoakTest` and `--max-speed` Python/Spark sweeps; re-run only if code changes afterwards.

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
- **Dynamic Full-Speed Execution & Hardware Headroom:** `run_ref_spike_gate.py`, `run_etalon_check.py`, and `run_cmu_sil_check.py` auto-scale with `--max-speed` as the standing default for non-timing sweeps. Across ALL parallel runners (Gradle, Java, Python, Spark): leave **`>= 1` physical core free** (`2` SMT threads free on x86 9950X3D -> up to `30` threads / `14..15` JVM forks; `1` core free on ARM64 GB10 Spark [no SMT] -> `19/20`, leaving `speech-to-text` port `8002` untouched), keep **`>= 6 GB` free RAM** and **`>= 6 GB` free GPU VRAM** (cap heavy `.ref.npz` workers by `(free_ram_gb - 6) / worker_gb`), and set `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` inside parallel Python workers.

---

## 4. Parallel Execution Tiers, Gradle Speedups & Soak Isolation

- **Hardware Headroom Ceiling (ALL Parallel Runners - Gradle, Java, Python, Spark):**
  - **CPU:** Always leave **`>= 1` physical core free** (`2` SMT threads free on x86 9950X3D -> up to `30` threads / `maxParallelForks = 14..15` ceiling; `1` core free on ARM64 GB10 Spark [1 thread/core, no SMT] -> `19/20` cores, keeping `:8002` untouched).
  - **RAM & VRAM:** Keep **`>= 6 GB` free RAM** and **`>= 6 GB` free GPU VRAM** (`workers <= (free_ram_gb - 6) / worker_gb`).
  - **BLAS/OMP Hygiene:** Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` inside parallel Python workers to prevent `N x 32` oversubscription.
- **Parallel Everywhere (Across Classes AND Inside Multi-Case Tests):**
  - Never run `>= 4` independent solves, capture sweeps, floor/seed sweeps, or child JVMs sequentially on 1 thread (e.g., `PhysicsProportionsCalibratorTest` 51-case sweep, `BatchHeapLimit128MTest` 9 child JVMs); parallelize internally and collect results deterministically by index before asserting.
  - Use `tools/gradle_parallel_tests.init.gradle.kts` (`SlimeVR-Server/server/core/build.gradle.kts` stays 100% untouched; default caps at `8` forks respecting `1 physical core free` on x86 SMT & ARM64, overridable via `-PtestForks=N`).
- **Tier 1 (98% of tests - pure logic, physics, sweeps, `--calib-eval`, CMU SIL, Spark - MANDATORY DEFAULT):**
  - Always run warm cached incremental Gradle with `--init-script` + `-PexcludeSoak` (and `--max-speed` for Python/Java sweeps). Use `--rerun` on test tasks only when forcing re-execution without recompiling Kotlin/Java:
    ```powershell
    ./gradlew --init-script "E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\tools\gradle_parallel_tests.init.gradle.kts" :server:core:test :server:desktop:test -PexcludeSoak
    ```
- **Tier 2 (Timing/Latency tests ONLY - `PerformanceAndLeakSoakTest`, `IkHotPathBench`):**
  - Run standalone / isolated (first or last, zero heavy parallel jobs beside it) so `< 30.0 us/tick` and `p95`/`p99` wall-clock budgets stay honest:
    ```powershell
    ./gradlew :server:core:test --tests "*PerformanceAndLeakSoakTest" --rerun-tasks --no-daemon
    ```
    *(In fast cached loops where classes are already built, replace `--rerun-tasks` with `--rerun` to skip recompiling.)*
- **Tier 3 (Single Final Release/Packaging Gate ONLY - once after PR review):**
  - Run ONE clean `--rerun-tasks --no-daemon` release build right before merge/packaging to guarantee zero stale incremental bytecode and exact `GIT_COMMIT_HASH` (`server/desktop/build.gradle.kts` `generateBuildConfig` does not track `.git/HEAD`), STILL running all 40 non-soak suites in parallel via `--init-script ... -PexcludeSoak`, followed immediately by Tier 2 standalone `PerformanceAndLeakSoakTest`:
    ```powershell
    ./gradlew --init-script "E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\tools\gradle_parallel_tests.init.gradle.kts" spotlessApply spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar -PexcludeSoak --rerun-tasks --no-daemon
    ```
- **Verify `dist\slimevr.jar` by SHA-256 (not `GIT_COMMIT_HASH`):** Incremental `generateBuildConfig` can leave stale commit hashes on dirty JARs; always check SHA-256 (`Get-FileHash`) when comparing against a frozen baseline JAR.

---

## 5. Sub-Manager Dispatch, Isolated Builds & Fast-Feedback Contract

- **Attach `AGENT_BRIEF.md` on Every Delegation:** Point every worker (and Sub-Manager for genuinely multi-part work) to `engineering_review/AGENT_BRIEF.md`, paired with 3 lines: (1) exact role, (2) exact file/recording scope and done condition, and (3) 5-min watchdog / check-in window.
- **Strict Task Scope & Summary-Only Managers:** Execute ONLY the exact task asked (no unrequested side audits or extra sweeps; mention optional follow-ups in 1 line after delivering). Main Managers and Sub-Managers do NOT read raw logs, reports, diffs, or source files directly (except files Nikki explicitly points them to); delegate reads to workers and work only from the concise summaries workers return.
- **Match Delegation to Task Scope & Shared Knowledge Base (`KB`):**
  - **Direct Worker:** Default for tiny bounded tasks (single file/doc set or 1 serialized build/test/Spark command).
  - **Task Sub-Manager:** Use for genuinely multi-file, multi-step, or multi-stage work; orient from concise worker summaries, plan around big files (`> 2,500` L via exact line maps & narrow reads), and keep builds serialized.
  - **Shared Knowledge Base (`KB`, read-only research broker):** Spawn ONE shared `KB` Sub-Manager per multi-track session and give its conversation ID to every active Task Sub-Manager (re-propagating the new `KB` ID to all active Sub-Managers immediately whenever `KB` rotates at `> 45%`). Task Sub-Managers send direct 3-line cards to `KB` ONLY for blocking physics, prior-art, or `Signal-First Triage` questions (Parent stays out of the middle). `KB` dispatches read-only scout(s) that verify current raw data / live `file:line`, write ONE concise brief under `to_delete/signal_briefs/<topic>.md`, and return ONLY the path + 2-3 line verdict; `KB` logs 1 line in `to_delete/signal_briefs/INDEX.md` without reading the full brief, forwards path + verdict directly to the requester, and hands off via `INDEX.md` upon crossing `> 45%`.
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
- **Proactive Context Monitoring & Rich Reasoning Handoff (`> 45%` trigger, Do NOT Kill Workers):** Managers track live `[Context Meter]` % (and `get_context_tree` across active subagents) alongside 5-min worker watchdogs. As soon as ANY agent (Parent, Sub-Manager, or worker) passes **`45%`** context (`> 45%`), write a **rich reasoning handoff** cleanly before the `50%` compaction wall (avoiding premature rotations and preventing dry 1-page summaries that drop critical context). Aim for **~1-2 pages (worker) or ~2-3 pages (Sub-Manager/Manager)** - still far cheaper than re-reading thousands of source lines from scratch - containing: (1) exact done vs remaining state, files touched, and verified checks/numbers, (2) exact files/line ranges already inspected (so the successor skips re-reading them), (3) the logical chain & *why* behind key decisions plus falsified dead ends/traps, (4) exact remaining step + verification command, and (5) mandatory onboarding docs (for managers). **Sub-Managers must monitor & report their OWN context `%` (not only workers')** on every check-in/status report and park rotated agents IDLE (NEVER kill).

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
