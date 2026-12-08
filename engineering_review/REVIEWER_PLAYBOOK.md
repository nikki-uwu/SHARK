# SlimeVR IK Engineering Reviewer Playbook

Start every delegated Sub-Manager and Worker with the **6-file project handbook** (`README.md`, `DEVELOPMENT_STORY.md`, `LESSONS_LEARNED.md`, [AGENT_BRIEF.md](AGENT_BRIEF.md), [CHECKLIST.md](CHECKLIST.md), and this playbook - plus the recovery guide and latest handoff in `to_delete/` for Managers/Sub-Managers) paired with 3 concrete lines: role, exact file/recording scope + done condition, and monitoring window / `KB` ID. Keep the **Builder** fast during initial implementation, follow the workflow practices below, and run a fresh `Model: "pro"` **Reviewer** subagent before trusting or merging meaningful changes.

> **Single Source of Truth:** General everyday workflow rules (Pre-Plan, `to_delete/<track>/` isolation, real-code debugging + `Signal-First Triage`, `KB` routing, parallel-by-default sweeps, hardware headroom, summary-only managers, and `> 45%` rich handoffs / no-kill) live in [AGENT_BRIEF.md](AGENT_BRIEF.md). This playbook covers **PR review, release gates, and Gradle/Kotlin CI mechanics**.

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

1. **Fast `<30s` Local Pre-Gate FIRST (Format First, Targeted First, Full Suite Once):**
   - **Format & compile tests before full suites:** Run `spotlessApply` on touched Kotlin files (and verify callers/sibling gates) **before** running full Gradle so formatting never forces a redundant full run. Compile newly written test files before handoff, reuse shared test-rig helpers, and grep sibling tests referencing modified classes before full suites - *why:* uncompiled mock typos in a handoff force the next worker to burn an extra verification cycle fixing boilerplate instead of verifying physics.
   - **Standing `< 2 s` architecture check:** Run `python tools/check_architecture.py --check-codemap` after code changes (and `--update-codemap --refresh-map` right before commit/push) - *why:* `< 2 s` automated check catches Python circular imports, compiled `@cfunc` seam leaks, Kotlin methods creeping near Java's `8,000 B` JIT cliff (`>= 7,000 B` warning), and stale `CODE_MAP.md` line anchors with zero manual maintenance.
   - **Standard Test Runner (Non-Negotiable):** Never hand-craft `pytest -n` counts, `--dist` flags, `OMP/MKL/NUMBA_NUM_THREADS=1`, `JAVA_HOME`, `gradlew --init-script`, or ad-hoc Spark SSH test loops, and **NEVER set `NUMBA_OPT=0` or `NUMBA_DISABLE_CACHE=1`** in any tier (always use the normal compiled transitive cache in `processing_cache/numba_cache/`). Always run `tools/run_suite.py` (uses `pyproject.toml` markers `slow`, `tier2`, `xdist_group`; normal unit tests carry zero markers):
     - Fast dev loop: `python tools/run_suite.py --tier fast [--py-target <path_or_nodeid>] [--gradle-test <FQCN>]` (`compileall`/`py_compile` + single-process `-n 0` `pytest -m "not slow and not tier2"`).
     - Full pre-gate: `python tools/run_suite.py --tier full --host auto [--with-soak]` (Python Pass 1 `-n <W> --dist loadgroup -m "not tier2"` -> Pass 2 `-n 0 -m tier2` -> `verify-clean` -> Gradle parallel `-PexcludeSoak`).
     - Release gate: `python tools/run_suite.py --tier release --host auto|both` (runs Windows Python full + Gradle Tier 3 + standalone soak concurrently with Spark `28/28` spike gate via `flock` + `taskset -c 1-9,11-19`, zero `/tmp/` writes).
     - Single-machine overrides: `--host win`, `--host spark` (fail-fast `flock -n` or `--wait`), `--python-only`, `--gradle-only`, `--dry-run`.
     - Hardware headroom (`>= 1` physical core free, `>= 8 GB` free RAM at `4.0 GB`/pytest worker & `5.0 GB`/build worker, all 6 `*_NUM_THREADS=1`, and auto-stripping `NUMBA_OPT=0`/`NUMBA_DISABLE_CACHE`) is enforced automatically in code.
     - Auto-include `--with-soak` (`PerformanceAndLeakSoakTest`) & `Round2AuditFixesTest` on posture/height/hot-path edits, plus `spotlessCheck` / `pnpm run lint`. Never burn `--tier release` or repeated `-O3` compiled `shark_py build` runs inside edit/debug loops, and run `--tier full` as rarely as possible (ideally once per clean pass before PR review).
   - `--calib-eval` vs `baseline_shark_v1_calib.json` + local 2-capture `compare_live_vs_reference.py` (`--max-speed` default for non-timing Python/Java gates, e.g. `043013`, `020547` for elevated-Guardian checks).
   - **Physical-data-first failure diagnosis (MANDATORY) & non-binding labels:** Whenever a test, metric, or solver fails, NEVER diagnose solely from solver internals (`chi2`, `llGam`, `rawOff`, KPI summaries) and NEVER propose loosening a test or tweaking a prior first. Check existing segment labels first to orient quickly, ALWAYS inspect raw physical motion before/during/after the window (HMD drop, joint angles, dropouts) to establish valid data vs broken capture vs physical blind spot, record a descriptive non-binding hint label whenever a real blind spot or broken segment is uncovered (always spot-checking raw frames, since newer algorithms may solve windows that broke older ones), and ONLY THEN fix the solver or annotate/remove the test.
   - **Promote real-bug catchers:** Good local tests that catch real bugs go into permanent JUnit / `--calib-eval` suites, declaring exact invariant, Tier 1 parallel-safe vs Tier 2 standalone timing, and core/RAM budget.
   - **Runners never edit prod code:** `zero-read-runner` NEVER silently edits production source files; fail fast and return the failure log so fixes go through `editor -> test -> review`.
2. **Pre-Bundled PR Review (`Model: "pro"`) Right After Pre-Gate:** Run independent `pro` PR review before Tier 3 `--rerun-tasks --no-daemon` (so the clean release gate runs only once unless review requires fixes). Supply `CHECKLIST.md`, **per-file `git diff -U5`** (avoid whole-PR diffs that truncate), pre-check output (`tools/check_architecture.py --check-codemap` + `tools/gate_and_pr_check.py --pr-check`: `javap` boxing + `>= 7,000 / 8,000 B` method size, Python cycles/`@cfunc` seams, pure-ASCII, API 26, test summary), and upfront style notes (`.editorconfig` `max_line_length` is overridden to `off` in `server/build.gradle.kts`; repo uses CRLF/tabs). Shard `>= 15`-file, cross-repo, or `> 10k` diffs via Section 3; Reviewers drill **Top-1 -> Top-2 -> Top-3** runtime and tracking outliers.
3. **Fix, Pre-Gate & `<4 min` Hunk Re-Review:** Fix every `FIX NEEDED` item, verify `ACCEPTED` trade-offs have measured numbers, re-run the fast `<30s` pre-gate, and run a fresh `Model: "pro"` Reviewer on per-file `git diff [PRE_FIX_REF]..HEAD` (+ new/edited regression tests) to catch subtle assertion or sign/window edge flaws.
4. **Single Final Tier 3 Release Gate (Section 4):** Once pre-gate and review fixes pass, run `python tools/run_suite.py --tier release --host auto|both` ONCE (runs clean `--rerun-tasks --no-daemon` Gradle release/packaging + standalone Tier 2 `PerformanceAndLeakSoakTest` + full Python suite concurrently with Spark `28/28` spike gate); re-run only if code changes afterwards.

---

## 3. Zero Mechanical Retries, Fresh Line Maps & Large-Diff Sharding

- **Zero Mechanical Retries & Fresh Line Maps:**
  - Refresh `CODE_MAP.md` line anchors and live map metadata on commits via `python tools/check_architecture.py --update-codemap --refresh-map`.
  - **Search:** Always use `git grep --untracked` or `Select-String` (or `findstr`); `rg` is NOT installed on Windows.
  - **Inline Python:** Pipe via `@'...'@ | C:\Users\manok\anaconda3\python.exe -` (never inline `pwsh -c` quotes; never assume bare `python`).
  - **JUnit:** Exact FQCN `--tests` + assert XML `tests > 0`.
  - **Spark pulls:** Always use `sync_to_spark.py --pull` (never ad-hoc `scp`).
  - **JDK 17 & Parent ID:** Set `JAVA_HOME=E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2` explicitly (never scan disks for `javac.exe`) and pass exact `[PARENT_CONVERSATION_ID]` to every subagent.
  - **Per-File Diffs & Style Notes:** Pass per-file `git diff -U5` to avoid truncation, and note upfront that `.editorconfig` `max_line_length` is overridden to `off` in `server/build.gradle.kts` (CRLF/tabs).
  - **JAR Identity & Pre-Check Helper:** Verify `dist\slimevr.jar` by SHA-256 (not `GIT_COMMIT_HASH`) when comparing against a frozen baseline JAR (Section 4); `tools/gate_and_pr_check.py` (`--pr-check` / `--diff-gate`) automates ASCII, `javap` boxing + `> 8,000 B` bytecode size, API-26, JUnit XML `tests > 0`, and gate-JSON diff summaries.
- **Shard `>= 15`-File, Cross-Repo, or `> 10k` Diffs (Parallel `Model: "pro"` Scouts) & Read Narrow Windows:** Split by domain/lens (e.g. (1) `L1 Geometry & Coordinate Frames`, (2) `L2 Signal Processing & Control`, (3) `L3/L4 Real-Time 200 Hz Runtime, Memory & Lifecycle`, (4) `L5 Verification, GUI, API 26 & Build`) and read narrow function windows around `git diff -U5` instead of loading entire large files - *why:* broad whole-file reads across 15-25+ files cross `50%` and trigger automatic mid-review compaction, which risks losing the review target or forcing slow re-read loops.
- **Dynamic Full-Speed Execution & Hardware Headroom:** `run_ref_spike_gate.py`, `run_etalon_check.py`, and `run_cmu_sil_check.py` auto-scale with `--max-speed` as the standing default for non-timing sweeps. Across ALL parallel runners (Gradle, Java, Python, Spark): leave **`>= 1` physical core free** (`2` SMT threads free on x86 9950X3D -> up to `30` threads / `14..15` JVM forks; `1` core free on ARM64 GB10 Spark [no SMT] -> `19/20`, leaving `speech-to-text` port `8002` untouched), keep **`>= 8 GB` free RAM** (`4.0 GB`/pytest worker, `5.0 GB`/build worker) and **`>= 6 GB` free GPU VRAM**, and set all 6 `*_NUM_THREADS=1` inside parallel Python workers (enforced automatically by `tools/run_suite.py`).

---

## 4. Parallel Execution Tiers, Gradle Speedups & Soak Isolation

- **Hardware Headroom Ceiling (ALL Parallel Runners - Gradle, Java, Python, Spark):**
  - **CPU:** Always leave **`>= 1` physical core free** (`2` SMT threads free on x86 9950X3D -> up to `30` threads; keep Gradle `maxParallelForks <= 8` so CPU-latency checks like `AutoHeadingRecoveryTest` never starve; `1` core free on ARM64 GB10 Spark [1 thread/core, no SMT] -> `19/20` cores, keeping `:8002` untouched).
  - **Full-Speed Both-Machine Default:** Unless `nikki` restricts a machine or GPU, overlap syncing and building on Windows and DGX Spark **in parallel** (never wait sequentially for build 1 before starting build 2) and split multi-clip sweeps across both machines.
  - **RAM & VRAM:** Keep **`>= 8 GB` free RAM** (`4.0 GB`/pytest worker, `5.0 GB`/build worker) and **`>= 6 GB` free GPU VRAM**.
  - **BLAS/OMP Hygiene:** Set all 6 `*_NUM_THREADS=1` (`OMP`, `OPENBLAS`, `MKL`, `NUMBA`, `TORCH`, `VECLIB_MAXIMUM`) inside parallel Python workers to prevent `N x 32` oversubscription.
- **Parallel Everywhere (Across Classes AND Inside Multi-Case Tests):**
  - Never run `>= 4` independent solves, capture sweeps, floor/seed sweeps, or child JVMs sequentially on 1 thread (e.g., `PhysicsProportionsCalibratorTest` 51-case sweep, `BatchHeapLimit128MTest` 9 child JVMs); parallelize internally and collect results deterministically by index before asserting.
  - `tools/run_suite.py` invokes `tools/gradle_parallel_tests.init.gradle.kts` (`SlimeVR-Server/server/core/build.gradle.kts` stays 100% untouched; capped at `<= 8` forks respecting `1 physical core free` on x86 SMT & ARM64).
- **Standard Test Runner (Non-Negotiable):** Never hand-craft `pytest -n` counts, `--dist` flags, `OMP/MKL/NUMBA_NUM_THREADS=1`, `JAVA_HOME`, `gradlew --init-script`, or ad-hoc Spark SSH test loops, and **NEVER set `NUMBA_OPT=0` or `NUMBA_DISABLE_CACHE=1`** in any tier (always use the normal compiled transitive cache in `processing_cache/numba_cache/`). Always run `tools/run_suite.py` (uses `pyproject.toml` markers `slow`, `tier2`, `xdist_group`; normal unit tests carry zero markers):
  - Fast dev loop: `python tools/run_suite.py --tier fast [--py-target <path_or_nodeid>] [--gradle-test <FQCN>]` (`compileall`/`py_compile` + single-process `-n 0` `pytest -m "not slow and not tier2"`).
  - Full pre-gate: `python tools/run_suite.py --tier full --host auto [--with-soak]` (Python Pass 1 `-n <W> --dist loadgroup -m "not tier2"` -> Pass 2 `-n 0 -m tier2` -> `verify-clean` -> Gradle parallel `-PexcludeSoak`).
  - Release gate: `python tools/run_suite.py --tier release --host auto|both` (runs Windows Python full + Gradle Tier 3 + standalone soak concurrently with Spark `28/28` spike gate via `flock` + `taskset -c 1-9,11-19`, zero `/tmp/` writes).
  - Single-machine overrides: `--host win`, `--host spark` (fail-fast `flock -n` or `--wait`), `--python-only`, `--gradle-only`, `--dry-run`.
  - Hardware headroom (`>= 1` physical core free, `>= 8 GB` free RAM at `4.0 GB`/pytest worker & `5.0 GB`/build worker, all 6 `*_NUM_THREADS=1`, and auto-stripping `NUMBA_OPT=0`/`NUMBA_DISABLE_CACHE`) is enforced automatically in code.
- **Tier Semantics Enforced by `tools/run_suite.py`:**
  - **Tier 1 (98% of tests - pure logic, physics, sweeps, `--calib-eval`, CMU SIL, Spark - MANDATORY DEFAULT):** Warm cached incremental Gradle (`-PexcludeSoak`, `<= 8` forks) + parallel `pytest` (`--dist loadgroup -m "not tier2"`).
  - **Tier 2 (Timing/RSS/Latency tests ONLY - `@pytest.mark.tier2`, `PerformanceAndLeakSoakTest`, `IkHotPathBench`):** Runs standalone / serial (`-n 0 -m tier2` and standalone soak) on a quiet CPU so `< 30.0 us/tick`, RSS deltas, and `p95`/`p99` wall-clock budgets stay honest.
  - **Tier 3 (Single Final Release/Packaging Gate ONLY - once after PR review):** Runs ONE clean `--rerun-tasks --no-daemon` release build (`spotlessApply spotlessCheck` + parallel tests + `shadowJar`) to guarantee zero stale incremental bytecode and exact `GIT_COMMIT_HASH` (`server/desktop/build.gradle.kts` `generateBuildConfig` does not track `.git/HEAD`), followed immediately by standalone Tier 2 `PerformanceAndLeakSoakTest` and concurrent Spark `28/28` spike gate.
- **Verify `dist\slimevr.jar` by SHA-256 (not `GIT_COMMIT_HASH`):** Incremental `generateBuildConfig` can leave stale commit hashes on dirty JARs; always check SHA-256 (`Get-FileHash`) when comparing against a frozen baseline JAR.

---

## 5. Sub-Manager Dispatch, Isolated Builds & 3-Role Contract

Follow [AGENT_BRIEF.md](AGENT_BRIEF.md) for general delegation, `KB` routing, `to_delete/<track>/` isolation, pre-planning, stop/escalate judgment, and `> 45%` rich handoffs / no-kill rules. Build/review-specific mechanics:

- **No Overlapping Builds:** Never run concurrent builds in the same `SlimeVR-Server/server/core/build/` (or shared repo) directory. Prefer sequential builds for coupled changes, or give parallel tracks their own standalone clone in `to_delete/<track>/`. Only use edit-only delegation for known pre-located edits in parallel within one folder - never debug failing tests or runtime behavior blind.
- **Fast Syntax/Compile Gate First:** Run the 1-10 s syntax/compile check (`py_compile`, `:server:core:compileKotlin :server:core:compileTestKotlin`, `npx tsc --noEmit`) before the `< 30 s` pre-gate (Section 2).

### 3-Role `define_subagent` Contract

- `scout-mapper` (read-only): locates symbols, callers/consumers, and `file:start-end` ranges via `CODE_MAP.md`, `git grep --untracked`, or `Select-String`; never edits.
- `surgical-editor` (`EDIT-ONLY` or isolated `to_delete/<track>/` clone): reads target functions + callers/consumers and applies clean edits; `EDIT-ONLY` applies only known pre-located edits with zero build calls.
- `zero-read-runner` (serialized run-only): executes exact supplied build/test commands without unnecessary source reads and **NEVER silently edits production source files** - on failure, fails fast and returns exit code, key metrics, and failing log lines so fixes follow `editor -> test -> review`.
- `self` subagents: open-ended reasoning, physics research, multi-part orchestration, or `Model: "pro"` Engineering Reviews (Section 6).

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
1. Inspect attached per-file `git diff -U5` (or run `git -C "[REPO_PATH]" diff -U5 [BASE_REF]..[HEAD_REF] -- <file>`) plus narrow surrounding function windows around modified hunks (avoid reading whole large files; pass per-file diffs to avoid truncation).
2. Review attached pre-check (`javap` boxing, pure-ASCII, API 26, test summary), benchmark (`BenchE1` / `IkHotPathBench` / `PerformanceAndLeakSoakTest`), and trace (`run_ref_spike_gate` / `run_etalon_check` / `run_cmu_sil_check` / `compare_live_vs_reference`) outputs.

Required workflow:
1. Audit every applicable question across assigned Lenses (1-5) of `CHECKLIST.md`, assigning one status per lens/item: `PASS`, `N/A`, `ACCEPTED (trade-off + measured cost)`, or `FIX NEEDED`.
2. Check **structural simplicity and end-to-end honesty**: flag ugly shortcuts or over-engineering (mega-structs passed to unrelated helpers, bloated glue wrappers, unnecessary standalone solver clones, or toy smoke tests substituting for real end-to-end replay/rebuild verification), not only correctness bugs.
3. Drill the Top-1 -> Top-2 -> Top-3 runtime latency/allocation outliers AND Top-1 -> Top-2 -> Top-3 continuous tracking spikes/anomalies individually using physical-data-first inspection (verify raw physical motion before/during/after any failure - HMD drop, joint angles, dropouts - before classifying solver bug vs broken data vs physical blind spot; treat recording segment labels as non-binding hints to spot-check against raw frames).
4. Verify zero non-ASCII bytes in changed lines, zero temporary-scratch directory links in permanent docs, clean attribution with zero unverified external links/citations (and zero `NC`/`NC-ND` assets), and `:server:core` Android API 26 / Spotless / Electron `file://` compliance where touched.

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
