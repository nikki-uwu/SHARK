# SlimeVR IK Engineering Reviewer Playbook

Keep the **Builder** fast during initial implementation, follow the three mandatory rules below, and run a fresh `Model: "pro"` **Reviewer** subagent before trusting or merging meaningful changes.

> **3 Mandatory Workflow Rules (Every Subagent & Sub-Manager):**
> 1. **Isolated Builds (Sec 5):** Never run concurrent Gradle commands in `SlimeVR-Server/server/core/build/`. Parallel edit sub-managers use `workspace: "share"` or edit-only (zero Gradle calls); only ONE serialized runner touches `server/core/build/`.
> 2. **Tests Always Upfront (Sec 2):** `Edit -> Fast <30s Local Pre-Gate -> Heavy Gate -> PR Review -> Re-test if changed`. Runners NEVER silently edit production source files.
> 3. **Zero Mechanical Retries & Fresh Line Maps (Sec 3):** Refresh `CODE_MAP.md` on commits; use `git grep --untracked` / `Select-String` (never `rg`), `@'...'@ | C:\Users\manok\anaconda3\python.exe -`, exact FQCN `--tests` + XML `tests > 0`, and `sync_to_spark.py --pull` (never `scp`).

---

## 1. When to Run the Reviewer

- **Run the Reviewer (`Model: "pro"`) for:**
  - Any multi-file change, new feature, IK/signal-processing change, concurrency/lock edit, or performance optimization pass
  - Pre-merge review before landing a branch into `alpha/v1`
- **Skip the Reviewer for:**
  - Trivial localized fixes (single-file typo/copy edit, isolated constant tweak, one-line UI styling adjustment)
  - Exploratory scratch work during initial prototyping (keep the Builder moving fast first; review once the design stabilizes)

---

## 2. Tests Always Upfront (`Edit -> Fast <30s Local Pre-Gate -> Heavy Gate -> PR Review -> Re-test if changed`)

1. **Fast `<30s` Local Pre-Gate FIRST (before any read-only PR review, `--rerun-tasks`, or Spark `27/27` run):**
   - Incremental build + targeted JUnit with exact FQCN `--tests` AND asserting XML `tests > 0` (so Gradle cannot fake-pass with 0 tests run); auto-include `PerformanceAndLeakSoakTest` & `Round2AuditFixesTest` on posture/height edits, plus `spotlessCheck` / `pnpm run lint`.
   - `--calib-eval` vs `baseline_shark_v1_calib.json` + local 2-capture `compare_live_vs_reference.py` (e.g., `043013`, `020547` for elevated-Guardian checks).
   - **Promote real-bug catchers:** Good local tests that catch real bugs go into permanent JUnit / `--calib-eval` suites.
   - **Runners never edit prod code:** `zero-read-runner` NEVER silently edits production source files; fail fast and return the failure log so fixes go through `editor -> test -> review`.
2. **Heavy Gate (Section 4):** Once the `<30s` pre-gate passes, run the required `--rerun-tasks` test/packaging or Spark sweep.
3. **Pre-Bundled PR Review (`Model: "pro"`):** Supply `CHECKLIST.md`, `git diff -U5`, and automated pre-check output (`javap` boxing check, pure-ASCII check, API 26 check, passing test summary) so Reviewers never trawl 90 steps blindly (shard `> 10k` diffs via Section 3). Reviewers audit checklist lenses and drill **Top-1 -> Top-2 -> Top-3** runtime and tracking outliers.
4. **Fix, Re-Test & `<4 min` Hunk Re-Review:** Fix every `FIX NEEDED` item, verify `ACCEPTED` trade-offs have measured numbers, re-run tests + Section 4 final gate if code changed, and run a fresh `Model: "pro"` Reviewer on `git diff [PRE_FIX_REF]..HEAD` (+ new/edited regression tests) to catch subtle assertion or sign/window edge flaws.

---

## 3. Zero Mechanical Retries, Fresh Line Maps & Large-Diff Sharding

- **Zero Mechanical Retries & Fresh Line Maps:**
  - Refresh `CODE_MAP.md` line anchors on commits.
  - **Search:** Always use `git grep --untracked` or `Select-String` (or `findstr`); `rg` is NOT installed on Windows.
  - **Inline Python:** Pipe via `@'...'@ | C:\Users\manok\anaconda3\python.exe -` (never inline `pwsh -c` quotes; never assume bare `python`).
  - **JUnit:** Exact FQCN `--tests` + assert XML `tests > 0`.
  - **Spark pulls:** Always use `sync_to_spark.py --pull` (never ad-hoc `scp`).
  - **JDK 17 & Parent ID:** Set `JAVA_HOME=E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2` explicitly (never scan disks for `javac.exe`) and pass exact `[PARENT_CONVERSATION_ID]` to every subagent.
- **Shard `> 10k` Line Diffs (4 Parallel `Model: "pro"` Scouts):** Split `L1` and `L2` so single scouts do not compact context: (1) `L1 Geometry & Coordinate Frames`, (2) `L2 Signal Processing & Control`, (3) `L3/L4 Real-Time 200 Hz Runtime, Memory & Lifecycle`, (4) `L5 Verification, GUI, API 26 & Build`.
- **Dynamic Full-Speed SIL Execution:** `run_ref_spike_gate.py`, `run_etalon_check.py`, and `run_cmu_sil_check.py` auto-scale instead of hardcoded `8-10` caps: safe default keeps `>= 2` physical cores (`4` SMT on Windows, `>= 2` on Spark) and `>= 6 GB` RAM/VRAM free; `--max-speed` uses full CPU (`os.cpu_count()` on Windows, `19/20` on Spark, leaving `speech-to-text` port `8002` untouched).

---

## 4. Gradle Build, Packaging & Soak Verification Speedups

- **Combine `--rerun-tasks` test + `shadowJar` run:** Once fixes are complete, combine formatting, JUnit tests, and fat-JAR packaging into a single Gradle invocation instead of running separate clean builds:
  ```powershell
  ./gradlew spotlessApply spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1
  ```
  This saves a full Gradle daemon startup + compilation cycle and bypasses incremental `generateBuildConfig` caching (`server/desktop/build.gradle.kts` does not track `.git/HEAD`, so incremental `shadowJar` can embed a stale `GIT_COMMIT_HASH`).
- **Run `PerformanceAndLeakSoakTest` standalone when isolating timing:** Inside a long multi-hundred-test `--rerun-tasks` worker, `PerformanceAndLeakSoakTest`'s `30.0 us/tick` active-reset wall-clock gate can transiently spike due to JVM warmup and OS scheduling noise. Keep fast targeted test classes in edit loops, and whenever a full-suite run hits borderline soak jitter, re-run `PerformanceAndLeakSoakTest` standalone on an otherwise quiet workstation:
  ```powershell
  ./gradlew :server:core:test --tests "*PerformanceAndLeakSoakTest" --rerun-tasks --no-daemon
  ```

---

## 5. Sub-Manager Dispatch, Isolated Builds & Fast-Feedback Contract

- **Isolated Builds (Zero Collisions):** Never run concurrent Gradle commands in the same `SlimeVR-Server/server/core/build/` directory. Parallel edit sub-managers use `workspace: "share"` or run **edit-only with zero Gradle calls**; only **ONE serialized build/test runner** touches `server/core/build/`.
- **Manager -> Sub-Manager vs. Worker Split (check `CODE_MAP.md` sizes first; do NOT read large files in parent chat to plan):**
  - **Worker (`Model: "pro"`):** Single short bounded job (1 file scope or 1 serialized build/test/Spark command).
  - **Sub-Manager (`Model: "pro"`):** Multi-file, multi-step, or large-file task; orient minimally, then dispatch parallel Workers (`workspace: "share"` or edit-only) rather than doing large reads/edits solo.
- Jump via `CODE_MAP.md`, `git grep --untracked`, or `Select-String` instead of scanning 3,000-line files; trace callers and downstream consumers (e.g., `HumanSkeleton`) before changing constants, offsets, or interfaces.
- Run the 1-10 s syntax/compile gate first via the serialized runner or inside `workspace: "share"` (`py_compile`, `:server:core:compileKotlin :server:core:compileTestKotlin`, `npx tsc --noEmit`), then the `<30s` pre-gate (Section 2).

### 3-Role `define_subagent` Contract

- `scout-mapper` (read-only): locates symbols, callers/consumers, and `file:start-end` ranges via `CODE_MAP.md`, `git grep --untracked`, or `Select-String`; never edits.
- `surgical-editor` (edit-only or `workspace: "share"`): reads target functions + callers/consumers and applies clean edits; when running concurrently, performs zero shared-repo Gradle calls (uses `workspace: "share"` if compiling locally).
- `zero-read-runner` (serialized run-only): the single serialized runner touching `server/core/build/`; executes exact supplied commands without unnecessary source reads and **NEVER silently edits production source files** - on failure, fails fast and returns exit code, key metrics, and failing log lines so fixes follow `editor -> test -> review`.
- `self` subagents: open-ended reasoning, physics research, multi-part orchestration, or `Model: "pro"` Engineering Reviews (Section 6).

### Clear Stop-on-Pass & Context Hygiene

- Declare pass criteria upfront (e.g., compile + exact FQCN JUnit with XML `tests > 0`); stop on pass rather than running unrequested probes (such as lower `-Xmx` limits after `-Xmx128M` passes). Diagnose further only on failure or unverified assumptions.
- Keep replies concise: redirect verbose stdout to log files instead of pasting multi-thousand-line dumps. Stop stalled or looping workers, narrow exact `file:symbol` scope, and relaunch fresh.

---

## 6. Fresh `pro` Reviewer Subagent Invocation Template

Copy and customize the bracketed fields (and scope to a single lens when sharding a `> 10k` diff) when invoking a `Model: "pro"` Reviewer subagent:

```text
You are an independent Engineering Reviewer (`Model: "pro"`). Do NOT modify source files.
Parent caller conversationId for `send_message`: `[PARENT_CONVERSATION_ID]`.
Review [SCOPE / LENS ASSIGNMENT] for [BRANCH / COMMIT RANGE / PR DESCRIPTION] against:
- `E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\engineering_review\CHECKLIST.md`

Windows tool notes:
- Pipe inline Python via `@'...'@ | C:\Users\manok\anaconda3\python.exe -` (never inline `pwsh -c` quotes or bare `python`).
- `rg` is NOT installed on Windows; use `git grep --untracked`, PowerShell `Select-String`, or `findstr`.

Inputs to inspect:
1. Inspect attached `git diff -U5` (or run `git -C "[REPO_PATH]" diff -U5 [BASE_REF]..[HEAD_REF]`) plus surrounding context of modified functions.
2. Review attached pre-check (`javap` boxing, pure-ASCII, API 26, test summary), benchmark (`BenchE1` / `IkHotPathBench` / `PerformanceAndLeakSoakTest`), and trace (`run_ref_spike_gate` / `run_etalon_check` / `run_cmu_sil_check` / `compare_live_vs_reference`) outputs.

Required workflow:
1. Audit every applicable question across assigned Lenses (1-5) of `CHECKLIST.md`, assigning one status per lens/item: `PASS`, `N/A`, `ACCEPTED (trade-off + measured cost)`, or `FIX NEEDED`.
2. Drill the Top-1 -> Top-2 -> Top-3 runtime latency/allocation outliers AND Top-1 -> Top-2 -> Top-3 continuous tracking spikes/anomalies individually to verify whether each is a fixable bug or accepted physics/hardware behavior.
3. Verify zero non-ASCII bytes in changed lines, zero temporary-scratch directory links in permanent docs, and `:server:core` Android API 26 / Spotless / Electron `file://` compliance where touched.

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
