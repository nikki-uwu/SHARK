# SlimeVR IK Engineering Reviewer Playbook

Keep the **Builder** fast and unafraid during initial implementation, then run a fresh, independent `pro` **Reviewer** subagent before trusting or merging meaningful changes.

---

## 1. When to Run the Reviewer

- **Run the Reviewer (`Model: "pro"`) for:**
  - Any multi-file change, new feature, IK/signal-processing change, concurrency/lock edit, or performance optimization pass
  - Pre-merge review before landing a branch into `alpha/v1`
- **Skip the Reviewer for:**
  - Trivial localized fixes (single-file typo/copy edit, isolated constant tweak, one-line UI styling adjustment)
  - Exploratory scratch work during initial prototyping (keep the Builder moving fast first; review once the design stabilizes)

---

## 2. Two-Stage Builder -> Reviewer Workflow

1. **Builder pass (fast):** Implement the feature/fix cleanly, run fast targeted unit tests + formatting (`spotlessCheck` / `pnpm run lint`) during iterative edit loops, and leave a clean `git diff`.
2. **Reviewer pass (fresh context):** Invoke a fresh `pro` subagent (or 4 parallel `pro` scouts on large diffs, see Section 3) with ONLY the `git diff`, `CHECKLIST.md`, and relevant benchmark/verification commands or reports. The Reviewer reads changed code, audits applicable checklist lenses, and drills the **Top-1 -> Top-2 -> Top-3** runtime and continuous tracking outliers.
3. **Act on findings & final build gate:** Fix every `FIX NEEDED` item, verify `ACCEPTED` trade-offs have measured numbers, and run the combined final Gradle verification + packaging command once fixes settle (Section 4).
4. **Mandatory final hunk re-review (`< 4 min`):** Right after applying the last fix and before final sign-off, commit, or merge, invoke a fresh `Model: "pro"` Reviewer scoped strictly to the surgical post-review diff (`git diff [PRE_FIX_REF]..HEAD` plus any new/edited regression tests). A focused hunk re-review finishes in `< 4 min` and catches subtle test flaws (e.g., tautological assertions or window/sign edge mistakes) that full test suites silently pass.

---

## 3. Large-Diff Sharding & Windows Tool Hints

- **Split L1 & L2 scouts on `> 10k` line diffs:** Bundling Lens 1 (`Coordinate Frames & Geometry`) and Lens 2 (`Signal Processing & Control`) across large IK math diffs (`> 10,000` changed lines) causes single scouts to compact context and stall. Shard large reviews into **4 parallel `Model: "pro"` scouts**:
  1. `L1 Geometry & Coordinate Frames`
  2. `L2 Signal Processing & Control`
  3. `L3/L4 Real-Time 200 Hz Runtime, Memory & Lifecycle`
  4. `L5 Verification, GUI, API 26 & Build`
- **Dynamic Full-Speed SIL Execution (No Hardcoded Small Worker Caps):**
  - All SIL tools (`run_ref_spike_gate.py`, `run_etalon_check.py`, `run_cmu_sil_check.py`) auto-scale dynamically to available CPU/RAM instead of using hardcoded `8-10` caps: safe default keeps `>= 2` physical cores (`4` SMT threads on Windows, `>= 2` cores on Spark) and `>= 6 GB` RAM/VRAM free; pass `--max-speed` to use full power (`os.cpu_count()` on Windows, `19/20` cores on Spark, always leaving `speech-to-text` port `8002` untouched).
- **Explicit Windows tool hints (never assume `rg` or bare `python`):**
  - Python interpreter on Windows workstation: `C:\Users\manok\anaconda3\python.exe`
  - Project JDK 17 on Windows workstation: `JAVA_HOME=E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2` (always set explicitly; never scan disks for `javac.exe`).
  - Ripgrep (`rg`) is **not installed** on this Windows host; use `git grep`, PowerShell `Select-String`, `findstr`, or Python scripts instead of `rg`.
  - Always pass the exact `[PARENT_CONVERSATION_ID]` in the subagent prompt so `send_message` never falls back or fails on a typo.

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

## 5. Sub-Manager vs. Worker Dispatch & Fast-Feedback Discipline

- **Manager -> Sub-Manager vs. Worker split (check `CODE_MAP.md` file sizes first; do NOT read large files in parent chat to plan):**
  - **Worker (`Model: "pro"`):** Use only for a single short, clearly bounded job (e.g., 1 file with exact scope, or 1 build/test/Spark command).
  - **Sub-Manager (`Model: "pro"`):** Use for any multi-file, multi-step, or large-file task. Assign the **Sub-Manager** role explicitly: learn only the minimal orientation needed, then organize and spawn as many parallel Workers (or child Sub-Managers) as needed rather than doing large reads/edits solo.
- Use `CODE_MAP.md` or `Select-String` first to jump directly to the relevant functions instead of scanning 3,000-line files end-to-end repeatedly. Always trace callers and downstream consumers of any constant, offset, or interface you touch (e.g., checking where a SlimeVR constant is actually referenced in `HumanSkeleton`) so edits are grounded in real behavior, not assumptions.
- Run the fast 1-10 s syntax/compile gate FIRST before any multi-minute suite or Spark sweep: `python -m py_compile <script>` (Python), `./gradlew :server:core:compileKotlin :server:core:compileTestKotlin` (Kotlin), `npx tsc --noEmit` (TypeScript/GUI), then 1 targeted test, and only then full verification.
- Keep worker prompts clearly scoped to concrete goals and files; use parallel subagents when work genuinely splits across independent domains, and avoid unnecessary recursive fan-out on trivial localized fixes.

### 3-Role `define_subagent` Contract (For Focused Tasks)

- `scout-mapper` (read-only): locates symbols, callers/consumers, and line ranges via `CODE_MAP.md`, `git grep`, or `Select-String`; returns concise `file:start-end` targets and verified usage facts without editing.
- `surgical-editor` (edit + fast gate): reads the target functions and any callers/consumers needed to verify assumptions, applies clean edits, runs the 1-10 s syntax/compile gate first, and returns a concise summary.
- `zero-read-runner` (run-only): executes the exact supplied command/test/build without unnecessary source reads; on failure, inspects only the failing lines/logs; returns pass/fail, exit code, and key metrics concisely.
- Use `self` subagents freely for open-ended reasoning, physics research, multi-part orchestration, or `Model: "pro"` Engineering Reviews (Section 6).

### Clear Stop-on-Pass Gate

- Declare a clear pass criterion upfront (e.g., compile gate + targeted test pass). Once it passes, stop and report back rather than running unrequested exploratory probes (such as testing arbitrary lower `-Xmx` limits after `-Xmx128M` already passed).
- Diagnose further only when a check fails or an assumption is unverified: inspect the relevant code/consumers, apply a targeted fix, and re-run the gate.

### Context Hygiene & Stall Recovery

- Keep subagent replies concise (summary metrics + key findings, redirecting verbose stdout to a log file rather than pasting raw multi-thousand-line dumps into parent context).
- If a worker gets stuck in a repeat-read loop or stalls after compaction, stop it, narrow the exact file/symbol scope, and continue with a fresh worker instead of letting it loop.

---

## 6. Fresh `pro` Reviewer Subagent Invocation Template

Copy and customize the bracketed fields (and scope to a single lens when sharding a `> 10k` diff) when invoking a `Model: "pro"` Reviewer subagent:

```text
You are an independent Engineering Reviewer (`Model: "pro"`). Do NOT modify source files.
Parent caller conversationId for `send_message`: `[PARENT_CONVERSATION_ID]`.
Review [SCOPE / LENS ASSIGNMENT] for [BRANCH / COMMIT RANGE / PR DESCRIPTION] against:
- `E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\engineering_review\CHECKLIST.md`

Windows tool notes:
- Use `C:\Users\manok\anaconda3\python.exe` (do NOT assume bare `python`).
- `rg` is NOT installed on Windows; use `git grep`, PowerShell `Select-String`, `findstr`, or Python.

Inputs to inspect:
1. Run `git -C "[REPO_PATH]" diff [BASE_REF]..[HEAD_REF]` (and inspect surrounding context of every modified function/module).
2. Review any attached test, benchmark (`BenchE1` / `IkHotPathBench` / `PerformanceAndLeakSoakTest`), or continuous-trace (`run_ref_spike_gate` / `run_etalon_check` / `run_cmu_sil_check`) outputs.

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
