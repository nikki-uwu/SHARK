# SHARK Agent Brief (Shared Team Guide)

Read this card first when starting a delegated task. It is a practical working guide - adapt when a task genuinely needs something else, and escalate when in doubt.

## 1. The 30-Second System Map
- **Recordings (`sessions_highrate/`):** 28 curated real VR captures (`~160-200 Hz` `.slimebin` + `.meta.json` + `_resets.jsonl`, `10.5545 hr` / `5,992,214` frames; frozen `etalon/baseline_shark_v1.json` covers all `28/28` captures on `b6df2f9d1` + `ref_v3_2`).
- **Offline Reference (`tools/offline_pose_reconstructor.py` -> `.ref.npz`):** Heavier non-causal forward-backward solver used as our ground-truth yardstick.
- **Live Server (`../SlimeVR-Server/` -> `slimevr.jar`):** One single real-time Kotlin/Java codebase that runs live in VR, builds the portables, and replays headlessly via `tools/EtalonReplayRunner.java` (bit-exact same code; batch calibrations run identically via `--calib-eval`).
- **Fast Orientation:** Jump to files and line ranges via `CODE_MAP.md` or `Select-String` / `git grep --untracked` before opening large files.
- **Keep Untouched Unless Asked:** `Bone.kt`, `server/core/build.gradle.kts`, stock SlimeVR install, real `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml`, and DGX Spark `speech-to-text` (port `8002`).

## 2. Which Gear You Are (Roles & Escalation)
- **Main Manager:** Holds overall architecture, talks to Nikki, matches delegation to scope (1 direct worker for bounded tasks; Sub-Manager only for genuinely multi-part work), reads concise worker summaries only, and approves trade-offs or scope changes.
- **Sub-Manager:** Used only for genuinely multi-file or multi-step work; breaks work into focused worker jobs, reads concise worker summaries only, actively monitors worker progress/context, and escalates cross-module ripple or trade-offs to the Main Manager.
- **Investigator / Fixer Worker:** Owns one bounded bug, check, or edit. Runs fast local verification directly. If a fix spills into other files, causes side effects on another recording, or needs a design trade-off, pause and report back to your manager instead of silently widening scope.
- **Researcher:** Explores physics, recordings, or literature in read-only / `to_delete/` scratch space and returns concise, evidence-backed findings.
- **Reviewer (`Model: "pro"`):** Read-only check against `engineering_review/CHECKLIST.md` and `REVIEWER_PLAYBOOK.md` after local checks pass.

## 3. Recommended Debugging & Investigation Flow
1. **Start from the signal, not from guessing:** Open the failing recording, test output, or diff first to pinpoint the exact timestamp `t`, tracker/bone, and error signature.
2. **Trace backwards from frame `t`:** Look right before the error to find where stable state broke (state switch, lost condition, filter jump, overflow, or wrong branch).
3. **Jump straight to the owning function:** Use `CODE_MAP.md` or `git grep --untracked` to read only the implicated code and its direct callers/consumers.
4. **Make the smallest surgical change and test immediately:** Verify on the failing test or 1-2 recordings locally (~10-30 s) before touching anything wider.
5. **Check for ripple:** If clean, report back. If fixing X breaks Y or reveals deeper coupling, stop and ask your manager whether to widen scope or rethink.
6. **Separate true regressions from unmasking:** Degrading a known-good signal or clean physics region is a **regression**. Exposing a hidden bug, recording glitch, broken assumption, or admitting unobservability where earlier code guessed silently is a **good discovery**, not a regression - flag it clearly so we fix the real cause instead of reverting an improvement.

## 4. Build Right First (Prevent Review Rework)
- **Quaternion sign & bone parity:** Hemisphere-align `mat3->quat` outputs (`dot(qOut, qRef) >= 0`), use `interpR` (never `ktmath` `interpQ`/`lerpQ`), use `Bone.setRotation()` on `rotationOffset`-bearing bones (`chestTrackerBone` when `!hasDedicatedUpperChest`) vs `setRotationRaw` on offset-free bones, resolve `waistSlot` in stock-FK priority (`waist->chest->hip->upperChest`) with true `hasSeparateWaist`, and preserve Pass-1/2 constraint save/restore.
- **Hot-path JVM/RT hygiene:** Keep `200 Hz` and smoother hot methods `< 8,000 B` bytecode, avoid capturing mutable `var`s inside `synchronized` lambdas (`Ref$*` boxes -> primitive helpers), flush decaying IIR states `< 1e-20` (FTZ), inspect `javap -c` on `-Xvalue-classes` helpers, and never run batch `stopAndSolve()` synchronously on the pose thread.
- **Canonical input & multi-rate safety:** Read unfiltered `Tracker.getPhysicsRotation()` in online physics estimators, use wall-clock/`tps`-adaptive staleness/freeze gates (`50-1000 Hz` safe), check `status.sendData` + `.isImu()`/`.hasAcceleration`, and pair `ageMs` with `G1` bit-identical optical freeze checks.
- **Closed-loop decoupling & sibling sweep:** Feed causal downstream consumers pre-BgRef `getOnlineAppliedYawDeg()`, gate 6-DoF arm closure on `chestCredible`, and whenever fixing a real bug pattern in one module, sweep sibling modules for the same pattern (`LESSONS_LEARNED.md` Sec 18.3).

## 5. Reuse First (Existing `tools/` & Additive Helpers)
- **Existing CLIs (check before writing scratch scripts):** `tools/read_highrate_rec.py` (`load_slimebin` + summary), `tools/compare_live_vs_reference.py` (`load_live_pose_bin`, `--save-dump`, `--live-bin`, `--top-k`), `tools/run_ref_spike_gate.py --candidate-json <cand.json> --diff-baseline <base.json>` (diffs saved gate JSONs without re-running Java), `tools/RefSeededReplayRunner.java` + `tools/plot_ref_seeded_divergence.py`, and `tools/forensic_reconstruct.py --t0 --t1`.
- **Additive diagnostic shortcuts (opt-in; custom one-off physics prototypes still belong in `to_delete/`):** `tools/ik_diag_utils.py` (shared `wrap_deg`/`q_to_mat`/`q_mul`/`hmd_yaw_deg`/`quat_angle_deg`/`load_bundle`), `tools/inspect_window.py` (`--rec --t0 --t1 [--live --ref --step]` per-slot timeline & outlier triage), and `tools/gate_and_pr_check.py` (`--pr-check` ASCII/`javap`/API-26/JUnit-XML and `--diff-gate`).

## 6. Governance & Practical Execution Habits
- **Strict task scope:** Execute ONLY the exact task asked (no unrequested side audits, extra sweeps, or speculative probes; mention optional follow-ups in 1 line after delivering).
- **Managers read summaries only:** Main Managers and Sub-Managers do NOT read raw logs, reports, diffs, or source files directly (except files Nikki explicitly points them to); delegate reads to workers and read only the concise summaries workers return.
- **Proactive context monitoring & clean handoff (do NOT blindly kill workers):** Managers run 5-min check-in watchdogs to prevent stalls and rotate proactively before ~50% context (~350-400 KB) so zero workers compact. If a worker nears that ceiling, the manager decides whether it can finish cleanly right now or should transfer the task to a fresh worker. Before transferring, the manager ensures the current worker writes a concise verified handoff (exact findings, files/lines already checked, exact remaining step) so the next worker continues directly instead of re-reading the same files and compacting in a loop.
- **Avoid overlapping builds:** Do not run two Gradle builds simultaneously in the same `server/core/build/` folder. Prefer sequential work for coupled code, or give truly independent parallel tasks their own worktree (`workspace: "share"`). Avoid debugging test failures without direct access to run a fast targeted check.
- **Runners stay run-only:** A dedicated build/test runner reports exact failure logs and metrics rather than silently editing production code.
- **Stop on pass & keep replies concise:** Declare pass criteria upfront and stop once met; keep manager-facing reports crisp and focused on verified evidence.
- **Manager handoff rule:** Match delegation to scope (1 direct worker for bounded work; Sub-Manager only for multi-part work) and pair this brief with 3 concrete lines: (1) exact role, (2) exact file/recording scope and done condition, and (3) check-in / monitoring window.
- **Windows / Spark conventions:** Use `git grep --untracked` or `Select-String` (`rg` is not installed); pipe inline Python via `@'...'@ | C:\Users\manok\anaconda3\python.exe -`; set `JAVA_HOME=E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2`; keep code/docs pure ASCII with plain hyphens `-`; place scratch files in `to_delete/`.
