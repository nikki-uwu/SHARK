# SHARK Agent Brief (Shared Team Guide)

Read this card first when starting a delegated task. It is a practical working guide - adapt when a task genuinely needs something else, and escalate when in doubt.

## 1. The 30-Second System Map
- **Recordings (`sessions_highrate/`):** 27 curated real VR captures (`~160-200 Hz` `.slimebin` + `.meta.json` + `_resets.jsonl`, ~9.8 hr / 5.56M frames).
- **Offline Reference (`tools/offline_pose_reconstructor.py` -> `.ref.npz`):** Heavier non-causal forward-backward solver used as our ground-truth yardstick.
- **Live Server (`../SlimeVR-Server/` -> `slimevr.jar`):** One single real-time Kotlin/Java codebase that runs live in VR, builds the portables, and replays headlessly via `tools/EtalonReplayRunner.java` (bit-exact same code; batch calibrations run identically via `--calib-eval`).
- **Fast Orientation:** Jump to files and line ranges via `CODE_MAP.md` or `Select-String` / `git grep --untracked` before opening large files.
- **Keep Untouched Unless Asked:** `Bone.kt`, `server/core/build.gradle.kts`, stock SlimeVR install, real `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml`, and DGX Spark `speech-to-text` (port `8002`).

## 2. Which Gear You Are (Roles & Escalation)
- **Main Manager:** Holds overall architecture, talks to Nikki, delegates tasks, and approves trade-offs or scope changes.
- **Sub-Manager:** Breaks multi-file or multi-step work into focused worker jobs, tracks progress with a 10-15 min check-in, and escalates cross-module ripple or trade-offs to the Main Manager.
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

## 4. Practical Execution Habits
- **Avoid overlapping builds:** Do not run two Gradle builds simultaneously in the same `server/core/build/` folder. Prefer sequential work for coupled code, or give truly independent parallel tasks their own worktree (`workspace: "share"`). Avoid debugging test failures without direct access to run a fast targeted check.
- **Runners stay run-only:** A dedicated build/test runner reports exact failure logs and metrics rather than silently editing production code.
- **Stop on pass & return cleanly:** Declare pass criteria upfront and stop once met. If your context compacts mid-task before finishing, stop and return your verified state (files read/touched, checks run, exact blocker/next step) to your manager.
- **Manager handoff rule:** Whenever delegating with this brief, pair it with 3 concrete lines: (1) exact role, (2) exact file/recording scope and done condition, and (3) check-in / watchdog window.
- **Windows / Spark conventions:** Use `git grep --untracked` or `Select-String` (`rg` is not installed); pipe inline Python via `@'...'@ | C:\Users\manok\anaconda3\python.exe -`; set `JAVA_HOME=E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2`; keep code/docs pure ASCII with plain hyphens `-`; place scratch files in `to_delete/`.
