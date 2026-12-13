# Signal Debug Protocol

1. **Check history, corpus & reuse first:**
   - Query the Knowledge Base (`KB`) for prior attempts, dead ends, and constraints on this symptom. If no `KB` is active, search project docs, research reports, and `progress.md` for similar prior issues - plan in advance to delegate this to 1-2 read-only workers instead of reading large files directly, since those logs/reports contain a lot of text.
   - Check whether the same behavior already exists in other recordings (and why tests missed it), and whether another module already solves or guards this exact problem.

2. **Cut variables in strict physical order (before blaming live tracking):**
   - **Raw data & artifacts:** Check raw signals, metadata, dropouts, physical touches, and intentional bad resets first. Verify what is a real artifact vs normal motion, and save/clean any narration into timeline labels.
   - **Proportions:** Confirm canonical per-user proportions are already saved and consistent. Verified (`2026-12-10`) profiles for `nikki`, `user1`, and `user2` live in `etalon/user_proportions.json` (trust as verified unless the user says otherwise; LF-byte-hashed by `ref_v4_3`, so do NOT edit casually), backed by the labeled segment ledger in `etalon/user_proportions_segments.json` and full report in `results/research/CANONICAL_USER_PROPORTIONS_REPORT_20261210.md`; for a new real user, follow Section 3 of that report (`tools/check_user_proportions.py`) to verify consistency and store their canonical profile.
   - **Reference & mounting continuity:** Inspect the offline reference first (mounting rotation, local strap offset, full-3D continuity across software resets) so a reference artifact is never blamed on live tracking.

3. **Run the isolating experiments (in an isolated worktree/copy first, unless told otherwise):**
   - **Equalize from `t = 0`:** Start live and reference together to inspect clean divergence and convergence.
   - **Ignore all software resets:** Separate true drift/convergence from reset-edge bugs, and inspect each reset transition (`R1, R2...`) individually.
   - **Compare against raw IMU / Stock:** Confirm whether live tracking is genuinely beating raw IMU drift or adding worse motion/swings than holding.

4. **Classify before touching code:**
   - Label the root cause honestly as **Noise**, **Bad Data / Artifact**, **Unobservable Physical Limit** (must hold cleanly), **Bad Test / Masked Metric**, or **Real Physics Bug**. Only a real physics bug justifies editing production math.
   - **Architectural Root-Cause Placement (Layer-Boundary Triage):** Before designing any fix, decide which architectural block owns the mechanism instead of patching the symptom where it appeared:
     - *Broken invariance inside a math/filter block* -> fix the underlying equation or coordinate representation directly so the failure disappears everywhere.
     - *Genuine physical boundary / observability limit* -> add an explicit physical gate in the decision/gating layer (for example, holding a bed-pressed tracker while letting free trackers recover).
     - *Sensor/transport interface contract* -> enforce freshness, units, or validity cleanly at the input boundary without bloating upstream server internals unless physically required.
     - *New capability / separate task* -> record it as a separate design item rather than folding ad-hoc branches into an unrelated bug fix.

5. **Fix physics, never patch - and verify continuously:**
   - Prototype in an isolated copy using continuous physics/control logic (no threshold hacks, timers, one-clip tuning, or unnecessary code bloat). Prefer simplifying or replacing cliffs over stacking flags, and sweep sibling modules for the same bug class.
   - Verify across the **entire corpus** on continuous `Online - Ref` curves (Normal + Equalized) against the `+-1 deg` bar - separate true regressions from unmasking, dissect any worsening honestly, and add a regression check if the old gate missed the bug.
   - If a real physical wall or trade-off appears, stop and report it plainly instead of hacking around it.

6. **Write report, notify KB & report up cleanly:**
   - Save the full detailed findings (evidence, metrics, rejected dead ends) as a report file in the requested location (or `to_delete/` if not specified).
   - If a Knowledge Base (`KB`) is active, ping it with the report path and a brief summary so `KB` knows it exists and can decide whether to alert sibling tracks.
   - Send a **concise summary + report path** to the Manager (never dumping raw logs into the Manager). The Manager then presents the verdict to `nikki` in plain physics and logic (minimal numbers): physical cause, real bug vs reference vs physical limit, and any trade-offs.
