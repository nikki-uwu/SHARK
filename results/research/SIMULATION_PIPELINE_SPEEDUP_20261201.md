# SHARK Simulation & Checkup Pipeline Speedup Report (`2026-12-01`)

- **Date:** `2026-12-01`
- **Target Baseline:** `SlimeVR-Server origin/alpha/v1 @ 3708b56ab` (`dist/slimevr.jar` SHA-256 `BB6CBB0489D08A01C5FF660B21475BAE0693F1A4172BBE5DC862E1D32B208070`), `SHARK origin/main @ 38124ca` -> promoted tooling wave, Offline Reference v3 (`ref_v3`, `ref_algo_hash = 5242be8aeee4`)
- **Frozen Baseline Verified Against:** `etalon/baseline_shark_v1.json` (SHA-256 `4E6073468FA64C188B3B52EE6DE50D2D0941975DB8657A586D9E13A759F59C0A`)
- **Corpus:** `28` curated `.slimebin` captures (`5,992,214` frames, `10.5545 hr`, `4.331 GiB` `.slimebin`, `31.777 GiB` `.ref.npz` `ZIP_STORED`, `7.188 GiB` `SLIMELV2` temp dumps)
- **Promotion Scope:** Pure `SHARK/tools/` ONLY (`5` files: `EtalonReplayRunner.java`, `compare_live_vs_reference.py`, `run_ref_spike_gate.py`, `run_etalon_check.py`, `sync_to_spark.py`). **Zero `SlimeVR-Server/` source edits, zero `offline_pose_reconstructor.py` edits, and zero changes to `dist/slimevr.jar` or `etalon/baseline_shark_v1.json`.**

---

## Executive Summary

- **What was ALREADY optimized (do NOT re-invent):** LPT (largest-first) scheduling, `OMP_NUM_THREADS=1` BLAS pinning, single cached `javac` compilation, uncompressed `ZIP_STORED` `.ref.npz` (`compress_type=0`, zero zlib decompression overhead), `1 MiB` buffered Java I/O with `4096`-frame `ByteBuffer` chunks, zero SciPy `Rotation` / zero `.slimebin` re-reads in Python, and `0.000 ms` `CooperativePacer` sleep overhead (`0` yields/parks in replay; pacer hypothesis cleanly falsified).
- **Where the `6.5 - 10 min` actually went:** The `28/28` gate (`393.68 s = 6.56 min` on DGX Spark `18w`; `~403 - 590 s = 6.7 - 9.8 min` on Windows `9950X3D` depending on `44 - 52 GB` free RAM) was **`99.9%` straggler-bound by one clip: `rec_2026-11-23_230708.slimebin` (`1,099,623` frames = `18.35%` of the corpus; `246.3 s Java + 144.1 s Python = 390.4 s` on Spark `r3c`)**. Adding more clip workers beyond `8 - 12` saved `0.0 s`. Inside a clip, **82 - 90% of Java time** was 4 pure-CPU blocks (`AutoHeadingOriKotlinNet` `26 - 33%`, `BackgroundReferenceEstimator` `25 - 27%`, `LiveSwapMonitor` `19 - 29%`, `HumanSkeleton` FK `10 - 17%`), while **84 - 90% of Python time** was pure waste (`_classify_interval_cause` `O(W * N)` recomputation, dead `project_so3` SVDs + `zp_filtfilt_exact` never read by the gate, a pure-Python `89`-channel CUSUM loop, and duplicate invariant recomputation).
- **Promoted Pure-Script Speedups (`SHARK/tools/` ONLY, ZERO `SlimeVR-Server` Edits):**
  - **Python (`P1 - P4 mmap`):** **`7.05x - 9.95x` faster** (`8.77x` 3-clip prototype: `148.29 s -> 16.90 s`; **`8.33x - 9.92x`** live on Spark `28/28`: `823.7 s -> 83.0 - 98.9 s`), **`-51% to -53%` Peak Commit RAM** (`12.67 GB -> 6.07 GB` on `023041`), **`0.000000`** diff across all **`1,034 / 1,034` KPIs** and `0` mismatches across **`20,773` record leaves**.
  - **Java Harness (`J3 + J2a SwapObserver + J2b BgRefProducer + ParallelGC`):** **`1.51x - 1.90x` faster** per clip on Windows (`023041`: `112.23 s -> 59.20 s`, quiet `93.3 s -> 49.2 s`; `065729`: `1.85x - 1.90x`) and **`2.44x` faster** on Spark `230708` (`246.3 s -> 101.11 s` with X925 cluster isolation), **`14 / 14` prototype runs `EXACT_SHA256_MATCH`** on `SLIMELV2` (including `49,083` swap-alert frames on `065729`) + **`14 / 14` `.status.json` exact** + `105837` Etalon JSON exact.
  - **Orchestration, Sync & Hygiene (`O1a` Spark GB10 Partitioned LPT Big/Little + `O1b` Windows `ram_cap` unlock & header-only Phase 1 + `O2` temp I/O off `C:` / `/dev/shm` + `O3` persistent single-SSH `sync_to_spark.py` + `O4` `run_etalon_check.py` wiring + JVM JIT/GC thread cap):** Unlocks full multi-core scaling while reserving `>= 2` cores (`[0, 10]`) on Spark for OS + `speech-to-text` (`:8002`) and `>= 10.0 GB` RAM on Windows.
- **Verified Live Promotion Results (Section 6):**
  - **Live DGX Spark `28/28` (`10.5545 hr`, `5,992,214` frames):** **`393.68 s` (`6.56 min`) -> `186.27 s` (`3.10 min`, `2.11x` faster, `-207.4 s`)** with **`384 / 384 UNCHANGED` (`0.0` max abs delta, `has_regression = False`)** vs frozen `etalon/baseline_shark_v1.json`, `0` NaNs, `maxRefStretch = 0.000000 mm`, `maxLiveStretch = 0.000528 mm`, `0` `/dev/shm` leftovers, `:8002` healthy. Monster straggler `230708` dropped **`390.4 s -> 114.15 s` (`3.42x`)** and warm Phase 1 dropped **`2.73 s -> 0.01 s`**.
  - **Live Windows `9950X3D` Local Gates:** 3-clip `run_ref_spike_gate.py` **`63.80 s`** (`023041`: `172.0 -> 60.6 s` [`2.84x`], `065729`: `91.4 -> 30.6 s` [`2.99x`], `105837`: `26.7 -> 13.2 s` in 3-clip / `11.8 s` standalone, `1,034/1,034` KPIs `0.000000` diff); `run_etalon_check.py --quick` **`84.71 s -> 47.81 s` (`1.77x`)** with row-for-row parity; `--calib-eval` `-Xmx128M` **PASS**.
  - **Live `sync_to_spark.py` (`$SPARK_HOST`):** `--status` **`0.939 s`** (zero `import torch`); `--code-only` **`0.630 s`** (12 files / `3.72 MB` raw -> `0.77 MB` gz) and **`0.448 s`** warm no-op (`0.03 s` internal, `0 B` transferred).
  - **Optional Bonus Future Tier (`+ SlimeVR-Server S1..S4` exact-parity PR + X925->A725 work-stealing):** Can push Spark `28/28` below **`1.64 - 1.83 min` (`98 - 110 s`, `3.6x - 4.0x`)** and Windows `28/28` to **`~1.60 min` (`~96 s`, `4.2x`)** while also cutting live VR background CPU and GC churn.

---

## Section 1: Exact Wall-Clock Waterfall of the Classic Checkup Flow

### 1.1 Exact Script Inventory (`SHARK/tools/`)

Direct filesystem audit confirmed that `eval_etalon.py` does not exist in `tools/`. The active classic checkup and support pipeline comprises 6 core scripts (out of 22 files in `tools/`):

| Script | Baseline Lines | Promoted Lines | Role in Classic Checkup Pipeline |
|---|---:|---:|---|
| `tools/run_ref_spike_gate.py` | 2,934 | 3,871 | **Primary `28/28` (`10.5545 hr`) 11-KPI SIL gate & frozen-baseline diff** (`--all`, `--quick`, `--recordings`, `--cache-only`, `--diff-baseline`, `--max-speed`) |
| `tools/compare_live_vs_reference.py` | 2,150 | 2,571 | Single-clip live-vs-reference comparator (invokes `EtalonReplayRunner --dump-live-pose`, parses `SLIMELV2`, computes Radar-SNR + Pillars A/B/C/D KPIs) |
| `tools/EtalonReplayRunner.java` | 4,745 | 5,598 | Headless Java 17 replay harness against `dist/slimevr.jar` (`--dump-live-pose` `SLIMELV2`, `--events/--out` Etalon checks, `--calib-eval --heap-ballast-check`) |
| `tools/run_etalon_check.py` | 1,126 | 1,621 | Curated event-based Etalon suite runner (`--quick` 8 runs, `--full --layout both` 56 runs; Java-only via `ThreadPoolExecutor` + shared Spark O1a topology helpers) |
| `tools/sync_to_spark.py` | 422 | 1,206 | Windows -> DGX Spark persistent single-SSH + streaming `tar` mirror (`--code-only`, `--full`, `--verify-hashes`, `--status`, `--stop-ai`) |
| `tools/offline_pose_reconstructor.py` | 5,198 | 5,198 | Offline 18-bone Reference v3 (`ref_v3`) builder & `.ref.npz` cache loader (untouched in Waves 1-2; shares math with `forensic_reconstruct.py`, 1,949 L) |

*(Also verified already fast: `tools/run_cmu_sil_check.py --full` completes all `27` 120 Hz CMU clips in `3.61 s` on Windows / `2 - 4 s` on Spark.)*

### 1.2 Real Historical Production Timings (Spark `28/28` & Windows `15`-Clip / `3`-Clip)

Parsed directly from persisted gate JSON reports on `3708b56ab` + `ref_v3` and pre-BgRef milestones:

| Run / Host (Workers) | Clips | `cache_wall` | `scan_wall` | `total_wall` | Sum Java (s) | Sum Py (s) | Java % | Long-Pole Clip (`230708` unless noted) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Spark pre-BgRef `shot4` (`10w`) | 28 | `10.68 s` | `322.97 s` | `334.66 s` | `1,045.3` | `778.2` | `57.3%` | `230708`: `147.8 J + 174.7 P = 322.5 s` |
| Spark pre-BgRef `mount_offset` (`16w`) | 28 | `4.85 s` | `363.12 s` | `368.93 s` | `1,586.1` | `877.3` | `64.4%` | `230708`: `173.8 J + 188.8 P = 362.6 s` |
| **Spark `3708b56ab` `spark_28_r3c` (`18w`)** | **28** | **`2.73 s`** | **`390.91 s`** | **`393.68 s`** | **`2,277.8`** | **`823.7`** | **`73.4%`** | **`230708`: `246.3 J + 144.1 P = 390.4 s`** |
| Win `9950X3D` `pinpoint_15_r3` (`6w`, cold ref) | 15 | `774.05 s` | `399.45 s` | `1,174.80 s` | `790.1` | `785.5` | `50.1%` | `230708`: `183.1 J + 214.7 P = 397.8 s` |
| **Win `9950X3D` `pinpoint_15_r3b` (`6w`, warm)** | **15** | **`4.84 s`** | **`512.10 s`** | **`518.17 s`** | **`1,077.4`** | **`1,015.5`** | **`51.5%`** | **`230708`: `254.2 J + 256.2 P = 510.4 s`** |
| Win `9950X3D` `bgref_3clip_r1/r2` (`3w`) | 3 | `2.28 s` | `152.3 - 165.4 s` | `155.8 - 168.8 s` | `147.2 - 152.5` | `112.6 - 123.1` | `55 - 57%` | `023041`: `88.1 - 91.3 J + 63.0 - 72.9 P` |

**Key Structural Takeaways from Real Logs:**
1. **Single-clip Amdahl wall:** On Spark `r3c`, `230708` (`390.4 s`) was **`99.9%` of `scan_wall` (`390.91 s`)**. Top-4 clips (`230708`, `032604`, `072652`, `031027`) represent `50.06%` of all `5,992,214` frames; Top-7 represent `69.39%`.
2. **BgRef Phase 1 cost:** Adding synchronous `BackgroundReferenceEstimator.solveWindowSyncForReplay` (every `30.0 s`, `~1,266` solves across 28 clips, `227` solves on `230708`) added **`+691.7 CPU-s` (`+43.6%`)** to 28-clip Spark Java CPU-sum (`1,586.1 -> 2,277.8 s`, `+72.5 s` on `230708`).
3. **Spark GB10 `18w` unpinned contention proof:** Comparing the 15 clips present in both `pinpoint_15_r3` (Win quiet `6w`) and `spark_28_r3c` (Spark unpinned `18w`): while standalone X925 Java is `1.10x` Windows (`SPARK_OFFLOAD_REPORT.md`), unpinned `18w` degraded `230708` Java to `1.35x` Windows (`246.3 s` vs `~201.4 s` clean X925 = **`+45 s` tax**) and degraded Ranks `8 - 18` to **`2.18x - 3.22x` Windows** (bouncing onto Cortex-A725 @ `0.51x` speed + 18-JVM JIT/GC contention). Conversely, `230708` Python (`144.1 s` Spark vs `214.7 s` Win = `0.67x`) ran **`1.49x` FASTER** on Spark X925 because 25 other clips had already finished by `t = 246 s`.

### 1.3 Measured Windows Single-Clip Waterfall (`105837`, `065729`, `023041`)

Measured on quiet Windows `9950X3D` (`OMP_NUM_THREADS=1`, frozen `dist/slimevr.jar` `BB6CBB04...`):

| Stage / Sub-Phase | `105837` (76,799f / 7.9m) | `065729` (358,373f / 37.1m) | `023041` (430,327f / 44.7m) | Notes |
|---|---:|---:|---:|---|
| **Phase 1 (`_cache_worker`)** | | | | |
| Python worker spawn + imports | `0.555 s` (2.1%) | `0.555 s` (0.6%) | `0.555 s` (0.3%) | Paid `56x` (`31.1 CPU-s`) under `max_tasks_per_child=1` |
| `.ref.npz` open + 63-array read + NaN + GC | `0.255 s` (1.0%) | `1.215 s` (1.3%) | `1.733 s` (1.0%) | Loaded all 63 arrays (`31.78 GiB` corpus-wide) |
| **Phase 1 Subtotal** | **`0.810 s` (3.0%)** | **`1.770 s` (1.9%)** | **`2.288 s` (1.3%)** | |
| **Phase 2 (`_spike_worker`)** | | | | |
| Python worker spawn + imports | `0.555 s` (2.1%) | `0.555 s` (0.6%) | `0.555 s` (0.3%) | `javac` cached check = `0.005 s` (`1.098 s` cold once) |
| `.ref.npz` 2nd full reload (before Java!) | `0.144 s` (0.5%) | `0.659 s` (0.7%) | `0.764 s` (0.4%) | Held `37.65%` unused arrays idle in RAM during Java |
| **Java Replay (`EtalonReplayRunner --dump-live-pose`)** | **`16.718 s` (62.7%)** | **`48.770 s` (53.3%)** | **`93.320 s` (54.3%)** | `SLIMELV2` write delta vs no-dump: `+0.69..+1.76 s` |
| `load_live_pose_bin` (`read_bytes` + f64 + status) | `0.058 s` (0.2%) | `0.268 s` (0.3%) | `0.321 s` (0.2%) | `read_bytes()` doubled live buffer RAM |
| `compare_live_and_reference` | `6.794 s` (25.5%) | `32.752 s` (35.8%) | `41.980 s` (24.4%) | Dead `zp_filtfilt`+SVD `21.6 s` + CUSUM `8.2 s` on `023041` |
| `scan_whole_frame_invariants` | `0.952 s` (3.6%) | `4.396 s` (4.8%) | `5.729 s` (3.3%) | Recomputed `q_to_mat`, `geodesic_deg`, `einsum` |
| `_classify_interval_cause` loop | `0.623 s` (2.3%) [46w] | `2.257 s` (2.5%) [39w] | **`27.017 s` (15.7%)** [442w] | Re-ran full-clip `q_to_mat(native_rot)` per window! |
| `extract_recording_kpis` + events | `0.002 s` (0.0%) | `0.002 s` (0.0%) | `0.002 s` (0.0%) | |
| **Phase 2 Subtotal** | **`25.846 s` (97.0%)** | **`89.659 s` (98.1%)** | **`169.688 s` (98.7%)** | |
| **Total Classic Wall (Phase 1 + Phase 2)** | **`26.656 s` (100%)** | **`91.429 s` (100%)** | **`171.976 s` (100%)** | **`336.5 / 250.2 / 394.3 ms / 1k frames`** |

### 1.4 Java Deep Dive: Sub-Phases, CPU-vs-Wall, JFR Top Methods & Falsified Pacer Hypothesis

Measured via instrumented timing harness (`SLIMELV2` byte-identical), `ThreadMXBean` CPU probe, and JDK 17 JFR (`4,503` samples on `023041`):

| Java Sub-Phase | `105837` (ms / %) | `065729` (ms / %) | `023041` (ms / %) | CPU/Wall & Causality |
|---|---:|---:|---:|---|
| `ah.runInferenceCycleOnce` (`3.5 s` cadence) | `4,310.9` (26.0%) [133x] | `4,937.2` (10.8%) [634x] | **`30,848.1` (33.0%)** [764x] | `99.7%` CPU (`paceSliceNs = 0L`); strictly causal at `t` |
| `bgRef.solveWindowSyncForReplay` (`30 s` stride) | `4,105.9` (24.7%) [15x] | `11,343.7` (24.8%) [74x] | **`25,210.5` (27.0%)** [89x] | `100.0%` CPU (`paced = false`); **ZERO feedback into own inputs (J2b)** |
| `shiftDet` + `swapMon` + `evaluateLiveAlertsNow` (`5 s`) | `3,376.6` (20.3%) [95x] | `13,300.1` (29.1%) [445x] | **`18,013.1` (19.3%)** [535x] | `99.1%` CPU (`97.5%` is `swap_eval`); **ZERO feedback into IK (J2a)** |
| `skeleton_fk_downstream` (FK + AH + Spine + LegTweaks) | `2,242.7` (13.5%) | `7,932.4` (17.4%) | `9,548.7` (10.2%) | Per-frame causal skeleton + `Bone.kt` (Untouchable) |
| `runner_checks_stats` + `frame_unpack` + `strap` + `ingest` | `1,905.1` (11.5%) | `6,624.8` (14.5%) | `8,076.2` (8.6%) | Harness loops/allocs/HashMaps (`J3` target) |
| Init + `.slimebin` Pass 1/2 + `SLIMELV2` write + finalize | `659.6` (4.0%) | `1,250.5` (2.7%) | `1,472.9` (1.6%) | **All I/O + JVM boot (`61 - 87 ms`) combined `< 1.6%`** |
| **Total `main()`** | **`16,606.1 ms`** | **`45,681.9 ms`** | **`93,510.1 ms`** | **`main` CPU/Wall = `98.7%` (`105837`), `99.55%` (`023041`)** |

- **Falsified Hypothesis (`J1` `CooperativePacer` sleep/yield waste):** `bgRef.pacer` recorded **`0` yields / `0.000 ms` parked**, `jdk.ThreadSleep = 0`, `jdk.JavaMonitorEnter = 0`, `jdk.ThreadPark` on `main = 0`, and `79` G1 young pauses totaled only **`84.16 ms`** (`max 4.43 ms`). Code proof: `IkHeadingManager.kt:45` sets `startBackgroundWorker = false` when `server == null`, `EtalonReplayRunner.java` passes `paceSliceNs = 0L`, and `BackgroundReferenceEstimator.kt:1801` passes `paced = false`.
- **Top JDK 17 JFR Self (Leaf) Methods on `023041` (`4,503` samples, `22.87 GB` allocs):**
  1. `AutoHeadingOriKotlinNet.encodeStem` (**`25.25%`**) + `gemmBias4Tokens` (**`13.37%`**) + `runSpatioTemporalBlock` (**`6.55%`**) + `layerNormLastDim` (`1.22%`) -> **`AutoHeadingOriKotlinNet` = `47.24%`** of all JVM CPU.
  2. `BackgroundReferenceEstimator.checkAbort` (**`8.24%`** - called twice per inner-loop sample even when `paced = false`) + `zpFiltFilt1ChPaced` (**`7.33%`**) + `streamTrackerToCache` (`2.22%`) + `interpGridYawRad` (`1.98%`) + `accumulateRank1` (`1.49%`) -> **`BackgroundReferenceEstimator` = `24.29%`**.
  3. `BlindTrackerAutoId$Companion.solve6DofYawCoupling` (**`15.46%`**, `IkMath.zpFiltFiltExact` allocates `4.22 GB`) -> **`BlindTrackerAutoId` = `16.23%`**.
- **Unexpected JVM-Internal CPU Discovery:** On 32-thread Windows `9950X3D`, even a single-threaded G1 JVM burns **`46 - 57 CPU-seconds`** of background C2 JIT + G1GC thread time independent of clip length (`63.7 s` proc CPU for `17.8 s` `105837`; `166.5 s` for `112.2 s` `023041`). Across 28 separate JVMs, default JVM ergonomics waste **`~1,400 CPU-seconds`** on JIT/GC threads, making `-XX:CICompilerCount=2 -XX:ParallelGCThreads=2` a crucial companion lever when running 12-16 workers or 3T Java.

### 1.5 Python Post-Replay Breakdown (`023041`, `74.73 s` Quiet / `99.39 s` Loaded)

Top `cProfile` functions by `tottime` on `023041` (`83.89 s` profiled):
1. `_linalg.py:svd` (`13.93 s`, `1x` via `project_so3` on `7.75M` `3x3` matrices; `19.79M` SVDs on `230708` - **0% read by gate**)
2. `forensic_reconstruct.py:q_to_mat` (`13.34 s` tot / `15.62 s` cum, `1,653x` - mostly full-array `native_rot` inside `_classify_interval_cause`)
3. `compare_live_vs_reference.py:_extract_cusum_windows` (`10.64 s` tot / `13.66 s` cum, `89x`, `45.6M` `builtins.max()` calls = `2.99 s`)
4. `numpy.asarray` (`9.66 s`, `15,304x` - full-clip float32->float64 copies inside `_classify_interval_cause`)
5. `c_einsum` (`9.26 s`, `65x` - duplicated between `compare_live_and_reference`, `scan_whole_frame_invariants`, and `kpi9`)
6. `forensic_reconstruct.py:_damp2_exact_forward` (`5.53 s`, `12x` pure-Python `for k in range(n-1)` - **0% read by gate**)

> **ALREADY OPTIMIZED (Do NOT Re-Invent)**
> 1. **LPT (Largest-First) Scheduling:** Already active in `run_ref_spike_gate.py` and `run_etalon_check.py`.
> 2. **Uncompressed `.ref.npz` (`ZIP_STORED`):** All `28/28` files (`31.777 GiB`) already use `np.savez` (`compress_type=0`, `1.00x`), NOT `savez_compressed`.
> 3. **Single-Threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`):** Already pinned before `import numpy` in `run_ref_spike_gate.py`.
> 4. **Single `javac` Compilation:** Already compiled once with mtime/path stamp caching.
> 5. **`1 MiB` Buffered Java I/O:** Both `.slimebin` passes and `SLIMELV2` output already use `1 MiB` buffered streams + `4096`-frame `ByteBuffer` chunks with zero per-frame flush.
> 6. **Zero SciPy `Rotation` / Zero `.slimebin` Re-Read in Python:** `compare_live_vs_reference.py` already uses vectorized NumPy and never re-reads `.slimebin`.
> 7. **Auto-Scaling CPU/RAM/VRAM Guardrails & `--max-speed`:** Already implemented in `run_ref_spike_gate.py` and `run_etalon_check.py`.

---

## Section 2: Ranked Master Table of Proven & Evaluated Speedups

### 2.1 Pure `SHARK/tools/` & Orchestration Speedups (ZERO `SlimeVR-Server` Edits)

| Rank / ID | Optimization | Scope | Measured Speedup / Saving | Spark `28/28` & Win Impact | Exact Parity Proof | Effort & Risk | Verdict |
|---|---|---|---|---|---|---|---|
| **1 / P1+P2+P3+P4** | **Full Python Post-Replay Stack** (`P1` `searchsorted` `_classify` `O(W*N)->O(N+W)`, `P2` `gate_mode=True` skip dead `zp_filtfilt`/SVD/`per_bone`, `P3` vectorized chunked Page CUSUM, `P4` selective `ZIP_STORED` `mmap` + deduplicated `invariants` + cyclic/scalar-trace `einsum` + `kpi9` reuse + `np.fromfile` `SLIMELV2`) | `SHARK/tools/` (`compare_live_vs_reference.py`, `run_ref_spike_gate.py`) | **`7.05x - 9.95x`** Win (`8.77x` 3-clip: `148.29 -> 16.90 s`); **`8.33x - 9.92x`** live Spark (`823.7 -> 83.0 - 98.9 s`); **`-51%..-53%` Peak Commit RAM** | **Live Spark:** `230708` Py **`144.1 -> 13.04 s` (`11.05x`)** & 28-clip Py `823.7 -> 98.9 s`. **Win:** `023041` Py `75.8 -> ~7.9 s` | **`0.000000`** across **`1,034/1,034` KPIs**, `0` mismatches across **`20,773` leaves**, live Spark **`384/384 UNCHANGED` (`0.0` delta)** | Low-Medium effort; Low risk | **PROMOTED (Wave 1)** |
| **2 / J2b** | **`BgRefProducer` Lead-Ahead Thread** in `EtalonReplayRunner` (zero-feedback `BackgroundReferenceEstimator` producer via public `bgRef.ingestDirect`, lock-free `AtomicInteger` sync, auto-guarded `!isSixTracker`) | `SHARK/tools/` (`EtalonReplayRunner.java`) | Hides `25.8 s` (`023041`), `11.3 s` (`065729`), `4.1 s` (`105837`); combined with J3+J2a+ParGC: **`1.51x - 1.90x`** Win (`023041` `112.2 -> 59.2 s`) | **Live Spark:** `230708` Java **`246.3 -> 101.11 s` (`2.44x`)** with X925 pinning! | **`14/14` `EXACT_SHA256_MATCH`** on `SLIMELV2` + live Spark **`384/384 UNCHANGED`** | Medium effort; Low-Medium risk (6T auto-guards to 2T/1T) | **PROMOTED (Wave 2)** |
| **3 / J2a** | **`SwapObserver` Parallel Thread** in `EtalonReplayRunner` (zero-feedback `LiveSwapMonitor` on 512-slot zero-alloc pool + chunked `RandomAccessFile` bit-29 patch + keep `1 us` `ah.refreshSnapshot()` on `main`) | `SHARK/tools/` (`EtalonReplayRunner.java`) | **`1.19x - 1.38x`** solo (`023041` `-29.3 s`, `065729` `-15.5 s`) while **reducing proc CPU `-4.3%..-4.7%`**; patch `49,083` frames in `41 - 51 ms` | Enables `2T` mode on Spark `#2/#3` (`072652`, `032604`) + cuts `6T` Etalon runs | **`100% EXACT_SHA256_MATCH`** incl. `065729` (`49,083` swap frames) & frame-3232 fix | Low-Medium effort; Low risk (public API) | **PROMOTED (Wave 2)** |
| **4 / O1a** | **Spark GB10 Dynamic Big/Little Discovery & Partitioned LPT Pinning** (`cpu_capacity` midpoint clustering `>= 1.10 * min_s`, `10` X925 `{5..9,15..19}` owning top-8 with `3T/2T/1T` + `8` A725 `{1..4,11..14}` on remaining 20; cores `0, 10` reserved) | `SHARK/tools/` (`run_etalon_check.py`, `run_ref_spike_gate.py`) | Eliminates `+45 s` `230708` contention/A725 bouncing tax and live-fixed GB10 die-calibrated `cpu_capacity` (`235.3 -> 186.3 s`) | **Live Spark `28/28`:** **`393.68 -> 186.27 s` (`2.11x`)** with full `10c X925 + 8c A725 [free>=2]` | 100% identical outputs (`sched_setaffinity` + queue order only) | Low-Medium effort; Low risk (homogeneous fallback) | **PROMOTED (Wave 2)** |
| **5 / O1b** | **Windows Safe-Mode `ram_cap` Unlock (`4-6w -> 12-16w`), Warm Phase 1, Persistent Workers & JVM JIT/GC Thread Cap** (load `.ref.npz` AFTER Java, header-only warm Phase 1 `< 0.01 - 1.1 s`, drop `max_tasks_per_child=1` in Phase 2, add `-XX:CICompilerCount=2 -XX:ParallelGCThreads=2`) | `SHARK/tools/` (`run_ref_spike_gate.py`) | Live Spark Phase 1 **`2.73 -> 0.01 s`** warm (`0.59 s` cold); cuts `~1,400 CPU-s` JVM JIT/GC burn `~60-70%`; unlocks `12w+` on `64 GB` Win | **Win `28/28`:** saves **`-53 s`** vs old `6w` `ram_cap` & **`-31 s`** vs uncapped JVM; enforces `>= 10.0 GB` RAM reserve | 100% bit-exact (`del` + `gc.collect()` + `malloc_trim(0)`) | Low effort; Low risk | **PROMOTED (Wave 1)** |
| **6 / J3** | **Java Harness Per-Frame Cleanup + `ParallelGC`** (skip `2/3` Pass-1 `mat3`, hoist `cos/sin(curPsi)`, 1 Hz cached `StrapSnapshot`, drop `--out`-only loops in dump mode, `-XX:+UseParallelGC -Xms512m -Xmx2g`) | `SHARK/tools/` (`EtalonReplayRunner.java`, `compare_live_vs_reference.py`) | **`1.05x`** wall (`1.024-1.030x` J3 + `1.027x` ParGC), **`-4.5%..-10.3%` process CPU** (`-150 CPU-s` across 28 clips) | Saves `~5 - 10 s` on `1T` clips, keeps 3T hybrid total CPU flat (`-0.7%`) | **`EXACT_SHA256_MATCH`** on all 3 clips + `105837` Etalon JSON exact | Low effort; Very low risk | **PROMOTED (Wave 2)** |
| **7 / O2a** | **Temp `.slimepose` Placement (workspace scratch on Win, `/dev/shm` tmpfs on Spark) + Zero-Copy `np.memmap`** | `SHARK/tools/` (`run_ref_spike_gate.py`, `compare_live_vs_reference.py`) | Eliminates `7.19 GiB` writes to `C:` `%TEMP%` & Spark NVMe; saves `1.42 GB` peak RAM (`230708`); **`0` leftovers** verified | **`-1 to -3 s` Win** / **`-0.5 to -2 s` Spark** + zero `C:` / NVMe wear | 100% bit-exact (folded into P4 `mmap` parity proof) | Trivial effort; Very low risk | **PROMOTED (Wave 1)** |
| **8 / O3** | **`sync_to_spark.py` Persistent Single-SSH Worker + `(size, mtime_ns)` Code Fast-Path + Selective Compression + Drop `torch` in `--status`** | `SHARK/tools/` (`sync_to_spark.py`) | **Live verified:** `--status` **`0.939 s`** (`~6x`); `--code-only` **`0.630 s`** (12 files) / **`0.448 s`** warm no-op (`0.03 s` internal, `0 B`) | Cuts dev-loop sync friction every Spark run (zero `ControlMaster` reliance on Win32-OpenSSH) | 100% file-exact (keeps `--verify-hashes` SHA-256 audit mode) | Low effort; Low risk (100% stdlib) | **PROMOTED (Wave 2)** |
| **9 / O4** | **`run_etalon_check.py` Acceleration via fast `EtalonReplayRunner` flags + O1a Segregated Pool** (plus fix stale help text) | `SHARK/tools/` (`run_etalon_check.py`, `EtalonReplayRunner.java`) | **Live Win `--quick` (`8` runs):** **`84.71 s -> 47.81 s` (`1.77x`)** (`-36.8 s`, `-43.5%`) | **`--full --layout both` (`56` runs):** Win **`~183 -> ~100 s`** (`1.83x`); Spark **`~246 -> ~118 s`** (`2.09x`) | **`PASS=73 WARN=2 FAIL=11`** row-for-row exact; `105837` JSON `0` diffs | Low effort; Low risk | **PROMOTED (Wave 2)** |
| **10 / O5** | **Secondary: `offline_pose_reconstructor.py` Cold `.ref.npz` Rebuild** (`1`-line drop of `59.4M` waste SVDs in `so3_exp_mat` + 2-step Newton-Schulz `project_so3` + tiny C/ctypes/Numba kernel for 7 full-`N` loops) | `SHARK/tools/` (`offline_pose_reconstructor.py`, `forensic_reconstruct.py`) | Saves `~160 - 220 s` (SVD fix) + `~150 - 260 s` (7 loops) on `230708` | **Cold rebuild:** Win `230708` **`772.5 s -> ~250 - 350 s` (`2.2x - 3.1x`)**; Spark **`~8.4 -> ~3.0 - 4.0 min`** | `0.000000 mm` stretch & `< 1e-12` parity (keeps `ref_v3` schema untouched) | Medium effort; Low risk (only runs on cold ref rebuilds) | **DEFER -> Wave 3** |
| **11 / P2-CLI** | **Standalone `compare_live_vs_reference.py` Stacked `zp_filtfilt` + Cubic Halley Polar `project_so3`** (when CLI `vel`/`omega` stats ARE requested) | `SHARK/tools/` (`compare_live_vs_reference.py`, `forensic_reconstruct.py`) | **`1.66x - 1.80x`** on `vel`/`omega` block (`023041`: `28.20 -> 15.67 s`; `105837`: `3.85 -> 2.32 s`) | Standalone CLI only (`0 s` on gate, where `gate_mode=True` skips `100%`) | `max_vel_diff = 0.00e+00`, `max_omega_diff = 8.58e-10 deg/s` | Low effort; Low risk | **DEFER / Optional** |
| **12 / O2b-Intra** | **Intra-Clip Java -> Python Chunked Streaming Pipe** (`8,192`-frame chunks over stdout/IPC to overlap remaining Python with Java) | `SHARK/tools/` (`EtalonReplayRunner.java`, `compare_live_vs_reference.py`) | Hides `~12 - 18 s` of remaining post-opt Python on `230708` | Marginal (`~12 - 15 s` after P1-P4 cuts Python to `13.0 s` on Spark `230708`) | Requires full streaming rewrite of `compare_live_and_reference` | High effort; Medium-High risk | **DEFER (Low ROI)** |

### 2.2 Optional Future Server-Side Speedups (`SlimeVR-Server`, Separate PR + JUnit / Soak Gate)

| Rank / ID | Optimization | Scope | JFR Share & Measured Local Saving (`023041`) | Est. Spark `28/28` & Win Time Impact (atop Pure-Script Stack) | Exact Parity Proof | Effort & Risk | Verdict |
|---|---|---|---|---|---|---|---|
| **S3** | **`AutoHeadingOriKotlinNet` (`encodeStem` `25.25%` + `gemmBias4Tokens` `13.37%` + `runSpatioTemporalBlock` `6.55%`)** - flat non-aliased C2 AVX2-friendly tiling, fast batched SiLU, or sensor-parallel inference | `SlimeVR-Server` (`AutoHeadingOriKotlinNet.kt`) | **`47.24%` JFR (`30.85 s` wall on `023041`)**; `~2x` saves **`~15 s` directly ON `main` thread** (now the #1 critical path after J2a+J2b) | Cuts 3T `230708` Java `~101 -> ~75 s` Spark / `~100 -> ~74 s` Win -> pushes `28/28` to **`~98 - 110 s` Spark / `~96 s` Win** | Must maintain bit/ULP parity + `734/734` JUnit + `27/27` CMU SIL + `28/28` Spark `384/384 UNCHANGED` | Medium-High effort; Medium risk (prod Kotlin) | **DEFER -> Wave 3 (Biggest Server ROI)** |
| **S1** | **`BackgroundReferenceEstimator.checkAbort` Stride-64** (currently runs `solveEpoch.get()` + `Thread.isInterrupted` + `isRingOverwritten` twice per inner-loop sample even when `paced = false`) | `SlimeVR-Server` (`BackgroundReferenceEstimator.kt`) | **`8.24%` JFR (`~7.5 s` on `023041`, `~30%` of all `BgRef`)** | Cuts `BgRef` CPU `-29%` in BOTH replay AND live VR (`0 B` alloc, zero behavioral change) | **100% bit-exact** (check every 64 samples matches `CooperativePacer` `DEFAULT_CHECK_STRIDE=64`) | Very Low effort (`~10 LOC`); Very Low risk | **DEFER -> Wave 3 (Trivial Live + Replay Win)** |
| **S2** | **`BackgroundReferenceEstimator` `exp(-wn*dt)` Cache + Pass-0/Pass-1 Tracker Reuse** (`damp2ExactForwardInPlace1ChPaced` recomputes `exp` `528x`/solve; Pass 1 re-streams `11` trackers = `22 -> 9`) | `SlimeVR-Server` (`BackgroundReferenceEstimator.kt`) | **`15.48%` JFR (`~10.0 s` on `023041`)**; `S1+S2` cuts `BgRef` `25.8 -> ~8.3 s` (`-68%`) | Cuts total 28-clip Java CPU massively AND cuts live VR `BgRef` background duty cycle `~3x` | 100% exact (`0 B` lazy arena preserved, verify `<= 6.50 MiB` gate) | Medium effort; Low-Medium risk | **DEFER -> Wave 3 (High Live VR + Replay ROI)** |
| **S4** | **`BlindTrackerAutoId` / `IkMath.zpFiltFiltExact` Buffer Reuse + `exp(-wn*dt)` Cache** (`4.22 GB` + `5.5 GB` temp `[D` allocs on `023041`) | `SlimeVR-Server` (`BlindTrackerAutoId.kt`, `IkMath.kt`) | **`16.23%` JFR (`17.92 s`, `~10 GB` allocs)** -> saves **`~8 - 12 s` CPU** | Cuts `SwapObserver` CPU `-56%` + cuts live VR `LiveSwapMonitor` GC churn | 100% exact (`0` allocs per swap eval) | Medium effort; Low risk | **DEFER -> Wave 3 (Clean Live GC Win)** |

*(Note: `Bone.updateWithConstraints` accounts for `7.89 GB` `Quaternion` boxing + `1.38 GB` `COWIterator` in JFR, but `Bone.kt` is on the permanent Untouchables list and must NOT be modified.)*

### 2.3 Confirmed NO-GOs (Falsified or Counterproductive - Do NOT Implement)

| ID | Candidate Rejected | Why It Failed (Verified Measurement / Proof) | Verdict |
|---|---|---|---|
| **NG-1 / J1** | Disabling `CooperativePacer` / EcoQoS in replay | **`0` yields, `0.000 ms` parked, `99.55%` CPU/wall** in `ThreadMXBean` probe & JFR (`paceSliceNs = 0L`, `paced = false` already active). | **NO-GO (Falsified)** |
| **NG-2 / O2b-Inter** | Inter-clip Producer-Consumer pool split (`W_j` Java + `W_p` Python) | Discrete-event LPT proof: **`0.0 s`** speedup at `W >= 8` (cannot beat `T_230708 = J + P`), and **`+1.0 to +94.6 s` WORSE** at fixed `W <= 12` due to static pool idling. | **NO-GO** |
| **NG-3 / O4-JVM** | Persistent multi-clip JVM daemon (`--batch`) | **`0.0 s`** saved on `--quick` (`8` runs on `8w`) and `run_ref_spike_gate` (`230708` runs cold at `t=0`, JVM boot+init `< 1.0%`); only `0 - 4.6 s` on `--full` while risking singleton state leaks. (Capping `-XX:CICompilerCount=2 -XX:ParallelGCThreads=2` avoids the `~1,400 CPU-s` JIT/GC tax cleanly with zero state risk.) | **NO-GO** |
| **NG-4 / P2-HS** | Hillis-Steele `block_size=64` parallel prefix scan for `_damp2_exact_forward` | Benchmarked **`2.2x` SLOWER** (`2.210 s` vs `1.002 s` on `105837`) due to `log2(64) = 6` full memory passes over `(N, 216)` arrays. | **NO-GO** |
| **NG-5 / O1-Pin1** | Pinning a Java worker to a single core (`taskset -c 5`) or running all `7` top clips in 3T on X925-only | Single-core JVM pinning is **`1.61x - 1.66x` SLOWER** (JIT/GC contends with `main`, also observed live when the pre-fix `== 1024` bug pinned `230708` to `cpu19` at `221.5 s` vs `101.1 s` on the 10-core X925 cluster); naive X925-only / all-7 3T hits `202 - 215 s`. | **NO-GO** |

---

## Section 3: Detailed Prototype Parity Proof & Verification Evidence

### 3.1 Python Parity (Isolated Prototype vs Unmodified `compare_live_vs_reference.py` + `run_ref_spike_gate.py`)

Tested in isolated child subprocesses across all 3 representative clips (`105837` short active, `065729` medium lying + 49k swap alerts, `023041` long high-anomaly 442w) against frozen Windows `SLIMELV2` and KPI baselines:

| Clip | Mode | Record Leaves Compared | Non-Float Mismatches | KPIs Exact (`0.000000`) | `diff_against_baseline` Verdict | Max Abs Raw Float Diff | Root Cause of Raw Float Epsilon |
|---|---|---:|---:|---|---|---:|---|
| `105837` | `baseline` vs Stage 1 | `340` | `0` | `340 / 340` | `UNCHANGED` | `0.000e+00` | Exact match |
| `105837` | `+P1`, `+P1+P2` | `3,201` | `0` | `340 / 340` | `340 / 340 UNCHANGED` | **`0.000e+00`** | Bit-identical |
| `105837` | `+P1+P2+P3`, `+P1..P4 strict` | `3,201` | `0` | `340 / 340` | `340 / 340 UNCHANGED` | `7.105e-15` | `rank_score` (2-4 ULPs CUSUM assoc.) |
| `105837` | `+P1..P4 read / mmap` | `3,201` | `0` | `340 / 340` | `340 / 340 UNCHANGED` | `1.910e-13` | `err_deg` / `peak_val` (`arccos` FMA ULP) |
| `065729` | `baseline` vs Stage 1 | `347` | `0` | `347 / 347` | `UNCHANGED` | `0.000e+00` | Exact match |
| `065729` | `+P1`, `+P1+P2` | `3,138` | `0` | `347 / 347` | `347 / 347 UNCHANGED` | **`0.000e+00`** | Bit-identical |
| `065729` | `+P1+P2+P3`, `+P1..P4 strict` | `3,138` | `0` | `347 / 347` | `347 / 347 UNCHANGED` | `2.220e-15` | `rank_score` (CUSUM ULP) |
| `065729` | `+P1..P4 read / mmap` | `3,138` | `0` | `347 / 347` | `347 / 347 UNCHANGED` | `4.803e-12` | `err_tilt_deg.p95` (`arccos` near 0) |
| `023041` | `baseline` vs Stage 1 | `347` | `0` | `347 / 347` | `UNCHANGED` | `0.000e+00` | Exact match |
| `023041` | `+P1`, `+P1+P2` | `14,434` | `0` | `347 / 347` | `347 / 347 UNCHANGED` | **`0.000e+00`** | Bit-identical |
| `023041` | `+P1+P2+P3`, `+P1..P4 strict` | `14,434` | `0` | `347 / 347` | `347 / 347 UNCHANGED` | `1.421e-14` | `rank_score` (CUSUM ULP) |
| `023041` | `+P1..P4 read / mmap` | `14,434` | `0` | `347 / 347` | `347 / 347 UNCHANGED` | `7.441e-11` | `peak_val` (cyclic-trace `arccos` near 0) |

- **Totals:** **`1,034 / 1,034` KPIs = `0.000000` exact diff**, **`0` non-float mismatches across `20,773` full-record leaves** (identical anomaly bounds, counts, ranks, forensic cause strings, flips, lockups, and `diff_against_baseline` rows).
- **Cross-Architecture Note (`x86` Win vs `ARM64` Spark on `065729`):** `105837` (`340/340`) and `023041` (`347/347`) matched Spark `etalon/baseline_shark_v1.json` to `0.000000` even on Windows; `065729` has a pre-existing x86-vs-ARM64 1-window `LiveSwapMonitor` `5.0 s` boundary diff (`49,083` Win vs `49,882` Spark swap frames, `16` vs `17` rising events), whereas ALL Windows runs produce byte-identical `SLIMELV2` and ALL Spark runs produce **`384/384 UNCHANGED` (`0.0` max abs delta)** against the Spark-frozen baseline.

### 3.2 Java Harness Parity (`EtalonReplayRunner.java` against Frozen `dist/slimevr.jar`)

- **`14 / 14` ablation runs `EXACT_SHA256_MATCH` on `SLIMELV2`** across `unmod_g1`, `j3_g1`, `j3_parallelgc`, `j3_j2a_g1`, `j3_j2a_j2b_g1`, `j3_j2a_j2b_par`:
  - `105837`: `08E6C5EFAF07F3E9CD40081F4C4B0594F07736EDCE72A14065CF4B77593C2989` (`4/4` exact)
  - `065729` (including **`49,083` swap-alert frames** patched in `41 - 51 ms` via chunked `RandomAccessFile`): `2E787F0F835994B220B948824D06552213B1E006D2EC1940F89B38FC6176EDCE` (`4/4` exact)
  - `023041`: `7AC61DD32FA98D54737020874CFCB33E4A5FF79705AAB6B288505FCEF814D30A` (`6/6` exact)
- **`14 / 14` `.status.json` sidecars `EXACT`** and **`105837` Etalon `--events --out` JSON `EXACT`** (`11,974 B`, `0` diffs, `17` events `15P/0W/2F`, `3` anomalies; wall `17.18 s -> 12.48 s`).
- **Real Parity Catch Fixed During Prototyping:** Offloading `LiveSwapMonitor.evaluateIfDue` onto `SwapObserver` (J2a) initially caused a 1-byte diff at `105837` frame `3232` byte `808` (`ah_state_code`) because `IkHeadingManager.evaluateLiveAlertsNow()` had indirectly called `autoHeading.refreshSnapshot()` on the 5 s cadence. Keeping that `~1 us` `ah.refreshSnapshot()` call on `main` restored **100% `EXACT_SHA256_MATCH`** across all 14 runs.
- **6T Safety Guard Verified:** `J2b` (`BgRefProducer`) auto-guards `!isSixTracker` because `bgRef.ingestDirect`'s `mirrorSlotToAbsent(1, 0)` differs subtly from `ingestFromSkeleton` on stale 6T pelvis frames; `9T` (100% of `run_ref_spike_gate`) runs full 3T bit-exactly, while `6T` (`run_etalon_check --layout both`) safely runs 2T (`J3 + J2a`).

---

## Section 4: Reconciled Before -> After Wall-Clock Model

Calibrated directly against historical `spark_28_r3c`, `pinpoint_15_r3`, `pinpoint_15_r3b`, `bgref_3clip_r{1,2}`, and Stage 1/2 benchmarks, enforcing **`Wall >= max(Critical_Path, Simulated_Schedule, Total_CPU_Throughput_Bound)`**.

> **Spark Calibration Note:** Real `spark_28_r3c` (`393.68 s`) and `SPARK_OFFLOAD_REPORT.md` establish that DGX Spark's Cortex-X925 is **`1.10x` Windows on clean Java** and **`0.67x` Windows (`1.49x` FASTER) on clean Python**, while Cortex-A725 is `~1.96x` slower Java (`0.510x` speed) and `~1.81x` slower Python (`0.552x` speed). Total usable Spark capacity = **`14.08` X925-eq cores** (`10.00` X925 + `8 * 0.510` A725, keeping 2 A725 cores `[0, 10]` reserved for OS + `speech-to-text`).

### 4.1 Windows Single-Clip & 3-Clip Checkup (`105837`, `065729`, `023041`)

| Workload (Windows `9950X3D`) | Baseline Before | Wave 1 (Py `P1-P4` + `O1b/O2`) | Model Full Pure-Script | Measured Live Promoted (Sec 6) | Speedup |
|---|---:|---:|---:|---:|---:|
| **`105837` (7.9m, 1-clip)** | `26.66 s` (`16.72 J + 8.57 P + 1.37 O`) | `18.54 s` (`1.44x`) | `12.51 s` | **`11.8 s`** (1-clip) / **`13.2 s`** (in 3-clip) | **`2.02x - 2.26x`** |
| **`065729` (37.1m, 1-clip)** | `91.43 s` (`48.77 J + 40.33 P + 2.33 O`) | `55.37 s` (`1.65x`) | `31.89 s` | **`30.6 s`** (in 3-clip) | **`2.99x`** |
| **`023041` (44.7m, 1-clip)** | **`171.97 s`** (`93.32 J + 75.81 P + 2.84 O`) | `101.88 s` (`1.69x`) | `57.41 s` | **`60.6 s`** (in 3-clip) | **`2.84x`** |
| **3-Clip Parallel (`105837,065729,023041`)** | **`155.8 - 168.8 s`** (`2.60 - 2.81 min`) | `~95.2 - 99.4 s` | `~53.4 - 56.1 s` | **`63.80 s`** (`1.06 min`; `scanWall=61.36 s`) | **`2.44x - 2.65x`** |

### 4.2 Windows `15`-Clip & Full `28/28` Projections (`9950X3D`, `16C / 32T`, `64 GiB` RAM)

| Windows Scenario | Policy / Workers | `230708` Critical Path | Throughput Bound (Capped / Def JVM) | Reconciled Total Wall (+ Phase 1) | Speedup vs Baseline |
|---|---|---:|---:|---:|---:|
| **`15`-clip `pinpoint_15_r3` (quiet)** | Actual baseline (`6w`) | `397.8 s` | - | **`399.5 s` (`6.66 min`)** *(scan)* | `1.00x` |
| **`15`-clip `pinpoint_15_r3` -> Full Pure** | `12w` (`O1b` + `P1-P4` + `3T` top-7) | `121.4 s` | `65.7 s` / `93.2 s` | **`~121.6 s` (`2.03 min`)** | **`3.28x`** |
| **`15`-clip `pinpoint_15_r3b` (loaded)** | Actual baseline (`6w`, warm cache `4.8 s`) | `510.4 s` | - | **`518.2 s` (`8.64 min`)** *(scan `512.1 s`)* | `1.00x` |
| **`15`-clip `pinpoint_15_r3b` -> Full Pure** | `12w` (`O1b` + `P1-P4` + `3T` top-7) | `164.4 s` | `84.4 s` / `111.9 s` | **`~164.6 s` (`2.74 min`)** | **`3.15x`** |
| **`28/28` Win Safe Baseline (`44 GB` free)** | Old `ram_cap = 4w` | `397.8 s` | `585.6 s` *(4w packing)* | **`~590.4 s` (`9.84 min`)** | `0.68x` (`4w` pinch) |
| **`28/28` Win Safe Baseline (`52 GB` free)** | Old `ram_cap = 6w` | `397.8 s` | `397.8 s` | **`~402.6 s` (`6.71 min`)** | `1.00x` |
| **`28/28` Win Full Pure Safe (`O1b 12w`)** | `12w`, `3T` top-7 + `1T` rest-21 + `O2` | **`121.4 s`** | **`101.9 s`** / `153.1 s` | **`~121.6 s` (`2.03 min`)** *(uncap: `153 s`)* | **`3.31x`** (`4.85x` vs `4w`) |
| **`28/28` Win Bonus (`+ Server S1..S4`)** | `16w`, `3T` top-7 + `S1..S4` | **`95.4 s`** | **`65.3 s`** / `111.2 s` | **`~95.6 s` (`1.59 min`)** *(uncap: `111 s`)* | **`4.21x`** |

### 4.3 DGX Spark `28/28` Dual-Bound Model vs Live Measurement

| DGX Spark `28/28` Configuration | Big X925 / Little A725 Assignment | `230708` Wall | Total Wall (+ Phase 1) | Speedup vs `393.7 s` | Status |
|---|---|---:|---:|---:|---|
| **Baseline Actual (`spark_28_r3c`)** | `18w` unpinned (`2,277.8 J + 823.7 P` CPU-s) | `390.4 s` | **`393.68 s` (`6.56 min`)** | `1.00x` | Historical actual |
| **Pre-fix Live Run (GB10 `== 1024` catch)** | `big(1w/1c,1clips)` + `lit(17w/17c,27clips)` | `233.55 s` | **`235.32 s` (`3.92 min`)** | `1.67x` | Live caught & fixed |
| **Promoted Live Actual (`spark_28_wave12_final`)** | **`big(6w/10c,8clips)` + `lit(8w/8c,20clips)` `[free>=2]`** | **`114.15 s`** | **`186.27 s` (`3.10 min`)** | **`2.11x`** | **LIVE VERIFIED (`384/384`)** |
| **Future Optional: `+ X925->A725 Work-Steal`** | Let drained X925 (`t~130 s`) steal little tail | `114.15 s` | `~136 - 150 s` (`2.26 - 2.50 min`) | `~2.6x - 2.9x` | Clean Wave 2.5 follow-up |
| **Bonus Future (`+ Server S1..S4` + Steal)** | Optimal Partitioned LPT + `S1..S4` (`-42%` Java CPU) | `~98.2 s` | `~98 - 110 s` (`1.64 - 1.83 min`) | `~3.6x - 4.0x` | Deferred Wave 3 |

### 4.4 Secondary Pipeline Tools Before -> After

| Tool / Workflow | Baseline Before | After Promoted `SHARK/tools/` Stack | Bonus (`+ S1..S4`) | Primary Driver |
|---|---:|---:|---:|---|
| **`run_etalon_check.py --quick` (Win, `8` runs)** | `84.71 s` (`84.63 s` inner) | **`47.81 s` (`1.77x`, live verified)** | `~33.4 s` (`2.54x`) | `031027` 9T straggler via `J3+J2a+J2b+ParGC` |
| **`run_etalon_check.py --full --layout both` (Win `28w`)** | `~183.1 s` | **`~100.3 s` (`1.83x`)** | `~74 s` (`2.47x`) | `230708` 9T straggler via fast `EtalonReplayRunner` |
| **`run_etalon_check.py --full --layout both` (Spark)** | `~246.3 s` | **`~117.7 s` (`2.09x`)** | `~88 s` (`2.80x`) | `O1a` segregated `X925+A725` pool + fast runner |
| **`sync_to_spark.py --code-only` (changed / warm no-op)** | `~2.0 - 3.2 s` | **`0.630 s` / `0.448 s` (`4.5x - 7x`, live verified)** | - | Single persistent SSH worker + `(size, mtime_ns)` fast-path |
| **`sync_to_spark.py --status`** | `~5.0 - 7.5 s` | **`0.939 s` (`5.3x - 8x`, live verified)** | - | Single SSH session + drops `import torch` CUDA init |
| **`sync_to_spark.py --full` (cold `7.55 GiB`)** | `~170.4 s` | **`~98.5 s` (`-72 s`, `-42%`)** | - | Selective `gzip -1` on `.bvh`/`.slimebin` (skips `.jar`) |
| **`offline_pose_reconstructor.py` cold `.ref.npz` (`O5`)** | `772.5 s` Win / `~8.4 min` Spark | **`~250 - 350 s` Win / `~3.0 - 4.0 min` Spark** | - | Deferred Wave 3: drop `59.4M` SVDs + Newton-Schulz + C kernel |

---

## Section 5: Go / Defer / No-Go Promotion Status

1. **Wave 1 (PROMOTED & LIVE VERIFIED):** `P1` (`O(log N + win)` `_classify_interval_cause`), `P2` (`gate_mode=True` skip dead `zp_filtfilt`/SVD/`per_bone`), `P3` (vectorized chunked Page CUSUM), `P4` (selective `ZIP_STORED` `mmap` `.ref.npz` directly in `compare_live_vs_reference.py` without touching `offline_pose_reconstructor.py`, deduplicated `scan_whole_frame_invariants`, scalar/cyclic-trace `einsum`, `kpi9` reuse, `np.fromfile` `SLIMELV2`), `O1b` (load `.ref.npz` after Java, `ram_cap` formula with `>= 10.0 GB` reserve, header-only warm Phase 1, persistent Phase 2 workers + `gc.collect`/`malloc_trim`), and `O2a` (workspace scratch temp on Windows, `/dev/shm` probe on Spark with guaranteed unlink).
2. **Wave 2 (PROMOTED & LIVE VERIFIED):** `J3` (harness cleanup + `ParallelGC`), `J2a` (`SwapObserverWorker` thread + `1 us` `ah.refreshSnapshot()` on `main` + chunked bit-29 patch), `J2b` (`BgRefProducerWorker` lead-ahead thread with `!isSixTracker` auto-guard), JVM thread cap (`-XX:CICompilerCount=2 -XX:ParallelGCThreads=2`), `O1a` (dynamic sysfs X925/A725 midpoint discovery + Partitioned LPT `10` X925 / `8` A725 keeping cores `[0, 10]` free), `O4` (`run_etalon_check.py` wiring + help fix), and `O3` (`sync_to_spark.py` single persistent SSH worker + `(size, mtime_ns)` fast-path + selective compression + lightweight `--status`).
3. **Wave 3 (DEFERRED - Separate Scopes When Desired):**
   - **X925 -> A725 work-stealing:** Let idle X925 workers drain remaining A725 little-queue clips after `t ~ 130 s` on Spark `28/28` (`186.3 s -> ~140 s`).
   - **`O5` (`offline_pose_reconstructor.py`):** Implement when the next offline reference rebuild is scheduled (`2.2x - 3.1x` cold rebuild speedup without changing `.ref.npz` format).
   - **`S1..S4` (`SlimeVR-Server` PR):** Separate production Kotlin PR (with full `734/734` JUnit + 50k soak + `27/27` CMU SIL + `28/28` Spark `384/384 UNCHANGED` gate); `S1` (`checkAbort` stride-64) and `S2` (`BgRef` `exp`/Pass-0 reuse) also cut live VR background duty cycle `~3x`, while `S3` (`AutoHeadingOriKotlinNet`) pushes `28/28` below `1.65 min`.
   - **`O2b` Intra-Clip Streaming:** Defer unless sub-`90 s` wall time is pursued after Wave 3.
4. **Confirmed NO-GOs (Closed):** `J1` pacer disabling, `O2b` inter-clip Java/Python pool split, `O4` persistent multi-clip batch JVM daemon, Hillis-Steele `_damp2`, and 1-core JVM pinning / naive all-7 3T on X925-only.

---

## Section 6: Live Promotion & End-to-End Verification (`2026-12-01`)

### 6.1 Promoted File Set & Frozen Artifact Integrity

- **Exact 5 promoted code files (`SHARK/tools/` ONLY):**
  1. `tools/EtalonReplayRunner.java` (`5,598 L`)
  2. `tools/compare_live_vs_reference.py` (`2,571 L`)
  3. `tools/run_ref_spike_gate.py` (`3,871 L`)
  4. `tools/run_etalon_check.py` (`1,621 L`)
  5. `tools/sync_to_spark.py` (`1,206 L`)
- **Frozen binary & baseline SHA-256 verified identical on BOTH Windows and DGX Spark:**
  - `dist/slimevr.jar`: `BB6CBB0489D08A01C5FF660B21475BAE0693F1A4172BBE5DC862E1D32B208070`
  - `etalon/baseline_shark_v1.json`: `4E6073468FA64C188B3B52EE6DE50D2D0941975DB8657A586D9E13A759F59C0A`
- **Hygiene:** `py_compile` PASS across all 4 `.py` files, `0` non-ASCII bytes (`> 127`) across all 5 files, `0` `import torch` references in `sync_to_spark.py`, `0` edits in `SlimeVR-Server/` or `tools/offline_pose_reconstructor.py`.

### 6.2 Measured Windows `9950X3D` Local Verification Gates

- **3-Clip `run_ref_spike_gate.py` (`105837`, `065729`, `023041`, `--layout 9`):**
  - **Total wall:** **`63.80 s`** (`Phase 1 cacheWall = 1.10 s`, `Phase 2 scanWall = 61.36 s`; `64.58 s` incl. Python startup; warm `--cache-only` Phase 1 = `1.11 s`).
  - **Per-clip:** `023041` **`60.6 s`** (`52.71 J + ~7.9 P`, **`2.84x`** vs `172.0 s`), `065729` **`30.6 s`** (`24.99 J + ~5.6 P`, **`2.99x`** vs `91.4 s`), `105837` **`13.2 s`** (`11.91 J + ~1.3 P`, **`2.02x`** in 3-clip; **`11.8 s`** standalone vs `26.7 s`).
  - **Parity & Cleanup:** **`1,034 / 1,034` KPIs = `0.000000` exact max diff** vs local Windows baseline (`0` structural diffs; max raw float ULP `4.80e-12`); `0` temp leftovers (`0` `%TEMP%` delta).
- **`run_etalon_check.py --quick` (`4` clips x `9T`/`6T` = `8` runs):**
  - **Wall:** **`47.81 s`** (`47.91 s` incl. Python startup) vs **`84.63 s`** (`84.71 s` total) -> **`1.77x` faster (`-36.8 s`, `-43.5%`)**.
  - **Parity & Cleanup:** `PASS=73 WARN=2 FAIL=11 (total 86)` (`9T: 37P/1W/5F`, `6T: 36P/1W/6F`), `anomalies=11`, `slips=0`, `recenters=0`, `maxStretch=0.00023 mm`, `nans=0` (100% row-for-row identical); `0` temp leftovers.
- **Batch Calibration `-Xmx128M` (`EtalonReplayRunner --calib-eval --heap-ballast-check`):** **PASS** (`19/19` real + `15/15` synth + `45 MB` ballast under `-Xmx128M`, confirming zero regression in `--calib-eval` paths).
- **Targeted Unit Suites (`O1a`, `O1b`, `O2`, `O3`, standalone `gate_mode=False`):** All PASS (synthetic + real GB10 sysfs capacities, homogeneous `< 10%` jitter fallback, `>= 10.0 GB` Windows RAM reserve, `>= 2` free Spark cores, `/dev/shm` capacity guard & unlink-on-exception, persistent SSH loopback protocol with `gzip -1` + `raw`, `--verify-hashes`, path traversal & `speech-to-text` allowlist guards, zero `WinError 32` memmap close).

### 6.3 Real Measured `sync_to_spark.py` (`O3`) Timings (`Windows -> DGX Spark` via `$SPARK_HOST`)

| Command | Payload / Action | Internal Time | Total Wall Time | Notes |
|---|---|---:|---:|---|
| `sync_to_spark.py --status` | Host, CPU, RAM, disk, GPU, venv, JDK, Docker `:8002`, AI units, `du -sh` | - | **`0.939 s`** | Zero `import torch`; Spark `91 GiB` free, GPU `0%`, `:8002` healthy |
| `sync_to_spark.py --code-only` (Run 1) | `95` scanned, `12` changed (`3.72 MB` raw -> `0.77 MB` gz wire) | **`0.14 s`** | **`0.630 s`** | `41.46 MB/s` effective raw transfer; `dist/slimevr.jar` & baseline untouched |
| `sync_to_spark.py --code-only` (Run 2) | `95` scanned, `0` changed (**`0 B`** transferred) | **`0.03 s`** | **`0.448 s`** | Warm `(size, mtime_ns)` fast-path over single SSH session |
| `sync_to_spark.py --code-only` (1-file edit) | `1` changed (`run_etalon_check.py`, `0.06 MB` raw) | **`0.06 s`** | **`0.724 s`** | Sub-second edit-to-Spark loop |

### 6.4 Live DGX Spark GB10 Hardware Discovery (`cpu_capacity` Die Calibration)

During the initial live `28/28` Spark checkup, exact parity already passed (**`384/384 UNCHANGED`**, `0.0` max abs delta, `235.32 s` total wall, 28-clip Python sum `823.7 s -> 83.0 s` [`9.92x`], `230708` Python `144.1 s -> 12.04 s` [`11.97x`]), **AND** live telemetry caught a real NVIDIA GB10 silicon subtlety in `discover_linux_big_little_cpus` (`tools/run_etalon_check.py`):

- Real GB10 Linux EAS `cpu_capacity` reports **5 distinct die-calibrated values** rather than 2 uniform integers:
  - Cortex-A725 (`midr = 0x410fd871`, `2.808 GHz`): `cpu0..4 = 718`, `cpu10..14 = 731`
  - Cortex-X925 (`midr = 0x410fd851`, `3.900 GHz`): `cpu5..9 = 997`, `cpu15..18 = 1017`, **`cpu19 = 1024`**
- The initial equality check (`scores[c] == max_score`, i.e., `== 1024`) put **only `cpu19` (`1` core)** into `big_cpus` (`spark_lpt=big(1w/1c,1clips)+lit(17w/17c,27clips)`), accidentally forcing `230708` onto 1 core at `1T` (`221.51 s` Java, reproducing `NG-5`) and dumping the other 9 X925 cores into `lit`.
- **Surgical Fix (`tools/run_etalon_check.py:242-292`):** Added `_has_asymmetry` (`min_s > 0 and max_s >= 1.10 * min_s`, preserving homogeneous fallback under minor calibration jitter) and midpoint clustering `mid_score = 0.5 * (min_score + max_score)` (`871.0` on GB10). Verified live on Spark: `source='cpu_capacity'`, `big_cpus=[5, 6, 7, 8, 9, 15, 16, 17, 18, 19]` (`10` X925), `little_cpus=[1, 2, 3, 4, 11, 12, 13, 14]` (`8` A725), `reserved_cpus=[0, 10]` (`free_cores_total=2`).

### 6.5 Final Live DGX Spark `28/28` Verification (`384/384 UNCHANGED` + Real Speedup)

Executed live on DGX Spark via `.venv/bin/python tools/run_ref_spike_gate.py --all --layout 9 --diff-baseline etalon/baseline_shark_v1.json`:

| Metric / Gate | Before (`spark_28_r3c`) | Live After (`Wave 1+2` + GB10 Fix) | Delta / Speedup | Verdict |
|---|---:|---:|---:|---|
| **Baseline Diff (`384` KPIs vs `4E607346...`)** | Frozen etalon (`3708b56ab` + `ref_v3`) | **`384 / 384 UNCHANGED`** (`0 IMP / 0 TRD / 0 REG`, `has_regression = False`) | **`max_abs_delta = 0.0`** | **EXACT PARITY** |
| **Live / Ref NaNs** | `0` / `0` | **`0` / `0`** | `0` | **PASS** |
| **Max Ref / Live Stretch (`mm`)** | `0.000000` / `0.000528` | **`0.000000`** (`6.97e-11`) / **`0.000528`** | Exact match | **PASS** |
| **Invariants (`flips/lockups/spikes/causalYaw/top1/anom`)** | `1 / 0 / 6 / 1362 / 4 / 4516` (`123` stock) | **`1 / 0 / 6 / 1362 / 4 / 4516`** (`123` stock) | `0` delta | **EXACT MATCH** |
| **Phase 1 Cache Verify Wall (`28/28`)** | `2.73 s` | **`0.01 s`** (`0.007 s` warm; `0.59 s` cold page-cache) | **`390x`** warm (`4.6x` cold) | **PASS** |
| **Phase 2 Scan Wall (`28/28`)** | `390.91 s` | **`186.23 s`** (`186.228 s`) | **`2.10x` (`-204.7 s`)** | **PASS** |
| **Total `28/28` Wall (`10.5545 hr`, `5,992,214` f)** | **`393.68 s` (`6.56 min`)** | **`186.27 s` (`3.10 min`)** | **`2.11x` (`-207.4 s`, `-52.7%`)** | **PASS** |
| **28-Clip Python Sum (`sum_py`)** | `823.7 s` | **`98.9 s`** (`83.0 s` uncontended) | **`8.33x`** (`9.92x`) | **PASS** |
| **28-Clip Java Sum (`sum_java`)** | `2,277.8 s` | **`2,091.2 s`** (incl. `3T/2T` wall compression) | `-186.6 s` (`-8.2%`) | **PASS** |
| **Old Straggler `230708` (`1,099,623` f, `3T` X925)** | **`390.4 s`** (`246.3 J + 144.1 P`) | **`114.15 s`** (`101.11 J + 13.04 P`) | **`3.42x`** (`2.44x` J, `11.05x` P) | **PASS** |
| **Spark O1a Pool & Resource Hygiene** | `18w` unpinned | **`big(6w/10c,8clips)+lit(8w/8c,20clips)[free>=2]`** | **`0` `/dev/shm` leftovers**, `:8002` healthy | **PASS** |

- **Live Per-Clip X925 Big-Cluster Timings (`8` clips on `10` Cortex-X925 cores):**
  - `230708` (`1,099,623` f, `3T`): `101.11 s` J + `13.04 s` P = **`114.15 s`**
  - `032604` (`811,605` f, `2T`): `99.03 s` J + `9.68 s` P = **`108.71 s`**
  - `072652` (`604,998` f, `2T`): `119.59 s` J + `9.68 s` P = **`129.27 s`**
  - `023041` (`430,327` f, `1T`): `117.43 s` J + `6.80 s` P = **`124.23 s`**
  - `031027` (`483,769` f, `1T`): **`81.3 s`** total | `004611` (`369,146` f, `1T`): **`73.7 s`** | `234953` (`207,618` f, `1T`): **`58.0 s`** | `065729` (`358,373` f, `1T`): **`54.0 s`**
- **New Measured Bottleneck (Next Low-Hanging Fruit):** With `230708` slashed `3.42x` down to `114.15 s` and the entire 8-clip X925 pool draining by `~130 - 155 s`, the remaining `186.23 s` wall is now set by the `8`-core A725 little pool chewing through `20` clips (`232252` `157.39 s`, `031059` `151.93 s`, `075537` `151.56 s`). Adding optional work-stealing so idle X925 workers drain remaining A725 queue items after `t ~ 130 s` is a clean future follow-up to capture the last `~35 - 45 s` (`186 s -> ~140 s`).
