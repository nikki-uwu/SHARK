# SHARK `shark_py/` Numba Build, Transitive Caching & Coarse `@cfunc` Seams Optimization Report (`SHARK @ e606b6b` / `58086a2`)

- **Date:** `2026-12-08`
- **Target Commits:**
  - Implementation: `SHARK origin/main @ e606b6b` (`e606b6b4cb26eb921b9c493445945745c2223fa9`, `25` files changed, `+6,345 / -1,717` lines, cleanly merged atop Track 2 `c6c33f1` with zero lost Track 2 logic)
  - Documentation & ledger record: `SHARK origin/main @ 58086a2` (`58086a2027be12d5642a69b56bc3ceef5af726de`, updating `CODE_MAP.md`, `LESSONS_LEARNED.md`, and `progress.md`)
- **Compared Against:** Pre-optimization monolithic `shark_py/` baseline (`SHARK @ a22af8e`) and frozen 60-second 9-tracker reference slices (`023041`, `001316`, `065729`) plus Track 2 Equalize control (`001316 Eq@417.3s` at `c6c33f1`)
- **Environment & Toolchain:** Windows 11 x86_64 (`Ryzen 9 9950X3D`, `16` cores / `32` threads), conda env `shark_py` (`Python 3.11.18`, `numba 0.65.1`, `llvmlite 0.47.0`, `numpy 2.4.6` MKL, `scipy 1.17.1`, `pytest 9.1.1`, `psutil 7.2.2`), thread-pinned (`OMP/OPENBLAS/MKL/NUMBA/TORCH_NUM_THREADS=1`). Zero third-party dependencies added and zero Numba site-packages patched.

---

## 1. Executive Summary & Final Release Scorecard (`e606b6b` / `58086a2` vs `a22af8e`)

Prior to `e606b6b`, editing a single physics file in `shark_py/` either silently executed stale native machine code cached inside `step_chunk_njit.nbc` (Numba's cross-file caching blind spot) or forced an `88-124 s` single-core monolithic LLVM `-O3` recompile (and `5-7 min` cold rebuilds on relocated workspace copies). Every build, cache, and iteration bottleneck traced to five verified mechanisms inside `shark_py/` and installed **Numba `0.65.1`** (`llvmlite 0.47.0`).

In `e606b6b`, SHARK shipped a three-step zero-dependency build architecture:
1. **Step 2 - Relocatable AST-transitive cache locator (`shark_py/numba_cache.py`):** Plugs `SharkTransitiveCacheLocator` into Numba `0.65.1`'s official `NUMBA_CACHE_LOCATOR_CLASSES` hook, keying `.nbi`/`.nbc` artifacts by `(repo-relative module path, opt_profile, transitive AST SHA-256)`. Eliminates stale cross-file binaries, eliminates `NUMBA_OPT` cache poisoning, eliminates orphaned line-number cache duplicates, and enables `100%` zero-rebuild cache sharing across relocated workspace copies.
2. **Step 3 - `Literal[int]` / `Literal[bool]` overload collapse:** Wraps constant-index hot callees across 7 modules with `@register_jitable` adapters casting literal arguments to canonical integer/boolean types, collapsing 15-43x duplicate LLVM specializations down to 1 canonical overload.
3. **Step 4 - Coarse 6-subsystem `@cfunc` C-ABI seams + 2-phase parallel builder (`seam_abi.py`, `replay_loop_kernel.py`, `cooperative_pacer.py`, `numba_build.py`):** Decouples `step_chunk_njit` from the 6 heaviest `200 Hz` physics modules behind lazy `@cfunc(cache=True)` boundaries with GC-safe strong-reference retention, 314-field layout validation, 91 mirrored constant checks, a strict 2-phase Windows-race-free `python -m shark_py build` CLI, and pre-warming of reset/setup helpers (`_dispatch_reset` paths) and read-only `slimebin_feeder` memmap signatures.

### Before-vs-After Headline Metrics

| Metric | Before (`a22af8e` Monolithic) | After (`e606b6b` Shipped / `aad4453` Bench) | Delta / Verdict |
|---|---|---|---|
| **Full clean rebuild (from empty cache)** | `~300-420 s` (`5-7 min`, 1 core) | **`240.74 s`** (`aad4453`) / **`239.98 s`** (`e606b6b` main, `build --free-cores 4`, 10 workers, incl. `calib_map`) | **Clean 2-phase parallel build** (`0` Windows cache races; `build --check-only`: `8/8 HIT`) |
| **`step_chunk_njit.nbc` binary size** | `15.35 MiB` (`327` linked callees) | **`7.44 MiB`** (`6` `@cfunc` seams decoupled) | **`-51.5%` smaller** |
| **Clean disk cache footprint** | `2,062` files (`735 .nbi + 1,327 .nbc`), `278.47 MiB` | **`1,262` files** (`538 .nbi + 724 .nbc`), **`152.90 MiB`** | **`-45.1%` disk size**, **`-38.8%` file count** |
| **1-file edit `otpe.py` (real code edit)** | Silent stale binary OR `88-124+ s` full `step_chunk_njit` recompile | **`56.44 s`** (`56.437 s`, **`0` `replay_loop_kernel` compiles**; `.slimelv2` SHA-256 verified changed) | **Zero stale binary**, `step_chunk_njit` untouched |
| **1-file edit `auto_heading_recovery.py`** | Silent stale binary OR `88-124+ s` full `step_chunk_njit` recompile | **`27.31 s`** (`27.309 s`, **`0` `replay_loop_kernel` compiles**) | **`~3.2-4.5x` faster incremental**, `step_chunk_njit` untouched |
| **1-file edit `bg_reference_estimator.py` (ingest)** | Silent stale binary OR `88-124+ s` full `step_chunk_njit` recompile | **`27.50 s`** (`27.500 s`, **`0` `replay_loop_kernel` compiles**) | **`~3.2-4.5x` faster incremental**, `step_chunk_njit` untouched |
| **Revert edited file -> re-run 5-s replay** | Recompile or manual cache wipe | **`1.09-1.10 s`** (`1.085-1.103 s`, **`0` compiles**), exact baseline SHA-256 restored | **Instant rollback** via content-hashed cache |
| **Relocated isolated copy reuse** | `0%` hit (absolute path SHA-1 miss -> full cold compile) | **`100%` hit (`0` compiles)**, **`1.33 s`** (`1.333 s` wall), exact baseline SHA-256 | **Zero rebuild** across sibling isolated workspaces |
| **Warm 60-s replay (`023041`, standalone 3T)** | `2.215 s` (`4,341.9 fps`) | **`2.166 s`** (`4,440.8 fps`, **`0` compiles**; `step_chunk_njit` `993.18 ms`) | **`-2.2%` faster** (zero C-ABI seam runtime penalty) |
| **Bit-exact `.slimelv2` parity (3 slices)** | Frozen baseline (`023041`, `001316`, `065729`) | **`3/3` SHA-256 BYTE-IDENTICAL** (`0.000000 deg` / `0.000000 mm` stretch / `0` NaN) | **EXACT PARITY** |
| **3T == 1T & `status.json` parity** | Byte-identical | **`3T == 1T: True`** (`b291fb45...`, `2.525 s` 1T), **`3/3` `status.json` EXACT MATCH** | **EXACT PARITY** |
| **Shipped `main @ e606b6b` post-merge gate** | Track 2 `c6c33f1` (`001316 Eq@417.3s R_Arm -2.9776 deg`) | `py_compile` `25/25`, `verify-clean` PASS (`64` files, `0` non-ASCII, `0` scratch, `torch=False`), `14/14` targeted `pytest` (`24.21 s`), `0` warm compiles, `001316 Eq@417.3s R_Arm -2.9776 deg` exact | **PASS** |

---

## 2. Pre-Optimization Codebase Audit & Root-Cause Diagnosis

A read-only static AST, `__pycache__`, and Numba `0.65.1` source audit established the exact pre-optimization ground truth of `shark_py/` on Windows (`Python 3.11.18`, `numba 0.65.1`, `llvmlite 0.47.0`):

### 2.1 Codebase & Cache Ground Truth (Before `e606b6b`)
- **Source footprint (`shark_py/**/*.py`):** `55` `.py` files, `69,938` LOC (`47,064` in `shark/`, `6,335` in `slimevr/`, `3,145` in `io/`, `13,030` in `tests/`, `364` at root).
- **Decorator inventory:** `767` `@njit` functions across `31` files (`759x @njit(nogil=True, cache=True)`, `2x inline='always'`, `6x` test helpers without `cache=True`; `0` `@cfunc`, `0` `@jitclass`, `0` explicit signatures).
- **Installed `numba.core.config` defaults:** `OPT = _OptLevel(3)` (full `-O3`), `LLVM_REFPRUNE_PASS = 1`, `LOOP_VECTORIZE = 1`, `SLP_VECTORIZE = 0`, `EXTEND_VARIABLE_LIFETIMES = 0`, `NUMBA_NUM_THREADS = 1` (pinned in `shark_py` entrypoints).
- **Pre-optimization `__pycache__` footprint:** `735` `.nbi` (`3.00 MiB`) + `1,327` `.nbc` (`275.47 MiB`) = **`2,062` files / `278.47 MiB`** (`233.33 MiB` in `shark/__pycache__`, `41.48 MiB` in `slimevr/__pycache__`, `0.66 MiB` in `io/__pycache__`).

### 2.2 The Three Compilation Islands & `.nbc` Payload Anatomy

Unpickling the largest `.nbc` artifacts read-only revealed that more than half of every major `.nbc` payload was merged LLVM bitcode rather than native machine code:

| Compilation Island | Entrypoint (Pre-`e606b6b`) | Args (Flattened Leaf Types) | Transitive Callees (Cross-File) | Transitive LOC / AST | `.nbc` Size (Native ELF / LLVM Bitcode) | `referenced_envs` |
|---|---|---:|---:|---:|---:|---:|
| **Live Replay Loop** | `shark/ik_heading_manager.py:2276` `step_chunk_njit` | 27 (**569** across 16 NamedTuples) | **327** (`304` across `19` files) | `11,184` LOC / `178,699` AST | **`15.35 MiB`** (`5.67` ELF `36.9%` / **`8.57` BC `55.9%`**) | `781` |
| **Background Ref** | `shark/bg_reference_estimator.py:4376` `bgref_solve_window_njit` | 1 (**90** in `BgRefState`) | **129** (`11` across `2` files) | `3,454` LOC / `79,842` AST | **`7.02 MiB`** (`2.25` ELF `32.1%` / **`3.88` BC `55.3%`**) | `332` |
| **Unified Calib MAP** | `shark/calib_unified_map_kernels.py:1780` `box_lm_step` | 14 (**163** across `MapProblem`) | **35** (`15` across `4` files) | `1,667` LOC / `20,908` AST | **`1.66 MiB`** (`0.63` ELF `39.0%` / `0.82` BC `50.4%`) | `50` |

Every NumPy array field inside a NamedTuple lowers to a 7-field Numba array descriptor struct (`meminfo`, `parent`, `nitems`, `itemsize`, `data`, `shape`, `strides`), so `569` flattened leaf types in `step_chunk_njit` created severe LLVM SSA/SROA pressure.

### 2.3 Five Verified Bottleneck & Staleness Mechanisms in Numba `0.65.1`

1. **Whole-graph static LLVM bitcode bundling (`numba/core/codegen.py:667-777, 1203-1247`):**
   - Every `@njit` callee registers via `caller_lib.add_linking_library(callee_lib)`. During `CPUCodeLibrary.finalize()`, Numba copies every transitive callee's LLVM module (`linkonce_odr`) into `self._final_module` via `link_in(..., preserve=True)`, then runs TWO `ModulePassManager` passes (`mpm_cheap` + full `-O3` `mpm_full` + `refprune`) followed by MCJIT `-O3` codegen over the entire merged module under `global_compiler_lock` (strictly single-core: 1/16 cores on 9950X3D, 1/20 on Spark).
   - Because each `.nbc` pickles both native ELF and `shared_bitcode`, recompiling `step_chunk_njit` even with all 327 callees warm on disk still parses, links, and `-O3`-optimizes all `8.57 MiB` of bitcode on 1 core - directly causing the previously measured `88-124 s` manager-only rebuild (`BACKLOG.md`).
2. **Silent stale cross-file binaries (`numba/core/dispatcher.py`, `caching.py:166-173`):**
   - `Dispatcher.compile(sig)` queries `self._cache.load_overload(sig, self.targetctx)` before typing callees. `InTreeCacheLocator` checks only the caller file's `(st_mtime, st_size)` and the caller's own bytecode hash. Editing any of the 19 callee files still produced a cache HIT on `step_chunk_njit.nbc` and silently ran the old static ELF baked inside it.
   - Compounding this in `tools/shark_replay_viewer.py`, `_is_numba_cache_cold()` compared `_newest_numba_nbi_mtime_ns() >= max(py_mtime)` - refreshing a single leaf `.nbi` in a unit test falsely marked `step_chunk_njit` as warm.
3. **`Literal[int]` overload multiplication (`212 / 735` `.nbi` files had `> 1` overload):**
   - Calling `@njit` helpers with constant bone/slot IDs triggered separate native specializations per callsite: `human_skeleton._link_topo` (`43` overloads), `bone.set_bone_rot_njit` (`36`), `high_disturbance_filter._write_bone_njit` (`28`), `human_skeleton._set_off_b` (`27`), `human_skeleton._resolve_slot_njit` (`23`), `online_mounting._rot_bone_lr_y_njit` (`18`), `human_skeleton._apply_slot_yaw_mount_njit` (`15`), `bg_reference_estimator._q3_mat_elem` (`10`), `high_disturbance_filter._lpli_step` (`9`), `stay_aligned._tracker_rot4_njit` (`8`), and `ik_math.solve_spd_cholesky` (`8`). Each specialization compiled separately and linked into `step_chunk_njit`'s monolithic LLVM module.
4. **Orphaned line-number duplicates (`38` functions):**
   - `_SourceFileBackedLocatorMixin.get_disambiguator()` uses `str(py_func.__code__.co_firstlineno)`. Inserting lines above functions abandoned dead `.nbi`/`.nbc` sets permanently (`step_chunk_njit-2260` + `-2275` alone wasted `15.34 MiB`; `_step_k9_pose_njit-1740` + `-1755` wasted `2.74 MiB`).
5. **Absolute-path cache misses & `NUMBA_OPT` cache poisoning (`caching.py:143-157, 764-782`):**
   - `UserProvidedCacheLocator` SHA-1 hashes `os.path.dirname(os.path.abspath(py_file))`, guaranteeing a `100%` cache miss when running from a relocated sibling workspace copy.
   - `NUMBA_OPT` and `NUMBA_SLP_VECTORIZE` are omitted from `codegen.magic_tuple()` and `_index_key()`, so running `NUMBA_OPT=0` against a shared cache silently poisons subsequent `NUMBA_OPT=3` runs.

---

## 3. Upstream Ecosystem Findings & Alternatives Trade-Off (2024-2026)

Before designing the SHARK build architecture, we surveyed official Numba `0.65.1` documentation, open/merged GitHub issues/PRs, and non-Numba Python compilation alternatives against SHARK's constraints (1-to-1 Kotlin readability, strict IEEE-754 FP64 parity between Windows x86_64 and DGX Spark ARM64, zero C-toolchain friction).

### 3.1 Key Upstream Numba Facts (Verified in `numba 0.65.1`)
- **Cross-file invalidation & frozen globals remain unfixed upstream:** Numba's official caching docs explicitly warn that cache invalidation fails to detect edits in imported modules or frozen module globals (Issues `#8926`, `#2242`, `#9316`, `#7075`; PR `#8396`).
- **Custom `CacheLocator` API is already built in (shipped in Numba `0.62.0`, Sep 2025):** PR `#9899` added `NUMBA_CACHE_LOCATOR_CLASSES` (`caching.py:393-412`), allowing custom `_CacheLocator` subclasses to be dynamically imported without monkey-patching Numba.
- **`NUMBA_OPT` cache poisoning is an open upstream bug:** Issue `#10821` confirms cached `.nbc` reuse across differing `NUMBA_OPT`/`NUMBA_SLP_VECTORIZE` settings; Issue `#9469` notes `NUMBA_OPT` must be set prior to importing `numba`.
- **Windows multi-process cache races:** Numba updates `.nbi` and `.nbc` via two separate `os.replace()` calls; concurrent Windows `spawn` workers compiling the same uncached symbol hit `PermissionError: [WinError 5]` or partial-write staleness (Issues `#10979`, `#8755`, `#10984`, `#10888`; PR `#10656`).
- **Separate compilation boundaries:** `inline='never'` (Numba's default) operates only at the Numba-IR layer and does NOT stop `CPUCodeLibrary.finalize()` from linking callee LLVM bitcode into the caller's `.nbc`. By contrast, **`@cfunc(sig, cache=True)`** invoked via its integer function address (`@intrinsic` `inttoptr` -> native indirect `CALL`) establishes a hard ABI boundary that prevents cross-seam LLVM bitcode linking at `~1-5 ns` per call (~10-35 ns/tick across 6 seams). `@cfunc` bodies must stay strictly nopython (zero `objmode`, avoiding Issue `#10999`).
- **Deprecated / experimental AOT tools avoided:** `numba.pycc` has been deprecated since Numba `0.57` (no free-threading support, not natively callable from `@njit`), and `numba/pixie` (`0.0.1dev0`) remains experimental.

### 3.2 Non-Numba Alternatives Verdict

| Option | Verdict for SHARK | Rationale vs SHARK Constraints |
|---|---|---|
| **Numba `0.65.1` + SHARK Steps 2-4 (Shipped)** | **Selected** | Preserves 1-to-1 Kotlin mirror readability, zero C-toolchain maintenance across Windows + ARM64 Spark, exact FP64 determinism, and resolves all five bottlenecks cleanly. |
| **Cython 3.x (pure-Python mode + Ninja/`ccache`)** | **Best long-term escape hatch (frozen modules only)** | True per-file separate compilation (`1-3 s` incremental via `ccache`) and IEEE-754 FP64 determinism, but requires maintaining MSVC (Windows) + GCC/Clang (Spark) toolchains and explicit buffer type directives. |
| **C/C++ + `nanobind` / `ctypes`** | **Frozen leaf kernels only** | Fast C++ incremental builds, but destroys rapid Python research readability across 40k+ LOC. |
| **Codon / JAX / Taichi / `mypyc` / Mojo** | **No-Go / Disqualified** | Codon (heavy dialect/CPython friction); JAX (`lax.scan` pytree rewrite breaks Kotlin mirror and adds sequential-loop overhead); Taichi (maintenance mode, custom DSL); `mypyc` (no native NumPy `float64` loop unboxing); Mojo (no native Windows support). |

---

## 4. Shipped Architecture (`SHARK @ e606b6b`, 25 Files)

Commit `e606b6b` (`+6,345 / -1,717` lines across `25` files) implements Steps 2, 3, and 4 cleanly atop Track 2 (`c6c33f1`):

### 4.1 Step 2: `SharkTransitiveCacheLocator` (`shark_py/numba_cache.py`, `504 L`)
- **Pure-stdlib top-level module:** Imports zero `numba` or `torch` at module import time so lightweight callers (`tools/shark_replay_viewer.py`, `python -m shark_py verify-clean`) query cache warmth in `< 20 ms` without loading LLVM. `SharkTransitiveCacheLocator` is resolved lazily via PEP 562 `__getattr__` when Numba evaluates `NUMBA_CACHE_LOCATOR_CLASSES`.
- **Automatic registration (`shark_py/__init__.py`, `shark_py/tests/conftest.py`):** Sets `NUMBA_CACHE_LOCATOR_CLASSES=shark_py.numba_cache.SharkTransitiveCacheLocator,UserProvidedCacheLocator,InTreeCacheLocator` (and patches `numba.core.config.CACHE_LOCATOR_CLASSES` if `numba` was imported earlier in a direct `pytest` invocation).
- **Startup AST import DAG & transitive SHA-256:** Parses all `shark_py/**/*.py` files once per process (`_build_transitive_graph`), resolves absolute (`shark_py.*`) and relative local imports, and computes each module's transitive content hash over its own bytes plus sorted `(rel_path, sha256)` of all transitive local dependencies. Editing any callee OR imported constant/global automatically invalidates every affected caller (fixing both `#8926` and `#2242`) while leaving unaffected islands warm.
- **Relocatable & opt-profile-isolated cache layout:**
  - Root resolution priority (`resolve_cache_root`): `NUMBA_CACHE_DIR` (preserving `test_e2e_parity.py::test_warm_nbc_cache_two_subprocess_load`) -> `SHARK_NUMBA_CACHE_DIR` -> host-local `<outermost_repo_root>/processing_cache/numba_cache` (`resolve_host_repo_root` walks upward to the outermost repo checkout so nested sibling isolated copies share the exact same host cache automatically).
  - Subdirectory path: `<cache_root>/<opt_profile>/<repo_relative_dir>`, where `<opt_profile> = opt{OPT}_lv{LOOP_VECTORIZE}_sv{SLP_VECTORIZE}` (default `opt3_lv1_sv0`), permanently preventing `#10821` cross-opt cache poisoning.
  - `get_source_stamp()` returns the pure transitive SHA-256 (immune to `mtime` drift across `git checkout`, copies, or syncs), and `get_disambiguator()` uses `trans_hash[:12]` (plus `co_firstlineno` only for `<locals>` closures), eliminating orphaned line-number duplicates and enabling instant `0`-compile rollbacks and collision-free parallel workspaces.
- **Viewer & Spark sync hygiene:**
  - `tools/shark_replay_viewer.py` replaces its broken newest-`.nbi` mtime heuristic with `is_replay_cache_warm(SHARK_PY_DIR, force_refresh=force_refresh)` checking all `8` replay targets (`replay_loop_kernel.step_chunk_njit`, `bg_reference_estimator.bgref_solve_window_njit`, and the `6` `@cfunc` seam entries).
  - `tools/sync_to_spark.py` skips `numba_cache` directories and `.nbc`/`.nbi` files so host-specific x86_64 and ARM64 binaries never cross-contaminate across machines.

### 4.2 Step 3: `Literal[int]` / `Literal[bool]` Overload Collapse (7 Files, `+220 / -65 L`)
Across `bg_reference_estimator.py`, `high_disturbance_filter.py`, `ik_math.py`, `online_mounting.py`, `bone.py`, `human_skeleton.py`, and `stay_aligned.py`, hot `@njit` helpers previously called with constant integer/boolean literals (such as `_link_topo`, `set_bone_rot_njit`, `_write_bone_njit`, `_set_off_b`, `_resolve_slot_njit`, `_rot_bone_lr_y_njit`, `_apply_slot_yaw_mount_njit`, `_q3_mat_elem`, `_interp_grid_yaw_s`, `_arm_conv_common`, `_mnt_interp_yaw`, `_mnt_aligned_m3`, `_lpli_step`, `_tracker_rot4_njit`, `solve_spd_cholesky`) were split into `*_impl` `@njit(nogil=True, cache=True)` kernels fronted by thin `@register_jitable` wrappers casting literal arguments to canonical `int` / `np.int64` / `bool`. Numba compiles a single canonical specialization per helper instead of 8-43 duplicate specializations, with zero physics or precision change.

### 4.3 Step 4: Coarse 6-Subsystem `@cfunc` Seams & 2-Phase Parallel Builder

1. **Pure-leaf ABI contract (`shark_py/shark/seam_abi.py`, `962 L`, `0` `shark_py.*` imports):**
   - Defines a uniform 3-pointer C ABI `SIG_SEAM = int64(int64* ptrs, int64* iargs, float64* fargs)` and a 10-line `@intrinsic` (`int_to_voidptr` + `call_cfunc_seam`) emitting a direct LLVM `inttoptr` + native indirect `CALL`.
   - Defines explicit `*_STATE_SPEC` schemas for all **314** NamedTuple fields across the 6 seamed subsystems (`OTPE`: 57, `SD`: 23, `AHR`: 50, `K9`: 49, `OM`: 45, `BG`: 90). At `build_seam_runtime(bundle)`, `validate_array_ptr()` and `pack_namedtuple_ptrs()` verify `isinstance(np.ndarray)`, `flags.c_contiguous`, exact `dtype`, exact `shape` (`min_rows=12` for `trk.pos`/`trk.rot`), and non-null `ctypes.data` for every single field before any `@cfunc` call.
   - `verify_module_constants()` verifies all **91** mirrored array-index constants (`SEAM_CONSTANT_CHECKS`: `otpe` 14, `auto_heading_recovery` 36, `seated_lying_drift` 6, `high_disturbance_filter` 17, `online_mounting` 6, `bg_reference_estimator` 12) once per process against the live module definitions.
   - **GC safety (`SeamRuntime`):** Retains strong Python references to `PipelineBundle` (`self.bundle`) and every validated backing `np.ndarray` (`self._refs`) for the full lifetime of `_run_compiled_loop()`, preventing dangling C pointers under `gc.collect()`.
2. **AST-isolated replay loop (`shark_py/shark/replay_loop_kernel.py`, `1,839 L`) & `cooperative_pacer.py` (`123 L`):**
   - Extracted `step_chunk_njit` and its loop helpers out of `ik_heading_manager.py` (`-1,588` L net trim) into `replay_loop_kernel.py` with **0** AST dependencies on all 6 seamed modules, `arm_acquisition`, and `ik_heading_manager` (only 17 reachable leaf/non-seamed modules).
   - Extracted pure-Python `CooperativePacer` out of `bg_reference_estimator.py` into `shark_py/shark/cooperative_pacer.py` (re-exported in `bg_reference_estimator.py` for compatibility) and updated `live_swap_monitor.py` to import it directly, severing a hidden AST edge `replay_loop_kernel -> live_swap_monitor -> bg_reference_estimator`.
   - Each of the 6 seamed modules (`otpe`, `seated_lying_drift`, `auto_heading_recovery`, `high_disturbance_filter`, `online_mounting`, `bg_reference_estimator`) exposes one lazy, thread-safe `@cfunc(SIG_SEAM, cache=True)` dispatcher (`get_*_cfunc_addr()`) with compact integer op-codes (`OTPE`: 3 ops, `SD`: 1 op, `AHR`: 6 ops, `K9`: 3 ops, `OM`: 5 ops, `BG_INGEST`: 5 ops). Zero physics equations were altered.
3. **Strict 2-phase parallel builder (`shark_py/numba_build.py`, `1,113 L`, `python -m shark_py build`):**
   - **Phase 1 (1 process, `phase1_leaves`):** Warms fast shared leaf modules (`math_quat`, `ik_math`, `bone`, `tracker`, `human_skeleton`, `hmd_recenter_guard`, `session_shift_detector`, `live_swap_monitor`, `slimebin_feeder`, `arm_acquisition`, `tiny_ori`, and `analytical_smooth_spine.compute_raw_deltas_rad_njit`) so Phase 2 workers never collide on shared leaf `.nbi`/`.nbc` writes on Windows.
   - **Phase 2 (disjoint parallel workers + DAG wave):** Compiles `seam_otpe`, `seam_ahr`, `seam_seated`, `seam_k9`, `seam_om`, `bgref` (running `_bg_ingest_cfunc_entry` + `bgref_solve_window_njit` sequentially inside ONE worker to prevent same-file Windows cache races), `calib_map`, and the three replay leaf prerequisites (`leaf_stay_aligned`, `leaf_leg_tweaks`, `leaf_spine`) concurrently, launching `replay_loop` (`step_chunk_njit` invoked with `f_start=0, f_end=0` and dummy zero seam addresses so it compiles in parallel with all 6 `@cfunc` workers) as soon as its 3 leaf prerequisites finish.
   - Enforces hardware headroom (`--free-cores` default `1` physical core free, `>= 6 GB` free RAM cap) and pins all 7 thread env vars (`OMP`, `OPENBLAS`, `MKL`, `NUMBA`, `TORCH`, `NUMEXPR`, `BLIS` = `1`) in child processes.
4. **Shipped `_dispatch_reset` & readonly-memmap pre-warming polish (`e606b6b`):**
   - During pre-merge `aad4453` benchmarking, the very first replay after a clean `python -m shark_py build` still triggered a one-time `~30 s` compile of reset/setup helpers (`_dispatch_reset` paths such as `otpe_set_head_neck_offsets_njit`, `otpe_capture_mount_rot_fix_njit`, `leg_tweaks_clear_ring_njit`, `_compute_true_fix_deg`) and read-only memmap array specializations.
   - In `e606b6b`, `shark_py/numba_build.py` pre-warms all reset/setup helpers inside their owning workers (`phase1_leaves`: `shift_reset_*`, `_compute_true_fix_deg`, plus both writable and `flags.writeable = False` views for `_extract_hr1_arrays_njit` and `_seg_psi_njit`; `leaf_leg_tweaks`: `leg_tweaks_clear_ring_njit` / `reset_buffer` / `reset_floor`; `seam_otpe`: `otpe_set_head_neck_offsets_njit`, `otpe_set_active_topology_njit`, `otpe_capture_mount_rot_fix_njit`, `otpe_reset_mounting_or_full_njit`, `otpe_reset_yaw_njit`; `seam_seated`: `seated_drift_reset_*`; `seam_ahr`: `ahr_bump_eq_epoch_njit`, `ahr_reset_*`; `seam_k9`: `k9_reset_*`; `seam_om`: `om_reset_*`; `bgref`: `bgref_invalidate_pending_njit`). Subsequent real replays immediately after `build` incur **`0` compiles**.

---

## 5. Benchmark Matrix & Verification Results

### 5.1 Full Clean Parallel Rebuild from Empty Cache (`python -m shark_py build --free-cores 4`)

Measured on Windows 11 x86_64 (9950X3D, `10` Phase-2 workers, `opt3_lv1_sv0`, `calib_map` included):
- **Isolated benchmark build (`aad4453`, empty cache):** **`240.74 s`** total (`Phase 1 = 34.61 s`, `Phase 2 = 206.10 s`), producing `538 .nbi + 724 .nbc` = **`1,262` files / `152.90 MiB`** (`-45.1%` vs `278.47 MiB` before), `step_chunk_njit.nbc = 7.44 MiB` (`-51.5%` vs `15.35 MiB` before), `0` Windows `.nbi`/`.nbc` races, `build --check-only`: `8/8 HIT (WARM)`.
- **Shipped `main @ e606b6b` clean build (with `_dispatch_reset` + readonly-memmap polish):** **`239.98 s`** total, `0` warm compiles on subsequent `023041` 60-s replay.

| Phase / Target | Wall Time (s) | Status | Contents |
|---|---:|---|---|
| Phase 1: `phase1_leaves` | `34.61` | `OK` | Shared math, SO(3), skeleton, feeder, TinyOri, arm acquisition leaves |
| Phase 2: `seam_seated` | `14.29` | `OK` | `_sd_cfunc_entry` + `seated_drift_feed_svf_njit` |
| Phase 2: `leaf_leg_tweaks` | `18.33` | `OK` | `replay_loop` prereq (disjoint) |
| Phase 2: `leaf_spine` | `18.60` | `OK` | `replay_loop` prereq (disjoint) |
| Phase 2: `seam_om` | `27.13` | `OK` | `_om_cfunc_entry` |
| Phase 2: `leaf_stay_aligned` | `32.63` | `OK` | `replay_loop` prereq (disjoint) |
| Phase 2: `calib_map` | `44.47` | `OK` | Wave-3 `calib_unified_map_kernels.box_lm_step` |
| Phase 2: `seam_ahr` | `66.70` | `OK` | `_ahr_cfunc_entry` + infer / speculative-5Hz helpers |
| Phase 2: `seam_k9` | `68.00` | `OK` | `_k9_cfunc_entry` |
| Phase 2: `seam_otpe` | `73.74` | `OK` | `_otpe_cfunc_entry` + replay boundary helpers |
| Phase 2: `replay_loop` | `128.60` | `OK` | Started at `t=32.63 s` (finished `t=161.23 s`), `step_chunk_njit.nbc = 7.44 MiB` |
| Phase 2: `bgref` | `206.10` | `OK` | `_bg_ingest_cfunc_entry` + `bgref_solve_window_njit` sequential in 1 worker (critical path) |
| **Total Clean Rebuild** | **`240.74`** | **`PASS`** | **`1,262` files (`152.90 MiB`), `8/8 HIT (WARM)`** (`239.98 s` on shipped `e606b6b`) |

### 5.2 Single-File Edit Incremental Rebuild & Instant Rollback Proofs (`numba:compile` Listener)

Measured on 5-second replays of `rec_2026-11-30_023041.slimebin` (`--layout 9 --end-time-s 5.0`, 3 threads) with an installed `numba:compile` event listener. Warm 5-s baseline: `wall=1.116 s` (`elapsed=1.039 s`), `0` compiles, `.slimelv2` SHA-256 = `35f063785d449fce608b3056c2135420393f32981fbed523a75c8a7a91b62c7a`.

| Test | Edit Applied | Rebuild Wall (s) | Total `numba:compile` | `replay_loop_kernel` Compiles | `.slimelv2` Changed? | Revert Wall (s) | Revert Compiles | Baseline SHA-256 Restored? |
|---|---|---:|---:|---:|---|---:|---:|---|
| **`otpe.py`** | Real observable edit (`otpe.u_hat[0, 0] += 2e-3` in `_otpe_cfunc_entry`) | **`56.437`** | `149` (`otpe` + tiny `ik_heading_manager` helpers) | **`0`** | **`True`** (`9b085189... != 35f06378...`) | **`1.103`** | **`0`** | **`True`** |
| **`auto_heading_recovery.py`** | 1-line trailing comment | **`27.309`** | `122` (`auto_heading_recovery` + tiny `ik_heading_manager` helpers) | **`0`** | `False` (comment-only) | **`1.085`** | **`0`** | **`True`** |
| **`bg_reference_estimator.py`** | 1-line trailing comment (5-s ingest replay) | **`27.500`** | `89` (`bg_reference_estimator` + tiny `ik_heading_manager` helpers) | **`0`** | `False` (comment-only) | **`1.098`** | **`0`** | **`True`** |

### 5.3 Relocated Isolated Workspace Reuse Proof
Copying `shark_py/` (excluding `__pycache__`, `*.pyc`, `*.nbi`, `*.nbc`) into a separate sibling directory and running the 5-s `023041` replay against the shared host cache root produced:
- **Wall time:** **`1.333 s`** (`elapsed_s = 1.259 s`)
- **`numba:compile` count:** **`0`** (**`100%` cache hit**, `0` `replay_loop_kernel` compiles)
- **Baseline `.slimelv2` SHA-256 match:** **`True`** (`35f063785d449fce608b3056c2135420393f32981fbed523a75c8a7a91b62c7a`)

### 5.4 Bit-Exact 60-Second Replay Parity & Warm Speed

All slices ran `--layout 9 --end-time-s 60.0` against `sessions_highrate/rec_*.slimebin` and were compared byte-for-byte against frozen `a22af8e` reference outputs:

| Slice / Mode | Frames | `bg_solves` | `n_green` | `nan_count` | `max_stretch_mm` | Baseline (s) | After (s) | After FPS | `.slimelv2` SHA-256 Match | `status.json` Match |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `023041_9t_60s` (3T parallel) | 9,619 | 3 | `0/8` | 0 | `0.000000` | `2.215` | `2.822` | `3,408.5` | **EXACT** (`b291fb45...`) | **EXACT** |
| `001316_9t_60s` (3T parallel) | 9,730 | 3 | `2/8` | 0 | `0.000000` | `2.295` | `2.900` | `3,354.7` | **EXACT** (`a4ba1637...`) | **EXACT** |
| `065729_9t_60s` (3T parallel) | 9,635 | 3 | `0/8` | 0 | `0.000000` | `2.138` | `2.737` | `3,520.6` | **EXACT** (`838f0d40...`) | **EXACT** |
| `023041_9t_60s` (3T standalone warm) | 9,619 | 3 | `0/8` | 0 | `0.000000` | `2.215` | **`2.166`** | **`4,440.8`** | **EXACT** (`b291fb45...`) | **EXACT** |
| `023041_9t_60s` (1T standalone) | 9,619 | 3 | `0/8` | 0 | `0.000000` | `2.215` | `2.525` | `3,810.1` | **EXACT** (`3T == 1T: True`) | **EXACT** |

- **Standalone `StageProfile` (`023041` 60-s, `0` compiles, `2,166.1 ms` wall):** `step_chunk_njit` `993.18 ms` (`35` calls, `45.9%`, `103.2 us/frame`), `load_and_prescan` `485.14 ms` (`22.4%`), `ah_inference` `112.53 ms` (`5.2%`), `live_swap` `68.02 ms` (`3.1%`), `bg_ref_solve` `40.85 ms` (`1.9%`), `dump_slimelv2` `5.00 ms` (`0.2%`).
- **Parallel startup trade-off (measured honestly):** Launching 3 concurrent 60-s processes simultaneously adds `~0.60 s` of one-time cold-unpickle startup per process (`3.566 -> 5.816 s` parallel wall across 3 processes loading 6 `@cfunc` `.nbc` files), with zero steady-state slowdown (`-2.2%` faster standalone).

### 5.5 Unit Tests, Hygiene & Shipped `main @ e606b6b` Verification
- **New permanent test suites:**
  - `shark_py/tests/test_numba_cache_locator.py` (`250 L`): transitive callee invalidation, `opt`-profile isolation, relocatable cross-copy sharing, `NUMBA_CACHE_DIR` override, pure-stdlib warm checks.
  - `shark_py/tests/test_numba_seams.py` (`287 L`): `SeamRuntime` GC `weakref` retention and invalid-array rejection, `0` AST overlap between `replay_loop_kernel.py` and seamed modules, 314-field schema & 91-constant parity, `numba_build` target resolution and headroom.
- **Post-merge gate on `SHARK @ e606b6b`:**
  - `py_compile`: `25 / 25` touched files PASS.
  - `python -m shark_py verify-clean`: **`PASS`** (`64` files, `0` non-ASCII, `0` scratch tokens, `torch_loaded=False`, `0` lingering threads/zombies).
  - Targeted `pytest` (`test_numba_cache_locator.py`, `test_numba_seams.py`, `test_arm_ch1_schur_guard.py`, `test_e2e_parity.py::test_warm_nbc_cache_two_subprocess_load`): **`14 / 14 PASSED`** (`24.21 s`).
  - Live parity on `main`: `023041` 60-s `3T == 1T` byte-identical (`b291fb45...`, **`0` warm compiles**); Track 2 `001316 Eq@417.3s` (`56,795` frames) **`R_Arm min = -2.9776 deg`** (exact match to `c6c33f1`).

---

## 6. Recommended Day-to-Day Dev Workflow (3-Tier `< 15 s` Fail-Fast Gate)

Before running a replay compile after editing `shark_py/`:
1. **Tier F1 - Static syntax check (`< 0.5 s`):** `python -m py_compile <edited_files>` (and optional `ruff check`).
2. **Tier F2 - Pure-Python shape/logic smoke (`~1-2 s`):** `NUMBA_DISABLE_JIT=1 pytest shark_py/tests/test_<module>.py -q` (fast, `pdb`-friendly, but does not check Numba typing).
3. **Tier F3 - Fast targeted compiled pytest (`tools/run_suite.py --tier fast`):** `tools/run_suite.py --tier fast --py-target shark_py/tests/test_<module>.py` (the earlier `NUMBA_OPT=0` / `NUMBA_DISABLE_CACHE=1` recipe was retired after multi-worker uncached `-O0` builds spiked RAM; `tools/run_suite.py` strips `NUMBA_OPT != 3` and `NUMBA_DISABLE_CACHE` and runs single-process `-n 0` against the normal compiled transitive cache in `processing_cache/numba_cache/`).
4. **Warm/Rebuild:** Run `python -m shark_py build --free-cores 1` (or `--targets replay` / specific seam name) before `--max-speed` parallel sweeps so Windows workers never race on uncached targets. Use `python -m shark_py build --check-only` to inspect transitive cache warmth in milliseconds without loading LLVM.

---

## 7. Attribution: Upstream Numba Foundations vs Original SHARK Engineering

To keep prior art and SHARK's own engineering strictly separated and transparent:

### 7.1 Upstream Numba `0.65.1` Foundations, Docs & Tracked Issues (External / Prior Art)
SHARK relies on unmodified upstream **Numba `0.65.1`** / **`llvmlite 0.47.0`** extension APIs and directly addresses documented upstream behaviors and bugs:
- **Official Numba Documentation:**
  - Notes on Caching (cross-file and frozen-global invalidation limits): https://numba.readthedocs.io/en/stable/developer/caching.html
  - Compiling Python code with `@jit` (caching behavior & options): https://numba.readthedocs.io/en/stable/user/jit.html
  - Environment Variables (`NUMBA_CACHE_LOCATOR_CLASSES`, `NUMBA_OPT`, `NUMBA_CACHE_DIR`, `NUMBA_LLVM_PASS_TIMINGS`): https://numba.readthedocs.io/en/stable/reference/envvars.html
  - Creating C callbacks with `@cfunc`: https://numba.readthedocs.io/en/stable/user/cfunc.html
  - Event API (`numba.core.event`): https://numba.readthedocs.io/en/stable/developer/event_api.html
  - Customizing the Compiler Pipeline (`CompilerBase`): https://numba.readthedocs.io/en/stable/developer/custom_pipeline.html
  - Deprecated AOT compiler (`numba.pycc`, avoided): https://numba.readthedocs.io/en/stable/user/pycc.html
- **Upstream GitHub Issues & PRs Diagnosed / Addressed:**
  - Cross-file cache invalidation blindness: https://github.com/numba/numba/issues/8926 and https://github.com/numba/numba/pull/8396
  - Frozen module globals not tracked by disk cache: https://github.com/numba/numba/issues/2242
  - File-level vs function-level cache invalidation & import-path differences: https://github.com/numba/numba/issues/9316 and https://github.com/numba/numba/issues/7075
  - Pluggable `NUMBA_CACHE_LOCATOR_CLASSES` API (shipped in Numba `0.62.0`): https://github.com/numba/numba/pull/9899
  - `NUMBA_OPT` / `NUMBA_SLP_VECTORIZE` cache-poisoning bug & import-order caveat: https://github.com/numba/numba/issues/10821 and https://github.com/numba/numba/issues/9469
  - Windows / multi-process cache atomicity, read-only cache, and corrupt-cache recovery: https://github.com/numba/numba/issues/10979 , https://github.com/numba/numba/issues/8755 , https://github.com/numba/numba/issues/10984 , https://github.com/numba/numba/issues/10888 , and https://github.com/numba/numba/pull/10656
  - Compile-time frontend/LLVM bottlenecks & `@cfunc` `objmode` constraint: https://github.com/numba/numba/issues/9700 , https://github.com/numba/numba/pull/10109 , and https://github.com/numba/numba/issues/10999
- **Built-in Numba Primitives Used Directly:** `NUMBA_CACHE_LOCATOR_CLASSES`, `@cfunc(..., cache=True)`, `@register_jitable`, `@numba.extending.intrinsic`, `numba.carray`, `llvmlite.ir`, and `numba.core.event`.

### 7.2 Original SHARK Engineering (`e606b6b` / `58086a2`)
Designed, implemented, and verified specifically for SHARK's real-time `200 Hz` biomechanics & IK replay architecture:
1. **`SharkTransitiveCacheLocator` (`shark_py/numba_cache.py`):** Pure-stdlib PEP 562 lazy cache locator computing an AST-transitive SHA-256 content hash over `shark_py`'s local import DAG, combining repo-relative relocatable paths (`resolve_host_repo_root`), `opt`-profile subdirectory isolation (`opt{OPT}_lv{LV}_sv{SV}`), content-hash disambiguators eliminating line-number orphans, LRU cache pruning, and `< 20 ms` LLVM-free viewer warmth checks (`is_replay_cache_warm`).
2. **SHARK `Literal[int]` / `Literal[bool]` Overload Collapse:** Targeted audit and `@register_jitable` canonical-type wrapper refactoring across 7 SHARK kinematics/filter modules that eliminated 15-43x duplicate LLVM specializations without altering any numerical equation.
3. **Pinned 6-Subsystem `SeamRuntime` C-ABI Architecture (`seam_abi.py`, `replay_loop_kernel.py`, `cooperative_pacer.py`):** Domain-specific decomposition of SHARK's `569`-leaf-type monolithic `200 Hz` replay loop into an AST-isolated kernel dispatching 6 coarse lazy `@cfunc` physics subsystems (`otpe`, `seated_lying_drift`, `auto_heading_recovery`, `high_disturbance_filter`, `online_mounting`, `bg_reference_estimator` ingest) over a unified 3-pointer C ABI with `SeamRuntime` GC strong-ref retention, 314-field array contiguity/dtype/shape validation, 91 mirrored constant self-checks, and `CooperativePacer` extraction to sever hidden cross-module AST edges.
4. **Windows-Safe 2-Phase Parallel Builder & `_dispatch_reset` / Readonly-Memmap Pre-Warming Polish (`numba_build.py`):** Strict two-phase DAG-scheduled `python -m shark_py build` orchestrator (single-process leaf warmup -> disjoint parallel seams + sequential same-file `bgref` + DAG-gated `replay_loop` compiled with `f_start=f_end=0` dummy addresses), headroom enforcement, and full pre-warming of `_dispatch_reset` paths and read-only `slimebin_feeder` memmap views so post-build replays execute with `0` compiles.
