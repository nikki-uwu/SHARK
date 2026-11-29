# DGX Spark (GB10) Offload Feasibility & Empirical Benchmark Report

Date: 2026-11-28
Scope: Pure research and empirical head-to-head benchmarking of SlimeVR IK/MoCap workloads on Nikki's DGX Spark (`spark-22bd`, via `$SPARK_HOST`) vs Windows workstation (`9950X3D` + RTX 5090 + 64 GB RAM). Zero edits were made to `SlimeVR-Server/` or retained Windows docs.

---

## 1. Executive Verdict: **GO (Strong GO for Python Physics, Sweeps & GPU Batches; PARTIAL-GO for Java Etalon)**

Contrary to the typical assumption that desktop x86 (`9950X3D`) always crushes ARM64 on CPU physics, **DGX Spark GB10 empirically beat the Windows `9950X3D` across every single Python CPU physics workload** (both single-thread on Cortex-X925 and multi-worker) while matching **88% of `9950X3D` peak Java `EtalonReplayRunner` throughput** and unlocking **2,093 configs/min (34.9 cfg/s)** on 100,000-frame causal GPU parameter sweeps via PyTorch `CUDAGraph` with **~97.5 GiB free GPU/unified memory** (while keeping `speech-to-text` running 100% untouched).

| Workload | Windows `9950X3D` (Measured) | DGX Spark GB10 (Measured) | Winner / Verdict |
| :--- | :--- | :--- | :--- |
| **Java `EtalonReplayRunner`** (`105837`, 57 MB, 9T) | 1w: `7.54s` / Peak (`30w`): `54.04 runs/min` | 1w: `8.29s` / Peak (`16w` unpinned-18): `47.61 runs/min` | **GO - 88% speed, 2.6x more free RAM, full parity with `.meta.json`** |
| **`120 Hz` CMU SIL (`run_cmu_sil_check.py`)** | `--quick`: `2.88s`, `--full` (27): `10.71s`, `16w`: `1,177.9 clips/min` | `--quick`: `2.52s`, `--full` (27): `8.56s`, `18w`: `1,690.8 clips/min` | **GO - Spark 1.44x faster** |
| **`compare_live_vs_reference` (`105837`, 76,799 fr)** | 1w: `48.29s` (Py3.11) / `50.31s` (Py3.12), `16w`: `10.83 runs/min` | 1w (X925): `35.14s`, `10w` (X925): `15.53 runs/min` | **GO - Spark 1.43x faster** |
| **`K9_Final` Pure-Python Loop (`50,000` frames)** | 1w: `99.6 us/tick` (Py3.11) / `90.6 us/tick` (Py3.12), `30w`: `186.0 cfg/min` | 1w (X925): `68.2 us/tick`, `18w` work-steal: `212.3 cfg/min` | **GO - Spark 1.14x faster** (1.33x 1T!) |
| **GPU-Batched Causal Sweep (`100k` fr @ `200 Hz`)** | (Not tested on 5090; CPU `18t` on Spark ~`3.3 cfg/s`) | PyTorch `CUDAGraph` `B=2048` FP32: `58.71s` (`34.9 cfg/s` = `2,093 cfg/min`) | **STRONG GO** (~10x vs 18t PyTorch CPU, ~20x vs 18w Python!) |

**Primary strategic win:** Offloading long Python parameter sweeps, `offline_pose_reconstructor` batches, CMU SIL regressions, and GPU-batched tuning to Spark keeps Nikki's Windows `9950X3D` + RTX 5090 completely free for VR testing, SlimeVR live capture, and interactive work, with **109 GiB** RAM headroom and **2.9 TB** NVMe free on Spark.

---

## 2. Live System Inspection & Hardware Profile

### 2.1 Measured Hardware & Resource Headroom

| Dimension | DGX Spark (`spark-22bd`, `aarch64`) | Windows Host (`Nikki`, `AMD64`) |
| :--- | :--- | :--- |
| **CPU Topology** | 20 ARM64 cores (1 thread/core, no SMT): **10x Cortex-X925 @ 3900 MHz** (CPUs `5-9, 15-19`) + **10x Cortex-A725 @ 2808 MHz** (CPUs `0-4, 10-14`) | AMD Ryzen 9 9950X3D: **16 physical cores / 32 logical threads** (`4300 MHz` base) |
| **Memory** | **121 GiB** LPDDR5X unified (`273 GB/s` spec), **109 GiB available** (`12 GiB` used with speech active; CUDA reports `97.46 / 121.69 GiB` free) | **63.61 GB** DDR5 total (**41.47 GB free** idle before tests) |
| **GPU** | **NVIDIA GB10** (Blackwell `sm_121`, Driver `580.178.04`, CUDA `13.0`) | NVIDIA GeForce RTX 5090 (`32,607 MiB` VRAM, `29,840 MiB` free) |
| **Disk** | `/dev/nvme0n1p2`: `3.7 TB` total, `635 GB` used, **2.9 TB free** (`18%`) | Project on `E:` |
| **Java (`slimevr.jar`)** | System `/usr/bin/java` is OpenJDK `1.8.0_504` (fails on `slimevr.jar` class major v61 = Java 17); no `javac`. Portable **Temurin `17.0.21.1+2` aarch64** works cleanly inside project dir. | Temurin `17.0.21.1+2` in `SlimeVR-Server/.tooling/jdk/jdk-17.0.21.1+2` |
| **Python & CUDA** | System Python `3.12.3` (no `numpy`/`scipy`/`torch`, no `python3-dev` headers). Isolated `.venv` cleanly installed `numpy 2.4.2`, `scipy 1.17.1`, `torch 2.11.0+cu130` (`cuda=True`). | Anaconda `3.11.15` (`numpy 2.4.2`, `scipy 1.17.1`), conda `VR` `3.12.13` (`numpy 2.5.1`, `scipy 1.18.0`), `env-qwen` (`torch 2.11.0+cu128`) |
| **LAN Sync Speed** | Measured `scp` (`56.84 MB` `.slimebin`): **46.46 MB/s** (`1.22 s`) | Same |

### 2.2 Critical Services on Spark (Speech-to-Text Protection)

Live inspection of `docker ps`, `nvidia-smi`, `systemctl list-units`, and `sudo -l`:
- **NEVER TOUCH - Speech-to-Text Service:**
  - Docker container **`speech-to-text`** (`0d06ad7cb96f`, image `speech-to-text:qwen-v2`, Up 2 days healthy)
  - Port mapping: `0.0.0.0:8002->8000/tcp` (also never probe `8002` or `50617`)
  - Process: PID `58750`, `/opt/env-qwen/bin/python -B -m inference.worker --model-id qwen3-asr-1.7b` using **7,086 MiB** GPU memory
  - Compose dir: `/home/nikki/speech-to-text-server`
- **Other Active Benign Unit:**
  - `qwen38-dashboard.service` (Spark Cockpit on `127.0.0.1:30090`, negligible footprint)
- **LLM / DSH Units (Safe to Stop Before Heavy Compute):**
  - `qwen38-spark-ursu.service`, `qwen38-spark-ursu-proxy.service` (currently inactive/dead)
  - `qwen38-spark-velo.service`, `qwen38-spark-velo-proxy.service` (currently inactive/dead)
  - `qwen38-flash.service`, `qwen38-keepalive.service`, `qwen38-sglang.service`, `qwen38-image.service`, `opencode-web.service` (plus container `qwen38-fn-spark-fast`, exited)
  - All have exact `NOPASSWD` `sudo /usr/bin/systemctl stop ...` rules in `sudo -l`.

### 2.3 Existing Project Convention Check (`VQF_optimization` & `research_round2`)
- `VQF_optimization` uses `/home/nikki/VQF_optimization` with self-contained `scripts_spark_gb10/`, `environment/`, and `scratch workspace` scratch, leaving `>= 2` cores free (`max_workers=16` or `nproc - 2 = 18`).
- **Important Bug Found in `VQF_optimization` Affinity Pattern:** `sweep_worker.py` did `sorted(os.sched_getaffinity(0))[:count]`. On GB10, CPUs `0-4` and `10-14` are the slower **2.8 GHz Cortex-A725** cores while CPUs **`5-9, 15-19` are the 3.9 GHz Cortex-X925** cores (`1.8-2.0x` faster single-thread!). Always reserve 2 A725 cores (e.g. `0` and `10`) and run within mask **`taskset -c 1-9,11-19`** (or assign X925 IDs `5,6,7,8,9,15,16,17,18,19` first!).
- `/home/nikki/Inverse Kinematic Heading Recovery/research_round2/spark/` already exists (`96 MB`, from Nov 22) and was left completely untouched; all benchmark scratch was placed strictly inside `remote scratch directory` (`5.0 GB` total including isolated `jdk17/` + `.venv/` with PyTorch cu130).

---

## 3. Architectural Literature vs Reality on GB10

Web research + live testing highlighted 4 platform-specific traits of GB10 (`aarch64` + Blackwell `sm_121` + `273 GB/s` unified LPDDR5X):
1. **Asymmetric 10P + 10E Big.LITTLE (`X925 @ 3.9 GHz` vs `A725 @ 2.8 GHz`):** Measured **`1.81x`** gap on Python `K9_Py` (`68.2` vs `123.2 us/tick`) and **`1.96x`** gap on single-core Java (`13.38s` vs `26.26s`). Fixed synchronous waves of `16-18` pinned workers stall on the slowest A725 worker; dynamic work-stealing queues or pinning synchronous small batches strictly to the 10 X925 cores avoids stragglers.
2. **273 GB/s Unified Memory Bandwidth Ceiling:** GPU + CPU share one `273 GB/s` pool. Memory-heavy vectorized tensor ops (`VecSO3` writing intermediate `(B, 10000, 9, 3, 3)` tensors) saturate at `219 cfg/s` (`2.45x` over 18t CPU). Compute-dense, small-state causal filters (`CUDAGraph`) fit state in GPU L2 cache and jump to **`34.9 cfg/s`** (~10x-20x speedup)!
3. **`sm_121` Ecosystem Status:** `torch==2.11.0+cu130` (`manylinux_2_28_aarch64`) installs cleanly via `pip` with CUDA 13.0 active out of the box (`cuda=True`). However, `torch.compile`/Inductor/Triton requires `python3-dev` (`Python.h` is missing in stock `/usr/include/python3.12/`), whereas `torch.cuda.CUDAGraph` works with zero system packages.
4. **Java 17 Bytecode:** `dist/slimevr.jar` targets class major version `61` (Java 17). System OpenJDK 8 fails; portable Temurin JDK 17 ARM64 executes `EtalonReplayRunner` cleanly.

---

## 4. Empirical Head-to-Head Benchmark Results

### 4(a). Headless Java `dist/slimevr.jar` / `EtalonReplayRunner`
Target: `rec_2026-11-23_105837.slimebin` (`56.84 MB`, `76,799` frames, `--layout 9 --stride 1`, OpenJDK `17.0.21.1+2` on both hosts).

| Mode / Workers | Windows `9950X3D` (`java_win_results.json`) | Spark GB10 Unpinned 18-core Mask (`taskset -c 1-9,11-19`) | Spark GB10 Single-Core Pinned (`--pin-pcores`) |
| :--- | :--- | :--- | :--- |
| Compile `EtalonReplayRunner.java` | `0.96 s` | `0.82 s` | `0.78 s` |
| Single Run (cold / warm median) | `7.51 s` / **`7.54 s`** | `8.35 s` / **`8.29 s`** (`561-568 MB` RSS) | X925 (`cpu5`): `13.38s` / A725 (`cpu0`): `26.26s` |
| Parallel `nw = 1` | `7.10 s` (`8.45 runs/min`) | `8.47 s` (`7.08 runs/min`) | `13.72 s` (`4.37 runs/min`, `288 MB` RSS) |
| Parallel `nw = 4` | `8.28 s` (`29.00 runs/min`) | `9.34 s` (`25.71 runs/min`) | `15.59 s` (`15.39 runs/min`) |
| Parallel `nw = 8` | `10.44 s` (`45.99 runs/min`) | `11.64 s` (`41.25 runs/min`) | `16.68 s` (`28.79 runs/min`) |
| Parallel `nw = 10` | - | `13.71 s` (`43.76 runs/min`) | `16.20 s` (`37.03 runs/min`) |
| Parallel `nw = 16` | `18.28 s` (`52.51 runs/min`) | **`20.16 s` (`47.61 runs/min`, `579 MB` max RSS)** | `31.44 s` (`30.54 runs/min`) |
| Parallel `nw = 18` | - | `23.11 s` (`46.72 runs/min`, `590 MB` max RSS) | `31.42 s` (`34.38 runs/min`) |
| Parallel `nw = 24` / `30` | `27.14 s` (`53.06`) / **`33.31 s` (`54.04 runs/min`)** | (N/A - max 18 cores) | (N/A) |

**Key Java Findings:**
1. **Do NOT pin JVM workers to 1 core each on Spark!** JVM spawns G1GC and C1/C2 JIT compiler threads; pinning a JVM process to 1 core slowed single runs from `8.29 s` to `13.72 s`. Letting workers float inside `taskset -c 1-9,11-19` hit **`47.61 runs/min`** (`88%` of `9950X3D` peak `54.04 runs/min`).
2. **RAM Headroom Advantage:** Each JVM worker uses `~565-590 MB` RSS (`~10.6 GB` total for 18 workers) on `105837`, leaving **`~98 GB` free** on Spark! On `9950X3D` (`41.5 GB` free), `run_etalon_check.py`'s `MIN_FREE_RAM_GB=10.0` guard throttles large captures (`814 MB` `230708`), whereas Spark easily sustains 18 workers concurrently.
3. **Parity Resolution (Verified After Full Sync):** The apparent `16/0/1` (`E064 appMAE=3.13`) vs Windows `17/0/0` (`appMAE=2.80`) gap during isolated `archived scratch directory` testing was caused by staging `105837.slimebin` WITHOUT its companion `.meta.json` and `_resets.jsonl`. Once `sync_to_spark.py --full` synced `.meta.json` + `_resets.jsonl`, Spark matched Windows (`17/0/0`, `E064 appMAE=2.80 PASS`, `maxYaw=9.188` vs `9.187`), both default and `-XX:-UseFMA` gave identical `appMAE=2.80`, and `run_etalon_check.py --quick --workers 8 --compare etalon/baseline_f322ccf0.json` PASSED in `34.43s` (`77 PASS / 6 WARN / 3 FAIL`, `0` regressions, `10` improvements).

### 4(b). Python CPU Physics (`120 Hz` CMU SIL, `compare_live_vs_reference`, `K9_Final`)

All runs used `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `numpy==2.4.2`, `scipy==1.17.1`.

**1. `120 Hz` CMU MoCap SIL (`tools/run_cmu_sil_check.py --target raw`):**

| Benchmark | Windows `9950X3D` (Py `3.11.15`) | Spark GB10 (Py `3.12.3`) | Spark vs Windows |
| :--- | :--- | :--- | :--- |
| `--quick` (8 flagship clips, 1w) | `2.88 s` | **`2.52 s`** | **1.14x faster** |
| `--full` (27 clips, 1w) | `10.71 s` (`151.3 clips/min`) | **`8.56 s` (`189.2 clips/min`)** | **1.25x faster** |
| Parallel 108-clip sweep (`nw=8`) | `7.41 s` (`874.7 clips/min`) | **`4.53 s` (`1,428.9 clips/min`)** | **1.63x faster** |
| Parallel 108-clip sweep (`nw=10`) | - | **`3.91 s` (`1,655.9 clips/min`)** | - |
| Parallel 108-clip sweep (`nw=16`) | `5.50 s` (`1,177.9 clips/min`) | **`3.87 s` (`1,674.9 clips/min`)** | **1.42x faster** |
| Parallel 108-clip sweep (`nw=18` / `24`) | `nw=24`: `5.61 s` (`1,154.9 clips/min`) | `nw=18`: **`3.83 s` (`1,690.8 clips/min`)** | **1.44x faster vs peak** |

**2. `compare_live_vs_reference` (`offline_pose_reconstructor` + Radar-SNR on `105837`, `76,799` frames):**

| Configuration | Windows `9950X3D` | Spark GB10 | Spark vs Windows |
| :--- | :--- | :--- | :--- |
| Single worker (Py `3.11.15`) | `41.77s ref + 6.52s cmp = 48.29s` (`1.24 runs/min`) | - | - |
| Single worker (Py `3.12.13` vs Spark `3.12.3`) | `44.01s ref + 6.30s cmp = 50.31s` (`1.19 runs/min`) | **`29.98s ref + 5.16s cmp = 35.14s` (`1.71 runs/min`)** | **1.43x faster** (Py3.12 parity!) |
| Parallel `nw = 4` | `57.80 s` (`4.15 runs/min`) | **`36.80 s` (`6.52 runs/min`)** | **1.57x faster** |
| Parallel `nw = 8` | `57.46 s` (`8.35 runs/min`) | **`37.86 s` (`12.68 runs/min`)** | **1.52x faster** |
| Parallel `nw = 10` (Spark X925 only) | - | **`38.63 s` (`15.53 runs/min`)** | **1.43x faster vs Win `16w`!** |
| Parallel `nw = 16` | `88.61 s` (`10.83 runs/min`) | `75.94 s` (`12.64 runs/min`, A725 straggler) | **1.17x faster** |
| Parallel `nw = 18` (sync batch) | - | `76.59 s` (`14.10 runs/min`) | (Use `nw=10` for sync or work-steal for `>20` jobs) |

**3. `K9_Final` Pure-Python Per-Frame SO(3) + 3x3 SPD Cholesky Kernel (`T = 50,000` active frames):**

| Configuration | Windows `9950X3D` | Spark GB10 | Spark vs Windows |
| :--- | :--- | :--- | :--- |
| Single worker (Py `3.11.15`) | `4.98 s` (`99.6 us/tick`) | - | - |
| Single worker (Py `3.12.13` vs Spark `3.12.3`) | `4.53 s` (`90.6 us/tick`) | X925: **`3.41 s` (`68.2 us/tick`)** / A725: `6.16 s` (`123.2 us/tick`) | **1.33x faster (X925)** |
| Parallel `nw = 8` | `6.23 s` (`77.1 cfg/min`) | **`3.51 s` (`136.8 cfg/min`)** | **1.77x faster** |
| Parallel `nw = 10` (Spark X925 only) | - | **`3.57 s` (`167.9 cfg/min`)** | - |
| Parallel `nw = 16` | `6.25 s` (`153.6 cfg/min`) | `6.26 s` (`153.4 cfg/min` sync) | Tie on 16-job sync |
| Parallel `nw = 18` / `24` / `30` | `24w`: `8.23s` (`175.0`), `30w`: `9.68s` (`186.0 cfg/min`) | `18w` sync: `6.24s` (`173.2 cfg/min`) | - |
| **Spark `18w` Work-Stealing (`36` configs, `taskset -c 1-9,11-19`)** | (Peak `30w`: `186.0 cfg/min`) | **`10.17 s` (`212.3 cfg/min`)** | **1.14x faster than Win peak** |

**Why does Spark X925 beat `9950X3D` on Python/NumPy?** Cortex-X925 (`3.9 GHz`, 10-wide decode, 2 MB L2/core) running Linux/GCC-13 CPython `3.12` + `273 GB/s` LPDDR5X avoids Windows process/allocator/Defender overhead and scales nearly linearly across all 10 X925 cores (`35.1s -> 38.6s` on `CompareLiveRef`), whereas `9950X3D` drops off rapidly under 8-16 memory-heavy Python workers (`48.3s -> 88.6s`).

### 4(c). GPU-Batched Parameter Sweep on GB10 Blackwell (`PyTorch 2.11.0+cu130`)

Tested `T = 100,000` frames at `200 Hz` (`500 s` capture) across `B = 256`, `1024`, and `2048` parallel configurations (`free GPU/unified mem = 97.46 / 121.69 GiB` with `speech-to-text` active):

| Workload & Mode | Batch `B` | Dtype | Wall Time (`100k` frames) | Throughput (`cfg/s` / `cfg/min`) | Speedup vs 18t CPU |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Vectorized `SO(3)` + Geodesic (CPU 18t)** | `256` | `float32` | `2.861 s` | `89.5 cfg/s` (`5,369 /min`) | `1.0x` |
| **Vectorized `SO(3)` + Geodesic (GPU CUDA)** | `256` | `float32` | `1.167 s` | **`219.4 cfg/s` (`13,162 /min`)** | **`2.45x`** |
| **Vectorized `SO(3)` + Geodesic (GPU CUDA)** | `1024` | `float32` | `4.688 s` | `218.4 cfg/s` (`13,107 /min`) | `2.44x` (273 GB/s saturated) |
| **Vectorized `SO(3)` + Geodesic (GPU CUDA)** | `1024` | `float64` | `9.456 s` | `108.3 cfg/s` (`6,497 /min`) | `1.21x` |
| **Causal `SVF4 + SO(3)` Loop (CPU 18t)** | `256` | `float32` | `~76.82 s` (`7.68s` for `10k`) | `3.3 cfg/s` (`200 /min`) | `1.0x` |
| **Causal `SVF4 + SO(3)` Loop (GPU Eager)** | `256` | `float32` | `~54.20 s` (`5.42s` for `10k`) | `4.7 cfg/s` (`283 /min`) | `1.42x` (launch-bound!) |
| **Causal `SVF4 + SO(3)` (`CUDAGraph k=100`)** | `256` | `float32` | `19.220 s` | `13.3 cfg/s` (`799 /min`) | **`4.00x`** |
| **Causal `SVF4 + SO(3)` (`CUDAGraph k=100`)** | `1024` | `float32` | `35.274 s` | `29.0 cfg/s` (`1,742 /min`) | **`8.71x`** |
| **Causal `SVF4 + SO(3)` (`CUDAGraph k=100`)** | **`2048`** | `float32` | **`58.707 s`** | **`34.9 cfg/s` (`2,093 /min`)** | **`10.47x`** (~**20x** vs 18w Py!) |
| **Causal `SVF4 + SO(3)` (`CUDAGraph k=100`)** | `1024` | `float64` | `111.540 s` | `9.2 cfg/s` (`551 /min`) | `2.75x` |
| **Causal `SVF4 + SO(3)` (`CUDAGraph k=500`)** | `1024` | `float32` | `35.938 s` | `28.5 cfg/s` (`1,710 /min`) | `8.55x` |
| `torch.compile` (`Inductor/Triton`) | `256` | `float32` | SKIPPED | - | Missing `/usr/include/python3.12/Python.h` |

**Key GPU Findings:**
1. **PyTorch Eager fails on causal loops (`1.4x`), `torch.cuda.CUDAGraph` unlocks `10.5x` (`2,093 cfg/min`)** with only ~20 lines of boilerplate (capture `k=100` steps once, replay `1,000` times). That lets you sweep **2,048 filter configs across a full 500-second 200 Hz recording in under 1 minute!**
2. **FP32 vs FP64:** FP64 runs at ~31-49% of FP32 throughput on GB10 (`9.2` vs `29.0 cfg/s` at `B=1024`), still beating CPU easily for sweeps, though FP32 is ideal for coarse sweeps before FP64 verification.
3. **109 GiB Unified Memory Advantage:** You can hold entire multi-recording high-rate datasets (`~3.2 GB` total) plus `B=2048..4096` parameter batches simultaneously in GPU memory without PCIe transfers or 32 GB VRAM limits.

---

## 5. Recommended Clean Operational Workflow on Spark

### 5.1 Single-Directory Spark Layout (Zero Scatter)

Keep everything cleanly inside the single existing project directory `/home/nikki/Inverse Kinematic Heading Recovery/` (mirroring `VQF_optimization` and preserving existing `research_round2/`):

```text
/home/nikki/Inverse Kinematic Heading Recovery/
|-- dist/
|   `-- slimevr.jar               (synced from SlimeVR-Server/dist/slimevr.jar, 28 MB)
|-- etalon/                       (synced events.csv, baseline JSONs)
|-- data/cmu_mocap/               (cmu-mocap-index-text.txt + 27 CLEAN_27_MANIFEST .bvh, ~15 MB)
|-- sessions_highrate/            (synced .slimebin captures, ~3.2 GB full set)
|-- tools/                        (synced tools/*.py + EtalonReplayRunner.java)
|-- scripts_spark_gb10/
|   |-- jdk17/                    (portable Temurin 17.0.21.1+2 aarch64, no apt/root pollution)
|   |-- environment/              (self-contained Python venv: numpy, scipy, torch cu130)
|   |-- stop_spark_ai.sh          (stops ONLY LLM/DSH units; preserves speech-to-text)
|   `-- run_spark.sh              (enforces taskset -c 1-9,11-19 and single-thread BLAS)
|-- results/                      (pulled back to Windows results/spark/)
|-- research_round2/              (existing Nov 22 archive, untouched)
`-- scratch workspace                    (disposable scratch: java_classes, ref_cache, tmp, bench/)
```

### 5.2 Fast Sync & Execution Commands (Windows <-> Spark)

At measured `46.5 MB/s` LAN throughput, syncing all scripts + `slimevr.jar` + 27 CMU clips takes `< 1.5 s`, and syncing all 19 `.slimebin` files (`~3.2 GB`) takes `~70 s` one-time:

```powershell
# From Windows PowerShell in E:\Development\SlimeVR\Inverse Kinematic Heading Recovery (with $env:SPARK_HOST set):
# 1) Sync code, jar, etalon, and 27 CMU clips (tar over ssh, zero extra Windows tools needed)
tar -cf - -C "E:\Development\SlimeVR\SlimeVR-Server" dist/slimevr.jar | ssh $env:SPARK_HOST 'tar -xf - -C "/home/nikki/Inverse Kinematic Heading Recovery"'
tar -cf - etalon/events.csv tools/*.py tools/EtalonReplayRunner.java data/cmu_mocap/cmu-mocap-index-text.txt | ssh $env:SPARK_HOST 'tar -xf - -C "/home/nikki/Inverse Kinematic Heading Recovery"'

# 2) Sync recordings one-time (or specific .slimebin with scp)
scp sessions_highrate/*.slimebin "$($env:SPARK_HOST):/home/nikki/Inverse Kinematic Heading Recovery/sessions_highrate/"

# 3) Run Spark job safely (leaves >= 2 A725 cores 0,10 free; single-thread BLAS per worker)
ssh $env:SPARK_HOST 'taskset -c 1-9,11-19 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "/home/nikki/Inverse Kinematic Heading Recovery/scripts_spark_gb10/environment/bin/python" -B "/home/nikki/Inverse Kinematic Heading Recovery/tools/run_cmu_sil_check.py" --full'

# 4) Pull results back cleanly
scp -r "$($env:SPARK_HOST):/home/nikki/Inverse Kinematic Heading Recovery/results/*" "results\spark\"
```

### 5.3 Safe Project-Local `stop_spark_ai.sh` Design

Stops **ONLY** LLM/DSH services using the exact existing `NOPASSWD` sudoers rules, while explicitly leaving Docker container **`speech-to-text`** (`0d06ad7cb96f`, port `8002`) and `qwen38-dashboard.service` untouched:

```bash
#!/usr/bin/env bash
set -euo pipefail
# Safe helper: stops ONLY Spark LLM/DSH services. NEVER touches speech-to-text (port 8002 / container speech-to-text).
LLM_UNITS=(
  qwen38-spark-ursu-proxy.service
  qwen38-spark-ursu.service
  qwen38-spark-velo-proxy.service
  qwen38-spark-velo.service
  qwen38-flash.service
  qwen38-keepalive.service
  qwen38-sglang.service
  qwen38-image.service
  opencode-web.service
)
for u in "${LLM_UNITS[@]}"; do
  if systemctl is-active --quiet "$u"; then
    sudo /usr/bin/systemctl stop "$u"
  fi
done
# Verify speech-to-text remains healthy
docker ps --filter "name=^/speech-to-text$" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
```

### 5.4 Benchmark Artifacts & Cleanup Note
- Windows benchmark scripts and raw JSON outputs are saved strictly inside `archived scratch artifact`.
- Spark benchmark sandbox (`5.0 GB` including reusable portable Temurin JDK 17 + PyTorch `cu130` `.venv` + `105837` + 27 CMU `.bvh` files) sits cleanly inside `remote scratch directory` and can either be promoted into `scripts_spark_gb10/` or deleted cleanly anytime via `rm -rf "remote scratch directory"`.
