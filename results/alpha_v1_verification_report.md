# Independent Verification Report: `alpha/v1` (`8ad36964d`)

**Audit Date:** 2026-11-25  
**Scope:** 100% read-only audit of `E:\Development\SlimeVR\SlimeVR-Server` (`alpha/v1` @ `8ad36964d`) vs pre-refactor baseline [alpha_baseline_57b4022c.json](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/alpha_baseline_57b4022c.json) and [cmu_retrain_verdict.json](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/cmu_retrain_verdict.json).

---

## 1. Git & Branch Integrity — PASS
- `alpha/v1` (`8ad36964d0c474728f711d804ac5e18bfe89ed4b`) branches cleanly from exact tag `v21.1.0` (`c11dc54ed1a745ffc4b15db7f820d8d0c1993990`, `merge-base == v21.1.0`) with **2 commits**: `f6b7d3c25` (backend + tests + weights) and `8ad36964d` (GUI cleanup + Prettier).
- `git status --short`: **empty** (clean working tree).
- `feat/unified-slimevr-v1`: untouched at `57b4022cb67cab9b0e95a1070c796d2d280c5426`.
- `origin`: **0 commits pushed** (`origin/main..alpha/v1` lists `8ad36964d` and `f6b7d3c25`; `git branch -r --contains alpha/v1` empty).
- Protected files vs `v21.1.0`: `Bone.kt` (**0 lines changed**), [server/core/build.gradle.kts](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/build.gradle.kts) (**0 lines changed**).

## 2. Before-vs-After Footprint & Artifact Hashes — PASS
| Metric | Before (`feat/unified-slimevr-v1`, `57b4022cb`) | After (`alpha/v1`, `8ad36964d`) | Delta |
|---|---:|---:|---:|
| Changed files vs `v21.1.0` | 44 | **43** | -1 |
| Stock server edits (LOC) | 9 files (`236+/47-`) | **9 files (`241+/47-`)** | `:core` gradle reverted; `:desktop` gradle `+10` |
| New Kotlin main LOC | 13 files (`11,158`) | **15 files (`10,583`)** | -575 (removed `RigidPip9ImuV3`, added `IkDefaults`, `IkMath`, `IkThreadSchedulerHook`) |
| New Kotlin test LOC | 10 files (`5,147`) | **9 files (`5,086`)** | -61 (removed `RigidPip9ImuV3Test`) |
| GUI files LOC | 8 files (`1,914+/2-`) | **8 files (`1,892+/2-`)** | -22 |
| Binary resources & fixtures | 4 files (`10,217,674 B`) | **2 files (`2,663,997 B`)** | **-7,553,677 B (-73.9%)** |
| `dist/slimevr.jar` size | `33,145,130 B` | **`28,139,837 B`** | **-5,005,293 B (-15.1%)** |

- **Binary asset SHA-256 parity:**
  - [auto_heading_ori_weights.bin](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/resources/ik/auto_heading_ori_weights.bin) (`2,635,036 B`) SHA-256 `7F73D3C10910FF61B97E266098A5AC1F5FA90E8003F12958F5C0BAA0CD62E674` == [auto_heading_ori_cmu_weights.bin](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/auto_heading_ori_cmu_weights.bin).
  - [auto_heading_parity_fixture.tsv.gz](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/test/resources/auto_heading_parity_fixture.tsv.gz) (`28,961 B`) SHA-256 `56C472090B1C83B5E7BE944A48BFE8BBF6CBF09E9FFF7497DF0190D41869A902` == [auto_heading_cmu_parity_fixture.tsv.gz](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/auto_heading_cmu_parity_fixture.tsv.gz).
- **Shadow JAR parity:** `dist\slimevr.jar` and `server\desktop\build\libs\slimevr.jar` are byte-identical (`28,139,837 B`, SHA-256 `58934612898F0CA4A170875FE9C263D1F7ACA3604F7108AB8E551686622F5C90`). Zip entries confirm `ik/auto_heading_ori_weights.bin`, `AnalyticalSmoothSpine`, `IkMath`, and `IkSidebandServer` present and zero `rigid_pip` weights.

## 3. Clean-Room & Archive Hygiene — PASS (Minor Doc Notes)
- Tracked repo grep: **0 hits** for `lafan`, `bandai`, `NC-ND`, `rigid_pip_9imu_v3`, `auto_heading_ori_cur`, `proprietary`. GUI has **0** Neural v3 / `RigidPip` UI strings.
- Backup archive [backups/rigid_pip_9imu_v3/](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/backups/rigid_pip_9imu_v3) verified intact (5 files, weights SHA `F578...A8CD`, fixture SHA `3A29...845F`, `RigidPip9ImuV3.kt` `33,732 B`, `RigidPip9ImuV3Test.kt` `13,651 B`, `README.md` `2,304 B`).
- **Minor stale-comment / compat notes (zero runtime effect):**
  1. [AnalyticalSmoothSpine.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AnalyticalSmoothSpine.kt#L24-L25) and [IkHeadingManager.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/IkHeadingManager.kt#L24) KDoc comments still mention removed `RigidPip9ImuV3` / `"NEURAL_V3"`.
  2. [IkSidebandServerTest.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/desktop/src/test/java/dev/slimevr/desktop/IkSidebandServerTest.kt#L316) sends `"spineIkMode":"NEURAL_V3"` intentionally to verify legacy config sanitization -> `"ANALYTICAL"`, and `smart-tracking.ts` keeps optional `spineIkMode`/`rigidSpineIk` response types.
  3. [WindowsHighResTimer.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/desktop/src/main/java/dev/slimevr/desktop/platform/windows/WindowsHighResTimer.kt#L12) contains one UTF-8 em-dash in a KDoc comment (compiles cleanly under UTF-8).

## 4. `:server:core` Android-Safety & Dependencies — PASS
- Tracked `server/core/src/main/` grep: **0 occurrences** of `com.sun.net.httpserver`, `com.sun.jna`, `java.awt`, `javax.swing`, or Windows/desktop-only APIs (`IkSidebandServer.kt`, `WindowsThreadScheduler.kt`, `WindowsHighResTimer.kt` all live strictly in `:server:desktop`).
- [IkMath.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/IkMath.kt#L4-L8) uses stock `org.apache.commons:commons-math3:3.6.1` (`SingularValueDecomposition`, `CholeskyDecomposition`, `LUDecomposition`) already present in `v21.1.0`; **0 new Gradle dependencies** added to `:server:core`. (`:server:desktop` added `jackson-databind:2.21.0` — already in `:server:core` — plus JUnit 6.0.2 test deps.)

## 5. Before-vs-After JUnit & Functional Equivalence — PASS (With Honest CMU Verdict Caveat)
- **JUnit totals (`2026-11-24T23:20Z`):** `:server:core` **515/515** (`15` suites, `10.808 s`) + `:server:desktop` **5/5** (`1` suite, `2.379 s`) = **520/520 passed, 0 failed, 0 errors, 0 skipped**.
- **No silent `assumeTrue` returns:** All 5 referenced local `.slimebin` files (`095834`, `105837`, `214714`, `230708`, `032604`) exist on disk and emitted real stdout metrics in the XML logs. (Test count delta vs baseline `522`: `-3` `RigidPip9ImuV3Test`, `-2` removed neural soak/scheduler count after moving `WindowsThreadScheduler` test to desktop `+3` net in `IkSidebandServerTest`.)
- **Key Metrics Before (`57b4022cb`) vs After (`8ad36964d`):**
  - `AutoHeadingRecoveryTest` CMU 6+9 parity: `max_obs_9t = 0.000010 deg`, `max_zfirm_9t = 0.000010 deg`, `max_zfirm_6t = 0.000017 deg`, JVM 1T (`T=599 @ 5 Hz`) = **`43.31 ms`** (was `45.35 ms`), **`8/8` sideways-look checks (`4` synthetic + `4` fixture `+-45/+-90 deg`) = `0.0000 deg`**.
  - `Session10HardeningTest`: `230708 rc=9` BUG-A6 MAE `3.42 -> 1.81 deg` (`47.0%` drop, improved from `1.95 deg` / `43.1%`), `L_TH peakApp = 13.6 deg`; `032604` BUG-A2b `maxRShinTgt4067 = 0.00 deg`, `maxRShinApp4063 = 0.93 deg` (improved from `1.76 deg`).
  - `ContinuousMountingCalibratorTest`: `105837 All-9 MAE = 0.48 deg` (`live qAdj = 0.44 deg`), `095834 All-9 MAE = 0.92 deg` (`1.16 deg`) — **exact match**.
  - `OnlineStrapSelfIdTest`: `105837` closure drop `71.15%`, `8/8 GREEN`, `2.439 us/tick` (baseline `2.412`).
  - `AnalyticalSmoothSpineTest`: Python parity `0.0000000 deg` / `0.000000 mm`, `230708` sit `meanShift = 0.0034 cm`, `maxStretch = 0.000417 mm`, `214714 minGainBend = 1.000, minGainFloor = 0.250` — **exact match**.
  - `UnifiedReplayTest`: `105837` E2E (`18,155` frames) `maxBoneErr = 0.000000 mm`, `strapGreen = 8/8`, `ahCycles = 11`, `maxAppliedYaw = 0.00 deg`, `propOk = true (slide 3.62 -> 3.62 cm)` — **exact match**.
  - `PerformanceAndLeakSoakTest`: 50k soak **`19.127 us/tick`** (`956.4 ms`, vs `79.956 us/tick`), heap **`37.57 -> 37.58 MB` (`delta = 0.00 MB`)**, `maxBoneErr = 0.000000 mm`. `java -Xmx128M -jar dist\slimevr.jar --version` exited cleanly (`0`).
- **Process check:** **0** stray `java.exe` / `javaw.exe` / `electron.exe` processes running.
- **Brutal-honesty caveat on CMU weights:** While Kotlin JUnit (`8/8` fixture + synthetic sideways tests) passes at `0.0000 deg` and real `230708` sideways improved (`1.16 -> 0.00 deg`), the offline Python benchmark [cmu_retrain_verdict.json](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/cmu_retrain_verdict.json) logged `"verdict": "NO-GO"` strictly because on `105837` `look_left_45` / `look_right_45` unmodified `FusSafe_v4` still leaked `2.03 deg` (`9t`) / `1.63 deg` (`6t`) via the `agree <= 8.0` unshrunk `ori_obs` blend when `|ka| < 3.2`. Not a crash or large drift, but worth keeping documented as a known minor residual leak (~`2 deg` vs `19-56 deg` unguarded).
