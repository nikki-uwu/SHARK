# SlimeVR-Server Upstream PR Style & Android Portability Rulebook

Verified against `E:\Development\SlimeVR\SlimeVR-Server` (`origin/main` @ `c11dc54ed`) and GitHub PR history (`SlimeVR/SlimeVR-Server`).

## 1. Engineering Culture, Licensing & Targeting
- **Feature freeze / target branch**: Issue `#1880` froze `main` for new features pending the Server Rewrite (`#1798`). Upstream PRs must target `server-rewrite` (or stay modular/isolated for clean porting). Keep `alpha/v1` focused on small, reviewable diffs.
- **Zero AI-slop policy**: `CONTRIBUTING.md` bans undisclosed/vibe-coded AI PRs (SlimeVR Rule 12). In `#1750`, `@Eirenliel` rejected a `+10k/-10k` PR outright for verbose over-engineering and regenerated code; the stripped-down MVP `#1753` merged cleanly.
- **Dual license**: MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`). All code, dependencies, and model weights must be compatible (no GPL) and listed in `server/core/resources/ThirdPartyNotices.txt` if third-party.
- **Key CODEOWNERS**: `/server/` -> `@ButterscotchV`, `@loucass003`, `@Erimelowo`; `tracking/processor/` & `filtering/` -> `@Erimelowo`; `autobone/` -> `@ButterscotchV`; `/gui/` -> `@loucass003`; `/bindings-provider/` -> `@ImSapphire`.

## 2. Formatting, Toolchains & CI Gates (`.github/workflows/build.yml`)
- **JVM & Kotlin**: Java 17 toolchain (`gradle.properties`), Kotlin `2.3.10`, `-Xvalue-classes`, `kotlinx.atomicfu` IR transform (`kotlin.code.style=official`).
- **Indentation & line rules**: `.editorconfig` + `server/build.gradle.kts` enforce **tabs** (`indent_size=4`) for `*.kt`, `*.kts`, `*.java`, `*.rs`, and **2 spaces** (`singleQuote`, ES5 `trailingComma`, max 88) for `gui/` (`*.ts`, `*.tsx`).
- **Spotless (`8.2.1`) + ktlint (`1.8.0`)**: CI runs `./gradlew spotlessCheck`. Always run `./gradlew spotlessApply` before committing.
  - `server/build.gradle.kts` configures: `max_line_length=off`, `ktlint_experimental=enabled`, `ktlint_standard_condition-wrapping=disabled`, `ktlint_standard_property-naming=disabled`, `ij_kotlin_allow_trailing_comma=true`.
  - Wildcard (`*`) imports are allowed/expected for `java.util.*`, `kotlin.math.*`, `io.github.axisangles.ktmath.*`, `kotlinx.coroutines.*`, `kotlinx.atomicfu.*`, `dev.slimevr.tracking.trackers.*`, `solarxr_protocol.rpc.*`, `dev.slimevr.autobone.errors.*`, `com.illposed.osc.*`.
  - Java files use Eclipse JDT `4.38` (`spotless.xml`) + `removeUnusedImports()`.
- **GUI lint**: CI runs `pnpm i && cd gui && pnpm run lint` (`tsc --noEmit && eslint --max-warnings=0 && prettier --check`).

## 3. Idiomatic Kotlin & Architecture DOs
- **Mirror modular packages**: Group new features into small, single-purpose Kotlin files like `stayaligned/` (`StayAligned.kt`, `StayAlignedDefaults.kt`, `adjust/`, `poses/`, `trackers/`).
- **Use `ktmath` & `Angle`**: Prefer object-less `@JvmInline value class` types (`Quaternion`, `Vector3`, `EulerAngles`, `Matrix3`, `Transform` in `io.github.axisangles.ktmath` per `#959`) and `dev.slimevr.math.Angle`. Reuse `ktmath` operators (`sandwich`, `inv`, `toEulerAngles`, `fromTo`) rather than hand-rolling math (`#1293`, `#1897`).
- **Avoid hot-loop allocations**: `VRServer` ticks at ~1000 Hz (`sleep(1)`). Use value classes, `FastList`, pre-allocated buffers, or round-robin per-tick pacing (`StayAligned.adjustNextTracker` updates 1 tracker/tick).
- **Respect `-Xmx128M` heap cap**: Stock Electron spawns `slimevr.jar` with `-Xmx128M` (`gui/electron/main/index.ts:416`). Keep buffers, caches, and bundled weight footprints tiny.
- **Non-null invariants**: Keep internal state non-nullable with concrete defaults (e.g. `private val velocityState = VelocityState()` in `#1753`); validate/guard nullables at the boundary instead of scattering `?.` / `!!` checks.
- **Centralize tuning constants**: Put all non-user constants in a `*Defaults.kt` object with `ALL_CAPS` `const val`s (`StayAlignedDefaults.kt`, `#1897` review); never bury magic numbers inside logic.
- **Settings, Config & SolarXR**: Add opt-in/off-by-default toggles in `dev.slimevr.config.*Config.kt` + `VRConfig.kt` (`@JsonVersionedModel`). Follow codebase naming (`updateTrackers*Settings`, not `"policy"` per `#1753`). Separate regenerated SolarXR/Protobuf outputs from handwritten logic diffs (`#1750` -> `#1753`).
- **Time, Logging & Docs**: Use `TimeSource.Monotonic` + `Duration` (`#1709`, `#1753`) or `VRServer.instance.fpsTimer.timePerFrame` (`NanoTimer`). Log via `io.eiren.util.logging.LogManager` (never `println`/`console.log`). Write concise KDoc on public APIs and short *why* comments on subtle invariants (`#1748` Butterscotch).

## 4. Maintainer Pushback & Rejection Triggers (DON'Ts)
- **Over-engineered / monolithic PRs**: Giant diffs, speculative "policy" abstractions, or dozens of unrequested tuning knobs trigger immediate pushback (`#1750`, `#1753`). Ship an off-by-default MVP first.
- **Unused code or dead toggles**: Do not commit unreferenced helpers, unused `BodyPart` sets, or unintegrated filters (`#1709`: "Why are we adding this without using it?", `#1897`).
- **Verbose AI-style docstrings & redundant comments**: Reviewers actively trim bloated docblocks (`#1753` `@ImSapphire`) and unrequested helper wrappers (`#1753` drop `applyVelocityPolicyTo`).
- **Wrong layer coupling**: Keep UI/overlay/app-specific heuristics out of `:server:core` and avoid tracker/IK logic in TypeScript GUI (`#1293`, `#1750`).
- **Unexplained reset/timer regressions**: Altering `TrackerResetsHandler` quaternion order without proving upside-down/rotated mounting math gets reverted (`#1748`). Guard new calibration triggers safely (`#1628` `ServerGuards`).
- **Build-time bloat / non-ASCII / trailing debug code**: Slowing builds (`#1749`) or leaving `console.log` (`#1594`) fails review.

## 5. Android & `:server:core` Portability Rules
- **Multi-target build**: `:server:core` compiles into both `:server:desktop:shadowJar` and `:server:android:build` (`compileSdk=36`, `minSdk=26`). CI builds both and runs `./gradlew test` (`build.yml`).
- **ZERO desktop-only APIs in `:server:core`**:
  - Never import `com.sun.jna.*`, `javax.swing.*`, `java.awt.*`, `hid4java`, `jSerialComm`, Windows NamedPipes/Registry, or Linux `udevadm` assumptions into `:server:core`. (`server/android` literally keeps a stub `java/awt/Color.java` from `#842` because an old dep touched `java.awt.Color`.)
  - Inject desktop OS features (like `WindowsHighResTimer` or JNA thread priority/affinity!) into `VRServer` via constructor providers/interfaces from `:server:desktop` (matching `DesktopVRCConfigHandler`, `DesktopSerialHandler`, `DesktopNetworkProfileChecker`). `WindowsThreadScheduler` currently inside `:server:core` (`compileOnly` JNA) must move to `:server:desktop` behind a `:server:core` stub/interface.
- **Android R8 / Proguard (`server/android/proguard-rules.pro`)**:
  - Release APKs enable `isMinifyEnabled = true` and `isShrinkResources = true` (with `-dontobfuscate` and `-dontoptimize` per `#1664`).
  - Only `dev.slimevr.config.**`, `io.ktor.**`, `io.netty.**`, `kotlin.reflect.jvm.internal.**`, and `kotlinx.coroutines.**` have `-keep` rules. Keep all Jackson config POJOs/classes inside `dev.slimevr.config` and avoid reflection on arbitrary core classes.
- **Pinned Android-safe deps (`server/core/build.gradle.kts`)**:
  - Do NOT bump `kache` (`2.1.0`) or `kotlinx-coroutines-core` (`1.8.1`) - newer versions break OSCQuery on Android.
  - Approved `:server:core` libs already present: `ktmath` (vendored), `commons-math3:3.6.1`, `commons-lang3:3.20.0`, `commons-collections4:4.5.0`, `kotlinx-serialization-json:1.10.0`, `jackson-databind/yaml:2.21.0`, `flatbuffers-java:22.10.26`, `ktor-client-core/cio:2.3.13`, `javaosc-core:0.8`, `Java-WebSocket`, `FastList`.
- **GUI non-Electron safety (`#1877`)**: Android runs the web GUI inside `WebView` (`MainActivity.kt` on randomized localhost port). Always optional-chain `window.electronAPI?.` in `gui/src/` (`app.ts:19`).

## 6. Windows Desktop & Portable Packaging Mechanism
- **`SlimeVR-Server` builds a portable ZIP, NOT NSIS**:
  - `./gradlew :server:desktop:shadowJar` produces `server/desktop/build/libs/slimevr.jar` (`minimize` excludes `jSerialComm`, `jna`, `flatbuffers-java`, `:solarxr-protocol`).
  - `gui/electron-builder.yml` (`electron-builder` `26.15.0`) sets `win.target: zip`, producing `SlimeVR-win64.zip` / `SlimeVR-win-aarch64.zip` in CI (`.github/workflows/build.yml`).
  - `win.extraFiles` places `slimevr.jar`, `server/core/resources/*` (`firewall.bat`, `firewall_uninstall.bat`, `ThirdPartyNotices.txt`), `SlimeVR-Bindings-Provider.exe`, and `openvr_api.dll` at the app root next to `SlimeVR.exe` (`asar: true`).
- **NSIS lives in `SlimeVR/SlimeVR-Installer`**: `slimevr_web_installer.exe` (`windows/web` in the separate `SlimeVR-Installer` repo) downloads the Windows package, Temurin 17+ `jre/`, SteamVR driver, feeder, and USB drivers.
- **Runtime JRE & JAR discovery (`gui/electron/main/paths.ts`, `index.ts`)**:
  - `findServerJar()` checks `--path`, `process.resourcesPath`, `APPDIR`, `path.dirname(app.getPath('exe'))`.
  - `findSystemJRE()` checks `<sharedDir>/jre/bin/java.exe` then `JAVA_HOME`, verifying Java >= 17 via `JavaVersion.jar`.
  - Electron rejects `_JAVA_OPTIONS` / `JAVA_TOOL_OPTIONS` at startup and passes `['-Xmx128M', '-jar', serverJar, ...flags, 'run']`. (Packaged Electron + `commander` strips `argv[0..1]`, so CLI wrappers like `Run_Custom_SlimeVR.cmd` pass a dummy `_` before `--path` when launching packaged `slimevr.exe`.)
