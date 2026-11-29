# Windows Beta-Testing & Zero-Trace Packaging Analysis (`SlimeVR-Server` `alpha/v1`)

**Scope:** Research and concrete package design for sending Nikki's custom `SlimeVR-Server` (`alpha/v1`, custom `dist/slimevr.jar` + custom `gui/out/`) to a Windows friend so they:
1. Keep all existing trackers, bone proportions, mounting, keybindings, and SteamVR bindings.
2. Never overwrite or corrupt their stock install (`C:\Program Files (x86)\SlimeVR Server\` or Steam) or their real `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml`.
3. Get a zero-risk, zero-admin, cleanly reversible workflow (Extract ZIP -> Double-click -> Test -> Delete folder when done).

---

## 1. Verified `SlimeVR-Server` Internals (Config, Logs, Electron, Drivers, Registry)

All facts below were verified directly against `SlimeVR-Server` source (`Main.kt`, `OperatingSystem.kt`, `IkHeadingConfigManager.kt`, `ConfigManager.java`, `VRServer.kt`, `AutoBone.kt`, `HighRateRecorder.kt`, `SteamVRBridge.kt`, `DesktopVRCConfigHandler.kt`, `RegEdit.kt`, `Run_Custom_SlimeVR.cmd`, `gui/electron/main/*`, `gui/electron-builder.yml`) and a live read-only probe against `C:\Program Files (x86)\SlimeVR Server\slimevr.exe`.

### 1.1 `slimevr.jar` CLI Flags & Config/Log Path Resolution
- **No config CLI flag exists:** `Main.kt` (`dev.slimevr.desktop.Main.main`, lines 64-107) parses only `-h/--help`, `-V/--version`, `-i/--install`, `-s/--steam`, `-u/--no-udev` (Linux), and positional command `run`. There is no `--config` or `--config-dir` flag, and `-Duser.home` is NOT used on Windows.
- **How `vrconfig.yml` is resolved (`Main.kt` lines 354-367, `resolveConfig()`):**
  1. Checks `if (Path("config/").exists()) return "vrconfig.yml"` (relative to `cwd` / `user.dir`, which Electron sets to `dirname(slimevr.jar)`). Note: it checks for a `config/` subdirectory as a sentinel, then writes `./vrconfig.yml` **next to `slimevr.jar`**, not inside `config/`.
  2. Otherwise calls `OperatingSystem.resolveConfigDirectory("dev.slimevr.SlimeVR")?.resolve("vrconfig.yml")`. If no file exists in AppData yet AND `./vrconfig.yml` exists in `cwd`, `Files.move(...)` moves `./vrconfig.yml` into AppData.
- **How `ik_heading_config.yml` is resolved (`IkHeadingConfigManager.kt` lines 136-148):**
  - Strictly resolves `ik_heading_config.yml` as a **sibling** in the parent directory of `vrconfig.yml` (fallback: `System.getenv("APPDATA")\dev.slimevr.SlimeVR\ik_heading_config.yml`). Never injects custom keys into `vrconfig.yml`.
- **How Windows AppData paths are resolved in Java (`OperatingSystem.kt` lines 57-77, `AutoBone.kt` lines 671-680):**
  - `resolveConfigDirectory("dev.slimevr.SlimeVR")` -> `System.getenv("AppData")\dev.slimevr.SlimeVR` (case-insensitive env lookup on Windows JVM).
  - `resolveLogDirectory("dev.slimevr.SlimeVR")` -> `System.getenv("AppData")\dev.slimevr.SlimeVR\logs`.
  - `AutoBone` save/load dirs -> `System.getenv("AppData")\dev.slimevr.SlimeVR\AutoBone Recordings` and `Load AutoBone Recordings`.
  - **Important:** Using only the `Path("config/").exists()` sentinel in `Main.kt` isolates `vrconfig.yml` and `ik_heading_config.yml`, **but** `LogManager` (`Main.kt:109`) and `AutoBone` (`AutoBone.kt:671`) STILL write into `%APPDATA%\dev.slimevr.SlimeVR\` unless `APPDATA` is also isolated!

### 1.2 Critical Discovery: The Windows Electron `APPDATA` Trap (Empirically Verified!)
In `gui/electron/main/paths.ts` (lines 22, 41, 48, 56) and `gui/electron/main/index.ts` (lines 50-51, 423-436):
- Electron determines its storage/logs/session path via `app.getPath('appData')` (`gui-settings.dat`, `gui-cache.dat`, `.window-state.json`, `logs/slimevr-gui.log`, `electron/` Chromium cache).
- When spawning `slimevr.jar`, Electron explicitly sets:
  ```js
  env: {
    ...process.env,
    APPDATA: app.getPath("appData"),
    LOCALAPPDATA: process.env["USERPROFILE"] ? path.join(process.env["USERPROFILE"], "AppData", "Local") : undefined
  }
  ```
- **Why naive `set APPDATA=...` in a `.cmd` script FAILS SILENTLY on Windows:**
  Chromium's `base/base_paths_win.cc` implements `app.getPath('appData')` (`DIR_ROAMING_APP_DATA`) via Win32 `SHGetFolderPath(NULL, CSIDL_APPDATA, ...)`, which queries the Windows User Shell Folder registry and **completely ignores the `APPDATA` environment variable**.
  - **Empirically verified on Electron `40.9.1` (`C:\Program Files (x86)\SlimeVR Server\slimevr.exe`) in this session:**
    Even when `process.env.APPDATA` was overridden to a test folder, `app.getPath('appData')` still returned `C:\Users\manok\AppData\Roaming`!
  - Consequently, launching an unmodified `slimevr.exe` or `electron.exe` with `set APPDATA=<test_dir>` causes Electron to:
    1. Read/write `gui-settings.dat`, `gui-cache.dat`, `.window-state.json`, `logs\slimevr-gui.log`, and `electron\` in the friend's **real** `%APPDATA%\dev.slimevr.SlimeVR\`.
    2. **Overwrite `APPDATA` back to the real Roaming AppData** when spawning `java.exe`, causing `slimevr.jar` to silently read and overwrite the friend's **real** `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml` and drop `ik_heading_config.yml` there!

- **The Clean, Zero-Repo-Edit Fix (Empirically Verified!):**
  In the ZIP's packaged `resources/app.asar` (never modifying `SlimeVR-Server/` source!), wrap `out/main/index.js` with a 12-line ESM shim `out/main/portable.mjs` (referenced by `"main": "./out/main/portable.mjs"` in the ZIP copy of `package.json`):
  ```js
  import { app } from 'electron';
  import { mkdirSync } from 'node:fs';
  import { join } from 'node:path';

  const portableAppData = process.env.SLIMEVR_PORTABLE_APPDATA;
  if (portableAppData) {
    mkdirSync(portableAppData, { recursive: true });
    process.env.APPDATA = portableAppData;
    app.setPath('appData', portableAppData);
    app.setPath('userData', join(portableAppData, 'dev.slimevr.SlimeVR'));
    app.setPath('sessionData', join(portableAppData, 'dev.slimevr.SlimeVR', 'electron'));
  }
  await import('./index.js');
  ```
  Plus pass `--user-data-dir="%TEST_DIR%\data\dev.slimevr.SlimeVR\electron"` on the Electron command line so Chromium never creates a pre-JS folder in real AppData.
  - **Verified in this session** using stock `slimevr.exe` + freshly packed `resources\app.asar`:
    - `app.getPath('appData')`, `userData`, and `sessionData` all resolved strictly inside `<TEST_DIR>\data\`.
    - `slimevr.jar` receives `APPDATA=<TEST_DIR>\data` from Electron, isolating `vrconfig.yml`, `ik_heading_config.yml`, `logs\`, and `AutoBone Recordings\`.
    - Real `%APPDATA%` and `%APPDATA%\dev.slimevr.SlimeVR` timestamps and contents remained 100% unchanged (`0` bytes touched).
    - Because Electron still owns the child `java.exe` process handle (`server?.close()` in `index.ts:698`), closing the SlimeVR window cleanly stops `slimevr.jar`, `IkSidebandServer`, and `SlimeVR-Bindings-Provider.exe` (unlike `--skip-server-if-running`, which orphans `java.exe` on exit!).

### 1.3 Why `Run_Custom_SlimeVR.cmd --stock-gui` Is Not Enough for Friends
- In `Run_Custom_SlimeVR.cmd`:
  - Unpackaged mode runs `gui\node_modules\electron\dist\electron.exe gui --path dist`.
  - `--stock-gui` runs `"C:\Program Files (x86)\SlimeVR Server\slimevr.exe" _ --path dist`. Note the dummy `"_"` argument (`Run_Custom_SlimeVR.cmd:73`) is required when `app.isPackaged === true` because Commander (`cli.ts:21`) otherwise consumes `--path` as `argv[1]`.
  - `--stock-gui` loads the stock `C:\Program Files (x86)\SlimeVR Server\resources\app.asar`, which does **not** contain Nikki's custom UI (`SmartTrackingBar`, `SmartTrackingSettingsModal`, `PhysicsProportionsModal`, updated `SkeletonVisualizerWidget`), forcing the user to use `http://127.0.0.1:21111/` in a browser for IK controls.
  - Furthermore, stock `slimevr.exe` loads its `app.asar` from `C:\Program Files (x86)\SlimeVR Server\resources\`, so it has the real-`APPDATA` trap unless patched or replaced locally.

### 1.4 Stock SlimeVR Binary Reuse, Fuses, Signatures, SteamVR, Firewall, & Quirk Audit
- **Stock `slimevr.exe` (`v21.1.0`) Inspection:**
  - ProductVersion `21.1.0.0`, Electron `40.9.1`, Node `24.14.1`.
  - **Code Signature:** Valid EV Authenticode signature by `SlimeVR B.V.` (`SSL.com EV Code Signing`, valid until `2027-07-17`).
  - **Electron Fuses (verified in binary):** `RunAsNode=1`, `EnableEmbeddedAsarIntegrityValidation=0`, `OnlyLoadAppFromAsar=0`.
  - **Result (empirically verified):** Copying `slimevr.exe` + its Electron DLLs/PAKs (`~270 MiB`, read-only!) from the friend's stock install into `<TEST_DIR>\.runtime\` and placing our custom `resources\app.asar` (`35.26 MiB`) beside it boots our full custom `alpha/v1` UI using `SlimeVR B.V.`'s EV-signed binary!
  - **Important caveat (`PR #1747`, March 2026):** SlimeVR switched from **Tauri** to **Electron** in March 2026 (`v18+` / `v21.1.0`). Friends still running older Tauri-era SlimeVR (`<= v17`) have a Rust/WebView2 `slimevr.exe` that **cannot** load `resources\app.asar`. Therefore, any stock-reuse launcher MUST check for Electron runtime markers (e.g., `icudtl.dat` and `resources.pak` next to `slimevr.exe`) before attempting reuse!
- **Stock JRE (`jre\bin\java.exe`) & Windows Firewall Trap:**
  - Stock `C:\Program Files (x86)\SlimeVR Server\jre` is `OpenJDK Temurin 17.0.17+10` (`124.72 MiB` raw / `42.17 MiB` zipped), signed by `Eclipse.org Foundation, Inc.`.
  - **Firewall Rule Finding (`C:\Program Files (x86)\SlimeVR Server\firewall.bat:24-25`):**
    The stock installer registers `SlimeVR OpenJDK Platform incoming/outgoing` rules pinned to the **exact `program="...\jre\bin\java.exe"` path**!
    - If you bundle a *new* `jre\bin\java.exe` inside the friend's extracted folder, Windows Defender Firewall has no allow rule for that path and pops up a network access prompt on first launch. If the friend dismisses or misses it behind SteamVR, UDP port `6969` tracker packets are silently blocked!
    - Reusing the friend's existing stock `jre\bin\java.exe` via `JAVA_HOME` (remember `gui/electron/main/paths.ts:10` spawns `java.exe`, matching `firewall.bat`!) inherits their existing firewall rule with **zero** firewall prompt.
- **Stock Install Locations to Auto-Detect (Read-Only):**
  1. `C:\Program Files (x86)\SlimeVR Server` (default Web Installer) and `C:\Program Files\SlimeVR Server`
  2. Registry `HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*` and `HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*` (`DisplayName -like "*SlimeVR*"`, `InstallLocation`)
  3. Steam (`HKCU:\Software\Valve\Steam\SteamPath` + `steamapps\libraryfolders.vdf`) -> `\steamapps\common\SlimeVR\x64\SlimeVR\` (`AppID 3245490`)
- **SteamVR Driver & Bindings Provider:**
  - `git diff v21.1.0..HEAD` shows **0 changes** to the OpenVR driver or named pipe protocol (`\\.\pipe\SlimeVRDriver`, `\\.\pipe\SlimeVRInput`, `\\.\pipe\SlimeVRRpc`). The friend's existing `SteamVR\drivers\slimevr` works out of the box with zero edits to SteamVR or `openvrpaths.vrpath`.
  - `SteamVRBridge.kt:38-41` searches `user.dir` (`cwd`, next to `slimevr.jar`) for `SlimeVR-Bindings-Provider.exe` (`0.30 MiB`) + `openvr_api.dll` (`0.80 MiB`). Note: stock `SlimeVR-Bindings-Provider.exe` is EV-signed by `SlimeVR B.V.`, while locally built `dist\SlimeVR-Bindings-Provider.exe` is unsigned.
- **VRChat Registry:**
  - `DesktopVRCConfigHandler.kt` / `RegEdit.kt` open `HKCU\Software\VRChat\VRChat` strictly with `WinNT.KEY_READ` (`RegQueryValueEx`). Never writes to the Registry.
- **Single-Instance & `HighRateRecorder` Quirk:**
  - Ports `6969/udp`, `21110/tcp` (SolarXR), and `21111/tcp` (`IkSidebandServer`) plus the 3 SteamVR named pipes allow only one SlimeVR server at a time. Launcher must verify port `21110` (and `6969`) is free before starting.
  - `HighRateRecorder.kt:64` sets `DEFAULT_OUTPUT_DIR = File("E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate")`. On startup/idle (`triggerPresent()`), it only calls `.exists()` and creates **nothing**. Only if the friend clicks the `[200Hz]` record pill in the UI does it try `mkdirs()` on `E:\`. Advise testers not to toggle `[200Hz]` (or suppress/redirect in a later commit if desired).

---

## 2. Empirical Size Measurements & Community Practice

### 2.1 How `SlimeVR/SlimeVR-Server` Distributes Test Builds
- Upstream CI (`.github/workflows/build.yml`) builds `server/desktop/build/libs/slimevr.jar`, compiles `gui/out`, runs `electron-builder --win` (`target: zip`, `asar: true`, `electronLanguages: [en-US]`), and publishes `SlimeVR-win64.zip` (`~160 MiB` without JRE; installers download JRE separately).
- Because `SlimeVR-win64.zip` does not bundle a portable override, running a raw community test build on Windows normally collides with `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml`, and unsigned PR artifacts trigger Windows Defender SmartScreen ("More info" -> "Run anyway", or right-click ZIP -> Properties -> Unblock before extracting).

### 2.2 Measured Component Sizes (Verified on `alpha/v1` @ `937ef820e` / `d43de082e`)
| Component | Raw Size | Compressed ZIP Size | Notes |
|---|---:|---:|---|
| `dist/slimevr.jar` | `27.03 MiB` | `~25 MiB` | Custom `alpha/v1` fat JAR (`28,340,748` B) |
| `gui/out/` (`120` files) + `package.json` + `72` prod `node_modules` (`5,247` files, `16.59 MiB`) packed into **`app.asar`** (+ `JavaVersion.jar` unpacked) | `35.26 MiB` (`1` file) | `~14 MiB` | Packing `app.asar` eliminates `5,247` tiny `date-fns`/`pino` files that otherwise stall Windows Explorer unzip! |
| `SlimeVR-Bindings-Provider.exe` + `openvr_api.dll` | `1.10 MiB` | `~0.4 MiB` | Can also be copied from stock install to stay EV-signed |
| **Core Custom Payload (`slim_reuse.zip` measured total)** | **`~63.4 MiB`** | **`39.66 MiB`** | **Fits under Discord 50 MB Nitro Basic!** |
| Stock Electron Runtime (`electron.exe` + DLLs + `icudtl.dat` + `locales/en-US.pak` only) | `270.13 MiB` | `121.62 MiB` | `gui/node_modules/electron/dist/electron.exe` is **unsigned**; stock `slimevr.exe` is **EV-signed** |
| Stock Temurin 17 JRE (`jre\`) | `124.72 MiB` | `42.17 MiB` | Signed by `Eclipse.org Foundation, Inc.` |

---

## 3. Honest Comparison: Option A (Zero-Touch Portable) vs Option B (In-Place Swap)

### Option A: Zero-Touch Portable Folder (`Extract -> Double-click -> Test -> Delete Folder`)
Everything runs inside the extracted folder (e.g. `SlimeVR_Alpha_Beta\`). Zero edits to `C:\Program Files (x86)\SlimeVR Server\` and zero writes to `%APPDATA%\dev.slimevr.SlimeVR\`.

Three sub-variants exist for binary delivery:
- **Variant A1 ("Slim Reuse-Stock" Portable - `~39.7 MiB` ZIP):**
  Copies EV-signed `slimevr.exe` + Electron DLLs (`~270 MiB`, read-only!) from the friend's installed Electron-era SlimeVR into `.runtime\` on first launch (~0.5 s), reuses their `jre\bin\java.exe` (already firewall-allowed), and layers our custom `slimevr.jar` + `app.asar` + `portable.mjs` isolation shim on top.
  - *Prerequisite:* Friend must already have Electron-era SlimeVR (`v18+` / `v21.1.0`, standalone or Steam). Fails cleanly with instructions if they only have older Tauri-era SlimeVR (`<= v17`).
- **Variant A2 ("Semi-Portable" Bundled Electron + Stock JRE - `~161 MiB` ZIP):**
  Bundles `electron.exe` (`en-US` only) + custom JAR + `app.asar`, reusing only stock `jre\bin\java.exe` (or system Java 17+). Works even if friend runs Tauri-era SlimeVR, still avoids firewall prompts on `java.exe`, but `electron.exe` is unsigned (SmartScreen).
- **Variant A3 ("100% Standalone Zero-Prereq" Portable - `~203 MiB` ZIP):**
  Bundles `electron.exe` (`en-US` only) + Temurin 17 `jre\` + custom JAR + `app.asar` + bindings provider (`~440 MiB` extracted). Works on any Windows 10/11 x64 PC with zero prerequisites; still clones `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml` if present. Triggers first-run Firewall prompt for the bundled `jre\bin\java.exe` and SmartScreen on unsigned `electron.exe`/`.cmd`.

### Option B: In-Place Swap (`Install.cmd` / `Uninstall.cmd` with `.bak` Backup)
Copies `slimevr.jar` + `resources\app.asar` into `C:\Program Files (x86)\SlimeVR Server\` (renaming originals to `.bak`) and runs directly against `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml` (either mutating it or backing up & swapping `vrconfig.yml` too).

### Side-by-Side Comparison & Failure Mode Matrix

| Dimension / Failure Mode | Option A1 (Slim Portable, `~40 MiB`) | Option A3 (Standalone Portable, `~203 MiB`) | Option B (In-Place Swap `Install.cmd` / `Uninstall.cmd`) |
|---|---|---|---|
| **Writes to `Program Files`** | **0** (strictly read-only lookup/copy) | **0** | Overwrites `slimevr.jar` & `app.asar` in `Program Files` |
| **Writes to real `%APPDATA%`** | **0** (blocked by `portable.mjs` + `--user-data-dir`) | **0** (blocked by `portable.mjs` + `--user-data-dir`) | **HIGH RISK:** Directly mutates real `vrconfig.yml` & writes `ik_heading_config.yml` unless backup/restore is 100% crash-proof |
| **Friend deletes folder without uninstalling** | **100% clean & harmless** (deleting folder IS uninstall) | **100% clean & harmless** (deleting folder IS uninstall) | **BROKEN INSTALL:** `.bak` files deleted; beta binaries + mutated `vrconfig.yml` stuck in stock install; requires SlimeVR Web Installer repair |
| **UAC / Admin Prompt** | **None** | **None** | **Mandatory UAC elevation** to write `Program Files (x86)` |
| **Normal Desktop / Steam Shortcut** | Still launches untouched stock SlimeVR | Still launches untouched stock SlimeVR | Silently launches swapped beta; Steam "Verify files" or auto-update creates mixed JAR/GUI mismatch |
| **Windows Defender Firewall Prompt** | **None** (reuses whitelisted stock `jre\bin\java.exe`) | **Yes (1st run)** for new `<TEST_DIR>\jre\bin\java.exe` (if missed/cancelled, UDP `6969` trackers fail to connect!) | None if stock `jre\bin\java.exe` path unchanged |
| **SmartScreen / MOTW (Discord / GDrive ZIP)** | Only `.cmd` / `.ps1` get MOTW; `slimevr.exe` + `Bindings-Provider` are EV-signed from local disk | `.cmd`, unsigned `electron.exe`, and `Bindings-Provider.exe` get MOTW ("More info" -> "Run anyway") | `Install.cmd` gets MOTW + UAC prompt (two warning screens) |
| **`Filtering = OFF` handling** | Clones real `vrconfig.yml` once into `<TEST_DIR>\data\` and sets `filters: none / 0.0` **only on the clone** | Clones real `vrconfig.yml` once into `<TEST_DIR>\data\` and sets `filters: none / 0.0` **only on the clone** | Mutates real `vrconfig.yml` (`prediction 0.2 -> none`) or leaves friend stuck with `prediction 0.2` lag unless scripted backup succeeds |
| **Onboarding / UI preferences** | Clones `gui-settings.dat` into `<TEST_DIR>\data\` (`doneOnboarding: true`, theme, muted VRC warnings) | Clones `gui-settings.dat` into `<TEST_DIR>\data\` if present (or seeds `doneOnboarding: true`) | Uses real `gui-settings.dat` directly |
| **ZIP Size / Transfer** | **`~39.7 MiB`** (Discord Nitro Basic `< 50 MB`, fast download) | **`~203 MiB`** (Google Drive / GitHub / Nitro) | `~39.7 MiB` |
| **Works if friend has Tauri `<= v17` or no SlimeVR** | No (detects & tells user cleanly) | **Yes (Zero prerequisites)** | No |

**Honest Verdict:** **Never use Option B** for friend beta testing; the failure mode when a tester deletes the folder (or forgets `Uninstall.cmd`, or crashes mid-swap) leaves their production `Program Files` and `vrconfig.yml` corrupted.
**Use Option A** with the `portable.mjs` + `--user-data-dir` isolation architecture:
- Pick **Option A1 (`~39.7 MiB`)** when your friend already runs modern stock SlimeVR (`v18+` / `v21.1.0`, standalone or Steam): smallest download, zero UAC, zero Firewall popup, EV-signed `slimevr.exe`.
- Pick **Option A3 (`~203 MiB`)** if you are unsure what version they have installed (e.g. could be Tauri `<= v17`) or want guaranteed zero-prerequisite launch from Google Drive (just warn them to click **"Allow"** on the Windows Firewall prompt for OpenJDK!).

---

## 4. Recommended Concrete Package Design (Option A1, with A3 Drop-In Note)

### 4.1 Folder Layout Inside the ZIP (`SlimeVR_Alpha_v1_Portable.zip`, `~39.7 MiB`)
```text
SlimeVR_Alpha_v1_Portable/
|-- Start_SlimeVR_Beta.cmd         (Double-click entry: single-instance check + launches PowerShell bootstrap)
|-- launch_beta.ps1                (Finds stock SlimeVR, syncs .runtime, clones+patches config, starts GUI)
|-- README_FRIEND.txt              (3-line quickstart + "Filtering=OFF" note + "Delete folder to uninstall")
|-- slimevr.jar                    (Custom alpha/v1 fat JAR, ~27.0 MiB)
|-- app/
    |-- app.asar                   (Custom gui/out + prod node_modules + portable.mjs shim, ~35.3 MiB)
    |-- app.asar.unpacked/
        |-- out/main/chunks/JavaVersion-mRrLWrXm.jar
```
*(In **Option A3**, `.runtime/` contains pre-bundled `electron.exe` + Electron DLLs/PAKs + `locales/en-US.pak` + `SlimeVR-Bindings-Provider.exe` + `openvr_api.dll`, and `jre/` contains pre-bundled Temurin 17, eliminating stock install discovery.)*

### 4.2 Exact First-Launch & Isolation Behavior (`launch_beta.ps1`)
1. **Single-Instance Guard (Port Check):**
   Check TCP port `21110` and UDP port `6969` (`Get-NetTCPConnection` / `Get-NetUDPEndpoint`). If busy, display a clear red message: *"Stock SlimeVR is currently running. Please quit SlimeVR completely (check system tray) and double-click Start_SlimeVR_Beta.cmd again."* and pause.
2. **Read-Only Stock SlimeVR Discovery (Option A1):**
   Search in order:
   - `C:\Program Files (x86)\SlimeVR Server` and `C:\Program Files\SlimeVR Server`
   - Registry Uninstall keys (`HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*` and `HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*` where `DisplayName -like "*SlimeVR*"`)
   - Steam `HKCU:\Software\Valve\Steam\SteamPath` + `steamapps\libraryfolders.vdf` -> `\steamapps\common\SlimeVR\x64\SlimeVR`
   Verify both `<StockDir>\jre\bin\java.exe` (version >= 17) AND `<StockDir>\slimevr.exe` + `<StockDir>\icudtl.dat` (proving Electron-era SlimeVR, not Tauri!). If missing or Tauri-era, fail cleanly explaining why and pointing to Option A3.
3. **Populate `<TEST_DIR>\.runtime\` (Read-Only Copy from Stock, 0 Edits to Stock):**
   If `<TEST_DIR>\.runtime\slimevr.exe` is missing or its timestamp/size differs from `<StockDir>\slimevr.exe`, copy ONLY:
   - `slimevr.exe`, `*.dll`, `*.pak`, `*.dat`, `*.bin`, `vk_swiftshader_icd.json`, `locales\en-US.pak` into `<TEST_DIR>\.runtime\`
   - Copy `SlimeVR-Bindings-Provider.exe` + `openvr_api.dll` from `<StockDir>` into `<TEST_DIR>\` (preserving `SlimeVR B.V.` EV signature; if omitted in A3, include them in the ZIP)
   - Copy `<TEST_DIR>\app\app.asar` (+ `app.asar.unpacked`) into `<TEST_DIR>\.runtime\resources\`.
   - Note: Never copy `stock\slimevr.jar` into `.runtime\`; pass `--path "%TEST_DIR%"` so `findServerJar()` (`paths.ts:114`) always loads `<TEST_DIR>\slimevr.jar` and sets `cwd = <TEST_DIR>`.
4. **One-Time Safe Config Cloning + Isolated `Filtering = OFF` Patch:**
   Target folder: `$isoData = "<TEST_DIR>\data\dev.slimevr.SlimeVR"` (created if missing).
   - **If `"$isoData\vrconfig.yml"` does NOT exist yet:**
     - Check `"$env:APPDATA\dev.slimevr.SlimeVR\vrconfig.yml"` (read-only!).
     - If found:
       - Copy raw original to `"$isoData\vrconfig.before_beta.yml"` (backup inside test folder).
       - Copy to `"$isoData\vrconfig.yml"` and update ONLY the top-level `filters:` YAML block (`type: "none"`, `amount: 0.0`) using a strict top-level key state-machine (indent `0` `filters:` -> indent `2` `type:` and `amount:`, preserving all trackers, mounting orientations, `skeleton.offsets`, `bridges`, `keybindings`, and `vrcConfig`).
       - Print confirmation: *"Cloned your trackers & proportions into local test folder and set Filtering = OFF on the test copy only (your real SlimeVR config was not touched)."*
   - **If `"$isoData\gui-settings.dat"` does NOT exist yet:**
     - If `"$env:APPDATA\dev.slimevr.SlimeVR\gui-settings.dat"` exists, copy it (keeps `doneOnboarding: true`, theme, language, muted VRC warnings).
     - Otherwise write minimal `{"doneOnboarding": true}` so a fresh tester skips the onboarding wizard.
5. **Isolated Launch:**
   - Clear `_JAVA_OPTIONS` and `JAVA_TOOL_OPTIONS` (`index.ts:374` aborts if either is set).
   - Set `JAVA_HOME=<StockDir>\jre` (or `<TEST_DIR>\jre` in A3).
   - Set `SLIMEVR_PORTABLE_APPDATA=<TEST_DIR>\data`.
   - Launch:
     ```bat
     "%TEST_DIR%\.runtime\slimevr.exe" _ --user-data-dir="%TEST_DIR%\data\dev.slimevr.SlimeVR\electron" --path "%TEST_DIR%"
     ```
   - Wait or detach cleanly; do NOT pass `--steam` or `--install`.

### 4.3 Edge Cases & Mitigations
- **Windows Explorer SmartScreen (`Zone.Identifier`):** Remind the friend in `README_FRIEND.txt`: if Windows asks *"Windows protected your PC"*, click **More info -> Run anyway** (or right-click the `.zip` -> Properties -> check **Unblock** before extracting). In `Start_SlimeVR_Beta.cmd`, invoke PowerShell with `-NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_beta.ps1"` so Windows `RemoteSigned` policy does not block `launch_beta.ps1`.
- **Spaces or Unicode in Extract Path (e.g. `C:\Users\First Last\Downloads\...`):** Always quote `"%TEST_DIR%"` and `"$isoData"` in `.cmd` and PowerShell arguments.
- **Re-running After First Test:** Because `vrconfig.yml` already exists in `<TEST_DIR>\data\dev.slimevr.SlimeVR\` on run #2+, `launch_beta.ps1` does NOT re-clone or overwrite the friend's beta adjustments or `ik_heading_config.yml` (learned 3D strap offsets and Smart Tracking toggles persist across beta launches!). If they want a fresh clone from stock, they just delete `<TEST_DIR>\data\`.
- **Uninstalling:** Close SlimeVR, delete `<TEST_DIR>`. Zero registry keys, zero Program Files edits, zero `%APPDATA%` edits, zero SteamVR edits remain.

---

## 5. Safe Self-Test Protocol on Nikki's PC Before Sending

1. **Snapshot Baseline (Read-Only):** Record SHA-256 + `LastWriteTime` of:
   - `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml`
   - `%APPDATA%\dev.slimevr.SlimeVR\ik_heading_config.yml`
   - `%APPDATA%\dev.slimevr.SlimeVR\gui-settings.dat`
   - `C:\Program Files (x86)\SlimeVR Server\slimevr.jar` and `resources\app.asar`
2. **Build & Extract ZIP into Scratch Test Dir:** Extract the built ZIP into `archived scratch artifact` (or Desktop).
3. **Test Conflict Guard:** With stock SlimeVR running, double-click `Start_SlimeVR_Beta.cmd` -> verify it catches port `21110` busy and exits cleanly without touching anything.
4. **Test Real Launch & Isolation:** Quit stock SlimeVR, double-click `Start_SlimeVR_Beta.cmd` -> verify:
   - Custom GUI opens directly on Home (onboarding skipped) with `SmartTrackingBar` visible.
   - Trackers & proportions match Nikki's stock config, and Settings -> General -> Filtering shows **None (0%)**.
   - Toggle a Smart Tracking setting, close the SlimeVR window, verify `java.exe` exits cleanly (port `21110` free).
   - Check `<TEST_DIR>\data\dev.slimevr.SlimeVR\` contains `vrconfig.yml`, `ik_heading_config.yml`, `gui-settings.dat`, `logs\`, `electron\`.
5. **Verify Zero Contamination:** Re-check SHA-256 and `LastWriteTime` of all files in real `%APPDATA%\dev.slimevr.SlimeVR\` and `C:\Program Files (x86)\SlimeVR Server\` -> must be **100% identical** (even `slimevr-gui.log` and `.window-state.json` must have untouched timestamps!).
6. **Test Cleanup:** Delete `smoke_test\`, launch regular stock SlimeVR from Start Menu -> verify original `Filtering` setting (`prediction 0.2` or Nikki's previous value) and normal operation are completely intact.
7. **Note on `HighRateRecorder`:** During smoke testing and for the friend, do NOT click `[200Hz]` record (`HighRateRecorder.kt:64` defaults to `E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\sessions_highrate`).
