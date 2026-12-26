"""Build zero-trace portable packages (Windows ZIP and Linux x86_64 .tar.gz) for custom SlimeVR-Server.

Packages:
  - Custom `SlimeVR-Server/dist/slimevr.jar`
  - Custom `SlimeVR-Server/gui/out/` + production `node_modules` + cross-platform `portable.mjs`
    isolation shim packed into `resources/app.asar`
  - Windows: `Start_SlimeVR_Beta.cmd`, `resources/launch_beta.ps1`, `README_FIRST.txt`
  - Linux x64: official Electron runtime + `Start_SlimeVR_Beta.sh`, `Start_Server_Headless.sh`,
    `69-slimevr-devices.rules`, and `README_LINUX.txt`

Strictly read-only on `SlimeVR-Server` sources, stock `Program Files`, and `%APPDATA%`.
Outputs go only under `SlimeVR-Server/dist/` (which is gitignored).

Usage:
  C:\\Users\\manok\\anaconda3\\python.exe tools\\build_portable_zip.py [--target windows|linux|all]
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile


TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
DEFAULT_SERVER_DIR = PROJ_ROOT.parent / "SlimeVR-Server"
DEFAULT_CACHE_DIR = PROJ_ROOT / "processing_cache" / "electron_linux_cache"
LICENSE_FILENAMES: tuple[str, ...] = ("LICENSE-MIT", "LICENSE-APACHE")

PORTABLE_MJS = """import { app } from 'electron';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';

const portableAppData = process.env.SLIMEVR_PORTABLE_APPDATA;
if (portableAppData) {
  mkdirSync(portableAppData, { recursive: true });
  process.env.APPDATA = portableAppData;
  if (process.platform === 'linux') {
    process.env.XDG_CONFIG_HOME = portableAppData;
    process.env.XDG_DATA_HOME = portableAppData;
  }
  app.setPath('appData', portableAppData);
  app.setPath('userData', join(portableAppData, 'dev.slimevr.SlimeVR'));
  app.setPath('sessionData', join(portableAppData, 'dev.slimevr.SlimeVR', 'electron'));
}
await import('./index.js');
"""

START_CMD = """@echo off
setlocal
set "PORTABLE_DIR=%~dp0"
if "%PORTABLE_DIR:~-1%"=="\\" set "PORTABLE_DIR=%PORTABLE_DIR:~0,-1%"
set "SLIMEVR_RECORDER_DIR=%PORTABLE_DIR%\\recordings"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PORTABLE_DIR%\\resources\\launch_beta.ps1" -PortableRoot "%PORTABLE_DIR%"
if errorlevel 1 (
    echo.
    pause
    exit /b 1
)
endlocal
exit /b 0
"""

README_FIRST = """SlimeVR Custom Beta (SHARK alpha/v2) - Zero-Trace Portable Edition
====================================================================
1. Close normal SlimeVR completely (check the system tray icon).
2. Double-click Start_SlimeVR_Beta.cmd (if SmartScreen asks: More info -> Run anyway).
3. First launch clones your trackers & proportions locally with Filtering = OFF.
4. Launch SteamVR as normal; your existing SlimeVR driver connects automatically.
5. When done testing, close SlimeVR and delete this entire folder.
Your original SlimeVR install and %APPDATA% settings remain 100% untouched.
Optional custom SteamVR driver: see custom_driver\\README.txt. Close SteamVR and run
custom_driver\\Install_Custom_Driver.cmd to forward headset/controller velocities for
cleaner optical timestamps (creates a stock backup automatically; revert anytime with
custom_driver\\Restore_Original_Driver.cmd).
Optional recording: click [200Hz] on the Home bar; files save into the "recordings" folder right here so you can zip and send them.
"""

LAUNCH_BETA_PS1 = r"""[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$PortableRoot
)

$ErrorActionPreference = 'Stop'

function Fail-Friendly([string]$Message) {
    Write-Host ""
    Write-Host "[ERROR] $Message" -ForegroundColor Red
    exit 1
}

function Test-PortsFree {
    $ipProps = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties()
    $tcpPorts = @($ipProps.GetActiveTcpListeners() | ForEach-Object { $_.Port })
    $udpPorts = @($ipProps.GetActiveUdpListeners() | ForEach-Object { $_.Port })
    $busy = @()
    if ($tcpPorts -contains 21110) { $busy += 'TCP 21110 (SolarXR)' }
    if ($tcpPorts -contains 21111) { $busy += 'TCP 21111 (IK Sideband)' }
    if ($udpPorts -contains 6969)  { $busy += 'UDP 6969 (Trackers)' }
    if ($busy.Count -gt 0) {
        Fail-Friendly ("Another SlimeVR Server is currently running (" + ($busy -join ', ') + ").`nPlease close normal SlimeVR completely (check the system tray icon) and double-click Start_SlimeVR_Beta.cmd again.")
    }
}

function Get-StockCandidates {
    $cands = New-Object System.Collections.Generic.List[string]
    $cands.Add('C:\Program Files (x86)\SlimeVR Server')
    $cands.Add('C:\Program Files\SlimeVR Server')

    $uninstRoots = @(
        'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*'
    )
    foreach ($root in $uninstRoots) {
        Get-ItemProperty $root -ErrorAction SilentlyContinue | Where-Object {
            $_.DisplayName -like '*SlimeVR*' -and $_.InstallLocation
        } | ForEach-Object {
            $cands.Add($_.InstallLocation.TrimEnd('\'))
        }
    }

    $steamKey = Get-ItemProperty 'HKCU:\Software\Valve\Steam' -ErrorAction SilentlyContinue
    if ($steamKey -and $steamKey.SteamPath) {
        $steamMain = ($steamKey.SteamPath -replace '/', '\').TrimEnd('\')
        $cands.Add("$steamMain\steamapps\common\SlimeVR\x64\SlimeVR")
        $vdf = "$steamMain\steamapps\libraryfolders.vdf"
        if (Test-Path $vdf) {
            $vdfMatches = Select-String -Path $vdf -Pattern '"path"\s+"(.+?)"' -AllMatches
            foreach ($m in $vdfMatches.Matches) {
                $lib = ($m.Groups[1].Value -replace '\\\\', '\').TrimEnd('\')
                $cands.Add("$lib\steamapps\common\SlimeVR\x64\SlimeVR")
            }
        }
    }

    return $cands | Select-Object -Unique
}

function Find-StockSlimeVR {
    $foundTauri = $null
    $foundMissingJre = $null
    foreach ($dir in (Get-StockCandidates)) {
        if (-not $dir -or -not (Test-Path $dir)) { continue }
        $exe = Join-Path $dir 'slimevr.exe'
        if (-not (Test-Path $exe)) { continue }
        $isElectron = (Test-Path (Join-Path $dir 'icudtl.dat')) -and (Test-Path (Join-Path $dir 'resources.pak'))
        if (-not $isElectron) {
            if (-not $foundTauri) { $foundTauri = $dir }
            continue
        }
        $javaExe = Join-Path $dir 'jre\bin\java.exe'
        if (-not (Test-Path $javaExe)) {
            if (-not $foundMissingJre) { $foundMissingJre = $dir }
            continue
        }
        $relFile = Join-Path $dir 'jre\release'
        if (Test-Path $relFile) {
            $relText = Get-Content $relFile -Raw -ErrorAction SilentlyContinue
            if ($relText -match 'JAVA_VERSION="(\d+)') {
                if ([int]$Matches[1] -lt 17) {
                    if (-not $foundMissingJre) { $foundMissingJre = $dir }
                    continue
                }
            }
        }
        return $dir
    }

    if ($foundTauri) {
        Fail-Friendly "Found SlimeVR at '$foundTauri', but it is an older Tauri release (< v18). Please update stock SlimeVR (v18+ / v21.1.0) at 'C:\Program Files (x86)\SlimeVR Server\' and retry."
    }
    if ($foundMissingJre) {
        Fail-Friendly "Found Electron SlimeVR at '$foundMissingJre', but bundled Java 17+ was not found at 'jre\bin\java.exe'."
    }
    Fail-Friendly "Could not find a stock SlimeVR installation (checked 'C:\Program Files (x86)\SlimeVR Server\slimevr.exe' + 'jre\bin\java.exe', Registry, and Steam). Please install stock SlimeVR v21.1.0+ first."
}

function Sync-FileIfChanged([string]$Src, [string]$Dst) {
    if (-not (Test-Path $Src)) { return }
    $srcInfo = Get-Item $Src
    if (Test-Path $Dst) {
        $dstInfo = Get-Item $Dst
        if ($srcInfo.Length -eq $dstInfo.Length -and $srcInfo.LastWriteTimeUtc -eq $dstInfo.LastWriteTimeUtc) {
            return
        }
    }
    $parent = Split-Path -Parent $Dst
    if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    Copy-Item -Path $Src -Destination $Dst -Force
}

function Sync-DirectoryTree([string]$SrcDir, [string]$DstDir) {
    if (-not (Test-Path $SrcDir)) { return }
    Get-ChildItem -Path $SrcDir -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($SrcDir.Length).TrimStart('\')
        Sync-FileIfChanged $_.FullName (Join-Path $DstDir $rel)
    }
}

function Convert-VrConfigCleanPortable([string]$RawText) {
    $useCrLf = $RawText.Contains("`r`n")
    $nl = if ($useCrLf) { "`r`n" } else { "`n" }
    $lines = $RawText -split "\r?\n"

    $trackersLines = New-Object System.Collections.Generic.List[string]
    $skeletonOffsetsLines = New-Object System.Collections.Generic.List[string]
    $skeletonHmdHeight = $null
    $tapLines = New-Object System.Collections.Generic.List[string]
    $modelVersionLine = 'modelVersion: "15"'

    $allowedTapKeys = @{
        'yawResetTaps'         = $true
        'yawResetTracker'      = $true
        'yawResetEnabled'      = $true
        'fullResetEnabled'     = $true
        'mountingResetEnabled' = $true
        'fullResetTaps'        = $true
        'fullResetTracker'     = $true
        'mountingResetTaps'    = $true
        'mountingResetTracker' = $true
    }
    $seenTapKeys = @{}

    $section = ''
    $inSkelOffsets = $false
    $skelOffsetsIndent = -1

    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        $trimmed = $line.Trim()

        if ($trimmed -eq '---' -or $trimmed -eq '...') {
            $section = ''
            $inSkelOffsets = $false
            continue
        }

        if ($line -match '^([A-Za-z0-9_]+)\s*:(.*)$') {
            $topKey = $Matches[1]
            $topRest = $Matches[2]
            $inSkelOffsets = $false
            $skelOffsetsIndent = -1
            if ($topKey -eq 'modelVersion') {
                $modelVersionLine = $line.TrimEnd()
                $section = ''
            } elseif ($topKey -eq 'trackers') {
                $trackersLines.Clear()
                $trackersLines.Add($line.TrimEnd())
                $section = if ($topRest.Trim() -eq '' -or $topRest.Trim().StartsWith('#')) { 'trackers' } else { '' }
            } elseif ($topKey -eq 'skeleton') {
                $section = if ($topRest.Trim() -eq '' -or $topRest.Trim().StartsWith('#')) { 'skeleton' } else { '' }
            } elseif ($topKey -eq 'tapDetection') {
                $section = if ($topRest.Trim() -eq '' -or $topRest.Trim().StartsWith('#')) { 'tapDetection' } else { '' }
            } else {
                $section = ''
            }
            continue
        }

        if ($trimmed -eq '' -or $trimmed.StartsWith('#')) {
            continue
        }

        if ($section -eq 'trackers') {
            $trackersLines.Add($line.TrimEnd())
        } elseif ($section -eq 'skeleton') {
            $indent = $line.Length - $line.TrimStart(' ').Length
            if ($inSkelOffsets) {
                if ($indent -gt $skelOffsetsIndent) {
                    $skeletonOffsetsLines.Add($line.TrimEnd())
                    continue
                }
                $inSkelOffsets = $false
            }
            if ($line -match '^(\s+)offsets\s*:(.*)$') {
                $offIndent = $Matches[1].Length
                $offRest = $Matches[2].Trim()
                $skeletonOffsetsLines.Clear()
                $skeletonOffsetsLines.Add($line.TrimEnd())
                if ($offRest -eq '' -or $offRest.StartsWith('#')) {
                    $inSkelOffsets = $true
                    $skelOffsetsIndent = $offIndent
                }
            } elseif ($line -match '^\s+hmdHeight\s*:\s*(\S+.*)$') {
                $skeletonHmdHeight = '  hmdHeight: ' + $Matches[1].Trim()
            }
        } elseif ($section -eq 'tapDetection') {
            if ($line -match '^\s+([A-Za-z0-9_]+)\s*:\s*(.*)$') {
                $tk = $Matches[1]
                $tv = $Matches[2].Trim()
                if ($allowedTapKeys.ContainsKey($tk) -and -not $seenTapKeys.ContainsKey($tk)) {
                    $seenTapKeys[$tk] = $true
                    $tapLines.Add("  ${tk}: ${tv}")
                }
            }
        }
    }

    $out = New-Object System.Collections.Generic.List[string]
    $out.Add('---')
    $out.Add('filters:')
    $out.Add('  type: "none"')
    $out.Add('  amount: 0.0')
    $out.Add('tapDetection:')
    $out.Add('  yawResetDelay: 2.0')
    foreach ($tl in $tapLines) { $out.Add($tl) }
    if ($skeletonOffsetsLines.Count -gt 0 -or $null -ne $skeletonHmdHeight) {
        $out.Add('skeleton:')
        foreach ($sl in $skeletonOffsetsLines) { $out.Add($sl) }
        if ($null -ne $skeletonHmdHeight) { $out.Add($skeletonHmdHeight) }
    }
    foreach ($trl in $trackersLines) { $out.Add($trl) }
    $out.Add($modelVersionLine)
    return ($out -join $nl) + $nl
}

function Convert-IkHeadingConfigPortable([string]$RawText) {
    $useCrLf = $RawText.Contains("`r`n")
    $nl = if ($useCrLf) { "`r`n" } else { "`n" }
    $lines = $RawText -split "\r?\n"
    $out = New-Object System.Collections.Generic.List[string]
    $sawGuard = $false
    foreach ($line in $lines) {
        if ($line -match '^(\s*)poseDisagreementGuardEnabled\s*:') {
            $out.Add(($Matches[1]) + 'poseDisagreementGuardEnabled: false')
            $sawGuard = $true
        } else {
            $out.Add($line)
        }
    }
    if (-not $sawGuard) {
        while ($out.Count -gt 0 -and $out[$out.Count - 1] -eq '') { $out.RemoveAt($out.Count - 1) }
        $out.Add('poseDisagreementGuardEnabled: false')
    }
    return ($out -join $nl).TrimEnd("`r", "`n") + $nl
}

# 1. Verify SlimeVR ports are free
Test-PortsFree

# 2. Verify payload files exist
$customJar = Join-Path $PortableRoot 'slimevr.jar'
$srcResources = Join-Path $PortableRoot 'resources'
$srcAsar = Join-Path $srcResources 'app.asar'
if (-not (Test-Path $customJar)) { Fail-Friendly "Missing custom slimevr.jar at '$customJar'." }
if (-not (Test-Path $srcAsar))   { Fail-Friendly "Missing custom resources\app.asar at '$srcAsar'." }

# 3. Locate stock Electron SlimeVR + JRE (read-only)
$stockDir = Find-StockSlimeVR
Write-Host "Using stock SlimeVR runtime (read-only): $stockDir"

# 4. Sync EV-signed Electron runtime into .runtime\
$runtimeDir = Join-Path $PortableRoot '.runtime'
New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null

$patterns = @('slimevr.exe', '*.dll', '*.pak', '*.dat', '*.bin', 'vk_swiftshader_icd.json')
foreach ($pat in $patterns) {
    Get-ChildItem -Path $stockDir -Filter $pat -File -ErrorAction SilentlyContinue | ForEach-Object {
        Sync-FileIfChanged $_.FullName (Join-Path $runtimeDir $_.Name)
    }
}
Sync-FileIfChanged (Join-Path $stockDir 'SlimeVR-Bindings-Provider.exe') (Join-Path $runtimeDir 'SlimeVR-Bindings-Provider.exe')
$stockLocales = Join-Path $stockDir 'locales'
if (Test-Path $stockLocales) {
    Get-ChildItem -Path $stockLocales -Filter '*.pak' -File | ForEach-Object {
        Sync-FileIfChanged $_.FullName (Join-Path (Join-Path $runtimeDir 'locales') $_.Name)
    }
}
$dstResources = Join-Path $runtimeDir 'resources'
Sync-FileIfChanged $srcAsar (Join-Path $dstResources 'app.asar')
$srcUnpacked = Join-Path $srcResources 'app.asar.unpacked'
if (Test-Path $srcUnpacked) {
    Sync-DirectoryTree $srcUnpacked (Join-Path $dstResources 'app.asar.unpacked')
}

# 5. First-run only: cleanly migrate hardware/body/tap preferences into isolated data\ with verified SHARK defaults
$realSlimeDir = Join-Path $env:APPDATA 'dev.slimevr.SlimeVR'
$isoDataRoot = Join-Path $PortableRoot 'data'
$isoSlimeDir = Join-Path $isoDataRoot 'dev.slimevr.SlimeVR'
$isoElectronDir = Join-Path $isoSlimeDir 'electron'
New-Item -ItemType Directory -Force -Path $isoElectronDir | Out-Null

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$isoVrConfig = Join-Path $isoSlimeDir 'vrconfig.yml'
if (-not (Test-Path $isoVrConfig)) {
    $realVrConfig = Join-Path $realSlimeDir 'vrconfig.yml'
    if (Test-Path $realVrConfig) {
        $raw = [System.IO.File]::ReadAllText($realVrConfig, [System.Text.Encoding]::UTF8)
        [System.IO.File]::WriteAllText((Join-Path $isoSlimeDir 'vrconfig.stock_snapshot.yml'), $raw, $utf8NoBom)
        $patched = Convert-VrConfigCleanPortable $raw
        [System.IO.File]::WriteAllText($isoVrConfig, $patched, $utf8NoBom)
        Write-Host "Migrated trackers, skeleton proportions, and tap triggers locally with clean SHARK defaults."
    } else {
        $minimal = "---`r`nfilters:`r`n  type: `"none`"`r`n  amount: 0.0`r`ntapDetection:`r`n  yawResetDelay: 2.0`r`nmodelVersion: `"15`"`r`n"
        [System.IO.File]::WriteAllText($isoVrConfig, $minimal, $utf8NoBom)
        Write-Host "Created fresh local vrconfig.yml with clean SHARK defaults."
    }
}

$isoGuiSettings = Join-Path $isoSlimeDir 'gui-settings.dat'
if (-not (Test-Path $isoGuiSettings)) {
    $realGuiSettings = Join-Path $realSlimeDir 'gui-settings.dat'
    if (Test-Path $realGuiSettings) {
        Copy-Item -Path $realGuiSettings -Destination $isoGuiSettings -Force
    } else {
        [System.IO.File]::WriteAllText($isoGuiSettings, "{`n  `"doneOnboarding`": true`n}`n", $utf8NoBom)
    }
}

$isoIkConfig = Join-Path $isoSlimeDir 'ik_heading_config.yml'
if (-not (Test-Path $isoIkConfig)) {
    $realIkConfig = Join-Path $realSlimeDir 'ik_heading_config.yml'
    if (Test-Path $realIkConfig) {
        $rawIk = [System.IO.File]::ReadAllText($realIkConfig, [System.Text.Encoding]::UTF8)
        [System.IO.File]::WriteAllText((Join-Path $isoSlimeDir 'ik_heading_config.stock_snapshot.yml'), $rawIk, $utf8NoBom)
        $patchedIk = Convert-IkHeadingConfigPortable $rawIk
        [System.IO.File]::WriteAllText($isoIkConfig, $patchedIk, $utf8NoBom)
        Write-Host "Cloned ik_heading_config.yml locally with poseDisagreementGuardEnabled = false."
    }
}

# 6. Launch EV-signed runtime\slimevr.exe detached from console with isolated AppData and custom slimevr.jar
Remove-Item Env:_JAVA_OPTIONS -ErrorAction SilentlyContinue
Remove-Item Env:JAVA_TOOL_OPTIONS -ErrorAction SilentlyContinue
$env:JAVA_HOME = Join-Path $stockDir 'jre'
$env:SLIMEVR_PORTABLE_APPDATA = $isoDataRoot
$env:APPDATA = $isoDataRoot
if (-not $env:SLIMEVR_RECORDER_DIR -or [string]::IsNullOrWhiteSpace($env:SLIMEVR_RECORDER_DIR)) {
    $env:SLIMEVR_RECORDER_DIR = Join-Path $PortableRoot 'recordings'
}
$env:PATH = "$runtimeDir;" + $env:PATH

$slimeExe = Join-Path $runtimeDir 'slimevr.exe'
$argStr = "_ `"--user-data-dir=$isoElectronDir`" --path `"$PortableRoot`""
Write-Host "Launching Portable SlimeVR..."
$proc = Start-Process -FilePath $slimeExe -ArgumentList $argStr -WorkingDirectory $PortableRoot -PassThru
Start-Sleep -Milliseconds 1200
if ($proc.HasExited) {
    Fail-Friendly "SlimeVR exited immediately with code $($proc.ExitCode)."
}
exit 0
"""

LINUX_COMMON_SH = r"""# Shared helpers for zero-trace portable SlimeVR Linux launchers (pure POSIX/bash, read-only on user home configs).

fail_friendly() {
  printf '\n[ERROR] %s\n' "$1" >&2
  exit 1
}

resolve_portable_dir() {
  local script_path="$1"
  local script_dir target
  while [ -L "$script_path" ]; do
    script_dir="$(cd -P "$(dirname "$script_path")" && pwd)"
    target="$(readlink "$script_path")"
    case "$target" in
      /*) script_path="$target" ;;
      *) script_path="$script_dir/$target" ;;
    esac
  done
  cd -P "$(dirname "$script_path")" && pwd
}

check_ports_free() {
  command -v ss >/dev/null 2>&1 || return 0
  local tcp_listen udp_listen busy=""
  tcp_listen="$(ss -H -tln 2>/dev/null || true)"
  udp_listen="$(ss -H -uln 2>/dev/null || true)"
  if printf '%s\n' "$tcp_listen" | grep -qE ':21110([[:space:]]|$)'; then
    busy="${busy}TCP 21110 (SolarXR), "
  fi
  if printf '%s\n' "$tcp_listen" | grep -qE ':21111([[:space:]]|$)'; then
    busy="${busy}TCP 21111 (IK Sideband), "
  fi
  if printf '%s\n' "$udp_listen" | grep -qE ':6969([[:space:]]|$)'; then
    busy="${busy}UDP 6969 (Trackers), "
  fi
  if [ -n "$busy" ]; then
    busy="${busy%, }"
    fail_friendly "Another SlimeVR Server is already running ($busy). Close stock SlimeVR first and retry."
  fi
}

get_java_major() {
  local jbin="$1"
  [ -x "$jbin" ] || return 1
  local ver_line ver major rest
  ver_line="$("$jbin" -version 2>&1 | head -n 1 || true)"
  ver="$(printf '%s\n' "$ver_line" | sed -n 's/.*"\([^"]*\)".*/\1/p')"
  [ -n "$ver" ] || return 1
  major="${ver%%.*}"
  if [ "$major" = "1" ]; then
    rest="${ver#1.}"
    major="${rest%%.*}"
  fi
  major="${major%%-*}"
  major="${major%%+*}"
  case "$major" in
    ''|*[!0-9]*) return 1 ;;
  esac
  printf '%s\n' "$major"
}

find_java_17() {
  local portable_dir="$1"
  local major cand sys_java
  if [ -n "${SLIMEVR_JAVA_BIN:-}" ]; then
    major="$(get_java_major "$SLIMEVR_JAVA_BIN" || true)"
    if [ -n "$major" ] && [ "$major" -ge 17 ]; then
      printf '%s\n' "$SLIMEVR_JAVA_BIN"
      return 0
    fi
    fail_friendly "SLIMEVR_JAVA_BIN='$SLIMEVR_JAVA_BIN' is missing or older than Java 17."
  fi

  local -a candidates=(
    "$portable_dir/jre/bin/java"
  )
  sys_java="$(command -v java 2>/dev/null || true)"
  if [ -n "$sys_java" ]; then
    candidates+=("$sys_java")
  fi
  candidates+=(
    "/usr/lib/jvm/java-17-openjdk/bin/java"
    "/usr/lib/jvm/java-21-openjdk/bin/java"
    "/usr/lib/jvm/default/bin/java"
    "/usr/lib/jvm/default-runtime/bin/java"
    "/usr/share/slimevr/jre/bin/java"
    "/opt/slimevr/jre/bin/java"
    "/opt/SlimeVR/jre/bin/java"
  )
  for cand in /usr/lib/jvm/*/bin/java; do
    [ -e "$cand" ] && candidates+=("$cand")
  done

  for cand in "${candidates[@]}"; do
    [ -n "$cand" ] || continue
    major="$(get_java_major "$cand" || true)"
    if [ -n "$major" ] && [ "$major" -ge 17 ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done

  fail_friendly "Java 17+ was not found (checked SLIMEVR_JAVA_BIN, system java, /usr/lib/jvm/*, stock SlimeVR JRE). Install on CachyOS / Arch Linux with: sudo pacman -S jre17-openjdk"
}

export_java_env() {
  local jbin="$1"
  local jreal jhome
  unset _JAVA_OPTIONS JAVA_TOOL_OPTIONS
  jreal="$(readlink -f "$jbin" 2>/dev/null || printf '%s' "$jbin")"
  jhome="$(dirname "$(dirname "$jreal")")"
  if [ -x "$jhome/bin/java" ]; then
    export JAVA_HOME="$jhome"
  else
    export JAVA_HOME="$(dirname "$(dirname "$jbin")")"
  fi
  export PATH="$(dirname "$jbin"):$PATH"
}

migrate_vrconfig_clean_portable() {
  local src_file="$1"
  local dst_file="$2"
  awk '
    BEGIN {
      section = "";
      in_skel_offsets = 0;
      skel_offsets_indent = -1;
      n_trk = 0;
      n_off = 0;
      n_tap = 0;
      hmd_height = "";
      model_ver = "modelVersion: \"15\"";
      allowed["yawResetTaps"] = 1;
      allowed["yawResetTracker"] = 1;
      allowed["yawResetEnabled"] = 1;
      allowed["fullResetEnabled"] = 1;
      allowed["mountingResetEnabled"] = 1;
      allowed["fullResetTaps"] = 1;
      allowed["fullResetTracker"] = 1;
      allowed["mountingResetTaps"] = 1;
      allowed["mountingResetTracker"] = 1;
    }
    {
      sub(/\r$/, "");
      line = $0;
      trimmed = line;
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", trimmed);
      if (trimmed == "---" || trimmed == "...") {
        section = "";
        in_skel_offsets = 0;
        next;
      }
      if (line ~ /^[A-Za-z0-9_]+[[:space:]]*:/) {
        sub(/[[:space:]]+$/, "", line);
        pos = index(line, ":");
        top_key = substr(line, 1, pos - 1);
        gsub(/[[:space:]]+$/, "", top_key);
        top_rest = substr(line, pos + 1);
        gsub(/^[[:space:]]+/, "", top_rest);
        in_skel_offsets = 0;
        skel_offsets_indent = -1;
        if (top_key == "modelVersion") {
          model_ver = line;
          section = "";
        } else if (top_key == "trackers") {
          n_trk = 0;
          trk[++n_trk] = line;
          section = (top_rest == "" || substr(top_rest, 1, 1) == "#") ? "trackers" : "";
        } else if (top_key == "skeleton") {
          section = (top_rest == "" || substr(top_rest, 1, 1) == "#") ? "skeleton" : "";
        } else if (top_key == "tapDetection") {
          section = (top_rest == "" || substr(top_rest, 1, 1) == "#") ? "tapDetection" : "";
        } else {
          section = "";
        }
        next;
      }
      if (trimmed == "" || substr(trimmed, 1, 1) == "#") next;
      sub(/[[:space:]]+$/, "", line);
      if (section == "trackers") {
        trk[++n_trk] = line;
      } else if (section == "skeleton") {
        match(line, /^[ ]*/);
        indent = RLENGTH;
        if (in_skel_offsets) {
          if (indent > skel_offsets_indent) {
            off[++n_off] = line;
            next;
          }
          in_skel_offsets = 0;
        }
        if (line ~ /^[[:space:]]+offsets[[:space:]]*:/) {
          pos = index(line, ":");
          orest = substr(line, pos + 1);
          gsub(/^[[:space:]]+/, "", orest);
          n_off = 0;
          off[++n_off] = line;
          if (orest == "" || substr(orest, 1, 1) == "#") {
            in_skel_offsets = 1;
            skel_offsets_indent = indent;
          }
        } else if (line ~ /^[[:space:]]+hmdHeight[[:space:]]*:/) {
          pos = index(line, ":");
          hval = substr(line, pos + 1);
          gsub(/^[[:space:]]+|[[:space:]]+$/, "", hval);
          if (hval != "") hmd_height = "  hmdHeight: " hval;
        }
      } else if (section == "tapDetection") {
        if (line ~ /^[[:space:]]+[A-Za-z0-9_]+[[:space:]]*:/) {
          pos = index(line, ":");
          tk = substr(line, 1, pos - 1);
          gsub(/^[[:space:]]+|[[:space:]]+$/, "", tk);
          tv = substr(line, pos + 1);
          gsub(/^[[:space:]]+|[[:space:]]+$/, "", tv);
          if ((tk in allowed) && !(tk in seen_tap)) {
            seen_tap[tk] = 1;
            tap[++n_tap] = "  " tk ": " tv;
          }
        }
      }
    }
    END {
      print "---";
      print "filters:";
      print "  type: \"none\"";
      print "  amount: 0.0";
      print "tapDetection:";
      print "  yawResetDelay: 2.0";
      for (i = 1; i <= n_tap; i++) print tap[i];
      if (n_off > 0 || hmd_height != "") {
        print "skeleton:";
        for (i = 1; i <= n_off; i++) print off[i];
        if (hmd_height != "") print hmd_height;
      }
      for (i = 1; i <= n_trk; i++) print trk[i];
      print model_ver;
    }
  ' "$src_file" > "$dst_file"
}

patch_ik_heading_config_portable() {
  local src_file="$1"
  local dst_file="$2"
  awk '
    BEGIN { saw = 0; }
    {
      sub(/\r$/, "");
      if ($0 ~ /^[[:space:]]*poseDisagreementGuardEnabled[[:space:]]*:/) {
        match($0, /^[[:space:]]*/);
        print substr($0, 1, RLENGTH) "poseDisagreementGuardEnabled: false";
        saw = 1;
        next;
      }
      print $0;
    }
    END {
      if (!saw) print "poseDisagreementGuardEnabled: false";
    }
  ' "$src_file" > "$dst_file"
}

find_first_existing_file() {
  local fname="$1"
  shift
  local dir
  for dir in "$@"; do
    if [ -n "$dir" ] && [ -f "$dir/$fname" ]; then
      printf '%s\n' "$dir/$fname"
      return 0
    fi
  done
  return 1
}

prepare_isolated_data() {
  local portable_dir="$1"
  local orig_xdg_config="${XDG_CONFIG_HOME:-$HOME/.config}"
  local orig_xdg_data="${XDG_DATA_HOME:-$HOME/.local/share}"
  local -a real_dirs=(
    "$orig_xdg_config/dev.slimevr.SlimeVR"
    "$orig_xdg_data/dev.slimevr.SlimeVR"
    "$HOME/.local/share/dev.slimevr.SlimeVR"
    "$HOME/.config/dev.slimevr.SlimeVR"
  )

  ISO_DATA_ROOT="$portable_dir/data"
  ISO_SLIME_DIR="$ISO_DATA_ROOT/dev.slimevr.SlimeVR"
  ISO_ELECTRON_DIR="$ISO_SLIME_DIR/electron"
  mkdir -p "$ISO_ELECTRON_DIR"

  local iso_vrconfig="$ISO_SLIME_DIR/vrconfig.yml"
  local src_vrconfig
  if [ ! -f "$iso_vrconfig" ]; then
    if src_vrconfig="$(find_first_existing_file "vrconfig.yml" "${real_dirs[@]}")"; then
      cp -f "$src_vrconfig" "$ISO_SLIME_DIR/vrconfig.stock_snapshot.yml"
      migrate_vrconfig_clean_portable "$src_vrconfig" "$iso_vrconfig"
      printf 'Migrated trackers, skeleton proportions, and tap triggers locally from %s with clean SHARK defaults.\n' "$src_vrconfig"
    else
      cat > "$iso_vrconfig" <<'EOF'
---
filters:
  type: "none"
  amount: 0.0
tapDetection:
  yawResetDelay: 2.0
modelVersion: "15"
EOF
      printf 'Created fresh local vrconfig.yml with clean SHARK defaults.\n'
    fi
  fi

  local iso_gui_settings="$ISO_SLIME_DIR/gui-settings.dat"
  local src_gui_settings
  if [ ! -f "$iso_gui_settings" ]; then
    if src_gui_settings="$(find_first_existing_file "gui-settings.dat" "${real_dirs[@]}")"; then
      cp -f "$src_gui_settings" "$iso_gui_settings"
    else
      cat > "$iso_gui_settings" <<'EOF'
{
  "doneOnboarding": true
}
EOF
    fi
  fi

  local iso_ik_cfg="$ISO_SLIME_DIR/ik_heading_config.yml"
  local src_ik_cfg
  if [ ! -f "$iso_ik_cfg" ]; then
    if src_ik_cfg="$(find_first_existing_file "ik_heading_config.yml" "${real_dirs[@]}")"; then
      cp -f "$src_ik_cfg" "$ISO_SLIME_DIR/ik_heading_config.stock_snapshot.yml"
      patch_ik_heading_config_portable "$src_ik_cfg" "$iso_ik_cfg"
      printf 'Cloned ik_heading_config.yml locally from %s with poseDisagreementGuardEnabled = false.\n' "$src_ik_cfg"
    fi
  fi

  if [ -n "${PRESSURE_VESSEL_RUNTIME:-}" ] && [ -z "${SLIMEVR_SOCKET_DIR:-}" ]; then
    export SLIMEVR_SOCKET_DIR="$orig_xdg_data/dev.slimevr.SlimeVR"
  fi

  export SLIMEVR_PORTABLE_APPDATA="$ISO_DATA_ROOT"
  export XDG_CONFIG_HOME="$ISO_DATA_ROOT"
  export XDG_DATA_HOME="$ISO_DATA_ROOT"
  export APPDATA="$ISO_DATA_ROOT"
  export SLIMEVR_DISABLE_AUTO_UPDATE=1
  export ELECTRON_NO_UPDATER=1
  if [ -z "${SLIMEVR_RECORDER_DIR:-}" ]; then
    export SLIMEVR_RECORDER_DIR="$portable_dir/recordings"
  fi
}
"""

START_LINUX_SH = r"""#!/usr/bin/env bash
set -euo pipefail

resolve_script_dir() {
  local p="$1" d t
  while [ -L "$p" ]; do
    d="$(cd -P "$(dirname "$p")" && pwd)"
    t="$(readlink "$p")"
    case "$t" in
      /*) p="$t" ;;
      *) p="$d/$t" ;;
    esac
  done
  cd -P "$(dirname "$p")" && pwd
}

PORTABLE_DIR="$(resolve_script_dir "${BASH_SOURCE[0]}")"
RUNTIME_DIR="$PORTABLE_DIR/.runtime"
COMMON_SH="$RUNTIME_DIR/linux_common.sh"

if [ ! -f "$COMMON_SH" ]; then
  printf '[ERROR] Missing %s\n' "$COMMON_SH" >&2
  exit 1
fi
# shellcheck source=.runtime/linux_common.sh
source "$COMMON_SH"

CUSTOM_JAR="$PORTABLE_DIR/slimevr.jar"
SLIME_BIN="$RUNTIME_DIR/slimevr"
APP_ASAR="$RUNTIME_DIR/resources/app.asar"

[ -f "$CUSTOM_JAR" ] || fail_friendly "Missing custom slimevr.jar at '$CUSTOM_JAR'."
[ -x "$SLIME_BIN" ] || fail_friendly "Missing Electron binary at '$SLIME_BIN'."
[ -f "$APP_ASAR" ] || fail_friendly "Missing custom resources/app.asar at '$APP_ASAR'."

check_ports_free
JAVA_BIN="$(find_java_17 "$PORTABLE_DIR")"
export_java_env "$JAVA_BIN"
prepare_isolated_data "$PORTABLE_DIR"

has_no_sandbox=0
has_ozone=0
for arg in "$@"; do
  case "$arg" in
    --no-sandbox) has_no_sandbox=1 ;;
    --ozone-platform* ) has_ozone=1 ;;
  esac
done

declare -a ELECTRON_ARGS=(
  "_"
  "--user-data-dir=$ISO_ELECTRON_DIR"
  "--path" "$PORTABLE_DIR"
)

if [ "$has_no_sandbox" -eq 0 ]; then
  if [ ! -u "$RUNTIME_DIR/chrome-sandbox" ] || [ "$(stat -c %u "$RUNTIME_DIR/chrome-sandbox" 2>/dev/null || printf '1')" != "0" ]; then
    ELECTRON_ARGS+=("--no-sandbox")
  fi
fi

if [ "$has_ozone" -eq 0 ]; then
  if [ -n "${SLIMEVR_OZONE_PLATFORM:-}" ]; then
    ELECTRON_ARGS+=("--ozone-platform=$SLIMEVR_OZONE_PLATFORM")
  else
    ELECTRON_ARGS+=("--ozone-platform-hint=auto")
  fi
fi

printf 'Using Java: %s (JAVA_HOME=%s)\n' "$JAVA_BIN" "$JAVA_HOME"
printf 'Launching Portable SlimeVR (data=%s)...\n' "$ISO_DATA_ROOT"
cd "$PORTABLE_DIR"
exec "$SLIME_BIN" "${ELECTRON_ARGS[@]}" "$@"
"""

START_HEADLESS_SH = r"""#!/usr/bin/env bash
set -euo pipefail

resolve_script_dir() {
  local p="$1" d t
  while [ -L "$p" ]; do
    d="$(cd -P "$(dirname "$p")" && pwd)"
    t="$(readlink "$p")"
    case "$t" in
      /*) p="$t" ;;
      *) p="$d/$t" ;;
    esac
  done
  cd -P "$(dirname "$p")" && pwd
}

PORTABLE_DIR="$(resolve_script_dir "${BASH_SOURCE[0]}")"
COMMON_SH="$PORTABLE_DIR/.runtime/linux_common.sh"

if [ ! -f "$COMMON_SH" ]; then
  printf '[ERROR] Missing %s\n' "$COMMON_SH" >&2
  exit 1
fi
# shellcheck source=.runtime/linux_common.sh
source "$COMMON_SH"

CUSTOM_JAR="$PORTABLE_DIR/slimevr.jar"
[ -f "$CUSTOM_JAR" ] || fail_friendly "Missing custom slimevr.jar at '$CUSTOM_JAR'."

JAVA_BIN="$(find_java_17 "$PORTABLE_DIR")"
export_java_env "$JAVA_BIN"

is_meta_cmd=0
has_run_arg=0
for arg in "$@"; do
  case "$arg" in
    -h|--help|-V|--version|-i|--install) is_meta_cmd=1 ;;
    run|RUN) has_run_arg=1 ;;
  esac
done

if [ "$is_meta_cmd" -eq 1 ]; then
  exec "$JAVA_BIN" -Xmx256M -Djava.awt.headless=true -jar "$CUSTOM_JAR" "$@"
fi

check_ports_free
prepare_isolated_data "$PORTABLE_DIR"

printf 'Using Java: %s\n' "$JAVA_BIN"
printf 'Starting Headless SlimeVR Server (config=%s/dev.slimevr.SlimeVR)...\n' "$ISO_DATA_ROOT"
cd "$PORTABLE_DIR"
if [ "$has_run_arg" -eq 1 ]; then
  exec "$JAVA_BIN" -Xmx256M -Djava.awt.headless=true -jar "$CUSTOM_JAR" --no-udev "$@"
else
  exec "$JAVA_BIN" -Xmx256M -Djava.awt.headless=true -jar "$CUSTOM_JAR" --no-udev "$@" run
fi
"""

README_LINUX = """SlimeVR Custom Beta (SHARK alpha/v2) - Zero-Trace Portable Linux x86_64 Edition
===================================================================================
1. Close any running SlimeVR Server completely.
2. Ensure Java 17+ is installed (Arch / CachyOS):
     sudo pacman -S jre17-openjdk
   (Debian / Ubuntu: sudo apt install openjdk-17-jre; Java 21 also works, or set
    SLIMEVR_JAVA_BIN=/path/to/java.)
3. Run GUI + Server:
     ./Start_SlimeVR_Beta.sh
   Or headless server-only (e.g. with WiVRn / Envision / SteamVR):
     ./Start_Server_Headless.sh
4. First launch clones your ~/.config/dev.slimevr.SlimeVR/ (or ~/.local/share/dev.slimevr.SlimeVR/)
   vrconfig.yml & ik_heading_config.yml into ./data/ with Filtering = OFF on the clone only.
   Your real system settings remain 100% untouched; delete this folder when finished.

Linux Notes:
- SteamVR / WiVRn / Envision / Monado:
  Unix sockets use $XDG_RUNTIME_DIR/SlimeVRDriver, SlimeVRInput, and SlimeVRRpc
  (or $SLIMEVR_SOCKET_DIR -> original $XDG_DATA_HOME/dev.slimevr.SlimeVR, preserved
  automatically under Steam Pressure Vessel).
  Keep XDG_RUNTIME_DIR intact so SteamVR / WiVRn feeder connects automatically.
- Optional custom SteamVR driver (custom_driver/):
  Forwards OpenVR headset/controller linear & angular velocities so SHARK can detect
  true optical update timestamps. Close SteamVR first, then run:
    ./custom_driver/install_custom_driver.sh
  A one-time backup of your stock driver_slimevr.so is saved automatically; revert
  anytime (after closing SteamVR) with:
    ./custom_driver/restore_original_driver.sh
  See ./custom_driver/README.txt for details and source patch reference.
- Wayland / XWayland:
  Defaults to --ozone-platform-hint=auto. If your compositor has frameless or WebGL quirks, run:
    SLIMEVR_OZONE_PLATFORM=x11 ./Start_SlimeVR_Beta.sh
- USB dongles / serial trackers (optional):
  sudo install -Dm644 69-slimevr-devices.rules /usr/lib/udev/rules.d/69-slimevr-devices.rules
  sudo udevadm control --reload-rules && sudo udevadm trigger
- Firewall (if enabled):
  Allow UDP 6969 (Wi-Fi trackers). TCP 21110 (SolarXR) and TCP 21111 (127.0.0.1 IK Sideband)
  are local IPC/loopback ports.
- Optional 200 Hz recording:
  Click [200Hz] on the Home bar; files save into ./recordings/ right inside this folder.
"""


def collect_prod_packages(gui_node_modules: Path, root_deps: list[str]) -> list[tuple[Path, str]]:
    """Breadth-first walk over pnpm `node_modules` for runtime `dependencies`."""
    queue: deque[Path] = deque()
    for dep in root_deps:
        cand = gui_node_modules / dep
        if cand.exists():
            queue.append(cand)

    seen_real: dict[Path, str] = {}
    while queue:
        pkg_path = queue.popleft()
        real_dir = pkg_path.resolve()
        if real_dir in seen_real:
            continue
        pj_path = real_dir / "package.json"
        if not pj_path.is_file():
            continue
        pj = json.loads(pj_path.read_text(encoding="utf-8"))
        name = pj.get("name") or pkg_path.name
        seen_real[real_dir] = name

        nm_parent = real_dir.parent.parent if real_dir.parent.name != "node_modules" else real_dir.parent
        # In pnpm store: .../.pnpm/pkg@ver/node_modules/pkg -> real_dir.parent is .../node_modules
        pnpm_nm = real_dir.parent
        deps = pj.get("dependencies") or {}
        for dep_name in deps:
            for cand in (
                real_dir / "node_modules" / dep_name,
                pnpm_nm / dep_name,
                nm_parent / dep_name,
                gui_node_modules / dep_name,
            ):
                if cand.exists():
                    queue.append(cand)
                    break

    return sorted(seen_real.items(), key=lambda item: item[1])


def copy_prod_node_modules(gui_node_modules: Path, dest_nm: Path, root_deps: list[str]) -> int:
    """Copy runtime-only npm packages (filtering `.map`, `.ts`, `.tsx`, `.d.ts`) and verify pure JS."""
    pkgs = collect_prod_packages(gui_node_modules, root_deps)

    def ignore_non_runtime(_dir: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        for n in names:
            low = n.lower()
            if low.endswith((".map", ".d.ts", ".ts", ".tsx")) or n == "node_modules":
                ignored.add(n)
        return ignored

    native_exts = (".node", ".dll", ".exe", ".so", ".dylib")
    native_hits: list[str] = []
    for src_dir, pkg_name in pkgs:
        dst_dir = dest_nm / Path(*pkg_name.split("/"))
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True, ignore=ignore_non_runtime)
        for copied in dst_dir.rglob("*"):
            if copied.is_file() and copied.suffix.lower() in native_exts:
                native_hits.append(f"{pkg_name}/{copied.relative_to(dst_dir).as_posix()}")

    if native_hits:
        raise RuntimeError(f"Unexpected OS-native binaries in runtime node_modules: {native_hits}")
    return len(pkgs)


def get_short_hash(server_dir: Path) -> str:
    res = subprocess.run(
        ["git", "-C", str(server_dir), "rev-parse", "--verify", "--short=8", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def write_crlf_ascii(path: Path, text: str) -> None:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
    data = normalized.encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def encode_lf_ascii(text: str) -> bytes:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.encode("ascii")


def resolve_asar_bin(gui_nm: Path) -> Path:
    for name in ("asar.CMD", "asar"):
        cand = gui_nm / ".bin" / name
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Required asar CLI not found in {gui_nm / '.bin'}")


def build_asar_bundle(server_dir: Path, res_dir: Path) -> None:
    """Pack custom `gui/out`, pure-JS runtime `node_modules`, and `portable.mjs` into `res_dir/app.asar`."""
    gui_dir = server_dir / "gui"
    gui_out = gui_dir / "out"
    gui_pkg_json = gui_dir / "package.json"
    gui_nm = gui_dir / "node_modules"
    asar_bin = resolve_asar_bin(gui_nm)

    for req in (gui_out / "main" / "index.js", gui_out / "renderer" / "index.html", gui_pkg_json):
        if not req.exists():
            raise FileNotFoundError(f"Required GUI build artifact not found: {req}")

    pkg_json = json.loads(gui_pkg_json.read_text(encoding="utf-8"))
    root_deps = list((pkg_json.get("dependencies") or {}).keys())

    with tempfile.TemporaryDirectory(prefix="slimevr_asar_") as tmp_str:
        tmp_app = Path(tmp_str) / "app"
        shutil.copytree(gui_out, tmp_app / "out")

        (tmp_app / "out" / "main" / "portable.mjs").write_bytes(PORTABLE_MJS.encode("ascii"))

        patched_pkg = dict(pkg_json)
        patched_pkg["main"] = "./out/main/portable.mjs"
        (tmp_app / "package.json").write_text(json.dumps(patched_pkg, indent=2) + "\n", encoding="ascii")

        n_pkgs = copy_prod_node_modules(gui_nm, tmp_app / "node_modules", root_deps)
        print(f"Staged {n_pkgs} pure-JS runtime npm packages for app.asar")

        res_dir.mkdir(parents=True, exist_ok=True)
        asar_out = res_dir / "app.asar"
        subprocess.run(
            [str(asar_bin), "pack", str(tmp_app), str(asar_out), "--unpack", "*.jar"],
            check=True,
        )
        verify_asar_no_native_binaries(asar_out)
        unpacked_jars = list((res_dir / "app.asar.unpacked" / "out" / "main" / "chunks").glob("JavaVersion-*.jar"))
        if not unpacked_jars:
            raise RuntimeError("asar pack failed to unpack JavaVersion-*.jar into app.asar.unpacked")


def verify_asar_no_native_binaries(asar_path: Path) -> None:
    """Recursively walk `app.asar` header and assert zero OS-native binaries inside."""
    data = asar_path.read_bytes()
    if len(data) < 16:
        raise RuntimeError(f"Truncated app.asar archive: {asar_path}")
    _, _, _, json_len = struct.unpack("<IIII", data[:16])
    header = json.loads(data[16 : 16 + json_len].decode("utf-8"))
    native_exts = (".dll", ".so", ".node", ".exe", ".dylib")
    leaks: list[str] = []

    def walk(node: dict, prefix: str) -> None:
        files = node.get("files")
        if not isinstance(files, dict):
            return
        for name, entry in files.items():
            rel = f"{prefix}/{name}" if prefix else name
            if isinstance(entry, dict) and "files" in entry:
                walk(entry, rel)
            elif name.lower().endswith(native_exts):
                leaks.append(rel)

    walk(header, "")
    if leaks:
        raise RuntimeError(f"Unexpected native binaries inside app.asar: {leaks}")


def read_sha256_file(path: Path) -> str:
    for line in path.read_text(encoding="ascii").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        token = stripped.split()[0].lower()
        if len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
            raise ValueError(f"Invalid SHA-256 digest in {path}: {token!r}")
        return token
    raise ValueError(f"Empty SHA-256 file: {path}")


def stage_windows_custom_driver(server_dir: Path, stage_root: Path) -> None:
    """Stage optional Windows custom SteamVR driver bundle into `stage_root/custom_driver/`."""
    drv_src = server_dir / "portable" / "custom_driver"
    win_src = drv_src / "win64"
    dll_src = win_src / "driver_slimevr.dll"
    sha_src = win_src / "driver_slimevr.dll.sha256"
    install_src = win_src / "Install_Custom_Driver.cmd"
    restore_src = win_src / "Restore_Original_Driver.cmd"
    readme_src = drv_src / "README.txt"
    patch_src = drv_src / "slimevr_openvr_driver_vel_timestamps.patch"
    commit_src = drv_src / "UPSTREAM_COMMIT.txt"

    for req in (dll_src, sha_src, install_src, restore_src, readme_src, patch_src, commit_src):
        if not req.is_file():
            raise FileNotFoundError(f"Required custom driver file not found: {req}")

    expected_sha = read_sha256_file(sha_src)
    actual_sha = sha256_file(dll_src)
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"SHA-256 mismatch for {dll_src}: expected {expected_sha}, got {actual_sha}"
        )

    dst_dir = stage_root / "custom_driver"
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dll_src, dst_dir / "driver_slimevr.dll")
    (dst_dir / "driver_slimevr.dll.sha256").write_bytes(
        encode_lf_ascii(sha_src.read_text(encoding="ascii"))
    )
    write_crlf_ascii(dst_dir / "Install_Custom_Driver.cmd", install_src.read_text(encoding="ascii"))
    write_crlf_ascii(dst_dir / "Restore_Original_Driver.cmd", restore_src.read_text(encoding="ascii"))
    write_crlf_ascii(dst_dir / "README.txt", readme_src.read_text(encoding="ascii"))
    write_crlf_ascii(dst_dir / "UPSTREAM_COMMIT.txt", commit_src.read_text(encoding="ascii"))
    (dst_dir / "slimevr_openvr_driver_vel_timestamps.patch").write_bytes(
        encode_lf_ascii(patch_src.read_text(encoding="ascii"))
    )


def resolve_electron_version(server_dir: Path) -> str:
    gui_dir = server_dir / "gui"
    installed_pkg = gui_dir / "node_modules" / "electron" / "package.json"
    if installed_pkg.is_file():
        return json.loads(installed_pkg.read_text(encoding="utf-8"))["version"]
    pkg_json = json.loads((gui_dir / "package.json").read_text(encoding="utf-8"))
    raw = (pkg_json.get("devDependencies") or {}).get("electron") or ""
    ver = raw.lstrip("^~>=< ")
    if not ver:
        raise RuntimeError("Could not determine Electron version from gui/package.json")
    return ver


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    curl_exe = shutil.which("curl.exe") or shutil.which("curl")
    if curl_exe:
        subprocess.run([curl_exe, "-fL", "-sS", "-o", str(dst), url], check=True)
        return
    with urllib.request.urlopen(url, timeout=120) as resp, dst.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def ensure_electron_linux_zip(version: str, cache_dir: Path) -> Path:
    """Download and SHA-256-verify official Electron linux-x64 release zip."""
    zip_name = f"electron-v{version}-linux-x64.zip"
    base_url = f"https://github.com/electron/electron/releases/download/v{version}"
    sha_file = cache_dir / f"SHASUMS256-v{version}.txt"
    zip_file = cache_dir / zip_name

    if not sha_file.is_file():
        download_file(f"{base_url}/SHASUMS256.txt", sha_file)

    expected_sha = None
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1].lstrip("*") == zip_name:
            expected_sha = parts[0].lower()
            break
    if not expected_sha:
        raise RuntimeError(f"Checksum entry for {zip_name} not found in {sha_file}")

    if not zip_file.is_file() or sha256_file(zip_file) != expected_sha:
        print(f"Downloading {zip_name} from Electron releases...")
        download_file(f"{base_url}/{zip_name}", zip_file)
        actual_sha = sha256_file(zip_file)
        if actual_sha != expected_sha:
            zip_file.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {zip_name}: expected {expected_sha}, got {actual_sha}")

    return zip_file


def add_tar_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int, mtime: int) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mode = mode
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    ti.mtime = mtime
    tf.addfile(ti, io.BytesIO(data))


def add_tar_dir(tf: tarfile.TarFile, arcname: str, mtime: int) -> None:
    ti = tarfile.TarInfo(name=arcname.rstrip("/"))
    ti.type = tarfile.DIRTYPE
    ti.mode = 0o755
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    ti.mtime = mtime
    tf.addfile(ti)


def build_package(server_dir: Path, out_folder_name: str, zip_prefix: str) -> tuple[Path, Path]:
    dist_dir = server_dir / "dist"
    jar_path = dist_dir / "slimevr.jar"
    license_paths = [server_dir / name for name in LICENSE_FILENAMES]
    for req in (jar_path, *license_paths):
        if not req.exists():
            raise FileNotFoundError(f"Required build artifact not found: {req}")

    short_hash = get_short_hash(server_dir)
    out_dir = dist_dir / out_folder_name
    zip_path = dist_dir / f"{zip_prefix}_{short_hash}.zip"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for stale_zip in dist_dir.glob(f"{zip_prefix}_*.zip"):
        stale_zip.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = out_dir / "resources"
    build_asar_bundle(server_dir, res_dir)

    shutil.copy2(jar_path, out_dir / "slimevr.jar")
    for lic_path in license_paths:
        shutil.copy2(lic_path, out_dir / lic_path.name)
    write_crlf_ascii(out_dir / "Start_SlimeVR_Beta.cmd", START_CMD)
    write_crlf_ascii(out_dir / "README_FIRST.txt", README_FIRST)
    write_crlf_ascii(res_dir / "launch_beta.ps1", LAUNCH_BETA_PS1)
    stage_windows_custom_driver(server_dir, out_dir)

    leaked_native: list[str] = []
    for file_path in sorted(out_dir.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in (".dll", ".so", ".node"):
            rel_posix = file_path.relative_to(out_dir).as_posix()
            if rel_posix != "custom_driver/driver_slimevr.dll":
                leaked_native.append(rel_posix)
    if leaked_native:
        raise RuntimeError(f"Unexpected native binaries outside custom_driver/: {leaked_native}")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(out_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(out_dir).as_posix()
                zf.write(file_path, arcname)

    return out_dir, zip_path


def build_linux_tarball(
    server_dir: Path,
    tar_prefix: str,
    cache_dir: Path,
    linux_driver_so: Path | None = None,
) -> Path:
    dist_dir = server_dir / "dist"
    jar_path = dist_dir / "slimevr.jar"
    udev_rules = server_dir / "gui" / "electron" / "resources" / "69-slimevr-devices.rules"
    drv_src = server_dir / "portable" / "custom_driver"
    lin_drv_src = drv_src / "linux64"
    lin_install_sh = lin_drv_src / "install_custom_driver.sh"
    lin_restore_sh = lin_drv_src / "restore_original_driver.sh"
    drv_readme = drv_src / "README.txt"
    drv_patch = drv_src / "slimevr_openvr_driver_vel_timestamps.patch"
    drv_commit = drv_src / "UPSTREAM_COMMIT.txt"
    for req in (
        jar_path,
        udev_rules,
        lin_install_sh,
        lin_restore_sh,
        drv_readme,
        drv_patch,
        drv_commit,
        *(server_dir / name for name in LICENSE_FILENAMES),
    ):
        if not req.exists():
            raise FileNotFoundError(f"Required Linux package artifact not found: {req}")

    resolved_so: Path | None = None
    if linux_driver_so is not None:
        resolved_so = linux_driver_so.resolve()
        if not resolved_so.is_file():
            raise FileNotFoundError(f"Specified --linux-driver-so not found: {resolved_so}")
    else:
        default_so = lin_drv_src / "driver_slimevr.so"
        if default_so.is_file():
            resolved_so = default_so

    short_hash = get_short_hash(server_dir)
    electron_ver = resolve_electron_version(server_dir)
    electron_zip = ensure_electron_linux_zip(electron_ver, cache_dir)

    root_name = f"{tar_prefix}_{short_hash}"
    tar_path = dist_dir / f"{root_name}.tar.gz"
    for stale_tar in dist_dir.glob(f"{tar_prefix}_*.tar.gz"):
        stale_tar.unlink()

    archived_rel_paths: list[str] = []
    with tempfile.TemporaryDirectory(prefix="slimevr_linux_stage_") as stage_str:
        stage_res = Path(stage_str) / "resources"
        build_asar_bundle(server_dir, stage_res)

        mtime = int(jar_path.stat().st_mtime)
        seen_dirs: set[str] = set()

        def ensure_parent_dirs(tf: tarfile.TarFile, arcname: str) -> None:
            parts = arcname.split("/")[:-1]
            cur = ""
            for p in parts:
                cur = f"{cur}/{p}" if cur else p
                if cur not in seen_dirs:
                    seen_dirs.add(cur)
                    add_tar_dir(tf, cur, mtime)

        with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
            def put_bytes(rel_path: str, data: bytes, mode: int) -> None:
                arc = f"{root_name}/{rel_path}"
                ensure_parent_dirs(tf, arc)
                add_tar_bytes(tf, arc, data, mode, mtime)
                archived_rel_paths.append(rel_path)

            put_bytes("Start_SlimeVR_Beta.sh", encode_lf_ascii(START_LINUX_SH), 0o755)
            put_bytes("Start_Server_Headless.sh", encode_lf_ascii(START_HEADLESS_SH), 0o755)
            put_bytes("README_LINUX.txt", encode_lf_ascii(README_LINUX), 0o644)
            for name in LICENSE_FILENAMES:
                put_bytes(name, (server_dir / name).read_bytes(), 0o644)
            put_bytes(
                "69-slimevr-devices.rules",
                udev_rules.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8"),
                0o644,
            )
            put_bytes("slimevr.jar", jar_path.read_bytes(), 0o644)
            put_bytes(".runtime/linux_common.sh", encode_lf_ascii(LINUX_COMMON_SH), 0o644)

            put_bytes("custom_driver/install_custom_driver.sh", encode_lf_ascii(lin_install_sh.read_text(encoding="ascii")), 0o755)
            put_bytes("custom_driver/restore_original_driver.sh", encode_lf_ascii(lin_restore_sh.read_text(encoding="ascii")), 0o755)
            put_bytes("custom_driver/README.txt", encode_lf_ascii(drv_readme.read_text(encoding="ascii")), 0o644)
            put_bytes("custom_driver/slimevr_openvr_driver_vel_timestamps.patch", encode_lf_ascii(drv_patch.read_text(encoding="ascii")), 0o644)
            put_bytes("custom_driver/UPSTREAM_COMMIT.txt", encode_lf_ascii(drv_commit.read_text(encoding="ascii")), 0o644)
            if resolved_so is not None:
                so_bytes = resolved_so.read_bytes()
                if len(so_bytes) < 4 or so_bytes[:4] != b"\x7fELF":
                    raise RuntimeError(f"Invalid ELF binary for Linux custom driver: {resolved_so}")
                so_sha = hashlib.sha256(so_bytes).hexdigest().lower()
                sibling_sha = resolved_so.with_name(resolved_so.name + ".sha256")
                if sibling_sha.is_file():
                    expected_so_sha = read_sha256_file(sibling_sha)
                    if so_sha != expected_so_sha:
                        raise RuntimeError(
                            f"SHA-256 mismatch for {resolved_so}: expected {expected_so_sha}, got {so_sha}"
                        )
                put_bytes("custom_driver/driver_slimevr.so", so_bytes, 0o755)
                put_bytes("custom_driver/driver_slimevr.so.sha256", f"{so_sha}  driver_slimevr.so\n".encode("ascii"), 0o644)

            with zipfile.ZipFile(electron_zip, "r") as ez:
                for info in ez.infolist():
                    if info.is_dir():
                        continue
                    mode = (info.external_attr >> 16) & 0o7777
                    if stat.S_ISLNK(info.external_attr >> 16):
                        raise RuntimeError(f"Unexpected symlink in Electron zip: {info.filename}")
                    fname = info.filename
                    if fname == "resources/default_app.asar":
                        continue
                    if fname == "electron":
                        fname = "slimevr"
                        mode = 0o755
                    elif mode == 0:
                        mode = 0o755 if (fname.endswith(".so") or ".so." in fname) else 0o644
                    put_bytes(f".runtime/{fname}", ez.read(info.filename), mode)

            for fpath in sorted(stage_res.rglob("*")):
                if fpath.is_file():
                    rel = fpath.relative_to(stage_res).as_posix()
                    if fpath.suffix.lower() in (".dll", ".so", ".node"):
                        raise RuntimeError(f"Unexpected native binary in staged resources: {rel}")
                    put_bytes(f".runtime/resources/{rel}", fpath.read_bytes(), 0o644)

    leaked_linux_native = [
        rel for rel in archived_rel_paths
        if not rel.startswith(".runtime/")
        and rel != "custom_driver/driver_slimevr.so"
        and rel.lower().endswith((".dll", ".so", ".node"))
    ]
    if leaked_linux_native:
        tar_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Unexpected native binaries outside .runtime/ and custom_driver/driver_slimevr.so: {leaked_linux_native}"
        )

    return tar_path


ALLOWED_PORTABLE_TAP_KEYS: tuple[str, ...] = (
    "yawResetTaps",
    "yawResetTracker",
    "yawResetEnabled",
    "fullResetEnabled",
    "mountingResetEnabled",
    "fullResetTaps",
    "fullResetTracker",
    "mountingResetTaps",
    "mountingResetTracker",
)


def migrate_vrconfig_text(raw_text: str) -> str:
    """Cleanly migrate stock vrconfig.yml preserving only trackers, skeleton offsets/hmdHeight, and tap triggers."""
    nl = "\r\n" if "\r\n" in raw_text else "\n"
    lines = raw_text.splitlines()
    allowed_tap = set(ALLOWED_PORTABLE_TAP_KEYS)
    seen_tap: set[str] = set()

    trackers_lines: list[str] = []
    skeleton_offsets_lines: list[str] = []
    skeleton_hmd_height: str | None = None
    tap_lines: list[str] = []
    model_version_line = 'modelVersion: "15"'

    section = ""
    in_skel_offsets = False
    skel_offsets_indent = -1

    for line in lines:
        trimmed = line.strip()
        if trimmed in ("---", "..."):
            section = ""
            in_skel_offsets = False
            continue

        if line and not line[0].isspace() and ":" in line:
            top_key, top_rest = line.split(":", 1)
            top_key = top_key.strip()
            top_rest_s = top_rest.strip()
            in_skel_offsets = False
            skel_offsets_indent = -1
            if top_key == "modelVersion":
                model_version_line = line.rstrip()
                section = ""
            elif top_key == "trackers":
                trackers_lines = [line.rstrip()]
                section = "trackers" if (not top_rest_s or top_rest_s.startswith("#")) else ""
            elif top_key == "skeleton":
                section = "skeleton" if (not top_rest_s or top_rest_s.startswith("#")) else ""
            elif top_key == "tapDetection":
                section = "tapDetection" if (not top_rest_s or top_rest_s.startswith("#")) else ""
            else:
                section = ""
            continue

        if not trimmed or trimmed.startswith("#"):
            continue

        if section == "trackers":
            trackers_lines.append(line.rstrip())
        elif section == "skeleton":
            indent = len(line) - len(line.lstrip(" "))
            if in_skel_offsets:
                if indent > skel_offsets_indent:
                    skeleton_offsets_lines.append(line.rstrip())
                    continue
                in_skel_offsets = False
            if ":" in line:
                sub_k, sub_v = line.split(":", 1)
                sub_k_s = sub_k.strip()
                sub_v_s = sub_v.strip()
                if sub_k_s == "offsets":
                    skeleton_offsets_lines = [line.rstrip()]
                    if not sub_v_s or sub_v_s.startswith("#"):
                        in_skel_offsets = True
                        skel_offsets_indent = indent
                elif sub_k_s == "hmdHeight" and sub_v_s:
                    skeleton_hmd_height = f"  hmdHeight: {sub_v_s}"
        elif section == "tapDetection":
            if ":" in line:
                tk, tv = line.split(":", 1)
                tk_s = tk.strip()
                tv_s = tv.strip()
                if tk_s in allowed_tap and tk_s not in seen_tap:
                    seen_tap.add(tk_s)
                    tap_lines.append(f"  {tk_s}: {tv_s}")

    out: list[str] = [
        "---",
        "filters:",
        '  type: "none"',
        "  amount: 0.0",
        "tapDetection:",
        "  yawResetDelay: 2.0",
        *tap_lines,
    ]
    if skeleton_offsets_lines or skeleton_hmd_height is not None:
        out.append("skeleton:")
        out.extend(skeleton_offsets_lines)
        if skeleton_hmd_height is not None:
            out.append(skeleton_hmd_height)
    out.extend(trackers_lines)
    out.append(model_version_line)
    return nl.join(out) + nl


def migrate_ik_heading_config_text(raw_text: str) -> str:
    """Force poseDisagreementGuardEnabled: false on cloned portable ik_heading_config.yml."""
    nl = "\r\n" if "\r\n" in raw_text else "\n"
    lines = raw_text.splitlines()
    out: list[str] = []
    saw_guard = False
    for line in lines:
        stripped = line.lstrip(" \t")
        if stripped.startswith("poseDisagreementGuardEnabled") and ":" in stripped:
            key_part = stripped.split(":", 1)[0].strip()
            if key_part == "poseDisagreementGuardEnabled":
                indent = line[: len(line) - len(stripped)]
                out.append(f"{indent}poseDisagreementGuardEnabled: false")
                saw_guard = True
                continue
        out.append(line)
    if not saw_guard:
        while out and out[-1] == "":
            out.pop()
        out.append("poseDisagreementGuardEnabled: false")
    return nl.join(out) + nl


def migrate_portable_configs(src_slime_dir: Path, iso_slime_dir: Path) -> None:
    """First-run portable migration: snapshots stock files read-only and writes clean isolated configs."""
    iso_slime_dir.mkdir(parents=True, exist_ok=True)
    iso_vr = iso_slime_dir / "vrconfig.yml"
    if not iso_vr.exists():
        src_vr = src_slime_dir / "vrconfig.yml"
        if src_vr.is_file():
            raw = src_vr.read_text(encoding="utf-8")
            (iso_slime_dir / "vrconfig.stock_snapshot.yml").write_text(raw, encoding="utf-8")
            iso_vr.write_text(migrate_vrconfig_text(raw), encoding="utf-8")
        else:
            iso_vr.write_text(
                '---\nfilters:\n  type: "none"\n  amount: 0.0\ntapDetection:\n  yawResetDelay: 2.0\nmodelVersion: "15"\n',
                encoding="utf-8",
            )

    iso_ik = iso_slime_dir / "ik_heading_config.yml"
    if not iso_ik.exists():
        src_ik = src_slime_dir / "ik_heading_config.yml"
        if src_ik.is_file():
            raw_ik = src_ik.read_text(encoding="utf-8")
            (iso_slime_dir / "ik_heading_config.stock_snapshot.yml").write_text(raw_ik, encoding="utf-8")
            iso_ik.write_text(migrate_ik_heading_config_text(raw_ik), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build zero-trace portable SlimeVR packages (Windows ZIP / Linux x64 tar.gz).")
    parser.add_argument("--server-dir", type=Path, default=DEFAULT_SERVER_DIR)
    parser.add_argument("--target", choices=("windows", "linux", "all"), default="windows")
    parser.add_argument("--folder-name", default="SlimeVR_Custom_Portable")
    parser.add_argument("--zip-prefix", default="SlimeVR_Custom_Portable")
    parser.add_argument("--linux-prefix", default="SlimeVR_Custom_Portable_Linux_x64")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--linux-driver-so",
        type=Path,
        default=None,
        help="Optional path to compiled Linux x64 driver_slimevr.so to bundle into custom_driver/",
    )
    args = parser.parse_args()

    server_dir = args.server_dir.resolve()
    if args.target in ("windows", "all"):
        out_dir, zip_path = build_package(server_dir, args.folder_name, args.zip_prefix)
        zip_mib = zip_path.stat().st_size / (1024 * 1024)
        print(f"Unpacked folder : {out_dir}")
        print(f"Portable ZIP    : {zip_path} ({zip_mib:.2f} MiB)")

    if args.target in ("linux", "all"):
        tar_path = build_linux_tarball(
            server_dir,
            args.linux_prefix,
            args.cache_dir.resolve(),
            linux_driver_so=args.linux_driver_so,
        )
        tar_mib = tar_path.stat().st_size / (1024 * 1024)
        print(f"Linux x64 tar.gz: {tar_path} ({tar_mib:.2f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
