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
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile


TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
DEFAULT_SERVER_DIR = PROJ_ROOT.parent / "SlimeVR-Server"
DEFAULT_CACHE_DIR = PROJ_ROOT / "to_delete" / "electron_linux_cache"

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

README_FIRST = """SlimeVR Custom Beta (alpha/v1) - Zero-Trace Portable Edition
==============================================================
1. Close normal SlimeVR completely (check the system tray icon).
2. Double-click Start_SlimeVR_Beta.cmd (if SmartScreen asks: More info -> Run anyway).
3. First launch clones your trackers & proportions locally with Filtering = OFF.
4. Launch SteamVR as normal; your existing SlimeVR driver connects automatically.
5. When done testing, close SlimeVR and delete this entire folder.
Your original SlimeVR install and %APPDATA% settings remain 100% untouched.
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

function Convert-VrConfigFiltersNone([string]$RawText) {
    $useCrLf = $RawText.Contains("`r`n")
    $nl = if ($useCrLf) { "`r`n" } else { "`n" }
    $lines = $RawText -split "\r?\n"
    $out = New-Object System.Collections.Generic.List[string]
    $inFilters = $false
    $sawFilters = $false
    $wroteType = $false
    $wroteAmount = $false

    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        if ($inFilters) {
            if ($line -match '^\S') {
                if (-not $wroteType)   { $out.Add('  type: "none"') }
                if (-not $wroteAmount) { $out.Add('  amount: 0.0') }
                $inFilters = $false
            } else {
                if ($line -match '^(\s+)type\s*:') {
                    $out.Add(($Matches[1]) + 'type: "none"')
                    $wroteType = $true
                    continue
                }
                if ($line -match '^(\s+)amount\s*:') {
                    $out.Add(($Matches[1]) + 'amount: 0.0')
                    $wroteAmount = $true
                    continue
                }
                $out.Add($line)
                continue
            }
        }

        if ($line -match '^filters\s*:\s*\{\s*\}\s*(#.*)?$') {
            $out.Add('filters:')
            $out.Add('  type: "none"')
            $out.Add('  amount: 0.0')
            $sawFilters = $true
            $wroteType = $true
            $wroteAmount = $true
            continue
        }
        if ($line -match '^filters\s*:\s*(#.*)?$') {
            $out.Add($line)
            $inFilters = $true
            $sawFilters = $true
            $wroteType = $false
            $wroteAmount = $false
            continue
        }
        $out.Add($line)
    }

    if ($inFilters) {
        if (-not $wroteType)   { $out.Add('  type: "none"') }
        if (-not $wroteAmount) { $out.Add('  amount: 0.0') }
    }
    if (-not $sawFilters) {
        $out.Add('filters:')
        $out.Add('  type: "none"')
        $out.Add('  amount: 0.0')
    }
    return ($out -join $nl)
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

# 5. First-run only: clone real vrconfig.yml + gui-settings.dat + ik_heading_config.yml (if present) into local data\ and force Filtering = OFF on clone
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
        $patched = Convert-VrConfigFiltersNone $raw
        [System.IO.File]::WriteAllText($isoVrConfig, $patched, $utf8NoBom)
        Write-Host "Cloned vrconfig.yml locally and set Filtering = OFF on isolated copy."
    } else {
        $minimal = "---`r`nfilters:`r`n  type: `"none`"`r`n  amount: 0.0`r`nmodelVersion: `"15`"`r`n"
        [System.IO.File]::WriteAllText($isoVrConfig, $minimal, $utf8NoBom)
        Write-Host "Created fresh local vrconfig.yml with Filtering = OFF."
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
        Copy-Item -Path $realIkConfig -Destination $isoIkConfig -Force
        Write-Host "Cloned ik_heading_config.yml locally (learned strap offsets preserved on isolated copy)."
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

patch_vrconfig_filters_none() {
  local src_file="$1"
  local dst_file="$2"
  awk '
    BEGIN {
      in_filters = 0; saw_filters = 0; wrote_type = 0; wrote_amount = 0;
    }
    {
      sub(/\r$/, "");
      line = $0;
      if (in_filters) {
        if (line ~ /^[^[:space:]]/) {
          if (!wrote_type)   print "  type: \"none\"";
          if (!wrote_amount) print "  amount: 0.0";
          in_filters = 0;
        } else {
          if (line ~ /^[[:space:]]+type[[:space:]]*:/) {
            match(line, /^[[:space:]]+/);
            print substr(line, 1, RLENGTH) "type: \"none\"";
            wrote_type = 1;
            next;
          }
          if (line ~ /^[[:space:]]+amount[[:space:]]*:/) {
            match(line, /^[[:space:]]+/);
            print substr(line, 1, RLENGTH) "amount: 0.0";
            wrote_amount = 1;
            next;
          }
          print line;
          next;
        }
      }
      if (line ~ /^filters[[:space:]]*:[[:space:]]*\{[[:space:]]*\}[[:space:]]*(#.*)?$/) {
        print "filters:";
        print "  type: \"none\"";
        print "  amount: 0.0";
        saw_filters = 1; wrote_type = 1; wrote_amount = 1;
        next;
      }
      if (line ~ /^filters[[:space:]]*:[[:space:]]*(#.*)?$/) {
        print line;
        in_filters = 1; saw_filters = 1; wrote_type = 0; wrote_amount = 0;
        next;
      }
      print line;
    }
    END {
      if (in_filters) {
        if (!wrote_type)   print "  type: \"none\"";
        if (!wrote_amount) print "  amount: 0.0";
      }
      if (!saw_filters) {
        print "filters:";
        print "  type: \"none\"";
        print "  amount: 0.0";
      }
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
      patch_vrconfig_filters_none "$src_vrconfig" "$iso_vrconfig"
      printf 'Cloned vrconfig.yml locally from %s and set Filtering = OFF on isolated copy.\n' "$src_vrconfig"
    else
      cat > "$iso_vrconfig" <<'EOF'
---
filters:
  type: "none"
  amount: 0.0
modelVersion: "15"
EOF
      printf 'Created fresh local vrconfig.yml with Filtering = OFF.\n'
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
      cp -f "$src_ik_cfg" "$iso_ik_cfg"
      printf 'Cloned ik_heading_config.yml locally from %s (learned offsets preserved on isolated copy).\n' "$src_ik_cfg"
    fi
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

README_LINUX = """SlimeVR Custom Beta (alpha/v1) - Zero-Trace Portable Linux x86_64 Edition
=============================================================================
1. Close any running SlimeVR Server completely.
2. Ensure Java 17+ is installed (CachyOS / Arch Linux):
     sudo pacman -S jre17-openjdk
   (Java 21 via jre21-openjdk also works; or set SLIMEVR_JAVA_BIN=/path/to/java.)
3. Run GUI + Server:
     ./Start_SlimeVR_Beta.sh
   Or headless server-only (e.g. with WiVRn / Envision / SteamVR):
     ./Start_Server_Headless.sh
4. First launch clones your ~/.config/dev.slimevr.SlimeVR/ (or ~/.local/share/dev.slimevr.SlimeVR/)
   vrconfig.yml & ik_heading_config.yml into ./data/ with Filtering = OFF on the clone only.
   Your real system settings remain 100% untouched; delete this folder when finished.

CachyOS / Arch Linux Notes:
- SteamVR / WiVRn / Envision / Monado:
  Unix sockets use $XDG_RUNTIME_DIR/SlimeVRDriver, SlimeVRInput, and SlimeVRRpc
  (or $XDG_DATA_HOME/dev.slimevr.SlimeVR under Steam Pressure Vessel).
  Keep XDG_RUNTIME_DIR intact so SteamVR / WiVRn feeder connects automatically.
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
        unpacked_jars = list((res_dir / "app.asar.unpacked" / "out" / "main" / "chunks").glob("JavaVersion-*.jar"))
        if not unpacked_jars:
            raise RuntimeError("asar pack failed to unpack JavaVersion-*.jar into app.asar.unpacked")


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
    if not jar_path.exists():
        raise FileNotFoundError(f"Required build artifact not found: {jar_path}")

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
    write_crlf_ascii(out_dir / "Start_SlimeVR_Beta.cmd", START_CMD)
    write_crlf_ascii(out_dir / "README_FIRST.txt", README_FIRST)
    write_crlf_ascii(res_dir / "launch_beta.ps1", LAUNCH_BETA_PS1)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(out_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(out_dir).as_posix()
                zf.write(file_path, arcname)

    return out_dir, zip_path


def build_linux_tarball(server_dir: Path, tar_prefix: str, cache_dir: Path) -> Path:
    dist_dir = server_dir / "dist"
    jar_path = dist_dir / "slimevr.jar"
    udev_rules = server_dir / "gui" / "electron" / "resources" / "69-slimevr-devices.rules"
    for req in (jar_path, udev_rules):
        if not req.exists():
            raise FileNotFoundError(f"Required Linux package artifact not found: {req}")

    short_hash = get_short_hash(server_dir)
    electron_ver = resolve_electron_version(server_dir)
    electron_zip = ensure_electron_linux_zip(electron_ver, cache_dir)

    root_name = f"{tar_prefix}_{short_hash}"
    tar_path = dist_dir / f"{root_name}.tar.gz"
    for stale_tar in dist_dir.glob(f"{tar_prefix}_*.tar.gz"):
        stale_tar.unlink()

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

            put_bytes("Start_SlimeVR_Beta.sh", encode_lf_ascii(START_LINUX_SH), 0o755)
            put_bytes("Start_Server_Headless.sh", encode_lf_ascii(START_HEADLESS_SH), 0o755)
            put_bytes("README_LINUX.txt", encode_lf_ascii(README_LINUX), 0o644)
            put_bytes(
                "69-slimevr-devices.rules",
                udev_rules.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8"),
                0o644,
            )
            put_bytes("slimevr.jar", jar_path.read_bytes(), 0o644)
            put_bytes(".runtime/linux_common.sh", encode_lf_ascii(LINUX_COMMON_SH), 0o644)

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
                    put_bytes(f".runtime/resources/{rel}", fpath.read_bytes(), 0o644)

    return tar_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build zero-trace portable SlimeVR packages (Windows ZIP / Linux x64 tar.gz).")
    parser.add_argument("--server-dir", type=Path, default=DEFAULT_SERVER_DIR)
    parser.add_argument("--target", choices=("windows", "linux", "all"), default="windows")
    parser.add_argument("--folder-name", default="SlimeVR_Custom_Portable")
    parser.add_argument("--zip-prefix", default="SlimeVR_Custom_Portable")
    parser.add_argument("--linux-prefix", default="SlimeVR_Custom_Portable_Linux_x64")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    server_dir = args.server_dir.resolve()
    if args.target in ("windows", "all"):
        out_dir, zip_path = build_package(server_dir, args.folder_name, args.zip_prefix)
        zip_mib = zip_path.stat().st_size / (1024 * 1024)
        print(f"Unpacked folder : {out_dir}")
        print(f"Portable ZIP    : {zip_path} ({zip_mib:.2f} MiB)")

    if args.target in ("linux", "all"):
        tar_path = build_linux_tarball(server_dir, args.linux_prefix, args.cache_dir.resolve())
        tar_mib = tar_path.stat().st_size / (1024 * 1024)
        print(f"Linux x64 tar.gz: {tar_path} ({tar_mib:.2f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
