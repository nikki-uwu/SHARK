"""Unit tests for clean portable startup config migration in tools/build_portable_zip.py.

Verifies:
  1. Importing a dirty stock vrconfig.yml + ik_heading_config.yml saves reversible
     *.stock_snapshot.yml files and leaves the source directory 100% untouched.
  2. Preserves ONLY user hardware/body/tap trigger preferences:
     - trackers (tracker assignments & IDs)
     - skeleton (offsets & hmdHeight; drops toggles/values/floorHeight)
     - allowed tapDetection trigger choices (e.g. yawResetTaps: 3, yawResetTracker, etc.)
  3. Forces verified SHARK optimal defaults:
     - filters: {type: "none", amount: 0.0}
     - tapDetection.yawResetDelay: 2.0
     - ik_heading_config.yml poseDisagreementGuardEnabled: false
  4. Drops stale/conflicting settings (driftCompensation, stayAlignedConfig, legTweaks, etc.).
  5. Verifies the embedded Windows PowerShell functions in LAUNCH_BETA_PS1 produce the
     exact same clean migrated configs when executed directly under pwsh/powershell.

Pure ASCII (0 bytes > 127), stdlib-only (zero PyYAML/SciPy/torch), parallel-safe.
"""
from __future__ import annotations

import hashlib
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_PORTABLE_PATH = REPO_ROOT / "tools" / "build_portable_zip.py"


def _load_build_portable():
    spec = importlib.util.spec_from_file_location("build_portable_zip", BUILD_PORTABLE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_portable_zip"] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if s == "{}":
        return {}
    if s == "[]":
        return []
    if (len(s) >= 2 and s[0] == '"' and s[-1] == '"') or (len(s) >= 2 and s[0] == "'" and s[-1] == "'"):
        return s[1:-1]
    if s == "true":
        return True
    if s == "false":
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal indentation-aware parser for Jackson-serialized SlimeVR YAML configs."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    raw_lines = [ln.rstrip() for ln in text.splitlines()]
    idx = 0
    while idx < len(raw_lines):
        line = raw_lines[idx]
        idx += 1
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped in ("---", "..."):
            continue
        indent = len(line) - len(line.lstrip(" "))
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if stripped.startswith("- "):
            assert isinstance(parent, list), f"Unexpected list item under {type(parent)}: {line}"
            parent.append(_parse_scalar(stripped[2:]))
            continue
        # Split on first ": " or trailing ":" outside quotes
        in_quote = False
        colon_pos = -1
        for ci, ch in enumerate(stripped):
            if ch == '"':
                in_quote = not in_quote
            elif ch == ":" and not in_quote and (ci == len(stripped) - 1 or stripped[ci + 1] == " "):
                colon_pos = ci
                break
        assert colon_pos > 0, f"Malformed YAML line: {line}"
        key = _parse_scalar(stripped[:colon_pos].strip())
        rest = stripped[colon_pos + 1 :].strip()
        assert isinstance(parent, dict), f"Expected dict parent for {line}"
        if rest == "":
            # Peek next non-empty line to decide dict vs list
            is_list = False
            for nxt in raw_lines[idx:]:
                ns = nxt.strip()
                if not ns or ns.startswith("#"):
                    continue
                is_list = ns.startswith("- ")
                break
            child: Any = [] if is_list else {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(rest)
    return root


DIRTY_STOCK_VRCONFIG = """---
filters:
  type: "prediction"
  amount: 0.3
driftCompensation:
  enabled: true
  amount: 0.8
stayAlignedConfig:
  enabled: true
legTweaks:
  correctionStrength: 0.9
skeleton:
  toggles:
    extendedSpineModel: false
    floorClip: true
  values:
    footShift: 0.12
  offsets:
    head: 0.10
    neck: 0.11
    upperChest: 0.17
    chest: 0.15
    waist: 0.19
    hip: 0.04
    upperLeg: 0.43
    lowerLeg: 0.49
    shouldersWidth: 0.34
    shouldersDistance: 0.09
    upperArm: 0.28
    lowerArm: 0.26
  hmdHeight: 1.72
  floorHeight: 0.05
tapDetection:
  yawResetDelay: 0.2
  fullResetDelay: 0.3
  mountingResetDelay: 0.4
  yawResetEnabled: true
  fullResetEnabled: false
  mountingResetEnabled: true
  yawResetTracker: "CHEST"
  fullResetTracker: "LEFT_UPPER_LEG"
  mountingResetTracker: "RIGHT_UPPER_LEG"
  yawResetTaps: 3
  fullResetTaps: 4
  mountingResetTaps: 3
  setupMode: true
  numberTrackersOverThreshold: 5
trackers:
  "udp://192.168.1.50/0":
    designation: "body:chest"
    customName: "ChestIMU"
    mountingOrientation:
      x: 0.0
      y: 0.70710677
      z: 0.0
      w: 0.70710677
  "udp://192.168.1.51/0":
    designation: "body:hip"
    customName: "HipIMU"
modelVersion: "15"
"""

DIRTY_IK_HEADING_CONFIG = """---
version: 1
autoHeadingEnabled: true
poseDisagreementGuardEnabled: true
savedStrapTimestampMs: 1733500000000
savedStrapOffsets:
  "udp://192.168.1.50/0":
    - 0.01
    - 0.02
    - 0.03
"""


def _assert_migrated_vrconfig_valid(migrated_text: str) -> None:
    cfg = _parse_simple_yaml(migrated_text)

    # 1. Forced SHARK defaults
    assert cfg["filters"] == {"type": "none", "amount": 0.0}
    assert cfg["tapDetection"]["yawResetDelay"] == 2.0

    # 2. Preserved user tap triggers (and dropped stale setupMode / fullResetDelay / numberTrackersOverThreshold)
    td = cfg["tapDetection"]
    assert td["yawResetTaps"] == 3
    assert td["yawResetTracker"] == "CHEST"
    assert td["yawResetEnabled"] is True
    assert td["fullResetEnabled"] is False
    assert td["mountingResetEnabled"] is True
    assert td["fullResetTaps"] == 4
    assert td["fullResetTracker"] == "LEFT_UPPER_LEG"
    assert td["mountingResetTaps"] == 3
    assert td["mountingResetTracker"] == "RIGHT_UPPER_LEG"
    assert "setupMode" not in td
    assert "fullResetDelay" not in td
    assert "mountingResetDelay" not in td
    assert "numberTrackersOverThreshold" not in td

    # 3. Preserved skeleton offsets & hmdHeight ONLY (dropped toggles / values / floorHeight)
    skel = cfg["skeleton"]
    assert skel["hmdHeight"] == 1.72
    assert skel["offsets"]["upperLeg"] == 0.43
    assert skel["offsets"]["shouldersWidth"] == 0.34
    assert skel["offsets"]["lowerArm"] == 0.26
    assert "toggles" not in skel
    assert "values" not in skel
    assert "floorHeight" not in skel

    # 4. Preserved tracker assignments & IDs
    trks = cfg["trackers"]
    assert trks["udp://192.168.1.50/0"]["designation"] == "body:chest"
    assert trks["udp://192.168.1.50/0"]["customName"] == "ChestIMU"
    assert trks["udp://192.168.1.51/0"]["designation"] == "body:hip"

    # 5. Dropped stale conflicting top-level settings
    assert "driftCompensation" not in cfg
    assert "stayAlignedConfig" not in cfg
    assert "legTweaks" not in cfg
    assert str(cfg["modelVersion"]) == "15"


def _assert_migrated_ik_config_valid(migrated_text: str) -> None:
    cfg = _parse_simple_yaml(migrated_text)
    assert cfg["poseDisagreementGuardEnabled"] is False
    assert cfg["autoHeadingEnabled"] is True
    assert cfg["savedStrapTimestampMs"] == 1733500000000
    assert cfg["savedStrapOffsets"]["udp://192.168.1.50/0"] == [0.01, 0.02, 0.03]


def test_clean_portable_migration_python_helper_and_source_immutability(tmp_path: Path) -> None:
    mod = _load_build_portable()

    src_dir = tmp_path / "real_appdata" / "dev.slimevr.SlimeVR"
    iso_dir = tmp_path / "portable" / "data" / "dev.slimevr.SlimeVR"
    src_dir.mkdir(parents=True)

    src_vr = src_dir / "vrconfig.yml"
    src_ik = src_dir / "ik_heading_config.yml"
    src_vr.write_text(DIRTY_STOCK_VRCONFIG, encoding="utf-8")
    src_ik.write_text(DIRTY_IK_HEADING_CONFIG, encoding="utf-8")

    vr_sha_before = hashlib.sha256(src_vr.read_bytes()).hexdigest()
    ik_sha_before = hashlib.sha256(src_ik.read_bytes()).hexdigest()

    mod.migrate_portable_configs(src_dir, iso_dir)

    # Source files MUST remain byte-for-byte untouched!
    assert hashlib.sha256(src_vr.read_bytes()).hexdigest() == vr_sha_before
    assert hashlib.sha256(src_ik.read_bytes()).hexdigest() == ik_sha_before

    # Reversible snapshots MUST match original sources verbatim
    assert (iso_dir / "vrconfig.stock_snapshot.yml").read_text(encoding="utf-8") == DIRTY_STOCK_VRCONFIG
    assert (iso_dir / "ik_heading_config.stock_snapshot.yml").read_text(encoding="utf-8") == DIRTY_IK_HEADING_CONFIG

    # Migrated outputs MUST satisfy the clean allowlist + SHARK defaults contract
    _assert_migrated_vrconfig_valid((iso_dir / "vrconfig.yml").read_text(encoding="utf-8"))
    _assert_migrated_ik_config_valid((iso_dir / "ik_heading_config.yml").read_text(encoding="utf-8"))

    # Missing poseDisagreementGuardEnabled key must also be appended as false
    ik_missing = mod.migrate_ik_heading_config_text("version: 1\nautoHeadingEnabled: true\n")
    assert _parse_simple_yaml(ik_missing)["poseDisagreementGuardEnabled"] is False


@pytest.mark.slow
def test_clean_portable_migration_embedded_powershell_and_linux_scripts(tmp_path: Path) -> None:
    mod = _load_build_portable()

    # Check Linux bash/awk launcher carries the exact clean migration functions and allowlist
    linux_sh: str = mod.LINUX_COMMON_SH
    assert "migrate_vrconfig_clean_portable" in linux_sh
    assert "patch_ik_heading_config_portable" in linux_sh
    assert "yawResetDelay: 2.0" in linux_sh
    assert "poseDisagreementGuardEnabled: false" in linux_sh
    for k in mod.ALLOWED_PORTABLE_TAP_KEYS:
        assert k in linux_sh, f"Missing allowlist tap key {k} in LINUX_COMMON_SH"

    # Extract and execute the real Windows PowerShell migration functions from LAUNCH_BETA_PS1
    ps_script: str = mod.LAUNCH_BETA_PS1
    start_idx = ps_script.index("function Convert-VrConfigCleanPortable")
    end_idx = ps_script.index("# 1. Verify SlimeVR ports are free")
    ps_funcs = ps_script[start_idx:end_idx]

    src_vr = tmp_path / "src_vrconfig.yml"
    src_ik = tmp_path / "src_ik.yml"
    out_vr = tmp_path / "out_vrconfig.yml"
    out_ik = tmp_path / "out_ik.yml"
    src_vr.write_text(DIRTY_STOCK_VRCONFIG, encoding="utf-8")
    src_ik.write_text(DIRTY_IK_HEADING_CONFIG, encoding="utf-8")

    runner = tmp_path / "run_ps_migration.ps1"
    runner.write_text(
        ps_funcs
        + "\n"
        + f"$rawVr = [System.IO.File]::ReadAllText('{src_vr}', [System.Text.Encoding]::UTF8)\n"
        + "$resVr = Convert-VrConfigCleanPortable $rawVr\n"
        + f"[System.IO.File]::WriteAllText('{out_vr}', $resVr, (New-Object System.Text.UTF8Encoding($false)))\n"
        + f"$rawIk = [System.IO.File]::ReadAllText('{src_ik}', [System.Text.Encoding]::UTF8)\n"
        + "$resIk = Convert-IkHeadingConfigPortable $rawIk\n"
        + f"[System.IO.File]::WriteAllText('{out_ik}', $resIk, (New-Object System.Text.UTF8Encoding($false)))\n",
        encoding="utf-8",
    )

    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        if sys.platform == "win32":
            assert shell is not None, "Expected pwsh or powershell on Windows to test LAUNCH_BETA_PS1 directly"
        return
    proc = subprocess.run(
        [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(runner)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"PowerShell migration failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    _assert_migrated_vrconfig_valid(out_vr.read_text(encoding="utf-8"))
    _assert_migrated_ik_config_valid(out_ik.read_text(encoding="utf-8"))
    # Ensure source files untouched
    assert src_vr.read_text(encoding="utf-8") == DIRTY_STOCK_VRCONFIG
    assert src_ik.read_text(encoding="utf-8") == DIRTY_IK_HEADING_CONFIG
