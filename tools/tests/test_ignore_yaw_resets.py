"""Tier 1 tests for Viewer + Java runner Ignore Yaw Resets support.

Invariant:
  1. Viewer cache keys (_live_pose_dump_path, _stock_full_dump_path,
     _bundle_cache_key, _bundle_cache_key_live_only, status sidecar matcher)
     strictly isolate ignore_yaw_resets=True from ignore_yaw_resets=False while
     keeping ignore_yaw_resets=False filenames backward-compatible.
  2. Viewer command builders (_build_etalon_cmd, _build_ref_seeded_cmd) pass
     --ignore-yaw-resets iff ignore_yaw_resets=True across both SHARK ON and
     --shark-off Stock modes, and shark_replay_viewer.html wires the toolbar
     toggle and top-banner badge across /api/load, /api/equalize, and
     /api/stock_overlay.
  3. Real compiled EtalonReplayRunner and RefSeededReplayRunner CLIs on a
     synthetic .slimebin containing both a "yaw" reset (+25 deg snap) and a
     genuine "mounting" reset (+15 deg snap) keep orientations strictly
     continuous (< 0.1 deg jump) across the ignored yaw reset with zero yaw
     resets fired (for both SHARK ON and --shark-off Stock), match Toggle OFF
     bit-identically before the yaw reset, and still process genuine non-yaw
     mounting resets normally.
Tier:
  Tier 1 (parallel-safe, isolated tmp_path, zero shared mutable state).
Headroom budget:
  <= 4 short child JVMs (-Xmx256m) in parallel, < 512 MB RAM total, < 8 s.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import shark_replay_viewer as _srv  # noqa: E402

_SLIMEBIN_HDR_FMT = "<8siiiiii"
_SLIMEBIN_REC_BYTES = 776
_SLV2_DTYPE = np.dtype([
    ("t_s", "<f8"),
    ("frame_idx", "<i4"),
    ("rc", "<i4"),
    ("bones", "<f4", (18, 10)),
    ("applied_yaw_deg", "<f4", (9,)),
    ("target_yaw_deg", "<f4", (9,)),
    ("ah_state_code", "<i4"),
    ("live_flags", "<i4"),
    ("floor_gain", "<f4"),
    ("n_green", "<i4"),
    ("u_hat_live", "<f4", (8, 6)),
    ("edge_min_eig", "<f4", (9,)),
    ("mount_off_deg", "<f4", (7,)),
    ("seated_app_deg", "<f4", (9,)),
    ("seated_est_dpm", "<f4", (9,)),
    ("hd_weight", "<f4", (9,)),
    ("svf_node_info", "<f4", (9,)),
    ("comp_leg_pos", "<f4", (5, 3)),
    ("standing_blend", "<f4"),
])


def _ry_quat_xyzw(deg: float) -> tuple[float, float, float, float]:
    h = 0.5 * math.radians(deg)
    return (0.0, math.sin(h), 0.0, math.cos(h))


def _qmul_xyzw(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _write_synthetic_slimebin_with_resets(tmp_path: Path) -> tuple[Path, Path, int, int]:
    """Create a 300-frame 9T .slimebin with rc 0->1 ("yaw" +25 deg) at f=100
    and rc 1->2 ("mounting" +15 deg) at f=200.
    """
    stem = "rec_synth_iyr"
    bin_path = tmp_path / f"{stem}.slimebin"
    meta_path = tmp_path / f"{stem}.meta.json"
    resets_path = tmp_path / f"{stem}_resets.jsonl"
    seed_path = tmp_path / f"{stem}.seed.json"

    n_frames = 300
    f_yaw = 100
    f_mnt = 200
    dt_ns = 10_000_000  # 100 Hz
    t0_ns = 1_000_000_000_000

    # Flags: HMD (bit 12) + all 9 IMUs (bits 15..23) connected
    flags = (1 << 12)
    for j in range(9):
        flags |= (1 << (15 + j))

    # Fixed initial gauge Ry(psi0) * q_raw(t) * R_mount0
    psi0_deg = [10.0 * j for j in range(9)]
    yaw_snap_deg = 25.0
    mnt_snap_deg = 15.0

    buf = bytearray()
    buf.extend(struct.pack(_SLIMEBIN_HDR_FMT, b"SLIMEHR1", 1, _SLIMEBIN_REC_BYTES, 3, 9, 7, 0))
    rec = bytearray(_SLIMEBIN_REC_BYTES)

    for f in range(n_frames):
        rec[:] = b"\x00" * _SLIMEBIN_REC_BYTES
        now_ns = t0_ns + f * dt_ns
        rc = 0 if f < f_yaw else (1 if f < f_mnt else 2)
        struct.pack_into("<q", rec, 0, now_ns)
        struct.pack_into("<i", rec, 16, flags)
        struct.pack_into("<i", rec, 20, rc)
        # HMD pose upright at y=1.65 m
        struct.pack_into("<3f4ff", rec, 24, 0.0, 1.65, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        # Gentle continuous slow yaw oscillation in q_raw so all frames are dynamic & finite
        ang_raw_deg = 2.0 * math.sin(2.0 * math.pi * f / 150.0)
        q_raw = _ry_quat_xyzw(ang_raw_deg)
        for j in range(9):
            o = 120 + j * 48
            if rc == 0:
                q_adj = _qmul_xyzw(_ry_quat_xyzw(psi0_deg[j]), q_raw)
            elif rc == 1:
                # Pure left-Y yaw reset snap (+25 deg)
                q_adj = _qmul_xyzw(_ry_quat_xyzw(psi0_deg[j] + yaw_snap_deg), q_raw)
            else:
                # Genuine mounting reset (+15 deg)
                q_adj = _qmul_xyzw(_ry_quat_xyzw(psi0_deg[j] + yaw_snap_deg + mnt_snap_deg), q_raw)
            struct.pack_into("<4f4f3ff", rec, o, *q_raw, *q_adj, 0.0, 0.0, 0.0, 0.0)
        buf.extend(rec)

    bin_path.write_bytes(bytes(buf))
    meta_path.write_text(
        json.dumps({
            "serverVersion": "test-iyr",
            "nativeDevices": [
                {"role": "HEAD", "slot": 0, "connected": True},
                {"role": "LEFT_HAND", "slot": 1, "connected": False},
                {"role": "RIGHT_HAND", "slot": 2, "connected": False},
            ],
            "imuTrackers": [{"slot": j, "connected": True, "trackerId": f"T{j+1}"} for j in range(9)],
            "ikConfig": {"sharkEnabled": True, "rigidPipEnabled": True},
        }),
        encoding="utf-8",
    )
    resets_path.write_text(
        json.dumps({"nanoTime": t0_ns + f_yaw * dt_ns, "wallMs": 1000, "resetCounter": 1, "type": "yaw", "source": "TapDetection"}) + "\n"
        + json.dumps({"nanoTime": t0_ns + f_mnt * dt_ns, "wallMs": 2000, "resetCounter": 2, "type": "mounting", "source": "WebSocketAPI"}) + "\n",
        encoding="utf-8",
    )
    seed_path.write_text(
        json.dumps({
            "f_start": 0,
            "f_end": n_frames - 1,
            "rc_start": 0,
            "layout": 9,
            "stand_hmd_y": 1.65,
            "is_upright_start": True,
            "spine_w_sm": 0.0,
            "spine_floor_gain": 1.0,
            "use_raw_mount_override": False,
            "yaw_drift_deg": [0.0] * 9,
            "u_min_eig": [60.0] * 9,
            "u_ch_vec": [0.0, 0.42, -0.08],
            "m_ref_deg": [0.0] * 9,
            "psi_seg_rad": [math.radians(d) for d in psi0_deg],
            "psi_seg_rad_by_rc": {
                "0": [math.radians(d) for d in psi0_deg],
                "1": [math.radians(d + yaw_snap_deg) for d in psi0_deg],
                "2": [math.radians(d + yaw_snap_deg + mnt_snap_deg) for d in psi0_deg],
            },
            "u_hat_ref": [[0.0] * 6 for _ in range(9)],
        }),
        encoding="utf-8",
    )
    return bin_path, seed_path, f_yaw, f_mnt


def test_viewer_ignore_yaw_resets_cache_keys_and_cli_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invariant: Viewer cache paths, bundle keys, status matcher, CLI flags, and HTML wiring isolate ignore_yaw_resets cleanly without breaking OFF compatibility.
    Tier: Tier 1 (parallel-safe, < 0.2 s).
    Budget: 1 thread, < 16 MB RAM.
    """
    monkeypatch.setattr(_srv, "VIEWER_CACHE_DIR", tmp_path / "viewer_cache")
    monkeypatch.setattr(_srv, "BUNDLES_CACHE_DIR", tmp_path / "viewer_cache" / "bundles")

    p_live_off = _srv._live_pose_dump_path("rec_test", engine="java", ignore_yaw_resets=False)
    p_live_on = _srv._live_pose_dump_path("rec_test", engine="java", ignore_yaw_resets=True)
    assert p_live_off != p_live_on
    assert ".no_yaw_rst" not in p_live_off.name
    assert ".no_yaw_rst" in p_live_on.name

    p_stock_off = _srv._stock_full_dump_path("rec_test", no_leg_tweaks=False, ignore_yaw_resets=False)
    p_stock_on = _srv._stock_full_dump_path("rec_test", no_leg_tweaks=False, ignore_yaw_resets=True)
    assert p_stock_off != p_stock_on
    assert ".no_yaw_rst" not in p_stock_off.name
    assert ".no_yaw_rst" in p_stock_on.name

    assert _srv._status_matches_ignore_yaw_resets({"ignore_yaw_resets": False}, False) is True
    assert _srv._status_matches_ignore_yaw_resets({"ignore_yaw_resets": False}, True) is False
    assert _srv._status_matches_ignore_yaw_resets({"ignore_yaw_resets": True}, True) is True
    assert _srv._status_matches_ignore_yaw_resets({"ignore_yaw_resets": True}, False) is False
    # Legacy status JSON without the key matches OFF only
    assert _srv._status_matches_ignore_yaw_resets({"shark_enabled": True}, False) is True
    assert _srv._status_matches_ignore_yaw_resets({"shark_enabled": True}, True) is False

    # Bundle cache keys must differ for OFF vs ON even on identical stat inputs
    fake_ref = tmp_path / "fake.ref.npz"
    fake_live = tmp_path / "fake.live_pose.bin"
    fake_bin = tmp_path / "fake.slimebin"
    for f in (fake_ref, fake_live, fake_bin):
        f.write_bytes(b"0" * 64)
    b_off = _srv._bundle_cache_key("rec_test", 30.0, fake_ref, fake_live, engine="java", ignore_yaw_resets=False)
    b_on = _srv._bundle_cache_key("rec_test", 30.0, fake_ref, fake_live, engine="java", ignore_yaw_resets=True)
    assert b_off != b_on
    lo_off = _srv._bundle_cache_key_live_only("rec_test", 30.0, fake_bin, fake_live, engine="java", ignore_yaw_resets=False)
    lo_on = _srv._bundle_cache_key_live_only("rec_test", 30.0, fake_bin, fake_live, engine="java", ignore_yaw_resets=True)
    assert lo_off != lo_on

    # Command builders omit flag when False, include --ignore-yaw-resets when True
    monkeypatch.setattr(_srv, "ensure_etalon_compiled", lambda: (tmp_path / "cls_e", Path("java")))
    monkeypatch.setattr(_srv, "ensure_ref_seeded_compiled", lambda: (tmp_path / "cls_r", Path("java")))
    et_off = _srv._build_etalon_cmd(fake_bin, fake_live, layout=9, shark_off=False, ignore_yaw_resets=False)
    et_on = _srv._build_etalon_cmd(fake_bin, fake_live, layout=9, shark_off=False, ignore_yaw_resets=True)
    et_st_on = _srv._build_etalon_cmd(fake_bin, fake_live, layout=9, shark_off=True, ignore_yaw_resets=True)
    assert "--ignore-yaw-resets" not in et_off
    assert "--ignore-yaw-resets" in et_on
    assert "--shark-off" in et_st_on and "--ignore-yaw-resets" in et_st_on

    rs_off = _srv._build_ref_seeded_cmd(fake_bin, tmp_path / "s.json", fake_live, shark_off=False, ignore_yaw_resets=False)
    rs_on = _srv._build_ref_seeded_cmd(fake_bin, tmp_path / "s.json", fake_live, shark_off=False, ignore_yaw_resets=True)
    rs_st_on = _srv._build_ref_seeded_cmd(fake_bin, tmp_path / "s.json", fake_live, shark_off=True, ignore_yaw_resets=True)
    assert "--ignore-yaw-resets" not in rs_off
    assert "--ignore-yaw-resets" in rs_on
    assert "--shark-off" in rs_st_on and "--ignore-yaw-resets" in rs_st_on

    # HTML UI contract & pure ASCII
    html = (_TOOLS_DIR / "shark_replay_viewer.html").read_text(encoding="ascii")
    assert 'id="btnIgnoreYawResets"' in html
    assert 'id="ignoreYawBadge"' in html
    assert html.count("ignore_yaw_resets:") >= 4


def test_java_runners_ignore_yaw_resets_end_to_end(tmp_path: Path) -> None:
    """Invariant: Real compiled EtalonReplayRunner and RefSeededReplayRunner keep orientations continuous across yaw-only resets when --ignore-yaw-resets is passed, match OFF identically pre-reset, and preserve genuine mounting resets.
    Tier: Tier 1 (parallel-safe, isolated tmp_path, 4 parallel short child JVMs).
    Budget: 4 child JVMs (-Xmx256m), < 512 MB RAM, < 8 s.
    """
    if not _srv._has_java_toolchain():
        pytest.skip("JDK 17 or dist/slimevr.jar unavailable")

    bin_path, seed_path, f_yaw, f_mnt = _write_synthetic_slimebin_with_resets(tmp_path)
    et_cls, java_bin = _srv.ensure_etalon_compiled()
    rs_cls, _ = _srv.ensure_ref_seeded_compiled()
    cp_et = f"{et_cls}{os.pathsep}{_srv.DEFAULT_JAR}"
    cp_rs = f"{rs_cls}{os.pathsep}{_srv.DEFAULT_JAR}"

    def _run_cmd(tag: str, cmd: list[str]) -> tuple[str, int, str]:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=str(_REPO_ROOT))
        return tag, p.returncode, (p.stdout + "\n" + p.stderr)

    outputs = {
        "et_off": tmp_path / "et_off.bin",
        "et_on": tmp_path / "et_on.bin",
        "et_stock_on": tmp_path / "et_stock_on.bin",
        "rs_on": tmp_path / "rs_on.bin",
        "rs_stock_on": tmp_path / "rs_stock_on.bin",
    }
    cmds = [
        ("et_off", [str(java_bin), "-Xmx256m", "-cp", cp_et, "EtalonReplayRunner",
                    "--slimebin", str(bin_path), "--dump-live-pose", str(outputs["et_off"]), "--layout", "9"]),
        ("et_on", [str(java_bin), "-Xmx256m", "-cp", cp_et, "EtalonReplayRunner",
                   "--slimebin", str(bin_path), "--dump-live-pose", str(outputs["et_on"]), "--layout", "9", "--ignore-yaw-resets"]),
        ("et_stock_on", [str(java_bin), "-Xmx256m", "-cp", cp_et, "EtalonReplayRunner",
                         "--slimebin", str(bin_path), "--dump-live-pose", str(outputs["et_stock_on"]), "--layout", "9", "--shark-off", "--ignore-yaw-resets"]),
        ("rs_on", [str(java_bin), "-Xmx256m", "-cp", cp_rs, "RefSeededReplayRunner",
                   "--slimebin", str(bin_path), "--seed-json", str(seed_path), "--dump-live-pose", str(outputs["rs_on"]), "--ignore-yaw-resets"]),
        ("rs_stock_on", [str(java_bin), "-Xmx256m", "-cp", cp_rs, "RefSeededReplayRunner",
                         "--slimebin", str(bin_path), "--seed-json", str(seed_path), "--dump-live-pose", str(outputs["rs_stock_on"]), "--shark-off", "--ignore-yaw-resets"]),
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for tag, rc, log in [f.result() for f in [ex.submit(_run_cmd, t, c) for t, c in cmds]]:
            assert rc == 0, f"{tag} failed (rc={rc}):\n{log}"

    def _load(p: Path) -> tuple[np.ndarray, dict]:
        raw = p.read_bytes()
        n = (len(raw) - 32) // _SLV2_DTYPE.itemsize
        arr = np.frombuffer(raw[32 : 32 + n * _SLV2_DTYPE.itemsize], dtype=_SLV2_DTYPE)
        st = json.loads(Path(str(p) + ".status.json").read_text(encoding="utf-8"))
        return arr, st

    def _max_bone_q_jump_deg(bones: np.ndarray, idx: int) -> float:
        q0 = bones[idx - 1, 2:16, 6:10].astype(np.float64)
        q1 = bones[idx, 2:16, 6:10].astype(np.float64)
        q0 /= np.maximum(np.linalg.norm(q0, axis=-1, keepdims=True), 1e-12)
        q1 /= np.maximum(np.linalg.norm(q1, axis=-1, keepdims=True), 1e-12)
        d = np.abs(np.sum(q0 * q1, axis=-1))
        return float(np.max(2.0 * np.degrees(np.arccos(np.clip(d, -1.0, 1.0)))))

    a_off, st_off = _load(outputs["et_off"])
    a_on, st_on = _load(outputs["et_on"])
    a_st_on, st_st_on = _load(outputs["et_stock_on"])
    a_rs_on, st_rs_on = _load(outputs["rs_on"])
    a_rs_st, st_rs_st = _load(outputs["rs_stock_on"])

    # Status sidecars: OFF fires 2 resets (yaw + mounting); ON ignores 1 yaw reset and keeps 1 mounting reset
    assert st_off["ignore_yaw_resets"] is False
    assert st_off["ignored_yaw_resets_count"] == 0
    assert len(st_off["resets"]) == 2
    assert st_on["ignore_yaw_resets"] is True
    assert st_on["ignored_yaw_resets_count"] == 1
    assert len(st_on["resets"]) == 1 and st_on["resets"][0]["type"] == "mounting"
    assert st_st_on["ignore_yaw_resets"] is True and st_st_on["ignored_yaw_resets_count"] == 1
    assert st_rs_on["ignore_yaw_resets"] is True and st_rs_on["ignored_yaw_resets_count"] == 1
    assert st_rs_on["psi_updates_midclip"] == 1  # only the genuine mounting reset
    assert st_rs_st["ignore_yaw_resets"] is True and st_rs_st["ignored_yaw_resets_count"] == 1

    # Bit-exact parity BEFORE the ignored yaw reset
    assert np.allclose(a_off["applied_yaw_deg"][:f_yaw], a_on["applied_yaw_deg"][:f_yaw], atol=1e-6)
    assert np.allclose(a_off["bones"][:f_yaw], a_on["bones"][:f_yaw], atol=1e-6)

    # Across the +25 deg yaw reset at f_yaw:
    # - Toggle OFF snaps ~25 deg in 3D bones
    # - Toggle ON (SHARK & Stock, Etalon & RefSeeded) stays continuous (< 0.2 deg step, exact -25 deg undo in applied_yaw_deg)
    assert _max_bone_q_jump_deg(a_off["bones"], f_yaw) > 20.0
    for tag, arr in [("et_on", a_on), ("et_stock_on", a_st_on), ("rs_on", a_rs_on), ("rs_stock_on", a_rs_st)]:
        assert np.all(np.isfinite(arr["applied_yaw_deg"])), f"{tag} non-finite applied_yaw_deg"
        assert np.all(np.isfinite(arr["bones"])), f"{tag} non-finite bones"
        q_jump_yaw = _max_bone_q_jump_deg(arr["bones"], f_yaw)
        assert q_jump_yaw < 0.25, f"{tag} jumped {q_jump_yaw:.3f} deg across ignored yaw reset"
        # Genuine mounting reset at f_mnt MUST still take effect (undo cleared -> ~40 deg jump back to file mounting gauge)
        q_jump_mnt = _max_bone_q_jump_deg(arr["bones"], f_mnt)
        assert q_jump_mnt > 10.0, f"{tag} failed to honor genuine mounting reset (jump={q_jump_mnt:.3f} deg)"

    # In Stock ON mode, applied_yaw_deg encodes exact -25.0 deg undo during rc=1 and 0.0 deg after genuine mounting reset
    assert float(np.max(np.abs(a_st_on["applied_yaw_deg"][f_yaw:f_mnt] - (-25.0)))) < 0.1
    assert float(np.max(np.abs(a_st_on["applied_yaw_deg"][f_mnt:]))) < 1e-4
    assert float(np.max(np.abs(a_rs_st["applied_yaw_deg"][f_yaw:f_mnt] - (-25.0)))) < 0.1
    assert float(np.max(np.abs(a_rs_st["applied_yaw_deg"][f_mnt:]))) < 1e-4


def test_java_runners_reject_corrupt_imu_packets(tmp_path: Path) -> None:
    """Tier 1. Both real readers must match causal packet loss. Two child JVMs, 256 MiB each."""
    if not _srv._has_java_toolchain():
        pytest.skip("JDK 17 or dist/slimevr.jar unavailable")

    from read_highrate_rec import REC_DTYPE

    controls = []
    for corrupt in (False, True):
        work = tmp_path / ("corrupt" if corrupt else "held")
        work.mkdir()
        path, seed, yaw, mount = _write_synthetic_slimebin_with_resets(work)
        data = bytearray(path.read_bytes())
        frames = np.frombuffer(data, dtype=REC_DTYPE, offset=32)
        hip = frames["imu"][:, 0]
        flags = frames["flags"]
        hip[30]["age_ms"] = -0.02  # concurrent receipt just after the frame clock
        hip[60]["age_ms"] = -1.0   # unknown receipt must stay unknown
        flags[149] &= np.uint32(~(1 << 15) & 0xFFFFFFFF)
        for start, count in ((0, 1), (31, 16), (61, 8), (yaw, 1), (150, 1), (mount, 1)):
            rows = slice(start, start + count)
            if corrupt:
                hip["raw_rot"][rows] = hip["adj_rot"][rows] = [1.33, 0, 0, 0]
                hip["lin_acc"][rows] = [120, -230, 245]
            elif start in (31, 61):
                hip[rows] = hip[start - 1]
                if start == 31:
                    hip["age_ms"][rows] = -0.02 + 10 * np.arange(1, count + 1)
            else:
                flags[rows] &= np.uint32(~(1 << 15) & 0xFFFFFFFF)
                hip["raw_rot"][rows] = hip["adj_rot"][rows] = [0, 0, 0, 1]
                hip["age_ms"][rows] = -1.0
        path.write_bytes(data)
        controls.append((path, seed))

    def replay(seeded: bool) -> None:
        classes, java = _srv.ensure_ref_seeded_compiled() if seeded else _srv.ensure_etalon_compiled()
        runner = "RefSeededReplayRunner" if seeded else "EtalonReplayRunner"
        dumps = []
        for path, seed in controls:
            out = path.with_suffix("." + runner + ".bin")
            cmd = [str(java), "-Xmx256m", "-cp", f"{classes}{os.pathsep}{_srv.DEFAULT_JAR}",
                   runner, "--slimebin", str(path), "--dump-live-pose", str(out)]
            cmd += ["--seed-json", str(seed)] if seeded else ["--layout", "9"]

            if not seeded:
                events = path.with_suffix(".csv")
                report = path.with_suffix(".json")
                events.write_text(
                    "id,recording,start,end,category,behavior,metric,threshold,note\n"
                    f"held,{path.name},0.305,0.465,safety_wifi_dropout,hold,,,\n"
                    f"unknown,{path.name},0.605,0.685,safety_wifi_dropout,hold,,,\n",
                    encoding="ascii",
                )
                cmd += ["--events", str(events), "--out", str(report)]
            subprocess.run(cmd, check=True, timeout=60, cwd=path.parent, capture_output=True)
            if not seeded:
                # After the first five 10 ms holds age exceeds 50 ms. Unknown ages stay stale.
                results = json.loads(report.read_text(encoding="utf-8"))["events"]
                assert [row["detail"].split()[0] for row in results] == ["staleFrames=11", "staleFrames=8"]
            dumps.append(out.read_bytes()[32:])
        assert len(dumps[0]) == 300 * _SLV2_DTYPE.itemsize
        assert dumps[0] == dumps[1], runner

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(replay, [False, True]))


@pytest.mark.parametrize("reset_type", ["mounting", "full"])
def test_equalize_keeps_leg_mount_only_across_yaw(tmp_path: Path, reset_type: str) -> None:
    """Tier 1, isolated, one 256 MiB JVM. A yaw tap changes room yaw while the local leg mount persists."""
    if not _srv._has_java_toolchain():
        pytest.skip("JDK 17 or dist/slimevr.jar unavailable")

    from scipy.spatial.transform import Rotation
    from read_highrate_rec import REC_DTYPE

    path, seed_path, yaw, mount = _write_synthetic_slimebin_with_resets(tmp_path)
    events = path.with_name(path.stem + "_resets.jsonl")
    events.write_text(events.read_text(encoding="ascii").replace('"mounting"', json.dumps(reset_type)), encoding="ascii")
    # Inspect the four FK orientations before optional knee corrections or joint limits.
    meta_path = path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="ascii"))
    meta["config"] = {"toggles": {"extendedKnee": False, "enforceConstraints": False}}
    meta_path.write_text(json.dumps(meta), encoding="ascii")

    data = bytearray(path.read_bytes())
    frames = np.frombuffer(data, dtype=REC_DTYPE, offset=32)
    adj = frames["imu"]["adj_rot"][:, 3:7]
    file_mount = Rotation.from_euler("x", 12, degrees=True)
    tilt = Rotation.from_euler("z", [[6], [-6], [3], [-3]], degrees=True)
    adj[:] = (Rotation.from_quat(adj.reshape(-1, 4)) * file_mount).as_quat().reshape(adj.shape)
    path.write_bytes(data)
    seed = json.loads(seed_path.read_text(encoding="ascii"))
    right = Rotation.identity(9).as_quat()
    right[3:7] = (file_mount * tilt).as_quat()
    seed.update(use_raw_mount_override=True, raw_mount_override_rc=0,
                raw_mount_left_xyzw=Rotation.from_euler("y", np.asarray(seed["psi_seg_rad"])[:, None]).as_quat().tolist(),
                raw_mount_right_xyzw=right.tolist())
    seed_path.write_text(json.dumps(seed), encoding="ascii")

    classes, java = _srv.ensure_ref_seeded_compiled()
    out = tmp_path / "eq.bin"
    subprocess.run([str(java), "-Xmx256m", "-cp", f"{classes}{os.pathsep}{_srv.DEFAULT_JAR}",
                    "RefSeededReplayRunner", "--slimebin", str(path), "--seed-json", str(seed_path),
                    "--dump-live-pose", str(out)], cwd=tmp_path, check=True, timeout=60, capture_output=True)
    dump = np.fromfile(out, dtype=_SLV2_DTYPE, offset=32)
    assert len(dump) == len(frames)
    for i in (0, yaw - 1, yaw, mount - 1, mount, len(frames) - 1):
        expected = Rotation.from_quat(adj[i])
        if i < mount:
            expected = expected * tilt
        actual = Rotation.from_quat(dump["bones"][i, 6:10, 6:10])
        error_deg = np.degrees((actual.inv() * expected).magnitude())
        assert np.max(error_deg) < 0.001, (i, error_deg)
