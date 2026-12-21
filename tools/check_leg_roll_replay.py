"""Opt-in real wear regression on the compiled server. Run from the SHARK root.

    python tools/check_leg_roll_replay.py --jar path/to/slimevr.jar

Tier 1. Up to four parallel single-core JVMs, 768 MiB heap each, temporary
SLIMELV2 dumps (~1.6 GiB total). Uses the ordinary recorded mounting, no
reference cache or pose seed. Only pure yaw taps may be suppressed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _name in ("OMP", "OPENBLAS", "MKL", "NUMBA", "TORCH", "VECLIB_MAXIMUM"):
    os.environ[_name + "_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
from scipy.spatial.transform import Rotation

from compare_live_vs_reference import load_live_pose_bin
from read_highrate_rec import HEADER_BYTES, REC_DTYPE
from replay_calibration import recorded_calibration
from run_etalon_check import (
    DEFAULT_JAR, DEFAULT_RUNNER_JAVA, DEFAULT_SESSIONS_DIR, DEFAULT_SLIMEVR_DIR,
    bound_workers, ensure_runner_compiled, find_jdk_tools,
)

# Session IDs, expected yaw taps, expected mounting events. Old captures
# have no proof of calibrated startup. Their job here is reset continuity.
CASES = {
    "rec_2026-12-19_064735": (0, 1),
    "rec_2026-12-18_083107": (0, 0),
    "rec_2026-12-05_062454": (6, 1),
    "rec_2026-11-30_023041": (2, 0),
}
# Independently identified upright checks in the recording timelines.
# Positive Z tilts the left thigh inward. Negative Z tilts the right inward.
STANCES = {
    "rec_2026-12-19_064735": (3244, 3247, 0),
    "rec_2026-12-18_083107": (144, 155, 1),
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def roll(q: np.ndarray) -> np.ndarray:
    """YXZ roll from the gravity row, independent of world yaw, upright only."""
    x, y, z, w = q.astype(np.float64).T
    return np.degrees(np.arctan2(2 * (x * y + w * z), 1 - 2 * (x * x + z * z)))


def check_stance(path: Path, raw: np.ndarray, pose: dict) -> str:
    start, stop, side = STANCES[path.stem]
    sl = slice(*np.searchsorted(pose["t_s"], [start, stop]))
    require(pose["t_s"][-1] >= stop, f"{path.stem}: incomplete stance")
    sign = 1 if side == 0 else -1
    old = sign * np.median(roll(raw["imu"]["adj_rot"][sl, 3 + side]))
    new = sign * np.median(roll(pose["quat_xyzw"][sl, 6 + side]))
    recorded = raw["post_pos"][sl, 3:5]
    replayed = pose["computed_leg_pos"][sl, 1:3]
    before, after = [100 * np.median(np.linalg.norm(k[:, 1] - k[:, 0], axis=1))
                     for k in (recorded, replayed)]
    detail = (f"{start}-{stop}s {'LR'[side]} inward {old:.2f} -> {new:.2f} deg, "
              f"post knee distance {before:.2f} -> {after:.2f} cm")
    # These stances have independently verified inward mounting bias. Require
    # reduced tilt beyond natural 1-3 deg valgus and a visible downstream gain
    # (~2 cm for 3 deg on a 40 cm thigh), without prescribing a stance width.
    require(old - abs(new) > 3 and after - before > 2, f"{path.stem}: {detail}")
    return detail


def check_events(path: Path, raw: np.ndarray, pose: dict, status: dict) -> str:
    log = path.with_name(path.stem + "_resets.jsonl")
    events = [json.loads(row) for row in log.read_text("utf-8").splitlines() if row.strip()]
    idx = np.flatnonzero(np.diff(raw["reset_counter"])) + 1
    retained = []
    skipped = 0
    worst = 0.0
    for i, ev in zip(idx, events, strict=True):
        require(raw["reset_counter"][i] == ev["resetCounter"]
                and raw["nano_time"][i - 1] <= ev["nanoTime"] <= raw["nano_time"][i],
                f"{path.stem}: unmatched event at {i}")
        if ev["type"] != "yaw":
            retained.append((int(i), ev["type"], ev["source"]))
            continue
        skipped += 1
        # A tap must not move any FK torso/leg more than raw body motion
        # plus the project 1 deg noise allowance in that single frame.
        def step(q: np.ndarray) -> float:
            a = Rotation.from_quat(q[i - 1])
            b = Rotation.from_quat(q[i])
            return float(np.degrees((a.inv() * b).magnitude()).max())

        live = step(pose["quat_xyzw"][:, 3:10])
        require(live <= 1 + step(raw["imu"]["raw_rot"][:, :7]), f"{path.stem}: jump at {i}")
        worst = max(worst, live)
    expected_yaw, expected_mounts = CASES[path.stem]
    actual = [(r["frame_idx"], r["type"], r["source"]) for r in status["resets"]]
    require(status["ignore_yaw_resets"] and status["ignored_yaw_resets_count"] == skipped == expected_yaw
            and actual == retained and [r[1] for r in actual] == ["mounting"] * expected_mounts,
            f"{path.stem}: unexpected reset handling, skipped={skipped}, retained={actual}")
    return f"skipped {skipped} yaw, kept {len(actual)} mount, max tap step {worst:.3f} deg"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jar", type=Path, default=DEFAULT_JAR)
    parser.add_argument("--sessions", type=Path, default=DEFAULT_SESSIONS_DIR)
    args = parser.parse_args()
    jar = args.jar.resolve(strict=True)
    paths = [(args.sessions / (name + ".slimebin")).resolve(strict=True) for name in CASES]
    contexts = {}
    for p in paths:
        p.with_suffix(".meta.json").resolve(strict=True)
        p.with_name(p.stem + "_resets.jsonl").resolve(strict=True)
        ctx = recorded_calibration(p)
        require(ctx.initial == (p.stem in STANCES)
                and len(ctx.windows) == int(p.stem.endswith("_064735")),
                f"{p.stem}: missing or conflicting calibration evidence: {ctx}")
        contexts[p] = ctx
    digest = hashlib.sha256(jar.read_bytes()).hexdigest()
    workers, budget = bound_workers(None, len(paths), max_speed=True)
    print(f"JAR {digest}, {workers} workers, {budget}", flush=True)
    javac, java, _ = find_jdk_tools(DEFAULT_SLIMEVR_DIR)
    with tempfile.TemporaryDirectory(prefix="shark-roll-") as tmp:
        classes = Path(tmp) / "classes"
        ensure_runner_compiled(DEFAULT_RUNNER_JAVA, jar, classes, javac)

        def run(path: Path) -> str:
            dest = Path(tmp) / path.stem
            dest.mkdir()
            dump = dest / "pose.bin"
            info = dest / "status.json"
            ctx = contexts[path]
            cmd = [
                str(java), "-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-Xmx768m",
                f"-Djava.io.tmpdir={dest}", "-cp", f"{classes}{os.pathsep}{jar}",
                "EtalonReplayRunner", "--slimebin", str(path), "--layout", "9", "--stride", "1",
                "--ignore-yaw-resets", "--dump-live-pose", str(dump), "--dump-status-json", str(info),
                *ctx.args(seeded=False),
            ]
            subprocess.run(cmd, check=True, cwd=dest, stdout=subprocess.DEVNULL)
            status = json.loads(info.read_text("utf-8"))
            pose = load_live_pose_bin(dump, gate_mode=True)
            raw = np.memmap(path, REC_DTYPE, mode="r", offset=HEADER_BYTES)
            require(status["jar_sha256"].lower() == digest and status["shark_enabled"]
                    and np.array_equal(pose["frame_idx"], np.arange(len(raw)))
                    and np.array_equal(pose["rc"], raw["reset_counter"])
                    and np.allclose(pose["t_s"], (raw["nano_time"] - raw["nano_time"][0]) * 1e-9,
                                    rtol=0, atol=1e-6), f"{path.stem}: wrong build or frame mismatch")
            summary = status["summary"]
            require(pose["_precomputed_live_nans"] == 0 and summary["nan_count"] == 0
                    and summary["max_bone_stretch_mm"] < 0.01,
                    f"{path.stem}: non-finite data or excessive bone stretch")
            paused = np.zeros(len(raw), dtype=bool)
            for start, end in ctx.windows:
                paused[start:end] = True
            require(status["calibrated_mounting_initial"] == ctx.initial
                    and status["auto_mount_windows"] == [list(w) for w in ctx.windows]
                    and np.array_equal(pose["ah_state_code"] == 5, paused),
                    f"{path.stem}: calibration lifecycle mismatch")
            event_summary = check_events(path, raw, pose, status)
            stance = check_stance(path, raw, pose) if path.stem in STANCES else ""
            return (f"{path.stem}: initial calibrated={ctx.initial}, paused={paused.sum()} frames, "
                    f"{event_summary} {stance}").strip()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for report in pool.map(run, paths):
                print(report)
    print("PASS")


if __name__ == "__main__":
    main()
