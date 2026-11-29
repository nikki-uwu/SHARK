"""Build commercial-safe `data/extra_mocap_25hz_kin.npz` strictly from CMU MoCap BVH files.

Converts 120 Hz CMU Graphics Lab BVH animations (una-dinosauria / Bruce Hahne 2010
cmuconvert-mb2, dropping synthetic frame-0 T-pose) into the exact 25 Hz (8 Hz zero-phase
Butterworth LP, dt = 0.04 s) packed kinematic schema consumed by
`tools/train_auto_heading_cmu_only.py` (`CommercialSafeCorpus5Hz` & `load_5hz_view`).

Commercial-safe & zero-leakage policy:
  - Processes ONLY CMU MoCap BVH clips (`clip_sources == "cmu_mocap"`).
  - ZERO LAFAN1 (`CC BY-NC-ND 4.0`), ZERO Bandai Namco (`CC BY-NC 4.0`).
  - Subject-disjoint train/val split (last 8 sorted subjects held out as `val`).

Usage:
  python tools/build_cmu_mocap_npz.py --self-test
  python tools/build_cmu_mocap_npz.py --cmu-dir data/cmu_mocap --out data/extra_mocap_25hz_kin.npz
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from sim_physical_imu import (
    NATIVE_ROLES,
    ROLES,
    SENSOR_OFFSETS_BODY,
    _make_synthetic_cmu_bvh_text,
    compute_joint_kinematics_25hz,
    extract_cmu_segments,
    mesh_accel_transport,
    parse_bvh_raw,
    parse_bvh_text,
)

DEFAULT_CMU_DIR = PROJ_ROOT / "data" / "cmu_mocap"
DEFAULT_OUT_PATH = PROJ_ROOT / "data" / "extra_mocap_25hz_kin.npz"

TARGET_FS = 25.0
LP_CUTOFF_HZ = 8.0
MIN_CLIP_FRAMES_RAW = 30
MIN_CLIP_FRAMES_25HZ = 15
DEFAULT_VAL_SUBJECTS = 8
CMU_LICENSE_STR = (
    "CMU MoCap BVH (una-dinosauria / Bruce Hahne 2010 cmuconvert-mb2): "
    "Free for research and commercial use (mocap.cs.cmu.edu)"
)

EXPECTED_NPZ_KEYS = (
    "q",
    "v",
    "v_acc",
    "a_joint_body",
    "w_body",
    "alpha_body",
    "acc_valid",
    "t",
    "bone_len",
    "nominal_r",
    "clip_starts",
    "clip_ends",
    "clip_names",
    "clip_subjects",
    "clip_splits",
    "clip_sources",
    "roles",
    "native_roles",
    "fs_hz",
    "lp_cutoff_hz",
    "licenses",
)

BANNED_NAME_TOKENS = (
    "bandai",
    "lafan",
    "dataset-",
    "reset-walk",
    "readonly",
    "subject",
)


def get_process_rss_gb() -> float:
    """Best-effort current process RSS in GB (Windows API)."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.windll.kernel32
        ps = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        ps.GetProcessMemoryInfo.restype = ctypes.c_int
        h = k32.GetCurrentProcess()
        if ps.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return float(pmc.WorkingSetSize) / 1e9
    except Exception:
        pass
    return float("nan")


def _infer_cmu_subject_dir(path: Path) -> str | None:
    """Return canonical numeric subject ID string (e.g. '001' or '01') from BVH path."""
    parent_name = path.parent.name
    if parent_name.isdigit():
        return parent_name
    stem_head = path.stem.split("_")[0]
    if stem_head.isdigit():
        return stem_head.zfill(3)
    return None


def _process_parsed_cmu_clip(
    joints: list[dict[str, Any]],
    arr: np.ndarray,
    ft: float,
    sub_dir: str,
    filename: str,
    split: str,
    target_fs: float = TARGET_FS,
    lp_cutoff_hz: float = LP_CUTOFF_HZ,
    min_frames_raw: int = MIN_CLIP_FRAMES_RAW,
    min_frames_25hz: int = MIN_CLIP_FRAMES_25HZ,
) -> dict[str, Any]:
    """Convert one parsed CMU BVH clip into packed 25 Hz kinematics dict."""
    if len(arr) < min_frames_raw:
        return {"ok": False, "name": filename, "reason": "too_short"}

    seg = extract_cmu_segments(joints, arr, ft, drop_frame0=True)
    seg_p, seg_R = seg["seg_p"], seg["seg_R"]
    nat_p, nat_R = seg["nat_p"], seg["nat_R"]
    bone_len = seg["bone_len"]
    dt = seg["dt"]

    if not (np.all(np.isfinite(seg_p)) and np.all(np.isfinite(seg_R))):
        return {"ok": False, "name": filename, "reason": "nan_inf"}

    if not (0.20 < float(bone_len[3]) < 0.70 and 0.20 < float(bone_len[4]) < 0.70):
        return {"ok": False, "name": filename, "reason": f"bad_scale_{float(bone_len[3]):.2f}"}

    kin = compute_joint_kinematics_25hz(
        seg_p, seg_R, nat_p, nat_R,
        dt_in=dt,
        target_fs=target_fs,
        lp_cutoff_hz=lp_cutoff_hz,
    )
    if len(kin["q"]) < min_frames_25hz:
        return {"ok": False, "name": filename, "reason": "too_short_25hz"}

    rms_hip = float(np.sqrt(np.mean(np.sum(kin["a_joint_body"][:, 0] ** 2, axis=-1))))
    if not np.isfinite(rms_hip) or rms_hip > 150.0:
        return {"ok": False, "name": filename, "reason": f"corrupt_acc_{rms_hip:.1f}"}

    return {
        "ok": True,
        "name": f"{sub_dir}/{filename}",
        "subject": f"cmu_{sub_dir}",
        "split": split,
        "source": "cmu_mocap",
        "bone_len": bone_len,
        "q": kin["q"],
        "v": kin["v"],
        "v_acc": kin["v_acc"],
        "a_joint_body": kin["a_joint_body"],
        "w_body": kin["w_body"],
        "alpha_body": kin["alpha_body"],
        "acc_valid": kin["acc_valid"],
        "t": kin["t"],
    }


def _process_cmu_file_worker(task: tuple[str, str, str, float, float, int, int]) -> dict[str, Any]:
    """ProcessPoolExecutor worker for one CMU BVH file."""
    path_str, sub_dir, split, target_fs, lp_hz, min_raw, min_25 = task
    path = Path(path_str)
    try:
        joints, arr, ft = parse_bvh_raw(path)
        return _process_parsed_cmu_clip(
            joints, arr, ft,
            sub_dir=sub_dir,
            filename=path.name,
            split=split,
            target_fs=target_fs,
            lp_cutoff_hz=lp_hz,
            min_frames_raw=min_raw,
            min_frames_25hz=min_25,
        )
    except Exception as exc:
        return {"ok": False, "name": path.name, "reason": str(exc)}


def _pack_results_memory_lean(
    results: list[dict[str, Any]],
    target_fs: float = TARGET_FS,
    lp_cutoff_hz: float = LP_CUTOFF_HZ,
    licenses_str: str = CMU_LICENSE_STR,
) -> dict[str, np.ndarray]:
    """Pre-allocate packed archive arrays and stream clip data without duplicating buffers."""
    kept = [r for r in results if r.get("ok")]
    if not kept:
        raise RuntimeError("No valid CMU MoCap clips survived quality filtering.")

    total_frames = sum(len(r["q"]) for r in kept)
    n_clips = len(kept)

    q_arr = np.empty((total_frames, 9, 4), dtype=np.float32)
    v_arr = np.empty((total_frames, 3, 7), dtype=np.float32)
    va_arr = np.empty((total_frames, 3, 3), dtype=np.float32)
    aj_arr = np.empty((total_frames, 9, 3), dtype=np.float32)
    wb_arr = np.empty((total_frames, 9, 3), dtype=np.float32)
    al_arr = np.empty((total_frames, 9, 3), dtype=np.float32)
    ok_arr = np.empty((total_frames,), dtype=bool)
    t_arr = np.empty((total_frames,), dtype=np.float64)

    bone_lens = np.empty((n_clips, 9), dtype=np.float32)
    starts = np.empty((n_clips,), dtype=np.int64)
    ends = np.empty((n_clips,), dtype=np.int64)
    names: list[str] = []
    subjects: list[str] = []
    splits: list[str] = []
    sources: list[str] = []

    cur = 0
    for idx, r in enumerate(kept):
        n = len(r["q"])
        sl = slice(cur, cur + n)
        q_arr[sl] = r.pop("q")
        v_arr[sl] = r.pop("v")
        va_arr[sl] = r.pop("v_acc")
        aj_arr[sl] = r.pop("a_joint_body")
        wb_arr[sl] = r.pop("w_body")
        al_arr[sl] = r.pop("alpha_body")
        ok_arr[sl] = r.pop("acc_valid")
        t_arr[sl] = r.pop("t")
        bone_lens[idx] = r.pop("bone_len")
        starts[idx] = cur
        ends[idx] = cur + n
        names.append(r["name"])
        subjects.append(r["subject"])
        splits.append(r["split"])
        sources.append(r["source"])
        cur += n

    kept.clear()
    gc.collect()

    pack: dict[str, np.ndarray] = {
        "q": q_arr,
        "v": v_arr,
        "v_acc": va_arr,
        "a_joint_body": aj_arr,
        "w_body": wb_arr,
        "alpha_body": al_arr,
        "acc_valid": ok_arr,
        "t": t_arr,
        "bone_len": bone_lens,
        "nominal_r": SENSOR_OFFSETS_BODY.astype(np.float64),
        "clip_starts": starts,
        "clip_ends": ends,
        "clip_names": np.array(names),
        "clip_subjects": np.array(subjects),
        "clip_splits": np.array(splits),
        "clip_sources": np.array(sources),
        "roles": np.array(ROLES),
        "native_roles": np.array(NATIVE_ROLES),
        "fs_hz": np.float64(target_fs),
        "lp_cutoff_hz": np.float64(lp_cutoff_hz),
        "licenses": np.array(licenses_str),
    }

    for k in ("q", "v", "v_acc", "a_joint_body", "w_body", "alpha_body", "bone_len"):
        if not np.all(np.isfinite(pack[k])):
            raise ValueError(f"Non-finite values detected in packed field {k}")
    return pack


def verify_cmu_npz_data(z: Any, label: str = "extra_mocap_25hz_kin") -> dict[str, Any]:
    """Verify exact schema + `tools/train_auto_heading_cmu_only.py` loader invariants + physics."""
    files = set(z.files if hasattr(z, "files") else z.keys())
    missing = [k for k in EXPECTED_NPZ_KEYS if k not in files]
    if missing:
        raise AssertionError(f"Missing keys in {label}: {missing}")

    all_splits = z["clip_splits"]
    all_sources = z["clip_sources"]
    all_names = z["clip_names"]
    all_subjects = z["clip_subjects"]
    all_starts = z["clip_starts"]
    all_ends = z["clip_ends"]

    assert list(z["roles"]) == ROLES, f"Unexpected roles: {list(z['roles'])}"
    assert list(z["native_roles"]) == NATIVE_ROLES, f"Unexpected native_roles: {list(z['native_roles'])}"
    assert abs(float(z["fs_hz"]) - 25.0) < 1e-6, f"Expected fs_hz=25.0, got {z['fs_hz']}"
    assert len(all_starts) == len(all_ends) == len(all_names) == len(all_splits) == len(all_sources)

    summary: dict[str, Any] = {}
    for split_name in ("train", "val"):
        keep = np.where((all_splits == split_name) & (all_sources == "cmu_mocap"))[0]
        assert len(keep) > 0, f"No CMU clips found for split={split_name}"
        for cid in keep:
            nm = str(all_names[cid])
            sb = str(all_subjects[cid])
            assert str(all_sources[cid]) == "cmu_mocap"
            assert sb.startswith("cmu_"), f"Non-CMU subject tag: {sb}"
            assert "/" in nm and nm.split("/")[0].isdigit(), f"Suspicious CMU clip name: {nm}"
            nm_l = nm.lower()
            for tok in BANNED_NAME_TOKENS:
                assert tok not in nm_l, f"Banned token {tok!r} in clip name {nm!r}"
        nf_25 = int(sum(int(all_ends[c] - all_starts[c]) for c in keep))
        nf_5 = int(sum(len(range(int(all_starts[c]), int(all_ends[c]), 5)) for c in keep))
        summary[split_name] = {
            "clips": int(len(keep)),
            "frames_25hz": nf_25,
            "frames_5hz": nf_5,
            "hours_25hz": round(nf_25 / 25.0 / 3600.0, 3),
        }

    # Subsample at 5 Hz across archive for fast axis & rigid-body transport audit
    q_all = z["q"]
    v_all = z["v"]
    aj_all = z["a_joint_body"]
    wb_all = z["w_body"]
    al_all = z["alpha_body"]
    ok_all = z["acc_valid"]
    sl_idx = np.arange(0, len(q_all), 5)

    m = R.from_quat(q_all[sl_idx].reshape(-1, 4)).as_matrix().reshape(-1, 9, 3, 3)
    xyz = v_all[sl_idx][:, :, :3]
    valid = ok_all[sl_idx]
    _, a_sw = mesh_accel_transport(m[valid], aj_all[sl_idx][valid], wb_all[sl_idx][valid], al_all[sl_idx][valid], SENSOR_OFFSETS_BODY)
    mean_ay = float(np.mean(a_sw[:, :, 1])) if len(a_sw) > 0 else 0.0
    assert np.isfinite(mean_ay), "Non-finite mean(a_world_y)"

    up = m[:, 0, 1, 1] > 0.85
    if up.sum() > 0:
        hmd_y = float(xyz[up, 0, 1].mean())
        summary["upright_frac"] = round(float(up.mean()), 3)
        summary["hmd_y_mean_m"] = round(hmd_y, 3)
    summary["mean_a_world_y_mps2"] = round(mean_ay, 5)
    summary["total_clips"] = int(len(all_starts))
    summary["total_frames_25hz"] = int(len(q_all))
    return summary


def verify_cmu_npz(npz_path: str | Path) -> dict[str, Any]:
    """Open an .npz archive read-only and verify full schema & loader compliance."""
    with np.load(npz_path, allow_pickle=False) as z:
        return verify_cmu_npz_data(z, label=Path(npz_path).name)


def build_cmu_mocap_npz(
    cmu_dir: Path = DEFAULT_CMU_DIR,
    out_path: Path = DEFAULT_OUT_PATH,
    val_subjects: int = DEFAULT_VAL_SUBJECTS,
    max_workers: int | None = None,
    max_clips: int = 0,
    compressed: bool = True,
) -> dict[str, Any]:
    """Convert CMU MoCap BVH clips under `cmu_dir` into `out_path` (`extra_mocap_25hz_kin.npz`)."""
    t0 = time.time()
    bvhs = sorted(Path(cmu_dir).rglob("*.bvh"))
    if max_clips > 0:
        bvhs = bvhs[:max_clips]
    if not bvhs:
        raise FileNotFoundError(
            f"No .bvh files found under {cmu_dir}. "
            "Download uma-dinosauria/cmu-mocap BVH files into data/cmu_mocap/ first."
        )

    parsed_paths: list[tuple[Path, str]] = []
    for p in bvhs:
        sub_dir = _infer_cmu_subject_dir(p)
        if sub_dir is not None:
            parsed_paths.append((p, sub_dir))

    if not parsed_paths:
        raise RuntimeError(f"Found {len(bvhs)} .bvh files under {cmu_dir}, but none had numeric CMU subject IDs.")

    subs_sorted = sorted({s for _, s in parsed_paths}, key=lambda s: (int(s), s))
    if len(subs_sorted) > val_subjects:
        val_subs = set(subs_sorted[-val_subjects:])
        tasks = [
            (str(p), sub_dir, "val" if sub_dir in val_subs else "train", TARGET_FS, LP_CUTOFF_HZ, MIN_CLIP_FRAMES_RAW, MIN_CLIP_FRAMES_25HZ)
            for p, sub_dir in parsed_paths
        ]
    elif len(subs_sorted) >= 2:
        n_val = max(1, min(val_subjects, len(subs_sorted) // 4 or 1))
        val_subs = set(subs_sorted[-n_val:])
        tasks = [
            (str(p), sub_dir, "val" if sub_dir in val_subs else "train", TARGET_FS, LP_CUTOFF_HZ, MIN_CLIP_FRAMES_RAW, MIN_CLIP_FRAMES_25HZ)
            for p, sub_dir in parsed_paths
        ]
    else:
        if len(parsed_paths) < 2:
            raise RuntimeError("Need at least 2 CMU clips to create non-empty train and val splits.")
        tasks = [
            (str(p), sub_dir, "val" if i == len(parsed_paths) - 1 else "train", TARGET_FS, LP_CUTOFF_HZ, MIN_CLIP_FRAMES_RAW, MIN_CLIP_FRAMES_25HZ)
            for i, (p, sub_dir) in enumerate(parsed_paths)
        ]

    if max_workers is None:
        max_workers = min(8, max(2, (os.cpu_count() or 4) - 2))
    print(f"Processing {len(tasks)} CMU MoCap BVH clips across {len(subs_sorted)} subjects (workers={max_workers})...")

    if len(tasks) <= 8 or max_workers <= 1:
        results = [_process_cmu_file_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(_process_cmu_file_worker, tasks, chunksize=16))

    ok_count = sum(1 for r in results if r.get("ok"))
    skip_counts: dict[str, int] = {}
    for r in results:
        if not r.get("ok"):
            k = str(r.get("reason", "unknown")).split("_")[0]
            skip_counts[k] = skip_counts.get(k, 0) + 1
    print(f"Parsed {ok_count}/{len(tasks)} clips OK (skipped {len(tasks)-ok_count}: {skip_counts}) | RSS={get_process_rss_gb():.2f} GB")

    pack = _pack_results_memory_lean(results)
    del results
    gc.collect()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saver = np.savez_compressed if compressed else np.savez
    saver(out_path, **pack)
    del pack
    gc.collect()

    summary = verify_cmu_npz(out_path)
    sz_mb = out_path.stat().st_size / 1e6
    print(
        f"Saved & verified {out_path} ({sz_mb:.2f} MB) | "
        f"train={summary['train']['clips']}c/{summary['train']['frames_5hz']}f@5Hz ({summary['train']['hours_25hz']}h), "
        f"val={summary['val']['clips']}c/{summary['val']['frames_5hz']}f@5Hz | "
        f"mean_ay={summary['mean_a_world_y_mps2']:+.5f} m/s^2 | RSS={get_process_rss_gb():.2f} GB | {time.time()-t0:.1f}s"
    )
    return summary


def run_self_test() -> None:
    """In-memory synthetic multi-subject CMU pipeline + schema + loader verification."""
    print("[SELF-TEST] Synthesizing 10 CMU subjects (20 clips @ 120 Hz with frame-0 T-pose)...")
    subs = [f"{i:03d}" for i in range(1, 11)]
    val_subs = set(subs[-2:])
    results: list[dict[str, Any]] = []
    for s_idx, sub_dir in enumerate(subs):
        split = "val" if sub_dir in val_subs else "train"
        for c_idx in range(1, 3):
            bvh_txt = _make_synthetic_cmu_bvh_text(n_frames_motion=180 + 24 * c_idx, fs_hz=120.0)
            joints, arr, ft = parse_bvh_text(bvh_txt)
            fname = f"{int(sub_dir):02d}_{c_idx:02d}.bvh"
            res = _process_parsed_cmu_clip(
                joints, arr, ft,
                sub_dir=sub_dir,
                filename=fname,
                split=split,
            )
            results.append(res)

    pack = _pack_results_memory_lean(results)
    buf = io.BytesIO()
    np.savez(buf, **pack)
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as z:
        summary = verify_cmu_npz_data(z, label="in_memory_self_test")

    assert summary["train"]["clips"] == 16
    assert summary["val"]["clips"] == 4
    print(
        f"[SELF-TEST] PASS: train={summary['train']['clips']} clips "
        f"({summary['train']['frames_25hz']}f@25Hz / {summary['train']['frames_5hz']}f@5Hz), "
        f"val={summary['val']['clips']} clips | RSS={get_process_rss_gb():.3f} GB"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build data/extra_mocap_25hz_kin.npz from CMU MoCap BVHs.")
    ap.add_argument("--self-test", action="store_true", help="Run zero-disk-temp in-memory self-test.")
    ap.add_argument("--verify-only", type=Path, default=None, help="Verify an existing extra_mocap_25hz_kin.npz.")
    ap.add_argument("--cmu-dir", type=Path, default=DEFAULT_CMU_DIR, help="Directory with CMU .bvh files.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output .npz path.")
    ap.add_argument("--val-subjects", type=int, default=DEFAULT_VAL_SUBJECTS, help="Last K subjects held out for val.")
    ap.add_argument("--max-workers", type=int, default=None, help="Worker processes (default: <= 8).")
    ap.add_argument("--max-clips", type=int, default=0, help="Optional cap on number of clips (0 = all).")
    ap.add_argument("--uncompressed", action="store_true", help="Use np.savez instead of np.savez_compressed.")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.verify_only is not None:
        s = verify_cmu_npz(args.verify_only)
        print(f"Verified {args.verify_only}: {s}")
    else:
        build_cmu_mocap_npz(
            cmu_dir=args.cmu_dir,
            out_path=args.out,
            val_subjects=args.val_subjects,
            max_workers=args.max_workers,
            max_clips=args.max_clips,
            compressed=not args.uncompressed,
        )
