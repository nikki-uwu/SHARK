"""Shared SHARK viewer inputs. Never import another calibration tree."""
from pathlib import Path
import hashlib
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
PROJECT = next(
    (p for p in HERE.parents if (p / "sessions_highrate").is_dir()),
    HERE.parents[1],
)
VIEWER_CACHE_DIR = FINAL.parent / "viewer_cache"
SESSIONS = PROJECT / "sessions_highrate"
DEFAULT_IDS = ("042358", "042708", "223204", "225949")
AM_IDS = {"042708", "225949"}
USER_IDS = {"060210": "user1", "235908": "user2"}
# Dedicated Proportions windows in etalon/user_proportions_segments.json.
# The remaining footage includes resets, other exercises and seated poses.
USER_WINDOWS = {"060210": (27.0, 79.0), "235908": (15.9, 87.8)}
USER_FILES = {
    "060210": "user1_2026-12-02_060210-01.slimebin",
    "235908": "user2_2026-12-01_235908_prop_good_sit_lie-01.slimebin",
}

# Each BLAS operation here is tiny. Parallelism is across independent recordings.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(FINAL))


def recordings():
    files = sorted(SESSIONS.glob("autocalib_setup_*.slimebin"), reverse=True)
    for key in sorted(AM_IDS):
        files.extend(SESSIONS.glob(f"autocalib_mounting_*_{key}.slimebin"))
    result = {key: PROJECT / "sessions_users" / user / USER_FILES[key]
              for key, user in USER_IDS.items()}
    for path in files:
        key = path.stem.rsplit("_", 1)[-1]
        if len(key) != 6 or not key.isdecimal():
            continue
        if key in result:
            raise ValueError(f"Ambiguous recording ID: {key}")
        result[key] = path
    return result


RECORDINGS = recordings()


def solver_id():
    manifest = FINAL / "final.sha"
    if manifest.is_file():
        return hashlib.sha256(manifest.read_bytes()).hexdigest()
    digest = hashlib.sha256()
    for path in sorted(FINAL.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_on_recording(key, run):
    """Keep the original sample clocks and give every tab the same Setup rows."""
    path = RECORDINGS[key]
    if key not in USER_WINDOWS:
        return run(str(path))

    import numpy as np
    from r1_loader import HEADER_BYTES, MAGIC, REC_DTYPE, load_slimebin_raw

    # Both six-tracker captures are SLIMEHR1. Keep their binary rows intact so
    # R1 rebases recorder time and packet ages exactly as on a standalone clip.
    with path.open("rb") as stream:
        header = stream.read(HEADER_BYTES)
    if not header.startswith(MAGIC):
        raise ValueError(f"{path.name} is not a SLIMEHR1 capture")
    rows = np.memmap(path, dtype=REC_DTYPE, mode="r", offset=HEADER_BYTES)
    ns = rows["nano_time"]
    start, stop = ns.searchsorted(ns[0] + np.rint(np.array(USER_WINDOWS[key]) * 1e9).astype(np.int64))
    if stop <= start:
        raise ValueError(f"{path.name} has no samples in its Proportions window")
    with tempfile.TemporaryDirectory(prefix="shark-setup-") as folder:
        clip = Path(folder) / path.name
        with clip.open("wb") as stream:
            stream.write(header)
            stream.write(rows[start:stop].tobytes())
        shutil.copyfile(path.with_suffix(".meta.json"), clip.with_suffix(".meta.json"))
        result = run(str(clip))
        # R4 exports acceleration magnitudes only. Retain the same native XYZ
        # packet window for export_signals after the temporary input closes.
        result["_viewer_native"] = load_slimebin_raw(clip)
        result["meta"]["path"] = str(path)
        result["meta"]["source_start_s"] = float(ns[start] - ns[0]) * 1e-9
        return result


def solve(key, *, capture=False):
    """Run exactly one fit. Canonical display dimensions never constrain Setup."""
    import pipeline_r1_r12 as pipeline
    path = RECORDINGS[key]
    am = key in AM_IDS
    bones = pipeline.load_meta_bones_m(path) if am else None
    if am and not bones:
        raise ValueError(f"{key} has no Auto-Mount bone offsets")
    for source in FINAL.glob("*.py"):
        module = sys.modules.get(source.stem)
        if module is not None and Path(module.__file__).resolve() != source.resolve():
            raise ImportError(f"Wrong SHARK module: {module.__file__}")
    def run(source):
        return pipeline.run_pipeline_r1_r12(
            source, calibrated_bones_m=bones, scale_source="meta" if am else "none",
            run_autoid=True,
        )

    if not capture:
        return run_on_recording(key, run)
    from export_evidence_offsets import capture_evidence
    with capture_evidence() as trace:
        pipe = run_on_recording(key, run)
    pipe["_viewer_evidence"] = trace
    return pipe
