"""Cross-machine `.ref.npz` cache lookup and strict content-fingerprint validation.

Resolves Windows <-> Linux (DGX Spark) `mtime_ns` rounding mismatches
(typically +/-100..200 ns from NTFS vs ext4 / float64 utime sync) without
weakening invalidation when `.slimebin`, `.meta.json`, or `_resets.jsonl`
content actually changes.

Pure ASCII. Python stdlib + numpy only.
"""
from __future__ import annotations

import hashlib
import json
import struct
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.lib import format as npfmt

from read_highrate_rec import HEADER_BYTES, parse_slimebin_header

SLIMEHR1_MAGIC = b"SLIMEHR1"
SLIMEHR1_HEADER_BYTES = 32
SLIMEHR1_RECORD_BYTES = 776
HEAD_TAIL_HASH_BYTES = 65536
# Covers NTFS 100 ns, float64 utime ~256 ns, tar 1 s, and FAT 2 s rounding on
# legacy `.ref.npz` files written before `input_content_sig` was stored.
LEGACY_MTIME_TOLERANCE_NS = 2_000_000_000


def _sha256_file_full(path: Path) -> tuple[int, str]:
    if not path.is_file():
        return -1, ""
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def _sha256_head_tail(path: Path, chunk_bytes: int = HEAD_TAIL_HASH_BYTES) -> tuple[int, str]:
    st = path.stat()
    size = int(st.st_size)
    h = hashlib.sha256()
    with path.open("rb") as f:
        if size <= 2 * chunk_bytes:
            h.update(f.read())
        else:
            h.update(f.read(chunk_bytes))
            h.update(b"\0TAIL\0")
            f.seek(size - chunk_bytes)
            h.update(f.read(chunk_bytes))
    return size, h.hexdigest()


def compute_input_signature(bin_path: Path) -> dict[str, Any]:
    """Exact match to `offline_pose_reconstructor._input_signature`."""
    st = bin_path.stat()
    meta_path = bin_path.with_suffix(".meta.json")
    rst_path = bin_path.with_name(bin_path.stem + "_resets.jsonl")
    return {
        "bin_size": int(st.st_size),
        "bin_mtime_ns": int(st.st_mtime_ns),
        "meta_mtime_ns": int(meta_path.stat().st_mtime_ns) if meta_path.is_file() else -1,
        "resets_mtime_ns": int(rst_path.stat().st_mtime_ns) if rst_path.is_file() else -1,
    }


def compute_input_content_sig(bin_path: Path) -> dict[str, Any]:
    """Fast cross-machine content fingerprint for `.slimebin` + companions (< 1 ms)."""
    bin_size, bin_ht = _sha256_head_tail(bin_path)
    meta_path = bin_path.with_suffix(".meta.json")
    rst_path = bin_path.with_name(bin_path.stem + "_resets.jsonl")
    meta_size, meta_sha = _sha256_file_full(meta_path)
    resets_size, resets_sha = _sha256_file_full(rst_path)
    return {
        "bin_size": int(bin_size),
        "bin_head_tail_sha256": bin_ht,
        "meta_size": int(meta_size),
        "meta_sha256": meta_sha,
        "resets_size": int(resets_size),
        "resets_sha256": resets_sha,
    }


def slimebin_boundary_fingerprint(bin_path: Path) -> dict[str, Any] | None:
    """Read header + first/last frame `(n_frames, dur_s, rc, flags)` in 2 seeks."""
    try:
        size = int(bin_path.stat().st_size)
        if size < HEADER_BYTES:
            return None
        with bin_path.open("rb") as f:
            hdr = f.read(HEADER_BYTES)
            if len(hdr) != HEADER_BYTES:
                return None
            try:
                hdr_info = parse_slimebin_header(hdr)
            except ValueError:
                return None
            rec_bytes = int(hdr_info["record_bytes"])
            if size < HEADER_BYTES + rec_bytes:
                return None
            if (size - HEADER_BYTES) % rec_bytes != 0:
                return None
            n_frames = (size - HEADER_BYTES) // rec_bytes
            rec0 = f.read(24)
            if len(rec0) != 24:
                return None
            nano0, _wall0, flags0, rc0 = struct.unpack("<qqIi", rec0)
            if n_frames == 1:
                nano1, flags1, rc1 = nano0, flags0, rc0
            else:
                f.seek(HEADER_BYTES + (n_frames - 1) * rec_bytes)
                rec1 = f.read(24)
                if len(rec1) != 24:
                    return None
                nano1, _wall1, flags1, rc1 = struct.unpack("<qqIi", rec1)
        return {
            "n_frames": int(n_frames),
            "dur_s": float((nano1 - nano0) * 1e-9),
            "rc_first": int(rc0),
            "rc_last": int(rc1),
            "flags_first": int(flags0),
            "flags_last": int(flags1),
        }
    except OSError:
        return None


def _read_npy_header(f: Any) -> tuple[tuple[int, ...], bool, np.dtype[Any]]:
    version = npfmt.read_magic(f)
    if version == (1, 0):
        return npfmt.read_array_header_1_0(f)
    if version == (2, 0):
        return npfmt.read_array_header_2_0(f)
    return npfmt.read_array_header_3_0(f)


def read_ref_header_fast(ref_path: Path) -> tuple[str | None, dict[str, Any] | None]:
    """Read only `__ref_algo_hash__` and `__meta_json__` from a `.ref.npz` archive."""
    if not ref_path.is_file():
        return None, None
    try:
        with zipfile.ZipFile(ref_path, "r") as zf:
            names = set(zf.namelist())
            h_name = "__ref_algo_hash__.npy" if "__ref_algo_hash__.npy" in names else "__ref_algo_hash__"
            m_name = "__meta_json__.npy" if "__meta_json__.npy" in names else "__meta_json__"
            if h_name not in names or m_name not in names:
                return None, None
            with zf.open(h_name, "r") as hf:
                stored_hash = str(npfmt.read_array(hf, allow_pickle=False).item())
            with zf.open(m_name, "r") as mf:
                meta_blob = json.loads(str(npfmt.read_array(mf, allow_pickle=False).item()))
        if not isinstance(meta_blob, dict):
            return None, None
        return stored_hash, meta_blob
    except Exception:
        return None, None


def _read_zip_stored_first_last_int(
    ref_path: Path,
    zf: zipfile.ZipFile,
    key: str,
    n_frames: int,
) -> tuple[int, int] | None:
    name = f"{key}.npy"
    try:
        zi = zf.getinfo(name)
    except KeyError:
        return None
    if zi.compress_type != zipfile.ZIP_STORED:
        try:
            with zf.open(zi, "r") as mf:
                arr = npfmt.read_array(mf, allow_pickle=False)
            if arr.ndim != 1 or int(arr.shape[0]) != n_frames:
                return None
            return int(arr[0]), int(arr[-1])
        except Exception:
            return None
    try:
        with ref_path.open("rb") as raw_f:
            raw_f.seek(zi.header_offset)
            hdr = raw_f.read(30)
            if len(hdr) != 30:
                return None
            fn_len, ex_len = struct.unpack("<HH", hdr[26:30])
            raw_f.seek(zi.header_offset + 30 + fn_len + ex_len)
            shape, _fortran, dtype = _read_npy_header(raw_f)
            if len(shape) != 1 or int(shape[0]) != n_frames:
                return None
            arr_off = raw_f.tell()
            itemsize = int(dtype.itemsize)
            raw_f.seek(arr_off)
            b0 = raw_f.read(itemsize)
            raw_f.seek(arr_off + (n_frames - 1) * itemsize)
            b1 = raw_f.read(itemsize)
            if len(b0) != itemsize or len(b1) != itemsize:
                return None
            v0 = int(np.frombuffer(b0, dtype=dtype, count=1)[0])
            v1 = int(np.frombuffer(b1, dtype=dtype, count=1)[0])
            return v0, v1
    except Exception:
        return None


def _ref_match_rank(
    ref_path: Path,
    meta_blob: dict[str, Any],
    bin_path: Path,
    *,
    expected_sig: dict[str, Any] | None = None,
    content_sig: dict[str, Any] | None = None,
    boundary_fp: dict[str, Any] | None = None,
    max_legacy_mtime_diff_ns: int = LEGACY_MTIME_TOLERANCE_NS,
) -> tuple[int, int] | None:
    """Return `(tier_rank, max_mtime_diff_ns)` if `ref_path` matches `bin_path`, else `None`.

    Tiers:
      - `0`: exact `input_sig` match (including all `mtime_ns` fields).
      - `1`: exact `input_content_sig` match (SHA-256 head+tail `.slimebin` + full `.meta.json` & `_resets.jsonl`).
      - `2`: legacy `.ref.npz` (no `input_content_sig`) verified by exact `bin_size`, companion existence
             parity, `mtime_ns` rounding tolerance (`<= max_legacy_mtime_diff_ns`), and exact `SLIMEHR1`
             first/last-frame `(n_frames, dur_s, rc, flags)` parity.
    """
    if expected_sig is None:
        expected_sig = compute_input_signature(bin_path)
    stored_sig = meta_blob.get("input_sig")

    if isinstance(stored_sig, dict) and stored_sig == expected_sig:
        return (0, 0)

    stored_content = meta_blob.get("input_content_sig")
    if isinstance(stored_content, dict):
        if content_sig is None:
            content_sig = compute_input_content_sig(bin_path)
        if stored_content == content_sig:
            return (1, 0)
        return None

    # Tier 2: legacy cache written without `input_content_sig`.
    if not isinstance(stored_sig, dict):
        return None
    try:
        if int(stored_sig.get("bin_size", -1)) != int(expected_sig["bin_size"]):
            return None
        max_diff = 0
        for key in ("bin_mtime_ns", "meta_mtime_ns", "resets_mtime_ns"):
            cur_v = int(expected_sig[key])
            st_v = int(stored_sig.get(key, -2))
            if (cur_v == -1) != (st_v == -1):
                return None
            if cur_v != -1:
                diff = abs(cur_v - st_v)
                if diff > max_legacy_mtime_diff_ns:
                    return None
                if diff > max_diff:
                    max_diff = diff
    except (TypeError, ValueError):
        return None

    fp = boundary_fp if boundary_fp is not None else slimebin_boundary_fingerprint(bin_path)
    if fp is not None:
        try:
            if int(meta_blob.get("n_frames", -1)) != fp["n_frames"]:
                return None
            if abs(float(meta_blob.get("dur_s", -999.0)) - fp["dur_s"]) > 1e-4:
                return None
        except (TypeError, ValueError):
            return None
        try:
            with zipfile.ZipFile(ref_path, "r") as zf:
                rc_pair = _read_zip_stored_first_last_int(ref_path, zf, "rc", fp["n_frames"])
                fl_pair = _read_zip_stored_first_last_int(ref_path, zf, "flags", fp["n_frames"])
        except Exception:
            return None
        if rc_pair is not None and rc_pair != (fp["rc_first"], fp["rc_last"]):
            return None
        if fl_pair is not None and fl_pair != (fp["flags_first"], fp["flags_last"]):
            return None

    return (2, max_diff)


def ref_meta_matches_input(
    ref_path: Path,
    meta_blob: dict[str, Any],
    bin_path: Path,
    *,
    expected_sig: dict[str, Any] | None = None,
    content_sig: dict[str, Any] | None = None,
    boundary_fp: dict[str, Any] | None = None,
    max_legacy_mtime_diff_ns: int = LEGACY_MTIME_TOLERANCE_NS,
) -> bool:
    """Return True if `meta_blob` at `ref_path` matches `bin_path` strictly."""
    return (
        _ref_match_rank(
            ref_path,
            meta_blob,
            bin_path,
            expected_sig=expected_sig,
            content_sig=content_sig,
            boundary_fp=boundary_fp,
            max_legacy_mtime_diff_ns=max_legacy_mtime_diff_ns,
        )
        is not None
    )


def _normalize_events_simple(events: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not events:
        return []
    return list(events)


def _infer_user_cache_subdirs(bin_path: Path, root: Path) -> list[Path]:
    """Return `root/user1` or `root/user2` when `bin_path` belongs to that user corpus."""
    out: list[Path] = []
    parts_low = [p.lower() for p in bin_path.parts]
    name_low = bin_path.name.lower()
    root_low = root.name.lower()
    for user_tag in ("user1", "user2"):
        in_user_dir = ("sessions_users" in parts_low and user_tag in parts_low) or (
            bin_path.parent.name.lower() == user_tag
        )
        has_prefix = name_low.startswith(f"{user_tag}_")
        if in_user_dir or has_prefix:
            if root_low != user_tag:
                cand_dir = root / user_tag
                if cand_dir.is_dir():
                    out.append(cand_dir)
    return out


def _collect_search_roots(
    bin_path: Path,
    root: Path,
    extra_cache_dirs: Sequence[Path] | None = None,
) -> list[Path]:
    roots: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        if rp not in seen:
            seen.add(rp)
            roots.append(p)

    _add(root)
    for sub in _infer_user_cache_subdirs(bin_path, root):
        _add(sub)
    if extra_cache_dirs is not None:
        for extra in extra_cache_dirs:
            if extra is not None:
                ep = Path(extra)
                _add(ep)
                for sub in _infer_user_cache_subdirs(bin_path, ep):
                    _add(sub)
    return roots


def find_matching_ref_cache_file(
    bin_path: Path,
    cache_dir: Path,
    ref_algo_version: str,
    expected_hash: str,
    *,
    attachment_events: list[dict[str, Any]] | None = None,
    detect_strap_shifts: bool = True,
    use_meta_bo_strict: bool = False,
    exact_cache_file: Path | None = None,
    allow_flat_fallback: bool = True,
    max_legacy_mtime_diff_ns: int = LEGACY_MTIME_TOLERANCE_NS,
    extra_cache_dirs: Sequence[Path] | None = None,
) -> Path | None:
    """Find a verified current-hash `.ref.npz` even when `mtime_ns` differs across machines."""
    bin_p = Path(bin_path).resolve()
    root = Path(cache_dir)
    norm_events = _normalize_events_simple(attachment_events)
    expected_sig = compute_input_signature(bin_p)

    # Fast O(1) path: exact tag path exists and passes strict check.
    if exact_cache_file is not None and exact_cache_file.is_file():
        st_hash, meta_blob = read_ref_header_fast(exact_cache_file)
        if (
            st_hash == expected_hash
            and meta_blob is not None
            and (meta_blob.get("attachment_events") or []) == norm_events
            and bool(meta_blob.get("detect_strap_shifts", True)) == bool(detect_strap_shifts)
            and bool(meta_blob.get("use_meta_bo_strict", False)) == bool(use_meta_bo_strict)
            and meta_blob.get("input_sig") == expected_sig
        ):
            return exact_cache_file

    candidates: list[Path] = []
    seen: set[Path] = set()
    if exact_cache_file is not None and exact_cache_file.is_file():
        candidates.append(exact_cache_file)
        seen.add(exact_cache_file.resolve())

    ref_name = bin_p.stem + ".ref.npz"
    for search_root in _collect_search_roots(bin_p, root, extra_cache_dirs=extra_cache_dirs):
        hash_dir = search_root / ref_algo_version / expected_hash
        if hash_dir.is_dir():
            for cand in sorted(hash_dir.glob(f"*/{ref_name}")):
                if cand.is_file():
                    rc = cand.resolve()
                    if rc not in seen:
                        candidates.append(cand)
                        seen.add(rc)

        if allow_flat_fallback:
            flat_cand = search_root / ref_name
            if flat_cand.is_file():
                rc = flat_cand.resolve()
                if rc not in seen:
                    candidates.append(flat_cand)
                    seen.add(rc)

    if not candidates:
        return None

    content_sig: dict[str, Any] | None = None
    boundary_fp: dict[str, Any] | None = None
    fp_computed = False
    best: tuple[tuple[int, int, int, str], Path] | None = None

    for cand in candidates:
        st_hash, meta_blob = read_ref_header_fast(cand)
        if st_hash != expected_hash or meta_blob is None:
            continue
        if (meta_blob.get("attachment_events") or []) != norm_events:
            continue
        if bool(meta_blob.get("detect_strap_shifts", True)) != bool(detect_strap_shifts):
            continue
        if bool(meta_blob.get("use_meta_bo_strict", False)) != bool(use_meta_bo_strict):
            continue
        if isinstance(meta_blob.get("input_content_sig"), dict) and content_sig is None:
            content_sig = compute_input_content_sig(bin_p)
        elif not isinstance(meta_blob.get("input_content_sig"), dict) and not fp_computed:
            boundary_fp = slimebin_boundary_fingerprint(bin_p)
            fp_computed = True
        rank = _ref_match_rank(
            cand,
            meta_blob,
            bin_p,
            expected_sig=expected_sig,
            content_sig=content_sig,
            boundary_fp=boundary_fp,
            max_legacy_mtime_diff_ns=max_legacy_mtime_diff_ns,
        )
        if rank is None:
            continue
        try:
            f_mtime = int(cand.stat().st_mtime_ns)
        except OSError:
            f_mtime = 0
        sort_key = (rank[0], rank[1], -f_mtime, str(cand))
        if best is None or sort_key < best[0]:
            best = (sort_key, cand)

    return best[1] if best is not None else None


def find_guided_ref_cache_files(
    bin_path: Path,
    cache_dir: Path,
    ref_algo_version: str,
    expected_hash: str,
    *,
    detect_strap_shifts: bool = True,
    use_meta_bo_strict: bool = False,
    max_legacy_mtime_diff_ns: int = LEGACY_MTIME_TOLERANCE_NS,
) -> dict[str, Path]:
    """Discover current-hash guided (non-empty `attachment_events`) caches across `mtime_ns` jitter."""
    bin_p = Path(bin_path).resolve()
    hash_dir = Path(cache_dir) / ref_algo_version / expected_hash
    if not hash_dir.is_dir():
        return {}
    expected_sig = compute_input_signature(bin_p)
    content_sig: dict[str, Any] | None = None
    boundary_fp: dict[str, Any] | None = None
    fp_computed = False
    choices: dict[str, Path] = {}
    ref_name = bin_p.stem + ".ref.npz"
    for cand in sorted(hash_dir.glob(f"*/{ref_name}")):
        if not cand.is_file():
            continue
        st_hash, meta_blob = read_ref_header_fast(cand)
        if st_hash != expected_hash or meta_blob is None:
            continue
        events = meta_blob.get("attachment_events")
        if not events:
            continue
        if bool(meta_blob.get("detect_strap_shifts", True)) != bool(detect_strap_shifts):
            continue
        if bool(meta_blob.get("use_meta_bo_strict", False)) != bool(use_meta_bo_strict):
            continue
        if isinstance(meta_blob.get("input_content_sig"), dict) and content_sig is None:
            content_sig = compute_input_content_sig(bin_p)
        elif not isinstance(meta_blob.get("input_content_sig"), dict) and not fp_computed:
            boundary_fp = slimebin_boundary_fingerprint(bin_p)
            fp_computed = True
        if ref_meta_matches_input(
            cand,
            meta_blob,
            bin_p,
            expected_sig=expected_sig,
            content_sig=content_sig,
            boundary_fp=boundary_fp,
            max_legacy_mtime_diff_ns=max_legacy_mtime_diff_ns,
        ):
            choices[cand.parent.name] = cand
    return choices


def resolve_existing_reference_cache_path(
    slimebin_path: str | Path,
    cache_dir: str | Path | None = None,
    *,
    attachment_events=None,
    detect_strap_shifts: bool = True,
    use_meta_bo_strict: bool = False,
    allow_flat_fallback: bool = True,
    extra_cache_dirs: Sequence[Path] | None = None,
) -> Path | None:
    """Resolve an existing current-hash `.ref.npz`, tolerating cross-machine `mtime_ns` drift."""
    import offline_pose_reconstructor as _opr

    path = Path(slimebin_path).resolve()
    root = Path(cache_dir) if cache_dir is not None else _opr.DEFAULT_CACHE_DIR
    norm_events = _opr.resolve_attachment_events(path, attachment_events)
    exact = _opr.reference_cache_path(
        path,
        root,
        attachment_events=norm_events,
        detect_strap_shifts=detect_strap_shifts,
        use_meta_bo_strict=use_meta_bo_strict,
    )
    return find_matching_ref_cache_file(
        path,
        root,
        _opr.REF_ALGO_VERSION,
        _opr.compute_ref_algo_hash(),
        attachment_events=norm_events,
        detect_strap_shifts=detect_strap_shifts,
        use_meta_bo_strict=use_meta_bo_strict,
        exact_cache_file=exact,
        allow_flat_fallback=allow_flat_fallback,
        extra_cache_dirs=extra_cache_dirs,
    )

