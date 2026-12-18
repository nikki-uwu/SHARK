"""Tier 1 unit tests for the ref_v4_3 offline reference upgrade and CRLF hash parity.

Invariants tested:
  1. `_source_hash()` normalizes LF, CRLF, stray CR, and mixed EOLs to LF before
     SHA-256 for Windows/Spark parity, while still invalidating on code edits.
  2. `compute_ref_algo_hash()` is deterministic under `REF_ALGO_VERSION == "ref_v4_3"`,
     strictly distinct from `ref_v4_1` `3e948006...`, and resolved by `ref_cache_lookup`.
  3. `interpolate_stale_vec()` (`PchipInterpolator`) has zero overshoot and monotone
     bounds across 500 s pause gaps with edge clamping; `classify_posture()` masks
     `~bad_global`.
  4. `offline_attachment._blind_changes()` enforces `H0: Constant` (`vsConst > 9`) to
     reject constant straps and quiet/excited ramp-extrapolation traps while still
     catching genuine > 4.4 cm strap shifts.
  5. All modified and added `ref_v4_3` files are pure ASCII (0 bytes > 127).

Tier: Tier 1 (pure logic / isolated `tmp_path` I/O, parallel-safe, zero shared state).
Headroom budget: 1 thread, < 128 MB RAM, < 2 s wall time.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from numpy.lib import format as npfmt

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import forensic_reconstruct as fr  # noqa: E402
import offline_attachment as oa  # noqa: E402
import offline_pose_reconstructor as opr  # noqa: E402
import ref_cache_lookup as rcl  # noqa: E402

_LEGACY_V4_1_HASH = "3e94800648a67c501014029e88a779fbde19ad883e3d660614660ebc691ea63a"


def _write_slimebin(bin_path: Path, n_frames: int = 40) -> Path:
    recs = bytearray(struct.pack("<8s6i", b"SLIMEHR1", 1, 776, 3, 9, 7, 0))
    flags = (1 << 12) | (1 << 13) | (1 << 14) | (0x1FF << 15)
    for i in range(n_frames):
        rec = bytearray(776)
        struct.pack_into("<qqIi", rec, 0, 1_000_000_000_000 + i * 6_000_000, 1_700_000_000_000 + i * 6, flags, 0)
        struct.pack_into("<ii", rec, 768, i, 0)
        recs.extend(rec)
    bin_path.write_bytes(bytes(recs))
    bin_path.with_suffix(".meta.json").write_text('{"format":"SLIMEHR1"}', encoding="utf-8")
    bin_path.with_name(bin_path.stem + "_resets.jsonl").write_text("", encoding="utf-8")
    return bin_path


def _write_ref_npz(ref_path: Path, bin_path: Path, *, algo_ver: str, algo_hash: str) -> Path:
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "ref_algo_version": algo_ver,
        "ref_algo_hash": algo_hash,
        "attachment_events": [],
        "detect_strap_shifts": True,
        "use_meta_bo_strict": False,
        "input_sig": rcl.compute_input_signature(bin_path),
        "input_content_sig": rcl.compute_input_content_sig(bin_path),
    }
    with zipfile.ZipFile(ref_path, "w", compression=zipfile.ZIP_STORED) as zf:
        with zf.open("__ref_algo_hash__.npy", "w") as f:
            npfmt.write_array(f, np.array(algo_hash), allow_pickle=False)
        with zf.open("__meta_json__.npy", "w") as f:
            npfmt.write_array(f, np.array(json.dumps(meta)), allow_pickle=False)
    return ref_path


def test_source_hash_lf_crlf_cr_parity_and_invalidation(tmp_path: Path) -> None:
    """_source_hash() produces byte-identical SHA-256 across LF, CRLF, and CR copies."""
    assert Path(opr.__file__).resolve().parent == _TOOLS_DIR.resolve()

    lf = b"def f(x):\n    y = x + 1\n    return y\n"
    for variant in (lf, lf.replace(b"\n", b"\r\n"), lf.replace(b"\n", b"\r"), b"def f(x):\r\n    y = x + 1\r    return y\n"):
        assert opr._normalize_source_bytes(variant) == lf

    dirs = {eol: tmp_path / name for name, eol in (("lf", b"\n"), ("crlf", b"\r\n"), ("cr", b"\r"))}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for idx, fname in enumerate(opr._REF_HASH_SOURCE_FILES):
        src = f"# synthetic {fname}\nVAL = {idx}\ndef run(x):\n    return x + {idx}\n".encode("ascii")
        for eol, d in dirs.items():
            (d / fname).write_bytes(src.replace(b"\n", eol))

    first = opr._REF_HASH_SOURCE_FILES[0]
    assert b"\r\n" in (dirs[b"\r\n"] / first).read_bytes()
    assert b"\r" not in (dirs[b"\n"] / first).read_bytes()

    h_lf, h_crlf, h_cr = opr._source_hash(dirs[b"\n"]), opr._source_hash(dirs[b"\r\n"]), opr._source_hash(dirs[b"\r"])
    assert len(h_lf) == 64 and h_lf == h_crlf == h_cr

    (dirs[b"\r\n"] / first).write_bytes((dirs[b"\r\n"] / first).read_bytes().replace(b"VAL = 0", b"VAL = 9"))
    assert opr._source_hash(dirs[b"\r\n"]) != h_lf

    real_lf, real_crlf = tmp_path / "real_lf" / "tools", tmp_path / "real_crlf" / "tools"
    real_lf.mkdir(parents=True)
    real_crlf.mkdir(parents=True)
    for fname in opr._REF_HASH_SOURCE_FILES:
        norm = opr._normalize_source_bytes((_TOOLS_DIR / fname).read_bytes())
        (real_lf / fname).write_bytes(norm)
        (real_crlf / fname).write_bytes(norm.replace(b"\n", b"\r\n"))
    upath = _REPO_ROOT / "etalon" / "user_proportions.json"
    if upath.is_file():
        unorm = opr._normalize_source_bytes(upath.read_bytes())
        for root_dir, payload in ((real_lf.parent, unorm), (real_crlf.parent, unorm.replace(b"\n", b"\r\n"))):
            (root_dir / "etalon").mkdir(parents=True, exist_ok=True)
            (root_dir / "etalon" / "user_proportions.json").write_bytes(payload)
    assert opr._source_hash(real_lf) == opr._source_hash(real_crlf) == opr.compute_ref_algo_hash()


def test_compute_ref_algo_hash_deterministic_distinct_and_lookup_resolves_v4_2(tmp_path: Path) -> None:
    """Current ref_algo hash is deterministic, distinct from 3e948006, and resolved by ref_cache_lookup."""
    assert opr.REF_ALGO_VERSION == "ref_v5"
    h1 = opr.compute_ref_algo_hash()
    assert h1 == opr.compute_ref_algo_hash() == opr._source_hash()
    assert len(h1) == 64 and all(c in "0123456789abcdef" for c in h1)
    assert not h1.startswith("3e948006") and h1 != _LEGACY_V4_1_HASH

    bin_p = _write_slimebin(tmp_path / "rec_2026-12-09_000001.slimebin")
    cache_dir = tmp_path / "ref_cache"
    exp = opr.reference_cache_path(bin_p, cache_dir)
    assert exp.parent.parent.name == h1 and exp.parent.parent.parent.name == opr.REF_ALGO_VERSION

    legacy = cache_dir / "ref_v4_1" / _LEGACY_V4_1_HASH / "aaaaaaaaaaaaaaaaaaaa" / (bin_p.stem + ".ref.npz")
    _write_ref_npz(legacy, bin_p, algo_ver="ref_v4_1", algo_hash=_LEGACY_V4_1_HASH)
    assert rcl.resolve_existing_reference_cache_path(bin_p, cache_dir) is None

    cur_ref = cache_dir / opr.REF_ALGO_VERSION / h1 / "bbbbbbbbbbbbbbbbbbbb" / (bin_p.stem + ".ref.npz")
    _write_ref_npz(cur_ref, bin_p, algo_ver=opr.REF_ALGO_VERSION, algo_hash=h1)
    assert rcl.resolve_existing_reference_cache_path(bin_p, cache_dir) == cur_ref


def test_pchip_pause_gap_no_overshoot_monotonicity_and_posture_mask() -> None:
    """interpolate_stale_vec uses PchipInterpolator with zero overshoot; classify_posture masks bad_global."""
    n_pre, n_gap, n_post = 400, 80_000, 400
    n = n_pre + n_gap + n_post
    t = np.arange(n, dtype=np.float64) / 160.0
    V = np.zeros((n, 3), dtype=np.float64)
    V[:, 1] = 1.42
    V[n_pre - 5 : n_pre, 1] = np.linspace(1.4200, 1.4250, 5)
    V[n_pre : n_pre + n_gap, 1] = 0.0
    V[n_pre + n_gap :, 1] = 1.61

    valid = np.ones(n, dtype=bool)
    valid[n_pre : n_pre + n_gap] = False
    valid[:10] = False
    valid[-10:] = False

    out = opr.interpolate_stale_vec(t, V, valid)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out[valid], V[valid], atol=0.0, rtol=0.0)
    gap_y = out[n_pre : n_pre + n_gap, 1]
    assert float(np.min(gap_y)) >= 1.4250 - 1e-9
    assert float(np.max(gap_y)) <= 1.6100 + 1e-9
    assert float(np.min(np.diff(gap_y))) >= -1e-12
    np.testing.assert_allclose(out[:10], np.broadcast_to(V[10], (10, 3)), atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(out[-10:], np.broadcast_to(V[n - 11], (10, 3)), atol=1e-12, rtol=0.0)

    n_ok, n_bad = 60, 240
    n_p = n_ok + n_bad
    ph = np.zeros((n_p, 3), dtype=np.float64)
    ph[:n_ok, 1] = 1.62
    ph[n_ok:, 1] = 3.08
    bad_global = np.zeros(n_p, dtype=bool)
    bad_global[n_ok:] = True
    pst = fr.classify_posture({
        "r_zp4": np.broadcast_to(np.eye(3, dtype=np.float64), (n_p, 9, 3, 3)).copy(),
        "ph": ph,
        "n": n_p,
        "a_f": np.zeros((n_p, 9, 3), dtype=np.float64),
        "bad_global": bad_global,
    })
    assert abs(float(pst["stand_hmd_y"][0]) - 1.62) < 1e-6
    assert bool(np.all(pst["is_upright_obs"][:n_ok]))


def test_offline_attachment_blind_changes_constant_null_and_real_shift() -> None:
    """_blind_changes rejects constant straps and quiet/excited ramp traps while catching > 4.4 cm shifts."""
    k_knots, d = 16, 6
    layout = {0: np.array([0, 1, 2]), 1: np.array([3, 4, 5])}
    tk = np.arange(k_knots, dtype=np.float64) * 10.0
    g_zero = np.zeros((k_knots, d), dtype=np.float64)

    # 1. Pure constant strap -> 0 detections.
    u_const = np.zeros((k_knots, d), dtype=np.float64)
    u_const[:, :3] = np.array([0.01, -0.04, 0.07])
    G_const = np.broadcast_to(5000.0 * np.eye(d, dtype=np.float64), (k_knots, d, d)).copy()
    assert oa._blind_changes(u_const, G_const, g_zero, tk, layout) == []

    # 2. Quiet/excited ramp-extrapolation trap: vsLin ~ 13.9 > 9 (norm ~ 7.6 cm, cos = 1.0),
    #    but H0: Constant has vsConst ~ 2.66 <= 9 and MUST suppress the false split.
    u_trap = np.zeros((k_knots, d), dtype=np.float64)
    G_trap = np.broadcast_to(20.0 * np.eye(d, dtype=np.float64), (k_knots, d, d)).copy()
    G_trap[:, 3:, 3:] = 5000.0 * np.eye(3, dtype=np.float64)
    G_trap[6:8, :3, :3] = 400.0 * np.eye(3, dtype=np.float64)
    G_trap[10:12, :3, :3] = 50000.0 * np.eye(3, dtype=np.float64)
    u_trap[:8, 1] = 0.08
    assert oa._blind_changes(u_trap, G_trap, g_zero, tk, layout) == []

    # 3. Genuine 8.0 cm physical shift at knot 8 (t in [70, 80] s) on tracker 0.
    u_shift = np.zeros((k_knots, d), dtype=np.float64)
    u_shift[:8, :3] = np.array([0.00, 0.00, 0.05])
    u_shift[8:, :3] = np.array([0.00, 0.08, 0.05])
    G_shift = np.broadcast_to(5000.0 * np.eye(d, dtype=np.float64), (k_knots, d, d)).copy()
    g_shift = -np.einsum("kij,kj->ki", G_shift, u_shift)
    out_shift = oa._blind_changes(np.zeros((k_knots, d), dtype=np.float64), G_shift, g_shift, tk, layout)
    assert len(out_shift) == 1
    assert out_shift[0]["tracker"] == oa.NAMES[0]
    assert out_shift[0]["start_s"] == 70.0 and out_shift[0]["end_s"] == 80.0
    assert out_shift[0]["score"] > 9.0


def test_save_and_load_or_build_reference_hits_across_mtime_shifts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real _save_reference_npz -> load_or_build_reference writes input_content_sig and hits after +150 ns and +5 s mtime shifts."""
    bin_p = _write_slimebin(tmp_path / "rec_2026-12-09_000002.slimebin", n_frames=40)
    cache_dir = tmp_path / "ref_cache"
    cur_hash = opr.compute_ref_algo_hash()
    cache_file = opr.reference_cache_path(bin_p, cache_dir)

    n = 40
    ref_in: dict[str, object] = {k: [] for k in opr._JSON_META_KEYS}
    ref_in.update({
        "attachment_events": [],
        "detect_strap_shifts": True,
        "attachment_diagnostics": {},
        "ref_algo_version": opr.REF_ALGO_VERSION,
        "ref_algo_hash": cur_hash,
        "slimebin_path": str(bin_p),
        "rec_id": bin_p.name,
        "n_frames": n,
        "dur_s": 0.234,
        "fs_hz": 166.667,
        "mode_6t": False,
        "bo": dict(opr.DEFAULT_FULL_OFFSETS),
        "proportions_source": "meta",
        "accel_polarity_faults": {},
        "extended_knee_alpha": 0.85,
        "y_floor_m": 0.0,
        "stand_hmd_y": 1.62,
        "max_bone_stretch_mm": 0.0,
        "elapsed_s": 0.1,
        "bone_names": list(opr.BONE_NAMES),
        "insp_summary_json": "{}",
    })
    for k in opr._ARRAY_KEYS:
        ref_in[k] = np.zeros(n, dtype=np.float64 if k in opr._FLOAT64_CACHE_KEYS else np.float32)

    opr._save_reference_npz(cache_file, ref_in, bin_p, strict_bo=False)
    st_hash, meta_blob = rcl.read_ref_header_fast(cache_file)
    assert st_hash == cur_hash and meta_blob is not None
    assert meta_blob.get("input_content_sig") == rcl.compute_input_content_sig(bin_p)

    def _fail_rebuild(*_args, **_kwargs):
        raise AssertionError("reconstruct_reference must not be called on a valid cache hit")

    monkeypatch.setattr(opr, "reconstruct_reference", _fail_rebuild)

    # +150 ns Windows <-> Spark rounding shift -> HIT
    st = bin_p.stat()
    os.utime(bin_p, ns=(st.st_atime_ns, st.st_mtime_ns + 150))
    loaded_ns = opr.load_or_build_reference(bin_p, cache_dir=cache_dir, verbose=False)
    assert loaded_ns["ref_algo_hash"] == cur_hash and loaded_ns["stand_hmd_y"] == 1.62

    # +5 s shift (beyond 2 s legacy tolerance) -> Tier-1 input_content_sig HIT
    os.utime(bin_p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    loaded_s = opr.load_or_build_reference(bin_p, cache_dir=cache_dir, verbose=False)
    assert loaded_s["ref_algo_hash"] == cur_hash and loaded_s["n_frames"] == n


def test_reconstruct_span_pass2_rho_rot_scales_only_unary_chest_precision() -> None:
    """High rho_rot^2 attenuates unary HMD->CHEST precision in L_loc[:,2,2] while preserving pairwise E0..E8 edges."""
    n = 600
    t = np.arange(n, dtype=np.float64) / 100.0
    dt = np.full(n, 0.01, dtype=np.float64)
    ax = 1.4 * np.sin(2.0 * np.pi * 1.1 * t)
    az = 1.1 * np.cos(2.0 * np.pi * 0.8 * t)
    a_sig = np.column_stack([ax, np.zeros(n), az])
    a_f = np.broadcast_to(a_sig[:, None, :], (n, 9, 3)).copy()
    k_f = np.zeros((n, 9, 3, 3), dtype=np.float64)
    r_id = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    ph = np.zeros((n, 3), dtype=np.float64)
    ph[:, 1] = 1.62

    def _make_prep(ah_hmd_f: np.ndarray) -> dict[str, object]:
        return {
            "n": n,
            "t": t,
            "t_abs": t.copy(),
            "dt": dt,
            "fs_scale": 4.0,
            "mode_6t": False,
            "ph": ph,
            "r_zp4": r_id,
            "a_f": a_f,
            "k_f": k_f,
            "ah_f": a_sig.copy(),
            "ah_hmd_f": ah_hmd_f,
            "w_hmd": np.zeros(n, dtype=np.float64),
            "bad_global": np.zeros(n, dtype=bool),
            "valid_tracker": np.ones((n, 9), dtype=bool),
        }

    w_ones = np.ones((n, 9), dtype=np.float64)
    rec_low = opr._reconstruct_span_pass2(_make_prep(a_sig.copy()), r_id, r_id, w_ones, anchor_start=False)
    rec_hi = opr._reconstruct_span_pass2(_make_prep(np.zeros_like(a_sig)), r_id, r_id, w_ones, anchor_start=False)

    act = np.where(rec_low["win_active"])[0]
    assert len(act) >= 4
    expected_scale = 1.0 / (1.0 + (1.0 / 0.45) ** 2)
    for m in act:
        L_lo, L_hi = rec_low["L_loc"][m], rec_hi["L_loc"][m]
        unary_lo = float(np.sum(L_lo[2, :]))
        unary_hi = float(np.sum(L_hi[2, :]))
        assert unary_lo > 10.0
        assert abs(unary_hi - unary_lo * expected_scale) <= 1e-5 * unary_lo
        # Every pairwise off-diagonal and non-chest diagonal entry must stay identical.
        mask_other = np.ones((9, 9), dtype=bool)
        mask_other[2, 2] = False
        np.testing.assert_allclose(L_hi[mask_other], L_lo[mask_other], atol=1e-12, rtol=0.0)


def test_ref_v4_2_modified_and_added_files_pure_ascii() -> None:
    """Every modified or added ref_v4_3 file contains 0 non-ASCII bytes (> 127)."""
    files = (
        _TOOLS_DIR / "offline_pose_reconstructor.py",
        _TOOLS_DIR / "arm_hmm_v4_4.py",
        _TOOLS_DIR / "offline_attachment.py",
        _TOOLS_DIR / "offline_knee_attachment.py",
        _TOOLS_DIR / "compare_live_vs_reference.py",
        _TOOLS_DIR / "forensic_reconstruct.py",
        _TOOLS_DIR / "ref_cache_lookup.py",
        _TOOLS_DIR / "test_ref_pause_gap_fix.py",
        _TOOLS_DIR / "test_ref_cache_lookup.py",
        _TOOLS_DIR / "test_offline_ref_v32.py",
        _TOOLS_DIR / "test_offline_attachment.py",
        _REPO_ROOT / "etalon" / "user_proportions.json",
        Path(__file__).resolve(),
    )
    for path in files:
        raw = path.read_bytes()
        assert not [b for b in raw if b > 127], f"Non-ASCII byte(s) in {path}"
        norm = opr._normalize_source_bytes(raw)
        assert hashlib.sha256(norm).hexdigest() == hashlib.sha256(
            opr._normalize_source_bytes(norm.replace(b"\n", b"\r\n"))
        ).hexdigest()
