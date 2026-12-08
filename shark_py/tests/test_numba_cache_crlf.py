"""Tier 1 tests for CRLF/LF/CR line-ending hash parity in shark_py.numba_cache.

Invariant:
  Identical Python sources differing only in line endings (LF, CRLF, stray CR,
  or mixed line endings) produce byte-identical per-file SHA-256 digests,
  transitive module hashes, expected .nbi cache paths, and 100% Numba cache
  hits across LF and CRLF checkouts.
Tier:
  Tier 1 (parallel-safe, isolated tmp_path, zero shared mutable state).
Headroom budget:
  Fast unit tests: 1 thread, < 32 MB RAM, < 0.1 s.
  Real-Numba cross-checkout hit test (@pytest.mark.slow): 2 sequential child
  processes with all 6 *_NUM_THREADS=1 and SHARK_ALLOW_ISOLATED_NUMBA_CACHE=1,
  < 256 MB RAM.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from shark_py.numba_cache import (
    ALLOW_ISOLATED_CACHE_ENV,
    _normalize_source_bytes,
    _source_file_sha256,
    compute_module_transitive_hashes,
    current_opt_profile,
    expected_nbi_path,
    invalidate_graph_cache,
    lookup_shark_file_info,
)

_REAL_SHARK_PY = Path(__file__).resolve().parent.parent


def _write_with_eol(path: Path, lf_text: str, eol: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_lf = lf_text.encode("ascii")
    path.write_bytes(raw_lf.replace(b"\n", eol))


def _make_eol_repo(repo_root: Path, eol: bytes, *, callee_val: float = 10.0) -> Path:
    pkg = repo_root / "shark_py"
    sub = pkg / "mod"
    sub.mkdir(parents=True, exist_ok=True)
    init_lf = (_REAL_SHARK_PY / "__init__.py").read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    cache_lf = (_REAL_SHARK_PY / "numba_cache.py").read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    (pkg / "__init__.py").write_bytes(init_lf.replace(b"\n", eol))
    (pkg / "numba_cache.py").write_bytes(cache_lf.replace(b"\n", eol))
    _write_with_eol(sub / "__init__.py", '"""Synthetic subpackage."""\n', eol)
    _write_with_eol(
        sub / "callee.py",
        (
            "from numba import njit\n\n"
            "@njit(nogil=True, cache=True)\n"
            "def leaf_add(x):\n"
            f"    return x + {callee_val!r}\n"
        ),
        eol,
    )
    _write_with_eol(
        sub / "caller.py",
        (
            "from numba import njit\n"
            "from .callee import leaf_add\n\n"
            "@njit(nogil=True, cache=True)\n"
            "def run_caller(x):\n"
            "    return leaf_add(x) * 2.0\n"
        ),
        eol,
    )
    return pkg


def _base_env(repo_root: Path, *, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "TORCH_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[k] = "1"
    env.pop("NUMBA_CACHE_DIR", None)
    env.pop("SHARK_NUMBA_CACHE_DIR", None)
    env.pop(ALLOW_ISOLATED_CACHE_ENV, None)
    env.pop("NUMBA_CACHE_LOCATOR_CLASSES", None)
    env.pop("NUMBA_OPT", None)
    env.pop("NUMBA_LOOP_VECTORIZE", None)
    env.pop("NUMBA_SLP_VECTORIZE", None)
    env.pop("NUMBA_DISABLE_CACHE", None)
    env["PYTHONPATH"] = str(repo_root)
    if extra:
        env.update(extra)
    return env


def test_normalize_source_bytes_and_sha256_eol_invariance() -> None:
    """Invariant: LF, CRLF, stray CR, and mixed line endings normalize to identical LF bytes and SHA-256 digests, preserving LF hashes byte-for-byte.
    Tier: Tier 1 (parallel-safe, pure in-process stdlib, < 0.05 s).
    Budget: 1 thread, < 16 MB RAM.
    """
    lf = b"def f(x):\n    y = x + 1\n    return y\n"
    crlf = lf.replace(b"\n", b"\r\n")
    cr = lf.replace(b"\n", b"\r")
    mixed = b"def f(x):\r\n    y = x + 1\r    return y\n"

    assert _normalize_source_bytes(lf) == lf
    assert _normalize_source_bytes(crlf) == lf
    assert _normalize_source_bytes(cr) == lf
    assert _normalize_source_bytes(mixed) == lf

    expected_sha = hashlib.sha256(lf).hexdigest()
    assert _source_file_sha256(lf) == expected_sha
    assert _source_file_sha256(crlf) == expected_sha
    assert _source_file_sha256(cr) == expected_sha
    assert _source_file_sha256(mixed) == expected_sha

    # Actual code change must still change the digest.
    modified = crlf.replace(b"x + 1", b"x + 2")
    assert _source_file_sha256(modified) != expected_sha


def test_transitive_hashes_and_nbi_paths_identical_across_lf_crlf_cr(tmp_path: Path) -> None:
    """Invariant: Transitive AST module hashes and expected .nbi cache paths are byte-identical across LF, CRLF, and CR repo checkouts, while real edits still invalidate caller hashes.
    Tier: Tier 1 (parallel-safe, pure stdlib, isolated tmp_path, < 0.1 s).
    Budget: 1 thread, < 32 MB RAM.
    """
    pkg_lf = _make_eol_repo(tmp_path / "repo_lf", b"\n", callee_val=10.0)
    pkg_crlf = _make_eol_repo(tmp_path / "repo_crlf", b"\r\n", callee_val=10.0)
    pkg_cr = _make_eol_repo(tmp_path / "repo_cr", b"\r", callee_val=10.0)

    # Confirm raw file bytes genuinely differ on disk (LF vs CRLF).
    assert (pkg_lf / "mod" / "callee.py").read_bytes() != (pkg_crlf / "mod" / "callee.py").read_bytes()
    assert b"\r\n" in (pkg_crlf / "mod" / "callee.py").read_bytes()
    assert b"\r" not in (pkg_lf / "mod" / "callee.py").read_bytes()

    h_lf = compute_module_transitive_hashes(pkg_lf, force_refresh=True)
    h_crlf = compute_module_transitive_hashes(pkg_crlf, force_refresh=True)
    h_cr = compute_module_transitive_hashes(pkg_cr, force_refresh=True)

    assert h_lf == h_crlf
    assert h_lf == h_cr
    assert "shark_py.mod.caller" in h_lf
    assert "shark_py.mod.callee" in h_lf

    info_lf = lookup_shark_file_info(pkg_lf / "mod" / "caller.py", force_refresh=True)
    info_crlf = lookup_shark_file_info(pkg_crlf / "mod" / "caller.py", force_refresh=True)
    assert info_lf is not None and info_crlf is not None
    assert info_lf[1] == info_crlf[1]
    assert info_lf[2] == info_crlf[2]

    shared_cache = tmp_path / "shared_cache"
    opt = current_opt_profile("3", "1", "0")
    nbi_lf = expected_nbi_path("mod/caller.py", "run_caller", pkg_root=pkg_lf, cache_root=shared_cache, opt_profile=opt)
    nbi_crlf = expected_nbi_path("mod/caller.py", "run_caller", pkg_root=pkg_crlf, cache_root=shared_cache, opt_profile=opt)
    assert nbi_lf is not None and nbi_lf == nbi_crlf

    # Real edit in CRLF callee must invalidate both callee and caller hashes.
    _write_with_eol(
        pkg_crlf / "mod" / "callee.py",
        (
            "from numba import njit\n\n"
            "@njit(nogil=True, cache=True)\n"
            "def leaf_add(x):\n"
            "    return x + 99.0\n"
        ),
        b"\r\n",
    )
    invalidate_graph_cache(pkg_crlf)
    h_crlf_edited = compute_module_transitive_hashes(pkg_crlf, force_refresh=True)
    assert h_crlf_edited["shark_py.mod.callee"] != h_lf["shark_py.mod.callee"]
    assert h_crlf_edited["shark_py.mod.caller"] != h_lf["shark_py.mod.caller"]


@pytest.mark.slow
def test_lf_and_crlf_checkouts_achieve_100pct_numba_cache_hit(tmp_path: Path) -> None:
    """Invariant: A CRLF Windows clone gets a 100% Numba disk-cache hit (0 misses) from artifacts compiled by an LF checkout.
    Tier: Tier 1 (parallel-safe, isolated tmp_path cache with SHARK_ALLOW_ISOLATED_NUMBA_CACHE=1).
    Budget: 2 sequential child processes (all 6 *_NUM_THREADS=1), < 256 MB RAM.
    """
    repo_lf = tmp_path / "lf_checkout"
    repo_crlf = tmp_path / "crlf_checkout"
    cache_dir = tmp_path / "shared_eol_cache"
    _make_eol_repo(repo_lf, b"\n", callee_val=12.0)
    _make_eol_repo(repo_crlf, b"\r\n", callee_val=12.0)

    probe = (
        "import json\n"
        "import shark_py\n"
        "from shark_py.mod.callee import leaf_add\n"
        "from shark_py.mod.caller import run_caller\n"
        "val = float(run_caller(4.0))\n"
        "hits = sum(run_caller.stats.cache_hits.values())\n"
        "misses = sum(run_caller.stats.cache_misses.values())\n"
        "print(json.dumps({'val': val, 'hits': hits, 'misses': misses}))\n"
    )
    extra = {
        "SHARK_NUMBA_CACHE_DIR": str(cache_dir),
        ALLOW_ISOLATED_CACHE_ENV: "1",
    }

    p1 = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_lf),
        env=_base_env(repo_lf, extra=extra),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"LF run failed:\n{p1.stdout}\n{p1.stderr}"
    r1 = json.loads(p1.stdout.strip().splitlines()[-1])
    assert r1["val"] == 32.0 and r1["misses"] >= 1

    p2 = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_crlf),
        env=_base_env(repo_crlf, extra=extra),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"CRLF run failed:\n{p2.stdout}\n{p2.stderr}"
    r2 = json.loads(p2.stdout.strip().splitlines()[-1])
    assert r2["val"] == 32.0
    assert r2["hits"] >= 1, f"Expected cache hit on CRLF checkout: {r2}"
    assert r2["misses"] == 0, f"Unexpected cache miss on CRLF checkout: {r2}"
