"""Unit tests for SharkTransitiveCacheLocator, opt-profile isolation, and relocatable sharing."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from shark_py.numba_cache import (
    ALLOW_ISOLATED_CACHE_ENV,
    compute_module_transitive_hashes,
    current_opt_profile,
    expected_nbi_path,
    is_isolated_cache_allowed,
    prune_cache,
    resolve_cache_root,
    resolve_host_repo_root,
)

_REAL_SHARK_PY = Path(__file__).resolve().parent.parent


def _base_env(repo_root: Path, *, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "TORCH_NUM_THREADS",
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


def _make_synthetic_repo(repo_root: Path, *, callee_val: float = 10.0) -> Path:
    pkg = repo_root / "shark_py"
    sub = pkg / "mod"
    sub.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_REAL_SHARK_PY / "__init__.py", pkg / "__init__.py")
    shutil.copy2(_REAL_SHARK_PY / "numba_cache.py", pkg / "numba_cache.py")
    (sub / "__init__.py").write_text('"""Synthetic subpackage."""\n', encoding="ascii")
    (sub / "callee.py").write_text(
        "from numba import njit\n\n"
        "@njit(nogil=True, cache=True)\n"
        "def leaf_add(x):\n"
        f"    return x + {callee_val!r}\n",
        encoding="ascii",
    )
    (sub / "caller.py").write_text(
        "from numba import njit\n"
        "from .callee import leaf_add\n\n"
        "@njit(nogil=True, cache=True)\n"
        "def run_caller(x):\n"
        "    return leaf_add(x) * 2.0\n",
        encoding="ascii",
    )
    return pkg


def _run_probe(repo_root: Path, *, extra_env: dict[str, str] | None = None) -> dict[str, object]:
    code = (
        "import json\n"
        "import shark_py\n"
        "from shark_py.mod.callee import leaf_add\n"
        "from shark_py.mod.caller import run_caller\n"
        "val = float(run_caller(3.0))\n"
        "hits = sum(run_caller.stats.cache_hits.values())\n"
        "misses = sum(run_caller.stats.cache_misses.values())\n"
        "leaf_hits = sum(leaf_add.stats.cache_hits.values())\n"
        "leaf_misses = sum(leaf_add.stats.cache_misses.values())\n"
        "print(json.dumps({'val': val, 'hits': hits, 'misses': misses, "
        "'leaf_hits': leaf_hits, 'leaf_misses': leaf_misses}))\n"
    )
    p = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env=_base_env(repo_root, extra=extra_env),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
    res = json.loads(p.stdout.strip().splitlines()[-1])
    res["stderr"] = p.stderr
    return res


@pytest.mark.slow
def test_transitive_callee_edit_invalidates_caller(tmp_path: Path) -> None:
    """Invariant: Editing a cross-file callee invalidates its caller and executes the new return value.
    Tier: Tier 1 (parallel-safe, isolated tmp_path cache, zero shared mutable state).
    Budget: 3 short sequential child processes (OMP/NUMBA=1), < 256 MB RAM.
    """
    repo = tmp_path / "repo_a"
    cache_dir = tmp_path / "shared_cache"
    pkg = _make_synthetic_repo(repo, callee_val=10.0)
    extra = {
        "SHARK_NUMBA_CACHE_DIR": str(cache_dir),
        ALLOW_ISOLATED_CACHE_ENV: "1",
    }

    r1 = _run_probe(repo, extra_env=extra)
    assert r1["val"] == 26.0
    assert r1["misses"] >= 1

    # Edit ONLY callee.py; caller.py bytes stay identical.
    (pkg / "mod" / "callee.py").write_text(
        "from numba import njit\n\n"
        "@njit(nogil=True, cache=True)\n"
        "def leaf_add(x):\n"
        "    return x + 100.0\n",
        encoding="ascii",
    )
    r2 = _run_probe(repo, extra_env=extra)
    assert r2["val"] == 206.0, f"Stale caller binary executed old callee: {r2}"
    assert r2["misses"] >= 1

    # Reverting callee.py hits the original compiled artifact cleanly with 0 misses.
    (pkg / "mod" / "callee.py").write_text(
        "from numba import njit\n\n"
        "@njit(nogil=True, cache=True)\n"
        "def leaf_add(x):\n"
        "    return x + 10.0\n",
        encoding="ascii",
    )
    r3 = _run_probe(repo, extra_env=extra)
    assert r3["val"] == 26.0
    assert r3["hits"] >= 1
    assert r3["misses"] == 0


@pytest.mark.slow
def test_opt_profile_isolation(tmp_path: Path) -> None:
    """Invariant: NUMBA_OPT=0 and NUMBA_OPT=3 write to disjoint opt_profile subdirectories without poisoning.
    Tier: Tier 1 (parallel-safe, isolated tmp_path cache).
    Budget: 2 short sequential child processes (OMP/NUMBA=1), < 256 MB RAM.
    """
    repo = tmp_path / "repo_opt"
    cache_dir = tmp_path / "opt_cache"
    _make_synthetic_repo(repo, callee_val=7.0)

    r_o0 = _run_probe(
        repo,
        extra_env={
            "SHARK_NUMBA_CACHE_DIR": str(cache_dir),
            ALLOW_ISOLATED_CACHE_ENV: "1",
            "NUMBA_OPT": "0",
        },
    )
    r_o3 = _run_probe(
        repo,
        extra_env={
            "SHARK_NUMBA_CACHE_DIR": str(cache_dir),
            ALLOW_ISOLATED_CACHE_ENV: "1",
            "NUMBA_OPT": "3",
        },
    )
    assert r_o0["val"] == 20.0
    assert r_o3["val"] == 20.0

    opt0_dir = cache_dir / current_opt_profile("0", "1", "0")
    opt3_dir = cache_dir / current_opt_profile("3", "1", "0")
    assert opt0_dir.is_dir() and any(opt0_dir.rglob("*.nbc"))
    assert opt3_dir.is_dir() and any(opt3_dir.rglob("*.nbc"))
    assert opt0_dir != opt3_dir

    # Re-run both and verify warm 0-miss hits in each isolated opt directory.
    # (At NUMBA_OPT=0 Numba does not inline cross-file callees, so leaf_add caches while run_caller skips caching.)
    r_o0_warm = _run_probe(
        repo,
        extra_env={
            "SHARK_NUMBA_CACHE_DIR": str(cache_dir),
            ALLOW_ISOLATED_CACHE_ENV: "1",
            "NUMBA_OPT": "0",
        },
    )
    r_o3_warm = _run_probe(
        repo,
        extra_env={
            "SHARK_NUMBA_CACHE_DIR": str(cache_dir),
            ALLOW_ISOLATED_CACHE_ENV: "1",
            "NUMBA_OPT": "3",
        },
    )
    assert r_o0_warm["leaf_hits"] >= 1 and r_o0_warm["leaf_misses"] == 0
    assert r_o3_warm["hits"] >= 1 and r_o3_warm["misses"] == 0


@pytest.mark.slow
def test_relocatable_cross_copy_cache_sharing(tmp_path: Path) -> None:
    """Invariant: Identical modules in two separate repo paths share 100% of compiled .nbc binaries.
    Tier: Tier 1 (parallel-safe, isolated tmp_path cache).
    Budget: 2 short sequential child processes (OMP/NUMBA=1), < 256 MB RAM.
    """
    copy1 = tmp_path / "copy1"
    copy2 = tmp_path / "copy2"
    cache_dir = tmp_path / "shared_reloc_cache"
    _make_synthetic_repo(copy1, callee_val=4.0)
    _make_synthetic_repo(copy2, callee_val=4.0)

    extra = {
        "SHARK_NUMBA_CACHE_DIR": str(cache_dir),
        ALLOW_ISOLATED_CACHE_ENV: "1",
    }
    r1 = _run_probe(copy1, extra_env=extra)
    assert r1["val"] == 14.0 and r1["misses"] >= 1

    r2 = _run_probe(copy2, extra_env=extra)
    assert r2["val"] == 14.0
    assert r2["hits"] >= 1, f"Expected cache hit from copy1 in copy2: {r2}"
    assert r2["misses"] == 0, f"Unexpected cache miss in copy2: {r2}"


@pytest.mark.slow
def test_numba_cache_dir_override_and_pure_stdlib_helpers(tmp_path: Path) -> None:
    """Invariant: NUMBA_CACHE_DIR overrides SHARK_NUMBA_CACHE_DIR when SHARK_ALLOW_ISOLATED_NUMBA_CACHE=1; host-root, lazy import, and prune work cleanly.
    Tier: Tier 1 (parallel-safe, isolated tmp_path).
    Budget: 3 short sequential child processes (OMP/NUMBA=1), < 256 MB RAM.
    """
    repo = tmp_path / "repo_override"
    shark_dir = tmp_path / "shark_dir_unused"
    nb_override = tmp_path / "nb_override"
    pkg = _make_synthetic_repo(repo, callee_val=5.0)

    r1 = _run_probe(
        repo,
        extra_env={
            "SHARK_NUMBA_CACHE_DIR": str(shark_dir),
            "NUMBA_CACHE_DIR": str(nb_override),
            ALLOW_ISOLATED_CACHE_ENV: "1",
        },
    )
    assert r1["val"] == 16.0
    assert r1["stderr"] == ""
    assert any(nb_override.rglob("*.nbc"))
    assert not shark_dir.exists()

    # Without SHARK_ALLOW_ISOLATED_NUMBA_CACHE=1, real Numba compilation ignores
    # custom NUMBA_CACHE_DIR, emits one stderr warning, and writes to shared cache.
    blocked_dir = tmp_path / "blocked_nb_dir"
    r_blocked = _run_probe(
        repo,
        extra_env={"NUMBA_CACHE_DIR": str(blocked_dir)},
    )
    assert r_blocked["val"] == 16.0
    assert not blocked_dir.exists()
    shared_repo_cache = repo / "processing_cache" / "numba_cache"
    assert any(shared_repo_cache.rglob("*.nbc"))
    warn_lines = [ln for ln in str(r_blocked["stderr"]).splitlines() if "Ignoring custom NUMBA_CACHE_DIR" in ln]
    assert len(warn_lines) == 1, f"Expected exactly 1 lock warning, got:\n{r_blocked['stderr']}"

    # Check expected_nbi_path matches actual file written under nb_override.
    nbi = expected_nbi_path(
        "mod/caller.py",
        "run_caller",
        pkg_root=pkg,
        cache_root=nb_override,
        opt_profile=current_opt_profile("3", "1", "0"),
        force_refresh=True,
    )
    assert nbi is not None and nbi.is_file()

    # Check prune_cache removes all groups when max_bytes=0.
    stats = prune_cache(nb_override, max_bytes=0)
    assert stats["groups_removed"] >= 2
    assert stats["bytes_remaining"] == 0

    # Check resolve_host_repo_root finds outermost ancestor containing shark_py/__init__.py.
    outer = tmp_path / "outer_repo"
    (outer / "shark_py").mkdir(parents=True)
    (outer / "shark_py" / "__init__.py").write_text("", encoding="ascii")
    nested = outer / "work" / "track_a" / "shark_py"
    nested.mkdir(parents=True)
    (nested / "__init__.py").write_text("", encoding="ascii")
    assert resolve_host_repo_root(nested) == outer.resolve()

    # Verify importing shark_py + numba_cache does NOT eagerly import numba or torch.
    lazy_code = (
        "import json, sys\n"
        "import shark_py\n"
        "from shark_py.numba_cache import is_replay_cache_warm\n"
        "is_replay_cache_warm()\n"
        "print(json.dumps({'numba': 'numba' in sys.modules, 'torch': 'torch' in sys.modules}))\n"
    )
    p = subprocess.run(
        [sys.executable, "-c", lazy_code],
        env=_base_env(
            _REAL_SHARK_PY.parent,
            extra={
                "SHARK_NUMBA_CACHE_DIR": str(tmp_path / "empty_c"),
                ALLOW_ISOLATED_CACHE_ENV: "1",
            },
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, p.stderr
    lazy_res = json.loads(p.stdout.strip().splitlines()[-1])
    assert lazy_res["numba"] is False
    assert lazy_res["torch"] is False
    assert len(compute_module_transitive_hashes(pkg, force_refresh=True)) >= 4


@pytest.fixture(autouse=True)
def _isolate_warned_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    import shark_py.numba_cache as _nc

    monkeypatch.setattr(_nc, "_WARNED_OVERRIDES", set())


def _make_fake_pkg_root(base: Path) -> tuple[Path, Path]:
    pkg = base / "shark_py"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="ascii")
    shared = (base / "processing_cache" / "numba_cache").resolve()
    return pkg, shared


def test_custom_numba_cache_dir_blocked_without_opt_in_and_warns_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invariant: Custom NUMBA_CACHE_DIR or SHARK_NUMBA_CACHE_DIR without opt-in falls back to shared processing_cache/numba_cache/ with a one-time stderr warning.
    Tier: Tier 1 (parallel-safe, pure in-process stdlib, < 0.1 s, zero subprocess/LLVM load).
    Budget: 1 thread, < 32 MB RAM.
    """
    pkg, shared = _make_fake_pkg_root(tmp_path / "repo_block")
    custom_nb = tmp_path / "scratch_nb_cache"
    custom_shark = tmp_path / "scratch_shark_cache"

    monkeypatch.delenv(ALLOW_ISOLATED_CACHE_ENV, raising=False)
    monkeypatch.delenv("SHARK_NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(custom_nb))

    assert is_isolated_cache_allowed() is False
    assert resolve_cache_root(pkg) == shared
    err1 = capsys.readouterr().err
    assert "NUMBA_CACHE_DIR" in err1
    assert ALLOW_ISOLATED_CACHE_ENV in err1
    assert str(shared) in err1

    # Second call (and explicit numba_cache_dir arg from Numba config) must NOT repeat warning.
    assert resolve_cache_root(pkg) == shared
    assert resolve_cache_root(pkg, str(custom_nb)) == shared
    assert capsys.readouterr().err == ""

    # Same lock applies to SHARK_NUMBA_CACHE_DIR without opt-in.
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setenv("SHARK_NUMBA_CACHE_DIR", str(custom_shark))
    assert resolve_cache_root(pkg) == shared
    err_shark = capsys.readouterr().err
    assert "SHARK_NUMBA_CACHE_DIR" in err_shark
    assert ALLOW_ISOLATED_CACHE_ENV in err_shark
    assert resolve_cache_root(pkg) == shared
    assert capsys.readouterr().err == ""


def test_numba_cache_dir_equal_to_shared_emits_no_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invariant: Setting NUMBA_CACHE_DIR or SHARK_NUMBA_CACHE_DIR to the shared processing_cache/numba_cache/ emits zero warning.
    Tier: Tier 1 (parallel-safe, pure in-process stdlib, < 0.1 s, zero subprocess/LLVM load).
    Budget: 1 thread, < 32 MB RAM.
    """
    pkg, shared = _make_fake_pkg_root(tmp_path / "repo_same")
    monkeypatch.delenv(ALLOW_ISOLATED_CACHE_ENV, raising=False)
    monkeypatch.delenv("SHARK_NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(shared))

    assert resolve_cache_root(pkg) == shared
    assert resolve_cache_root(pkg, str(shared)) == shared
    assert capsys.readouterr().err == ""

    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setenv("SHARK_NUMBA_CACHE_DIR", str(shared))
    assert resolve_cache_root(pkg) == shared
    assert capsys.readouterr().err == ""


def test_custom_numba_cache_dir_honored_with_opt_in_and_no_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invariant: Setting SHARK_ALLOW_ISOLATED_NUMBA_CACHE=1 honors custom NUMBA_CACHE_DIR and SHARK_NUMBA_CACHE_DIR with zero warning.
    Tier: Tier 1 (parallel-safe, pure in-process stdlib, < 0.1 s, zero subprocess/LLVM load).
    Budget: 1 thread, < 32 MB RAM.
    """
    pkg, _shared = _make_fake_pkg_root(tmp_path / "repo_allow")
    custom_nb = (tmp_path / "allowed_nb_cache").resolve()
    custom_shark = (tmp_path / "allowed_shark_cache").resolve()

    monkeypatch.setenv("NUMBA_CACHE_DIR", str(custom_nb))
    monkeypatch.setenv("SHARK_NUMBA_CACHE_DIR", str(custom_shark))
    for opt_val in ("1", "true", "TRUE", "yes"):
        monkeypatch.setenv(ALLOW_ISOLATED_CACHE_ENV, opt_val)
        assert is_isolated_cache_allowed() is True
        assert resolve_cache_root(pkg) == custom_nb
        assert resolve_cache_root(pkg, str(custom_nb)) == custom_nb
        assert capsys.readouterr().err == ""

    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setenv(ALLOW_ISOLATED_CACHE_ENV, "1")
    assert resolve_cache_root(pkg) == custom_shark
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("bad_val", ["0", "", "false", "FALSE", "no", "2"])
def test_invalid_opt_in_values_still_block_custom_numba_cache_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_val: str,
) -> None:
    """Invariant: Non-truthy or invalid SHARK_ALLOW_ISOLATED_NUMBA_CACHE values ('0', '', 'false', etc.) keep custom NUMBA_CACHE_DIR blocked.
    Tier: Tier 1 (parallel-safe, pure in-process stdlib, < 0.1 s, zero subprocess/LLVM load).
    Budget: 1 thread, < 32 MB RAM.
    """
    pkg, shared = _make_fake_pkg_root(tmp_path / "repo_invalid_opt")
    custom_nb = tmp_path / f"blocked_{bad_val or 'empty'}"

    monkeypatch.delenv("SHARK_NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(custom_nb))
    monkeypatch.setenv(ALLOW_ISOLATED_CACHE_ENV, bad_val)

    assert is_isolated_cache_allowed() is False
    assert resolve_cache_root(pkg) == shared
    err = capsys.readouterr().err
    assert "NUMBA_CACHE_DIR" in err
    assert ALLOW_ISOLATED_CACHE_ENV in err
