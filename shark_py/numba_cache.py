"""Transitive-hash Numba disk cache locator and warm-status helpers for shark_py.

Pure-stdlib top-level module (zero eager ``numba`` or ``torch`` imports) so
lightweight callers such as ``tools/shark_replay_viewer.py`` and
``python -m shark_py verify-clean`` can query cache warmth in < 20 ms without
loading LLVM. ``SharkTransitiveCacheLocator`` is exposed lazily via PEP 562
``__getattr__`` when Numba resolves ``NUMBA_CACHE_LOCATOR_CLASSES``.
"""
from __future__ import annotations

import ast
import hashlib
import os
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

_GRAPH_LOCK = threading.Lock()
# Maps resolved pkg_root str -> (mod_to_hash, file_to_info)
# where file_to_info[resolved_file_str] = (pkg_root, rel_dir_posix, trans_hash)
_GRAPH_CACHE: dict[str, tuple[dict[str, str], dict[str, tuple[Path, str, str]]]] = {}
_LOCATOR_CLASS: Any = None
ALLOW_ISOLATED_CACHE_ENV = "SHARK_ALLOW_ISOLATED_NUMBA_CACHE"
_WARNED_LOCK = threading.Lock()
_WARNED_OVERRIDES: set[tuple[str, str]] = set()


def _parse_bool_flag(val: Any, default: bool) -> int:
    if val is None:
        return 1 if default else 0
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int):
        return 1 if val != 0 else 0
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return 1
    if s in ("0", "false", "no", "off", ""):
        return 0
    try:
        return 1 if int(s) != 0 else 0
    except ValueError:
        return 1 if default else 0


def current_opt_profile(opt: Any = None, lv: Any = None, sv: Any = None) -> str:
    """Return an isolated subdirectory tag for active Numba LLVM optimization flags."""
    if opt is None:
        opt = os.environ.get("NUMBA_OPT", "3")
    if hasattr(opt, "_raw_value"):
        opt_s = str(opt._raw_value).strip().lower() or "3"
    elif getattr(opt, "is_opt_max", False):
        opt_s = "max"
    elif isinstance(opt, int) and not isinstance(opt, bool):
        opt_s = str(int(opt))
    else:
        opt_s = str(opt).strip().lower() or "3"
    if lv is None:
        lv = os.environ.get("NUMBA_LOOP_VECTORIZE", "1")
    if sv is None:
        sv = os.environ.get("NUMBA_SLP_VECTORIZE", "0")
    lv_i = _parse_bool_flag(lv, default=True)
    sv_i = _parse_bool_flag(sv, default=False)
    return f"opt{opt_s}_lv{lv_i}_sv{sv_i}"


def default_pkg_root() -> Path:
    """Return the resolved ``shark_py`` package root containing this module."""
    return Path(__file__).resolve().parent


def find_shark_pkg_root(py_file: str | Path) -> Path | None:
    """Return the nearest ancestor ``shark_py`` package directory for ``py_file``."""
    try:
        cur = Path(py_file).resolve().parent
    except OSError:
        return None
    while True:
        if cur.name == "shark_py" and (cur / "__init__.py").is_file():
            return cur
        parent = cur.parent
        if parent == cur:
            return None
        cur = parent


def resolve_host_repo_root(pkg_root: Path) -> Path:
    """Walk up from ``pkg_root`` to the outermost ancestor containing ``shark_py/__init__.py``.

    Main checkout:  <repo>/shark_py                      -> <repo>
    Nested copy:    <repo>/<work>/<track>/shark_py       -> <repo>
    Standalone:     /any/path/shark_py                   -> /any/path
    """
    pkg_resolved = pkg_root.resolve()
    outermost = pkg_resolved.parent
    cur = outermost
    while True:
        if (cur / "shark_py" / "__init__.py").is_file():
            outermost = cur
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return outermost


def is_isolated_cache_allowed() -> bool:
    """Return True iff explicit opt-in ``SHARK_ALLOW_ISOLATED_NUMBA_CACHE`` is enabled."""
    val = os.environ.get(ALLOW_ISOLATED_CACHE_ENV, "").strip().lower()
    return val in ("1", "true", "yes")


def _same_resolved_path(a: Path, b: Path) -> bool:
    return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))


def _warn_ignored_override(env_name: str, requested: Path, shared_root: Path) -> None:
    key = (env_name, os.path.normcase(str(requested)))
    with _WARNED_LOCK:
        if key in _WARNED_OVERRIDES:
            return
        _WARNED_OVERRIDES.add(key)
    sys.stderr.write(
        f"[shark_py.numba_cache] Ignoring custom {env_name}={requested} "
        f"without {ALLOW_ISOLATED_CACHE_ENV}=1; using shared cache {shared_root} "
        f"to avoid rebuilding from scratch. Set {ALLOW_ISOLATED_CACHE_ENV}=1 "
        f"for isolated cache tests.\n"
    )


def resolve_cache_root(pkg_root: Path | None = None, numba_cache_dir: str = "") -> Path:
    """Resolve the active Numba cache root directory.

    Priority (custom overrides pointing away from the shared host cache require
    explicit ``SHARK_ALLOW_ISOLATED_NUMBA_CACHE=1`` opt-in; otherwise they are
    ignored with a one-time stderr warning and fall back to the shared cache):
      1. Explicit ``numba_cache_dir`` (or ``NUMBA_CACHE_DIR`` env var).
      2. Explicit ``SHARK_NUMBA_CACHE_DIR`` env var.
      3. Host-local ``<outermost_repo_root>/processing_cache/numba_cache``.
    """
    root = default_pkg_root() if pkg_root is None else pkg_root.resolve()
    shared_root = (resolve_host_repo_root(root) / "processing_cache" / "numba_cache").resolve()

    nb_dir = str(numba_cache_dir or "").strip() or os.environ.get("NUMBA_CACHE_DIR", "").strip()
    if nb_dir:
        nb_path = Path(nb_dir).resolve()
        if _same_resolved_path(nb_path, shared_root):
            return shared_root
        if is_isolated_cache_allowed():
            return nb_path
        _warn_ignored_override("NUMBA_CACHE_DIR", nb_path, shared_root)
        return shared_root

    env_override = os.environ.get("SHARK_NUMBA_CACHE_DIR", "").strip()
    if env_override:
        env_path = Path(env_override).resolve()
        if _same_resolved_path(env_path, shared_root):
            return shared_root
        if is_isolated_cache_allowed():
            return env_path
        _warn_ignored_override("SHARK_NUMBA_CACHE_DIR", env_path, shared_root)
        return shared_root

    return shared_root


def invalidate_graph_cache(pkg_root: Path | None = None) -> None:
    """Clear cached AST dependency hashes (all roots if ``pkg_root`` is None)."""
    with _GRAPH_LOCK:
        if pkg_root is None:
            _GRAPH_CACHE.clear()
        else:
            _GRAPH_CACHE.pop(str(pkg_root.resolve()), None)


def _mod_name_from_rel(rel: Path) -> tuple[str, bool]:
    parts = list(rel.with_suffix("").parts)
    is_pkg = bool(parts and parts[-1] == "__init__")
    if is_pkg:
        parts = parts[:-1]
    return ("shark_py." + ".".join(parts)) if parts else "shark_py", is_pkg


def _normalize_source_bytes(raw: bytes) -> bytes:
    """Normalize CRLF and stray CR line endings to LF for cross-platform hash parity."""
    if b"\r" not in raw:
        return raw
    return raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _source_file_sha256(raw: bytes) -> str:
    """Return SHA-256 hex digest of LF-normalized Python source bytes."""
    return hashlib.sha256(_normalize_source_bytes(raw)).hexdigest()


def _build_transitive_graph(pkg_root: Path) -> tuple[dict[str, str], dict[str, tuple[Path, str, str]]]:
    pkg_resolved = pkg_root.resolve()
    known_files: dict[str, Path] = {}
    is_pkg_map: dict[str, bool] = {}
    rel_posix_map: dict[str, str] = {}
    rel_dir_map: dict[str, str] = {}
    file_hash: dict[str, str] = {}
    sources: dict[str, bytes] = {}

    for p in sorted(pkg_resolved.rglob("*.py")):
        try:
            rel = p.relative_to(pkg_resolved)
        except ValueError:
            continue
        if "__pycache__" in rel.parts:
            continue
        mod_name, is_pkg = _mod_name_from_rel(rel)
        raw = _normalize_source_bytes(p.read_bytes())
        known_files[mod_name] = p.resolve()
        is_pkg_map[mod_name] = is_pkg
        rel_posix_map[mod_name] = rel.as_posix()
        parent_posix = rel.parent.as_posix()
        rel_dir_map[mod_name] = "." if parent_posix in ("", ".") else parent_posix
        file_hash[mod_name] = hashlib.sha256(raw).hexdigest()
        sources[mod_name] = raw

    deps: dict[str, set[str]] = {m: set() for m in known_files}
    for mod_name, raw in sources.items():
        try:
            tree = ast.parse(raw.decode("utf-8", errors="replace"), filename=rel_posix_map[mod_name])
        except SyntaxError:
            continue
        mod_parts = mod_name.split(".")
        cur_pkg_parts = mod_parts if is_pkg_map[mod_name] else mod_parts[:-1]
        cur_deps = deps[mod_name]

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = alias.name
                    if target in known_files:
                        cur_deps.add(target)
                    elif target.startswith("shark_py."):
                        # Handle importing an attribute or nested prefix if present.
                        parts = target.split(".")
                        for k in range(len(parts) - 1, 0, -1):
                            cand = ".".join(parts[:k])
                            if cand in known_files:
                                cur_deps.add(cand)
                                break
            elif isinstance(node, ast.ImportFrom):
                level = int(node.level or 0)
                if level == 0:
                    base = node.module or ""
                else:
                    drop = level - 1
                    if drop > len(cur_pkg_parts):
                        continue
                    prefix = cur_pkg_parts[: len(cur_pkg_parts) - drop]
                    if node.module:
                        base = ".".join(prefix + node.module.split("."))
                    else:
                        base = ".".join(prefix)
                if not base:
                    continue
                matched_sub = False
                for alias in node.names:
                    if alias.name == "*":
                        if base in known_files:
                            cur_deps.add(base)
                        continue
                    sub_mod = f"{base}.{alias.name}"
                    if sub_mod in known_files:
                        cur_deps.add(sub_mod)
                        matched_sub = True
                    elif base in known_files:
                        cur_deps.add(base)
                if not matched_sub and base in known_files and not node.names:
                    cur_deps.add(base)

    mod_to_hash: dict[str, str] = {}
    file_to_info: dict[str, tuple[Path, str, str]] = {}
    for mod_name in known_files:
        visited: set[str] = {mod_name}
        stack = [mod_name]
        while stack:
            cur = stack.pop()
            for nxt in deps.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        payload = "\n".join(f"{rel_posix_map[d]}:{file_hash[d]}" for d in sorted(visited))
        trans_hash = hashlib.sha256(payload.encode("ascii")).hexdigest()
        mod_to_hash[mod_name] = trans_hash
        file_to_info[str(known_files[mod_name])] = (pkg_resolved, rel_dir_map[mod_name], trans_hash)

    return mod_to_hash, file_to_info


def compute_module_transitive_hashes(
    pkg_root: Path | None = None,
    *,
    force_refresh: bool = False,
) -> dict[str, str]:
    """Return ``{module_name: transitive_sha256}`` for every module under ``shark_py``."""
    root = default_pkg_root() if pkg_root is None else pkg_root.resolve()
    key = str(root)
    if not force_refresh:
        with _GRAPH_LOCK:
            cached = _GRAPH_CACHE.get(key)
            if cached is not None:
                return dict(cached[0])
    built = _build_transitive_graph(root)
    with _GRAPH_LOCK:
        _GRAPH_CACHE[key] = built
    return dict(built[0])


def lookup_shark_file_info(py_file: str | Path, *, force_refresh: bool = False) -> tuple[Path, str, str] | None:
    """Return ``(pkg_root, rel_dir_posix, trans_hash)`` for a ``shark_py`` source file, or None."""
    pkg_root = find_shark_pkg_root(py_file)
    if pkg_root is None:
        return None
    key = str(pkg_root)
    resolved_file = str(Path(py_file).resolve())
    with _GRAPH_LOCK:
        cached = None if force_refresh else _GRAPH_CACHE.get(key)
    if cached is None or resolved_file not in cached[1]:
        built = _build_transitive_graph(pkg_root)
        with _GRAPH_LOCK:
            _GRAPH_CACHE[key] = built
        cached = built
    return cached[1].get(resolved_file)


def expected_nbi_path(
    rel_py_path: str,
    qualname: str,
    *,
    pkg_root: Path | None = None,
    cache_root: Path | None = None,
    opt_profile: str | None = None,
    force_refresh: bool = False,
) -> Path | None:
    """Compute the exact Numba ``.nbi`` cache path for a top-level compiled function."""
    root = default_pkg_root() if pkg_root is None else pkg_root.resolve()
    py_path = (root / rel_py_path).resolve()
    if not py_path.is_file():
        return None
    info = lookup_shark_file_info(py_path, force_refresh=force_refresh)
    if info is None:
        return None
    info_pkg_root, rel_dir, trans_hash = info
    c_root = resolve_cache_root(info_pkg_root) if cache_root is None else cache_root.resolve()
    o_prof = current_opt_profile() if opt_profile is None else opt_profile
    modname = py_path.stem
    fixed_fullname = f"{modname}.{qualname}".replace("<", "").replace(">", "")
    abiflags = getattr(sys, "abiflags", "")
    nbi_name = f"{fixed_fullname}-{trans_hash[:12]}.py{sys.version_info[0]}{sys.version_info[1]}{abiflags}.nbi"
    base_dir = c_root / o_prof if rel_dir == "." else c_root / o_prof / rel_dir
    return base_dir / nbi_name


def default_replay_warm_targets(pkg_root: Path | None = None) -> tuple[tuple[str, str], ...]:
    """Return the active replay ``(rel_py_path, qualname)`` targets for warm-cache checks."""
    root = default_pkg_root() if pkg_root is None else pkg_root.resolve()
    targets: list[tuple[str, str]] = []
    if (root / "shark" / "replay_loop_kernel.py").is_file():
        targets.append(("shark/replay_loop_kernel.py", "step_chunk_njit"))
        targets.append(("shark/otpe.py", "_otpe_cfunc_entry"))
        targets.append(("shark/seated_lying_drift.py", "_sd_cfunc_entry"))
        targets.append(("shark/auto_heading_recovery.py", "_ahr_cfunc_entry"))
        targets.append(("shark/high_disturbance_filter.py", "_k9_cfunc_entry"))
        targets.append(("shark/online_mounting.py", "_om_cfunc_entry"))
        targets.append(("shark/bg_reference_estimator.py", "_bg_ingest_cfunc_entry"))
    else:
        targets.append(("shark/ik_heading_manager.py", "step_chunk_njit"))
    targets.append(("shark/bg_reference_estimator.py", "bgref_solve_window_njit"))
    return tuple(targets)


def is_replay_cache_warm(
    pkg_root: Path | None = None,
    *,
    force_refresh: bool = False,
    extra_targets: Sequence[tuple[str, str]] = (),
    cache_root: Path | None = None,
    opt_profile: str | None = None,
) -> bool:
    """Return True iff every required replay entrypoint has a matching transitive-hash ``.nbi``."""
    root = default_pkg_root() if pkg_root is None else pkg_root.resolve()
    if not root.is_dir():
        return False
    if force_refresh:
        invalidate_graph_cache(root)
    targets = list(default_replay_warm_targets(root))
    targets.extend(extra_targets)
    if not targets:
        return False
    for rel_py, qualname in targets:
        nbi = expected_nbi_path(
            rel_py,
            qualname,
            pkg_root=root,
            cache_root=cache_root,
            opt_profile=opt_profile,
            force_refresh=False,
        )
        if nbi is None or not nbi.is_file():
            return False
        try:
            if nbi.stat().st_size <= 0:
                return False
        except OSError:
            return False
    return True


def prune_cache(
    cache_root: Path | None = None,
    *,
    max_bytes: int = 2 * 1024 * 1024 * 1024,
    pkg_root: Path | None = None,
) -> dict[str, int]:
    """Evict oldest ``.nbi``/``.nbc`` artifact groups until total cache size <= ``max_bytes``."""
    root = resolve_cache_root(pkg_root) if cache_root is None else cache_root.resolve()
    if not root.is_dir():
        return {"groups_removed": 0, "files_removed": 0, "bytes_removed": 0, "bytes_remaining": 0}

    groups: dict[tuple[Path, str], list[Path]] = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf == ".nbi":
            base = p.stem
        elif suf == ".nbc":
            # Pattern: <filename_base>.<number>.nbc
            base = p.stem.rsplit(".", 1)[0]
        else:
            continue
        groups.setdefault((p.parent, base), []).append(p)

    records: list[tuple[float, int, list[Path]]] = []
    total_bytes = 0
    for files in groups.values():
        g_bytes = 0
        newest_ts = 0.0
        for f in files:
            try:
                st = f.stat()
                g_bytes += int(st.st_size)
                ts = max(float(st.st_atime), float(st.st_mtime))
                if ts > newest_ts:
                    newest_ts = ts
            except OSError:
                continue
        total_bytes += g_bytes
        records.append((newest_ts, g_bytes, files))

    records.sort(key=lambda r: r[0])
    groups_removed = 0
    files_removed = 0
    bytes_removed = 0
    for _ts, g_bytes, files in records:
        if total_bytes <= max_bytes:
            break
        removed_any = False
        for f in files:
            try:
                f.unlink()
                files_removed += 1
                removed_any = True
            except OSError:
                continue
        if removed_any:
            groups_removed += 1
            bytes_removed += g_bytes
            total_bytes = max(0, total_bytes - g_bytes)

    return {
        "groups_removed": groups_removed,
        "files_removed": files_removed,
        "bytes_removed": bytes_removed,
        "bytes_remaining": total_bytes,
    }


def _make_locator_class() -> Any:
    global _LOCATOR_CLASS
    if _LOCATOR_CLASS is not None:
        return _LOCATOR_CLASS

    from numba.core import config as _nb_config
    from numba.core.caching import _CacheLocator

    class SharkTransitiveCacheLocator(_CacheLocator):
        """Relocatable, opt-profile-isolated, transitive-AST-hashed Numba cache locator."""

        def __init__(self, py_func: Any, py_file: str, pkg_root: Path, rel_dir: str, trans_hash: str) -> None:
            self._py_file = py_file
            self._lineno = int(py_func.__code__.co_firstlineno)
            self._qualname = str(getattr(py_func, "__qualname__", py_func.__name__))
            self._trans_hash = trans_hash
            c_root = resolve_cache_root(pkg_root, _nb_config.CACHE_DIR)
            o_prof = current_opt_profile(
                _nb_config.OPT,
                _nb_config.LOOP_VECTORIZE,
                _nb_config.SLP_VECTORIZE,
            )
            self._cache_path = str(c_root / o_prof) if rel_dir == "." else str(c_root / o_prof / rel_dir)

        def get_cache_path(self) -> str:
            return self._cache_path

        def get_source_stamp(self) -> str:
            return self._trans_hash

        def get_disambiguator(self) -> str:
            short_h = self._trans_hash[:12]
            if "<locals>" in self._qualname:
                return f"{short_h}-{self._lineno}"
            return short_h

        @classmethod
        def from_function(cls, py_func: Any, py_file: str) -> Any:
            if not py_file or not os.path.exists(py_file):
                return None
            info = lookup_shark_file_info(py_file)
            if info is None:
                return None
            pkg_root, rel_dir, trans_hash = info
            self = cls(py_func, py_file, pkg_root, rel_dir, trans_hash)
            try:
                self.ensure_cache_path()
            except OSError:
                return None
            return self

    SharkTransitiveCacheLocator.__module__ = __name__
    _LOCATOR_CLASS = SharkTransitiveCacheLocator
    return _LOCATOR_CLASS


def __getattr__(name: str) -> Any:
    if name == "SharkTransitiveCacheLocator":
        return _make_locator_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALLOW_ISOLATED_CACHE_ENV",
    "SharkTransitiveCacheLocator",
    "compute_module_transitive_hashes",
    "current_opt_profile",
    "default_pkg_root",
    "default_replay_warm_targets",
    "expected_nbi_path",
    "find_shark_pkg_root",
    "invalidate_graph_cache",
    "is_isolated_cache_allowed",
    "is_replay_cache_warm",
    "lookup_shark_file_info",
    "prune_cache",
    "resolve_cache_root",
    "resolve_host_repo_root",
]
