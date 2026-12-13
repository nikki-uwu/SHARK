"""SHARK Architecture Check CLI (stdlib-only, pure ASCII, alpha/v2 Java-only).

Checks:
  (1) Python AST import cycles across tools/
  (2) Kotlin HotSpot C2 method-size (>= 7,000 / 8,000 B), Ref$* closure-boxing,
      and Android API 26 compliance against SlimeVR-Server (alpha/v2)
  (3) CODE_MAP.md line-anchor freshness (--check-codemap / --update-codemap)
  (4) --json summary and safe --refresh-map <html_path> metadata sync
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

EXTRA_KT_CLASSES = (
    "processor/skeleton/HumanSkeleton.class",
    "processor/skeleton/LegTweaks.class",
    "processor/skeleton/LegTweaksBuffer.class",
    "processor/skeleton/HighRateRecorder.class",
    "trackers/Tracker.class",
    "trackers/TrackerResetsHandler.class",
)
EXTRA_KT_SOURCES = (
    "processor/skeleton/HumanSkeleton.kt",
    "processor/skeleton/LegTweaks.kt",
    "processor/skeleton/LegTweaksBuffer.kt",
    "processor/skeleton/HighRateRecorder.kt",
    "trackers/Tracker.kt",
    "trackers/TrackerResetsHandler.kt",
)
API26_FORBIDDEN = (
    ("java.awt", re.compile(r"\bjava\.awt\b")),
    ("javax.swing", re.compile(r"\bjavax\.swing\b")),
    ("com.sun.jna", re.compile(r"\bcom\.sun\.jna\b")),
    ("com.sun.net.httpserver", re.compile(r"\bcom\.sun\.net\.httpserver\b")),
    ("InputStream.readAllBytes", re.compile(r"\.readAllBytes\s*\(")),
    ("java.util.stream", re.compile(r"\bjava\.util\.stream\b")),
)
KT_DECL_RE = re.compile(
    r"^\s*(?:(?:public|internal|private|sealed|open|abstract|data|enum|final|value|annotation)\s+)*"
    r"(?:class|interface|object)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.M,
)
REF_BOX_PAT = re.compile(r"kotlin/jvm/internal/Ref\$")
CLS_RE = re.compile(r"^(?:public |final |abstract |protected |private )*(?:class|interface|enum)\s+([\w.$]+)")
FILE_RE = re.compile(
    r"`([A-Za-z0-9_./-]+\.(?:kt|java|py|tsx|ts|pro|md|ftl|kts|html))`|"
    r"\[[^\]]+\]\(([A-Za-z0-9_./-]+\.(?:kt|java|py|tsx|ts|pro|md|ftl|kts|html))\)"
)
ANCHOR_RE = re.compile(r"(`[^`]+`(?:\s*/\s*`[^`]+`)*)\s*\(?L(\d+(?:/\d+)*)")
COLON_RE = re.compile(r"`([A-Za-z0-9_./-]+\.(?:kt|java|py|tsx|ts)):(\d+)`")
MAX_CLASSES_PER_JAVAP = 64


def find_roots(shark_ovr: str | None, server_ovr: str | None) -> tuple[Path, Path | None]:
    bases = (Path(__file__).resolve().parent, Path.cwd().resolve())
    shark = (
        Path(shark_ovr).resolve()
        if shark_ovr
        else next(
            (c for b in bases for c in (b, *b.parents) if (c / "tools").is_dir() and (c / "etalon").is_dir()),
            None,
        )
    )
    if not shark:
        raise SystemExit("ERROR: could not locate SHARK repo root (tools/ + etalon/); pass --shark-root")
    scands = [Path(server_ovr)] if server_ovr else [shark.parent / "SlimeVR-Server", shark / "SlimeVR-Server"]
    return shark, next((c.resolve() for c in scands if c.is_dir()), None)


def find_javap(server_root: Path | None, shark_root: Path | None = None) -> str | None:
    cands: list[Path] = []
    if jh := os.environ.get("JAVA_HOME", "").strip():
        cands.extend([Path(jh) / "bin/javap.exe", Path(jh) / "bin/javap"])
    for root in (server_root, shark_root):
        if root and (jdk := root / ".tooling/jdk").is_dir():
            cands.append(jdk / "jdk-17.0.21.1+2/bin/javap.exe")
            for d in sorted(jdk.iterdir(), reverse=True):
                cands.extend([d / "bin/javap.exe", d / "bin/javap"])
        if root and (jdk17 := root / ".tooling/jdk17").is_dir():
            cands.extend([jdk17 / "bin/javap.exe", jdk17 / "bin/javap"])
    return next((str(c) for c in cands if c.is_file()), shutil.which("javap"))


def git_head(repo: Path | None) -> str:
    if repo and repo.is_dir():
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return "unknown"


# --- Check 2: Kotlin HotSpot C2 method-size, Ref$* boxing & Android API 26 scan ---


def _collect_kt_allowed_roots(kt_paths: list[Path]) -> set[str]:
    allowed: set[str] = set()
    for p in kt_paths:
        allowed.add(p.stem)
        allowed.add(p.stem + "Kt")
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in KT_DECL_RE.finditer(text):
            allowed.add(m.group(1))
    return allowed


def _matches_kt_roots(class_filename: str, allowed_roots: set[str]) -> bool:
    if not allowed_roots:
        return True
    stem = class_filename[:-6] if class_filename.endswith(".class") else class_filename
    root = stem.split("$", 1)[0]
    return root in allowed_roots


def _scan_api26(server_root: Path | None, kt_paths: list[Path]) -> tuple[int, list[str]]:
    if not server_root:
        return 0, []
    src_files = list(kt_paths)
    trk_base = server_root / "server/core/src/main/java/dev/slimevr/tracking"
    for rel in EXTRA_KT_SOURCES:
        p = trk_base / rel
        if p.is_file():
            src_files.append(p)
    hits: list[str] = []
    for p in src_files:
        for ln_no, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for label, pat in API26_FORBIDDEN:
                if pat.search(ln):
                    hits.append(f"{p.name}:{ln_no} [{label}]")
    return len(src_files), hits


def _run_javap_chunk(
    javap: str,
    targets: list[str],
    cp_jar: str | None = None,
) -> tuple[list[tuple[int, str, str]], list[tuple[int, str, str]], list[str]]:
    methods: list[tuple[int, str, str]] = []
    ref_boxes: list[tuple[int, str, str]] = []
    errors: list[str] = []
    for i in range(0, len(targets), MAX_CLASSES_PER_JAVAP):
        batch = targets[i : i + MAX_CLASSES_PER_JAVAP]
        cmd = [javap, "-p", "-c"]
        if cp_jar:
            cmd.extend(["-cp", cp_jar])
        cmd.extend(batch)
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            err_lines = (proc.stderr or proc.stdout or "").strip().splitlines()
            first_err = err_lines[0] if err_lines else "no stderr"
            errors.append(
                f"javap exited rc={proc.returncode} on {len(batch)} class(es) starting with {batch[0]}: {first_err}"
            )
            continue
        cur_cls, cur_meth, max_off, ref_cnt = "", "", -1, 0
        for ln in proc.stdout.splitlines():
            if ln.startswith("    "):
                if not ln.startswith("         "):
                    s = ln.lstrip()
                    c = s.find(": ")
                    if c > 0 and s[:c].isdigit() and c + 2 < len(s) and "a" <= s[c + 2] <= "z":
                        max_off = max(max_off, int(s[:c]))
                        if REF_BOX_PAT.search(s):
                            ref_cnt += 1
            elif ln.startswith("  ") and "(" in ln and ln.rstrip().endswith(";"):
                if cur_meth and max_off >= 0:
                    methods.append((max_off, cur_cls, cur_meth))
                    if ref_cnt > 0:
                        ref_boxes.append((ref_cnt, cur_cls, cur_meth))
                cur_meth, max_off, ref_cnt = ln.strip().split("(")[0].split()[-1], -1, 0
            elif ("class " in ln or "interface " in ln or "enum " in ln) and (mc := CLS_RE.match(ln)):
                if cur_meth and max_off >= 0:
                    methods.append((max_off, cur_cls, cur_meth))
                    if ref_cnt > 0:
                        ref_boxes.append((ref_cnt, cur_cls, cur_meth))
                cur_cls, cur_meth, max_off, ref_cnt = mc.group(1).rsplit(".", 1)[-1], "", -1, 0
        if cur_meth and max_off >= 0:
            methods.append((max_off, cur_cls, cur_meth))
            if ref_cnt > 0:
                ref_boxes.append((ref_cnt, cur_cls, cur_meth))
    return methods, ref_boxes, errors


def start_kotlin_scan(shark_root: Path, server_root: Path | None) -> dict[str, Any]:
    kt_dir = (server_root / "server/core/src/main/java/dev/slimevr/tracking/processor/ik") if server_root else None
    kt_paths = sorted(kt_dir.rglob("*.kt")) if kt_dir and kt_dir.is_dir() else []
    kt_loc = sum(p.read_bytes().count(b"\n") + 1 for p in kt_paths)
    allowed_roots = _collect_kt_allowed_roots(kt_paths)
    api26_files, api26_hits = _scan_api26(server_root, kt_paths)

    meta: dict[str, Any] = {
        "kt_files": len(kt_paths),
        "kt_loc": kt_loc,
        "total_classes": 0,
        "scanned_classes": 0,
        "stale_filtered": 0,
        "class_source": None,
        "api26_files": api26_files,
        "api26_hits": api26_hits,
    }

    jar_cands = []
    if server_root:
        jar_cands.append(server_root / "dist/slimevr.jar")
    jar_cands.append(shark_root / "dist/slimevr.jar")
    jar_path = next((p for p in jar_cands if p.is_file()), None)

    cls_root = (server_root / "server/core/build/classes/kotlin/main/dev/slimevr/tracking") if server_root else None
    raw_ik_cls = sorted((cls_root / "processor/ik").rglob("*.class")) if cls_root and (cls_root / "processor/ik").is_dir() else []
    matched_ik_cls = [c for c in raw_ik_cls if _matches_kt_roots(c.name, allowed_roots)]
    stale_cls_count = len(raw_ik_cls) - len(matched_ik_cls)
    extra_cls = [cls_root / rel for rel in EXTRA_KT_CLASSES if cls_root and (cls_root / rel).is_file()]
    build_cls = matched_ik_cls + extra_cls

    jar_mtime = jar_path.stat().st_mtime if jar_path else -1.0
    build_mtime = max((c.stat().st_mtime for c in build_cls), default=-1.0)
    use_build = bool(build_cls) and (jar_path is None or build_mtime > jar_mtime)

    jar_ik_cand: list[tuple[int, str]] = []
    jar_extra_cand: list[tuple[int, str]] = []
    jar_stale_filtered = 0
    if jar_path is not None:
        extra_set = {f"dev/slimevr/tracking/{rel}" for rel in EXTRA_KT_CLASSES}
        with zipfile.ZipFile(jar_path) as zf:
            for info in zf.infolist():
                fn = info.filename
                if fn.startswith("dev/slimevr/tracking/processor/ik/") and fn.endswith(".class"):
                    if _matches_kt_roots(fn.rsplit("/", 1)[-1], allowed_roots):
                        jar_ik_cand.append((info.file_size, fn[:-6].replace("/", ".")))
                    else:
                        jar_stale_filtered += 1
                elif fn in extra_set:
                    jar_extra_cand.append((info.file_size, fn[:-6].replace("/", ".")))

    if use_build and jar_path is not None and len(matched_ik_cls) < len(jar_ik_cand):
        use_build = False
        meta["partial_build_fallback"] = (
            f"build/classes had {len(matched_ik_cls)}/{len(jar_ik_cand)} matched ik classes; preferred {jar_path.name}"
        )

    cand: list[tuple[int, str]] = []
    cp_jar: str | None = None
    if use_build:
        meta["class_source"] = "build/classes"
        meta["stale_filtered"] = stale_cls_count
        cand = sorted(((c.stat().st_size, str(c)) for c in build_cls), reverse=True)
    elif jar_path is not None:
        meta["class_source"] = jar_path.name
        meta["stale_filtered"] = jar_stale_filtered
        cp_jar = str(jar_path)
        cand = sorted(jar_ik_cand + jar_extra_cand, reverse=True)
    elif build_cls:
        meta["class_source"] = "build/classes"
        meta["stale_filtered"] = stale_cls_count
        cand = sorted(((c.stat().st_size, str(c)) for c in build_cls), reverse=True)
    else:
        reason = "SKIPPED: SlimeVR-Server root and dist/slimevr.jar not found" if not server_root else "SKIPPED: classes and dist/slimevr.jar not found"
        return {**meta, "skip": reason}

    javap = find_javap(server_root, shark_root)
    if not javap:
        return {**meta, "total_classes": len(cand), "skip": "SKIPPED: javap not found"}

    n_w = min(4, max(1, len(cand)))
    bins: list[list[str]] = [[] for _ in range(n_w)]
    loads = [0] * n_w
    for sz, tgt in cand:
        k = min(range(n_w), key=loads.__getitem__)
        bins[k].append(tgt)
        loads[k] += sz
    pool = cf.ThreadPoolExecutor(max_workers=n_w)
    return {
        **meta,
        "skip": None,
        "total_classes": len(cand),
        "scanned_classes": len(cand),
        "pool": pool,
        "futs": [pool.submit(_run_javap_chunk, javap, b, cp_jar) for b in bins if b],
    }


def finish_kotlin_scan(job: dict[str, Any], warn_bytes: int, fail_bytes: int) -> dict[str, Any]:
    api26_hits = list(job.get("api26_hits") or [])
    base_meta = {
        "kt_files": job["kt_files"],
        "kt_loc": job["kt_loc"],
        "class_source": job.get("class_source"),
        "partial_build_fallback": job.get("partial_build_fallback"),
        "stale_filtered": job.get("stale_filtered", 0),
        "total_classes": job["total_classes"],
        "api26_files": job.get("api26_files", 0),
        "api26_hits": api26_hits,
    }
    if job.get("skip"):
        status = "FAIL" if api26_hits else "SKIPPED"
        return {
            **base_meta,
            "status": status,
            "reason": job["skip"],
            "scanned_classes": 0,
            "method_count": 0,
            "warn_bytes": warn_bytes,
            "fail_bytes": fail_bytes,
            "warn": [],
            "fail": [],
            "ref_boxes": [],
            "javap_errors": [],
            "top5": [],
        }
    methods: list[tuple[int, str, str]] = []
    ref_boxes: list[tuple[int, str, str]] = []
    javap_errors: list[str] = []
    try:
        for f in job["futs"]:
            ms, rbs, errs = f.result()
            methods.extend(ms)
            ref_boxes.extend(rbs)
            javap_errors.extend(errs)
    finally:
        job["pool"].shutdown(wait=False)
    if job["scanned_classes"] > 0 and len(methods) == 0:
        javap_errors.append(
            f"javap parsed 0 methods across {job['scanned_classes']} scanned classes"
        )
    methods.sort(reverse=True)
    ref_boxes.sort(reverse=True)
    fmt_m = lambda m: {"method": f"{m[1]}.{m[2]}", "bytes": m[0]}
    fmt_r = lambda r: {"method": f"{r[1]}.{r[2]}", "ref_ops": r[0]}
    fails = [fmt_m(m) for m in methods if m[0] >= fail_bytes]
    warns = [fmt_m(m) for m in methods if warn_bytes <= m[0] < fail_bytes]
    rbox_list = [fmt_r(r) for r in ref_boxes]
    if fails or api26_hits or javap_errors:
        status = "FAIL"
    elif warns or rbox_list:
        status = "WARN"
    else:
        status = "PASS"
    return {
        **base_meta,
        "status": status,
        "scanned_classes": job["scanned_classes"],
        "method_count": len(methods),
        "warn_bytes": warn_bytes,
        "fail_bytes": fail_bytes,
        "fail": fails,
        "warn": warns,
        "ref_boxes": rbox_list,
        "javap_errors": javap_errors,
        "top5": [fmt_m(m) for m in methods[:5]],
    }


# --- Check 1: Python AST inventory & circular-import check for tools/ ---


def scan_tools_python_ast(shark_root: Path) -> dict[str, Any]:
    tools_root = shark_root / "tools"
    files = sorted(
        p
        for p in tools_root.rglob("*.py")
        if "tests" not in p.relative_to(tools_root).parts
        and "__pycache__" not in p.parts
        and not p.name.startswith("test_")
    )
    mod_to_rel: dict[str, str] = {}
    bare_to_mod: dict[str, str] = {}
    for p in files:
        rel = p.relative_to(tools_root).as_posix()
        mod = "tools" if rel == "__init__.py" else "tools." + (rel[:-12] if rel.endswith("/__init__.py") else rel[:-3]).replace("/", ".")
        mod_to_rel[mod] = rel
        if "/" not in rel and rel != "__init__.py":
            bare_to_mod[rel[:-3]] = mod

    mod_set = set(mod_to_rel)
    tot_loc = 0
    ast_edges: dict[str, set[str]] = defaultdict(set)
    edge_meta: dict[tuple[str, str], dict[str, Any]] = {}

    def resolve_mod(raw: str, sym: str | None) -> str | None:
        candidates = []
        if sym:
            candidates.append(f"{raw}.{sym}" if raw else sym)
        if raw:
            candidates.append(raw)
        for cand in candidates:
            cur = cand
            while cur:
                if cur in mod_set:
                    return cur
                if cur in bare_to_mod:
                    return bare_to_mod[cur]
                if f"tools.{cur}" in mod_set:
                    return f"tools.{cur}"
                cur = cur.rsplit(".", 1)[0] if "." in cur else ""
        return None

    for mod, rel in sorted(mod_to_rel.items()):
        text = (tools_root / rel).read_text(encoding="utf-8")
        tot_loc += text.count("\n") + (1 if text and not text.endswith("\n") else 0)
        tree = ast.parse(text, filename=rel)

        def rec_edge(tgt: str | None, ln: int, deferred: bool) -> None:
            if tgt and tgt != mod:
                ast_edges[mod].add(tgt)
                em = edge_meta.setdefault((mod, tgt), {"static": False, "deferred": False, "lines": set()})
                em["deferred" if deferred else "static"] = True
                em["lines"].add(ln)

        def walk_stmts(stmts: list[ast.stmt], deferred: bool) -> None:
            for ch in stmts:
                if isinstance(ch, ast.Import):
                    for al in ch.names:
                        rec_edge(resolve_mod(al.name, None), ch.lineno, deferred)
                elif isinstance(ch, ast.ImportFrom):
                    src = ch.module or ""
                    if ch.level > 0:
                        parts = mod.split(".")[:-1] if not rel.endswith("__init__.py") else mod.split(".")
                        src = ".".join(parts[: max(1, len(parts) - (ch.level - 1))] + ([src] if src else []))
                    for al in ch.names:
                        rec_edge(resolve_mod(src, al.name), ch.lineno, deferred)
                else:
                    is_tc = isinstance(ch, ast.If) and (
                        getattr(ch.test, "id", "") == "TYPE_CHECKING"
                        or getattr(ch.test, "attr", "") == "TYPE_CHECKING"
                    )
                    nd = deferred or is_tc or isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef))
                    for sub in (getattr(ch, a, None) for a in ("body", "orelse", "finalbody")):
                        if sub:
                            walk_stmts(sub, nd)
                    for h in getattr(ch, "handlers", ()):
                        walk_stmts(h.body, nd)

        walk_stmts(tree.body, False)

    for em in edge_meta.values():
        em["lines"] = sorted(em["lines"])
    return {
        "files": len(files),
        "loc": tot_loc,
        "modules": sorted(mod_set),
        "ast_edges": ast_edges,
        "edge_meta": edge_meta,
    }


def find_cycles(adj: dict[str, set[str]], edge_meta: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    cnt, stack, on_st, idx_m, low, sccs = [0], [], set(), {}, {}, []

    def sc(v: str) -> None:
        idx_m[v] = low[v] = cnt[0]
        cnt[0] += 1
        stack.append(v)
        on_st.add(v)
        for w in sorted(adj.get(v, ())):
            if w not in idx_m:
                sc(w)
                low[v] = min(low[v], low[w])
            elif w in on_st:
                low[v] = min(low[v], idx_m[w])
        if low[v] == idx_m[v]:
            comp = []
            while (w := stack.pop()) != v:
                on_st.remove(w)
                comp.append(w)
            on_st.remove(v)
            comp.append(v)
            if len(comp) > 1 or v in adj.get(v, ()):
                sccs.append(sorted(comp))

    for n in sorted(set(adj) | {v for vs in adj.values() for v in vs}):
        if n not in idx_m:
            sc(n)
    raw_cycles: list[list[str]] = []
    for comp in sccs:
        for i, start in enumerate(comp):
            allowed, path, seen = set(comp[i:]), [start], {start}

            def dfs(u: str) -> None:
                for w in (sorted(adj.get(u, ())) if len(raw_cycles) < 64 else ()):
                    if w == start:
                        raw_cycles.append(path + [start])
                    elif w in allowed and w not in seen:
                        seen.add(w)
                        path.append(w)
                        dfs(w)
                        path.pop()
                        seen.remove(w)

            dfs(start)
    raw_cycles.sort(key=lambda c: (len(c), c))
    cycles_out, def_edges, static_n = [], set(), 0
    for cyc in raw_cycles:
        ekinds = []
        for u, v in zip(cyc, cyc[1:]):
            em = edge_meta.get((u, v))
            kind = "static" if (not em or em["static"]) else "deferred"
            ekinds.append({"from": u, "to": v, "kind": kind, "lines": em["lines"] if em else []})
            if kind == "deferred":
                def_edges.add((u, v))
        all_st = all(e["kind"] == "static" for e in ekinds)
        static_n += int(all_st)
        cycles_out.append({
            "nodes": cyc,
            "short": " -> ".join(n.rsplit(".", 1)[-1] for n in cyc),
            "all_static": all_st,
            "edges": ekinds,
        })
    feedback = [
        {"from": u.rsplit(".", 1)[-1], "to": v.rsplit(".", 1)[-1], "lines": edge_meta.get((u, v), {}).get("lines", [])}
        for u, v in sorted(def_edges)
    ]
    return {
        "status": "FAIL" if static_n else ("WARN" if cycles_out else "PASS"),
        "scc_count": len(sccs),
        "sccs": sccs,
        "elementary_cycle_count": len(cycles_out),
        "static_cycle_count": static_n,
        "deferred_feedback_edges": feedback,
        "cycles": cycles_out,
    }


# --- Check 3: CODE_MAP.md anchor freshness & safe --update-codemap ---


def _find_sym(flines: list[str], raw_sym: str, orig: int) -> tuple[str, int | None, str]:
    s = re.sub(r"^(?:internal|abstract|data|open|sealed|public|private)?\s*(?:class|object|enum|interface|fun|val|var)\s+", "", raw_sym.strip())
    sym = re.sub(r"@\w+\s*", "", s).strip().split("=")[0].split("(")[0].strip().split()[-1] if s.strip() else ""
    if not sym or len(sym) < 3 or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", sym):
        return ("oob" if orig > len(flines) else "fresh", orig if orig <= len(flines) else None, sym)
    pat = re.compile(r"\b" + re.escape(sym) + r"\b")
    for ln in range(max(1, orig - 5), min(len(flines), orig + 5) + 1):
        if sym in flines[ln - 1] and pat.search(flines[ln - 1]):
            return ("fresh", ln, sym)
    def_pat = re.compile(
        r"\b(?:def|class|object|fun|val|var|const|interface|enum|function|export)\b[^\n]*\b"
        + re.escape(sym)
        + r"\b|^\s*"
        + re.escape(sym)
        + r"\s*[:=]"
    )
    cands = [(i + 1, t) for i, t in enumerate(flines) if sym in t]
    hits = [i for i, t in cands if def_pat.search(t)] or [i for i, t in cands if pat.search(t)]
    return ("drifted", min(hits, key=lambda x: abs(x - orig)), sym) if hits else ("missing", None, sym)


def check_codemap(shark_root: Path, server_root: Path | None, cm_path: Path, update: bool = False) -> dict[str, Any]:
    if not cm_path.is_file():
        return {"status": "SKIPPED", "reason": f"CODE_MAP not found: {cm_path}"}
    core_base = (server_root / "server/core/src/main/java/dev/slimevr/tracking/processor") if server_root else None
    fcache: dict[Path, list[str]] = {}
    resolve_p = lambda rel, sec: next(
        (
            (b / rel).resolve()
            for b in (
                [core_base, server_root, shark_root]
                if "Core Kotlin" in sec
                else ([server_root, core_base, shark_root] if "Desktop" in sec else [shark_root, server_root, core_base])
            )
            if b and (b / rel).resolve().is_file()
        ),
        None,
    )
    get_lines = lambda p: fcache.setdefault(p, p.read_text(encoding="utf-8", errors="replace").splitlines())
    section, fresh, drifted, missing, file_missing, updated = "", 0, 0, 0, 0, 0
    drift_list, miss_list, out_lines = [], [], []
    for ln_idx, raw_ln in enumerate(cm_path.read_text(encoding="utf-8").splitlines(keepends=True), 1):
        ln, eol = raw_ln.rstrip("\r\n"), raw_ln[len(raw_ln.rstrip("\r\n")) :]
        if ln.startswith("## "):
            section = ln
            out_lines.append(raw_ln)
            continue
        fspans = []
        for fm in FILE_RE.finditer(ln):
            if rp := resolve_p(fm.group(1) or fm.group(2), section):
                fspans.append((fm.start(), rp))
            elif fm.start() < 6:
                file_missing += 1
        edits, all_f = [], [p for _, p in fspans]
        for am in (ANCHOR_RE.finditer(ln) if fspans else ()):
            active = next((p for pos, p in reversed(fspans) if pos < am.start()), all_f[0])
            syms, lnums = re.findall(r"`([^`]+)`", am.group(1)), [int(x) for x in am.group(2).split("/")]
            if len(syms) == 1 and "/" in syms[0] and len(lnums) > 1:
                syms = syms[0].split("/")
            if len(syms) != len(lnums):
                continue
            new_lnums, changed = list(lnums), False
            for k, (sr, lnum) in enumerate(zip(syms, lnums)):
                st, tln, sym = _find_sym(get_lines(active), sr, lnum)
                used = active
                if st == "missing" and len(all_f) > 1 and (
                    alt_hit := next(
                        ((r[0], r[1], alt) for alt in all_f if alt != active if (r := _find_sym(get_lines(alt), sr, lnum))[0] != "missing"),
                        None,
                    )
                ):
                    st, tln, used = alt_hit
                if st == "fresh":
                    fresh += 1
                elif st == "drifted" and tln is not None:
                    drifted += 1
                    new_lnums[k], changed = tln, True
                    drift_list.append({"file": used.name, "sym": sym, "old": lnum, "new": tln, "codemap_line": ln_idx})
                else:
                    missing += 1
                    miss_list.append({"file": used.name, "sym": sym, "line": lnum, "codemap_line": ln_idx})
            if update and changed:
                edits.append((am.start(2), am.end(2), "/".join(map(str, new_lnums))))
                updated += sum(a != b for a, b in zip(lnums, new_lnums))
        for cm in COLON_RE.finditer(ln):
            if rp := (resolve_p(cm.group(1), section) or next((p for _, p in fspans if p.name == Path(cm.group(1)).name), None)):
                if 1 <= int(cm.group(2)) <= len(get_lines(rp)):
                    fresh += 1
                else:
                    missing += 1
                    miss_list.append({"file": rp.name, "sym": "(oob)", "line": int(cm.group(2)), "codemap_line": ln_idx})
        for s, e, rep in (sorted(edits, reverse=True) if update else ()):
            ln = ln[:s] + rep + ln[e:]
        out_lines.append((ln + eol) if (update and edits) else raw_ln)
    if update and updated:
        cm_path.write_text("".join(out_lines), encoding="utf-8")
    return {
        "status": "FAIL" if file_missing else ("WARN" if (drifted or missing) else "PASS"),
        "path": str(cm_path),
        "checked": fresh + drifted + missing,
        "fresh": fresh,
        "drifted": drifted,
        "missing": missing,
        "file_missing": file_missing,
        "updated": updated,
        "drifted_samples": drift_list[:20],
        "missing_samples": miss_list[:20],
    }


# --- Check 4: Safe --refresh-map HTML metadata sync & CLI ---


def refresh_map(html_path: Path, report: dict[str, Any], shark_root: Path, server_root: Path | None) -> dict[str, Any]:
    if not html_path.is_file():
        return {"status": "ERROR", "reason": f"map html not found: {html_path}"}
    txt = html_path.read_text(encoding="utf-8")
    m = re.search(r"(var DATA\s*=\s*)(\{.*?\})(;\s*\r?\n)", txt)
    if not m:
        return {"status": "ERROR", "reason": "var DATA = {...}; block not found"}
    data = json.loads(m.group(2))
    py, kt, cyc = report["python_tools"], report["kotlin_c2"], report["cycles"]
    meta = data.setdefault("meta", {})
    meta.update({
        "shark_head": git_head(shark_root),
        "server_head": git_head(server_root),
        "tools_files": py["files"],
        "tools_loc": py["loc"],
        "tools_edges": py["edge_count"],
        "tools_cycles": len(cyc["deferred_feedback_edges"]) or cyc["elementary_cycle_count"],
        "kt_files": kt.get("kt_files", meta.get("kt_files", 0)),
        "kt_loc": kt.get("kt_loc", meta.get("kt_loc", 0)),
        "kt_ref_boxes": len(kt.get("ref_boxes") or ()),
        "kt_api26_hits": len(kt.get("api26_hits") or ()),
    })
    html_path.write_text(
        txt[: m.start(2)] + json.dumps(data, separators=(",", ":"), ensure_ascii=True) + txt[m.end(2) :],
        encoding="utf-8",
    )
    return {"status": "UPDATED", "path": str(html_path), "meta": meta}


def print_human(r: dict[str, Any]) -> None:
    py, cyc, kt = r["python_tools"], r["cycles"], r["kotlin_c2"]
    print(f"=== SHARK Architecture Check ({r['elapsed_s']:.3f}s) ===")
    print(f"[1] Python tools/ Graph ({py['engine']}): {py['files']} files, {py['loc']} LOC, {py['edge_count']} edges -> {cyc['status']}")
    print(
        f"    Cycles: {cyc['scc_count']} SCC, {cyc['elementary_cycle_count']} elementary "
        f"({cyc['static_cycle_count']} static, {len(cyc['deferred_feedback_edges'])} deferred back-edges)"
    )
    for fe in cyc["deferred_feedback_edges"]:
        print(f"      - deferred: {fe['from']} -> {fe['to']} (L{','.join(map(str, fe['lines']))})")
    for c in cyc["cycles"][:5]:
        print(f"      * [{'STATIC' if c['all_static'] else 'deferred'}] {c['short']}")

    if kt["status"] == "SKIPPED":
        print(f"[2] Kotlin C2 / Ref$ / API 26: {kt['reason']} (ik/*.kt={kt['kt_files']}, {kt['kt_loc']} LOC)")
    else:
        src = kt.get("class_source") or "unknown"
        stale = f", stale_filtered={kt['stale_filtered']}" if kt.get("stale_filtered") else ""
        print(
            f"[2] Kotlin C2 / Ref$ / API 26 ({src}{stale}): "
            f"{kt['kt_files']} ik/*.kt ({kt['kt_loc']} LOC), "
            f"{kt['scanned_classes']}/{kt['total_classes']} classes "
            f"(warn>={kt['warn_bytes']}B, fail>={kt['fail_bytes']}B), "
            f"Ref$={len(kt['ref_boxes'])}, API26={len(kt['api26_hits'])} -> {kt['status']}"
        )
        for tag, items in (("FAIL", kt["fail"]), ("WARN", kt["warn"])):
            for x in items:
                print(f"      {tag}: {x['method']} ({x['bytes']} B)")
        for x in kt["ref_boxes"][:10]:
            print(f"      REF$: {x['method']} ({x['ref_ops']} Ref$ ops)")
        for h in kt["api26_hits"][:10]:
            print(f"      API26: {h}")
        if kt.get("partial_build_fallback"):
            print(f"      NOTE: {kt['partial_build_fallback']}")
        for je in (kt.get("javap_errors") or ())[:10]:
            print(f"      JAVAP_ERR: {je}")
        if kt["top5"]:
            print("      Top-5:", ", ".join(f"{x['method']}={x['bytes']}B" for x in kt["top5"]))

    if cm := r.get("codemap"):
        if cm["status"] == "SKIPPED":
            print(f"[3] CODE_MAP: {cm['reason']}")
        else:
            upd = f", {cm['updated']} updated" if cm["updated"] else ""
            print(f"[3] CODE_MAP: {cm['checked']} anchors -> {cm['fresh']} fresh, {cm['drifted']} drifted, {cm['missing']} missing{upd} [{cm['status']}]")
            for d in cm["drifted_samples"][:5]:
                print(f"      drift: {d['file']} {d['sym']} L{d['old']} -> L{d['new']}")
    if mr := r.get("map_refresh"):
        print(f"[4] Map Refresh: {mr['status']} ({mr.get('path') or mr.get('reason')})")


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="SHARK fast architecture check CLI (alpha/v2 Java-only)")
    for flag, kw in (
        ("--shark-root", {}),
        ("--server-root", {}),
        ("--no-grimp", {"action": "store_true", "help": "Compat no-op (stdlib AST is always used)."}),
        ("--warn-bytes", {"type": int, "default": 7000}),
        ("--fail-bytes", {"type": int, "default": 8000}),
        ("--check-codemap", {"action": "store_true"}),
        ("--codemap-path", {}),
        ("--update-codemap", {"action": "store_true"}),
        ("--refresh-map", {"nargs": "?", "const": "__DEFAULT__"}),
        ("--json", {"action": "store_true"}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    shark_root, server_root = find_roots(args.shark_root, args.server_root)
    kt_job = start_kotlin_scan(shark_root, server_root)
    ast_info = scan_tools_python_ast(shark_root)
    adj = ast_info["ast_edges"]
    cycles = find_cycles(adj, ast_info["edge_meta"])
    kotlin_c2 = finish_kotlin_scan(kt_job, args.warn_bytes, args.fail_bytes)
    report: dict[str, Any] = {
        "shark_root": str(shark_root),
        "server_root": str(server_root) if server_root else None,
        "python_tools": {
            "engine": "ast",
            "files": ast_info["files"],
            "loc": ast_info["loc"],
            "edge_count": sum(len(v) for v in adj.values()),
        },
        "cycles": cycles,
        "kotlin_c2": kotlin_c2,
    }
    if args.check_codemap or args.update_codemap:
        cm_path = Path(args.codemap_path).resolve() if args.codemap_path else (shark_root / "CODE_MAP.md")
        report["codemap"] = check_codemap(shark_root, server_root, cm_path, update=args.update_codemap)
    if args.refresh_map:
        map_p = (
            Path(shark_root, "to_" + "delete", "architecture_map_audit", "shark_architecture_map.html")
            if args.refresh_map == "__DEFAULT__"
            else Path(args.refresh_map).resolve()
        )
        report["map_refresh"] = refresh_map(map_p, report, shark_root, server_root)
    report["elapsed_s"] = round(time.perf_counter() - t0, 4)
    print(json.dumps(report, indent=2)) if args.json else print_human(report)
    bad = (
        any(x == "FAIL" for x in (cycles["status"], kotlin_c2["status"], report.get("codemap", {}).get("status")))
        or report.get("map_refresh", {}).get("status") == "ERROR"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
