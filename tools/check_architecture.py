"""SHARK Architecture Check CLI (stdlib-only, optional grimp, pure ASCII).

Checks: (1) Python import cycles (grimp or stdlib AST), (2) @cfunc seam boundary,
(3) Kotlin HotSpot C2 method-size warning via javap, (4) CODE_MAP.md freshness,
(5) --json summary and safe --refresh-map <html_path> metadata sync.
"""
from __future__ import annotations

import argparse, ast, concurrent.futures as cf, json, os, re, shutil, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
from typing import Any

SEAM_MODULES = {"otpe": "SEAM_OTPE", "seated_lying_drift": "SEAM_SD", "auto_heading_recovery": "SEAM_AHR", "high_disturbance_filter": "SEAM_K9", "online_mounting": "SEAM_OM", "bg_reference_estimator": "SEAM_BG_INGEST"}
EXTRA_KT_CLASSES = ("processor/skeleton/HumanSkeleton.class", "processor/skeleton/LegTweaks.class", "processor/skeleton/LegTweaksBuffer.class", "processor/skeleton/HighRateRecorder.class", "trackers/Tracker.class", "trackers/TrackerResetsHandler.class")
CLS_RE = re.compile(r"^(?:public |final |abstract |protected |private )*(?:class|interface|enum)\s+([\w.$]+)")
FILE_RE = re.compile(r"`([A-Za-z0-9_./-]+\.(?:kt|java|py|tsx|ts|pro|md|ftl|kts|html))`|\[[^\]]+\]\(([A-Za-z0-9_./-]+\.(?:kt|java|py|tsx|ts|pro|md|ftl|kts|html))\)")
ANCHOR_RE = re.compile(r"(`[^`]+`(?:\s*/\s*`[^`]+`)*)\s*\(?L(\d+(?:/\d+)*)")
COLON_RE = re.compile(r"`([A-Za-z0-9_./-]+\.(?:kt|java|py|tsx|ts)):(\d+)`")
NJIT_DECS = {"njit", "_njit", "cached_njit", "jit", "register_jitable"}

def find_roots(shark_ovr: str | None, server_ovr: str | None) -> tuple[Path, Path | None]:
    bases = (Path(__file__).resolve().parent, Path.cwd().resolve())
    shark = Path(shark_ovr).resolve() if shark_ovr else next((c for b in bases for c in (b, *b.parents) if (c / "shark_py").is_dir()), None)
    if not shark:
        raise SystemExit("ERROR: could not locate shark_py/ root; pass --shark-root")
    scands = [Path(server_ovr)] if server_ovr else [shark.parent / "SlimeVR-Server", shark / "SlimeVR-Server"]
    return shark, next((c.resolve() for c in scands if c.is_dir()), None)

def find_javap(server_root: Path | None) -> str | None:
    cands: list[Path] = []
    if jh := os.environ.get("JAVA_HOME", "").strip():
        cands.extend([Path(jh) / "bin/javap.exe", Path(jh) / "bin/javap"])
    if server_root and (jdk := server_root / ".tooling/jdk").is_dir():
        cands.append(jdk / "jdk-17.0.21.1+2/bin/javap.exe")
        for d in sorted(jdk.iterdir(), reverse=True):
            cands.extend([d / "bin/javap.exe", d / "bin/javap"])
    return next((str(c) for c in cands if c.is_file()), shutil.which("javap"))

def git_head(repo: Path | None) -> str:
    if repo and repo.is_dir():
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return "unknown"


# --- Check 3: Kotlin HotSpot C2 method-size scan (LPT chunks overlapped with AST) ---

def _run_javap_chunk(javap: str, paths: list[Path]) -> list[tuple[int, str, str]]:
    proc = subprocess.run([javap, "-p", "-c", *(str(p) for p in paths)], capture_output=True, text=True)
    out, cur_cls, cur_meth, max_off = [], "", "", -1
    for ln in (proc.stdout.splitlines() if proc.returncode == 0 else ()):
        if ln.startswith("    "):
            if not ln.startswith("         "):
                s = ln.lstrip()
                c = s.find(": ")
                if c > 0 and s[:c].isdigit() and c + 2 < len(s) and "a" <= s[c + 2] <= "z":
                    max_off = max(max_off, int(s[:c]))
        elif ln.startswith("  ") and "(" in ln and ln.rstrip().endswith(";"):
            if cur_meth and max_off >= 0:
                out.append((max_off, cur_cls, cur_meth))
            cur_meth, max_off = ln.strip().split("(")[0].split()[-1], -1
        elif ("class " in ln or "interface " in ln or "enum " in ln) and (mc := CLS_RE.match(ln)):
            if cur_meth and max_off >= 0:
                out.append((max_off, cur_cls, cur_meth))
            cur_cls, cur_meth, max_off = mc.group(1).rsplit(".", 1)[-1], "", -1
    if cur_meth and max_off >= 0:
        out.append((max_off, cur_cls, cur_meth))
    return out


def start_kotlin_scan(server_root: Path | None, warn_bytes: int) -> dict[str, Any]:
    kt_dir = (server_root / "server/core/src/main/java/dev/slimevr/tracking/processor/ik") if server_root else None
    kt_paths = list(kt_dir.rglob("*.kt")) if kt_dir and kt_dir.is_dir() else []
    meta: dict[str, Any] = {"kt_files": len(kt_paths), "kt_loc": sum(p.read_bytes().count(b"\n") + 1 for p in kt_paths), "total_classes": 0, "scanned_classes": 0}
    if not server_root:
        return {**meta, "skip": "SKIPPED: SlimeVR-Server root not found"}
    cls_root = server_root / "server/core/build/classes/kotlin/main/dev/slimevr/tracking"
    all_cls = sorted((cls_root / "processor/ik").rglob("*.class")) if (cls_root / "processor/ik").is_dir() else []
    all_cls.extend(cls_root / rel for rel in EXTRA_KT_CLASSES if (cls_root / rel).is_file())
    if not all_cls:
        return {**meta, "skip": "SKIPPED: classes not built"}
    javap = find_javap(server_root)
    if not javap:
        return {**meta, "total_classes": len(all_cls), "skip": "SKIPPED: javap not found"}
    cand = sorted(((c.stat().st_size, c) for c in all_cls if c.stat().st_size >= min(warn_bytes, 7000)), reverse=True)
    n_w = min(4, max(1, len(cand)))
    bins, loads = [[] for _ in range(n_w)], [0] * n_w
    for sz, c in cand:
        k = min(range(n_w), key=loads.__getitem__)
        bins[k].append(c)
        loads[k] += sz
    pool = cf.ThreadPoolExecutor(max_workers=n_w)
    return {**meta, "skip": None, "total_classes": len(all_cls), "scanned_classes": len(cand), "pool": pool, "futs": [pool.submit(_run_javap_chunk, javap, b) for b in bins if b]}


def finish_kotlin_scan(job: dict[str, Any], warn_bytes: int, fail_bytes: int) -> dict[str, Any]:
    if job.get("skip"):
        return {"status": "SKIPPED", "reason": job["skip"], "kt_files": job["kt_files"], "kt_loc": job["kt_loc"], "total_classes": job["total_classes"], "scanned_classes": 0, "warn": [], "fail": [], "top5": []}
    methods: list[tuple[int, str, str]] = []
    try:
        for f in job["futs"]:
            methods.extend(f.result())
    finally:
        job["pool"].shutdown(wait=False)
    methods.sort(reverse=True)
    fmt = lambda m: {"method": f"{m[1]}.{m[2]}", "bytes": m[0]}
    fails = [fmt(m) for m in methods if m[0] >= fail_bytes]
    warns = [fmt(m) for m in methods if warn_bytes <= m[0] < fail_bytes]
    return {"status": "FAIL" if fails else ("WARN" if warns else "PASS"), "kt_files": job["kt_files"], "kt_loc": job["kt_loc"], "total_classes": job["total_classes"], "scanned_classes": job["scanned_classes"], "method_count": len(methods), "warn_bytes": warn_bytes, "fail_bytes": fail_bytes, "fail": fails, "warn": warns, "top5": [fmt(m) for m in methods[:5]]}


# --- Check 1 & 2: Python AST inventory, import cycles & @cfunc seam boundary ---

def scan_python_ast(shark_root: Path) -> dict[str, Any]:
    py_root = shark_root / "shark_py"
    files = sorted(p for p in py_root.rglob("*.py") if "tests" not in p.relative_to(py_root).parts and "__pycache__" not in p.parts)
    mod_to_rel = {("shark_py" if (r := p.relative_to(py_root).as_posix()) == "__init__.py" else "shark_py." + (r[:-12] if r.endswith("/__init__.py") else r[:-3]).replace("/", ".")): r for p in files}
    mod_set, tot_loc, njit_count = set(mod_to_rel), 0, 0
    cfuncs: list[dict[str, Any]] = []
    ast_edges, imported_syms, njit_by_mod = defaultdict(set), defaultdict(list), defaultdict(set)
    edge_meta: dict[tuple[str, str], dict[str, Any]] = {}
    seam_refs_loop, seam_defs_abi = set(), set()

    def decs(node: ast.AST) -> list[str]:
        return [fn.id if isinstance(fn, ast.Name) else fn.attr for d in getattr(node, "decorator_list", ()) for fn in (d.func if isinstance(d, ast.Call) else d,) if isinstance(fn, (ast.Name, ast.Attribute))]

    def resolve_mod(raw: str, sym: str | None) -> str | None:
        cur = f"{raw}.{sym}" if (sym and f"{raw}.{sym}" in mod_set) else raw
        while cur and cur not in mod_set:
            cur = cur.rsplit(".", 1)[0] if "." in cur else ""
        return cur or None

    for mod, rel in sorted(mod_to_rel.items()):
        text = (py_root / rel).read_text(encoding="utf-8")
        tot_loc += text.count("\n") + (1 if text and not text.endswith("\n") else 0)
        tree = ast.parse(text, filename=rel)
        lazy_cf = {
            n.args[0].id for n in (ast.walk(tree) if "cfunc" in text else ())
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Call) and n.args and isinstance(n.args[0], ast.Name)
            and "cfunc" in (n.func.func.id if isinstance(n.func.func, ast.Name) else getattr(n.func.func, "attr", ""))
        }
        if mod == "shark_py.shark.replay_loop_kernel":
            seam_refs_loop.update(re.findall(r"\b_(SEAM_[A-Z0-9_]+)\b", text))
        if mod == "shark_py.shark.seam_abi":
            seam_defs_abi.update(s for s in SEAM_MODULES.values() if re.search(rf"^{s}\s*[:=]", text, re.M))

        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ds = decs(n)
                if any(d in NJIT_DECS for d in ds):
                    njit_count += 1
                    njit_by_mod[mod].add(n.name)
                if n.name in lazy_cf or any("cfunc" in d for d in ds):
                    ops = sum(1 for s in ast.walk(n) if isinstance(s, ast.If) and isinstance(s.test, ast.Compare) and ("op ==" in ast.unparse(s.test) or "iargs[0] ==" in ast.unparse(s.test)))
                    cfuncs.append({"module": mod, "file": rel, "func": n.name, "line": n.lineno, "opcodes": ops})
            elif isinstance(n, ast.ClassDef):
                njit_count += sum(1 for it in n.body if isinstance(it, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(d in NJIT_DECS for d in decs(it)))

        def rec_edge(tgt: str | None, sym: str, ln: int, deferred: bool) -> None:
            if tgt and tgt != mod:
                ast_edges[mod].add(tgt)
                em = edge_meta.setdefault((mod, tgt), {"static": False, "deferred": False, "lines": set()})
                em["deferred" if deferred else "static"] = True
                em["lines"].add(ln)
                imported_syms[mod].append((tgt, sym, ln))

        def walk_stmts(stmts: list[ast.stmt], deferred: bool) -> None:
            for ch in stmts:
                if isinstance(ch, ast.Import):
                    for al in ch.names:
                        rec_edge(resolve_mod(al.name, None), "*", ch.lineno, deferred)
                elif isinstance(ch, ast.ImportFrom):
                    src = ch.module or ""
                    if ch.level > 0:
                        parts = mod.split(".")[:-1] if not rel.endswith("__init__.py") else mod.split(".")
                        src = ".".join(parts[: max(1, len(parts) - (ch.level - 1))] + ([src] if src else []))
                    for al in ch.names:
                        rec_edge(resolve_mod(src, al.name), al.name, ch.lineno, deferred)
                else:
                    is_tc = isinstance(ch, ast.If) and (getattr(ch.test, "id", "") == "TYPE_CHECKING" or getattr(ch.test, "attr", "") == "TYPE_CHECKING")
                    nd = deferred or is_tc or isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef))
                    for sub in (getattr(ch, a, None) for a in ("body", "orelse", "finalbody")):
                        if sub:
                            walk_stmts(sub, nd)
                    for h in getattr(ch, "handlers", ()):
                        walk_stmts(h.body, nd)

        walk_stmts(tree.body, False)

    for em in edge_meta.values():
        em["lines"] = sorted(em["lines"])
    return {"files": len(files), "loc": tot_loc, "njit_count": njit_count, "cfuncs": cfuncs, "modules": sorted(mod_set), "ast_edges": ast_edges, "edge_meta": edge_meta, "imported_syms": imported_syms, "njit_by_mod": njit_by_mod, "seam_refs_loop": sorted(seam_refs_loop), "seam_defs_abi": sorted(seam_defs_abi)}


def build_import_graph(shark_root: Path, ast_info: dict[str, Any], use_grimp: bool) -> tuple[str, dict[str, set[str]]]:
    if use_grimp:
        try:
            import grimp  # type: ignore
            if str(shark_root) not in sys.path:
                sys.path.insert(0, str(shark_root))
            g, mset, adj = grimp.build_graph("shark_py"), set(ast_info["modules"]), defaultdict(set)
            for m in mset & g.modules:
                adj[m].update(t for t in g.find_modules_directly_imported_by(m) if t in mset and t != m)
            return "grimp", adj
        except Exception:
            pass
    return "ast", ast_info["ast_edges"]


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
        cycles_out.append({"nodes": cyc, "short": " -> ".join(n.rsplit(".", 1)[-1] for n in cyc), "all_static": all_st, "edges": ekinds})
    feedback = [{"from": u.rsplit(".", 1)[-1], "to": v.rsplit(".", 1)[-1], "lines": edge_meta.get((u, v), {}).get("lines", [])} for u, v in sorted(def_edges)]
    return {"status": "FAIL" if static_n else ("WARN" if cycles_out else "PASS"), "scc_count": len(sccs), "sccs": sccs, "elementary_cycle_count": len(cycles_out), "static_cycle_count": static_n, "deferred_feedback_edges": feedback, "cycles": cycles_out}

def audit_seams(ast_info: dict[str, Any]) -> dict[str, Any]:
    abi_leaks = sorted(ast_info["ast_edges"].get("shark_py.shark.seam_abi", ()))
    seamed = {f"shark_py.shark.{m}": m for m in SEAM_MODULES}
    const_imp, step_byp = [], []
    for tgt, sym, ln in ast_info["imported_syms"].get("shark_py.shark.replay_loop_kernel", ()):
        if tgt in seamed:
            (step_byp if sym in ast_info["njit_by_mod"].get(tgt, ()) or sym.endswith("_njit") or sym == "*" else const_imp).append(f"{seamed[tgt]}.{sym}:L{ln}")
    missing = sorted(set(SEAM_MODULES) - {c["module"].rsplit(".", 1)[-1] for c in ast_info["cfuncs"]})
    return {"status": "FAIL" if (step_byp or abi_leaks or missing) else ("WARN" if const_imp else "PASS"), "cfunc_count": len(ast_info["cfuncs"]), "total_opcodes": sum(c["opcodes"] for c in ast_info["cfuncs"]), "seams": ast_info["cfuncs"], "missing_seams": missing, "seam_abi_shark_imports": abi_leaks, "loop_forbidden_step_imports": step_byp, "loop_constant_imports": const_imp, "loop_seam_refs": ast_info["seam_refs_loop"], "abi_seam_defs": ast_info["seam_defs_abi"]}

# --- Check 4: CODE_MAP.md anchor freshness & safe --update-codemap ---
def _find_sym(flines: list[str], raw_sym: str, orig: int) -> tuple[str, int | None, str]:
    s = re.sub(r"^(?:internal|abstract|data|open|sealed|public|private)?\s*(?:class|object|enum|interface|fun|val|var)\s+", "", raw_sym.strip())
    sym = re.sub(r"@\w+\s*", "", s).strip().split("=")[0].split("(")[0].strip().split()[-1] if s.strip() else ""
    if not sym or len(sym) < 3 or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", sym):
        return ("oob" if orig > len(flines) else "fresh", orig if orig <= len(flines) else None, sym)
    pat = re.compile(r"\b" + re.escape(sym) + r"\b")
    for ln in range(max(1, orig - 5), min(len(flines), orig + 5) + 1):
        if sym in flines[ln - 1] and pat.search(flines[ln - 1]):
            return ("fresh", ln, sym)
    def_pat = re.compile(r"\b(?:def|class|object|fun|val|var|const|interface|enum|function|export)\b[^\n]*\b" + re.escape(sym) + r"\b|^\s*" + re.escape(sym) + r"\s*[:=]")
    cands = [(i + 1, t) for i, t in enumerate(flines) if sym in t]
    hits = [i for i, t in cands if def_pat.search(t)] or [i for i, t in cands if pat.search(t)]
    return ("drifted", min(hits, key=lambda x: abs(x - orig)), sym) if hits else ("missing", None, sym)

def check_codemap(shark_root: Path, server_root: Path | None, cm_path: Path, update: bool = False) -> dict[str, Any]:
    if not cm_path.is_file():
        return {"status": "SKIPPED", "reason": f"CODE_MAP not found: {cm_path}"}
    core_base = (server_root / "server/core/src/main/java/dev/slimevr/tracking/processor") if server_root else None
    fcache: dict[Path, list[str]] = {}
    resolve_p = lambda rel, sec: next(((b / rel).resolve() for b in ([core_base, server_root, shark_root] if "Core Kotlin" in sec else ([server_root, core_base, shark_root] if "Desktop" in sec else [shark_root, server_root, core_base])) if b and (b / rel).resolve().is_file()), None)
    get_lines = lambda p: fcache.setdefault(p, p.read_text(encoding="utf-8", errors="replace").splitlines())
    section, fresh, drifted, missing, file_missing, updated = "", 0, 0, 0, 0, 0
    drift_list, miss_list, out_lines = [], [], []
    for ln_idx, raw_ln in enumerate(cm_path.read_text(encoding="utf-8").splitlines(keepends=True), 1):
        ln, eol = raw_ln.rstrip("\r\n"), raw_ln[len(raw_ln.rstrip("\r\n")):]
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
                if st == "missing" and len(all_f) > 1 and (alt_hit := next(((r[0], r[1], alt) for alt in all_f if alt != active if (r := _find_sym(get_lines(alt), sr, lnum))[0] != "missing"), None)):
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
    return {"status": "FAIL" if file_missing else ("WARN" if (drifted or missing) else "PASS"), "path": str(cm_path), "checked": fresh + drifted + missing, "fresh": fresh, "drifted": drifted, "missing": missing, "file_missing": file_missing, "updated": updated, "drifted_samples": drift_list[:20], "missing_samples": miss_list[:20]}

# --- Check 5: Safe --refresh-map HTML metadata sync & CLI ---
def refresh_map(html_path: Path, report: dict[str, Any], shark_root: Path, server_root: Path | None) -> dict[str, Any]:
    if not html_path.is_file():
        return {"status": "ERROR", "reason": f"map html not found: {html_path}"}
    txt = html_path.read_text(encoding="utf-8")
    m = re.search(r"(var DATA\s*=\s*)(\{.*?\})(;\s*\r?\n)", txt)
    if not m:
        return {"status": "ERROR", "reason": "var DATA = {...}; block not found"}
    data = json.loads(m.group(2))
    py, kt, cyc = report["python"], report["kotlin_c2"], report["cycles"]
    meta = data.setdefault("meta", {})
    meta.update({"shark_head": git_head(shark_root), "server_head": git_head(server_root), "py_files": py["files"], "py_loc": py["loc"], "py_njit": py["njit_count"], "py_cfunc": py["cfunc_count"], "kt_files": kt.get("kt_files", meta.get("kt_files", 0)), "kt_loc": kt.get("kt_loc", meta.get("kt_loc", 0)), "grimp_edges": py["edge_count"], "grimp_cycles": len(cyc["deferred_feedback_edges"]) or cyc["elementary_cycle_count"]})
    html_path.write_text(txt[: m.start(2)] + json.dumps(data, separators=(",", ":"), ensure_ascii=True) + txt[m.end(2) :], encoding="utf-8")
    return {"status": "UPDATED", "path": str(html_path), "meta": meta}


def print_human(r: dict[str, Any]) -> None:
    py, cyc, sm, kt = r["python"], r["cycles"], r["seams"], r["kotlin_c2"]
    print(f"=== SHARK Architecture Check ({r['elapsed_s']:.3f}s) ===")
    print(f"[1] Python Graph ({py['engine']}): {py['files']} files, {py['loc']} LOC, {py['njit_count']} @njit, {py['edge_count']} edges -> {cyc['status']}")
    print(f"    Cycles: {cyc['scc_count']} SCC, {cyc['elementary_cycle_count']} elementary ({cyc['static_cycle_count']} static, {len(cyc['deferred_feedback_edges'])} deferred back-edges)")
    for fe in cyc["deferred_feedback_edges"]:
        print(f"      - deferred: {fe['from']} -> {fe['to']} (L{','.join(map(str, fe['lines']))})")
    for c in cyc["cycles"][:5]:
        print(f"      * [{'STATIC' if c['all_static'] else 'deferred'}] {c['short']}")
    print(f"[2] @cfunc Seams: {sm['cfunc_count']}/{len(SEAM_MODULES)} seams, {sm['total_opcodes']} ops, abi_leaks={len(sm['seam_abi_shark_imports'])}, loop_bypasses={len(sm['loop_forbidden_step_imports'])} -> {sm['status']}")
    for s in sm["seams"]:
        print(f"      - {s['file']}:{s['line']} {s['func']} ({s['opcodes']} ops)")
    if kt["status"] == "SKIPPED":
        print(f"[3] Kotlin HotSpot C2: {kt['reason']}")
    else:
        print(f"[3] Kotlin HotSpot C2: {kt['scanned_classes']}/{kt['total_classes']} classes (warn>={kt['warn_bytes']}B, fail>={kt['fail_bytes']}B) -> {kt['status']}")
        for tag, items in (("FAIL", kt["fail"]), ("WARN", kt["warn"])):
            for x in items:
                print(f"      {tag}: {x['method']} ({x['bytes']} B)")
        print("      Top-5:", ", ".join(f"{x['method']}={x['bytes']}B" for x in kt["top5"]))
    if cm := r.get("codemap"):
        if cm["status"] == "SKIPPED":
            print(f"[4] CODE_MAP: {cm['reason']}")
        else:
            upd = f", {cm['updated']} updated" if cm["updated"] else ""
            print(f"[4] CODE_MAP: {cm['checked']} anchors -> {cm['fresh']} fresh, {cm['drifted']} drifted, {cm['missing']} missing{upd} [{cm['status']}]")
            for d in cm["drifted_samples"][:5]:
                print(f"      drift: {d['file']} {d['sym']} L{d['old']} -> L{d['new']}")
    if mr := r.get("map_refresh"):
        print(f"[5] Map Refresh: {mr['status']} ({mr.get('path') or mr.get('reason')})")

def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="SHARK fast architecture check CLI")
    for flag, kw in (
        ("--shark-root", {}), ("--server-root", {}), ("--no-grimp", {"action": "store_true"}),
        ("--warn-bytes", {"type": int, "default": 7000}), ("--fail-bytes", {"type": int, "default": 8000}),
        ("--check-codemap", {"action": "store_true"}), ("--codemap-path", {}),
        ("--update-codemap", {"action": "store_true"}), ("--refresh-map", {"nargs": "?", "const": "__DEFAULT__"}), ("--json", {"action": "store_true"}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    shark_root, server_root = find_roots(args.shark_root, args.server_root)
    kt_job = start_kotlin_scan(server_root, args.warn_bytes)
    ast_info = scan_python_ast(shark_root)
    engine, adj = build_import_graph(shark_root, ast_info, use_grimp=not args.no_grimp)
    cycles, seams, kotlin_c2 = find_cycles(adj, ast_info["edge_meta"]), audit_seams(ast_info), finish_kotlin_scan(kt_job, args.warn_bytes, args.fail_bytes)
    report: dict[str, Any] = {
        "shark_root": str(shark_root), "server_root": str(server_root) if server_root else None,
        "python": {"engine": engine, "files": ast_info["files"], "loc": ast_info["loc"], "njit_count": ast_info["njit_count"], "cfunc_count": len(ast_info["cfuncs"]), "edge_count": sum(len(v) for v in adj.values())},
        "cycles": cycles, "seams": seams, "kotlin_c2": kotlin_c2,
    }
    if args.check_codemap or args.update_codemap:
        report["codemap"] = check_codemap(shark_root, server_root, Path(args.codemap_path).resolve() if args.codemap_path else (shark_root / "CODE_MAP.md"), update=args.update_codemap)
    if args.refresh_map:
        map_p = Path(shark_root, "to_" + "delete", "architecture_map_audit", "shark_architecture_map.html") if args.refresh_map == "__DEFAULT__" else Path(args.refresh_map).resolve()
        report["map_refresh"] = refresh_map(map_p, report, shark_root, server_root)
    report["elapsed_s"] = round(time.perf_counter() - t0, 4)
    print(json.dumps(report, indent=2)) if args.json else print_human(report)
    bad = any(x == "FAIL" for x in (cycles["status"], seams["status"], kotlin_c2["status"], report.get("codemap", {}).get("status"))) or report.get("map_refresh", {}).get("status") == "ERROR"
    return 1 if bad else 0

if __name__ == "__main__":
    raise SystemExit(main())
