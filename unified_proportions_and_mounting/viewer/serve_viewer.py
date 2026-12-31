"""Local-only SHARK Microscope. Open with Launch_Raw_Viewer.cmd."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from urllib.parse import urlsplit
import webbrowser

from viewer_pipeline import AM_IDS, DEFAULT_IDS, USER_IDS, HERE, PROJECT, RECORDINGS, solve, solver_id

CACHE = PROJECT / "to_delete" / "shark_microscope_viewer_cache"
LOCKS = {key: threading.Lock() for key in RECORDINGS}
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
OPTIONAL_JS = frozenset({"data/accel-bias.js", "data/accel-bias-hist.js", "movement-data.js"})
STATIC = {p.name for p in HERE.iterdir() if p.suffix in TYPES and p.is_file()}
STATIC.update(OPTIONAL_JS)


def payloads(key):
    return (f"signals/{key}.js", f"models/pose-{key}.js", f"data/{key}.evidence.js",
            f"data/{key}.offsets.js", "movement.js")


def cache_path(key):
    # The entire solver manifest identifies the calibration. The second digest
    # also invalidates data after replacing a capture, sidecar or viewer exporter.
    source = RECORDINGS[key]
    stamp = hashlib.sha256()
    for path in (source, source.with_suffix(".meta.json"),
                 PROJECT / "etalon" / "timelines" / (source.stem + ".timeline.json"),
                 PROJECT / "etalon" / "user_proportions.json"):
        if path.is_file():
            stat = path.stat()
            stamp.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for path in sorted(HERE.glob("*.py")):
        stamp.update(path.read_bytes())
    return CACHE / key / (solver_id() + "-" + stamp.hexdigest()[:16])


def complete(root, key):
    return all((root / name).is_file() and (root / name).stat().st_size
               for name in payloads(key))


def export(key):
    """Run in a fresh interpreter so solver imports and temporary arrays are isolated."""
    import export_evidence_offsets
    import export_movement
    import export_signals
    import build_model

    CACHE.mkdir(parents=True, exist_ok=True)
    root = cache_path(key)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix="building-") as tmp:
        stage = Path(tmp)
        for folder in ("signals", "data", "models"):
            (stage / folder).mkdir()
        pipe = solve(key, capture=True)
        name = f"signals/{key}.js"
        if key in DEFAULT_IDS and (HERE / name).is_file():
            # Preserve installed raw traces and bias histograms when present.
            shutil.copyfile(HERE / name, stage / name)
        else:
            export_signals.export_for_viewer(key, pipe, stage)
        export_evidence_offsets.export_for_viewer(key, pipe, stage)
        export_movement.export_for_viewer(key, pipe, stage)
        build_model.export_for_viewer(key, pipe, stage)
        if root != cache_path(key) or not complete(stage, key):
            raise RuntimeError("Inputs changed or export incomplete. Load again.")
        # Publish only a complete set. Never expose a partially written JS file.
        if not root.exists():
            stage.rename(root)
        elif not complete(root, key):
            for name in payloads(key):
                (root / name).parent.mkdir(exist_ok=True)
                (stage / name).replace(root / name)


def load(key):
    with LOCKS[key]:
        CACHE.mkdir(parents=True, exist_ok=True)
        root = cache_path(key)
        hit = complete(root, key)
        if not hit:
            subprocess.run([sys.executable, "-B", str(HERE / "serve_viewer.py"), "--export", key],
                           cwd=HERE, check=True)
            if not complete(root, key):
                raise RuntimeError("Cache was not published. Retry the recording.")
        return {"id": key, "cached": hit, "solver": root.name.split("-")[0],
                "base": "/cache/" + root.relative_to(CACHE).as_posix() + "/"}


def publish_offline(keys):
    """Keep the original four raw exports and add each user's separate movement file."""
    with ThreadPoolExecutor(max_workers=len(keys)) as pool:
        results = list(pool.map(load, keys))
    for result in results:
        key = result["id"]
        root = CACHE / result["base"].removeprefix("/cache/")
        assets = payloads(key) if key in USER_IDS else payloads(key)[1:4]
        for name in assets:
            dest = HERE / (f"data/{key}.movement.js" if name == "movement.js" else name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".pending")
            shutil.copyfile(root / name, tmp)
            tmp.replace(dest)
        print(key, "published", root.name, flush=True)


def inventory():
    return [{"id": key, "date": path.stem.split("_")[1 if key in USER_IDS else -2],
             "mode": "am" if key in AM_IDS else "setup", "default": key in DEFAULT_IDS or key in USER_IDS,
             "cached": complete(cache_path(key), key)}
            for key, path in RECORDINGS.items()]


class Handler(BaseHTTPRequestHandler):
    def headers_for(self, kind, size, status=200, cached=False):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "private, max-age=31536000, immutable" if cached else "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def reply(self, result, status=200):
        body = json.dumps(result, separators=(",", ":")).encode("ascii")
        self.headers_for("application/json", len(body), status)
        self.wfile.write(body)

    def do_GET(self):
        # Do not let another site trigger local solves or read private motion data.
        port = self.server.server_port
        if (self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}") or
                self.headers.get("Sec-Fetch-Site") not in (None, "none", "same-origin")):
            return self.reply({"error": "Local viewer only"}, 403)
        path = urlsplit(self.path).path
        if path == "/api/recordings":
            return self.reply({"recordings": inventory()})
        match = re.fullmatch(r"/api/load/([0-9]{6})", path)
        if match and match[1] in RECORDINGS:
            try:
                result = load(match[1])
            except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                print(error, file=sys.stderr, flush=True)
                return self.reply({"error": "Calculation failed. See the launcher window for details."}, 500)
            return self.reply(result)
        name = path.removeprefix("/") or "index.html"
        cached = False
        if name not in STATIC:
            match = re.fullmatch(r"cache/([0-9]{6})/[a-f0-9]{64}-[a-f0-9]{16}/(.+)", name)
            if not match or match[1] not in RECORDINGS or match[2] not in payloads(match[1]):
                return self.reply({"error": "Unknown recording or asset"}, 404)
            cached = True
            cache_root = CACHE.resolve()
            source = (cache_root / name.removeprefix("cache/")).resolve()
            if not source.is_relative_to(cache_root) or not source.is_file():
                return self.reply({"error": "Missing asset"}, 404)
        else:
            source = (HERE / name).resolve()
            if not source.is_relative_to(HERE) or not source.is_file():
                if name in OPTIONAL_JS:
                    stub = b"// Optional offline bundle absent in localhost mode.\n"
                    self.headers_for("application/javascript", len(stub))
                    self.wfile.write(stub)
                    return
                return self.reply({"error": "Missing asset"}, 404)
        with source.open("rb") as stream:
            self.headers_for(TYPES[source.suffix], os.fstat(stream.fileno()).st_size, cached=cached)
            shutil.copyfileobj(stream, self.wfile, length=256 * 1024)


class ViewerServer(ThreadingHTTPServer):
    # On Ctrl+C, wait for a current export to finish and reap its child.
    daemon_threads = False

    def get_request(self):
        client, address = super().get_request()
        client.settimeout(10)
        return client, address


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--open", action="store_true", help="Open the viewer in the default browser")
    parser.add_argument("--build-defaults", action="store_true", help="Rebuild offline poses and evidence")
    parser.add_argument("--export", choices=RECORDINGS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.export:
        export(args.export)
        return
    if args.build_defaults:
        publish_offline((*DEFAULT_IDS, *USER_IDS))
        return
    with ViewerServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"SHARK Microscope: {url}\nPress Ctrl+C to stop.", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
