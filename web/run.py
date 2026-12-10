#!/usr/bin/env python3
"""Runs one browser backend (Emscripten .js+.wasm or pure JS/TS bundle) in Chrome with the native CLI.

    web/run.py --module build-web/bin/nab-noapi-webgpu.js --test drawcalls --param draws=1000 --out r.json
    web/run.py --module build-js/bin/nab-typegpu.js --test drawcalls --param draws=1000 --out r.json

build-{web,js}/bin/nab-<backend>-chrome wraps this, so scripts/run_all.py runs browser rows like native ones.

A local server serves web/runner.html, the module, assets/data/, and pre-parsed binary scene/plan blobs
from nab-prep, cross-origin isolated (COOP + COEP) so performance.now() has 5 us resolution. Chrome loads
the page, runs the harness arguments, verifies any readback image, and posts stdout, stderr, exit code,
cold module load timing, and any output files back.

Exit codes match the native harness (0 ok, 1 error, 2 verify_failed, 3 unsupported).
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import http.server
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
ASSETS_DIR = (ROOT / "assets" / "data").resolve()
CACHE_ROOT = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nab"
CHROME_CACHE = CACHE_ROOT / "chrome"
PREP_CACHE = CACHE_ROOT / "prep"

# What the native WebGPU rows get through Dawn toggles (backends/common/wgpu_device.cpp), plus what a
# benchmark page needs: no vsync or frame cap, and no throttling of a page that isn't focused or
# visible (emscripten_sleep is a setTimeout, which a background page clamps to 1 s).
CHROME_FLAGS = [
    "--enable-unsafe-webgpu",
    "--enable-webgpu-developer-features",
    "--enable-dawn-features=allow_unsafe_apis",
    "--disable-dawn-features=timestamp_quantization",
    "--use-webgpu-power-preference=default-high-performance",
    "--disable-gpu-vsync",
    "--disable-frame-rate-limit",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
    "--disable-features=CalculateNativeWinOcclusion",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-sync",
    "--disable-component-update",
    "--disable-default-apps",
    "--disable-breakpad",
]
# Chrome on Linux only exposes WebGPU through its Vulkan backend
LINUX_FLAGS = ["--enable-features=Vulkan", "--use-angle=vulkan"]

MIME_TYPES = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".wasm": "application/wasm",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".json": "application/json",
    ".gltf": "model/gltf+json",
    ".bin": "application/octet-stream",
    ".ktx2": "image/ktx2",
    ".hdr": "application/octet-stream",
}


def find_chrome(explicit: str | None) -> str:
    if explicit:
        return explicit
    if env := os.environ.get("NAB_CHROME"):
        return env
    pinned = sorted(CHROME_CACHE.glob("*/chrome-*/chrome"))
    if pinned:
        return str(pinned[-1])
    for name in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser", "helium", "brave"):
        if path := shutil.which(name):
            return path
    sys.exit("no Chrome found: pass --chrome, set NAB_CHROME, or run web/fetch_chrome.py")


def find_nab_prep() -> Path:
    if env := os.environ.get("NAB_PREP"):
        p = Path(env)
        if p.exists():
            return p
    for candidate in (ROOT / "build" / "harness" / "nab-prep", ROOT / "build-lvk" / "harness" / "nab-prep"):
        if candidate.exists():
            return candidate
    sys.exit("nab-prep helper is missing; run: cmake --build build --target nab-prep")


def chrome_version(chrome: str) -> str:
    try:
        return subprocess.run([chrome, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def die_with_parent():
    """Chrome is killed with this process, so run_all.py's timeout can't leave a browser behind."""
    if sys.platform.startswith("linux"):
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    os.setpgrp()


def native_host() -> dict:
    """Host fields the page can't read, taken from this machine (the one Chrome runs on)."""
    out = {"os": platform.system(), "kernel": platform.release(), "cpu_arch": platform.machine()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                out["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    for key, path in (("cpu_governor", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                      ("platform_profile", "/sys/firmware/acpi/platform_profile")):
        try:
            out[key] = Path(path).read_text().strip()
        except OSError:
            pass
    return out


def wasm_asset_inputs(test_name: str | None) -> list[tuple[Path, str]]:
    """Files an Emscripten build reads via std::ifstream / cgltf at NAB_ASSET_DIR or NAB_SOURCE_DIR."""
    staged: list[tuple[Path, str]] = []
    dirs: list[Path] = []
    files: list[Path] = []
    if test_name == "sponza":
        dirs = [ASSETS_DIR / "sponza", ASSETS_DIR / "sky"]
        files = sorted((ROOT / "tests" / "reference").glob("sponza*.png"))
    elif test_name == "bistro":
        dirs = [ASSETS_DIR / "bistro", ASSETS_DIR / "sky"]
        files = sorted((ROOT / "tests" / "reference").glob("bistro*.png"))
    elif test_name == "gpt2":
        dirs = [ASSETS_DIR / "gpt2"]
        files = sorted((ROOT / "tests" / "reference").glob("gpt2*"))
    for d in dirs:
        if d.exists():
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    resolved = f.resolve()
                    staged.append((resolved, str(resolved)))
    for f in files:
        if f.is_file():
            resolved = f.resolve()
            staged.append((resolved, str(resolved)))
    return staged


def split_args(harness_args: list[str], is_wasm: bool):
    """Moves the harness's file arguments into the page's filesystem for WASM builds, and records
    host paths (--out, --reference, --dump-image, --test, --param) for server-side verification."""
    args, inputs, outputs = [], [], {}
    out_json = None
    ref_host = None
    dump_host = None
    test_name = None
    params: list[str] = []
    verify_enabled = True
    i = 0
    while i < len(harness_args):
        a = harness_args[i]
        value = harness_args[i + 1] if i + 1 < len(harness_args) else None
        if a == "--out" and value is not None:
            out_json = value
            i += 2
            continue
        if a == "--test" and value is not None:
            test_name = value
            args += [a, value]
            i += 2
            continue
        if a == "--param" and value is not None:
            params.append(value)
            args += [a, value]
            i += 2
            continue
        if a == "--no-verify":
            verify_enabled = False
            args.append(a)
            i += 1
            continue
        if a == "--reference" and value is not None:
            ref_host = str(Path(value).resolve())
            if is_wasm:
                mem = f"/nab/in/{len(inputs)}{Path(value).suffix}"
                inputs.append((Path(value).resolve(), mem))
                args += [a, mem]
            else:
                args += [a, "/nab/host-reference"]
            i += 2
            continue
        if a == "--dump-image" and value is not None:
            dump_host = str(Path(value).resolve())
            if is_wasm:
                mem = f"/nab/out/{len(outputs)}.png"
                outputs[mem] = value
                args += [a, mem]
            else:
                args += [a, "/nab/host-dump"]
            i += 2
            continue
        args.append(a)
        i += 1
    if is_wasm:
        inputs.extend(wasm_asset_inputs(test_name))
    meta = {
        "test": test_name,
        "params": params,
        "reference": ref_host,
        "dump_image": dump_host,
        "verify": verify_enabled,
    }
    return args, inputs, outputs, out_json, meta


def build_prep_blob(kind: str, query: dict[str, list[str]]) -> Path:
    nab_prep = find_nab_prep()
    PREP_CACHE.mkdir(parents=True, exist_ok=True)
    key_obj = {
        "prep_mtime": nab_prep.stat().st_mtime_ns,
        "kind": kind,
        "query": sorted((k, sorted(v)) for k, v in query.items()),
    }
    digest = hashlib.sha256(json.dumps(key_obj).encode()).hexdigest()[:24]
    cached = PREP_CACHE / f"{kind}-{digest}.nab"
    if cached.exists():
        return cached

    cmd = [str(nab_prep), kind]
    if kind == "scene":
        which = query.get("which", ["sponza"])[0]
        cmd += ["--which", which]
    elif kind == "plan":
        test = query.get("test", [""])[0]
        cmd += ["--test", test]
    else:
        raise ValueError(f"unknown prep kind: {kind}")

    for k, vals in sorted(query.items()):
        if k in ("which", "test"):
            continue
        for v in vals:
            cmd += ["--param", f"{k}={v}"]

    fd, tmp_name = tempfile.mkstemp(prefix=f"{kind}-", suffix=".nab", dir=str(PREP_CACHE))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        proc = subprocess.run(cmd + ["--out", str(tmp_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(proc.stderr.strip() or f"nab-prep {kind} exited with {proc.returncode}")
        tmp_path.replace(cached)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return cached


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, module: Path, config: dict, inputs: list[tuple[Path, str]], meta: dict):
        super().__init__(("127.0.0.1", 0), Handler)
        self.module = module
        self.config = config
        self.inputs = {f"/in/{n}": path for n, (path, _) in enumerate(inputs)}
        self.meta = meta
        self.prep_lock = threading.Lock()
        self.report = None
        self.done = threading.Event()


class Handler(http.server.BaseHTTPRequestHandler):
    server: Server

    def log_message(self, *_):
        pass

    def send_body(self, body: bytes, content_type: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path):
        try:
            st = path.stat()
            with open(path, "rb") as f:
                self.send_response(200)
                self.send_header("Content-Type", MIME_TYPES.get(path.suffix.lower(), "application/octet-stream"))
                self.send_header("Content-Length", str(st.st_size))
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                shutil.copyfileobj(f, self.wfile, length=1024 * 1024)
        except OSError:
            self.send_body(b"not found", "text/plain", 404)

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(parsed.path)
        if path in ("/", "/runner.html"):
            self.send_file(WEB / "runner.html")
        elif path == "/config":
            self.send_body(json.dumps(self.server.config).encode(), "application/json")
        elif path.startswith("/bin/"):
            name = path.removeprefix("/bin/")
            allowed = {self.server.module.name, self.server.module.with_suffix(".wasm").name}
            if "/" in name or name not in allowed:
                self.send_body(b"not found", "text/plain", 404)
            else:
                self.send_file(self.server.module.parent / name)
        elif path in self.server.inputs:
            self.send_file(self.server.inputs[path])
        elif path.startswith("/assets/"):
            rel = path.removeprefix("/assets/")
            target = (ASSETS_DIR / rel).resolve()
            if not str(target).startswith(str(ASSETS_DIR) + os.sep) or not target.is_file():
                self.send_body(b"not found", "text/plain", 404)
            else:
                self.send_file(target)
        elif path in ("/prep/scene", "/prep/plan"):
            kind = path.removeprefix("/prep/")
            query = urllib.parse.parse_qs(parsed.query)
            try:
                with self.server.prep_lock:
                    blob = build_prep_blob(kind, query)
                self.send_file(blob)
            except Exception as e:
                self.send_body(str(e).encode(), "text/plain", 500)
        else:
            self.send_body(b"not found", "text/plain", 404)

    def do_POST(self):
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/verify":
            length = int(self.headers.get("Content-Length", 0))
            rgba = self.rfile.read(length)
            q = urllib.parse.parse_qs(parsed.query)
            width = int(q.get("width", ["0"])[0])
            height = int(q.get("height", ["0"])[0])
            tier3 = q.get("tier3", ["0"])[0] == "1"
            meta = self.server.meta
            nab_prep = find_nab_prep()
            with tempfile.NamedTemporaryFile(prefix="nab-rgba-", suffix=".raw") as tmp:
                tmp.write(rgba)
                tmp.flush()
                cmd = [str(nab_prep), "verify", "--test", meta["test"] or "",
                       "--width", str(width), "--height", str(height), "--rgba", tmp.name]
                for p in meta["params"]:
                    cmd += ["--param", p]
                if meta["reference"]:
                    cmd += ["--reference", meta["reference"]]
                if meta["dump_image"]:
                    Path(meta["dump_image"]).parent.mkdir(parents=True, exist_ok=True)
                    cmd += ["--dump-image", meta["dump_image"]]
                if not meta["verify"]:
                    cmd.append("--no-verify")
                if tier3:
                    cmd.append("--tier3")
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    err = proc.stderr.strip() or "nab-prep verify failed"
                    self.send_body(json.dumps({"ok": False, "error": err}).encode(), "application/json", 500)
                else:
                    self.send_body(proc.stdout.strip().encode(), "application/json")
            return

        if parsed.path != "/report":
            self.send_body(b"not found", "text/plain", 404)
            return
        length = int(self.headers.get("Content-Length", 0))
        self.server.report = json.loads(self.rfile.read(length))
        self.send_body(b"ok", "text/plain")
        self.server.done.set()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", required=True, help="the backend's browser output, build-{web,js}/bin/nab-<backend>.js")
    ap.add_argument("--chrome", help="Chrome binary (default: $NAB_CHROME, then web/fetch_chrome.py's, then PATH)")
    ap.add_argument("--headed", action="store_true", help="show the browser window instead of running headless")
    ap.add_argument("--keep-open", action="store_true", help="leave the browser running after the result (implies --headed)")
    ap.add_argument("--chrome-log", help="write Chrome's own output here")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds before giving up on the page")
    opts, harness_args = ap.parse_known_args()

    module = Path(opts.module).resolve()
    if not module.exists():
        sys.exit(f"{module} is missing")
    is_wasm = module.with_suffix(".wasm").exists()
    chrome = find_chrome(opts.chrome)
    args, inputs, outputs, out_json, meta = split_args(harness_args, is_wasm)
    config = {
        "module": f"/bin/{module.name}",
        "is_wasm": is_wasm,
        "args": args,
        "inputs": [[f"/in/{n}", mem] for n, (_, mem) in enumerate(inputs)],
        "outputs": list(outputs),
    }

    server = Server(module, config, inputs, meta)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/runner.html"

    flags = list(CHROME_FLAGS)
    if sys.platform.startswith("linux"):
        flags += LINUX_FLAGS
    headed = opts.headed or opts.keep_open
    if not headed:
        flags.append("--headless=new")

    with tempfile.TemporaryDirectory(prefix="nab-chrome-") as tmp:
        log_path = Path(opts.chrome_log) if opts.chrome_log else Path(tmp) / "chrome.log"
        cmd = [chrome, f"--user-data-dir={Path(tmp) / 'profile'}", *flags, url]
        with open(log_path, "w") as log:
            browser = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       preexec_fn=die_with_parent)
        timed_out, waited = False, 0.0
        try:
            while not server.done.wait(0.5) and browser.poll() is None:
                waited += 0.5
                if waited >= opts.timeout:
                    timed_out = True
                    break
        finally:
            if not opts.keep_open:
                try:
                    os.killpg(browser.pid, signal.SIGTERM)
                    browser.wait(10)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    os.killpg(browser.pid, signal.SIGKILL)
            server.shutdown()

        report = server.report
        if report is None:
            why = "timed out" if timed_out else f"exited with {browser.returncode}"
            tail = log_path.read_text(errors="replace")[-3000:]
            sys.stderr.write(f"browser {why} before the page reported a result; its log ends:\n{tail}\n")
            return 1

    sys.stderr.write("".join(line + "\n" for line in report.get("stderr", [])))
    for mem, data in report.get("files", {}).items():
        if mem in outputs and data is not None:
            Path(outputs[mem]).parent.mkdir(parents=True, exist_ok=True)
            Path(outputs[mem]).write_bytes(base64.b64decode(data))

    code = report.get("exit_code", 1)
    result = None
    for line in reversed(report.get("stdout", [])):
        if line.startswith("{"):
            try:
                result = json.loads(line)
                break
            except json.JSONDecodeError:
                pass
    if result is None:
        # --list, --help, or a crash before the result: pass stdout through as is
        sys.stdout.write("".join(line + "\n" for line in report.get("stdout", [])))
        if report.get("error"):
            sys.stderr.write(f"page error: {report['error']}\n")
        return code if code else 1 if report.get("error") else 0

    result.setdefault("host", {}).update(native_host())
    result.setdefault("config", {})["browser"] = {"binary": chrome, "version": chrome_version(chrome),
                                                  "flags": flags, "headless": not headed}
    module_load_ns = float(report.get("module_load_ns") or 0.0)
    if "startup" in result and module_load_ns > 0:
        result["startup"]["module_load_ns"] = module_load_ns
        result["startup"]["browser_cold_ns"] = module_load_ns + float(result["startup"].get("to_first_frame_ns", 0.0))

    text = json.dumps(result) + "\n"
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(text)
    else:
        sys.stdout.write(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
