#!/usr/bin/env python3
"""Runs one Emscripten-built backend in Chrome with the same command line as a native backend.

    web/run.py --module build-web/bin/nab-noapi-webgpu.js --test drawcalls --param draws=1000 --out r.json

build-web/bin/nab-<backend>-chrome wraps this, so scripts/run_all.py runs browser rows like native ones.

A local server serves web/runner.html and the module, cross-origin isolated (COOP + COEP) so that
performance.now() is coarsened to 5 us rather than 100 us. Chrome loads the page, which copies any
input files (--reference, assets) into the module's in-memory filesystem, runs main() with the
harness arguments, and posts stdout, stderr, the exit code and any output files (--dump-image) back.
The result JSON is the harness's own, with the host fields the page can't see (CPU, governor) and
the browser's command line added.

Exit codes match the native harness; 1 also covers the browser failing to start or crashing.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
CHROME_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nab" / "chrome"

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


def split_args(harness_args: list[str]):
    """Moves the harness's file arguments into the page's filesystem: inputs are served and copied in,
    outputs are read back after main() returns."""
    args, inputs, outputs = [], [], {}
    out_json = None
    i = 0
    while i < len(harness_args):
        a = harness_args[i]
        value = harness_args[i + 1] if i + 1 < len(harness_args) else None
        if a == "--out" and value is not None:
            out_json = value
            i += 2
            continue
        if a == "--reference" and value is not None:
            mem = f"/nab/in/{len(inputs)}{Path(value).suffix}"
            inputs.append((Path(value).resolve(), mem))
            args += [a, mem]
            i += 2
            continue
        if a == "--dump-image" and value is not None:
            mem = f"/nab/out/{len(outputs)}.png"
            outputs[mem] = value
            args += [a, mem]
            i += 2
            continue
        args.append(a)
        i += 1
    return args, inputs, outputs, out_json


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, module: Path, config: dict, inputs: list[tuple[Path, str]]):
        super().__init__(("127.0.0.1", 0), Handler)
        self.module = module
        self.config = config
        self.inputs = {f"/in/{n}": path for n, (path, _) in enumerate(inputs)}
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
        types = {".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm",
                 ".png": "image/png", ".json": "application/json"}
        try:
            body = path.read_bytes()
        except OSError:
            self.send_body(b"not found", "text/plain", 404)
            return
        self.send_body(body, types.get(path.suffix, "application/octet-stream"))

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/runner.html"):
            self.send_file(WEB / "runner.html")
        elif path == "/config":
            self.send_body(json.dumps(self.server.config).encode(), "application/json")
        elif path.startswith("/bin/"):
            name = path.removeprefix("/bin/")
            if "/" in name or name not in (self.server.module.name, self.server.module.with_suffix(".wasm").name):
                self.send_body(b"not found", "text/plain", 404)
            else:
                self.send_file(self.server.module.parent / name)
        elif path in self.server.inputs:
            self.send_file(self.server.inputs[path])
        else:
            self.send_body(b"not found", "text/plain", 404)

    def do_POST(self):
        if self.path != "/report":
            self.send_body(b"not found", "text/plain", 404)
            return
        length = int(self.headers.get("Content-Length", 0))
        self.server.report = json.loads(self.rfile.read(length))
        self.send_body(b"ok", "text/plain")
        self.server.done.set()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", required=True, help="the backend's Emscripten output, build-web/bin/nab-<backend>.js")
    ap.add_argument("--chrome", help="Chrome binary (default: $NAB_CHROME, then web/fetch_chrome.py's, then PATH)")
    ap.add_argument("--headed", action="store_true", help="show the browser window instead of running headless")
    ap.add_argument("--keep-open", action="store_true", help="leave the browser running after the result (implies --headed)")
    ap.add_argument("--chrome-log", help="write Chrome's own output here")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds before giving up on the page")
    opts, harness_args = ap.parse_known_args()

    module = Path(opts.module).resolve()
    if not module.exists() or not module.with_suffix(".wasm").exists():
        sys.exit(f"{module} or its .wasm is missing")
    chrome = find_chrome(opts.chrome)
    args, inputs, outputs, out_json = split_args(harness_args)
    config = {"module": f"/bin/{module.name}", "args": args,
              "inputs": [[f"/in/{n}", mem] for n, (_, mem) in enumerate(inputs)],
              "outputs": list(outputs)}

    server = Server(module, config, inputs)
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
    text = json.dumps(result) + "\n"
    if out_json:
        Path(out_json).write_text(text)
    else:
        sys.stdout.write(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
