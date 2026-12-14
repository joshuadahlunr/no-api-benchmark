#!/usr/bin/env python3
"""Runs one browser backend (Emscripten .js+.wasm or pure JS/TS bundle) in Chrome with the native CLI.

Wrapper scripts under build-{web,js}/bin/nab-<backend>-chrome invoke this runner so scripts/run_all.py runs browser rows like native ones.

A local server serves web/runner.html, the module, assets/data/, and pre-parsed binary scene/plan blobs from nab-prep with cross-origin isolation (COOP + COEP) so performance.now() keeps 5 us resolution.
Chrome loads the page, runs the harness arguments, verifies any readback image, and posts stdout, stderr, exit code, cold module load timing, and any output files back.

Exit codes match the native harness (0 ok, 1 error, 2 verify_failed, 3 unsupported).

Usage: python3 web/run.py --module PATH [--chrome PATH] [--headed] [--keep-open] [--chrome-log PATH] [--timeout SECONDS] [harness_args...]
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import http.server
import json
import os
import pathlib
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
ASSETS_DIR = (ROOT / "assets" / "data").resolve()
CACHE_ROOT = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "nab"
CHROME_CACHE = CACHE_ROOT / "chrome"
PREP_CACHE = CACHE_ROOT / "prep"

# Match native Dawn toggles while disabling vsync, frame caps, and background throttling.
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
# Chrome on Linux exposes WebGPU only through its Vulkan backend.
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
	"""Locates a Chrome executable from the explicit path, NAB_CHROME, the pinned cache, or PATH."""
	if explicit:
		return explicit
	if env_chrome := os.environ.get("NAB_CHROME"):
		return env_chrome
	pinned = sorted(CHROME_CACHE.glob("*/chrome-*/chrome"))
	if pinned:
		return str(pinned[-1])
	for name in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser", "helium", "brave"):
		if path := shutil.which(name):
			return path
	sys.exit("no Chrome found: pass --chrome, set NAB_CHROME, or run web/fetch_chrome.py")


def find_nab_prep() -> pathlib.Path:
	"""Locates the native nab-prep helper binary from NAB_PREP or local build directories."""
	if env_prep := os.environ.get("NAB_PREP"):
		candidate = pathlib.Path(env_prep)
		if candidate.exists():
			return candidate
	for candidate in (ROOT / "build" / "harness" / "nab-prep", ROOT / "build-lvk" / "harness" / "nab-prep"):
		if candidate.exists():
			return candidate
	sys.exit("nab-prep helper is missing; run: cmake --build build --target nab-prep")


def chrome_version(chrome: str) -> str:
	"""Returns the version string reported by the Chrome executable."""
	try:
		return subprocess.run([chrome, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
	except (OSError, subprocess.TimeoutExpired):
		return "unknown"


def die_with_parent() -> None:
	"""Configures Chrome to terminate with this process so run_all.py timeouts leave no browser behind."""
	if sys.platform.startswith("linux"):
		ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
	os.setpgrp()


def native_host() -> dict:
	"""Collects host fields unavailable inside the browser from the machine running Chrome."""
	output = {"os": platform.system(), "kernel": platform.release(), "cpu_arch": platform.machine()}
	try:
		for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
			if line.startswith("model name"):
				output["cpu"] = line.split(":", 1)[1].strip()
				break
	except OSError:
		pass
	for key, path in (
		("cpu_governor", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
		("platform_profile", "/sys/firmware/acpi/platform_profile"),
	):
		try:
			output[key] = pathlib.Path(path).read_text().strip()
		except OSError:
			pass
	return output


def wasm_asset_inputs(test_name: str | None) -> list[tuple[pathlib.Path, str]]:
	"""Lists files an Emscripten build reads via virtual paths at NAB_ASSET_DIR or NAB_SOURCE_DIR."""
	staged: list[tuple[pathlib.Path, str]] = []
	directories: list[pathlib.Path] = []
	files: list[pathlib.Path] = []
	if test_name == "sponza":
		directories = [ASSETS_DIR / "sponza", ASSETS_DIR / "sky"]
		files = sorted((ROOT / "tests" / "reference").glob("sponza*.png"))
	elif test_name == "bistro":
		directories = [ASSETS_DIR / "bistro", ASSETS_DIR / "sky"]
		files = sorted((ROOT / "tests" / "reference").glob("bistro*.png"))
	elif test_name == "gpt2":
		directories = [ASSETS_DIR / "gpt2"]
		files = sorted((ROOT / "tests" / "reference").glob("gpt2*"))
	for directory in directories:
		if directory.exists():
			for file_path in sorted(directory.rglob("*")):
				if file_path.is_file():
					resolved = file_path.resolve()
					staged.append((resolved, str(resolved)))
	for file_path in files:
		if file_path.is_file():
			resolved = file_path.resolve()
			staged.append((resolved, str(resolved)))
	return staged


def split_args(harness_arguments: list[str], is_wasm: bool):
	"""Translates harness file arguments for the browser filesystem and records host paths for server-side verification."""
	forwarded: list[str] = []
	inputs: list[tuple[pathlib.Path, str]] = []
	outputs: dict[str, str] = {}
	out_json = None
	reference_host = None
	dump_host = None
	test_name = None
	params: list[str] = []
	verify_enabled = True
	index = 0
	while index < len(harness_arguments):
		argument = harness_arguments[index]
		value = harness_arguments[index + 1] if index + 1 < len(harness_arguments) else None
		if argument == "--out" and value is not None:
			out_json = value
			index += 2
			continue
		if argument == "--test" and value is not None:
			test_name = value
			forwarded += [argument, value]
			index += 2
			continue
		if argument == "--param" and value is not None:
			params.append(value)
			forwarded += [argument, value]
			index += 2
			continue
		if argument == "--no-verify":
			verify_enabled = False
			forwarded.append(argument)
			index += 1
			continue
		if argument == "--reference" and value is not None:
			reference_host = str(pathlib.Path(value).resolve())
			if is_wasm:
				virtual_path = f"/nab/in/{len(inputs)}{pathlib.Path(value).suffix}"
				inputs.append((pathlib.Path(value).resolve(), virtual_path))
				forwarded += [argument, virtual_path]
			else:
				forwarded += [argument, "/nab/host-reference"]
			index += 2
			continue
		if argument == "--dump-image" and value is not None:
			dump_host = str(pathlib.Path(value).resolve())
			if is_wasm:
				virtual_path = f"/nab/out/{len(outputs)}.png"
				outputs[virtual_path] = value
				forwarded += [argument, virtual_path]
			else:
				forwarded += [argument, "/nab/host-dump"]
			index += 2
			continue
		forwarded.append(argument)
		index += 1
	if is_wasm:
		inputs.extend(wasm_asset_inputs(test_name))
	metadata = {
		"test": test_name,
		"params": params,
		"reference": reference_host,
		"dump_image": dump_host,
		"verify": verify_enabled,
	}
	return forwarded, inputs, outputs, out_json, metadata


def build_prep_blob(kind: str, query: dict[str, list[str]]) -> pathlib.Path:
	"""Builds or retrieves a cached binary scene or plan blob using nab-prep."""
	nab_prep = find_nab_prep()
	PREP_CACHE.mkdir(parents=True, exist_ok=True)
	key_object = {
		"prep_mtime": nab_prep.stat().st_mtime_ns,
		"kind": kind,
		"query": sorted((key, sorted(values)) for key, values in query.items()),
	}
	digest = hashlib.sha256(json.dumps(key_object).encode()).hexdigest()[:24]
	cached = PREP_CACHE / f"{kind}-{digest}.nab"
	if cached.exists():
		return cached

	command = [str(nab_prep), kind]
	if kind == "scene":
		which = query.get("which", ["sponza"])[0]
		command += ["--which", which]
	elif kind == "plan":
		test = query.get("test", [""])[0]
		command += ["--test", test]
	else:
		raise ValueError(f"unknown prep kind: {kind}")

	for key, values in sorted(query.items()):
		if key in ("which", "test"):
			continue
		for value in values:
			command += ["--param", f"{key}={value}"]

	file_descriptor, temporary_name = tempfile.mkstemp(prefix=f"{kind}-", suffix=".nab", dir=str(PREP_CACHE))
	os.close(file_descriptor)
	temporary_path = pathlib.Path(temporary_name)
	try:
		process = subprocess.run(command + ["--out", str(temporary_path)], capture_output=True, text=True)
		if process.returncode != 0:
			temporary_path.unlink(missing_ok=True)
			raise RuntimeError(process.stderr.strip() or f"nab-prep {kind} exited with {process.returncode}")
		temporary_path.replace(cached)
	except Exception:
		temporary_path.unlink(missing_ok=True)
		raise
	return cached


def run_verify_request(rgba: bytes, query: dict[str, list[str]], metadata: dict) -> tuple[bytes, int]:
	"""Runs nab-prep verify on raw RGBA pixels and returns the JSON response body and HTTP status code."""
	width = int(query.get("width", ["0"])[0])
	height = int(query.get("height", ["0"])[0])
	tier3 = query.get("tier3", ["0"])[0] == "1"
	nab_prep = find_nab_prep()
	with tempfile.NamedTemporaryFile(prefix="nab-rgba-", suffix=".raw") as temporary_file:
		temporary_file.write(rgba)
		temporary_file.flush()
		command = [
			str(nab_prep),
			"verify",
			"--test",
			metadata["test"] or "",
			"--width",
			str(width),
			"--height",
			str(height),
			"--rgba",
			temporary_file.name,
		]
		for param in metadata["params"]:
			command += ["--param", param]
		if metadata["reference"]:
			command += ["--reference", metadata["reference"]]
		if metadata["dump_image"]:
			pathlib.Path(metadata["dump_image"]).parent.mkdir(parents=True, exist_ok=True)
			command += ["--dump-image", metadata["dump_image"]]
		if not metadata["verify"]:
			command.append("--no-verify")
		if tier3:
			command.append("--tier3")
		process = subprocess.run(command, capture_output=True, text=True)
		if process.returncode != 0:
			error_message = process.stderr.strip() or "nab-prep verify failed"
			return json.dumps({"ok": False, "error": error_message}).encode(), 500
		return process.stdout.strip().encode(), 200


class Handler(http.server.BaseHTTPRequestHandler):
	"""HTTP handler serving runner assets, pre-parsed blobs, verification, and report collection."""
	server: Server

	def log_message(self, *_) -> None:
		"""Suppresses default HTTP server request logging."""
		pass

	def send_body(self, body: bytes, content_type: str, code: int = 200) -> None:
		"""Sends an in-memory HTTP response with cross-origin isolation headers."""
		self.send_response(code)
		self.send_header("Content-Type", content_type)
		self.send_header("Content-Length", str(len(body)))
		self.send_header("Cross-Origin-Opener-Policy", "same-origin")
		self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
		self.send_header("Cross-Origin-Resource-Policy", "same-origin")
		self.send_header("Cache-Control", "no-store")
		self.end_headers()
		self.wfile.write(body)

	def send_file(self, path: pathlib.Path) -> None:
		"""Streams a local file with cross-origin isolation headers or sends 404 on I/O failure."""
		try:
			stat_result = path.stat()
			with open(path, "rb") as handle:
				self.send_response(200)
				self.send_header("Content-Type", MIME_TYPES.get(path.suffix.lower(), "application/octet-stream"))
				self.send_header("Content-Length", str(stat_result.st_size))
				self.send_header("Cross-Origin-Opener-Policy", "same-origin")
				self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
				self.send_header("Cross-Origin-Resource-Policy", "same-origin")
				self.send_header("Cache-Control", "no-store")
				self.end_headers()
				shutil.copyfileobj(handle, self.wfile, length=1024 * 1024)
		except OSError:
			self.send_body(b"not found", "text/plain", 404)

	def do_GET(self) -> None:
		"""Handles GET requests for the runner page, config, module binaries, assets, and prep blobs."""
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
			relative_path = path.removeprefix("/assets/")
			target = (ASSETS_DIR / relative_path).resolve()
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
			except Exception as error:
				self.send_body(str(error).encode(), "text/plain", 500)
		else:
			self.send_body(b"not found", "text/plain", 404)

	def do_POST(self) -> None:
		"""Handles POST requests for server-side image verification and final benchmark reports."""
		parsed = urllib.parse.urlsplit(self.path)
		if parsed.path == "/verify":
			length = int(self.headers.get("Content-Length", 0))
			rgba = self.rfile.read(length)
			query = urllib.parse.parse_qs(parsed.query)
			body, status_code = run_verify_request(rgba, query, self.server.meta)
			self.send_body(body, "application/json", status_code)
			return

		if parsed.path != "/report":
			self.send_body(b"not found", "text/plain", 404)
			return
		length = int(self.headers.get("Content-Length", 0))
		self.server.report = json.loads(self.rfile.read(length))
		self.send_body(b"ok", "text/plain")
		self.server.done.set()


class Server(http.server.ThreadingHTTPServer):
	"""Local HTTP server coordinating browser execution and report collection."""
	daemon_threads = True

	def __init__(self, module: pathlib.Path, config: dict, inputs: list[tuple[pathlib.Path, str]], meta: dict):
		"""Initializes the ephemeral localhost server and shared report synchronization state."""
		super().__init__(("127.0.0.1", 0), Handler)
		self.module = module
		self.config = config
		self.inputs = {f"/in/{index}": path for index, (path, _) in enumerate(inputs)}
		self.meta = meta
		self.prep_lock = threading.Lock()
		self.report = None
		self.done = threading.Event()


def run_browser(chrome: str, flags: list[str], url: str, server: Server, options: argparse.Namespace) -> dict | None:
	"""Launches Chrome against the local server and waits until the page posts a report or times out."""
	with tempfile.TemporaryDirectory(prefix="nab-chrome-") as temporary_dir:
		log_path = pathlib.Path(options.chrome_log) if options.chrome_log else pathlib.Path(temporary_dir) / "chrome.log"
		command = [chrome, f"--user-data-dir={pathlib.Path(temporary_dir) / 'profile'}", *flags, url]
		with open(log_path, "w") as log_handle:
			browser = subprocess.Popen(
				command,
				stdout=log_handle,
				stderr=subprocess.STDOUT,
				stdin=subprocess.DEVNULL,
				preexec_fn=die_with_parent,
			)
		timed_out = False
		waited = 0.0
		try:
			while not server.done.wait(0.5) and browser.poll() is None:
				waited += 0.5
				if waited >= options.timeout:
					timed_out = True
					break
		finally:
			if not options.keep_open:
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
			reason = "timed out" if timed_out else f"exited with {browser.returncode}"
			tail = log_path.read_text(errors="replace")[-3000:]
			sys.stderr.write(f"browser {reason} before the page reported a result; its log ends:\n{tail}\n")
		return report


def finalize_report(
	report: dict,
	outputs: dict[str, str],
	chrome: str,
	flags: list[str],
	headed: bool,
	out_json: str | None,
) -> int:
	"""Writes staged output files, enriches JSON results with host and browser metadata, and returns the exit code."""
	sys.stderr.write("".join(line + "\n" for line in report.get("stderr", [])))
	for virtual_path, data in report.get("files", {}).items():
		if virtual_path in outputs and data is not None:
			pathlib.Path(outputs[virtual_path]).parent.mkdir(parents=True, exist_ok=True)
			pathlib.Path(outputs[virtual_path]).write_bytes(base64.b64decode(data))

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
		# Pass through non-JSON stdout from --list, --help, or an early crash.
		sys.stdout.write("".join(line + "\n" for line in report.get("stdout", [])))
		if report.get("error"):
			sys.stderr.write(f"page error: {report['error']}\n")
		if code:
			return code
		if report.get("error"):
			return 1
		return 0

	result.setdefault("host", {}).update(native_host())
	result.setdefault("config", {})["browser"] = {
		"binary": chrome,
		"version": chrome_version(chrome),
		"flags": flags,
		"headless": not headed,
	}
	module_load_ns = float(report.get("module_load_ns") or 0.0)
	if "startup" in result and module_load_ns > 0:
		result["startup"]["module_load_ns"] = module_load_ns
		result["startup"]["browser_cold_ns"] = module_load_ns + float(result["startup"].get("to_first_frame_ns", 0.0))

	text = json.dumps(result) + "\n"
	if out_json:
		pathlib.Path(out_json).parent.mkdir(parents=True, exist_ok=True)
		pathlib.Path(out_json).write_text(text)
	else:
		sys.stdout.write(text)
	return code


def main() -> int:
	"""CLI entry point for launching a browser benchmark backend in Chrome."""
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--module", required=True, help="the backend's browser output, build-{web,js}/bin/nab-<backend>.js")
	parser.add_argument("--chrome", help="Chrome binary (default: $NAB_CHROME, then web/fetch_chrome.py's, then PATH)")
	parser.add_argument("--headed", action="store_true", help="show the browser window instead of running headless")
	parser.add_argument("--keep-open", action="store_true", help="leave the browser running after the result (implies --headed)")
	parser.add_argument("--chrome-log", help="write Chrome's own output here")
	parser.add_argument("--timeout", type=float, default=3600, help="seconds before giving up on the page")
	options, harness_arguments = parser.parse_known_args()

	module = pathlib.Path(options.module).resolve()
	if not module.exists():
		sys.exit(f"{module} is missing")
	is_wasm = module.with_suffix(".wasm").exists()
	chrome = find_chrome(options.chrome)
	forwarded_args, inputs, outputs, out_json, metadata = split_args(harness_arguments, is_wasm)
	config = {
		"module": f"/bin/{module.name}",
		"is_wasm": is_wasm,
		"args": forwarded_args,
		"inputs": [[f"/in/{index}", virtual_path] for index, (_, virtual_path) in enumerate(inputs)],
		"outputs": list(outputs),
	}

	server = Server(module, config, inputs, metadata)
	threading.Thread(target=server.serve_forever, daemon=True).start()
	url = f"http://127.0.0.1:{server.server_address[1]}/runner.html"

	flags = list(CHROME_FLAGS)
	if sys.platform.startswith("linux"):
		flags += LINUX_FLAGS
	headed = options.headed or options.keep_open
	if not headed:
		flags.append("--headless=new")
		if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
			flags.append("--disable-vulkan-surface")

	report = run_browser(chrome, flags, url, server, options)
	if report is None:
		return 1
	return finalize_report(report, outputs, chrome, flags, headed, out_json)


if __name__ == "__main__":
	sys.exit(main())
