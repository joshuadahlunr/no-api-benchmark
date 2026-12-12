#!/usr/bin/env python3
"""Measures Table 2 deployment and ergonomics metrics across native and browser backends.

Collects native binary sizes, browser WASM / Slang-WASM / JS bundle sizes (raw and gzip -9), framework-versus-workload bundle attribution, and backend LOC.
When result JSON files are supplied, also populates cold and warm pipeline creation times and cold time-to-first-frame medians.

Usage: python3 scripts/deployment.py [--out DIR] [--quiet] [results...]
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import pathlib
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

CODE_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp", ".slang", ".ts", ".js"}


def count_loc(paths: list[pathlib.Path]) -> int:
	"""Counts non-empty, non-comment source lines across the given paths."""
	total = 0
	for path in paths:
		if not path.exists():
			continue
		files = [path] if path.is_file() else [file_path for file_path in sorted(path.rglob("*")) if file_path.is_file() and file_path.suffix in CODE_SUFFIXES]
		for file_path in files:
			in_block = False
			for raw_line in file_path.read_text(errors="replace").splitlines():
				stripped = raw_line.strip()
				if not stripped:
					continue
				if in_block:
					if "*/" in stripped:
						in_block = False
						remainder = stripped.split("*/", 1)[1].strip()
						if remainder and not remainder.startswith("//"):
							total += 1
					continue
				if stripped.startswith("//"):
					continue
				if stripped.startswith("/*"):
					if "*/" not in stripped[2:]:
						in_block = True
					else:
						remainder = stripped.split("*/", 1)[1].strip()
						if remainder and not remainder.startswith("//"):
							total += 1
					continue
				total += 1
	return total


def gzip_size(data: bytes) -> int:
	"""Returns the deterministic level-9 gzip compressed byte count for data."""
	return len(gzip.compress(data, compresslevel=9, mtime=0))


def stripped_size(binary: pathlib.Path) -> int | None:
	"""Returns the stripped byte size of a native binary using the system strip executable."""
	strip_binary = shutil.which("strip")
	if not strip_binary or not binary.exists():
		return None
	with tempfile.NamedTemporaryFile(prefix="nab-strip-", delete=True) as temporary_file:
		shutil.copy2(binary, temporary_file.name)
		process = subprocess.run([strip_binary, "-s", temporary_file.name], capture_output=True)
		if process.returncode != 0:
			return None
		return pathlib.Path(temporary_file.name).stat().st_size


def esbuild_framework_input_bytes(meta_path: pathlib.Path, package_prefix: str) -> tuple[int, int]:
	"""Returns (framework bytesInOutput, application bytesInOutput) parsed from an esbuild metafile."""
	if not meta_path.exists():
		return 0, 0
	meta = json.loads(meta_path.read_text())
	framework_bytes = 0
	application_bytes = 0
	for output_info in meta.get("outputs", {}).values():
		for input_path, input_info in output_info.get("inputs", {}).items():
			byte_count = int(input_info.get("bytesInOutput", 0))
			if f"node_modules/{package_prefix}" in input_path or "node_modules/" in input_path:
				framework_bytes += byte_count
			else:
				application_bytes += byte_count
	return framework_bytes, application_bytes


def find_native_slang_lib() -> pathlib.Path | None:
	"""Locates the prebuilt native Slang compiler shared library under build/_deps."""
	candidates = sorted((ROOT / "build" / "_deps").glob("slang_prebuilt-src/lib/libslang-compiler.so*"))
	for candidate in candidates:
		if candidate.is_file() and not candidate.is_symlink():
			return candidate
	for candidate in candidates:
		if candidate.exists():
			return candidate.resolve()
	return None


def native_backend_specs(
	shared_noapi_loc: int,
	shared_vk_loc: int,
	shared_wgpu_loc: int,
	shared_slang_loc: int,
) -> list[dict]:
	"""Builds the ordered native backend descriptors used for LOC and binary size collection."""
	shader_loc = str(shared_slang_loc)
	entries = [
		("vulkan-1.4", ROOT / "build" / "bin" / "nab-vulkan-1.4", count_loc([ROOT / "backends" / "vulkan"]), shared_vk_loc, False),
		("vulkan", ROOT / "build" / "bin" / "nab-vulkan", count_loc([ROOT / "backends" / "vulkan"]), shared_vk_loc, False),
		("noapi-vulkan", ROOT / "build" / "bin" / "nab-noapi-vulkan", count_loc([ROOT / "backends" / "noapi-vulkan"]) + shared_noapi_loc, 0, True),
		("nographicsapi", ROOT / "build-nga" / "bin" / "nab-nographicsapi", count_loc([ROOT / "backends" / "nographicsapi"]), 0, False),
		("lightweightvk", ROOT / "build-lvk" / "bin" / "nab-lightweightvk", count_loc([ROOT / "backends" / "lightweightvk"]), 0, False),
		("webgpu-dawn", ROOT / "build" / "bin" / "nab-webgpu-dawn", count_loc([ROOT / "backends" / "webgpu-dawn"]), shared_wgpu_loc, False),
		("noapi-webgpu", ROOT / "build" / "bin" / "nab-noapi-webgpu", count_loc([ROOT / "backends" / "noapi-webgpu"]) + shared_noapi_loc, 0, True),
	]
	specs = []
	for backend, binary, loc, shared_loc, links_slang_so in entries:
		spec = {
			"backend": backend,
			"tier": "Tier 1 (Native)",
			"kind": "native",
			"binary": binary,
			"loc": loc,
			"shared_loc": shared_loc,
			"shader_loc": shader_loc,
		}
		if links_slang_so:
			spec["links_slang_so"] = True
		specs.append(spec)
	return specs


def browser_backend_specs(
	shared_noapi_loc: int,
	shared_wgpu_loc: int,
	shared_js_wgpu_loc: int,
	shared_slang_loc: int,
	dawn_wasm: pathlib.Path,
) -> list[dict]:
	"""Builds the ordered browser WASM and JS backend descriptors for LOC and bundle size collection."""
	return [
		{
			"backend": "webgpu-dawn-chrome",
			"tier": "Tier 2 (Browser)",
			"kind": "wasm",
			"js": ROOT / "build-web" / "bin" / "nab-webgpu-dawn.js",
			"wasm": dawn_wasm,
			"loc": count_loc([ROOT / "backends" / "webgpu-dawn"]),
			"shared_loc": shared_wgpu_loc,
			"shader_loc": str(shared_slang_loc),
			"has_slang_wasm": False,
		},
		{
			"backend": "noapi-webgpu-chrome",
			"tier": "Tier 2 (Browser)",
			"kind": "wasm",
			"js": ROOT / "build-web" / "bin" / "nab-noapi-webgpu.js",
			"wasm": ROOT / "build-web" / "bin" / "nab-noapi-webgpu.wasm",
			"loc": count_loc([ROOT / "backends" / "noapi-webgpu"]) + shared_noapi_loc,
			"shared_loc": 0,
			"shader_loc": str(shared_slang_loc),
			"has_slang_wasm": True,
		},
		{
			"backend": "typegpu-chrome",
			"tier": "Tier 2 (Browser)",
			"kind": "js",
			"js": ROOT / "build-js" / "bin" / "nab-typegpu.js",
			"meta": ROOT / "build-js" / "meta-typegpu.json",
			"pkg": "typegpu",
			"loc": count_loc([ROOT / "web" / "src" / "backends" / "typegpu", ROOT / "web" / "src" / "entries" / "typegpu.ts"]),
			"shared_loc": shared_js_wgpu_loc,
			"shader_loc": "inline ('use gpu')",
		},
		{
			"backend": "webgpu-js-chrome",
			"tier": "Tier 2 (Browser)",
			"kind": "js",
			"js": ROOT / "build-js" / "bin" / "nab-webgpu-js.js",
			"meta": ROOT / "build-js" / "meta-webgpu-js.json",
			"pkg": "",
			"loc": count_loc([ROOT / "web" / "src" / "backends" / "webgpu-js", ROOT / "web" / "src" / "entries" / "webgpu-js.ts"]),
			"shared_loc": shared_js_wgpu_loc,
			"shader_loc": str(shared_slang_loc),
		},
		{
			"backend": "threejs-chrome",
			"tier": "Tier 3 (Engine)",
			"kind": "js",
			"js": ROOT / "build-js" / "bin" / "nab-threejs.js",
			"meta": ROOT / "build-js" / "meta-threejs.json",
			"pkg": "three",
			"loc": count_loc([ROOT / "web" / "src" / "backends" / "threejs", ROOT / "web" / "src" / "entries" / "threejs.ts"]),
			"shared_loc": shared_js_wgpu_loc,
			"shader_loc": "inline (TSL + engine)",
		},
	]


def build_backend_specs(
	shared_noapi_loc: int,
	shared_vk_loc: int,
	shared_wgpu_loc: int,
	shared_js_wgpu_loc: int,
	shared_slang_loc: int,
	dawn_wasm: pathlib.Path,
) -> list[dict]:
	"""Builds the ordered backend descriptor table used to collect LOC and artifact size metrics."""
	return (
		native_backend_specs(shared_noapi_loc, shared_vk_loc, shared_wgpu_loc, shared_slang_loc)
		+ browser_backend_specs(shared_noapi_loc, shared_wgpu_loc, shared_js_wgpu_loc, shared_slang_loc, dawn_wasm)
	)


def measure_backend_row(
	spec: dict,
	slang_so_raw: int | None,
	slang_so_gzip: int | None,
	dawn_wasm_raw: int,
	dawn_wasm_gzip: int,
) -> dict:
	"""Measures raw, stripped or framework, and gzipped artifact sizes for one backend spec."""
	row: dict = {
		"backend": spec["backend"],
		"tier": spec["tier"],
		"artifact_kind": spec["kind"],
		"backend_loc": spec["loc"],
		"shared_glue_loc": spec["shared_loc"],
		"shader_loc": spec["shader_loc"],
		"raw_bytes": None,
		"stripped_or_framework_bytes": None,
		"gzip_bytes": None,
		"runtime_slang_so_raw_bytes": slang_so_raw if spec.get("links_slang_so") else None,
		"runtime_slang_so_gzip_bytes": slang_so_gzip if spec.get("links_slang_so") else None,
		"js_raw_bytes": None,
		"js_gzip_bytes": None,
		"wasm_raw_bytes": None,
		"wasm_gzip_bytes": None,
		"slang_noapi_wasm_delta_raw_bytes": None,
		"slang_noapi_wasm_delta_gzip_bytes": None,
	}
	if spec["kind"] == "native":
		binary_path: pathlib.Path = spec["binary"]
		if binary_path.exists():
			data = binary_path.read_bytes()
			row["raw_bytes"] = len(data)
			row["stripped_or_framework_bytes"] = stripped_size(binary_path)
			row["gzip_bytes"] = gzip_size(data)
	elif spec["kind"] == "wasm":
		js_path: pathlib.Path = spec["js"]
		wasm_path: pathlib.Path = spec["wasm"]
		if js_path.exists() and wasm_path.exists():
			js_bytes = js_path.read_bytes()
			wasm_bytes = wasm_path.read_bytes()
			js_gzip = gzip_size(js_bytes)
			wasm_gzip = gzip_size(wasm_bytes)
			row["js_raw_bytes"] = len(js_bytes)
			row["js_gzip_bytes"] = js_gzip
			row["wasm_raw_bytes"] = len(wasm_bytes)
			row["wasm_gzip_bytes"] = wasm_gzip
			row["raw_bytes"] = len(js_bytes) + len(wasm_bytes)
			row["gzip_bytes"] = js_gzip + wasm_gzip
			if spec.get("has_slang_wasm") and dawn_wasm_raw > 0:
				# Both Emscripten builds share harness libraries, so the delta isolates no-api plus Slang-WASM.
				row["slang_noapi_wasm_delta_raw_bytes"] = len(wasm_bytes) - dawn_wasm_raw
				row["slang_noapi_wasm_delta_gzip_bytes"] = wasm_gzip - dawn_wasm_gzip
	elif spec["kind"] == "js":
		js_path = spec["js"]
		if js_path.exists():
			js_bytes = js_path.read_bytes()
			js_gzip = gzip_size(js_bytes)
			framework_bytes, _ = esbuild_framework_input_bytes(spec["meta"], spec["pkg"])
			row["js_raw_bytes"] = len(js_bytes)
			row["js_gzip_bytes"] = js_gzip
			row["raw_bytes"] = len(js_bytes)
			row["stripped_or_framework_bytes"] = framework_bytes
			row["gzip_bytes"] = js_gzip
	return row


def collect_backend_rows() -> list[dict]:
	"""Collects LOC and binary or bundle size rows for all benchmarked backends."""
	shared_noapi_loc = count_loc([ROOT / "backends" / "noapi"])
	shared_vk_loc = count_loc([ROOT / "backends" / "common" / "vk_device.h", ROOT / "backends" / "common" / "vk_device.cpp"])
	shared_wgpu_loc = count_loc([ROOT / "backends" / "common" / "wgpu_device.h", ROOT / "backends" / "common" / "wgpu_device.cpp"])
	shared_js_wgpu_loc = count_loc([ROOT / "web" / "src" / "harness" / "wgpu.ts"])
	shared_slang_loc = count_loc([ROOT / "shaders" / "common"])

	slang_so = find_native_slang_lib()
	slang_so_raw = slang_so.stat().st_size if slang_so else None
	slang_so_gzip = gzip_size(slang_so.read_bytes()) if slang_so else None

	dawn_wasm = ROOT / "build-web" / "bin" / "nab-webgpu-dawn.wasm"
	dawn_wasm_raw = dawn_wasm.stat().st_size if dawn_wasm.exists() else 0
	dawn_wasm_gzip = gzip_size(dawn_wasm.read_bytes()) if dawn_wasm.exists() else 0

	specs = build_backend_specs(
		shared_noapi_loc,
		shared_vk_loc,
		shared_wgpu_loc,
		shared_js_wgpu_loc,
		shared_slang_loc,
		dawn_wasm,
	)
	return [measure_backend_row(spec, slang_so_raw, slang_so_gzip, dawn_wasm_raw, dawn_wasm_gzip) for spec in specs]


def attach_timing_metrics(rows: list[dict], result_paths: list[pathlib.Path]) -> None:
	"""Populates cold and warm pipeline creation and time-to-first-frame medians from result JSON files."""
	if not result_paths:
		return
	pipeline_times: dict[tuple[str, str, str], list[float]] = collections.defaultdict(list)
	ttff_drawcalls: dict[str, list[float]] = collections.defaultdict(list)
	cold_browser_drawcalls: dict[str, list[float]] = collections.defaultdict(list)
	module_load_all: dict[str, list[float]] = collections.defaultdict(list)
	cold_browser_sponza: dict[str, list[float]] = collections.defaultdict(list)

	for path in result_paths:
		if not path.exists():
			continue
		data = json.loads(path.read_text())
		for run in data.get("runs", []):
			if run.get("status") != "ok":
				continue
			backend = run["backend"]
			test_name = run["test"]
			params = run.get("params", {})
			startup = run.get("startup", {})
			if module_load_ns := startup.get("module_load_ns"):
				module_load_all[backend].append(module_load_ns / 1e6)
			if test_name == "pipeline_create":
				median_ns = run.get("metrics", {}).get("cpu_ns", {}).get("median")
				if median_ns:
					pipeline_times[(backend, params.get("kind", ""), params.get("cache", ""))].append(median_ns / 1e6)
			elif test_name == "drawcalls":
				if ttff_ns := startup.get("to_first_frame_ns"):
					ttff_drawcalls[backend].append(ttff_ns / 1e6)
				if browser_cold_ns := startup.get("browser_cold_ns"):
					cold_browser_drawcalls[backend].append(browser_cold_ns / 1e6)
			elif test_name == "sponza":
				if browser_cold_ns := startup.get("browser_cold_ns"):
					cold_browser_sponza[backend].append(browser_cold_ns / 1e6)

	def median_or_none(values: list[float]) -> float | None:
		return round(statistics.median(values), 3) if values else None

	for row in rows:
		backend = row["backend"]
		row["pipeline_cold_gfx_ms"] = median_or_none(pipeline_times[(backend, "graphics", "cold")])
		row["pipeline_warm_gfx_ms"] = median_or_none(pipeline_times[(backend, "graphics", "warm")])
		row["pipeline_cold_cs_ms"] = median_or_none(pipeline_times[(backend, "compute", "cold")])
		row["pipeline_warm_cs_ms"] = median_or_none(pipeline_times[(backend, "compute", "warm")])
		row["ttff_drawcalls_ms"] = median_or_none(ttff_drawcalls[backend])
		row["browser_module_load_ms"] = median_or_none(module_load_all[backend])
		row["browser_cold_ttff_drawcalls_ms"] = median_or_none(cold_browser_drawcalls[backend])
		row["browser_cold_ttff_sponza_ms"] = median_or_none(cold_browser_sponza[backend])


def fmt_size(size_bytes: int | None) -> str:
	"""Formats a byte count in B, KiB, or MiB for Markdown display."""
	if size_bytes is None:
		return "—"
	if size_bytes >= 1024 * 1024:
		return f"{size_bytes / (1024 * 1024):.2f} MiB"
	if size_bytes >= 1024:
		return f"{size_bytes / 1024:.1f} KiB"
	return f"{size_bytes} B"


def fmt_ms(milliseconds: float | None) -> str:
	"""Formats a millisecond duration for Markdown display."""
	return f"{milliseconds:.2f} ms" if milliseconds is not None else "—"


def write_deployment_outputs(rows: list[dict], output_dir: pathlib.Path) -> pathlib.Path:
	"""Writes deployment metric rows to deployment.csv in output_dir."""
	output_dir.mkdir(parents=True, exist_ok=True)
	csv_path = output_dir / "deployment.csv"
	if not rows:
		return csv_path
	fields = list(rows[0].keys())
	with csv_path.open("w", newline="") as handle:
		writer = csv.DictWriter(handle, fieldnames=fields)
		writer.writeheader()
		for row in rows:
			writer.writerow(row)
	return csv_path


def print_markdown_summary(rows: list[dict]) -> None:
	"""Prints a Markdown table summarizing deployment metrics to stdout."""
	has_timings = any(row.get("ttff_drawcalls_ms") is not None or row.get("browser_cold_ttff_sponza_ms") is not None for row in rows)
	headers = ["Backend", "Tier", "Host LOC (+glue)", "Shader LOC", "Raw Size", "Gzip (-9)", "Compiler / Framework Share"]
	if has_timings:
		headers += ["Pipe Cold/Warm Gfx", "TTFF (drawcalls)", "Browser Cold TTFF"]
	print("| " + " | ".join(headers) + " |")
	alignments = ["---", "---", "---:", "---:", "---:", "---:", "---:"] + (["---:", "---:", "---:"] if has_timings else [])
	print("|" + "|".join(alignments) + "|")
	for row in rows:
		loc_text = f"{row['backend_loc']}" + (f" (+{row['shared_glue_loc']})" if row["shared_glue_loc"] else "")
		delta_text = "—"
		if row["slang_noapi_wasm_delta_raw_bytes"] is not None:
			delta_text = f"Slang+noapi WASM Δ: {fmt_size(row['slang_noapi_wasm_delta_raw_bytes'])} / {fmt_size(row['slang_noapi_wasm_delta_gzip_bytes'])} gz"
		elif row["runtime_slang_so_raw_bytes"] is not None:
			delta_text = f"+libslang.so: {fmt_size(row['runtime_slang_so_raw_bytes'])} / {fmt_size(row['runtime_slang_so_gzip_bytes'])} gz"
		elif row["artifact_kind"] == "js" and row["stripped_or_framework_bytes"] is not None:
			delta_text = f"npm deps: {fmt_size(row['stripped_or_framework_bytes'])}"
		columns = [
			f"`{row['backend']}`",
			row["tier"],
			loc_text,
			str(row["shader_loc"]),
			fmt_size(row["raw_bytes"]),
			fmt_size(row["gzip_bytes"]),
			delta_text,
		]
		if has_timings:
			cold_graphics = row.get("pipeline_cold_gfx_ms")
			warm_graphics = row.get("pipeline_warm_gfx_ms")
			if cold_graphics is not None and warm_graphics is not None:
				pipeline_text = f"{cold_graphics:.2f} / {warm_graphics:.3f} ms"
			else:
				pipeline_text = "—"
			browser_cold = row.get("browser_cold_ttff_drawcalls_ms")
			if browser_cold is not None:
				browser_cold_text = fmt_ms(browser_cold)
			elif row.get("browser_cold_ttff_sponza_ms") is not None:
				browser_cold_text = f"{row['browser_cold_ttff_sponza_ms']:.0f} ms (Sponza)"
			else:
				browser_cold_text = "—"
			columns += [pipeline_text, fmt_ms(row.get("ttff_drawcalls_ms")), browser_cold_text]
		print("| " + " | ".join(columns) + " |")


def main() -> int:
	"""CLI entry point for generating Table 2 deployment metrics."""
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("results", nargs="*", type=pathlib.Path, help="optional run_all.py results JSON files")
	parser.add_argument("--out", type=pathlib.Path, default=ROOT / "paper" / "figures", help="directory for deployment.csv")
	parser.add_argument("--quiet", action="store_true", help="only write CSV without printing the markdown summary")
	arguments = parser.parse_args()

	rows = collect_backend_rows()
	attach_timing_metrics(rows, arguments.results)
	csv_path = write_deployment_outputs(rows, arguments.out)
	if not arguments.quiet:
		print_markdown_summary(rows)
	print(f"wrote {csv_path}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
