#!/usr/bin/env python3
"""Turns results JSON files into standalone Typst figures and summary tables.

Generated outputs:
- drawcalls_scaling.typ: CPU time per frame versus draw count, one panel per variant (Fig. B).
- overhead_heatmap.typ: Fig. A curated configurations plus large workloads relative to raw Vulkan 1.4.
- overhead_summary.typ: Geometric mean time relative to raw Vulkan 1.4 across Fig. A workloads (all, CPU, and GPU).
- overhead_heatmap_full_{cpu,gpu}.typ: Wide supplement grids across every backend and configuration per metric.
- browser_sponza.typ: Side-by-side GPU and CPU submit times on Sponza across native and browser backends.
- ablations.{typ,csv,md}: Design-section table comparing every no-api ablation directly against its shipped parent backend.
- summary.csv: Table view of every aggregated metric backing the figures.
- startup.csv: Time to first frame per backend and test split into backend, test setup, and first frame (Table 2).
- deployment.csv: Table 2 binary, bundle, LOC, and startup metrics generated via scripts/deployment.py.

Each .typ file compiles standalone (`typst compile <name>.typ <name>.pdf`) and exports `graphic` for `#import` inside a Typst paper without page breaks (`ablations.typ` also exports `ablation_table`).
Each configuration value is the median over repeats of each run's per-frame median, preserving min and max as spread.

Usage: python3 scripts/plots.py [--out DIR] [--metric {cpu,gpu,frame}] [--full-cell-width PT] [--compile {pdf,png,svg}] results...
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import pathlib
import shutil
import statistics
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASELINE = "vulkan-1.4"  # raw Vulkan 1.4, bindless (backends/vulkan/CMakeLists.txt)

# Assign each backend a fixed color and marker; native rows precede browser rows separated by a horizontal divider.
STYLE = {
	# backend -> (label, color, marker, dashed)
	"noapi-vulkan":        ("no-api (Vulkan)",          "#2a78d6", "o", False),
	"nographicsapi":       ("NoGraphicsAPI",            "#eb6834", "s", False),
	"lightweightvk":       ("LightweightVK",            "#1baf7a", "^", False),
	"igl":                 ("IGL",                      "#eda100", "D", False),
	"sdl3gpu":             ("SDL3 GPU",                 "#e87ba4", "v", False),
	"nvrhi":               ("NVRHI",                    "#008300", "P", False),
	"noapi-webgpu":        ("no-api (WebGPU, Dawn)",    "#6250d6", "X", False),
	"webgpu-wgpu":         ("wgpu-native",              "#e34948", "h", False),
	"webgpu-dawn":         ("Dawn (raw)",               "#52514e", "s", True),
	"vulkan":              ("Vulkan 1.3 (raw)",         "#8a8985", "D", True),
	"vulkan-1.4":          ("Vulkan 1.4 (bindless)",    "#0b0b0b", "o", True),
	"noapi-webgpu-chrome": ("no-api (Chrome, wasm64)",  "#8c3fb5", "P", False),
	"webgpu-dawn-chrome":  ("WebGPU (Chrome, wasm64)",  "#6c6a66", "D", True),
	"webgpu-js-chrome":    ("WebGPU (Chrome, JS)",      "#9a9893", "^", True),
	"typegpu-chrome":      ("TypeGPU (Chrome, TS)",     "#d94f70", "v", False),
	"threejs-chrome":      ("Three.js (Chrome, WebGPU)","#b07d12", "h", False),
}
ORDER = list(STYLE)
TIER3_BACKENDS: set[str] = set()  # threejs-chrome covers all 15 tests and appears across all plots

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#f0efec"
# Diverging log2(ratio) scale from 0.25x (blue, faster) to 20x (maroon, slower) around a neutral midpoint.
HEAT_MIN = 0.25
HEAT_MAX = 20.0
HEAT_STOPS = [  # (ratio vs. raw Vulkan 1.4, color)
	(0.25, "#1c5cab"),
	(0.5, "#6da7ec"),
	(0.75, "#c4d9f2"),
	(1.0, NEUTRAL),
	(1.5, "#f5cbb4"),
	(2.0, "#f0a07c"),
	(4.0, "#dc5f42"),
	(8.0, "#b3302f"),
	(20.0, "#6e1423"),
]
HEAT_TICKS = [0.25, 0.5, 1, 2, 4, 8, 20]

VARIANT_LABEL = {
	"native": "Native per-draw path",
	"push": "Push constants",
	"baseinstance": "firstInstance",
	"indirect": "Multi-draw indirect",
}

# Ablation rows built with NAB_NOAPI_ABLATIONS inherit their parent backend color as dashed lines.
ABLATION_LABEL = {
	"addradd": "64-bit address add",
	"rootbuf": "per-call root buffers",
	"samplerlookup": "sampler lookup buffer",
	"nobatch": "unbatched direct draws",
	"autosync": "automatic per-submit sync",
	"nomonocache": "no monotexture cache",
	"monoswitch": "multi-monobuffer switch",
	"heapcopy": "descriptor heap copy",
}

# Startup breakdown phases from process start to first submitted frame.
STARTUP_PARTS = ("to_first_frame_ns", "backend_ns", "test_ns", "first_frame_ns", "module_load_ns", "browser_cold_ns")

# Curated Fig. A columns: API-overhead tests measure CPU time and GPU workloads measure GPU time.
FIG_A_COLUMNS = [
	("cpu", "drawcalls", {"variant": "native", "draws": "100000"}, "Draws, direct 100k"),
	("cpu", "drawcalls", {"variant": "indirect", "draws": "100000"}, "Draws, indirect 100k"),
	("cpu", "binding_changes", {"variant": "texture", "draws": "10000", "distinct": "16"}, "Texture switches 10k"),
	("cpu", "binding_changes", {"variant": "both", "draws": "10000", "distinct": "16"}, "Pipeline+texture 10k"),
	("cpu", "create_destroy", {"kind": "buffer", "count": "100"}, "Create buffers"),
	("cpu", "create_destroy", {"kind": "texture", "count": "100"}, "Create textures"),
	# Cold reflects runtime Slang compilation; warm reflects cached pipeline creation.
	("cpu", "pipeline_create", {"kind": "graphics", "cache": "cold"}, "Create pipeline, cold"),
	("cpu", "pipeline_create", {"kind": "graphics", "cache": "warm"}, "Create pipeline, warm"),
	("cpu", "dispatch_chain", {"variant": "independent", "dispatches": "1000"}, "Dispatches 1k"),
	("cpu", "transfer", {"direction": "upload", "bytes": "16777216"}, "Upload 16 MB"),
	("cpu", "transfer", {"direction": "readback", "bytes": "16777216"}, "Readback 16 MB"),
	("gpu", "dispatch_chain", {"variant": "dependent", "dispatches": "1000"}, "Barriers 1k"),
	("gpu", "postprocess", {"passes": "16"}, "Postprocess 16"),
	("gpu", "sort", {"n": "1048576"}, "Sort 1M"),
	("gpu", "sgemm", {"n": "1024"}, "SGEMM 1024"),
	("gpu", "sponza", {"height": "1080", "samples": "1"}, "Sponza"),
	("gpu", "bistro", {"height": "1080", "samples": "1", "variant": "gpu"}, "Bistro"),
	("gpu", "cornell", {"detail": "6"}, "Cornell"),
	("gpu", "gpt2", {"tokens": "64"}, "GPT-2"),
]
FIG_A_BLOCKS = {"cpu": "API overhead: CPU time", "gpu": "GPU work: GPU time"}

# Design-section ablation table: each entry pairs a shipped design choice with its ablation and targeted workloads.
ABLATION_TABLE_SPEC = [
	(
		"noapi-vulkan",
		"nobatch",
		"Direct draw batching",
		"Unbatched direct draws",
		[
			("cpu", "drawcalls", {"variant": "native", "draws": "100000"}, "Draws, direct 100k"),
			("cpu", "binding_changes", {"variant": "texture", "draws": "10000", "distinct": "16"}, "Texture switches 10k"),
			("cpu", "sponza", {"height": "1080", "samples": "1"}, "Sponza"),
		],
	),
	(
		"noapi-vulkan",
		"heapcopy",
		"Zero-copy descriptor heap",
		"Per-bind heap copy",
		[
			("cpu", "binding_changes", {"variant": "texture", "draws": "10000", "distinct": "16"}, "Texture switches 10k"),
			("cpu", "sponza", {"height": "1080", "samples": "1"}, "Sponza"),
			("cpu", "bistro", {"height": "1080", "samples": "1", "variant": "cpu"}, "Bistro (CPU)"),
		],
	),
	(
		"noapi-vulkan",
		"addradd",
		"32-bit offset addressing",
		"64-bit address add",
		[
			("gpu", "sgemm", {"n": "1024"}, "SGEMM 1024"),
			("gpu", "sort", {"n": "1048576"}, "Sort 1M"),
			("gpu", "cornell", {"detail": "6"}, "Cornell"),
			("gpu", "gpt2", {"tokens": "64"}, "GPT-2"),
		],
	),
	(
		"noapi-webgpu",
		"nobatch",
		"Direct draw batching",
		"Unbatched direct draws",
		[
			("cpu", "drawcalls", {"variant": "native", "draws": "100000"}, "Draws, direct 100k"),
			("cpu", "binding_changes", {"variant": "texture", "draws": "10000", "distinct": "16"}, "Texture switches 10k"),
			("cpu", "sponza", {"height": "1080", "samples": "1"}, "Sponza"),
		],
	),
	(
		"noapi-webgpu",
		"rootbuf",
		"Dynamic-offset root ring",
		"Per-call root buffers",
		[
			("cpu", "drawcalls", {"variant": "native", "draws": "100000"}, "Draws, direct 100k"),
			("cpu", "dispatch_chain", {"variant": "independent", "dispatches": "1000"}, "Dispatches 1k"),
			("cpu", "sponza", {"height": "1080", "samples": "1"}, "Sponza"),
		],
	),
	(
		"noapi-webgpu",
		"samplerlookup",
		"Packed 16-bit sampler table",
		"Sampler lookup buffer",
		[
			("gpu", "sponza", {"height": "1080", "samples": "1"}, "Sponza"),
			("gpu", "bistro", {"height": "1080", "samples": "1", "variant": "gpu"}, "Bistro"),
			("gpu", "binding_changes", {"variant": "texture", "draws": "10000", "distinct": "16"}, "Texture switches 10k"),
		],
	),
	(
		"noapi-webgpu",
		"autosync",
		"Explicit gpuSyncMemory",
		"Automatic per-submit sync",
		[
			("cpu", "transfer", {"direction": "upload", "bytes": "16777216"}, "Upload 16 MB"),
			("cpu", "transfer", {"direction": "readback", "bytes": "16777216"}, "Readback 16 MB"),
			("cpu", "dispatch_chain", {"variant": "independent", "dispatches": "1000"}, "Dispatches 1k"),
			("cpu", "sponza", {"height": "1080", "samples": "1"}, "Sponza"),
		],
	),
	(
		"noapi-webgpu",
		"nomonocache",
		"Monotexture layout cache",
		"No monotexture cache",
		[
			("cpu", "create_destroy", {"kind": "texture", "count": "100"}, "Create textures"),
			("cpu", "postprocess", {"passes": "16"}, "Postprocess 16"),
			("cpu", "sponza", {"height": "1080", "samples": "1"}, "Sponza"),
		],
	),
	(
		"noapi-webgpu",
		"addradd",
		"32-bit offset addressing",
		"64-bit address add",
		[
			("gpu", "sgemm", {"n": "1024"}, "SGEMM 1024"),
			("gpu", "sort", {"n": "1048576"}, "Sort 1M"),
			("gpu", "cornell", {"detail": "6"}, "Cornell"),
			("gpu", "gpt2", {"tokens": "64"}, "GPT-2"),
		],
	),
	(
		"noapi-webgpu",
		"monoswitch",
		"Single monobuffer dispatch",
		"Multi-monobuffer switch",
		[
			("gpu", "sgemm", {"n": "1024"}, "SGEMM 1024"),
			("gpu", "sort", {"n": "1048576"}, "Sort 1M"),
			("gpu", "cornell", {"detail": "6"}, "Cornell"),
			("gpu", "gpt2", {"tokens": "64"}, "GPT-2"),
		],
	),
]

SPONZA_LADDER = [
	"vulkan-1.4",
	"noapi-vulkan",
	"webgpu-dawn",
	"noapi-webgpu",
	"webgpu-dawn-chrome",
	"webgpu-js-chrome",
	"noapi-webgpu-chrome",
	"typegpu-chrome",
	"threejs-chrome",
]


def is_web_backend(backend: str) -> bool:
	"""Returns True when backend runs inside a browser rather than natively."""
	return backend.endswith("-chrome")


def ablation_of(backend: str) -> tuple[str, str] | None:
	"""Returns the (parent backend, ablation suffix) pair for an ablation row, or None."""
	for parent in ("noapi-vulkan", "noapi-webgpu"):
		suffix = backend.removeprefix(parent + "-")
		if suffix != backend and suffix in ABLATION_LABEL:
			return parent, suffix
	return None


def style(backend: str) -> tuple[str, str, str, bool]:
	"""Returns the (label, color, marker, dashed) plot style tuple for a backend."""
	if backend in STYLE:
		return STYLE[backend]
	if ablated := ablation_of(backend):
		parent, suffix = ablated
		label, color, marker, _ = STYLE[parent]
		return (f"{label} \u2212 {ABLATION_LABEL[suffix]}", color, marker, True)
	return (backend, "#a5a49f", "o", False)


def config_key(run: dict) -> tuple:
	"""Extracts the hashable (test, sorted params) tuple identifying a run configuration."""
	return (run["test"], tuple(sorted(run.get("params", {}).items())))


def load(paths: list[pathlib.Path]) -> tuple[dict, list[str]]:
	"""Loads results JSON files and aggregates per-configuration metric medians and spreads."""
	grouped: dict = collections.defaultdict(list)
	devices = set()
	limits = {}  # run_all.py --timeout of the file each run came from
	for path in paths:
		data = json.loads(path.read_text())
		if data.get("meta", {}).get("quick"):
			print(f"note: {path} is a --quick run (10 frames); numbers are only a smoke test", file=sys.stderr)
		for run in data["runs"]:
			grouped[(run["backend"], *config_key(run))].append(run)
			limits[id(run)] = data.get("meta", {}).get("timeout_s")
			if name := run.get("device", {}).get("name"):
				devices.add(name)

	table = {}
	for key, runs in grouped.items():
		ok_runs = [run for run in runs if run.get("status") == "ok"]
		entry = {
			"status": "ok" if ok_runs else runs[0].get("status", "error"),
			"detail": "" if ok_runs else runs[0].get("detail", ""),
			"repeats": len(ok_runs),
		}
		if entry["status"] == "timeout":
			entry["timeout_s"] = limits[id(runs[0])]
		for metric in ("cpu_ns", "gpu_ns", "frame_ns"):
			medians = [run["metrics"][metric]["median"] for run in ok_runs if run["metrics"][metric]["n"]]
			if medians:
				entry[metric] = {"median": statistics.median(medians), "min": min(medians), "max": max(medians)}
		for part in STARTUP_PARTS:
			values = [run["startup"][part] for run in ok_runs if run.get("startup", {}).get(part)]
			if values:
				entry.setdefault("startup", {})[part] = statistics.median(values)
		table[key] = entry
	return table, sorted(devices)


def params_dict(params: tuple) -> dict:
	"""Converts a sorted parameter tuple back into a dictionary."""
	return dict(params)


def backends_in(table: dict) -> list[str]:
	"""Returns present backends ordered by STYLE with ablations placed immediately beneath their parent."""
	present = {key[0] for key in table}
	ordered = []
	for backend in ORDER:
		if backend in present:
			ordered.append(backend)
		ordered += sorted(candidate for candidate in present if (ablated := ablation_of(candidate)) and ablated[0] == backend)
	return ordered + sorted(present - set(ordered))


def metric_label(metric: str) -> str:
	"""Maps an internal nanosecond metric key to its display name."""
	return {"cpu_ns": "CPU", "gpu_ns": "GPU", "frame_ns": "Frame"}[metric]


def format_time(nanoseconds: float) -> str:
	"""Formats a nanosecond median compactly for heatmap cell labels."""
	for unit, scale in (("s", 1e9), ("ms", 1e6), ("\u00b5s", 1e3)):
		if nanoseconds >= scale:
			value = nanoseconds / scale
			return f"{value:.1f}{unit}" if value < 10 else f"{value:.0f}{unit}"
	return f"{nanoseconds:.0f}ns"


def column_label(test_name: str, params: tuple) -> str:
	"""Builds a compact axis label for one test configuration column."""
	param_map = params_dict(params)
	if test_name == "drawcalls":
		draws = int(param_map["draws"])
		if draws >= 1_000_000:
			count_label = f"{draws // 1_000_000}M"
		elif draws >= 1000:
			count_label = f"{draws // 1000}k"
		else:
			count_label = str(draws)
		return f"drawcalls {param_map['variant']} {count_label}"
	return f"{test_name} " + " ".join(f"{key}={value}" for key, value in params)


def parse_hex_rgb(hex_color: str) -> tuple[int, int, int]:
	"""Converts a #rrggbb hex string into an (r, g, b) integer tuple."""
	stripped = hex_color.lstrip("#")
	return (int(stripped[0:2], 16), int(stripped[2:4], 16), int(stripped[4:6], 16))


def heat_fraction(log2_ratio: float) -> float:
	"""Maps a log2 baseline ratio onto the clamped [0, 1] heatmap scale."""
	lo = math.log2(HEAT_MIN)
	hi = math.log2(HEAT_MAX)
	return max(0.0, min(1.0, (log2_ratio - lo) / (hi - lo)))


def interpolate_heat_color(log2_ratio: float) -> str:
	"""Interpolates a hex color along HEAT_STOPS in log2 ratio space."""
	stops = [(heat_fraction(math.log2(ratio)), parse_hex_rgb(color)) for ratio, color in HEAT_STOPS]
	target = heat_fraction(log2_ratio)
	for index in range(len(stops) - 1):
		left_pos, left_rgb = stops[index]
		right_pos, right_rgb = stops[index + 1]
		if target <= right_pos or index == len(stops) - 2:
			span = right_pos - left_pos
			weight = 0.0 if span <= 0.0 else max(0.0, min(1.0, (target - left_pos) / span))
			red = round(left_rgb[0] + (right_rgb[0] - left_rgb[0]) * weight)
			green = round(left_rgb[1] + (right_rgb[1] - left_rgb[1]) * weight)
			blue = round(left_rgb[2] + (right_rgb[2] - left_rgb[2]) * weight)
			return f"#{red:02x}{green:02x}{blue:02x}"
	return HEAT_STOPS[-1][1]


def typst_string(text: str) -> str:
	"""Encodes text as a Typst string literal so markup characters render literally."""
	return json.dumps(text, ensure_ascii=False)


def estimate_text_width(text: str, font_size_pt: float) -> float:
	"""Conservatively estimates rendered serif text width in points for bounding boxes."""
	units = 0.0
	for character in text:
		if character in "MWm@%":
			units += 0.85
		elif character in "il1I.,:;|!()[]' ":
			units += 0.34
		elif character.isupper():
			units += 0.68
		else:
			units += 0.54
	return units * font_size_pt


def compile_typst_outputs(typst_path: pathlib.Path, compile_formats: list[str]) -> None:
	"""Compiles a generated Typst file into any requested derived formats via `typst compile`."""
	if not compile_formats:
		return
	typst_binary = shutil.which("typst")
	if not typst_binary:
		raise RuntimeError("typst executable not found on PATH; omit --compile or install typst")
	for output_format in compile_formats:
		target = typst_path.with_suffix(f".{output_format}")
		command = [typst_binary, "compile"]
		if output_format == "png":
			command += ["--ppi", "300"]
		command += [str(typst_path), str(target)]
		subprocess.run(command, check=True)
		print(f"compiled {target}")


def write_typst(
	stem: pathlib.Path,
	body_lines: list[str],
	devices: list[str],
	compile_formats: list[str],
	aliases: tuple[str, ...] = (),
	margin_pt: float = 4.0,
) -> pathlib.Path:
	"""Writes a standalone and importable Typst figure or table file and optionally compiles it."""
	path = stem.with_suffix(".typ")
	device_note = "; ".join(devices) if devices else "results JSON"
	header = [
		f"// Generated by scripts/plots.py ({device_note}).",
		f"// Standalone PDF/PNG: typst compile {path.name} {stem.name}.pdf",
		f"// Embed in Typst paper: #import {typst_string(path.name)}: graphic",
		"#let graphic = {",
	]
	footer = ["}"]
	for alias in aliases:
		footer.append(f"#let {alias} = graphic")
	footer += [
		"",
		f"#set page(width: auto, height: auto, margin: {margin_pt:g}pt)",
		"#graphic",
	]
	path.write_text("\n".join(header + body_lines + footer) + "\n")
	print(f"wrote {path}")
	compile_typst_outputs(path, compile_formats)
	return path


def nice_linear_ticks(maximum: float, target_count: int = 5) -> tuple[float, list[float]]:
	"""Computes a clean 1-2-5 axis ceiling and tick list for a non-negative linear axis."""
	if maximum <= 0.0:
		return 1.0, [0.0, 0.5, 1.0]
	raw_step = maximum / max(1, target_count)
	exponent = math.floor(math.log10(raw_step))
	scale = 10.0**exponent
	normalized = raw_step / scale
	if normalized <= 1.0:
		step = 1.0 * scale
	elif normalized <= 2.0:
		step = 2.0 * scale
	elif normalized <= 5.0:
		step = 5.0 * scale
	else:
		step = 10.0 * scale
	top = math.ceil(maximum / step) * step
	ticks: list[float] = []
	current = 0.0
	while current <= top + step * 1e-6:
		ticks.append(round(current, 8))
		current += step
	return top, ticks


def log_axis_bounds(values: list[float]) -> tuple[float, float]:
	"""Returns padded (log10_min, log10_max) bounds covering all positive data values."""
	positives = [value for value in values if value > 0.0]
	if not positives:
		return -2.0, 2.0
	lo = math.log10(min(positives))
	hi = math.log10(max(positives))
	span = max(hi - lo, 0.5)
	return lo - span * 0.08, hi + span * 0.10


def format_power_of_ten(exponent: int) -> str:
	"""Formats a base-10 exponent as Typst content (`10#super[...]`)."""
	sign = "\u2212" if exponent < 0 else ""
	return f"10#super[{sign}{abs(exponent)}]"


def entry_limit(rows: list, backend: str, variant: str):
	"""Returns the recorded timeout limit for a timed-out drawcalls configuration, if present."""
	return max(
		(
			entry.get("timeout_s") or 0
			for (row_backend, _, params), entry in rows
			if row_backend == backend and params_dict(params).get("variant") == variant and entry["status"] == "timeout"
		),
		default=0,
	) or None


def collect_drawcalls_series(rows: list, backends: list[str], variant: str, metric: str) -> list[dict]:
	"""Collects sorted median/min/max draw-call series and timeout x-coordinates for one panel."""
	series = []
	for backend in backends:
		points = []
		for (row_backend, _, params), entry in rows:
			param_map = params_dict(params)
			if row_backend == backend and param_map.get("variant") == variant and metric in entry:
				points.append((int(param_map["draws"]), entry[metric]))
		timed_out = sorted(
			int(params_dict(params)["draws"])
			for (row_backend, _, params), entry in rows
			if row_backend == backend and params_dict(params).get("variant") == variant and entry["status"] == "timeout"
		)
		if not points and not timed_out:
			continue
		points.sort()
		label, color, marker, dashed = style(backend)
		series.append({
			"backend": backend,
			"label": label,
			"color": color,
			"marker": marker,
			"dashed": dashed,
			"points": [
				(draws, measurement["median"] / 1e6, measurement["min"] / 1e6, measurement["max"] / 1e6)
				for draws, measurement in points
			],
			"timed_out": timed_out,
			"timeout_s": entry_limit(rows, backend, variant) if timed_out else None,
		})
	return series


def typst_marker_helper() -> list[str]:
	"""Returns Typst helper definitions for drawing plot markers with white halo outlines."""
	return [
		"\tlet draw_marker(kind, cx, cy, col, hollow: false) = {",
		"\t\tlet r = 1.9pt",
		"\t\tlet fill_col = if hollow { white } else { col }",
		"\t\tlet rim = if hollow { 0.75pt + col } else { 0.45pt + white }",
		"\t\tif kind == \"o\" {",
		"\t\t\tplace(top + left, dx: cx - r, dy: cy - r, circle(radius: r, fill: fill_col, stroke: rim))",
		"\t\t} else if kind == \"s\" {",
		"\t\t\tlet s = 1.7pt",
		"\t\t\tplace(top + left, dx: cx - s, dy: cy - s, rect(width: 2 * s, height: 2 * s, fill: fill_col, stroke: rim))",
		"\t\t} else if kind == \"^\" {",
		"\t\t\tlet s = 2.1pt",
		"\t\t\tplace(top + left, dx: cx - s, dy: cy - s, polygon(fill: fill_col, stroke: rim, (s, 0pt), (2 * s, 2 * s), (0pt, 2 * s)))",
		"\t\t} else if kind == \"v\" {",
		"\t\t\tlet s = 2.1pt",
		"\t\t\tplace(top + left, dx: cx - s, dy: cy - s, polygon(fill: fill_col, stroke: rim, (0pt, 0pt), (2 * s, 0pt), (s, 2 * s)))",
		"\t\t} else if kind == \"D\" {",
		"\t\t\tlet s = 2.1pt",
		"\t\t\tplace(top + left, dx: cx - s, dy: cy - s, polygon(fill: fill_col, stroke: rim, (s, 0pt), (2 * s, s), (s, 2 * s), (0pt, s)))",
		"\t\t} else if kind == \"h\" {",
		"\t\t\tlet s = 2.1pt",
		"\t\t\tlet d = 1.05pt",
		"\t\t\tplace(top + left, dx: cx - s, dy: cy - s, polygon(fill: fill_col, stroke: rim, (d, 0pt), (2 * s - d, 0pt), (2 * s, s), (2 * s - d, 2 * s), (d, 2 * s), (0pt, s)))",
		"\t\t} else if kind == \"X\" {",
		"\t\t\tlet s = 1.8pt",
		"\t\t\tplace(top + left, line(start: (cx - s, cy - s), end: (cx + s, cy + s), stroke: 1.7pt + white))",
		"\t\t\tplace(top + left, line(start: (cx + s, cy - s), end: (cx - s, cy + s), stroke: 1.7pt + white))",
		"\t\t\tplace(top + left, line(start: (cx - s, cy - s), end: (cx + s, cy + s), stroke: 0.95pt + col))",
		"\t\t\tplace(top + left, line(start: (cx + s, cy - s), end: (cx - s, cy + s), stroke: 0.95pt + col))",
		"\t\t} else {",
		"\t\t\tlet s = 2.0pt",
		"\t\t\tplace(top + left, line(start: (cx - s, cy), end: (cx + s, cy), stroke: 1.8pt + white))",
		"\t\t\tplace(top + left, line(start: (cx, cy - s), end: (cx, cy + s), stroke: 1.8pt + white))",
		"\t\t\tplace(top + left, line(start: (cx - s, cy), end: (cx + s, cy), stroke: 0.95pt + col))",
		"\t\t\tplace(top + left, line(start: (cx, cy - s), end: (cx, cy + s), stroke: 0.95pt + col))",
		"\t\t}",
		"\t}",
	]


def emit_log_panel_axes(
	panel_x: float,
	panel_y: float,
	panel_w: float,
	panel_h: float,
	x_bounds: tuple[float, float],
	y_bounds: tuple[float, float],
	title: str,
	show_y_labels: bool,
) -> list[str]:
	"""Emits log-log gridlines, major/minor ticks, spines, title, and x-axis caption for one panel."""
	lines: list[str] = []
	x_lo, x_hi = x_bounds
	y_lo, y_hi = y_bounds

	def x_to_pt(value: float) -> float:
		return panel_x + (math.log10(value) - x_lo) / (x_hi - x_lo) * panel_w

	def y_to_pt(value: float) -> float:
		return panel_y + panel_h - (math.log10(value) - y_lo) / (y_hi - y_lo) * panel_h

	for exponent in range(math.floor(x_lo), math.ceil(x_hi) + 1):
		tick_val = 10.0**exponent
		if x_lo - 1e-6 <= exponent <= x_hi + 1e-6:
			px = x_to_pt(tick_val)
			lines.append(f"\t\tplace(top + left, line(start: ({px:.2f}pt, {panel_y:.2f}pt), end: ({px:.2f}pt, {panel_y + panel_h:.2f}pt), stroke: 0.4pt + rgb({typst_string(GRID)})))")
			lines.append(f"\t\tplace(top + left, line(start: ({px:.2f}pt, {panel_y + panel_h:.2f}pt), end: ({px:.2f}pt, {panel_y + panel_h + 2.8:.2f}pt), stroke: 0.5pt + rgb({typst_string(INK_SECONDARY)})))")
			lines.append(
				f"\t\tplace(top + left, dx: {px - 14.0:.2f}pt, dy: {panel_y + panel_h + 4.2:.2f}pt, "
				f"box(width: 28pt, align(center, text(size: 6pt, fill: rgb({typst_string(INK_SECONDARY)}))[{format_power_of_ten(exponent)}])))"
			)
		for minor in range(2, 10):
			minor_log = math.log10(minor * tick_val)
			if x_lo < minor_log < x_hi:
				px = panel_x + (minor_log - x_lo) / (x_hi - x_lo) * panel_w
				lines.append(f"\t\tplace(top + left, line(start: ({px:.2f}pt, {panel_y + panel_h:.2f}pt), end: ({px:.2f}pt, {panel_y + panel_h + 1.5:.2f}pt), stroke: 0.35pt + rgb({typst_string(INK_SECONDARY)})))")

	for exponent in range(math.floor(y_lo), math.ceil(y_hi) + 1):
		tick_val = 10.0**exponent
		if y_lo - 1e-6 <= exponent <= y_hi + 1e-6:
			py = y_to_pt(tick_val)
			lines.append(f"\t\tplace(top + left, line(start: ({panel_x:.2f}pt, {py:.2f}pt), end: ({panel_x + panel_w:.2f}pt, {py:.2f}pt), stroke: 0.4pt + rgb({typst_string(GRID)})))")
			lines.append(f"\t\tplace(top + left, line(start: ({panel_x - 2.8:.2f}pt, {py:.2f}pt), end: ({panel_x:.2f}pt, {py:.2f}pt), stroke: 0.5pt + rgb({typst_string(INK_SECONDARY)})))")
			if show_y_labels:
				lines.append(
					f"\t\tplace(top + left, dx: {panel_x - 26.0:.2f}pt, dy: {py - 4.0:.2f}pt, "
					f"box(width: 22pt, height: 8pt, align(right + horizon, text(size: 6pt, fill: rgb({typst_string(INK_SECONDARY)}))[{format_power_of_ten(exponent)}])))"
				)
		for minor in range(2, 10):
			minor_log = math.log10(minor * tick_val)
			if y_lo < minor_log < y_hi:
				py = panel_y + panel_h - (minor_log - y_lo) / (y_hi - y_lo) * panel_h
				lines.append(f"\t\tplace(top + left, line(start: ({panel_x - 1.5:.2f}pt, {py:.2f}pt), end: ({panel_x:.2f}pt, {py:.2f}pt), stroke: 0.35pt + rgb({typst_string(INK_SECONDARY)})))")

	lines.append(f"\t\tplace(top + left, line(start: ({panel_x:.2f}pt, {panel_y:.2f}pt), end: ({panel_x:.2f}pt, {panel_y + panel_h:.2f}pt), stroke: 0.55pt + rgb({typst_string(INK_SECONDARY)})))")
	lines.append(f"\t\tplace(top + left, line(start: ({panel_x:.2f}pt, {panel_y + panel_h:.2f}pt), end: ({panel_x + panel_w:.2f}pt, {panel_y + panel_h:.2f}pt), stroke: 0.55pt + rgb({typst_string(INK_SECONDARY)})))")
	lines.append(
		f"\t\tplace(top + left, dx: {panel_x:.2f}pt, dy: {panel_y - 12.0:.2f}pt, "
		f"box(width: {panel_w:.2f}pt, align(center, text(size: 7pt, fill: rgb({typst_string(INK)}), {typst_string(title)}))))"
	)
	lines.append(
		f"\t\tplace(top + left, dx: {panel_x:.2f}pt, dy: {panel_y + panel_h + 15.0:.2f}pt, "
		f"box(width: {panel_w:.2f}pt, align(center, text(size: 6.5pt, fill: rgb({typst_string(INK)}), \"Draws per frame\"))))"
	)
	return lines


def emit_drawcalls_series_lines(
	panel_x: float,
	panel_y: float,
	panel_w: float,
	panel_h: float,
	x_bounds: tuple[float, float],
	y_bounds: tuple[float, float],
	series: list[dict],
) -> list[str]:
	"""Emits error bars, polylines, markers, and top-edge timeout indicators for one panel."""
	lines: list[str] = []
	x_lo, x_hi = x_bounds
	y_lo, y_hi = y_bounds

	def x_to_pt(value: float) -> float:
		return panel_x + (math.log10(value) - x_lo) / (x_hi - x_lo) * panel_w

	def y_to_pt(value: float) -> float:
		clamped = max(10.0**y_lo, min(10.0**y_hi, value))
		return panel_y + panel_h - (math.log10(clamped) - y_lo) / (y_hi - y_lo) * panel_h

	for entry in series:
		color = f"rgb({typst_string(entry['color'])})"
		dash = ", dash: \"dashed\"" if entry["dashed"] else ""
		coords = [(x_to_pt(draws), y_to_pt(med), y_to_pt(lo), y_to_pt(hi)) for draws, med, lo, hi in entry["points"]]
		for px, _, py_lo, py_hi in coords:
			if abs(py_lo - py_hi) > 0.4:
				lines.append(f"\t\tplace(top + left, line(start: ({px:.2f}pt, {py_lo:.2f}pt), end: ({px:.2f}pt, {py_hi:.2f}pt), stroke: 0.6pt + {color}))")
		if len(coords) >= 2:
			segments = [f"curve.move(({coords[0][0]:.2f}pt, {coords[0][1]:.2f}pt))"]
			segments += [f"curve.line(({px:.2f}pt, {py:.2f}pt))" for px, py, _, _ in coords[1:]]
			lines.append(f"\t\tplace(top + left, curve(stroke: (paint: {color}, thickness: 1.0pt{dash}), {', '.join(segments)}))")
		for px, py, _, _ in coords:
			lines.append(f"\t\tdraw_marker({typst_string(entry['marker'])}, {px:.2f}pt, {py:.2f}pt, {color})")
		top_y = panel_y + panel_h * 0.03
		if entry["timed_out"] and coords:
			first_tx = x_to_pt(entry["timed_out"][0])
			last_px, last_py = coords[-1][0], coords[-1][1]
			lines.append(
				f"\t\tplace(top + left, line(start: ({last_px:.2f}pt, {last_py:.2f}pt), end: ({first_tx:.2f}pt, {top_y:.2f}pt), "
				f"stroke: (paint: {color}, thickness: 0.8pt, dash: \"dotted\")))"
			)
		for timeout_draws in entry["timed_out"]:
			tx = x_to_pt(timeout_draws)
			lines.append(f"\t\tdraw_marker(\"^\", {tx:.2f}pt, {top_y:.2f}pt, {color}, hollow: true)")
	return lines


def emit_drawcalls_legend(backends_present: list[str], timeout_limit: float | None, width_pt: float) -> list[str]:
	"""Emits a multi-column Typst legend matching every backend line style and marker."""
	items: list[tuple[str, str, str, bool, bool]] = []
	for backend in backends_present:
		label, color, marker, dashed = style(backend)
		items.append((label, color, marker, dashed, False))
	if timeout_limit is not None:
		suffix = f" (run > {timeout_limit:g} s)" if timeout_limit > 0 else ""
		items.append((f"timed out{suffix}", INK_SECONDARY, "^", False, True))
	if len(items) < 2:
		return []
	columns = min(len(items), 4 if width_pt >= 460.0 else 3)
	lines = [
		"\tv(6pt)",
		f"\talign(center, grid(columns: {columns}, column-gutter: 12pt, row-gutter: 3.5pt, align: left + horizon,",
	]
	for label, color, marker, dashed, hollow in items:
		stroke_dash = ", dash: \"dotted\"" if hollow else (", dash: \"dashed\"" if dashed else "")
		swatch = (
			f"box(width: 15pt, height: 7pt)[#"
			f"place(top + left, line(start: (0pt, 3.5pt), end: (15pt, 3.5pt), stroke: (paint: rgb({typst_string(color)}), thickness: 0.9pt{stroke_dash}))); "
			f"#draw_marker({typst_string(marker)}, 7.5pt, 3.5pt, rgb({typst_string(color)}), hollow: {'true' if hollow else 'false'})]"
		)
		lines.append(f"\t\t[#box(baseline: 1pt, {swatch}) #h(3pt)#text(size: 6pt, fill: rgb({typst_string(INK)}), {typst_string(label)})],")
	lines.append("\t))")
	return lines


def plot_drawcalls_scaling(
	table: dict,
	metric: str,
	output_dir: pathlib.Path,
	devices: list[str],
	compile_formats: list[str],
) -> None:
	"""Writes Fig. B draw-call scaling curves across variants to drawcalls_scaling.typ."""
	rows = [(key, value) for key, value in table.items() if key[1] == "drawcalls" and key[0] not in TIER3_BACKENDS]
	if not rows:
		return
	baseline_rows = [(key, value) for key, value in rows if ablation_of(key[0]) is None]
	if baseline_rows:
		rows = baseline_rows
	variants = [variant for variant in VARIANT_LABEL if any(params_dict(key[2]).get("variant") == variant for key, _ in rows)]
	backends = backends_in({key: value for key, value in rows})
	panel_series = [(variant, collect_drawcalls_series(rows, backends, variant, metric)) for variant in variants]

	all_y = [value for _, series in panel_series for entry in series for _, med, lo, hi in entry["points"] for value in (med, lo, hi)]
	y_bounds = log_axis_bounds(all_y)
	total_width = 540.0
	left_pad = 38.0
	right_pad = 6.0
	gap = 12.0
	panel_w = (total_width - left_pad - right_pad - gap * (len(variants) - 1)) / len(variants)
	panel_h = 104.0
	top_pad = 15.0
	bottom_pad = 24.0
	canvas_h = top_pad + panel_h + bottom_pad

	lines = [
		f"\tset text(size: 7pt, fill: rgb({typst_string(INK)}))",
		*typst_marker_helper(),
		f"\tbox(width: {total_width:.2f}pt, height: {canvas_h:.2f}pt, {{",
		f"\t\tplace(top + left, dx: 0pt, dy: {top_pad:.2f}pt, box(width: 11pt, height: {panel_h:.2f}pt, align(center + horizon, rotate(-90deg, reflow: true, text(size: 7pt, fill: rgb({typst_string(INK)}), {typst_string(metric_label(metric) + ' per frame (ms)')})))))",
	]
	present_backends: list[str] = []
	timeout_limits: list[float] = []
	for index, (variant, series) in enumerate(panel_series):
		panel_x = left_pad + index * (panel_w + gap)
		panel_x_values = [draws for entry in series for draws, _, _, _ in entry["points"]]
		panel_x_values += [draws for entry in series for draws in entry["timed_out"]]
		x_bounds = log_axis_bounds(panel_x_values)
		lines += emit_log_panel_axes(panel_x, top_pad, panel_w, panel_h, x_bounds, y_bounds, VARIANT_LABEL.get(variant, variant), index == 0)
		lines += emit_drawcalls_series_lines(panel_x, top_pad, panel_w, panel_h, x_bounds, y_bounds, series)
		for entry in series:
			if entry["backend"] not in present_backends:
				present_backends.append(entry["backend"])
			if entry["timed_out"]:
				timeout_limits.append(entry["timeout_s"] or 0.0)
	lines.append("\t})")
	ordered_present = [backend for backend in backends if backend in present_backends]
	timeout_note = max(timeout_limits) if timeout_limits else None
	lines += emit_drawcalls_legend(ordered_present, timeout_note, total_width)
	write_typst(output_dir / "drawcalls_scaling", lines, devices, compile_formats)


def collect_heatmap_matrix(table: dict, backends: list[str], columns: list) -> tuple[list[list[float]], list[list[str]], set]:
	"""Computes log2 baseline ratios, cell text labels, and timeout coordinates for a heatmap."""
	values: list[list[float]] = []
	texts: list[list[str]] = []
	timeouts = set()
	for y, backend in enumerate(backends):
		row: list[float] = []
		row_text: list[str] = []
		for x, (test_name, params, metric, _, _) in enumerate(columns):
			entry = table.get((backend, test_name, params))
			baseline_entry = table.get((BASELINE, test_name, params))
			if entry and entry["status"] == "timeout":
				# Place timed-out cells at the top of the scale rather than leaving a hatched gap.
				timeouts.add((x, y, entry.get("timeout_s")))
				row.append(math.log2(HEAT_MAX))
				row_text.append("T/O")
			elif entry and baseline_entry and metric in entry and metric in baseline_entry and baseline_entry[metric]["median"] > 0:
				ratio = entry[metric]["median"] / baseline_entry[metric]["median"]
				row.append(math.log2(ratio))
				row_text.append(format_time(entry[metric]["median"]))
			else:
				row.append(float("nan"))
				row_text.append("n/a")
		values.append(row)
		texts.append(row_text)
	return values, texts, timeouts


def compute_heatmap_layout(
	backends: list[str],
	columns: list,
	cell_w: float,
	cell_h: float,
	block_gap: float,
	label_angle_deg: float,
	col_font_pt: float,
	row_font_pt: float,
	has_timeouts: bool,
) -> dict:
	"""Computes exact point geometry for heatmap cells, headers, rotated labels, and colorbar."""
	col_xs: list[float] = []
	blocks: list[tuple[str, int, int]] = []
	cursor = 0.0
	for index, column in enumerate(columns):
		if index > 0 and column[4] and columns[index - 1][4] and column[4] != columns[index - 1][4]:
			cursor += block_gap
		col_xs.append(cursor)
		cursor += cell_w
		if column[4]:
			if not blocks or blocks[-1][0] != column[4]:
				blocks.append((column[4], index, index + 1))
			else:
				blocks[-1] = (blocks[-1][0], blocks[-1][1], index + 1)

	grid_w = cursor
	row_ys: list[float] = []
	web_divider_y: float | None = None
	row_divider_gap = 13.0
	row_cursor = 0.0
	for index, backend in enumerate(backends):
		if index > 0 and is_web_backend(backend) and not is_web_backend(backends[index - 1]):
			web_divider_y = row_cursor + row_divider_gap * 0.5
			row_cursor += row_divider_gap
		row_ys.append(row_cursor)
		row_cursor += cell_h
	grid_h = row_cursor
	angle_rad = math.radians(label_angle_deg)
	max_row_label_w = max((estimate_text_width(style(backend)[0], row_font_pt) for backend in backends), default=40.0) + 8.0
	max_col_overhang = 0.0
	max_col_drop = 0.0
	for index, column in enumerate(columns):
		width_est = estimate_text_width(column[3], col_font_pt) + 4.0
		left_reach = width_est * math.cos(angle_rad) - (col_xs[index] + cell_w * 0.5)
		max_col_overhang = max(max_col_overhang, left_reach)
		max_col_drop = max(max_col_drop, width_est * math.sin(angle_rad) + col_font_pt)

	left_w = max(max_row_label_w, max_col_overhang + 4.0)
	top_h = 18.0 if blocks else (16.0 if has_timeouts else 4.0)
	if has_timeouts and top_h < 22.0:
		top_h = 22.0
	bottom_h = max(24.0, max_col_drop + 8.0)
	cbar_gap = 10.0
	cbar_w = 9.0
	cbar_right = 46.0
	total_w = left_w + grid_w + cbar_gap + cbar_w + cbar_right
	total_h = top_h + grid_h + bottom_h
	return {
		"col_xs": col_xs,
		"row_ys": row_ys,
		"web_divider_y": web_divider_y,
		"blocks": blocks,
		"cell_w": cell_w,
		"cell_h": cell_h,
		"left_w": left_w,
		"top_h": top_h,
		"grid_w": grid_w,
		"grid_h": grid_h,
		"bottom_h": bottom_h,
		"cbar_x": left_w + grid_w + cbar_gap,
		"cbar_w": cbar_w,
		"total_w": total_w,
		"total_h": total_h,
		"col_font_pt": col_font_pt,
		"row_font_pt": row_font_pt,
	}


def emit_heatmap_cells(values: list[list[float]], texts: list[list[str]], layout: dict, cell_font_pt: float) -> list[str]:
	"""Emits colored, hatched, and timeout heatmap cells with auto-contrasted value labels."""
	lines: list[str] = []
	left_w = layout["left_w"]
	top_h = layout["top_h"]
	cell_w = layout["cell_w"]
	cell_h = layout["cell_h"]
	gap = 0.8
	inner_w = cell_w - gap
	inner_h = cell_h - gap

	for y, row in enumerate(values):
		py = top_h + layout["row_ys"][y] + gap * 0.5
		for x, value in enumerate(row):
			px = left_w + layout["col_xs"][x] + gap * 0.5
			label = texts[y][x]
			if label == "T/O":
				fill_expr = "black"
				text_color = "white"
			elif math.isnan(value):
				fill_expr = "hatch"
				text_color = f"rgb({typst_string(INK_SECONDARY)})"
			else:
				fill_expr = f"rgb({typst_string(interpolate_heat_color(value))})"
				dark_cell = value < -1.2 or value > 1.8
				text_color = "white" if dark_cell else f"rgb({typst_string(INK)})"
			lines.append(
				f"\t\tplace(top + left, dx: {px:.2f}pt, dy: {py:.2f}pt, "
				f"box(width: {inner_w:.2f}pt, height: {inner_h:.2f}pt, fill: {fill_expr}, "
				f"align(center + horizon, text(size: {cell_font_pt:g}pt, fill: {text_color}, {typst_string(label)}))))"
			)
	return lines


def emit_heatmap_headers_and_axes(backends: list[str], columns: list, layout: dict, label_angle_deg: float) -> list[str]:
	"""Emits contiguous block headers, native/web divider, right-aligned row labels, and rotated column labels."""
	lines: list[str] = []
	left_w = layout["left_w"]
	top_h = layout["top_h"]
	cell_w = layout["cell_w"]
	cell_h = layout["cell_h"]
	col_xs = layout["col_xs"]

	for block_key, start_index, end_index in layout["blocks"]:
		x0 = left_w + col_xs[start_index] + 1.0
		x1 = left_w + col_xs[end_index - 1] + cell_w - 1.0
		title = FIG_A_BLOCKS.get(block_key, block_key)
		lines.append(f"\t\tplace(top + left, line(start: ({x0:.2f}pt, {top_h - 3.5:.2f}pt), end: ({x1:.2f}pt, {top_h - 3.5:.2f}pt), stroke: 0.55pt + rgb({typst_string(INK_SECONDARY)})))")
		lines.append(
			f"\t\tplace(top + left, dx: {x0:.2f}pt, dy: {top_h - 14.5:.2f}pt, "
			f"box(width: {x1 - x0:.2f}pt, align(center, text(size: 6.5pt, fill: rgb({typst_string(INK)}), {typst_string(title)}))))"
		)

	if layout["web_divider_y"] is not None:
		divider_y = top_h + layout["web_divider_y"]
		lines.append(
			f"\t\tplace(top + left, line(start: ({left_w + 0.5:.2f}pt, {divider_y:.2f}pt), "
			f"end: ({left_w + layout['grid_w'] - 0.5:.2f}pt, {divider_y:.2f}pt), "
			f"stroke: 0.65pt + rgb({typst_string(INK_SECONDARY)})))"
		)
		lines.append(
			f"\t\tplace(top + left, dx: 0pt, dy: {divider_y - 4.5:.2f}pt, "
			f"box(width: {left_w - 4.0:.2f}pt, height: 9pt, "
			f"align(right + horizon, text(size: 5.6pt, style: \"italic\", fill: rgb({typst_string(INK_SECONDARY)}), \"Web (Chrome)\"))))"
		)

	for y, backend in enumerate(backends):
		py = top_h + layout["row_ys"][y]
		lines.append(
			f"\t\tplace(top + left, dx: 0pt, dy: {py:.2f}pt, "
			f"box(width: {left_w - 4.0:.2f}pt, height: {cell_h:.2f}pt, "
			f"align(right + horizon, text(size: {layout['row_font_pt']:g}pt, fill: rgb({typst_string(INK)}), {typst_string(style(backend)[0])}))))"
		)

	label_box_w = max((estimate_text_width(column[3], layout["col_font_pt"]) for column in columns), default=60.0) + 16.0
	label_box_h = layout["col_font_pt"] + 2.5
	baseline_y = top_h + layout["grid_h"] + 4.5
	for x, column in enumerate(columns):
		cx = left_w + col_xs[x] + cell_w * 0.5
		lines.append(
			f"\t\tplace(top + left, dx: {cx - label_box_w:.2f}pt, dy: {baseline_y - label_box_h * 0.5:.2f}pt, "
			f"rotate(-{label_angle_deg:g}deg, origin: right + horizon, "
			f"box(width: {label_box_w:.2f}pt, height: {label_box_h:.2f}pt, "
			f"align(right + horizon, text(size: {layout['col_font_pt']:g}pt, fill: rgb({typst_string(INK)}), {typst_string(column[3])})))))"
		)
	return lines


def emit_heatmap_colorbar(layout: dict, timeouts: set, bar_label: str) -> list[str]:
	"""Emits the smooth log2 diverging gradient colorbar, ticks, title, and optional timeout note."""
	cbar_x = layout["cbar_x"]
	cbar_w = layout["cbar_w"]
	top_h = layout["top_h"]
	grid_h = layout["grid_h"]
	gradient_stops = ", ".join(
		f"(rgb({typst_string(color)}), {heat_fraction(math.log2(ratio)) * 100.0:.2f}%)"
		for ratio, color in HEAT_STOPS
	)
	lines = [
		f"\t\tplace(top + left, dx: {cbar_x:.2f}pt, dy: {top_h:.2f}pt, "
		f"rect(width: {cbar_w:.2f}pt, height: {grid_h:.2f}pt, stroke: none, fill: gradient.linear(angle: -90deg, {gradient_stops})))",
	]
	for tick in HEAT_TICKS:
		fraction = heat_fraction(math.log2(tick))
		py = top_h + grid_h * (1.0 - fraction)
		label = f"\u2265{tick:g}x" if tick == HEAT_TICKS[-1] else f"{tick:g}x"
		lines.append(f"\t\tplace(top + left, line(start: ({cbar_x + cbar_w:.2f}pt, {py:.2f}pt), end: ({cbar_x + cbar_w + 2.5:.2f}pt, {py:.2f}pt), stroke: 0.45pt + rgb({typst_string(INK_SECONDARY)})))")
		lines.append(
			f"\t\tplace(top + left, dx: {cbar_x + cbar_w + 4.0:.2f}pt, dy: {py - 4.0:.2f}pt, "
			f"box(width: 22pt, height: 8pt, align(left + horizon, text(size: 5.8pt, fill: rgb({typst_string(INK_SECONDARY)}), {typst_string(label)}))))"
		)
	lines.append(
		f"\t\tplace(top + left, dx: {cbar_x + cbar_w + 26.0:.2f}pt, dy: {top_h:.2f}pt, "
		f"box(width: 14pt, height: {grid_h:.2f}pt, align(center + horizon, rotate(-90deg, reflow: true, text(size: 6.2pt, fill: rgb({typst_string(INK)}), {typst_string(bar_label)})))))"
	)
	if timeouts:
		limit = max((timeout_s for _, _, timeout_s in timeouts if timeout_s), default=None)
		note = "T/O: timed out" + (f"\n(run > {limit:g} s)" if limit else "")
		lines.append(
			f"\t\tplace(top + left, dx: {cbar_x - 20.0:.2f}pt, dy: {max(0.0, top_h - 19.0):.2f}pt, "
			f"box(width: 56pt, align(center, text(size: 4.8pt, fill: rgb({typst_string(INK_SECONDARY)}), {typst_string(note)}))))"
		)
	return lines


def draw_heatmap(
	table: dict,
	backends: list[str],
	columns: list,
	stem: pathlib.Path,
	devices: list[str],
	bar_label: str,
	cell_w: float,
	cell_h: float,
	cell_font_pt: float,
	label_angle_deg: float,
	compile_formats: list[str],
) -> None:
	"""Writes a diverging ratio heatmap relative to the baseline as a standalone Typst figure."""
	if BASELINE not in backends or not columns:
		print(f"no {BASELINE} results; skipping {stem.name}", file=sys.stderr)
		return
	values, texts, timeouts = collect_heatmap_matrix(table, backends, columns)
	layout = compute_heatmap_layout(
		backends,
		columns,
		cell_w=cell_w,
		cell_h=cell_h,
		block_gap=5.5,
		label_angle_deg=label_angle_deg,
		col_font_pt=6.0,
		row_font_pt=6.2,
		has_timeouts=bool(timeouts),
	)
	lines = [
		f"\tset text(size: 6pt, fill: rgb({typst_string(INK)}))",
		"\tlet hatch = tiling(size: (4pt, 4pt), relative: \"parent\")[",
		"\t\t#place(rect(width: 4pt, height: 4pt, fill: white, stroke: none))",
		f"\t\t#place(line(start: (0pt, 4pt), end: (4pt, 0pt), stroke: 0.45pt + rgb({typst_string(GRID)})))",
		f"\t\t#place(line(start: (-4pt, 4pt), end: (4pt, -4pt), stroke: 0.45pt + rgb({typst_string(GRID)})))",
		f"\t\t#place(line(start: (0pt, 8pt), end: (8pt, 0pt), stroke: 0.45pt + rgb({typst_string(GRID)})))",
		"\t]",
		f"\tbox(width: {layout['total_w']:.2f}pt, height: {layout['total_h']:.2f}pt, {{",
		*emit_heatmap_cells(values, texts, layout, cell_font_pt),
		*emit_heatmap_headers_and_axes(backends, columns, layout, label_angle_deg),
		*emit_heatmap_colorbar(layout, timeouts, bar_label),
		"\t})",
	]
	write_typst(stem, lines, devices, compile_formats)


def plot_overhead_heatmap(
	table: dict,
	output_dir: pathlib.Path,
	devices: list[str],
	compile_formats: list[str],
) -> None:
	"""Writes Fig. A across the curated columns using each column's designated metric."""
	columns = []
	for block, test_name, params, label in FIG_A_COLUMNS:
		key = tuple(sorted(params.items()))
		if any(table_key[1] == test_name and table_key[2] == key for table_key in table):
			columns.append((test_name, key, f"{block}_ns", label, block))
		else:
			print(f"note: Fig. A column '{label}' has no results; left out", file=sys.stderr)
	# Ablations are reported in their own Design-section table and full heatmaps, keeping Fig. A focused on baseline APIs.
	backends = [backend for backend in backends_in(table) if backend not in TIER3_BACKENDS and ablation_of(backend) is None]
	draw_heatmap(
		table,
		backends,
		columns,
		output_dir / "overhead_heatmap",
		devices,
		bar_label="Time vs. Vulkan 1.4 (bindless)",
		cell_w=21.5,
		cell_h=14.0,
		cell_font_pt=5.0,
		label_angle_deg=45.0,
		compile_formats=compile_formats,
	)


def plot_full_heatmaps(
	table: dict,
	output_dir: pathlib.Path,
	devices: list[str],
	compile_formats: list[str],
	full_cell_width: float,
) -> None:
	"""Writes wide supplementary full heatmaps covering every backend and configuration per metric."""
	def sort_key(configuration: tuple) -> tuple:
		param_map = params_dict(configuration[1])
		variant = param_map.get("variant", "native")
		variant_rank = list(VARIANT_LABEL).index(variant) if variant in VARIANT_LABEL else 99
		draw_count = int(param_map.get("draws", 0))
		# Order numeric parameter values numerically so runs stay consistently sorted.
		remaining = tuple(
			(key, (0, float(value), "") if value.replace(".", "", 1).isdigit() else (1, 0.0, value))
			for key, value in configuration[1]
		)
		return (configuration[0], variant_rank, draw_count, remaining)

	configs = sorted({(key[1], key[2]) for key in table}, key=sort_key)
	for metric in ("cpu_ns", "gpu_ns"):
		# Omit tests lacking baseline measurements in this metric to avoid empty columns.
		columns = [
			(test_name, params, metric, column_label(test_name, params), None)
			for test_name, params in configs
			if metric in table.get((BASELINE, test_name, params), {})
		]
		draw_heatmap(
			table,
			[backend for backend in backends_in(table) if backend not in TIER3_BACKENDS],
			columns,
			output_dir / f"overhead_heatmap_full_{metric_label(metric).lower()}",
			devices,
			bar_label=f"{metric_label(metric)} time vs. Vulkan 1.4 (bindless)",
			cell_w=full_cell_width,
			cell_h=15.0,
			cell_font_pt=5.2,
			label_angle_deg=55.0,
			compile_formats=compile_formats,
		)


def emit_sponza_panel(
	panel_x: float,
	panel_y: float,
	panel_w: float,
	row_h: float,
	title: str,
	present: list[str],
	table: dict,
	key: tuple,
	metric: str,
) -> list[str]:
	"""Emits one horizontal bar-chart panel for browser_sponza.typ."""
	values = [table[(backend, "sponza", key)][metric]["median"] / 1e6 for backend in present]
	mins = [table[(backend, "sponza", key)][metric]["min"] / 1e6 for backend in present]
	maxs = [table[(backend, "sponza", key)][metric]["max"] / 1e6 for backend in present]
	hi_max = max(maxs) if maxs else 1.0
	axis_max, ticks = nice_linear_ticks(hi_max * 1.24, target_count=4)
	panel_h = len(present) * row_h

	def x_to_pt(value: float) -> float:
		return panel_x + (value / axis_max) * panel_w

	lines = [
		f"\t\tplace(top + left, dx: {panel_x:.2f}pt, dy: {panel_y - 13.0:.2f}pt, "
		f"box(width: {panel_w:.2f}pt, align(center, text(size: 7pt, fill: rgb({typst_string(INK)}), {typst_string(title)}))))",
	]
	for tick in ticks:
		px = x_to_pt(tick)
		if px > panel_x + panel_w + 0.5:
			continue
		lines.append(f"\t\tplace(top + left, line(start: ({px:.2f}pt, {panel_y:.2f}pt), end: ({px:.2f}pt, {panel_y + panel_h:.2f}pt), stroke: 0.4pt + rgb({typst_string(GRID)})))")
		lines.append(f"\t\tplace(top + left, line(start: ({px:.2f}pt, {panel_y + panel_h:.2f}pt), end: ({px:.2f}pt, {panel_y + panel_h + 2.5:.2f}pt), stroke: 0.5pt + rgb({typst_string(INK_SECONDARY)})))")
		lines.append(
			f"\t\tplace(top + left, dx: {px - 14.0:.2f}pt, dy: {panel_y + panel_h + 4.0:.2f}pt, "
			f"box(width: 28pt, align(center, text(size: 5.8pt, fill: rgb({typst_string(INK_SECONDARY)}), {typst_string(f'{tick:g}')}))))"
		)
	bar_h = row_h * 0.62
	for index, (backend, value, lo, hi) in enumerate(zip(present, values, mins, maxs)):
		cy = panel_y + (index + 0.5) * row_h
		bar_w = max(0.6, (value / axis_max) * panel_w)
		color = style(backend)[1]
		lines.append(f"\t\tplace(top + left, dx: {panel_x:.2f}pt, dy: {cy - bar_h * 0.5:.2f}pt, rect(width: {bar_w:.2f}pt, height: {bar_h:.2f}pt, fill: rgb({typst_string(color)}), stroke: none))")
		lo_x = x_to_pt(lo)
		hi_x = x_to_pt(hi)
		if hi_x - lo_x > 0.4:
			lines.append(f"\t\tplace(top + left, line(start: ({lo_x:.2f}pt, {cy:.2f}pt), end: ({hi_x:.2f}pt, {cy:.2f}pt), stroke: 0.65pt + rgb({typst_string(INK)})))")
			lines.append(f"\t\tplace(top + left, line(start: ({lo_x:.2f}pt, {cy - 2.0:.2f}pt), end: ({lo_x:.2f}pt, {cy + 2.0:.2f}pt), stroke: 0.65pt + rgb({typst_string(INK)})))")
			lines.append(f"\t\tplace(top + left, line(start: ({hi_x:.2f}pt, {cy - 2.0:.2f}pt), end: ({hi_x:.2f}pt, {cy + 2.0:.2f}pt), stroke: 0.65pt + rgb({typst_string(INK)})))")
		label = f"{value:.2f}" if value < 10.0 else f"{value:.1f}"
		lines.append(
			f"\t\tplace(top + left, dx: {max(panel_x + bar_w, hi_x) + 3.0:.2f}pt, dy: {cy - 4.0:.2f}pt, "
			f"box(width: 28pt, height: 8pt, align(left + horizon, text(size: 5.8pt, fill: rgb({typst_string(INK)}), {typst_string(label)}))))"
		)
	lines.append(f"\t\tplace(top + left, line(start: ({panel_x:.2f}pt, {panel_y:.2f}pt), end: ({panel_x:.2f}pt, {panel_y + panel_h:.2f}pt), stroke: 0.55pt + rgb({typst_string(INK_SECONDARY)})))")
	lines.append(f"\t\tplace(top + left, line(start: ({panel_x:.2f}pt, {panel_y + panel_h:.2f}pt), end: ({panel_x + panel_w:.2f}pt, {panel_y + panel_h:.2f}pt), stroke: 0.55pt + rgb({typst_string(INK_SECONDARY)})))")
	lines.append(
		f"\t\tplace(top + left, dx: {panel_x:.2f}pt, dy: {panel_y + panel_h + 13.5:.2f}pt, "
		f"box(width: {panel_w:.2f}pt, align(center, text(size: 6.2pt, fill: rgb({typst_string(INK)}), \"ms / frame\"))))"
	)
	return lines


def plot_browser_sponza(
	table: dict,
	output_dir: pathlib.Path,
	devices: list[str],
	compile_formats: list[str],
) -> None:
	"""Writes side-by-side GPU and CPU submit times on Sponza to browser_sponza.typ."""
	for samples in ("1", "4"):
		key = tuple(sorted({"height": "1080", "samples": samples}.items()))
		present = [backend for backend in SPONZA_LADDER if (backend, "sponza", key) in table and "gpu_ns" in table[(backend, "sponza", key)]]
		if len(present) >= 2 and any(backend.endswith("-chrome") for backend in present):
			break
	else:
		return

	row_h = 16.0
	top_h = 16.0
	bottom_h = 24.0
	left_w = max(estimate_text_width(style(backend)[0], 6.5) for backend in present) + 10.0
	gap = 18.0
	right_pad = 12.0
	total_w = 540.0
	panel_w = (total_w - left_w - gap - right_pad) / 2.0
	total_h = top_h + len(present) * row_h + bottom_h

	lines = [
		f"\tset text(size: 6.5pt, fill: rgb({typst_string(INK)}))",
		f"\tbox(width: {total_w:.2f}pt, height: {total_h:.2f}pt, {{",
	]
	for index, backend in enumerate(present):
		py = top_h + index * row_h
		lines.append(
			f"\t\tplace(top + left, dx: 0pt, dy: {py:.2f}pt, "
			f"box(width: {left_w - 5.0:.2f}pt, height: {row_h:.2f}pt, "
			f"align(right + horizon, text(size: 6.5pt, fill: rgb({typst_string(INK)}), {typst_string(style(backend)[0])}))))"
		)
	lines += emit_sponza_panel(left_w, top_h, panel_w, row_h, "GPU frame time (ms)", present, table, key, "gpu_ns")
	lines += emit_sponza_panel(left_w + panel_w + gap, top_h, panel_w, row_h, "CPU submit time (ms)", present, table, key, "cpu_ns")
	lines.append("\t})")
	write_typst(output_dir / "browser_sponza", lines, devices, compile_formats)


def geometric_mean(values: list[float]) -> float:
	"""Returns the geometric mean of a non-empty list of positive ratios."""
	return math.exp(sum(math.log(value) for value in values) / len(values))


def collect_geomean_rows(table: dict, backends: list[str]) -> tuple[list[dict], int, int, int]:
	"""Aggregates Fig. A geometric mean ratios relative to BASELINE for all, CPU, and GPU columns."""
	columns = []
	for block, test_name, params, label in FIG_A_COLUMNS:
		key = tuple(sorted(params.items()))
		metric = f"{block}_ns"
		baseline_entry = table.get((BASELINE, test_name, key), {})
		if metric in baseline_entry and baseline_entry[metric]["median"] > 0.0:
			columns.append((block, test_name, key, metric, label, baseline_entry[metric]["median"]))
	cpu_total = sum(1 for column in columns if column[0] == "cpu")
	gpu_total = sum(1 for column in columns if column[0] == "gpu")
	rows: list[dict] = []
	for backend in backends:
		ratios_by_block: dict[str, list[float]] = {"all": [], "cpu": [], "gpu": []}
		missing_labels: list[str] = []
		for block, test_name, key, metric, label, baseline_median in columns:
			entry = table.get((backend, test_name, key), {})
			if metric in entry and entry[metric]["median"] > 0.0:
				ratio = entry[metric]["median"] / baseline_median
				ratios_by_block["all"].append(ratio)
				ratios_by_block[block].append(ratio)
			else:
				missing_labels.append(label)
		if not ratios_by_block["all"]:
			continue
		rows.append({
			"backend": backend,
			"all": geometric_mean(ratios_by_block["all"]),
			"cpu": geometric_mean(ratios_by_block["cpu"]) if ratios_by_block["cpu"] else float("nan"),
			"gpu": geometric_mean(ratios_by_block["gpu"]) if ratios_by_block["gpu"] else float("nan"),
			"present": len(ratios_by_block["all"]),
			"total": len(columns),
			"missing": missing_labels,
		})
	native_rows = sorted((row for row in rows if not is_web_backend(row["backend"])), key=lambda row: row["all"])
	web_rows = sorted((row for row in rows if is_web_backend(row["backend"])), key=lambda row: row["all"])
	return native_rows + web_rows, len(columns), cpu_total, gpu_total


def log_ratio_ticks(max_value: float) -> tuple[float, list[float]]:
	"""Selects a log-scale upper limit and clean ratio tick marks for a geomean bar panel."""
	if max_value <= 2.0:
		axis_max = max(1.6, max_value * 1.12)
		candidates = [1.0, 1.2, 1.5, 2.0]
	elif max_value <= 8.0:
		axis_max = max(6.4, max_value * 1.12)
		candidates = [1.0, 1.5, 2.0, 3.0, 5.0, 8.0]
	elif max_value <= 20.0:
		axis_max = max(16.0, max_value * 1.12)
		candidates = [1.0, 2.0, 4.0, 8.0, 15.0]
	else:
		axis_max = max_value * 1.15
		candidates = [1.0, 3.0, 10.0, 30.0, 100.0]
	return axis_max, [tick for tick in candidates if tick <= axis_max * 1.01]


def emit_geomean_panel(
	panel_x: float,
	panel_y: float,
	panel_w: float,
	panel_h: float,
	row_h: float,
	row_ys: list[float],
	web_divider_y: float | None,
	title: str,
	rows: list[dict],
	field: str,
) -> list[str]:
	"""Emits one log-scale horizontal geomean bar panel for overhead_summary.typ."""
	values = [row[field] for row in rows if not math.isnan(row[field])]
	if not values:
		return []
	axis_min = min(0.92 if max(values) <= 2.0 else 0.85, min(values) * 0.96)
	axis_max, ticks = log_ratio_ticks(max(values))
	log_min = math.log10(axis_min)
	log_max = math.log10(axis_max)
	bar_area_w = panel_w - 24.0

	def x_to_pt(ratio: float) -> float:
		clamped = max(axis_min, min(axis_max, ratio))
		return panel_x + ((math.log10(clamped) - log_min) / (log_max - log_min)) * bar_area_w

	lines = [
		f"\t\tplace(top + left, dx: {panel_x:.2f}pt, dy: {panel_y - 13.0:.2f}pt, "
		f"box(width: {bar_area_w:.2f}pt, align(center, text(size: 6.8pt, fill: rgb({typst_string(INK)}), {typst_string(title)}))))",
	]
	for tick in ticks:
		px = x_to_pt(tick)
		is_baseline = abs(tick - 1.0) < 1e-6
		stroke = f"(paint: rgb({typst_string(INK_SECONDARY)}), thickness: 0.55pt, dash: \"densely-dashed\")" if is_baseline else f"0.4pt + rgb({typst_string(GRID)})"
		lines.append(f"\t\tplace(top + left, line(start: ({px:.2f}pt, {panel_y:.2f}pt), end: ({px:.2f}pt, {panel_y + panel_h:.2f}pt), stroke: {stroke}))")
		lines.append(f"\t\tplace(top + left, line(start: ({px:.2f}pt, {panel_y + panel_h:.2f}pt), end: ({px:.2f}pt, {panel_y + panel_h + 2.5:.2f}pt), stroke: 0.5pt + rgb({typst_string(INK_SECONDARY)})))")
		lines.append(
			f"\t\tplace(top + left, dx: {px - 12.0:.2f}pt, dy: {panel_y + panel_h + 4.0:.2f}pt, "
			f"box(width: 24pt, align(center, text(size: 5.6pt, fill: rgb({typst_string(INK_SECONDARY)}), {typst_string(f'{tick:g}\u00d7')}))))"
		)
	if web_divider_y is not None:
		divider_y = panel_y + web_divider_y
		lines.append(
			f"\t\tplace(top + left, line(start: ({panel_x:.2f}pt, {divider_y:.2f}pt), "
			f"end: ({panel_x + bar_area_w:.2f}pt, {divider_y:.2f}pt), stroke: 0.55pt + rgb({typst_string(INK_SECONDARY)})))"
		)
	bar_h = row_h * 0.62
	for row, offset_y in zip(rows, row_ys):
		ratio = row[field]
		if math.isnan(ratio):
			continue
		cy = panel_y + offset_y + row_h * 0.5
		bar_w = max(1.0, x_to_pt(ratio) - panel_x)
		color = style(row["backend"])[1]
		lines.append(f"\t\tplace(top + left, dx: {panel_x:.2f}pt, dy: {cy - bar_h * 0.5:.2f}pt, rect(width: {bar_w:.2f}pt, height: {bar_h:.2f}pt, fill: rgb({typst_string(color)}), stroke: none))")
		value_label = f"{ratio:.2f}\u00d7"
		weight = "bold" if row["backend"] == "noapi-vulkan" else "regular"
		lines.append(
			f"\t\tplace(top + left, dx: {panel_x + bar_w + 2.5:.2f}pt, dy: {cy - 4.0:.2f}pt, "
			f"box(height: 8pt, align(left + horizon, box(fill: white, inset: (x: 1pt, y: 0.4pt), "
			f"text(size: 5.6pt, weight: {typst_string(weight)}, fill: rgb({typst_string(INK)}), {typst_string(value_label)})))))"
		)
	lines.append(f"\t\tplace(top + left, line(start: ({panel_x:.2f}pt, {panel_y:.2f}pt), end: ({panel_x:.2f}pt, {panel_y + panel_h:.2f}pt), stroke: 0.55pt + rgb({typst_string(INK_SECONDARY)})))")
	lines.append(f"\t\tplace(top + left, line(start: ({panel_x:.2f}pt, {panel_y + panel_h:.2f}pt), end: ({panel_x + bar_area_w:.2f}pt, {panel_y + panel_h:.2f}pt), stroke: 0.55pt + rgb({typst_string(INK_SECONDARY)})))")
	lines.append(
		f"\t\tplace(top + left, dx: {panel_x:.2f}pt, dy: {panel_y + panel_h + 13.5:.2f}pt, "
		f"box(width: {bar_area_w:.2f}pt, align(center, text(size: 5.8pt, fill: rgb({typst_string(INK_SECONDARY)}), \"geomean vs. Vk 1.4 (log)\"))))"
	)
	return lines


def plot_overhead_summary(
	table: dict,
	output_dir: pathlib.Path,
	devices: list[str],
	compile_formats: list[str],
) -> None:
	"""Writes three-panel Fig. A geometric mean bar summary (All, CPU, GPU) to overhead_summary.typ."""
	backends = [backend for backend in backends_in(table) if backend not in TIER3_BACKENDS and ablation_of(backend) is None]
	if BASELINE not in backends:
		print(f"no {BASELINE} results; skipping overhead_summary", file=sys.stderr)
		return
	rows, total_count, cpu_count, gpu_count = collect_geomean_rows(table, backends)
	if not rows:
		return

	row_h = 15.0
	divider_gap = 10.0
	row_ys: list[float] = []
	web_divider_y: float | None = None
	cursor_y = 0.0
	for index, row in enumerate(rows):
		if index > 0 and is_web_backend(row["backend"]) and not is_web_backend(rows[index - 1]["backend"]):
			web_divider_y = cursor_y + divider_gap * 0.5
			cursor_y += divider_gap
		row_ys.append(cursor_y)
		cursor_y += row_h
	panel_h = cursor_y

	notes = [
		f"*{style(row['backend'])[0]}: {row['present']}/{row['total']} workloads ({', '.join(row['missing'])} unsupported)."
		for row in rows
		if row["present"] < row["total"]
	]
	top_h = 16.0
	bottom_h = 27.0 + (11.0 * len(notes) if notes else 0.0)
	labels = [style(row["backend"])[0] + ("*" if row["present"] < row["total"] else "") for row in rows]
	left_w = max(estimate_text_width(label, 6.5) for label in labels) + 8.0
	panel_gap = 10.0
	total_w = 540.0
	panel_w = (total_w - left_w - 2.0 * panel_gap) / 3.0
	total_h = top_h + panel_h + bottom_h

	lines = [
		f"\tset text(size: 6.5pt, fill: rgb({typst_string(INK)}), number-width: \"tabular\")",
		f"\tbox(width: {total_w:.2f}pt, height: {total_h:.2f}pt, {{",
	]
	if web_divider_y is not None:
		lines.append(
			f"\t\tplace(top + left, dx: 0pt, dy: {top_h + web_divider_y - 4.5:.2f}pt, "
			f"box(width: {left_w - 5.0:.2f}pt, height: 9pt, "
			f"align(right + horizon, text(size: 5.6pt, style: \"italic\", fill: rgb({typst_string(INK_SECONDARY)}), \"Web (Chrome)\"))))"
		)
	for row, label, offset_y in zip(rows, labels, row_ys):
		weight = "bold" if row["backend"] == "noapi-vulkan" else "regular"
		lines.append(
			f"\t\tplace(top + left, dx: 0pt, dy: {top_h + offset_y:.2f}pt, "
			f"box(width: {left_w - 5.0:.2f}pt, height: {row_h:.2f}pt, "
			f"align(right + horizon, text(size: 6.3pt, weight: {typst_string(weight)}, fill: rgb({typst_string(INK)}), {typst_string(label)}))))"
		)
	panels = [
		("all", f"All {total_count} workloads"),
		("cpu", f"API overhead: CPU ({cpu_count})"),
		("gpu", f"GPU work: GPU ({gpu_count})"),
	]
	for panel_index, (field, title) in enumerate(panels):
		panel_x = left_w + panel_index * (panel_w + panel_gap)
		lines += emit_geomean_panel(panel_x, top_h, panel_w, panel_h, row_h, row_ys, web_divider_y, title, rows, field)
	for note_index, note in enumerate(notes):
		lines.append(
			f"\t\tplace(top + left, dx: {left_w:.2f}pt, dy: {top_h + panel_h + 26.0 + note_index * 10.0:.2f}pt, "
			f"text(size: 5.6pt, style: \"italic\", fill: rgb({typst_string(INK_SECONDARY)}), {typst_string(note)}))"
		)
	lines.append("\t})")
	write_typst(output_dir / "overhead_summary", lines, devices, compile_formats)


def write_csv(table: dict, output_dir: pathlib.Path) -> None:
	"""Writes aggregated per-configuration metrics to summary.csv."""
	path = output_dir / "summary.csv"
	with path.open("w", newline="") as handle:
		writer = csv.writer(handle)
		writer.writerow([
			"backend",
			"test",
			"params",
			"status",
			"repeats",
			"cpu_ms_median",
			"cpu_ms_min",
			"cpu_ms_max",
			"gpu_ms_median",
			"gpu_ms_min",
			"gpu_ms_max",
			"frame_ms_median",
			"detail",
		])
		sorted_items = sorted(
			table.items(),
			key=lambda item: (ORDER.index(item[0][0]) if item[0][0] in ORDER else 99, item[0][1:]),
		)
		for (backend, test_name, params), entry in sorted_items:
			def milliseconds(metric: str, field: str) -> str:
				return f"{entry[metric][field] / 1e6:.6f}" if metric in entry else ""

			writer.writerow([
				backend,
				test_name,
				" ".join(f"{key}={value}" for key, value in params),
				entry["status"],
				entry["repeats"],
				milliseconds("cpu_ns", "median"),
				milliseconds("cpu_ns", "min"),
				milliseconds("cpu_ns", "max"),
				milliseconds("gpu_ns", "median"),
				milliseconds("gpu_ns", "min"),
				milliseconds("gpu_ns", "max"),
				milliseconds("frame_ns", "median"),
				entry["detail"],
			])
	print(f"wrote {path}")


def write_startup_csv(table: dict, output_dir: pathlib.Path) -> None:
	"""Writes median startup breakdown times per backend and test to startup.csv.

	Each row aggregates across all sweep configurations of a test because setup costs barely depend on sweep parameters.
	"""
	rows = collections.defaultdict(lambda: collections.defaultdict(list))
	for (backend, test_name, _), entry in table.items():
		for part, value in entry.get("startup", {}).items():
			rows[(backend, test_name)][part].append(value)
	path = output_dir / "startup.csv"
	with path.open("w", newline="") as handle:
		writer = csv.writer(handle)
		writer.writerow(["backend", "test", "configs", *(part.removesuffix("_ns") + "_ms" for part in STARTUP_PARTS)])
		order = {backend: index for index, backend in enumerate(backends_in(table))}
		for (backend, test_name), parts in sorted(rows.items(), key=lambda item: (order.get(item[0][0], 99), item[0][1])):
			writer.writerow([
				backend,
				test_name,
				len(parts.get("to_first_frame_ns", [])),
				*(f"{statistics.median(parts[part]) / 1e6:.3f}" if parts.get(part) else "" for part in STARTUP_PARTS),
			])
	print(f"wrote {path}")


def collect_ablation_rows(table: dict) -> list[dict]:
	"""Builds Design-section ablation comparison rows against each ablation's shipped parent backend."""
	rows: list[dict] = []
	for parent, suffix, shipped_design, ablated_design, workloads in ABLATION_TABLE_SPEC:
		backend = f"{parent}-{suffix}"
		if not any(key[0] == backend for key in table):
			continue
		parent_label = style(parent)[0]
		for block, test_name, params, workload_label in workloads:
			param_key = tuple(sorted(params.items()))
			metric = f"{block}_ns"
			parent_entry = table.get((parent, test_name, param_key))
			ablated_entry = table.get((backend, test_name, param_key))
			if parent_entry is None or ablated_entry is None:
				continue
			shipped_ns = parent_entry.get(metric, {}).get("median") if parent_entry["status"] == "ok" else None
			ablated_ns = ablated_entry.get(metric, {}).get("median") if ablated_entry["status"] == "ok" else None
			ratio = (ablated_ns / shipped_ns) if (shipped_ns and ablated_ns is not None) else None
			delta_pct = ((ablated_ns - shipped_ns) / shipped_ns * 100.0) if (shipped_ns and ablated_ns is not None) else None
			rows.append({
				"parent": parent,
				"parent_label": parent_label,
				"backend": backend,
				"ablation": suffix,
				"shipped_design": shipped_design,
				"ablated_design": ablated_design,
				"workload": workload_label,
				"test": test_name,
				"params": " ".join(f"{key}={value}" for key, value in param_key),
				"metric": block.upper(),
				"status": ablated_entry["status"],
				"shipped_ms": shipped_ns / 1e6 if shipped_ns is not None else None,
				"ablated_ms": ablated_ns / 1e6 if ablated_ns is not None else None,
				"ratio": ratio,
				"delta_pct": delta_pct,
			})
	return rows


def format_ablation_ratio(row: dict) -> str:
	"""Formats an ablation slowdown/speedup ratio or timeout/status cell."""
	if row["status"] == "timeout":
		return "T/O"
	if row["ratio"] is None:
		return "\u2014"
	return f"{row['ratio']:.2f}\u00d7"


def format_ablation_ms(milliseconds: float | None) -> str:
	"""Formats a millisecond value compactly for ablation tables."""
	if milliseconds is None:
		return "\u2014"
	if milliseconds < 0.1:
		return f"{milliseconds:.4f}"
	if milliseconds < 10.0:
		return f"{milliseconds:.3f}"
	return f"{milliseconds:.2f}"


def write_ablations_csv(rows: list[dict], output_dir: pathlib.Path) -> pathlib.Path:
	"""Writes Design-section ablation comparison rows to ablations.csv."""
	path = output_dir / "ablations.csv"
	fields = [
		"backend",
		"parent",
		"ablation",
		"shipped_design",
		"ablated_design",
		"workload",
		"test",
		"params",
		"metric",
		"status",
		"shipped_ms",
		"ablated_ms",
		"ratio",
		"delta_pct",
	]
	with path.open("w", newline="") as handle:
		writer = csv.DictWriter(handle, fieldnames=fields)
		writer.writeheader()
		for row in rows:
			writer.writerow({
				"backend": row["backend"],
				"parent": row["parent"],
				"ablation": row["ablation"],
				"shipped_design": row["shipped_design"],
				"ablated_design": row["ablated_design"],
				"workload": row["workload"],
				"test": row["test"],
				"params": row["params"],
				"metric": row["metric"],
				"status": row["status"],
				"shipped_ms": f"{row['shipped_ms']:.6f}" if row["shipped_ms"] is not None else "",
				"ablated_ms": f"{row['ablated_ms']:.6f}" if row["ablated_ms"] is not None else "",
				"ratio": f"{row['ratio']:.4f}" if row["ratio"] is not None else "",
				"delta_pct": f"{row['delta_pct']:+.2f}" if row["delta_pct"] is not None else "",
			})
	print(f"wrote {path}")
	return path


def write_ablations_markdown(rows: list[dict], output_dir: pathlib.Path) -> pathlib.Path:
	"""Writes a Markdown Design-section ablation summary table to ablations.md."""
	path = output_dir / "ablations.md"
	lines = [
		"| Backend | Design choice | Ablation | Workload | Metric | Shipped (ms) | Ablated (ms) | Ratio | Delta |",
		"| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
	]
	for row in rows:
		delta = f"{row['delta_pct']:+.1f}%" if row["delta_pct"] is not None else "\u2014"
		lines.append(
			f"| {row['parent_label']} | {row['shipped_design']} | {row['ablated_design']} "
			f"| {row['workload']} | {row['metric']} | {format_ablation_ms(row['shipped_ms'])} "
			f"| {format_ablation_ms(row['ablated_ms'])} | {format_ablation_ratio(row)} | {delta} |"
		)
	path.write_text("\n".join(lines) + "\n")
	print(f"wrote {path}")
	return path


def typst_ratio_cell(row: dict) -> str:
	"""Formats the Ratio column cell in ablations.typ with semantic weight and tint."""
	label = format_ablation_ratio(row)
	if row["status"] == "timeout":
		return f"text(weight: \"bold\", fill: rgb(\"#6e1423\"), {typst_string(label)})"
	ratio = row["ratio"]
	if ratio is None:
		return f"text(fill: rgb({typst_string(INK_SECONDARY)}), {typst_string(label)})"
	if ratio >= 1.15:
		return f"text(weight: \"bold\", fill: rgb(\"#9c2724\"), {typst_string(label)})"
	if ratio <= 0.90:
		return f"text(weight: \"bold\", fill: rgb(\"#1c5cab\"), {typst_string(label)})"
	return f"text(fill: rgb({typst_string(INK)}), {typst_string(label)})"


def write_ablations_typst(
	rows: list[dict],
	output_dir: pathlib.Path,
	devices: list[str],
	compile_formats: list[str],
) -> pathlib.Path:
	"""Writes a booktabs-style Typst table for the paper Design section to ablations.typ."""
	groups: list[list[dict]] = []
	for row in rows:
		group_key = (row["parent"], row["ablation"])
		if not groups or (groups[-1][0]["parent"], groups[-1][0]["ablation"]) != group_key:
			groups.append([row])
		else:
			groups[-1].append(row)

	lines = [
		f"\tset text(size: 7.5pt, fill: rgb({typst_string(INK)}), number-width: \"tabular\")",
		"\ttable(",
		"\t\tcolumns: (auto, auto, auto, auto, auto, auto, auto, auto),",
		"\t\talign: (left, left, left, left, center, right, right, right),",
		"\t\tstroke: none,",
		"\t\tinset: (x: 5.5pt, y: 3.2pt),",
		f"\t\ttable.hline(stroke: 0.9pt + rgb({typst_string(INK)})),",
		"\t\ttable.header(",
		"\t\t\tstrong[Backend], strong[Design choice], strong[Ablation], strong[Workload],",
		"\t\t\tstrong[Metric], strong[Shipped (ms)], strong[Ablated (ms)], strong[Ratio],",
		"\t\t),",
		f"\t\ttable.hline(stroke: 0.5pt + rgb({typst_string(INK)})),",
	]
	previous_parent = None
	for group_index, group_rows in enumerate(groups):
		parent = group_rows[0]["parent"]
		if group_index > 0:
			rule_stroke = f"0.55pt + rgb({typst_string(INK_SECONDARY)})" if parent != previous_parent else f"0.35pt + rgb({typst_string(GRID)})"
			lines.append(f"\t\ttable.hline(stroke: {rule_stroke}),")
		previous_parent = parent
		span = len(group_rows)
		for row_index, row in enumerate(group_rows):
			cells: list[str] = []
			if row_index == 0:
				cells.append(f"table.cell(rowspan: {span}, align: left + horizon, text({typst_string(row['parent_label'])}))")
				cells.append(f"table.cell(rowspan: {span}, align: left + horizon, text({typst_string(row['shipped_design'])}))")
				cells.append(f"table.cell(rowspan: {span}, align: left + horizon, text({typst_string(row['ablated_design'])}))")
			cells += [
				f"text({typst_string(row['workload'])})",
				f"text(fill: rgb({typst_string(INK_SECONDARY)}), {typst_string(row['metric'])})",
				f"text({typst_string(format_ablation_ms(row['shipped_ms']))})",
				f"text({typst_string(format_ablation_ms(row['ablated_ms']))})",
				typst_ratio_cell(row),
			]
			lines.append("\t\t" + ", ".join(cells) + ",")
	lines += [
		f"\t\ttable.hline(stroke: 0.9pt + rgb({typst_string(INK)})),",
		"\t)",
	]
	return write_typst(output_dir / "ablations", lines, devices, compile_formats, aliases=("ablation_table",), margin_pt=6.0)


def write_ablations_tables(
	table: dict,
	output_dir: pathlib.Path,
	devices: list[str],
	compile_formats: list[str],
) -> None:
	"""Writes CSV, Markdown, and Typst Design-section ablation tables when ablation runs are present."""
	rows = collect_ablation_rows(table)
	if not rows:
		return
	write_ablations_csv(rows, output_dir)
	write_ablations_markdown(rows, output_dir)
	write_ablations_typst(rows, output_dir, devices, compile_formats)


def main() -> int:
	"""CLI entry point for generating Typst paper figures and summary tables."""
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("results", nargs="+", type=pathlib.Path, help="results JSON files from run_all.py")
	parser.add_argument("--out", type=pathlib.Path, default=ROOT / "paper" / "figures")
	parser.add_argument("--metric", choices=["cpu", "gpu", "frame"], default="cpu", help="Fig. B's metric")
	parser.add_argument("--full-cell-width", type=float, default=24.0, help="column width in pt for full supplement heatmaps")
	parser.add_argument(
		"--compile",
		action="append",
		choices=["pdf", "png", "svg"],
		default=[],
		help="also compile each generated .typ file via typst compile (repeatable)",
	)
	arguments = parser.parse_args()

	arguments.out.mkdir(parents=True, exist_ok=True)
	table, devices = load(arguments.results)
	if len(devices) > 1:
		print(f"warning: results from several GPUs mixed together: {devices}", file=sys.stderr)
	metric = f"{arguments.metric}_ns"
	plot_drawcalls_scaling(table, metric, arguments.out, devices, arguments.compile)
	plot_overhead_heatmap(table, arguments.out, devices, arguments.compile)
	plot_overhead_summary(table, arguments.out, devices, arguments.compile)
	plot_full_heatmaps(table, arguments.out, devices, arguments.compile, arguments.full_cell_width)
	plot_browser_sponza(table, arguments.out, devices, arguments.compile)
	write_csv(table, arguments.out)
	write_startup_csv(table, arguments.out)
	write_ablations_tables(table, arguments.out, devices, arguments.compile)
	import deployment
	rows = deployment.collect_backend_rows()
	deployment.attach_timing_metrics(rows, arguments.results)
	csv_path = deployment.write_deployment_outputs(rows, arguments.out)
	print(f"wrote {csv_path}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
