#!/usr/bin/env python3
"""Turns results JSON files into paper figures and summary CSV tables.

Generated outputs (PDF for LaTeX and PNG for preview):
- drawcalls_scaling: CPU time per frame versus draw count, one panel per variant (Fig. B).
- overhead_heatmap: Fig. A curated configurations plus large workloads relative to raw Vulkan 1.4.
- overhead_heatmap_full_{cpu,gpu}: Supplement grids across every backend and configuration per metric.
- browser_sponza: Side-by-side GPU and CPU submit times on Sponza across native and browser backends.
- summary.csv: Table view of every aggregated metric backing the figures.
- startup.csv: Time to first frame per backend and test split into backend, test setup, and first frame (Table 2).
- deployment.csv: Table 2 binary, bundle, LOC, and startup metrics generated via scripts/deployment.py.

Each configuration value is the median over repeats of each run's per-frame median, preserving min and max as spread.

Usage: python3 scripts/plots.py [--out DIR] [--metric {cpu,gpu,frame}] results...
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import pathlib
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors  # noqa: E402
import matplotlib.lines  # noqa: E402
import matplotlib.pyplot  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASELINE = "vulkan-1.4"  # raw Vulkan 1.4, bindless (backends/vulkan/CMakeLists.txt)

# Assign each backend a fixed color and marker; reference baselines use dashed ink lines.
STYLE = {
	# backend -> (label, color, marker, dashed)
	"noapi-vulkan":        ("no-api (Vulkan)",          "#2a78d6", "o", False),
	"nographicsapi":       ("NoGraphicsAPI",            "#eb6834", "s", False),
	"lightweightvk":       ("LightweightVK",            "#1baf7a", "^", False),
	"igl":                 ("IGL",                      "#eda100", "D", False),
	"sdl3gpu":             ("SDL3 GPU",                 "#e87ba4", "v", False),
	"nvrhi":               ("NVRHI",                    "#008300", "P", False),
	"noapi-webgpu":        ("no-api (WebGPU, Dawn)",    "#6250d6", "X", False),
	"noapi-webgpu-chrome": ("no-api (Chrome, wasm64)",  "#8c3fb5", "P", False),
	"typegpu-chrome":      ("TypeGPU (Chrome, TS)",     "#d94f70", "v", False),
	"threejs-chrome":      ("Three.js (Chrome, WebGPU)","#b07d12", "h", False),
	"webgpu-wgpu":         ("wgpu-native",              "#e34948", "h", False),
	"webgpu-dawn":         ("Dawn (raw)",               "#52514e", "s", True),
	"webgpu-dawn-chrome":  ("WebGPU (Chrome, wasm64)",  "#6c6a66", "D", True),
	"webgpu-js-chrome":    ("WebGPU (Chrome, JS)",      "#9a9893", "^", True),
	"vulkan":              ("Vulkan 1.3 (raw)",         "#8a8985", "D", True),
	"vulkan-1.4":          ("Vulkan 1.4 (bindless)",    "#0b0b0b", "o", True),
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
_HEAT_STOPS = [  # (ratio vs. raw Vulkan 1.4, color)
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
DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
	"nab_diverging",
	[
		((math.log2(ratio) - math.log2(HEAT_MIN)) / (math.log2(HEAT_MAX) - math.log2(HEAT_MIN)), color)
		for ratio, color in _HEAT_STOPS
	],
)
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
FIG_A_HIDDEN = {"addradd", "monoswitch", "heapcopy"}  # ablation suffixes omitted from Fig. A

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
		return (f"{label} − {ABLATION_LABEL[suffix]}", color, marker, True)
	return (backend, "#a5a49f", "o", False)


def setup_matplotlib() -> None:
	"""Configures matplotlib publication styles, TrueType PDF fonts, and figure defaults."""
	matplotlib.pyplot.rcParams.update({
		# ACM TAPS rejects Type 3 fonts; fonttype 42 embeds TrueType.
		"pdf.fonttype": 42,
		"ps.fonttype": 42,
		"font.family": "serif",
		"font.size": 7,
		"axes.titlesize": 7,
		"axes.labelsize": 7,
		"xtick.labelsize": 6,
		"ytick.labelsize": 6,
		"legend.fontsize": 6,
		"axes.edgecolor": INK_SECONDARY,
		"axes.labelcolor": INK,
		"xtick.color": INK_SECONDARY,
		"ytick.color": INK_SECONDARY,
		"axes.linewidth": 0.5,
		"xtick.major.width": 0.5,
		"ytick.major.width": 0.5,
		"xtick.minor.width": 0.3,
		"ytick.minor.width": 0.3,
		"axes.grid": True,
		"grid.color": GRID,
		"grid.linewidth": 0.4,
		"axes.spines.top": False,
		"axes.spines.right": False,
		"savefig.dpi": 300,
		"savefig.bbox": "tight",
		"savefig.pad_inches": 0.02,
	})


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


def save(figure, stem: pathlib.Path, devices: list[str]) -> None:
	"""Saves a matplotlib figure to PDF and PNG files and closes it."""
	figure.savefig(stem.with_suffix(".pdf"), metadata={"Subject": "; ".join(devices)})
	figure.savefig(stem.with_suffix(".png"))
	matplotlib.pyplot.close(figure)
	print(f"wrote {stem}.pdf/.png")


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


def plot_drawcalls_panel(axis, rows: list, backends: list[str], variant: str, metric: str, any_timeout: list) -> None:
	"""Plots all backend series and timeout markers into one draw-call scaling variant panel."""
	for backend in backends:
		points = []
		for (row_backend, _, params), entry in rows:
			param_map = params_dict(params)
			if row_backend == backend and param_map.get("variant") == variant and metric in entry:
				points.append((int(param_map["draws"]), entry[metric]))
		if not points:
			continue
		points.sort()
		label, color, marker, dashed = style(backend)
		timed_out = sorted(
			int(params_dict(params)["draws"])
			for (row_backend, _, params), entry in rows
			if row_backend == backend and params_dict(params).get("variant") == variant and entry["status"] == "timeout"
		)
		xs = [draws for draws, _ in points]
		ys = [measurement["median"] / 1e6 for _, measurement in points]
		lo = [(measurement["median"] - measurement["min"]) / 1e6 for _, measurement in points]
		hi = [(measurement["max"] - measurement["median"]) / 1e6 for _, measurement in points]
		axis.errorbar(
			xs,
			ys,
			yerr=[lo, hi],
			color=color,
			marker=marker,
			markersize=3.5,
			linewidth=1.0,
			linestyle="--" if dashed else "-",
			capsize=0,
			elinewidth=0.6,
			markeredgecolor="white",
			markeredgewidth=0.4,
			label=label,
			zorder=3,
		)
		# Pin timed-out points as hollow arrows along the top edge.
		top = axis.get_xaxis_transform()  # x in data, y in axes fraction
		for x_position in timed_out:
			axis.plot(
				[x_position],
				[0.97],
				transform=top,
				marker="^",
				markersize=4,
				markerfacecolor="white",
				markeredgecolor=color,
				markeredgewidth=0.8,
				linestyle="none",
				clip_on=False,
				zorder=4,
			)
		if timed_out and points:
			axis.annotate(
				"",
				xy=(timed_out[0], 0.97),
				xycoords=top,
				xytext=(xs[-1], ys[-1]),
				textcoords="data",
				arrowprops=dict(arrowstyle="-", color=color, linewidth=0.8, linestyle=":", shrinkA=0, shrinkB=2),
			)
			any_timeout.append(entry_limit(rows, backend, variant))
	axis.set_xscale("log")
	axis.set_yscale("log")
	axis.set_title(VARIANT_LABEL.get(variant, variant), color=INK)
	axis.set_xlabel("Draws per frame")


def plot_drawcalls_scaling(table: dict, metric: str, output_dir: pathlib.Path, devices: list[str]) -> None:
	"""Plots Fig. B draw-call scaling curves across variants on log-log axes."""
	rows = [(key, value) for key, value in table.items() if key[1] == "drawcalls" and key[0] not in TIER3_BACKENDS]
	if not rows:
		return
	variants = [variant for variant in VARIANT_LABEL if any(params_dict(key[2]).get("variant") == variant for key, _ in rows)]
	backends = backends_in({key: value for key, value in rows})

	figure, axes = matplotlib.pyplot.subplots(1, len(variants), figsize=(7.0, 1.9), sharey=True, squeeze=False)
	axes = axes[0]
	any_timeout: list = []
	for axis, variant in zip(axes, variants):
		plot_drawcalls_panel(axis, rows, backends, variant, metric, any_timeout)
	axes[0].set_ylabel(f"{metric_label(metric)} per frame (ms)")

	handles, labels = axes[0].get_legend_handles_labels()
	for axis in axes[1:]:
		for handle, label in zip(*axis.get_legend_handles_labels()):
			if label not in labels:
				handles.append(handle)
				labels.append(label)
	if any_timeout:
		limit = max((timeout_s for timeout_s in any_timeout if timeout_s), default=None)
		handles.append(
			matplotlib.lines.Line2D(
				[],
				[],
				marker="^",
				markersize=4,
				markerfacecolor="white",
				markeredgecolor=INK_SECONDARY,
				markeredgewidth=0.8,
				linestyle=":",
				color=INK_SECONDARY,
				linewidth=0.8,
			)
		)
		labels.append("timed out" + (f" (run > {limit:g} s)" if limit else ""))
	if len(labels) >= 2:
		figure.legend(
			handles,
			labels,
			loc="lower center",
			ncol=min(len(labels), 5),
			frameon=False,
			bbox_to_anchor=(0.5, -0.2 - 0.06 * ((len(labels) - 1) // 5)),
		)
	save(figure, output_dir / "drawcalls_scaling", devices)


def format_time(nanoseconds: float) -> str:
	"""Formats a nanosecond median compactly for heatmap cell labels."""
	for unit, scale in (("s", 1e9), ("ms", 1e6), ("\u00b5s", 1e3)):
		if nanoseconds >= scale:
			value = nanoseconds / scale
			return f"{value:.1f}{unit}" if value < 10 else f"{value:.0f}{unit}"
	return f"{nanoseconds:.0f}ns"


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


def annotate_heatmap_cells(
	axis,
	values: list[list[float]],
	texts: list[list[str]],
	timeouts: set,
	cell_width: float,
) -> None:
	"""Draws missing-cell hatching, timeout overlays, and formatted median labels on a heatmap axis."""
	# Hatch unsupported or missing cells so they do not read as 1x neutral gray.
	for y, row in enumerate(values):
		for x, value in enumerate(row):
			if math.isnan(value):
				axis.add_patch(
					matplotlib.pyplot.Rectangle(
						(x - 0.5, y - 0.5),
						1,
						1,
						facecolor="white",
						edgecolor=GRID,
						hatch="////",
						linewidth=0,
						zorder=1,
					)
				)
	# Render timed-out cells in solid black with a white T/O label at every cell width.
	for x, y, _ in timeouts:
		axis.add_patch(matplotlib.pyplot.Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="black", linewidth=0, zorder=1))
		axis.text(
			x,
			y,
			"T/O",
			ha="center",
			va="center",
			fontsize=3.5 if cell_width < 0.2 else 4.5,
			color="white",
			rotation=90 if cell_width < 0.12 else 0,
		)
	for y, row in enumerate(texts if cell_width >= 0.2 else []):
		for x, text in enumerate(row):
			if text == "T/O":
				continue
			value = values[y][x]
			dark_cell = not math.isnan(value) and (value < -1.2 or value > 1.8)
			if dark_cell:
				text_color = "white"
			elif text == "n/a":
				text_color = INK_SECONDARY
			else:
				text_color = INK
			axis.text(x, y, text, ha="center", va="center", fontsize=4.5, color=text_color)


def add_heatmap_blocks_and_colorbar(
	figure,
	axis,
	image,
	columns: list,
	backends: list[str],
	timeouts: set,
	bar_label: str,
) -> None:
	"""Draws contiguous block separators, block headers, and the shared log2 ratio colorbar."""
	# Add wider white separators and headers for contiguous column blocks.
	starts = [x for x, column in enumerate(columns) if column[4] and (x == 0 or columns[x - 1][4] != column[4])]
	for index, start_x in enumerate(starts):
		end_x = starts[index + 1] if index + 1 < len(starts) else len(columns)
		if start_x:
			axis.axvline(start_x - 0.5, color="white", linewidth=3, zorder=5)
		axis.text(
			(start_x + end_x - 1) / 2,
			-0.62,
			FIG_A_BLOCKS.get(columns[start_x][4], columns[start_x][4]),
			ha="center",
			va="bottom",
			fontsize=6,
			color=INK,
		)
		axis.plot([start_x - 0.4, end_x - 0.6], [-0.58, -0.58], color=INK_SECONDARY, linewidth=0.5, clip_on=False)
	axis.set_ylim(len(backends) - 0.5, -0.5)  # keep header rules outside axis bounds
	bar = figure.colorbar(image, ax=axis, fraction=0.03, pad=0.01, ticks=[math.log2(tick) for tick in HEAT_TICKS])
	bar.ax.set_yticklabels([f"{tick:g}x" for tick in HEAT_TICKS[:-1]] + [f"\u2265{HEAT_TICKS[-1]:g}x"])
	bar.outline.set_visible(False)
	bar.set_label(bar_label, fontsize=6)
	if timeouts:
		limit = max((timeout_s for _, _, timeout_s in timeouts if timeout_s), default=None)
		bar.ax.text(
			0.5,
			1.03,
			"T/O: timed out" + (f"\n(run > {limit:g} s)" if limit else ""),
			transform=bar.ax.transAxes,
			ha="center",
			va="bottom",
			fontsize=4.5,
			color=INK_SECONDARY,
		)


def draw_heatmap(
	table: dict,
	backends: list[str],
	columns: list,
	stem: pathlib.Path,
	devices: list[str],
	bar_label: str,
	max_width: float,
) -> None:
	"""Renders a diverging ratio heatmap relative to the baseline with block headers and timeout markers.

	Each column entry is (test, params, metric, label, block).
	Consecutive columns sharing a block receive a header and separating gap.
	"""
	if BASELINE not in backends:
		print(f"no {BASELINE} results; skipping {stem.name}", file=sys.stderr)
		return

	values, texts, timeouts = collect_heatmap_matrix(table, backends, columns)
	width = min(max_width, 1.2 + 0.32 * len(columns))
	figure, axis = matplotlib.pyplot.subplots(figsize=(width, 0.35 + 0.2 * len(backends)))
	axis.grid(False)
	axis.set_facecolor(NEUTRAL)
	norm = matplotlib.colors.Normalize(vmin=math.log2(HEAT_MIN), vmax=math.log2(HEAT_MAX))  # values outside are clipped
	image = axis.imshow(values, cmap=DIVERGING, norm=norm, aspect="auto", interpolation="nearest")
	# Omit dense cell text below 0.2 in width so colors carry the figure.
	cell_width = (width - 1.2) / len(columns)
	annotate_heatmap_cells(axis, values, texts, timeouts, cell_width)
	axis.set_xticks(
		range(len(columns)),
		[column[3] for column in columns],
		rotation=45 if max_width <= 7 else 60,
		ha="right",
		rotation_mode="anchor",
	)
	axis.set_yticks(range(len(backends)), [style(backend)[0] for backend in backends])
	axis.tick_params(length=0)
	for spine in axis.spines.values():
		spine.set_visible(False)
	# Draw thin white gaps between cells.
	axis.set_xticks([x - 0.5 for x in range(1, len(columns))], minor=True)
	axis.set_yticks([y - 0.5 for y in range(1, len(backends))], minor=True)
	axis.grid(which="minor", color="white", linewidth=0.8)
	axis.tick_params(which="minor", length=0)
	add_heatmap_blocks_and_colorbar(figure, axis, image, columns, backends, timeouts, bar_label)
	save(figure, stem, devices)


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


def plot_overhead_heatmap(table: dict, output_dir: pathlib.Path, devices: list[str]) -> None:
	"""Plots Fig. A across the curated columns using each column's designated metric."""
	columns = []
	for block, test_name, params, label in FIG_A_COLUMNS:
		key = tuple(sorted(params.items()))
		if any(table_key[1] == test_name and table_key[2] == key for table_key in table):
			columns.append((test_name, key, f"{block}_ns", label, block))
		else:
			print(f"note: Fig. A column '{label}' has no results; left out", file=sys.stderr)
	backends = [
		backend
		for backend in backends_in(table)
		if backend not in TIER3_BACKENDS and not ((ablated := ablation_of(backend)) and ablated[1] in FIG_A_HIDDEN)
	]
	draw_heatmap(table, backends, columns, output_dir / "overhead_heatmap", devices, "Time vs. Vulkan 1.4 (bindless)", max_width=7.0)


def plot_full_heatmaps(table: dict, output_dir: pathlib.Path, devices: list[str]) -> None:
	"""Plots supplementary full heatmaps covering every configuration per metric."""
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
			f"{metric_label(metric)} time vs. Vulkan 1.4 (bindless)",
			max_width=14.0,
		)


def plot_browser_sponza(table: dict, output_dir: pathlib.Path, devices: list[str]) -> None:
	"""Plots side-by-side GPU and CPU submit times on Sponza across the portability and browser ladder."""
	for samples in ("1", "4"):
		key = tuple(sorted({"height": "1080", "samples": samples}.items()))
		present = [backend for backend in SPONZA_LADDER if (backend, "sponza", key) in table and "gpu_ns" in table[(backend, "sponza", key)]]
		if len(present) >= 2 and any(backend.endswith("-chrome") for backend in present):
			break
	else:
		return

	figure, axes = matplotlib.pyplot.subplots(1, 2, figsize=(7.0, 0.45 + 0.22 * len(present)), sharey=True)
	ys = list(range(len(present)))
	for axis, (metric, title) in zip(axes, (("gpu_ns", "GPU frame time (ms)"), ("cpu_ns", "CPU submit time (ms)"))):
		values = [table[(backend, "sponza", key)][metric]["median"] / 1e6 for backend in present]
		lo = [(table[(backend, "sponza", key)][metric]["median"] - table[(backend, "sponza", key)][metric]["min"]) / 1e6 for backend in present]
		hi = [(table[(backend, "sponza", key)][metric]["max"] - table[(backend, "sponza", key)][metric]["median"]) / 1e6 for backend in present]
		colors = [style(backend)[1] for backend in present]
		axis.barh(ys, values, height=0.62, color=colors, edgecolor="none", zorder=3)
		axis.errorbar(values, ys, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
		hi_max = max(value + error for value, error in zip(values, hi)) if values else 1.0
		axis.set_xlim(0, hi_max * 1.22)
		for y, value in zip(ys, values):
			axis.text(value + hi_max * 0.02, y, f"{value:.2f}" if value < 10 else f"{value:.1f}", va="center", ha="left", fontsize=5.5, color=INK)
		axis.set_title(title, color=INK)
		axis.set_xlabel("ms / frame")
		axis.grid(axis="y", visible=False)
	axes[0].set_yticks(ys, [style(backend)[0] for backend in present])
	axes[0].invert_yaxis()
	save(figure, output_dir / "browser_sponza", devices)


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


def main() -> int:
	"""CLI entry point for generating paper figures and summary CSV tables."""
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("results", nargs="+", type=pathlib.Path, help="results JSON files from run_all.py")
	parser.add_argument("--out", type=pathlib.Path, default=ROOT / "paper" / "figures")
	parser.add_argument("--metric", choices=["cpu", "gpu", "frame"], default="cpu", help="Fig. B's metric")
	arguments = parser.parse_args()

	setup_matplotlib()
	arguments.out.mkdir(parents=True, exist_ok=True)
	table, devices = load(arguments.results)
	if len(devices) > 1:
		print(f"warning: results from several GPUs mixed together: {devices}", file=sys.stderr)
	metric = f"{arguments.metric}_ns"
	plot_drawcalls_scaling(table, metric, arguments.out, devices)
	plot_overhead_heatmap(table, arguments.out, devices)
	plot_full_heatmaps(table, arguments.out, devices)
	plot_browser_sponza(table, arguments.out, devices)
	write_csv(table, arguments.out)
	write_startup_csv(table, arguments.out)
	import deployment
	rows = deployment.collect_backend_rows()
	deployment.attach_timing_metrics(rows, arguments.results)
	csv_path = deployment.write_deployment_outputs(rows, arguments.out)
	print(f"wrote {csv_path}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
