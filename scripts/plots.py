#!/usr/bin/env python3
"""Turn results JSON into the paper's figures and a CSV table of everything plotted.

    scripts/plots.py results/intel-r-graphics-rpl-u/*.json          # -> paper/figures/
    scripts/plots.py results/**/*.json --out /tmp/figs --metric gpu

Figures (PDF for LaTeX, PNG for a quick look):
  drawcalls_scaling   CPU time per frame vs draw count, one panel per variant (Fig. B)
  overhead_heatmap    Fig. A: one configuration per test plus the large workloads, relative to raw
                      Vulkan 1.4; API-overhead tests in CPU time, GPU work in GPU time (FIG_A_COLUMNS)
  overhead_heatmap_full_{cpu,gpu}
                      supplement: every backend x every configuration, once per metric
  summary.csv         the table view: every aggregated number either figure is drawn from
  startup.csv         time to first frame per backend and test, split into backend creation, test
                      setup (shader compilation for no-api, which compiles Slang at runtime, while the
                      other backends load offline-compiled SPIR-V / WGSL) and the first frame (Table 2)

Each configuration's value is the median over repeats of each run's per-frame median; the
min and max over repeats are kept as the spread.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASELINE = "vulkan-1.4"  # raw Vulkan 1.4, bindless (backends/vulkan/CMakeLists.txt)

# ---------------------------------------------------------------------------
# Identity: every backend keeps one color and one marker in every figure. Colors are the validated
# categorical palette in its fixed order; the reference baselines are drawn in ink and dashed so they
# read as references rather than competitors. Markers are the second channel, so nothing depends on
# telling two hues apart (several slots sit below 3:1 contrast, hence direct labels as well).
# ---------------------------------------------------------------------------
STYLE = {
    #  backend                label                       color      marker  dashed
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
# Diverging blue <-> red with a gray midpoint: blue is faster than raw Vulkan, red slower. The scale is
# log2(ratio) from 0.25x to 20x; the slow arm runs peach -> red -> maroon so 2x, 4x, 8x and 20x stay
# distinguishable. OKLab lightness falls monotonically away from the midpoint on both arms.
HEAT_MIN, HEAT_MAX = 0.25, 20.0
_HEAT_STOPS = [  # (ratio vs. raw Vulkan 1.4, color)
    (0.25, "#1c5cab"), (0.5, "#6da7ec"), (0.75, "#c4d9f2"), (1.0, NEUTRAL),
    (1.5, "#f5cbb4"), (2.0, "#f0a07c"), (4.0, "#dc5f42"), (8.0, "#b3302f"), (20.0, "#6e1423"),
]
DIVERGING = LinearSegmentedColormap.from_list("nab_diverging", [
    ((math.log2(r) - math.log2(HEAT_MIN)) / (math.log2(HEAT_MAX) - math.log2(HEAT_MIN)), c)
    for r, c in _HEAT_STOPS])
HEAT_TICKS = [0.25, 0.5, 1, 2, 4, 8, 20]

VARIANT_LABEL = {
    "native": "Native per-draw path",
    "push": "Push constants",
    "baseinstance": "firstInstance",
    "indirect": "Multi-draw indirect",
}


# no-api ablation rows (built with NAB_NOAPI_ABLATIONS): nab-noapi-<backend>-<suffix>, the shipped design
# with one decision swapped for the conventional approach it replaced. They take their parent's color,
# dashed, and sit right below it.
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


def ablation_of(backend: str) -> tuple[str, str] | None:
    """(parent backend, ablation suffix) for an ablation row, else None."""
    for parent in ("noapi-vulkan", "noapi-webgpu"):
        suffix = backend.removeprefix(parent + "-")
        if suffix != backend and suffix in ABLATION_LABEL:
            return parent, suffix
    return None


def style(backend: str):
    if backend in STYLE:
        return STYLE[backend]
    if ablated := ablation_of(backend):
        parent, suffix = ablated
        label, color, marker, _ = STYLE[parent]
        return (f"{label} − {ABLATION_LABEL[suffix]}", color, marker, True)
    return (backend, "#a5a49f", "o", False)


def setup_matplotlib():
    plt.rcParams.update({
        # ACM's TAPS rejects Type 3 fonts; 42 embeds TrueType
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


# ---------------------------------------------------------------------------
# Loading and aggregation
# ---------------------------------------------------------------------------

# Process start -> first frame submitted, and the pieces it is made of (harness/src/main.cpp, web/run.py)
STARTUP_PARTS = ("to_first_frame_ns", "backend_ns", "test_ns", "first_frame_ns", "module_load_ns", "browser_cold_ns")


def config_key(run: dict) -> tuple:
    return (run["test"], tuple(sorted(run.get("params", {}).items())))


def load(paths: list[Path]) -> tuple[dict, list[str]]:
    """{(backend, test, params): {"status", "detail", metric: {"median","min","max","n"}}}, devices"""
    grouped: dict = defaultdict(list)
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
        ok = [r for r in runs if r.get("status") == "ok"]
        entry = {"status": "ok" if ok else runs[0].get("status", "error"),
                 "detail": "" if ok else runs[0].get("detail", ""), "repeats": len(ok)}
        if entry["status"] == "timeout":
            entry["timeout_s"] = limits[id(runs[0])]
        for metric in ("cpu_ns", "gpu_ns", "frame_ns"):
            medians = [r["metrics"][metric]["median"] for r in ok if r["metrics"][metric]["n"]]
            if medians:
                entry[metric] = {"median": statistics.median(medians), "min": min(medians), "max": max(medians)}
        for part in STARTUP_PARTS:
            values = [r["startup"][part] for r in ok if r.get("startup", {}).get(part)]
            if values:
                entry.setdefault("startup", {})[part] = statistics.median(values)
        table[key] = entry
    return table, sorted(devices)


def params_dict(params: tuple) -> dict:
    return dict(params)


def backends_in(table: dict) -> list[str]:
    present = {k[0] for k in table}
    out = []
    for b in ORDER:
        if b in present:
            out.append(b)
        out += sorted(p for p in present if (a := ablation_of(p)) and a[0] == b)
    return out + sorted(present - set(out))


# ---------------------------------------------------------------------------
# Fig. B: draw-call scaling
# ---------------------------------------------------------------------------

def plot_drawcalls_scaling(table: dict, metric: str, out: Path, devices: list[str]):
    rows = [(k, v) for k, v in table.items() if k[1] == "drawcalls" and k[0] not in TIER3_BACKENDS]
    if not rows:
        return
    variants = [v for v in VARIANT_LABEL if any(params_dict(k[2]).get("variant") == v for k, _ in rows)]
    backends = backends_in({k: v for k, v in rows})

    fig, axes = plt.subplots(1, len(variants), figsize=(7.0, 1.9), sharey=True, squeeze=False)
    axes = axes[0]
    any_timeout: list = []
    for ax, variant in zip(axes, variants):
        for backend in backends:
            pts = []
            for (b, _, params), entry in rows:
                p = params_dict(params)
                if b == backend and p.get("variant") == variant and metric in entry:
                    pts.append((int(p["draws"]), entry[metric]))
            if not pts:
                continue
            pts.sort()
            label, color, marker, dashed = style(backend)
            timed_out = sorted(int(params_dict(params)["draws"]) for (b, _, params), entry in rows
                               if b == backend and params_dict(params).get("variant") == variant
                               and entry["status"] == "timeout")
            xs = [x for x, _ in pts]
            ys = [m["median"] / 1e6 for _, m in pts]
            lo = [(m["median"] - m["min"]) / 1e6 for _, m in pts]
            hi = [(m["max"] - m["median"]) / 1e6 for _, m in pts]
            ax.errorbar(xs, ys, yerr=[lo, hi], color=color, marker=marker, markersize=3.5,
                        linewidth=1.0, linestyle="--" if dashed else "-", capsize=0, elinewidth=0.6,
                        markeredgecolor="white", markeredgewidth=0.4, label=label, zorder=3)
            # Too slow to finish: a hollow arrow pinned to the top edge, joined to the last measured point,
            # so the line reads as "off the chart" rather than "not run"
            top = ax.get_xaxis_transform()  # x in data, y in axes fraction
            for x in timed_out:
                ax.plot([x], [0.97], transform=top, marker="^", markersize=4, markerfacecolor="white",
                        markeredgecolor=color, markeredgewidth=0.8, linestyle="none", clip_on=False, zorder=4)
            if timed_out and pts:
                ax.annotate("", xy=(timed_out[0], 0.97), xycoords=top, xytext=(xs[-1], ys[-1]),
                            textcoords="data", arrowprops=dict(arrowstyle="-", color=color, linewidth=0.8,
                                                               linestyle=":", shrinkA=0, shrinkB=2))
                any_timeout.append(entry_limit(rows, backend, variant))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(VARIANT_LABEL.get(variant, variant), color=INK)
        ax.set_xlabel("Draws per frame")
    axes[0].set_ylabel(f"{metric_label(metric)} per frame (ms)")

    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    if any_timeout:
        limit = max((t for t in any_timeout if t), default=None)
        handles.append(Line2D([], [], marker="^", markersize=4, markerfacecolor="white", markeredgecolor=INK_SECONDARY,
                              markeredgewidth=0.8, linestyle=":", color=INK_SECONDARY, linewidth=0.8))
        labels.append("timed out" + (f" (run > {limit:g} s)" if limit else ""))
    if len(labels) >= 2:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False,
                   bbox_to_anchor=(0.5, -0.2 - 0.06 * ((len(labels) - 1) // 5)))
    save(fig, out / "drawcalls_scaling", devices)


def entry_limit(rows: list, backend: str, variant: str):
    """The --timeout a timed-out drawcalls configuration ran under, if the results recorded it"""
    return max((e.get("timeout_s") or 0 for (b, _, params), e in rows
                if b == backend and params_dict(params).get("variant") == variant and e["status"] == "timeout"),
               default=0) or None


def metric_label(metric: str) -> str:
    return {"cpu_ns": "CPU", "gpu_ns": "GPU", "frame_ns": "Frame"}[metric]


# ---------------------------------------------------------------------------
# Fig. A: overhead heatmap
# ---------------------------------------------------------------------------

# The paper's Fig. A: one representative configuration per test (pilot-2a.md, decision 2) plus the large
# workloads, each judged on the time it exists to measure. API-overhead tests are CPU time per frame
# (transfer waits on its copy, so its CPU time is the whole round trip); GPU work is GPU time. Ablations
# that change nothing measurable (addradd) stay in the supplement's full grids.
#   (block, test, params, metric, label)
FIG_A_COLUMNS = [
    ("cpu", "drawcalls", {"variant": "native", "draws": "100000"}, "Draws, direct 100k"),
    ("cpu", "drawcalls", {"variant": "indirect", "draws": "100000"}, "Draws, indirect 100k"),
    ("cpu", "binding_changes", {"variant": "texture", "draws": "10000", "distinct": "16"}, "Texture switches 10k"),
    ("cpu", "binding_changes", {"variant": "both", "draws": "10000", "distinct": "16"}, "Pipeline+texture 10k"),
    ("cpu", "create_destroy", {"kind": "buffer", "count": "100"}, "Create buffers"),
    ("cpu", "create_destroy", {"kind": "texture", "count": "100"}, "Create textures"),
    # Cold is mostly no-api compiling Slang at runtime; warm shows the cost once its shader cache is filled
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
FIG_A_HIDDEN = {"addradd", "monoswitch", "heapcopy"}  # ablation suffixes left out of Fig. A


def column_label(test: str, params: tuple) -> str:
    p = params_dict(params)
    if test == "drawcalls":
        draws = int(p["draws"])
        n = f"{draws // 1_000_000}M" if draws >= 1_000_000 else f"{draws // 1000}k" if draws >= 1000 else str(draws)
        return f"drawcalls {p['variant']} {n}"
    return f"{test} " + " ".join(f"{k}={v}" for k, v in params)


def plot_overhead_heatmap(table: dict, out: Path, devices: list[str]):
    """Fig. A: the curated columns, each with its own metric"""
    columns = []
    for block, test, params, label in FIG_A_COLUMNS:
        key = tuple(sorted(params.items()))
        if any(k[1] == test and k[2] == key for k in table):
            columns.append((test, key, f"{block}_ns", label, block))
        else:
            print(f"note: Fig. A column '{label}' has no results; left out", file=sys.stderr)
    backends = [b for b in backends_in(table)
                if b not in TIER3_BACKENDS and not ((a := ablation_of(b)) and a[1] in FIG_A_HIDDEN)]
    draw_heatmap(table, backends, columns, out / "overhead_heatmap", devices, "Time vs. Vulkan 1.4 (bindless)", max_width=7.0)


def plot_full_heatmaps(table: dict, out: Path, devices: list[str]):
    """Supplement: every configuration of every test, once per metric"""
    configs = sorted({(k[1], k[2]) for k in table},
                     key=lambda c: (c[0], list(VARIANT_LABEL).index(params_dict(c[1]).get("variant", "native"))
                                    if params_dict(c[1]).get("variant") in VARIANT_LABEL else 99,
                                    int(params_dict(c[1]).get("draws", 0)),
                                    # remaining params: numbers numerically, so runs order identically
                                    tuple((k, (0, float(v), "") if v.replace(".", "", 1).isdigit() else (1, 0.0, v))
                                          for k, v in c[1])))
    for metric in ("cpu_ns", "gpu_ns"):
        # Tests that record no time in this metric (no GPU timestamps around a create or a transfer) would
        # only add columns of n/a
        columns = [(test, params, metric, column_label(test, params), None) for test, params in configs
                   if metric in table.get((BASELINE, test, params), {})]
        draw_heatmap(table, [b for b in backends_in(table) if b not in TIER3_BACKENDS], columns,
                     out / f"overhead_heatmap_full_{metric_label(metric).lower()}",
                     devices, f"{metric_label(metric)} time vs. Vulkan 1.4 (bindless)", max_width=14.0)


# ---------------------------------------------------------------------------
# Browser Sponza callout / mini-chart (roadmap.md: Tier 1 -> Tier 2 -> Tier 3)
# ---------------------------------------------------------------------------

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


def plot_browser_sponza(table: dict, out: Path, devices: list[str]):
    """Side-by-side GPU time and CPU submit time on Sponza across the portability & browser ecosystem ladder."""
    for samples in ("1", "4"):
        key = tuple(sorted({"height": "1080", "samples": samples}.items()))
        present = [b for b in SPONZA_LADDER if (b, "sponza", key) in table and "gpu_ns" in table[(b, "sponza", key)]]
        if len(present) >= 2 and any(b.endswith("-chrome") for b in present):
            break
    else:
        return

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.45 + 0.22 * len(present)), sharey=True)
    ys = list(range(len(present)))
    for ax, (metric, title) in zip(axes, (("gpu_ns", "GPU frame time (ms)"), ("cpu_ns", "CPU submit time (ms)"))):
        vals = [table[(b, "sponza", key)][metric]["median"] / 1e6 for b in present]
        lo = [(table[(b, "sponza", key)][metric]["median"] - table[(b, "sponza", key)][metric]["min"]) / 1e6 for b in present]
        hi = [(table[(b, "sponza", key)][metric]["max"] - table[(b, "sponza", key)][metric]["median"]) / 1e6 for b in present]
        colors = [style(b)[1] for b in present]
        ax.barh(ys, vals, height=0.62, color=colors, edgecolor="none", zorder=3)
        ax.errorbar(vals, ys, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
        hi_max = max(v + h for v, h in zip(vals, hi)) if vals else 1.0
        ax.set_xlim(0, hi_max * 1.22)
        for y, v in zip(ys, vals):
            ax.text(v + hi_max * 0.02, y, f"{v:.2f}" if v < 10 else f"{v:.1f}", va="center", ha="left", fontsize=5.5, color=INK)
        ax.set_title(title, color=INK)
        ax.set_xlabel("ms / frame")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [style(b)[0] for b in present])
    axes[0].invert_yaxis()
    save(fig, out / "browser_sponza", devices)


def format_time(ns: float) -> str:
    """A median as compact as a heatmap cell needs: two significant figures below 10, whole numbers above."""
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("\u00b5s", 1e3)):
        if ns >= scale:
            value = ns / scale
            return f"{value:.1f}{unit}" if value < 10 else f"{value:.0f}{unit}"
    return f"{ns:.0f}ns"


def draw_heatmap(table: dict, backends: list[str], columns: list, stem: Path, devices: list[str], bar_label: str,
                 max_width: float):
    """columns: (test, params, metric, label, block). Consecutive columns of one block get a header and
    a gap between blocks. Colors are time relative to the baseline; cell labels are the measured median."""
    if BASELINE not in backends:
        print(f"no {BASELINE} results; skipping {stem.name}", file=sys.stderr)
        return

    values, texts, timeouts = [], [], set()
    for y, backend in enumerate(backends):
        row, row_text = [], []
        for x, (test, params, metric, _, _) in enumerate(columns):
            entry = table.get((backend, test, params))
            base = table.get((BASELINE, test, params))
            if entry and entry["status"] == "timeout":
                # Slower than anything measurable, so the top of the scale rather than a hatched gap
                timeouts.add((x, y, entry.get("timeout_s")))
                row.append(math.log2(HEAT_MAX))
                row_text.append("T/O")
            elif entry and base and metric in entry and metric in base and base[metric]["median"] > 0:
                ratio = entry[metric]["median"] / base[metric]["median"]
                row.append(math.log2(ratio))
                row_text.append(format_time(entry[metric]["median"]))
            else:
                row.append(float("nan"))
                row_text.append("n/a")
        values.append(row)
        texts.append(row_text)

    width = min(max_width, 1.2 + 0.32 * len(columns))
    fig, ax = plt.subplots(figsize=(width, 0.35 + 0.2 * len(backends)))
    ax.grid(False)
    ax.set_facecolor(NEUTRAL)
    norm = Normalize(vmin=math.log2(HEAT_MIN), vmax=math.log2(HEAT_MAX))  # values outside are clipped
    image = ax.imshow(values, cmap=DIVERGING, norm=norm, aspect="auto", interpolation="nearest")
    # Cell labels only fit while cells are wide enough (~0.2in at 4.5pt); past that the colors carry the
    # figure and the exact times live in summary.csv.
    cell_width = (width - 1.2) / len(columns)
    # Unsupported / missing cells are hatched so they never read as "1x" (the colormap's gray midpoint)
    for y, row in enumerate(values):
        for x, v in enumerate(row):
            if math.isnan(v):
                ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="white", edgecolor=GRID,
                                           hatch="////", linewidth=0, zorder=1))
    # Timed-out cells are black, past the colormap's darkest red, and labelled at any cell width: without
    # that they'd read as a measured ">=20x"
    for x, y, _ in timeouts:
        ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="black", linewidth=0, zorder=1))
        ax.text(x, y, "T/O", ha="center", va="center", fontsize=3.5 if cell_width < 0.2 else 4.5,
                color="white", rotation=90 if cell_width < 0.12 else 0)
    for y, row in enumerate(texts if cell_width >= 0.2 else []):
        for x, text in enumerate(row):
            if text == "T/O":
                continue
            v = values[y][x]
            dark_cell = not math.isnan(v) and (v < -1.2 or v > 1.8)
            ax.text(x, y, text, ha="center", va="center", fontsize=4.5,
                    color="white" if dark_cell else (INK_SECONDARY if text == "n/a" else INK))
    ax.set_xticks(range(len(columns)), [c[3] for c in columns], rotation=45 if max_width <= 7 else 60, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(range(len(backends)), [style(b)[0] for b in backends])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # 1px surface gaps between cells
    ax.set_xticks([x - 0.5 for x in range(1, len(columns))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(backends))], minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    # Blocks: a wider white gap between them and a header over each
    starts = [x for x, c in enumerate(columns) if c[4] and (x == 0 or columns[x - 1][4] != c[4])]
    for i, x0 in enumerate(starts):
        x1 = starts[i + 1] if i + 1 < len(starts) else len(columns)
        if x0:
            ax.axvline(x0 - 0.5, color="white", linewidth=3, zorder=5)
        ax.text((x0 + x1 - 1) / 2, -0.62, FIG_A_BLOCKS.get(columns[x0][4], columns[x0][4]), ha="center",
                va="bottom", fontsize=6, color=INK)
        ax.plot([x0 - 0.4, x1 - 0.6], [-0.58, -0.58], color=INK_SECONDARY, linewidth=0.5, clip_on=False)
    ax.set_ylim(len(backends) - 0.5, -0.5)  # the header rules sit outside the axes; don't let them widen it
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.01, ticks=[math.log2(t) for t in HEAT_TICKS])
    bar.ax.set_yticklabels([f"{t:g}x" for t in HEAT_TICKS[:-1]] + [f"\u2265{HEAT_TICKS[-1]:g}x"])
    bar.outline.set_visible(False)
    bar.set_label(bar_label, fontsize=6)
    if timeouts:
        limit = max((t for _, _, t in timeouts if t), default=None)
        bar.ax.text(0.5, 1.03, "T/O: timed out" + (f"\n(run > {limit:g} s)" if limit else ""),
                    transform=bar.ax.transAxes, ha="center", va="bottom", fontsize=4.5, color=INK_SECONDARY)
    save(fig, stem, devices)


# ---------------------------------------------------------------------------

def save(fig, stem: Path, devices: list[str]):
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Subject": "; ".join(devices)})
    fig.savefig(stem.with_suffix(".png"))
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png")


def write_csv(table: dict, out: Path):
    path = out / "summary.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backend", "test", "params", "status", "repeats",
                    "cpu_ms_median", "cpu_ms_min", "cpu_ms_max",
                    "gpu_ms_median", "gpu_ms_min", "gpu_ms_max", "frame_ms_median", "detail"])
        for (backend, test, params), e in sorted(table.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99, kv[0][1:])):
            def ms(metric, field):
                return f"{e[metric][field] / 1e6:.6f}" if metric in e else ""
            w.writerow([backend, test, " ".join(f"{k}={v}" for k, v in params), e["status"], e["repeats"],
                        ms("cpu_ns", "median"), ms("cpu_ns", "min"), ms("cpu_ns", "max"),
                        ms("gpu_ns", "median"), ms("gpu_ns", "min"), ms("gpu_ns", "max"),
                        ms("frame_ns", "median"), e["detail"]])
    print(f"wrote {path}")


def write_startup_csv(table: dict, out: Path):
    """One row per backend and test: the median over every configuration of that test of each run's
    startup parts, since a test's setup barely depends on its sweep parameters."""
    rows = defaultdict(lambda: defaultdict(list))
    for (backend, test, _), e in table.items():
        for part, value in e.get("startup", {}).items():
            rows[(backend, test)][part].append(value)
    path = out / "startup.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backend", "test", "configs", *(p.removesuffix("_ns") + "_ms" for p in STARTUP_PARTS)])
        order = {b: i for i, b in enumerate(backends_in(table))}
        for (backend, test), parts in sorted(rows.items(), key=lambda kv: (order.get(kv[0][0], 99), kv[0][1])):
            w.writerow([backend, test, len(parts.get("to_first_frame_ns", [])),
                        *(f"{statistics.median(parts[p]) / 1e6:.3f}" if parts.get(p) else "" for p in STARTUP_PARTS)])
    print(f"wrote {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", type=Path, help="results JSON files from run_all.py")
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "figures")
    ap.add_argument("--metric", choices=["cpu", "gpu", "frame"], default="cpu", help="Fig. B's metric")
    args = ap.parse_args()

    setup_matplotlib()
    args.out.mkdir(parents=True, exist_ok=True)
    table, devices = load(args.results)
    if len(devices) > 1:
        print(f"warning: results from several GPUs mixed together: {devices}", file=sys.stderr)
    metric = f"{args.metric}_ns"
    plot_drawcalls_scaling(table, metric, args.out, devices)
    plot_overhead_heatmap(table, args.out, devices)
    plot_full_heatmaps(table, args.out, devices)
    plot_browser_sponza(table, args.out, devices)
    write_csv(table, args.out)
    write_startup_csv(table, args.out)
    import deployment
    rows = deployment.collect_backend_rows()
    deployment.attach_timing_metrics(rows, args.results)
    csv_path = deployment.write_deployment_outputs(rows, args.out)
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
