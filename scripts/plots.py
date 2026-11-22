#!/usr/bin/env python3
"""Turn results JSON into the paper's figures and a CSV table of everything plotted.

    scripts/plots.py results/intel-r-graphics-rpl-u/*.json          # -> paper/figures/
    scripts/plots.py results/**/*.json --out /tmp/figs --metric gpu

Figures (PDF for LaTeX, PNG for a quick look):
  drawcalls_scaling   CPU time per frame vs draw count, one panel per variant (Fig. B)
  overhead_heatmap    every backend x every configuration, relative to raw Vulkan (Fig. A)
  summary.csv         the table view: every aggregated number either figure is drawn from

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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASELINE = "vulkan"

# ---------------------------------------------------------------------------
# Identity: every backend keeps one color and one marker in every figure. Colors are the validated
# categorical palette in its fixed order; the reference baselines are drawn in ink and dashed so they
# read as references rather than competitors. Markers are the second channel, so nothing depends on
# telling two hues apart (several slots sit below 3:1 contrast, hence direct labels as well).
# ---------------------------------------------------------------------------
STYLE = {
    #  backend           label              color      marker  dashed
    "noapi-vulkan":   ("no-api (Vulkan)",  "#2a78d6", "o", False),
    "nogfxapi":       ("NoGraphicsAPI",    "#eb6834", "s", False),
    "lightweightvk":  ("LightweightVK",    "#1baf7a", "^", False),
    "igl":            ("IGL",              "#eda100", "D", False),
    "sdl3gpu":        ("SDL3 GPU",         "#e87ba4", "v", False),
    "nvrhi":          ("NVRHI",            "#008300", "P", False),
    "noapi-webgpu":   ("no-api (WebGPU)",  "#6250d6", "X", False),
    "webgpu-wgpu":    ("wgpu-native",      "#e34948", "h", False),
    "vulkan":         ("Vulkan (raw)",     "#0b0b0b", "o", True),
    "webgpu-dawn":    ("Dawn (raw)",       "#52514e", "s", True),
}
ORDER = list(STYLE)

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#f0efec"
# Diverging blue <-> red with a gray midpoint: blue is faster than raw Vulkan, red slower
DIVERGING = LinearSegmentedColormap.from_list(
    "nab_diverging", ["#1c5cab", "#6da7ec", NEUTRAL, "#ef9190", "#b3302f"])

VARIANT_LABEL = {
    "native": "Native per-draw path",
    "push": "Push constants",
    "baseinstance": "firstInstance",
    "indirect": "Multi-draw indirect",
}


def style(backend: str):
    return STYLE.get(backend, (backend, "#a5a49f", "o", False))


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

def config_key(run: dict) -> tuple:
    return (run["test"], tuple(sorted(run.get("params", {}).items())))


def load(paths: list[Path]) -> tuple[dict, list[str]]:
    """{(backend, test, params): {"status", "detail", metric: {"median","min","max","n"}}}, devices"""
    grouped: dict = defaultdict(list)
    devices = set()
    for path in paths:
        data = json.loads(path.read_text())
        if data.get("meta", {}).get("quick"):
            print(f"note: {path} is a --quick run (10 frames); numbers are only a smoke test", file=sys.stderr)
        for run in data["runs"]:
            grouped[(run["backend"], *config_key(run))].append(run)
            if name := run.get("device", {}).get("name"):
                devices.add(name)

    table = {}
    for key, runs in grouped.items():
        ok = [r for r in runs if r.get("status") == "ok"]
        entry = {"status": "ok" if ok else runs[0].get("status", "error"),
                 "detail": "" if ok else runs[0].get("detail", ""), "repeats": len(ok)}
        for metric in ("cpu_ns", "gpu_ns", "frame_ns"):
            medians = [r["metrics"][metric]["median"] for r in ok if r["metrics"][metric]["n"]]
            if medians:
                entry[metric] = {"median": statistics.median(medians), "min": min(medians), "max": max(medians)}
        table[key] = entry
    return table, sorted(devices)


def params_dict(params: tuple) -> dict:
    return dict(params)


def backends_in(table: dict) -> list[str]:
    present = {k[0] for k in table}
    return [b for b in ORDER if b in present] + sorted(present - set(ORDER))


# ---------------------------------------------------------------------------
# Fig. B: draw-call scaling
# ---------------------------------------------------------------------------

def plot_drawcalls_scaling(table: dict, metric: str, out: Path, devices: list[str]):
    rows = [(k, v) for k, v in table.items() if k[1] == "drawcalls"]
    if not rows:
        return
    variants = [v for v in VARIANT_LABEL if any(params_dict(k[2]).get("variant") == v for k, _ in rows)]
    backends = backends_in({k: v for k, v in rows})

    fig, axes = plt.subplots(1, len(variants), figsize=(7.0, 1.9), sharey=True, squeeze=False)
    axes = axes[0]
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
            xs = [x for x, _ in pts]
            ys = [m["median"] / 1e6 for _, m in pts]
            lo = [(m["median"] - m["min"]) / 1e6 for _, m in pts]
            hi = [(m["max"] - m["median"]) / 1e6 for _, m in pts]
            ax.errorbar(xs, ys, yerr=[lo, hi], color=color, marker=marker, markersize=3.5,
                        linewidth=1.0, linestyle="--" if dashed else "-", capsize=0, elinewidth=0.6,
                        markeredgecolor="white", markeredgewidth=0.4, label=label, zorder=3)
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
    if len(labels) >= 2:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False,
                   bbox_to_anchor=(0.5, -0.12 - 0.06 * ((len(labels) - 1) // 5)))
    save(fig, out / "drawcalls_scaling", devices)


def metric_label(metric: str) -> str:
    return {"cpu_ns": "CPU", "gpu_ns": "GPU", "frame_ns": "Frame"}[metric]


# ---------------------------------------------------------------------------
# Fig. A: overhead heatmap
# ---------------------------------------------------------------------------

def column_label(test: str, params: tuple) -> str:
    p = params_dict(params)
    if test == "drawcalls":
        draws = int(p["draws"])
        n = f"{draws // 1_000_000}M" if draws >= 1_000_000 else f"{draws // 1000}k" if draws >= 1000 else str(draws)
        return f"{p['variant']} {n}"
    return f"{test} " + " ".join(f"{v}" for _, v in params)


def plot_overhead_heatmap(table: dict, metric: str, out: Path, devices: list[str]):
    columns = sorted({(k[1], k[2]) for k in table},
                     key=lambda c: (c[0], list(VARIANT_LABEL).index(params_dict(c[1]).get("variant", "native"))
                                    if params_dict(c[1]).get("variant") in VARIANT_LABEL else 99,
                                    int(params_dict(c[1]).get("draws", 0))))
    backends = backends_in(table)
    if BASELINE not in backends:
        print(f"no {BASELINE} results; skipping the heatmap", file=sys.stderr)
        return

    values, texts = [], []
    for backend in backends:
        row, row_text = [], []
        for test, params in columns:
            entry = table.get((backend, test, params))
            base = table.get((BASELINE, test, params))
            if entry and base and metric in entry and metric in base and base[metric]["median"] > 0:
                ratio = entry[metric]["median"] / base[metric]["median"]
                row.append(math.log2(ratio))
                row_text.append(f"{ratio:.2f}")
            else:
                row.append(float("nan"))
                row_text.append("n/a")
        values.append(row)
        texts.append(row_text)

    width = min(7.0, 1.2 + 0.32 * len(columns))
    fig, ax = plt.subplots(figsize=(width, 0.35 + 0.2 * len(backends)))
    ax.grid(False)
    ax.set_facecolor(NEUTRAL)
    norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)  # 0.25x .. 4x of raw Vulkan
    image = ax.imshow(values, cmap=DIVERGING, norm=norm, aspect="auto", interpolation="nearest")
    for y, row in enumerate(texts):
        for x, text in enumerate(row):
            v = values[y][x]
            dark_cell = not math.isnan(v) and abs(v) > 1.2
            ax.text(x, y, text, ha="center", va="center", fontsize=4.5,
                    color="white" if dark_cell else (INK_SECONDARY if text == "n/a" else INK))
    ax.set_xticks(range(len(columns)), [column_label(*c) for c in columns], rotation=60, ha="right",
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
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.01, ticks=[-2, -1, 0, 1, 2])
    bar.ax.set_yticklabels(["0.25x", "0.5x", "1x", "2x", "4x"])
    bar.outline.set_visible(False)
    bar.set_label(f"{metric_label(metric)} time vs. raw Vulkan", fontsize=6)
    save(fig, out / "overhead_heatmap", devices)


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", type=Path, help="results JSON files from run_all.py")
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "figures")
    ap.add_argument("--metric", choices=["cpu", "gpu", "frame"], default="cpu")
    args = ap.parse_args()

    setup_matplotlib()
    args.out.mkdir(parents=True, exist_ok=True)
    table, devices = load(args.results)
    if len(devices) > 1:
        print(f"warning: results from several GPUs mixed together: {devices}", file=sys.stderr)
    metric = f"{args.metric}_ns"
    plot_drawcalls_scaling(table, metric, args.out, devices)
    plot_overhead_heatmap(table, metric, args.out, devices)
    write_csv(table, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
