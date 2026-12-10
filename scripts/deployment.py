#!/usr/bin/env python3
"""Measure Table 2 deployment & ergonomics metrics: native binary sizes, browser WASM / Slang-WASM / JS
bundle sizes (raw and gzip -9), framework-vs-workload bundle attribution, backend LOC, and (when result
JSONs are supplied) cold/warm pipeline creation and cold time-to-first-frame.

    scripts/deployment.py                                  # print markdown table + write paper/figures/deployment.csv
    scripts/deployment.py results/intel-*/*.json           # include measured cold/warm pipeline & TTFF columns
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CODE_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp", ".slang", ".ts", ".js"}


def count_loc(paths: list[Path]) -> int:
    """Non-empty, non-comment source lines across `paths`."""
    total = 0
    for p in paths:
        if not p.exists():
            continue
        files = [p] if p.is_file() else [f for f in sorted(p.rglob("*")) if f.is_file() and f.suffix in CODE_SUFFIXES]
        for f in files:
            in_block = False
            for raw in f.read_text(errors="replace").splitlines():
                s = raw.strip()
                if not s:
                    continue
                if in_block:
                    if "*/" in s:
                        in_block = False
                        rest = s.split("*/", 1)[1].strip()
                        if rest and not rest.startswith("//"):
                            total += 1
                    continue
                if s.startswith("//"):
                    continue
                if s.startswith("/*"):
                    if "*/" not in s[2:]:
                        in_block = True
                    else:
                        rest = s.split("*/", 1)[1].strip()
                        if rest and not rest.startswith("//"):
                            total += 1
                    continue
                total += 1
    return total


def gzip_size(data: bytes) -> int:
    return len(gzip.compress(data, compresslevel=9, mtime=0))


def stripped_size(binary: Path) -> int | None:
    strip = shutil.which("strip")
    if not strip or not binary.exists():
        return None
    with tempfile.NamedTemporaryFile(prefix="nab-strip-", delete=True) as tmp:
        shutil.copy2(binary, tmp.name)
        proc = subprocess.run([strip, "-s", tmp.name], capture_output=True)
        if proc.returncode != 0:
            return None
        return Path(tmp.name).stat().st_size


def esbuild_framework_input_bytes(meta_path: Path, pkg_prefix: str) -> tuple[int, int]:
    """(framework bytesInOutput, app/shader bytesInOutput) from esbuild's metafile."""
    if not meta_path.exists():
        return 0, 0
    meta = json.loads(meta_path.read_text())
    fw, app = 0, 0
    for out_info in meta.get("outputs", {}).values():
        for inp_path, inp_info in out_info.get("inputs", {}).items():
            b = int(inp_info.get("bytesInOutput", 0))
            if f"node_modules/{pkg_prefix}" in inp_path or "node_modules/" in inp_path:
                fw += b
            else:
                app += b
    return fw, app


def find_native_slang_lib() -> Path | None:
    candidates = sorted((ROOT / "build" / "_deps").glob("slang_prebuilt-src/lib/libslang-compiler.so*"))
    for c in candidates:
        if c.is_file() and not c.is_symlink():
            return c
    for c in candidates:
        if c.exists():
            return c.resolve()
    return None


def collect_backend_rows() -> list[dict]:
    shared_noapi_loc = count_loc([ROOT / "backends" / "noapi"])
    shared_vk_loc = count_loc([ROOT / "backends" / "common" / "vk_device.h", ROOT / "backends" / "common" / "vk_device.cpp"])
    shared_wgpu_loc = count_loc([ROOT / "backends" / "common" / "wgpu_device.h", ROOT / "backends" / "common" / "wgpu_device.cpp"])
    shared_js_wgpu_loc = count_loc([ROOT / "web" / "src" / "harness" / "wgpu.ts"])
    shared_slang_loc = count_loc([ROOT / "shaders" / "common"])

    slang_so = find_native_slang_lib()
    slang_so_raw = slang_so.stat().st_size if slang_so else None
    slang_so_gz = gzip_size(slang_so.read_bytes()) if slang_so else None

    dawn_wasm = ROOT / "build-web" / "bin" / "nab-webgpu-dawn.wasm"
    dawn_wasm_raw = dawn_wasm.stat().st_size if dawn_wasm.exists() else 0
    dawn_wasm_gz = gzip_size(dawn_wasm.read_bytes()) if dawn_wasm.exists() else 0

    specs = [
        {
            "backend": "vulkan-1.4",
            "tier": "Tier 1 (Native)",
            "kind": "native",
            "binary": ROOT / "build" / "bin" / "nab-vulkan-1.4",
            "loc": count_loc([ROOT / "backends" / "vulkan"]),
            "shared_loc": shared_vk_loc,
            "shader_loc": str(shared_slang_loc),
        },
        {
            "backend": "vulkan",
            "tier": "Tier 1 (Native)",
            "kind": "native",
            "binary": ROOT / "build" / "bin" / "nab-vulkan",
            "loc": count_loc([ROOT / "backends" / "vulkan"]),
            "shared_loc": shared_vk_loc,
            "shader_loc": str(shared_slang_loc),
        },
        {
            "backend": "noapi-vulkan",
            "tier": "Tier 1 (Native)",
            "kind": "native",
            "binary": ROOT / "build" / "bin" / "nab-noapi-vulkan",
            "loc": count_loc([ROOT / "backends" / "noapi-vulkan"]) + shared_noapi_loc,
            "shared_loc": 0,
            "shader_loc": str(shared_slang_loc),
            "links_slang_so": True,
        },
        {
            "backend": "nographicsapi",
            "tier": "Tier 1 (Native)",
            "kind": "native",
            "binary": ROOT / "build-nga" / "bin" / "nab-nographicsapi",
            "loc": count_loc([ROOT / "backends" / "nographicsapi"]),
            "shared_loc": 0,
            "shader_loc": str(shared_slang_loc),
        },
        {
            "backend": "lightweightvk",
            "tier": "Tier 1 (Native)",
            "kind": "native",
            "binary": ROOT / "build-lvk" / "bin" / "nab-lightweightvk",
            "loc": count_loc([ROOT / "backends" / "lightweightvk"]),
            "shared_loc": 0,
            "shader_loc": str(shared_slang_loc),
        },
        {
            "backend": "webgpu-dawn",
            "tier": "Tier 1 (Native)",
            "kind": "native",
            "binary": ROOT / "build" / "bin" / "nab-webgpu-dawn",
            "loc": count_loc([ROOT / "backends" / "webgpu-dawn"]),
            "shared_loc": shared_wgpu_loc,
            "shader_loc": str(shared_slang_loc),
        },
        {
            "backend": "noapi-webgpu",
            "tier": "Tier 1 (Native)",
            "kind": "native",
            "binary": ROOT / "build" / "bin" / "nab-noapi-webgpu",
            "loc": count_loc([ROOT / "backends" / "noapi-webgpu"]) + shared_noapi_loc,
            "shared_loc": 0,
            "shader_loc": str(shared_slang_loc),
            "links_slang_so": True,
        },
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

    rows = []
    for s in specs:
        row: dict = {
            "backend": s["backend"],
            "tier": s["tier"],
            "artifact_kind": s["kind"],
            "backend_loc": s["loc"],
            "shared_glue_loc": s["shared_loc"],
            "shader_loc": s["shader_loc"],
            "raw_bytes": None,
            "stripped_or_framework_bytes": None,
            "gzip_bytes": None,
            "runtime_slang_so_raw_bytes": slang_so_raw if s.get("links_slang_so") else None,
            "runtime_slang_so_gzip_bytes": slang_so_gz if s.get("links_slang_so") else None,
            "js_raw_bytes": None,
            "js_gzip_bytes": None,
            "wasm_raw_bytes": None,
            "wasm_gzip_bytes": None,
            "slang_noapi_wasm_delta_raw_bytes": None,
            "slang_noapi_wasm_delta_gzip_bytes": None,
        }
        if s["kind"] == "native":
            b: Path = s["binary"]
            if b.exists():
                data = b.read_bytes()
                row["raw_bytes"] = len(data)
                row["stripped_or_framework_bytes"] = stripped_size(b)
                row["gzip_bytes"] = gzip_size(data)
        elif s["kind"] == "wasm":
            js_p: Path = s["js"]
            wasm_p: Path = s["wasm"]
            if js_p.exists() and wasm_p.exists():
                js_b = js_p.read_bytes()
                wasm_b = wasm_p.read_bytes()
                js_gz = gzip_size(js_b)
                wasm_gz = gzip_size(wasm_b)
                row["js_raw_bytes"] = len(js_b)
                row["js_gzip_bytes"] = js_gz
                row["wasm_raw_bytes"] = len(wasm_b)
                row["wasm_gzip_bytes"] = wasm_gz
                row["raw_bytes"] = len(js_b) + len(wasm_b)
                row["gzip_bytes"] = js_gz + wasm_gz
                if s.get("has_slang_wasm") and dawn_wasm_raw > 0:
                    # Both Emscripten builds link the identical harness, zstd, cgltf, stb and emdawnwebgpu;
                    # the delta is no-api + Slang-WASM compiler embedded in nab-noapi-webgpu.wasm.
                    row["slang_noapi_wasm_delta_raw_bytes"] = len(wasm_b) - dawn_wasm_raw
                    row["slang_noapi_wasm_delta_gzip_bytes"] = wasm_gz - dawn_wasm_gz
        elif s["kind"] == "js":
            js_p = s["js"]
            if js_p.exists():
                js_b = js_p.read_bytes()
                js_gz = gzip_size(js_b)
                fw_bytes, _ = esbuild_framework_input_bytes(s["meta"], s["pkg"])
                row["js_raw_bytes"] = len(js_b)
                row["js_gzip_bytes"] = js_gz
                row["raw_bytes"] = len(js_b)
                row["stripped_or_framework_bytes"] = fw_bytes
                row["gzip_bytes"] = js_gz
        rows.append(row)
    return rows


def attach_timing_metrics(rows: list[dict], result_paths: list[Path]):
    """Populates cold/warm pipeline creation and time-to-first-frame medians from result JSON files."""
    if not result_paths:
        return
    pipe_times: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    ttff_drawcalls: dict[str, list[float]] = defaultdict(list)
    cold_browser_drawcalls: dict[str, list[float]] = defaultdict(list)
    module_load_all: dict[str, list[float]] = defaultdict(list)
    cold_browser_sponza: dict[str, list[float]] = defaultdict(list)

    for path in result_paths:
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        for run in data.get("runs", []):
            if run.get("status") != "ok":
                continue
            b = run["backend"]
            t = run["test"]
            p = run.get("params", {})
            startup = run.get("startup", {})
            if m_ns := startup.get("module_load_ns"):
                module_load_all[b].append(m_ns / 1e6)
            if t == "pipeline_create":
                med = run.get("metrics", {}).get("cpu_ns", {}).get("median")
                if med:
                    pipe_times[(b, p.get("kind", ""), p.get("cache", ""))].append(med / 1e6)
            elif t == "drawcalls":
                if ttff := startup.get("to_first_frame_ns"):
                    ttff_drawcalls[b].append(ttff / 1e6)
                if bcold := startup.get("browser_cold_ns"):
                    cold_browser_drawcalls[b].append(bcold / 1e6)
            elif t == "sponza":
                if bcold := startup.get("browser_cold_ns"):
                    cold_browser_sponza[b].append(bcold / 1e6)

    def med(vals: list[float]) -> float | None:
        return round(statistics.median(vals), 3) if vals else None

    for row in rows:
        b = row["backend"]
        row["pipeline_cold_gfx_ms"] = med(pipe_times[(b, "graphics", "cold")])
        row["pipeline_warm_gfx_ms"] = med(pipe_times[(b, "graphics", "warm")])
        row["pipeline_cold_cs_ms"] = med(pipe_times[(b, "compute", "cold")])
        row["pipeline_warm_cs_ms"] = med(pipe_times[(b, "compute", "warm")])
        row["ttff_drawcalls_ms"] = med(ttff_drawcalls[b])
        row["browser_module_load_ms"] = med(module_load_all[b])
        row["browser_cold_ttff_drawcalls_ms"] = med(cold_browser_drawcalls[b])
        row["browser_cold_ttff_sponza_ms"] = med(cold_browser_sponza[b])


def fmt_size(b: int | None) -> str:
    if b is None:
        return "—"
    if b >= 1024 * 1024:
        return f"{b / (1024 * 1024):.2f} MiB"
    if b >= 1024:
        return f"{b / 1024:.1f} KiB"
    return f"{b} B"


def fmt_ms(v: float | None) -> str:
    return f"{v:.2f} ms" if v is not None else "—"


def write_deployment_outputs(rows: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "deployment.csv"
    if not rows:
        return csv_path
    fields = list(rows[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return csv_path


def print_markdown_summary(rows: list[dict]):
    has_timings = any(r.get("ttff_drawcalls_ms") is not None or r.get("browser_cold_ttff_sponza_ms") is not None for r in rows)
    headers = ["Backend", "Tier", "Host LOC (+glue)", "Shader LOC", "Raw Size", "Gzip (-9)", "Compiler / Framework Share"]
    if has_timings:
        headers += ["Pipe Cold/Warm Gfx", "TTFF (drawcalls)", "Browser Cold TTFF"]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---", "---", "---:", "---:", "---:", "---:", "---:"] + (["---:", "---:", "---:"] if has_timings else [])) + "|")
    for r in rows:
        loc_str = f"{r['backend_loc']}" + (f" (+{r['shared_glue_loc']})" if r["shared_glue_loc"] else "")
        delta_str = "—"
        if r["slang_noapi_wasm_delta_raw_bytes"] is not None:
            delta_str = f"Slang+noapi WASM Δ: {fmt_size(r['slang_noapi_wasm_delta_raw_bytes'])} / {fmt_size(r['slang_noapi_wasm_delta_gzip_bytes'])} gz"
        elif r["runtime_slang_so_raw_bytes"] is not None:
            delta_str = f"+libslang.so: {fmt_size(r['runtime_slang_so_raw_bytes'])} / {fmt_size(r['runtime_slang_so_gzip_bytes'])} gz"
        elif r["artifact_kind"] == "js" and r["stripped_or_framework_bytes"] is not None:
            delta_str = f"npm deps: {fmt_size(r['stripped_or_framework_bytes'])}"
        cols = [
            f"`{r['backend']}`",
            r["tier"],
            loc_str,
            str(r["shader_loc"]),
            fmt_size(r["raw_bytes"]),
            fmt_size(r["gzip_bytes"]),
            delta_str,
        ]
        if has_timings:
            cold_g = r.get("pipeline_cold_gfx_ms")
            warm_g = r.get("pipeline_warm_gfx_ms")
            pipe_str = f"{cold_g:.2f} / {warm_g:.3f} ms" if (cold_g is not None and warm_g is not None) else "—"
            bcold = r.get("browser_cold_ttff_drawcalls_ms")
            bcold_str = fmt_ms(bcold) if bcold is not None else (
                f"{r['browser_cold_ttff_sponza_ms']:.0f} ms (Sponza)" if r.get("browser_cold_ttff_sponza_ms") is not None else "—"
            )
            cols += [pipe_str, fmt_ms(r.get("ttff_drawcalls_ms")), bcold_str]
        print("| " + " | ".join(cols) + " |")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="*", type=Path, help="optional run_all.py results JSON files")
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "figures", help="directory for deployment.csv")
    ap.add_argument("--quiet", action="store_true", help="only write CSV without printing the markdown summary")
    args = ap.parse_args()

    rows = collect_backend_rows()
    attach_timing_metrics(rows, args.results)
    csv_path = write_deployment_outputs(rows, args.out)
    if not args.quiet:
        print_markdown_summary(rows)
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
