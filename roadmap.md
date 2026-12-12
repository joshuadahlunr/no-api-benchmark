# no-api-bench: benchmark suite for a 7-page SIGGRAPH paper

## Context
The paper presents **no-api** (the user's project): bringing Sebastian Aaltonen's pointer-based, bindless "No Graphics API" programming model to **WebGPU and the browser** without giving up native Vulkan performance.
The paper has a 7-page limit.
The plan is to run the full suite, put only the results that separate the frameworks and validate design claims in the main paper, and publish everything else as supplementary material and a public artifact.

## Decisions
- **Tier 1 — Native Core:**
  - `vulkan` (**raw Vulkan, 1.0× baseline**) *(done)*
  - `noapi-vulkan` (proves near-zero overhead on native modern Vulkan) *(done)*
  - `NoGraphicsAPI` (`sebbbi/NoGraphicsAPI` — the reference native implementation of the "No Graphics API" design) *(done; separate build group `nographicsapi`; one disclosed patch making mesh shaders, formatless storage reads and <64-bit timestamps optional for Intel Gen12; no MSAA, so it runs Sponza/Bistro at `samples=1` only)*
  - `lightweightvk` (native modern-RHI anchor) *(done)*
  - `webgpu-dawn` (native WebGPU baseline) *(done)*
  - `noapi-webgpu` (isolates `no-api`'s WebGPU emulation cost from browser/WASM overhead) *(done)*
  - `no-api` ablations (`rootbuf`, `samplerlookup`, `addradd`) — direct causal evidence for `no-api`'s WebGPU emulation design *(done)*
- **Tier 2 — Browser Core (apples-to-apples WebGPU in Chrome):**
  - `noapi-webgpu (Chrome, wasm64)` — exact same C++/Slang workload code compiled via Emscripten *(done)*
  - `raw WebGPU (Chrome, Emscripten)` — `backends/webgpu-dawn` compiled via Emscripten, separating `no-api` overhead from Chrome/WASM/Dawn-IPC overhead *(done)*
  - `TypeGPU (Chrome, JS/TS)` — modern JS/TS WebGPU abstraction peer *(done)*
  - `raw WebGPU (Chrome, JS)` — hand-written JS/TS WebGPU across all 15 tests over the shared Slang WGSL shaders, separating C++/wasm64 overhead from direct V8 `navigator.gpu` calls *(done)*
- **Tier 3 — Web Ecosystem Engine (`WebGPURenderer` + TSL):**
  - `Three.js (WebGPURenderer)` (and optionally `Babylon.js WebGPU`) across all 15 tests in Chrome: full `THREE.RenderPipeline` (`pass` + `GTAONode` + `DenoiseNode` + `BloomNode` + `NeutralToneMapping`) on Sponza and Bistro (CPU-culled; GPU-driven multi-material indirect reported `unsupported`), TSL compute shaders (`renderer.compute`) on all 7 compute tests (`dispatch_chain`, `reduce`, `scan`, `sort`, `sgemm`, `cornell`, `gpt2`), and Three.js `Mesh`/`BatchedMesh`/`setIndirect`/`QuadMesh`/`NodeMaterial` microbenchmarks. *(Three.js done)*
- **Related-work-only frameworks (Table 1 feature & portability matrix, not benchmarked):** `meta/igl`, `SDL3 GPU`, `NVRHI`, `wgpu`, `LuisaCompute` (cut from Tier 1 on 2026-11-27: a compute-first DSL framework with no web target or root-pointer model, whose own shader codegen would make GPU-time gaps compiler-vs-Slang rather than API-vs-API, at the cost of porting every shader to its DSL).
  Table 1 highlights the empty intersection: pointer/bindless RHI + browser WebGPU.
- **Large workloads:** PBR Sponza (CPU-driven raster), **GPU-driven Bistro (downsized)** (textures capped at ≤1024 px / compressed so it fits cleanly in Chrome and WebGPU memory limits while keeping the full draw/material/texture count to stress bindless heaps and compute culling → indirect draws), Cornell box (compute path tracer with a software BVH on every framework), GPT-2 inference.
- **Microbenchmarks (locked in [pilot-2a.md](pilot-2a.md)):** draw-call throughput (direct and multi-draw-indirect), binding/pipeline changes, chains of tiny dispatches with barriers, resource create/destroy, upload/readback, post-process pass chain.
  *(`async_compute` cut; `reduce` and `scan` moved to supplement.)*
- **Startup & web deployment:** pipeline/shader creation (cold and cached), time to first frame, native binary size, browser WASM + Slang-WASM bundle size (gzipped), LOC per backend.
- **Compute kernels:** radix sort, SGEMM (main paper); scan, reduction (supplement).
- **Hardware:** NVIDIA (Linux), Intel iGPU (Linux), Apple Silicon (macOS — native Metal via Dawn & Chrome, no MoltenVK required for WebGPU).

## no-api backends: Vulkan, native WebGPU, and Browser WebGPU
`no-api` is tested across its full portability ladder: **no-api/Vulkan**, **no-api/WebGPU (Dawn)**, and **no-api/WebGPU (Chrome, wasm64)**.
- Each tier has a matching raw baseline: `noapi-vulkan` vs `vulkan`, `noapi-webgpu (Dawn)` vs `webgpu-dawn`, `noapi-webgpu (Chrome)` vs `raw WebGPU (Chrome, Emscripten)` and `TypeGPU`.
- Heatmap normalization: everything relative to raw Vulkan 1.4 (bindless: one texture array bound once, buffer device addresses in push constants; `nab-vulkan-1.4`), with idiomatic Vulkan 1.3 (a descriptor set per texture or material, `nab-vulkan`) as a row, with raw WebGPU (Dawn and Chrome) as reference rows.
  The figure shows the full cost ladder: `Vulkan → noapi-vulkan → Dawn → noapi-dawn → Chrome raw WebGPU → noapi-chrome / TypeGPU`.
- WebGPU feature gaps shape the tests:
  - No hardware RT: the Cornell box runs as a compute path tracer on every backend.
  - No async compute (single queue): `async_compute` cut.
  - No bindless or push constants in core WebGPU: `no-api`'s workarounds (monobuffers, dynamic-offset root buffers, baked sampler overrides) are evaluated directly via the ablation rows.
  - Timestamp queries need `timestamp-query`: enabled in native builds; in Chrome, launch with `--enable-dawn-features=allow_unsafe_apis` (or WebGPU developer features) for unquantized GPU timestamps.
- Apple: `noapi-webgpu` runs natively on Metal through Dawn and Chrome, giving a clean cross-platform Apple Silicon data point without MoltenVK.

## Credibility (no-api is the author's own project)
Reviewers will look for bias, so:
- Implement every competitor the way its own samples/docs recommend, and cite the sample each implementation is based on.
- Ask competing libraries' maintainers (e.g., NoGraphicsAPI, LightweightVK, TypeGPU) to review their backends before submission.
- Normalize everything to raw Vulkan, and report results where `no-api` loses (including Slang-WASM bundle size, cold compile time, and WebGPU GPU regressions).
- Frame Tier 3 (Three.js / Babylon.js) honestly as high-level scene-graph engines on an end-to-end scene, never as an RHI microbenchmark comparison.
- Publish the harness, raw JSON, browser runner, and plotting scripts as an artifact (aim for a reproducibility badge).

## Paper layout (7 pages, references excluded; design takes 4–5)
Evaluation gets **~2 pages at most**, so every figure must earn its place:
- ~0.5–1 p: intro and related work.
  **Table 1, feature & portability matrix** (backends, browser/WASM support, bindless, BDA/pointers, HW RT, multi-queue, LOC) goes here as a single-column table, doubling as related work.
- ~4–5 p: `no-api` design.
  Each design decision states the claim it makes about performance, portability, or ergonomics (e.g., "dynamic-offset root-pointer chunks eliminate per-call bind-group overhead on WebGPU").
- ~2 p: evaluation
  - Methodology: one paragraph, ~0.25 p.
    Full details (including Chrome flags and clock locking) go in the supplement.
  - **Figure A, overhead heatmap**, single or double column: rows = Tier 1 + Tier 2 backends + key ablations, cols = locked microbenchmarks + Sponza, Bistro, Cornell, GPT-2, cell = time relative to raw Vulkan.
  - **Figure B, draw-call scaling curve** (`drawcalls_scaling`): CPU ms vs. draw count for native and browser backends, including the `rootbuf` ablation cliff.
  - **Browser Sponza callout / mini-chart:** `noapi-vulkan` vs `noapi-webgpu (Dawn)` vs `noapi-webgpu (Chrome)` vs `raw WebGPU (Chrome)` vs `TypeGPU` vs `Three.js (WebGPURenderer)` (GPU ms, CPU submit ms).
  - **Table 2, compact:** cold/warm pipeline creation, time to first frame, native binary size, browser WASM + Slang-WASM bundle size (gzipped), and LOC per backend.
  - Limitations and discussion: one paragraph (covering Slang-WASM cold start/size, WebGPU feature gaps, and direct-draw batching caveats).
- Per-workload breakdowns and full parameter sweeps go in the supplement.
- Main paper: NVIDIA + Intel (and Apple Silicon for native-vs-browser WebGPU portability).
- Tests that show no difference within noise get one sentence in the paper and full data in the supplement.

## Repo structure
```
third_party/            # git submodules, pinned commits (no-api, lightweightvk, cgltf, stb, etc.)
shaders/                # Slang sources → SPIR-V / WGSL
assets/                 # fetch/prep scripts for Sponza, downsized Bistro, GPT-2 124M weights (not committed)
harness/                # common: timing, CLI, JSON results, scene/model loaders, reference checks
  backend.h             # small interface each framework implements per test
backends/<framework>/   # native C++ backends (vulkan, noapi-vulkan, nographicsapi, webgpu-dawn, noapi-webgpu, lightweightvk)
web/                    # browser harness + Emscripten builds + TypeGPU / Three.js Sponza case study
tests/                  # test definitions (params, sweep ranges, correctness criteria)
scripts/run_all.py      # runs the matrix, locks clocks, writes results/<gpu>/<date>.json
scripts/plots.py        # heatmap, scaling curve, bars, tables → paper/figures/
paper/                  # LaTeX (acmart sigconf)
```

## Methodology
- Native and Emscripten shaders are written once in Slang and shared, so shader codegen isn't a variable.
  TypeGPU uses its idiomatic embedded TS/WGSL shader path, matching how users actually write them.
- GPU timestamps and CPU submit time recorded separately.
  Warm up N frames, then report median / p95 / p99 over M frames, across several process/page launches.
- Fixed resolution, vsync off (`--disable-gpu-vsync` in Chrome), clocks locked where possible, validation off.
  Pinned driver and browser versions recorded in the results.
- Correctness gates: FLIP/PSNR against a reference image for render tests; GPT-2 logits checked against the Hugging Face reference within tolerance.

## Implementation phases
1. ~~Harness, CMake superbuild with submodules, results JSON format, raw Vulkan backend for one microbenchmark (draw-call throughput) end to end, including plotting.~~ *(Done)*
2. ~~**Pilot (Tier 1 native):** raw Vulkan + raw WebGPU + no-api/Vulkan + no-api/WebGPU (plus ablation variants) + LightweightVK.~~
   - ~~**2a:** microbenchmarks, startup and compute kernels.~~ *(Done — see [pilot-2a.md](pilot-2a.md): RTX 3090 3-repeat pilot completed, Figure B locked to draw-call scaling, `async_compute` cut, `reduce`/`scan` moved to supplement.)*
   - ~~**2b:** large workloads (Sponza, Cornell, GPT-2) across the 5 pilot Tier 1 backends.~~ *(Done)*
   - ~~**2c:** **GPU-driven Bistro (downsized)** asset prep + implementation across Tier 1, plus the `sebbbi/NoGraphicsAPI` backend (microbenchmarks + Sponza, Bistro, Cornell, GPT-2).~~ *(Done; LuisaCompute cut to related work.)*
3. ~~**Browser tier (Tier 2 + Tier 3):**~~ *(Done)*
   - ~~Emscripten/wasm64 build of the harness + `noapi-webgpu` and `webgpu-dawn` (`raw WebGPU (Chrome, Emscripten)`), automated via headless/controlled Chrome emitting the same JSON schema.~~ *(Done)*
   - ~~`TypeGPU` backend (microbenchmarks + Sponza, Bistro, Cornell, GPT-2).~~ *(Done — `build-js/bin/nab-typegpu-chrome`, all 15 tests in `'use gpu'` TypeScript)*
   - ~~`raw WebGPU (Chrome, JS)` across all 15 tests.~~ *(Done — `build-js/bin/nab-webgpu-js-chrome`)*
   - ~~`Three.js (WebGPURenderer)` across all 15 tests (full `RenderPipeline` GTAO+Denoise+Bloom on Sponza & Bistro + TSL compute + microbenchmarks).~~ *(Done — `build-js/bin/nab-threejs-chrome`)*
   - ~~Measure browser WASM + Slang-WASM bundle sizes (raw and gzipped) and cold time-to-first-frame.~~ *(Done — `scripts/deployment.py` & `scripts/plots.py`)*
4. **Full runs & paper:** investigate the `noapi-webgpu` regressions noted in [pilot-2a.md](pilot-2a.md); run full native + browser matrix with locked clocks on NVIDIA, Intel, and Apple Silicon; generate figures; write paper.

## Verification
- Each backend × test passes its correctness gate before timing is recorded.
- Run-to-run variance below ~2% (re-run the matrix twice).
- `scripts/plots.py` regenerates every paper figure from committed JSON.
