# no-api-bench: benchmark suite for a 7-page SIGGRAPH paper

## Context
The repo is empty. The paper presents **no-api** (the user's project) and compares it with sebbbi/NoGraphicsAPI, corporateshark/lightweightvk and meta/igl, plus raw Vulkan, SDL3 GPU, wgpu/Dawn and NVRHI. The paper has a 7-page limit. The plan is to run the full suite, put only the results that separate the frameworks in the main paper, and publish everything else as supplementary material and a public artifact.

## Decisions
- Frameworks: no-api, NoGraphicsAPI, lightweightvk, IGL, **raw Vulkan (baseline)**, SDL3 GPU, wgpu/Dawn, NVRHI.
- Large workloads: PBR Sponza (raster), Cornell box, GPT-2 inference, GPU-driven Bistro.
- Cornell box: **compute path tracer with a software BVH on every framework**, plus a hardware RT variant where the framework supports it.
- Microbenchmarks: draw-call throughput (direct and multi-draw-indirect), binding/pipeline changes, chains of tiny dispatches with barriers, resource create/destroy, upload/readback, post-process pass chain, async compute.
- Startup: pipeline/shader creation (cold and cached), time to first frame.
- Compute kernels: scan, radix sort, reduction, SGEMM.
- Hardware: NVIDIA, Intel (Linux/Vulkan), Apple (Metal).

## no-api backends: Vulkan and WebGPU
no-api is tested on both of its backends, so it appears as two rows: **no-api/Vulkan** and **no-api/WebGPU**.
- Each backend gets a matching baseline: no-api/Vulkan against raw Vulkan, no-api/WebGPU against raw WebGPU. The wgpu/Dawn entry above becomes this raw-WebGPU baseline.
- Use whichever WebGPU implementation no-api's backend links against. If it supports both Dawn and wgpu-native, test both, because their CPU overheads differ.
- Heatmap normalization: everything relative to raw Vulkan, with raw WebGPU as a reference row. The figure then shows both no-api's overhead per backend and the cost of WebGPU itself.
- WebGPU feature gaps shape the tests:
  - No hardware RT: the Cornell box runs as the compute path tracer only.
  - No async compute (single queue): mark that cell N/A.
  - No bindless or push constants in core WebGPU: note how no-api works around this; this is likely material for the design section.
  - Timestamp queries need the `timestamp-query` feature: enable it in native builds.
- Apple: no-api/WebGPU runs natively on Metal through Dawn or wgpu. That gives a proper Apple data point without MoltenVK, alongside IGL and SDL3 GPU on Metal.
- Optional: a browser run (Chrome) of the no-api/WebGPU microbenchmarks as a supplement-only data point.

## Credibility (no-api is the author's own project)
Reviewers will look for bias, so:
- Implement every competitor the way its own samples do it (its recommended path), and cite the sample each implementation is based on.
- Ask the competing libraries' maintainers to review their backends before submission.
- Normalize everything to raw Vulkan, and report results where no-api loses.
- Publish the harness, raw JSON and scripts as an artifact (aim for a reproducibility badge).

## Paper layout (7 pages, references excluded; design takes 4–5)
Evaluation gets **~2 pages at most**, so every figure must earn its place:
- ~0.5–1 p: intro and related work. **Table 1, feature matrix** (backends, bindless, BDA, HW RT, multi-queue, LOC) goes here as a single-column table, doubling as related work.
- ~4–5 p: no-api design. Each design decision states the claim it makes about performance or ergonomics (e.g. "pointer-based binding eliminates descriptor management cost").
- ~2 p: evaluation
  - Methodology: one paragraph, ~0.25 p. Full details go in the supplement.
  - **Fig. A, overhead heatmap**, single or double column: rows = frameworks, cols = every test (microbenchmarks and large workloads together), cell = time relative to raw Vulkan. This is the only figure that carries the whole suite.
  - **Fig. B**: one figure tied to no-api's most important design claim. Default is the draw-call scaling curve (CPU ms vs draw count); pick the final one after the pilot.
  - **Table 2, compact**: startup/pipeline creation, binary size, LOC per sample (ergonomics evidence for the design section).
  - Limitations and discussion: one paragraph.
- No separate large-workload figure. Sponza, Cornell, Bistro and GPT-2 appear as heatmap columns; the per-workload breakdowns go in the supplement.
- **Map each test to a design decision.** Tests that don't support or refute a claim in the design section move to the supplement. Better still, add **no-api ablations** (no-api with a specific design feature switched off or swapped for the conventional approach) as extra rows in the heatmap. In a design paper that's stronger evidence than a broad survey.
- Main paper: NVIDIA + Intel. Apple/Metal gets a short subsection if no-api runs on Metal natively (cross-platform story); otherwise it goes in the supplement. Frameworks without Metal (lightweightvk, NoGraphicsAPI, raw Vulkan) run through MoltenVK there, and are labeled as such or excluded.
- Tests that show no difference within noise get one sentence in the paper and full data in the supplement.

## Repo structure
```
third_party/            # git submodules, pinned commits (all 8 frameworks, cgltf, stb, safetensors)
shaders/                # Slang sources → SPIR-V (+ MSL for Metal) at build time
assets/                 # fetch script for Sponza, Bistro, GPT-2 124M weights (not committed)
harness/                # common: timing, CLI, JSON results, scene/model loaders, reference checks
  backend.h             # small interface each framework implements per test
backends/<framework>/   # one dir per framework, one file per test
tests/                  # test definitions (params, sweep ranges, correctness criteria)
scripts/run_all.py      # runs the matrix, locks clocks, writes results/<gpu>/<date>.json
scripts/plots.py        # heatmap, scaling curve, bars, tables → paper/figures/
paper/                  # LaTeX (acmart sigconf)
```

## Methodology
- Shaders written once in Slang and shared, so shader codegen isn't a variable.
- GPU timestamps and CPU submit time recorded separately. Warm up N frames, then report median / p95 / p99 over M frames, across several process launches.
- Fixed resolution, vsync off, clocks locked where possible, validation off. Pinned driver versions recorded in the results.
- Correctness gates: FLIP/PSNR against a reference image for render tests; GPT-2 logits checked against the Hugging Face reference within tolerance.

## Implementation phases
1. ~~Harness, CMake superbuild with submodules, results JSON format, raw Vulkan backend for one microbenchmark (draw-call throughput) end to end, including plotting.~~ *(Done)*
2. **Pilot**: raw Vulkan + raw WebGPU + no-api/Vulkan + no-api/WebGPU (plus ablation variants) + one competitor (lightweightvk). Find which tests separate the frameworks and support design claims, then fix the final test list and choose Fig. B. Done in two steps, so the expensive large workloads are only written for tests that make the cut:
   - ~~**2a**: microbenchmarks, startup and compute kernels only. These are cheap to implement on every backend and decide most of the test list and Fig. B.~~ *(Done — see [pilot-2a.md](pilot-2a.md): RTX 3090 3-repeat pilot completed, Fig. B locked to draw-call scaling, `async_compute` cut, `reduce`/`scan` moved to supplement.)*
   - **2b** *(next)*: large workloads (Sponza, Cornell, Bistro, GPT-2), for the same pilot backends, once 2a has settled the list.
3. Remaining backends (largest effort: large workloads × 8 frameworks).
4. Full runs on NVIDIA, Intel and Apple; figures; writing.

## Verification
- Each backend × test passes its correctness gate before timing is recorded.
- Run-to-run variance below ~2% (re-run the matrix twice).
- `scripts/plots.py` regenerates every paper figure from committed JSON.
