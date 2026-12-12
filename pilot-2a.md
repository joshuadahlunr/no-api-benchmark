# Phase 2a Pilot Analysis & Locked Test List

Summary of the Phase 2a pilot on **NVIDIA GeForce RTX 3090** across all 5 pilot backends (`vulkan`, `lightweightvk`, `noapi-vulkan`, `webgpu-dawn`, `noapi-webgpu`) and 4 `no-api` ablation builds (`noapi-vulkan-addradd`, `noapi-webgpu-addradd`, `noapi-webgpu-rootbuf`, `noapi-webgpu-samplerlookup`).
Two full runs, 3 repeats each, non-quick:

- **Current: [20261122T185738Z.json](results/nvidia-geforce-rtx-3090/20261122T185738Z.json)**, with `no-api` at `64f3617` (Vulkan and WebGPU backend optimizations: direct-draw batching, pooling, state caching).
  The file records `no-api` as `342d35e` plus uncommitted changes, because the run started before the submodule bump was committed.
  Those four files (`{vulkan,webgpu}/noapi.{cpp,hpp}`) are byte-identical to `64f3617`.
- **Baseline: [20261121T105404Z.json](results/nvidia-geforce-rtx-3090/20261121T105404Z.json)**, with `no-api` at `342d35e` (unoptimized).
  [20261122T080947Z.json](results/nvidia-geforce-rtx-3090/20261122T080947Z.json) is an intermediate run taken partway through the optimization work.
  It is not used here.

## Run quality
- **Coverage:** 1,448 runs: 1,287 `ok` (all verified), 156 `unsupported` (expected feature gaps such as push constants and `firstInstance` on `no-api`), and 5 `timeout` (all `noapi-webgpu-rootbuf` at 10k/100k draws, past the 600 s per-run cap).
  This is the same breakdown as the baseline.
- **Repeat variance:** the median spread across 3 repeats is **1.25% CPU** and **0.82% GPU** (baseline 1.13% / 0.78%), within the ~2% target in [roadmap.md](roadmap.md).
- **Run-to-run stability:** the backends that didn't change (`vulkan`, `webgpu-dawn`, `lightweightvk`) moved by a median of 0.0% between the two runs, with individual configurations within about ±8%.
  Changes in `no-api` larger than that are real.
- **Machine state:** performance governor, turbo off, pinned to CPU 2, and the iGPU card0 clock locked at 1600 MHz.
  NVIDIA clocks were still unlocked (210 MHz idle before, 1800 MHz after).
  `run_all.py` flagged an unrelated `python` job using 100% of one core for the whole run, and no other CUDA jobs were running.
  **Phase 4:** lock NVIDIA clocks (`nvidia-smi -lgc`) on an idle machine.

## Pilot results vs. raw Vulkan (RTX 3090, current run)

Representative operating points (median of 3 repeats, ratio to `vulkan`; the baseline ratio is in brackets wherever it changed by more than 10%):

| Test (config) | Metric | `noapi-vulkan` | `lightweightvk` | `noapi-webgpu` | `webgpu-dawn` | Design claim / takeaway |
|---|---|---:|---:|---:|---:|---|
| `drawcalls` (`100k native`) | CPU / GPU | **0.24x / 1.05x** [2.58x / 11.11x] | 1.20x / 0.98x | **2.48x / 5.25x** [18.10x / 8.43x] | 9.04x / 6.55x | `no-api` now coalesces runs of direct draws into indirect draws (see note below) |
| `drawcalls` (`100k indirect`) | CPU / GPU | 1.27x / 1.00x | 1.34x / 1.00x | 3211x / 8.69x | 3224x / 8.77x | MDI parity on Vulkan; core WebGPU lacks MDI and has to loop |
| `binding_changes` (`10k texture`) | CPU / GPU | 1.58x / 5.93x | 0.81x / 0.58x | 13.95x / **3.99x** [1.19x] | 10.07x / 0.61x | Bindless heap vs. descriptor set rebinds; `noapi-webgpu` GPU regressed |
| `binding_changes` (`10k both`) | CPU / GPU | 1.20x / 1.47x | 1.15x / 1.01x | 3.59x / 2.41x | 2.99x / 1.12x | Combined pipeline + texture switching |
| `create_destroy` (`100 buffer`) | CPU | 1.13x | 2.06x | **0.40x** | 7.16x | `gpuMalloc` monobuffer suballocation beats raw Vulkan and Dawn (18x over Dawn) |
| `create_destroy` (`100 texture`) | CPU | 1.51x | 2.68x | **0.31x** [19.89x] | 6.79x | Pooled texture/view creation; now 22x faster than Dawn |
| `dispatch_chain` (`1000 dep`) | CPU / GPU | 1.06x / **1.25x** [1.68x] | 1.04x / 1.05x | 3.15x / 1.28x | 2.62x / 1.13x | Stage-only barriers vs. explicit Vulkan barriers |
| `dispatch_chain` (`1000 indep`) | CPU / GPU | 1.15x / 1.02x | 1.08x / 1.01x | 9.47x / 9.31x | 7.87x / 8.16x | Cost of WebGPU's implicit per-dispatch synchronization |
| `postprocess` (`16 passes`) | CPU / GPU | 1.69x / 0.98x | 1.22x / 1.02x | 4.32x / 1.24x | 2.62x / 1.17x | Multi-pass render-target transitions |
| `transfer` (`16 MB upload`) | CPU | 1.13x | 0.93x | 5.86x | 4.59x | Mapped ReBAR memory vs. WebGPU staging (`gpuSyncMemoryEXT`) |
| `transfer` (`16 MB readback`) | CPU | 0.97x | 0.97x | **1.62x** [3.59x] | 0.97x | Readback parity on Vulkan; WebGPU sync overhead halved |
| `pipeline_create` (`cold/warm gfx`) | CPU | 62.7x / 1.04x | 9.26x / 0.77x | 63.8x / 5.97x | 32.1x / 30.9x | Runtime Slang compile cost (cold) vs. cached lookup (warm) |
| `sgemm` (`1024`) | CPU / GPU | 1.07x / 1.08x | 1.16x / 1.08x | **2.76x** [4.78x] / 1.64x | 2.66x / 1.54x | GPU parity on Vulkan; ~1.5–1.6x WGSL overhead on WebGPU |
| `sort` (`1M`) | CPU / GPU | 1.01x / 1.12x | 1.23x / 0.99x | 2.50x / 1.63x | 2.46x / 1.56x | Multi-dispatch compute kernel |
| `reduce` (`16M`) / `scan` (`1M`) | GPU | 1.03x / 1.05x | 1.00x / 0.97x | 1.20x / 1.22x | 1.19x / 1.19x | Near-identical on Vulkan; modest WGSL/monobuffer overhead on WebGPU |

**Direct-draw batching.** `noapi-vulkan` turns consecutive direct draws into `vkCmdDrawIndexedIndirect` calls over a per-draw root-pointer array.
`noapi-webgpu` packs them into `firstInstance`-indexed draws whenever the vertex shader doesn't read `instance_index`.
Both stay within the `no-api` API: the application still issues one draw per object.
However, `drawcalls native` is then no longer a like-for-like comparison with raw Vulkan's 100k `vkCmdDraw` calls.
For the paper, compare it against both raw `native` (3.6 ms) and raw `indirect` (0.007 ms), and say that the speedup comes from the implementation choosing MDI.

## Change from the unoptimized baseline (`342d35e` → `64f3617`)
No-api's own times, current / baseline (raw backends unchanged, ±8%):
- **`drawcalls native`:** `noapi-vulkan` CPU and GPU are 7–11x lower at 1k–100k draws (100k: 9.42 → 0.86 ms CPU, 7.69 → 0.75 ms GPU).
  `noapi-webgpu` CPU is 6–7x lower (100k: 66.2 → 9.0 ms), and GPU at 100k dropped 5.84 → 3.72 ms.
- **`create_destroy` texture (WebGPU):** 2.60 → 0.040 ms (65x).
- **`transfer` (WebGPU):** small transfers 3–12x faster (64 KB upload 0.31 → 0.024 ms); 16 MB readback 6.30 → 2.95 ms; 16 MB upload 10.1 → 9.1 ms.
- **WebGPU per-submit CPU** (`sgemm`, `reduce`, `scan`, `dispatch_chain 1`): 30–38% lower.
- **`binding_changes` (Vulkan):** CPU 12–17% lower.
  **`dispatch_chain dependent` (Vulkan):** GPU 26–31% lower.
- **Regressions, all `noapi-webgpu` GPU time:** `binding_changes texture` 0.154 → 0.515 ms at 10k (3.35x) and 0.024 → 0.059 ms at 1k (2.5x).
  `pipeline`/`both` are up 12–22%.
  `drawcalls native` is up 2.6x at 1k (0.017 → 0.045 ms) and 1.2x at 10k.
  These are probably the cost of the batched path's extra indirection through the packed root-pointer buffer, or of breaking batches on every texture change.
  Investigate before Phase 4.

## Ablation findings (current run; ratio to the as-shipped parent)
- **`noapi-webgpu-rootbuf` (a uniform buffer and bind group per call instead of a dynamic-offset chunk):** **578x slower CPU** on `drawcalls` (`1k native`) and **91x** on `binding_changes` (`1k texture`).
  Every `10k`/`100k` draw and binding-change config **timed out (>600 s)**.
  It is also 63x slower on `sort` and 6.7x on `sgemm`.
  These ratios are larger than in the baseline (415x / 103x / 22x / 4.6x) because the parent got faster.
  This is the strongest ablation result; keep it in the main paper.
- **`noapi-webgpu-samplerlookup` (a group-0 lookup buffer instead of baked override constants):** **+5–7% CPU** on `binding_changes` at 1k/10k, with GPU +2–7% (baseline +9–36%).
  `drawcalls` is now unaffected.
  The effect is smaller but consistent; keep it in the main paper with a note that the larger baseline GPU gap shrank once draws were batched.
- **`noapi-{vulkan,webgpu}-addradd` (full 64-bit pointer addition with carry):** within ±2% CPU on every config shown.
  GPU is within ±2% apart from up to −7% on compute kernels, which is the wrong direction for a cost and within run-to-run noise.
  Move it to the supplement for microbenchmarks and re-evaluate on the memory-heavy Phase 2b workloads (Sponza, Cornell, Bistro, GPT-2).

## Ergonomics & startup snapshot (Table 2 preview)
- **Backend LOC (11 Phase 2a tests):** `vulkan` 1,927 | `webgpu-dawn` 1,476 | `noapi` shared 1,180 (+ 203 Vulkan / + 145 WebGPU glue) | `lightweightvk` 1,068.
- **Release binary size:** `nab-vulkan` 1.5 MB | `nab-noapi-vulkan` 1.8 MB | `nab-lightweightvk` 5.4 MB | `nab-webgpu-dawn` 14 MB | `nab-noapi-webgpu` 14 MB.
- **Median time to first frame (`startup.csv`, `drawcalls`):** `webgpu-dawn` 154 ms | `lightweightvk` 209 ms | `vulkan` 246 ms | `noapi-webgpu` 433 ms | `noapi-vulkan` 592 ms.
  The `no-api` times are driven by runtime Slang compilation.

## Locked decisions for Phase 2b and the paper
1. **Figure B = draw-call scaling curve** (`drawcalls_scaling`: CPU ms vs. draw count for native and indirect).
   It cleanly separates all 5 pilot backends and shows the per-call root buffer ablation going off the chart.
   Label `no-api` native as batched into MDI by the implementation.
2. **Main-paper Figure A (overhead heatmap) microbenchmark columns:** keep one representative config per test that separates the backends: `drawcalls` (native 100k, indirect 100k), `binding_changes` (texture 10k, both 10k), `create_destroy` (buffer 100, texture 100), `dispatch_chain` (dependent 1000, independent 1000), `postprocess` (16 passes), `transfer` (16 MB upload, 16 MB readback), and one compute kernel (`sort` 1M or `sgemm` 1024) as a compute-parity check.
   They sit alongside the Phase 2b large workloads.
3. **Table 2:** `pipeline_create` (cold and warm), time to first frame (`startup.csv`), binary size, and LOC per backend.
4. **Supplement only:** full parameter sweeps for all tests, plus `reduce` and `scan`.
   The main paper gets one sentence noting a GPU difference of ≤5% on Vulkan and ~1.2x on WebGPU.
5. **Cut `async_compute`:** core WebGPU is single-queue (N/A) and `no-api` makes no claim about multi-queue scheduling.
   Dropping it keeps the suite focused on design claims.
6. **Results to report honestly, or investigate before Phase 4:**
   - `noapi-vulkan`'s GPU overhead on texture-only `binding_changes` is still 5.9x, unchanged by the optimizations.
   - `noapi-webgpu`'s new GPU regression on `binding_changes texture` (1.19x → 3.99x of raw Vulkan) and on 1k–10k `drawcalls native`.
   - The direct-draw batching caveat above.
     The baseline's 7–11x `noapi-vulkan` direct-draw GPU overhead and `noapi-webgpu`'s 19.9x texture `create_destroy` cost are resolved in `64f3617`.
