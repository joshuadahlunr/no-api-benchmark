# Browser Tier (`build-web` and `build-js`)

Every browser backend ships a `bin/nab-<backend>-chrome` launcher that forwards the exact native CLI (`--test`, `--param`, `--warmup`, `--frames`, `--out`, `--reference`, `--dump-image`, `--device`), exit codes (`0` ok, `1` error, `2` verify_failed, `3` unsupported), and JSON schema through [`web/run.py`](run.py) and pinned Chrome for Testing ([`web/chrome-version.txt`](chrome-version.txt), fetched into `~/.cache/nab/chrome/` by [`web/fetch_chrome.py`](fetch_chrome.py)).

## 1. Host helper (`build/harness/nab-prep`)

Build the native `core` tree first so `build/shaders/` (offline Slang → WGSL) and `build/harness/nab-prep` (scene/compute-plan binary serializer and `nab::verify` host check) exist:

```sh
cmake -B build -DNAB_ENABLE_WEBGPU=ON
cmake --build build -j
```

## 2. Emscripten / wasm64 C++ backends (`build-web`)

Compiles `backends/webgpu-dawn` (`nab-webgpu-dawn-chrome`) and `backends/noapi-webgpu` (`nab-noapi-webgpu-chrome`, linking Slang-WASM) with `-m64 -fwasm-exceptions`:

```sh
emcmake cmake -B build-web -DCMAKE_BUILD_TYPE=Release
cmake --build build-web -j
```

## 3. JS / TypeScript backends (`build-js`)

Bundles three pure ESM browser backends with `esbuild` and `unplugin-typegpu` (no C++/WASM or verifier code in the bundle):

- **`nab-typegpu-chrome`** (Tier 2): idiomatic TypeGPU `0.12.12` across all 15 tests (`'use gpu'` TypeScript shaders, `d.struct` / `tgpu.vertexLayout` / `tgpu.bindGroupLayout` / `tgpu.slot` / `TgpuCommandEncoder`).
- **`nab-webgpu-js-chrome`** (Tier 2): direct JavaScript `navigator.gpu` calls across all 15 tests over the shared Slang-compiled WGSL shaders, isolating Emscripten/wasm64 binding overhead from V8 → WebGPU overhead.
- **`nab-threejs-chrome`** (Tier 3): `Three.js` `r187` `WebGPURenderer` + TSL across all 15 tests — full `THREE.RenderPipeline` (`pass` + `GTAONode` + `DenoiseNode` + `BloomNode` + `NeutralToneMapping`) on Sponza & Bistro (`variant=cpu`; `variant=gpu` reported `unsupported`), TSL compute shaders on all 7 compute tests (including `cornell` and `gpt2`), and Three.js `Mesh` / `BatchedMesh` / `setIndirect` / `QuadMesh` microbenchmarks.

```sh
cd web
npm install
npm run build   # emits build-js/bin/nab-{typegpu,webgpu-js,threejs}-chrome and build-js/meta-*.json
```

## 4. Running & deployment metrics

`scripts/run_all.py` discovers both `build-web` and `build-js` alongside native build directories:

```sh
scripts/run_all.py --build build build-web build-js --quick
scripts/deployment.py results/<gpu>/*.json   # Table 2: binary/WASM/JS raw + gzip -9 sizes, Slang-WASM delta, LOC, cold TTFF
scripts/plots.py results/<gpu>/*.json        # Fig. A, Fig. B, browser_sponza, summary.csv, startup.csv, deployment.csv
```
