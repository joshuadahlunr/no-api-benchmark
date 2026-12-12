# Agent guidelines for no-api-bench

`no-api-bench` is the cross-API GPU benchmark suite evaluating `no-api` against raw Vulkan 1.4, raw WebGPU (Dawn + Chrome), LightweightVK, `sebbbi/NoGraphicsAPI`, WebGPU JS, TypeGPU, and Three.js WebGPURenderer across 15 microbenchmarks and workloads.
Read [STYLE.md](STYLE.md) before writing or reviewing code.

## Commands

| Check | Command |
| --- | --- |
| Build core native group | `cmake --build build -j` |
| Build no-api ablations group | `cmake --build build-ablations -j` |
| Build LightweightVK group | `cmake --build build-lvk -j` |
| Build NoGraphicsAPI group | `cmake --build build-nga -j` |
| Build JS/TS browser backends | `cd web && npm run build` |
| Build Emscripten browser group | `cmake --build build-web -j` |
| Format C++ sources (`clang-format`) | `clang-format -i $(find harness backends -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.cpp' -o -name '*.c' \))` |
| Style, naming, and invariants | `python3 scripts/lint.py --report` |
| Review hints | `python3 scripts/lint.py --review` |
| Static analysis (`clang-tidy`) | `python3 scripts/lint.py --clang-tidy build --clang-tidy build-lvk --clang-tidy build-nga` |
| Quick benchmark verification | `python3 scripts/run_all.py --quick --allow-noisy --build build` |

## Build groups and dependency pinning

- Frameworks that vendor conflicting copies of shared dependencies (`volk`, `VMA`, `glslang`) build in separate CMake directories controlled by `NAB_BUILD_GROUP` (`core`, `noapi-ablations`, `lightweightvk`, `nographicsapi`).
- `third_party/no-api` is the single source of truth for pinned shared dependency versions (`volk`, `VMA`, `vk-bootstrap`, `glslang`, `Slang`, `Dawn`); `CMakeLists.txt` disables `find_package` lookups for those dependencies so machine-local packages never leak into measurements.
- Keep `NAB_ENABLE_LTO` uniform across every benchmarked target in a build directory so no framework receives an optimization the others do not.
- Enable strict per-target warnings with `nab_enable_warnings(...)` on all own targets (`nab-harness-core`, `nab-harness`, `nab-prep`, `nab-vkdevice`, `nab-wgpudevice`, and every `nab-*` backend), never directory-wide so vendored dependencies stay unaffected.
- Use `-DNAB_ENABLE_ASSERTS=ON` for Release verification runs so `NAB_ASSERT` invariants execute; keep it `OFF` for timing runs.

## Benchmark fairness and parity

- Every backend implements the exact same mathematical workload, shared Slang common modules (`shaders/common/*.slang`), and verification checks (`harness/src/verify.cpp` and `web/src/harness/driver.ts`).
- Report missing optional GPU/API features by throwing `nab::Unsupported` (or TypeScript `Unsupported`), never silently skipping work or altering the rendered output.
- Keep all backends formatted and structured under the same `STYLE.md` conventions so `scripts/deployment.py` LOC measurements stay fair across frameworks.
- Never edit generated files under `build*/` or vendored code under `third_party/` (except `third_party/no-api` when working on `no-api` itself, which has its own `STYLE.md` and `AGENTS.md`).

## Verification before finishing

- Run `python3 scripts/lint.py --report --review --clang-tidy build --clang-tidy build-lvk --clang-tidy build-nga` and confirm zero findings.
- Rebuild every affected build group (`build`, `build-ablations`, `build-lvk`, `build-nga`, `web/`, `build-web`) cleanly with zero warnings in own targets.
- Run `python3 scripts/run_all.py --quick --allow-noisy` over the affected backends and tests to confirm pixel and data verification passes with zero failures.
