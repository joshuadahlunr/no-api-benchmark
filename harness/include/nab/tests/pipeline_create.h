#pragma once
// Pipeline creation: each frame creates one pipeline from the framework's shader input and destroys it.
//   kind   compute (one compute shader) or graphics (vertex + fragment, one RGBA8 target)
//   cache  cold  every frame's pipeline is different, so no cache at any level can help: the
//                shaders carry a salt that changes per frame. Vulkan and WebGPU take it as a
//                specialization / override constant; no-api, which has no such constants, as a
//                constant in its Slang source, which it compiles at runtime as it always does.
//          warm  the same pipeline every frame, so whatever caches the framework, the WebGPU
//                implementation and the driver keep in memory are hit.
// The CPU time is the whole create + destroy. Shader input is what each framework consumes: SPIR-V
// for Vulkan, WGSL for WebGPU, Slang for no-api (its design: shaders compile at runtime).
//
// Verification builds one more pipeline (salt 0) and runs it: the compute shader writes
// kComputeWords words, word t = t * 2 + 1; the graphics one fills a kGraphicsEdge^2 target with
// kGraphicsColor.

#include <nab/tests/common.h>

namespace nab::pipeline_create {

inline constexpr const char* kName = "pipeline_create";
inline constexpr uint32_t kComputeWords = 64;
inline constexpr uint32_t kGraphicsEdge = 16;
inline constexpr uint32_t kGraphicsColor = 0xff3366ccu;  // packed RGBA8: r 0xcc, g 0x66, b 0x33

struct Config {
	bool graphics = false;
	bool cold = true;
};

// kind compute|graphics (default compute), cache cold|warm (default cold)
Config parse(const Params& params);

// The salt frame `index` builds its pipeline with: unique per frame when cold, 0 when warm. Never 0
// when cold, so the first cold frame does not share the warm and verification pipeline.
inline uint32_t salt(const Config& c, uint64_t index) { return c.cold ? (uint32_t)(index + 1) : 0u; }

}  // namespace nab::pipeline_create
