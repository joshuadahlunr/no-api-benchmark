#pragma once
// Resource churn: each frame creates `count` resources and destroys them again, on the CPU only.
//   buffer   GPU-private memory of `bytes` a shader can read and write (no-api: gpuMalloc with
//            MEMORY_GPU; Vulkan: a VMA storage buffer; WebGPU: a storage buffer)
//   texture  an `edge`^2 RGBA8 sampled texture and what it takes to sample it: Vulkan's image view,
//            WebGPU's texture view, no-api's heap descriptor
// The time is CPU time per frame; nothing is submitted. Verification creates one more resource of
// the same kind, uploads a known pattern into it and reads it back.

#include <nab/tests/common.h>

namespace nab::create_destroy {

inline constexpr const char* kName = "create_destroy";

struct Config {
	bool texture = false;
	uint32_t count = 0;
	uint64_t bytes = 0;  // buffer size
	uint32_t edge = 0;   // texture edge in texels
};

// kind buffer|texture (default buffer), count (default 100), bytes (default 65536), edge (default 256)
Config parse(const Params& params);

// Contents of the verification resource: bytes / 4 words for a buffer, edge^2 RGBA8 texels for a texture
std::vector<uint32_t> pattern(const Config& c);

}  // namespace nab::create_destroy
