#pragma once
/// Resource churn: each frame creates `count` resources and destroys them on the CPU only.
/// - `buffer`: GPU-private storage memory of `bytes` (no-api gpuMalloc, Vulkan VMA storage buffer, WebGPU storage buffer).
/// - `texture`: an `edge`^2 RGBA8 sampled texture and its sampling view or heap descriptor.
/// Timing measures CPU time per frame without submission; verification creates one extra resource, uploads a known pattern, and reads it back.

#include <nab/tests/common.h>

namespace nab::create_destroy {

	inline constexpr const char* kName = "create_destroy";

	struct Config {
		uint64_t bytes = 0; // buffer size
		uint32_t count = 0;
		uint32_t edge = 0; // texture edge in texels
		bool texture = false;
	};

	// Reads kind (buffer default or texture), count (default 100), bytes (default 65536), and edge (default 256).
	[[nodiscard]] Config parse(const Params& params);

	// Verification payload: bytes / 4 words for buffers, or edge^2 RGBA8 texels for textures.
	[[nodiscard]] std::vector<uint32_t> pattern(const Config& config);

} // namespace nab::create_destroy
