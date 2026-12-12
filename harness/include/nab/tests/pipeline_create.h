#pragma once
/// Pipeline creation: each frame creates one pipeline from the framework's native shader input and destroys it.
/// - `kind`: compute (one compute shader) or graphics (vertex + fragment, one RGBA8 target).
/// - `cache`: `cold` varies a per-frame salt (specialization/override constant or source constant) to defeat caches; `warm` repeats salt 0 to hit caches.
/// CPU time measures the entire create and destroy pair over each API's native shader format (SPIR-V, WGSL, or runtime Slang).
/// Verification builds and runs salt 0: compute writes `t * 2 + 1` for kComputeWords words; graphics fills kGraphicsEdge^2 with kGraphicsColor.

#include <nab/tests/common.h>

namespace nab::pipeline_create {

	inline constexpr const char* kName = "pipeline_create";
	inline constexpr uint32_t kComputeWords = 64;
	inline constexpr uint32_t kGraphicsEdge = 16;
	inline constexpr uint32_t kGraphicsColor = 0xff3366ccu; // packed RGBA8: r 0xcc, g 0x66, b 0x33

	struct Config {
		bool graphics = false;
		bool cold = true;
	};

	// Reads kind (compute default or graphics) and cache (cold default or warm).
	[[nodiscard]] Config parse(const Params& params);

	/// Salt used for frame `index`: non-zero per frame when cold, 0 when warm.
	/// Cold frames never use 0 so they never collide with the warm or verification pipeline.
	[[nodiscard]] inline uint32_t salt(const Config& config, uint64_t index) { return config.cold ? static_cast<uint32_t>(index + 1) : 0u; }

} // namespace nab::pipeline_create
