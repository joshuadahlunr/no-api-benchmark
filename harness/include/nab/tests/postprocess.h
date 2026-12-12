#pragma once
/// Chain of full-screen passes measuring render pass setup, target transitions, and texture rebinding.
///
/// Two RGBA8 targets alternate: pass 0 writes pattern(x, y), and each subsequent pass samples the previous target with nearest filtering and increments r, g, and b by 1 mod 256.
/// Each pass draws one full-screen triangle.

#include <nab/tests/common.h>

namespace nab::postprocess {

	inline constexpr const char* kName = "postprocess";

	struct Config {
		uint32_t passes = 0;
		uint32_t width = 0;
		uint32_t height = 0;
	};

	// Reads passes (default 8) and target edge (default 1024).
	[[nodiscard]] Config parse(const Params& params);

	// Packed RGBA8 (R in low byte) matching nabPostPattern in postprocess_common.slang.
	[[nodiscard]] inline uint32_t pattern(uint32_t x, uint32_t y) {
		const uint32_t r = (x * 7u + y * 13u) & 0xffu;
		const uint32_t g = (x ^ y) & 0xffu;
		const uint32_t b = (x + y * 3u) & 0xffu;
		return r | (g << 8) | (b << 16) | 0xff000000u;
	}

	// Target index written by the last pass (pass p writes target p % 2).
	[[nodiscard]] inline uint32_t final_target(const Config& config) {
		NAB_ASSERT(config.passes > 0, "pass count must be positive");

		return (config.passes - 1) % 2;
	}

} // namespace nab::postprocess
