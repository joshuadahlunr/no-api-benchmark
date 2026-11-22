#pragma once
// A chain of full-screen passes, each sampling the previous pass's output: what a post-processing
// stack costs in render pass setup, render target transitions and texture rebinding.
//
// Two RGBA8 targets are used in turn. Pass 0 writes pattern(x, y); every later pass samples the other
// target with a nearest sampler at the pixel's center and writes it back with r, g and b each
// incremented by one (mod 256). Each pass is one full-screen triangle.

#include <nab/tests/common.h>

namespace nab::postprocess {

inline constexpr const char* kName = "postprocess";

struct Config {
	uint32_t passes = 0;
	uint32_t width = 0, height = 0;
};

// passes (default 8), target (default 1024; the targets are target x target)
Config parse(const Params& params);

// Packed RGBA8, R in the low byte; nabPostPattern in shaders/common/postprocess_common.slang
inline uint32_t pattern(uint32_t x, uint32_t y) {
	uint32_t r = (x * 7u + y * 13u) & 0xffu, g = (x ^ y) & 0xffu, b = (x + y * 3u) & 0xffu;
	return r | (g << 8) | (b << 16) | 0xff000000u;
}

// The target the last pass wrote: pass p writes target p % 2
inline uint32_t final_target(const Config& c) { return (c.passes - 1) % 2; }

}  // namespace nab::postprocess
