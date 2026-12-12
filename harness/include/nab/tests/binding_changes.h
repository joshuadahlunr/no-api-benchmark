#pragma once
/// State changes between draws: switching pipelines, switching textures, or both.
///
/// The scene is the drawcalls grid (nab/tests/drawcalls.h): one pixel-aligned quad per draw, each with its own object.
/// Draw i uses pipeline i % distinct and/or texture i % distinct, writing `object_color ^ texture_color ^ pipeline_color` with alpha 255 so any wrong binding corrupts a pixel.
/// Variants: `pipeline` changes pipeline every draw, `texture` changes texture every draw, and `both` changes both.
/// Pipelines specialize one shader per index and textures are kTextureSize^2 solid colors sampled with nearest filtering via each API's idiomatic binding path.

#include <nab/tests/common.h>
#include <nab/tests/drawcalls.h>

namespace nab::binding_changes {

	inline constexpr const char* kName = "binding_changes";
	inline constexpr uint32_t kTextureSize = 4;

	struct Config {
		drawcalls::Config grid; // draws and target as for drawcalls; variant unused
		std::string variant; // pipeline | texture | both
		uint32_t distinct = 0; // how many pipelines / textures are cycled through
		bool switch_pipeline = false;
		bool switch_texture = false;
	};

	// Reads draws (default 10000), variant (default both), distinct (default 16), and target (default 1024).
	[[nodiscard]] Config parse(const Params& params);

	// 24-bit colors with zero alpha so XORing preserves alpha 255.
	[[nodiscard]] inline uint32_t texture_color(uint32_t texture) { return hash32(0x7e000000u + texture) & 0x00ffffffu; }
	[[nodiscard]] inline uint32_t pipeline_color(uint32_t pipeline) { return hash32(0x91000000u + pipeline) & 0x00ffffffu; }

	[[nodiscard]] inline uint32_t pipeline_of(const Config& config, uint32_t draw) { return config.switch_pipeline ? draw % config.distinct : 0; }

	[[nodiscard]] inline uint32_t texture_of(const Config& config, uint32_t draw) { return config.switch_texture ? draw % config.distinct : 0; }

	// Solid kTextureSize^2 RGBA8 texture of texture_color(texture) with alpha 255.
	[[nodiscard]] std::vector<uint32_t> make_texture(uint32_t texture);

} // namespace nab::binding_changes
