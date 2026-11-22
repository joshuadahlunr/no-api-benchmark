#pragma once
// State changes between draws: switching pipelines, switching textures, or both.
//
// The scene is the drawcalls grid (nab/tests/drawcalls.h): one pixel-aligned quad per draw, each with
// its own object. Draw i uses pipeline i % distinct and/or texture i % distinct, depending on the
// variant, and writes
//   object color ^ texture_color(texture) ^ pipeline_color(pipeline), alpha 255
// so a draw that used the wrong pipeline or texture shows up as a wrong pixel.
//   pipeline  pipeline changes every draw, texture 0 throughout
//   texture   texture changes every draw, pipeline 0 throughout
//   both      both change every draw
// The pipelines are one shader specialized per index (a specialization / override constant, or for
// no-api, which has none, a constant in the source); the textures are kTextureSize^2 solid colors
// read with a nearest sampler. How a draw reaches its texture is each API's idiomatic path:
// descriptor set or bind group per texture, or a heap index in the root data.

#include <nab/tests/common.h>
#include <nab/tests/drawcalls.h>

namespace nab::binding_changes {

inline constexpr const char* kName = "binding_changes";
inline constexpr uint32_t kTextureSize = 4;

struct Config {
	drawcalls::Config grid;  // draws and target as for drawcalls; variant unused
	std::string variant;     // pipeline | texture | both
	uint32_t distinct = 0;   // how many pipelines / textures are cycled through
	bool switch_pipeline = false, switch_texture = false;
};

// draws (default 10000), variant (default both), distinct (default 16), target (default 1024)
Config parse(const Params& params);

// 24-bit colors, alpha 0, so XORing them into an object color keeps its alpha of 255
inline uint32_t texture_color(uint32_t texture) { return hash32(0x7e000000u + texture) & 0x00ffffffu; }
inline uint32_t pipeline_color(uint32_t pipeline) { return hash32(0x91000000u + pipeline) & 0x00ffffffu; }

inline uint32_t pipeline_of(const Config& c, uint32_t draw) { return c.switch_pipeline ? draw % c.distinct : 0; }
inline uint32_t texture_of(const Config& c, uint32_t draw) { return c.switch_texture ? draw % c.distinct : 0; }

// Solid kTextureSize^2 RGBA8 texture of texture_color(texture), alpha 255
std::vector<uint32_t> make_texture(uint32_t texture);

}  // namespace nab::binding_changes
