#pragma once
// Draw-call throughput: N small, separately drawn meshes, each with its own per-draw data.
//
// The scene is a grid of pixel-aligned quads, one per draw, so every pixel of the render target
// is covered by exactly one draw (or by none and keeps the clear color). That makes verification
// exact: every pixel is compared, not a sample. Each draw has its own four vertices in a shared
// vertex buffer (reached through vertexOffset, so each draw is a distinct "mesh") and its own
// entry in an object buffer holding its placement and color.
//
// Variants describe how a draw finds its object data. A backend implements the ones its API has
// an idiomatic path for and throws nab::Unsupported for the rest.
//   push          per-draw constants (push constants / root constants) carry the object index
//   baseinstance  the object index travels as firstInstance, one draw call per object
//   indirect      all draws in one multi-draw-indirect call, firstInstance as above
//   native        whatever the framework considers its idiomatic per-draw path (e.g. a root pointer)

#include <nab/harness.h>

#include <cstdint>
#include <string>
#include <vector>

namespace nab::drawcalls {

inline constexpr const char* kName = "drawcalls";

struct Config {
	uint32_t draws = 0;
	std::string variant;
	uint32_t grid = 0;     // cells per row and column
	uint32_t cell_px = 0;  // cell edge in pixels
	uint32_t width = 0, height = 0;
};

// Reads draws (default 10000), variant (default push) and target (approximate render target edge,
// default 1024). The target is grid * cell_px, so it is only approximately the requested size.
Config parse(const Params& params);

// Per-object data, laid out identically under std430, scalar and C++ rules
struct Object {
	float rect[4];        // NDC offset.xy, NDC scale.xy (Y up; Slang inverts Y for Vulkan)
	uint32_t color[4];    // color[0] = packed RGBA8, rest padding
};
static_assert(sizeof(Object) == 32);

// Per-draw indirect command, the layout of VkDrawIndexedIndirectCommand / WebGPU / Metal's
struct DrawIndexedIndirect {
	uint32_t index_count;
	uint32_t instance_count;
	uint32_t first_index;
	int32_t vertex_offset;
	uint32_t first_instance;
};
static_assert(sizeof(DrawIndexedIndirect) == 20);

inline constexpr uint32_t kVerticesPerDraw = 4;
inline constexpr uint32_t kIndicesPerDraw = 6;
inline constexpr uint32_t kClearColor = 0x00000000;  // packed RGBA8

uint32_t color_of(uint32_t object);  // packed RGBA8 (R in the low byte), alpha 255

std::vector<Object> make_objects(const Config& config);
std::vector<float> make_vertices(const Config& config);  // float2 per vertex, unit quad per draw
std::vector<uint32_t> make_indices();                    // one quad, shared by every draw
std::vector<DrawIndexedIndirect> make_indirect(const Config& config);

}  // namespace nab::drawcalls
