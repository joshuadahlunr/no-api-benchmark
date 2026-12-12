#pragma once
/// Draw-call throughput: N small separately drawn meshes, each with its own per-draw data.
///
/// The scene is a grid of pixel-aligned quads so every pixel is covered by at most one draw for exact pixel verification.
/// Each draw owns four vertices in a shared vertex buffer (via vertexOffset) and one entry in the object buffer.
///
/// Variants select how each draw receives its object index (unsupported variants throw nab::Unsupported):
/// - `push`: per-draw push or root constants.
/// - `baseinstance`: firstInstance on one draw call per object.
/// - `indirect`: one multi-draw-indirect call using firstInstance.
/// - `native`: the framework's idiomatic per-draw path (such as a root pointer).

#include <nab/harness.h>

#include <cstdint>
#include <string>
#include <vector>

namespace nab::drawcalls {

	inline constexpr const char* kName = "drawcalls";

	struct Config {
		std::string variant;
		uint32_t draws = 0;
		uint32_t grid = 0; // cells per row and column
		uint32_t cell_px = 0; // cell edge in pixels
		uint32_t width = 0;
		uint32_t height = 0;
	};

	/// Reads draws (default 10000), variant (default push), and approximate target edge (default 1024).
	/// Actual target size is grid * cell_px.
	[[nodiscard]] Config parse(const Params& params);

	// Per-object data matching std430, scalar, and C++ layouts.
	struct Object {
		float rect[4]; // NDC offset.xy, NDC scale.xy (Y up; Slang inverts Y for Vulkan)
		uint32_t color[4]; // color[0] = packed RGBA8, rest padding
	};
	static_assert(sizeof(Object) == 32);

	// Per-draw indirect command matching VkDrawIndexedIndirectCommand and WebGPU layout.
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
	inline constexpr uint32_t kClearColor = 0x00000000; // packed RGBA8

	[[nodiscard]] uint32_t color_of(uint32_t object); // packed RGBA8 (R in low byte), alpha 255

	[[nodiscard]] std::vector<Object> make_objects(const Config& config);
	[[nodiscard]] std::vector<float> make_vertices(const Config& config); // float2 per vertex, unit quad per draw
	[[nodiscard]] std::vector<uint32_t> make_indices(); // one quad, shared by every draw
	[[nodiscard]] std::vector<DrawIndexedIndirect> make_indirect(const Config& config);

} // namespace nab::drawcalls
