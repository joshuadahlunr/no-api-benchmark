#pragma once
/// Bistro (Amazon Lumberyard Bistro Exterior, assets/fetch.py bistro): the Sponza frame over 15x the draws, 5x the materials, and 11x the triangles with BC7 textures.
///
/// Every texture ships as BC7 with prebuilt mips and is uploaded as is without mip generation.
/// Base colors are BC7 sRGB (decoded by the sampler, flagged by kBaseColorLinear) and the specular map packs occlusion/roughness/metalness.
/// Backends without BC compression support throw nab::Unsupported.
///
/// Two variants render the same image:
/// - `cpu`: frustum-culls every draw on the CPU (cull_cpu) and records visible draws with per-draw material binding.
/// - `gpu`: a compute pass (shaders/common/bistro_common.slang) writes shadow, opaque, and alpha-masked indexed indirect argument arrays (instanceCount 0 when culled) drawn via multi-draw-indirect or per-draw indirect calls with bindless material lookup via firstInstance.
/// Both variants preserve draw order and are verified against tests/reference/bistro-<height>.png.

#include <nab/tests/drawcalls.h>
#include <nab/tests/sponza.h>

#include <vector>

namespace nab::bistro {

	inline constexpr const char* kName = "bistro";

	enum class Variant { cpu, gpu };

	// Reads variant (gpu default or cpu); remaining parameters follow sponza::parse.
	[[nodiscard]] Variant parse_variant(const Params& params);

	// 48-byte draw record matching CullDraw in bistro_common.slang.
	struct CullDraw {
		float bmin[3];
		uint32_t index_count;
		float bmax[3];
		uint32_t first_index;
		int32_t vertex_offset;
		uint32_t material;
		uint32_t main_slot; // its entry in the opaque or the masked arguments
		uint32_t masked; // 1 for an alpha-masked draw
	};
	static_assert(sizeof(CullDraw) == 48);

	// 16-byte culling dispatch header matching CullParams.
	struct CullParams {
		uint32_t draw_count;
		uint32_t padding[3];
	};

	using DrawArgs = drawcalls::DrawIndexedIndirect; // 20 bytes, VkDrawIndexedIndirectCommand layout
	inline constexpr uint32_t kCullGroupSize = 64;

	[[nodiscard]] std::vector<CullDraw> cull_draws(const scene::Scene& scene);

	/// CPU frustum culling matching bistroInside in bistro_common.slang.
	/// Appends visible draw indices in ascending order into shadow and main while reusing vector capacity.
	void cull_cpu(const sponza::FrameConstants& constants, const std::vector<scene::Draw>& draws, std::vector<uint32_t>& shadow, std::vector<uint32_t>& main);

} // namespace nab::bistro
