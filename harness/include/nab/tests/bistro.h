#pragma once
// Bistro (Amazon Lumberyard Bistro Exterior, ORCA; the downsized copy assets/fetch.py bistro gets
// from bistro-lite): the sponza frame (nab/tests/sponza.h) over a scene with 15x the draws, 5x the
// materials and 11x the triangles, and textures that arrive compressed.
//
// Every texture is BC7 with the mip chain it ships with, uploaded as is: no backend makes mips, so
// all of them sample the same blocks. Base colors are BC7 sRGB, decoded by the sampler (the
// material's kBaseColorLinear flag tells the shading not to decode again). The specular map is
// Bistro's packed occlusion/roughness/metalness, used as the metallic-roughness texture.
// A backend whose device has no BC compression can't run it.
//
// Two variants draw the same frame:
//   cpu  sponza's loop, culled on the CPU: each frame the CPU tests every draw's bounds against the
//        camera's and the sun's frustums (cull_cpu) and records the visible ones, binding each one's
//        material, one draw call each.
//   gpu  GPU driven. A compute pass (shaders/common/bistro_common.slang, one thread per draw) tests
//        each draw's bounds against the camera's and the sun's frustums and writes three arrays of
//        indexed indirect arguments: the shadow pass's (every draw) and the main pass's (opaque
//        draws, then alpha-masked ones), a culled draw's with an instance count of 0. Each pass
//        then draws its arrays with indirect draws, one multi-draw-indirect call per array where
//        the API has it (a call per draw on core WebGPU, which has none). firstInstance carries
//        the draw's index; the shaders look up its material and reach the textures without any
//        per-draw binding, whatever stands in for bindless in the API.
// Both cull with the same test, which only drops draws that would rasterize nothing, and keep the
// order, so both variants render the same image (and the one sponza renders without culling). Both are verified as sponza is, against tests/reference/bistro-<height>.png.

#include <nab/tests/drawcalls.h>
#include <nab/tests/sponza.h>

#include <vector>

namespace nab::bistro {

inline constexpr const char* kName = "bistro";

enum class Variant { cpu, gpu };

// variant: gpu (default) or cpu; the rest is sponza::parse's
Variant parse_variant(const Params& params);

// One draw as the culling shader reads it (CullDraw in bistro_common.slang), 48 bytes
struct CullDraw {
	float bmin[3];
	uint32_t index_count;
	float bmax[3];
	uint32_t first_index;
	int32_t vertex_offset;
	uint32_t material;
	uint32_t main_slot;  // its entry in the opaque or the masked arguments
	uint32_t masked;     // 1 for an alpha-masked draw
};
static_assert(sizeof(CullDraw) == 48);

// What the culling shader needs besides the frame constants (CullParams), 16 bytes
struct CullParams {
	uint32_t draw_count;
	uint32_t padding[3];
};

using DrawArgs = drawcalls::DrawIndexedIndirect;  // 20 bytes, VkDrawIndexedIndirectCommand's layout
inline constexpr uint32_t kCullGroupSize = 64;

std::vector<CullDraw> cull_draws(const scene::Scene& s);

// The cpu variant's culling, the same planes and test as bistroInside in bistro_common.slang: the
// indices of the draws inside the sun's frustum (shadow) and the camera's (main), ascending.
// Reuses the vectors' storage, so a frame allocates nothing.
void cull_cpu(const sponza::FrameConstants& f, const std::vector<scene::Draw>& draws, std::vector<uint32_t>& shadow, std::vector<uint32_t>& main);

}  // namespace nab::bistro
