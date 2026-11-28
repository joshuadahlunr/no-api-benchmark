#pragma once
// Scenes for the large raster workloads (Sponza, Bistro): a glTF file loaded once into flat arrays,
// so every backend uploads the same bytes and none of the loading is part of what is compared.
//
// Node transforms are baked into the vertices, every primitive becomes one draw into a single
// vertex and index buffer, and every material ends up with all three of its textures: a missing one
// points at a 1x1 default (white for base color and metallic-roughness, a flat normal for normals).
// JPEG and PNG textures are decoded to RGBA8 at full size only; each backend makes the mip chain the
// way its API usually does (kMipCount levels down to 1x1). KTX2 textures (Bistro's BC7) instead keep
// the format and every mip level the file holds, uploaded as they are with no mips generated.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace nab::scene {

// 48 bytes, as the shaders read it (shaders/common/scene_common.slang)
struct Vertex {
	float position[3];
	float normal[3];
	float tangent[4];  // xyz, w the bitangent sign
	float uv[2];
};
static_assert(sizeof(Vertex) == 48);

// kBaseColorLinear / kEmissiveLinear: the base color / emissive texture is in an sRGB format the
// sampler already decodes, so the shading must not decode it again. kOcclusionInRed: the metallic-roughness texture is a packed
// occlusion/roughness/metalness one, with ambient occlusion in red. kNormalGreenDown: the normal map
// follows DirectX's convention (+green down the image) rather than glTF's, as Bistro's do.
enum MaterialFlags : uint32_t {
	kAlphaMask = 1, kDoubleSided = 2, kBaseColorLinear = 4, kOcclusionInRed = 8, kNormalGreenDown = 16, kEmissiveLinear = 32
};

// 64 bytes, as the shaders read it
struct Material {
	float base_color[4];
	uint32_t base_color_texture = 0, normal_texture = 0, metal_rough_texture = 0;
	float metallic = 1, roughness = 1, alpha_cutoff = 0.5f;
	uint32_t flags = 0;
	uint32_t emissive_texture = 0;  // kDefaultWhite when the material has none
	float emissive[3] = {0, 0, 0};  // glTF's emissiveFactor times KHR_materials_emissive_strength (and the scene's own scale)
	uint32_t padding = 0;
};
static_assert(sizeof(Material) == 64);

struct Draw {
	uint32_t first_index = 0, index_count = 0;
	int32_t vertex_offset = 0;
	uint32_t material = 0;
	std::array<float, 3> bmin{}, bmax{};
};

struct Texture {
	uint32_t width = 0, height = 0;
	bool srgb = false;           // used as base color; for RGBA8 decoded in the shader, so it stays UNORM on the GPU
	std::vector<uint8_t> rgba;   // RGBA8 mip 0, tightly packed; empty for a KTX2 texture
	// A KTX2 texture's VkFormat (the file says whether it is sRGB) and its levels, levels[0] full size,
	// each in rows of blocks as nab::ktx2::Image holds them; 0 and empty for an RGBA8 one
	uint32_t vk_format = 0;
	std::vector<std::vector<uint8_t>> levels;
	bool compressed() const { return vk_format != 0; }
};

struct Scene {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	// Opaque draws first, then the alpha-masked ones. glTF's blended and transmissive materials are
	// drawn as opaque ones: there is no transparent pass.
	std::vector<Draw> draws;
	uint32_t opaque_draws = 0;
	std::vector<Material> materials;
	std::vector<Texture> textures;
	std::array<float, 3> bmin{}, bmax{};
	uint64_t triangles() const { return indices.size() / 3; }
};

inline constexpr uint32_t kDefaultWhite = 0, kDefaultNormal = 1;  // texture indices every scene starts with

uint32_t mip_count(uint32_t width, uint32_t height);

// Directory the assets/fetch.py downloads live in: $NAB_ASSETS, or assets/data in the source tree
std::string asset_dir();

// Throws std::runtime_error naming the fetch command when the file is missing
Scene load_gltf(const std::string& path);

}  // namespace nab::scene
