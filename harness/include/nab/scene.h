#pragma once
// Scenes for the large raster workloads (Sponza, Bistro): a glTF file loaded once into flat arrays,
// so every backend uploads the same bytes and none of the loading is part of what is compared.
//
// Node transforms are baked into the vertices, every primitive becomes one draw into a single
// vertex and index buffer, and every material ends up with all three of its textures: a missing one
// points at a 1x1 default (white for base color and metallic-roughness, a flat normal for normals).
// Textures are decoded to RGBA8 at full size only; each backend makes the mip chain the way its API
// usually does (kMipCount levels down to 1x1).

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

enum MaterialFlags : uint32_t { kAlphaMask = 1, kDoubleSided = 2 };

// 48 bytes, as the shaders read it
struct Material {
	float base_color[4];
	uint32_t base_color_texture = 0, normal_texture = 0, metal_rough_texture = 0;
	float metallic = 1, roughness = 1, alpha_cutoff = 0.5f;
	uint32_t flags = 0;
	// log2 of each texture's larger side, a byte each (base color, normal, metallic-roughness), which
	// the shaders need to pick a mip level from uv derivatives
	uint32_t texture_log2_size = 0;
};
static_assert(sizeof(Material) == 48);

struct Draw {
	uint32_t first_index = 0, index_count = 0;
	int32_t vertex_offset = 0;
	uint32_t material = 0;
	std::array<float, 3> bmin{}, bmax{};
};

struct Texture {
	uint32_t width = 0, height = 0;
	bool srgb = false;           // decoded in the shader, so every texture is RGBA8 UNORM on the GPU
	std::vector<uint8_t> rgba;   // mip 0, tightly packed
};

struct Scene {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	std::vector<Draw> draws;      // opaque draws first, then the alpha-masked ones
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
