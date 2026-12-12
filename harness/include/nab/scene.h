#pragma once
/// Scenes for the large raster workloads (Sponza, Bistro): a glTF file loaded once into flat arrays so every backend uploads the same bytes and loading is excluded from timing.
///
/// Node transforms are baked into the vertices, every primitive becomes one draw into a single vertex and index buffer, and every material receives all three of its textures with 1x1 defaults for missing maps.
/// JPEG and PNG textures are decoded to RGBA8 at mip 0 so each backend generates mips in its idiomatic way.
/// KTX2 textures (Bistro's BC7) keep their format and prebuilt mip levels for direct upload.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace nab::scene {

	// 48-byte vertex layout matching shaders/common/scene_common.slang.
	struct Vertex {
		float position[3];
		float normal[3];
		float tangent[4]; // xyz, w the bitangent sign
		float uv[2];
	};
	static_assert(sizeof(Vertex) == 48);

	/// kBaseColorLinear / kEmissiveLinear: texture is sRGB and hardware-decoded by the sampler.
	/// kOcclusionInRed: metallic-roughness texture packs ambient occlusion in red.
	/// kNormalGreenDown: normal map uses DirectX +green-down orientation (as in Bistro).
	enum MaterialFlags : uint32_t {
		kAlphaMask = 1 << 0,
		kDoubleSided = 1 << 1,
		kBaseColorLinear = 1 << 2,
		kOcclusionInRed = 1 << 3,
		kNormalGreenDown = 1 << 4,
		kEmissiveLinear = 1 << 5,
	};

	// 64-byte material layout matching shaders/common/scene_common.slang.
	struct Material {
		float base_color[4];
		uint32_t base_color_texture = 0;
		uint32_t normal_texture = 0;
		uint32_t metal_rough_texture = 0;
		float metallic = 1.0f;
		float roughness = 1.0f;
		float alpha_cutoff = 0.5f;
		uint32_t flags = 0;
		uint32_t emissive_texture = 0; // kDefaultWhite when the material has none
		float emissive[3] = { 0.0f, 0.0f, 0.0f }; // glTF emissiveFactor scaled by KHR_materials_emissive_strength
		uint32_t padding = 0;
	};
	static_assert(sizeof(Material) == 64);

	struct Draw {
		uint32_t first_index = 0;
		uint32_t index_count = 0;
		int32_t vertex_offset = 0;
		uint32_t material = 0;
		std::array<float, 3> bmin { };
		std::array<float, 3> bmax { };
	};

	struct Texture {
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t vk_format = 0; // KTX2 VkFormat (0 for RGBA8)
		bool srgb = false; // base color RGBA8 decoded in shader; stays UNORM on GPU
		std::vector<uint8_t> rgba; // RGBA8 mip 0, tightly packed; empty for KTX2
		/// Prebuilt KTX2 mip levels in block-row layout; empty for RGBA8.
		std::vector<std::vector<uint8_t>> levels;

		[[nodiscard]] bool compressed() const { return vk_format != 0; }
	};

	struct Scene {
		std::vector<Vertex> vertices;
		std::vector<uint32_t> indices;
		/// Opaque draws come first, followed by alpha-masked draws.
		/// Blended and transmissive glTF materials are drawn as opaque because there is no transparent pass.
		std::vector<Draw> draws;
		uint32_t opaque_draws = 0;
		std::vector<Material> materials;
		std::vector<Texture> textures;
		std::array<float, 3> bmin { };
		std::array<float, 3> bmax { };

		[[nodiscard]] uint64_t triangles() const { return indices.size() / 3; }
	};

	inline constexpr uint32_t kDefaultWhite = 0; // texture index 0 in every scene
	inline constexpr uint32_t kDefaultNormal = 1; // texture index 1 in every scene

	[[nodiscard]] uint32_t mip_count(uint32_t width, uint32_t height);

	// Directory holding assets/fetch.py downloads ($NAB_ASSETS or assets/data).
	[[nodiscard]] std::string asset_dir();

	// Loads a glTF scene; throws naming the fetch command if the file is missing.
	[[nodiscard]] Scene load_gltf(const std::string& path);

} // namespace nab::scene
