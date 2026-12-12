#include <nab/scene.h>

#include <nab/assert.h>
#include <nab/ktx2.h>

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace nab::scene {

	using Mat4 = std::array<float, 16>; // column-major, matching glTF

	enum class ColorSpace {
		LINEAR,
		SRGB,
	};

	static Texture make_solid_texture(uint8_t red, uint8_t green, uint8_t blue);
	static std::vector<Texture> decode_images(const cgltf_data& data, const std::string& directory);
	static void load_materials(const cgltf_data& data, const std::vector<Texture>& images, Scene& scene);
	static void load_geometry(const cgltf_data& data, const std::string& path, Scene& scene);
	static void validate_invariants(const Scene& scene);

	uint32_t mip_count(uint32_t width, uint32_t height) {
		NAB_ASSERT(width > 0 || height > 0, "texture dimensions must not both be zero");

		uint32_t levels = 1;
		const uint32_t largest = std::max(width, height);
		while ((largest >> levels) > 0) { ++levels; }

		NAB_ASSERT(levels >= 1, "mip count must be at least one");
		return levels;
	}

	std::string asset_dir() {
		if (const char* env_path = std::getenv("NAB_ASSETS"); env_path != nullptr && *env_path != '\0') { return env_path; }
		return NAB_ASSET_DIR;
	}

	Scene load_gltf(const std::string& path) {
		NAB_ASSERT(!path.empty(), "glTF scene path must not be empty");

		if (!std::filesystem::exists(path)) { throw std::runtime_error(std::format("{} is missing; run assets/fetch.py to download it", path)); }
		const cgltf_options options { };
		cgltf_data* data = nullptr;
		if (cgltf_parse_file(&options, path.c_str(), &data) != cgltf_result_success) { throw std::runtime_error("cgltf: cannot parse " + path); }
		NAB_DEFER(cgltf_free(data));
		if (cgltf_load_buffers(&options, data, path.c_str()) != cgltf_result_success) { throw std::runtime_error("cgltf: cannot load the buffers of " + path); }

		Scene scene;
		scene.textures.push_back(make_solid_texture(255, 255, 255)); // kDefaultWhite
		scene.textures.push_back(make_solid_texture(128, 128, 255)); // kDefaultNormal

		const std::string directory = std::filesystem::path(path).parent_path().string();
		const std::vector<Texture> images = decode_images(*data, directory);
		load_materials(*data, images, scene);
		load_geometry(*data, path, scene);
		if (scene.draws.empty()) { throw std::runtime_error(path + ": no triangles"); }

		validate_invariants(scene);
		return scene;
	}

	// --- helpers ---

	static std::array<float, 3> transform_point(const Mat4& matrix, const float* point) {
		NAB_ASSERT(point != nullptr, "input point pointer must not be null");

		std::array<float, 3> result { };
		for (int row = 0; row < 3; ++row) { result[row] = matrix[row] * point[0] + matrix[4 + row] * point[1] + matrix[8 + row] * point[2] + matrix[12 + row]; }
		return result;
	}

	/// Transforms directions using the upper 3x3 matrix and renormalizes.
	/// Normals generally require the inverse transpose, which matches on uniformly scaled glTF scenes.
	static std::array<float, 3> transform_direction(const Mat4& matrix, const float* direction) {
		NAB_ASSERT(direction != nullptr, "input direction pointer must not be null");

		float vector[3] = { };
		for (int row = 0; row < 3; ++row) { vector[row] = matrix[row] * direction[0] + matrix[4 + row] * direction[1] + matrix[8 + row] * direction[2]; }
		const float length = std::sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]);
		std::array<float, 3> result { };
		for (int row = 0; row < 3; ++row) { result[row] = length > 0.0f ? vector[row] / length : 0.0f; }
		return result;
	}

	static Texture make_solid_texture(uint8_t red, uint8_t green, uint8_t blue) {
		Texture texture;
		texture.width = 1;
		texture.height = 1;
		texture.rgba = { red, green, blue, 255 };

		NAB_ASSERT(texture.rgba.size() == 4, "1x1 solid texture must contain four bytes");
		return texture;
	}

	static std::string decode_single_image(const cgltf_image& image_info, const std::string& directory, Texture& target) {
		if (image_info.uri == nullptr) { return "embedded images are not supported"; }
		const std::string file = directory + "/" + image_info.uri;
		const bool is_ktx2 = (image_info.mime_type != nullptr && std::string_view(image_info.mime_type) == "image/ktx2") || file.ends_with(".ktx2");
		if (is_ktx2) {
			try {
				ktx2::Image ktx = ktx2::read(file);
				if (ktx.layers != 1 || ktx.faces != 1 || ktx.depth != 1) { return file + ": a scene texture has to be a single 2D image"; }
				Texture decoded;
				decoded.width = ktx.width;
				decoded.height = ktx.height;
				decoded.vk_format = ktx.vk_format;
				decoded.levels = std::move(ktx.levels);
				target = std::move(decoded);
			} catch (const std::exception& error) { return error.what(); }
			return { };
		}
		int width = 0;
		int height = 0;
		int channels = 0;
		stbi_uc* pixels = stbi_load(file.c_str(), &width, &height, &channels, 4);
		if (pixels == nullptr) { return std::format("cannot decode {}: {}", file, stbi_failure_reason()); }
		NAB_DEFER(stbi_image_free(pixels));

		Texture decoded;
		decoded.width = static_cast<uint32_t>(width);
		decoded.height = static_cast<uint32_t>(height);
		decoded.rgba.assign(pixels, pixels + static_cast<size_t>(width) * static_cast<size_t>(height) * 4);
		target = std::move(decoded);
		return { };
	}

	// Decodes scene images in parallel because image decoding dominates load time.
	static std::vector<Texture> decode_images(const cgltf_data& data, const std::string& directory) {
		std::vector<Texture> images(data.images_count);
		std::vector<std::string> errors(data.images_count);
		const auto decode_worker = [&](uint32_t worker_index, uint32_t stride) {
			for (size_t i = worker_index; i < data.images_count; i += stride) { errors[i] = decode_single_image(data.images[i], directory, images[i]); }
		};
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
		decode_worker(0, 1);
#else
		const uint32_t workers = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
		if (workers <= 1) {
			decode_worker(0, 1);
		} else {
			std::vector<std::thread> threads;
			threads.reserve(workers);
			for (uint32_t worker = 0; worker < workers; ++worker) { threads.emplace_back(decode_worker, worker, workers); }
			for (std::thread& thread : threads) { thread.join(); }
		}
#endif
		for (const std::string& error : errors) {
			if (!error.empty()) { throw std::runtime_error(error); }
		}

		NAB_ASSERT(images.size() == data.images_count, "decoded image count must match glTF image count");
		return images;
	}

	static uint32_t resolve_texture(const cgltf_data& data, const std::vector<Texture>& images, const cgltf_texture_view& view, uint32_t fallback, ColorSpace color_space, std::map<size_t, uint32_t>& image_to_texture, Scene& scene) {
		// KTX2 images arrive via KHR_texture_basisu when no fallback source is present.
		const cgltf_image* source = nullptr;
		if (view.texture != nullptr) { source = view.texture->image != nullptr ? view.texture->image : view.texture->basisu_image; }
		if (source == nullptr) { return fallback; }
		const auto image_index = static_cast<size_t>(source - data.images);
		NAB_ASSERT(image_index < images.size(), "glTF texture image pointer must lie within images array");

		const auto [iterator, added] = image_to_texture.try_emplace(image_index, static_cast<uint32_t>(scene.textures.size()));
		if (added) { scene.textures.push_back(images[image_index]); }
		if (color_space == ColorSpace::SRGB) { scene.textures[iterator->second].srgb = true; }
		return iterator->second;
	}

	static void load_materials(const cgltf_data& data, const std::vector<Texture>& images, Scene& scene) {
		NAB_ASSERT(scene.textures.size() >= 2, "default white and normal textures must be registered first");

		std::map<size_t, uint32_t> image_to_texture;
		for (size_t i = 0; i < data.materials_count; ++i) {
			const cgltf_material& source = data.materials[i];
			const auto& pbr = source.pbr_metallic_roughness;
			Material material;
			std::memcpy(material.base_color, pbr.base_color_factor, sizeof(material.base_color));
			material.base_color_texture = resolve_texture(data, images, pbr.base_color_texture, kDefaultWhite, ColorSpace::SRGB, image_to_texture, scene);
			material.metal_rough_texture = resolve_texture(data, images, pbr.metallic_roughness_texture, kDefaultWhite, ColorSpace::LINEAR, image_to_texture, scene);
			material.normal_texture = resolve_texture(data, images, source.normal_texture, kDefaultNormal, ColorSpace::LINEAR, image_to_texture, scene);
			material.metallic = pbr.metallic_factor;
			material.roughness = pbr.roughness_factor;
			/// Bistro packs roughness and metalness into its KHR_materials_specular texture in metallic-roughness channels.
			/// Its scalar factors are ignored by the source renderer (Falcor), so the texture alone decides.
			/// Its red channel is zero across many maps and is not ambient occlusion.
			if (pbr.metallic_roughness_texture.texture == nullptr && source.has_specular && source.specular.specular_texture.texture != nullptr) {
				material.metal_rough_texture = resolve_texture(data, images, source.specular.specular_texture, kDefaultWhite, ColorSpace::LINEAR, image_to_texture, scene);
				material.metallic = 1.0f;
				material.roughness = 1.0f;
			}
			material.alpha_cutoff = source.alpha_cutoff;
			if (source.alpha_mode == cgltf_alpha_mode_mask) { material.flags |= kAlphaMask; }
			if (source.double_sided != 0) { material.flags |= kDoubleSided; }
			material.emissive_texture = resolve_texture(data, images, source.emissive_texture, kDefaultWhite, ColorSpace::SRGB, image_to_texture, scene);
			const float strength = source.has_emissive_strength != 0 ? source.emissive_strength.emissive_strength : 1.0f;
			for (int k = 0; k < 3; ++k) { material.emissive[k] = source.emissive_factor[k] * strength; }
			scene.materials.push_back(material);
		}
		if (scene.materials.empty()) {
			Material fallback { };
			fallback.base_color[0] = 1.0f;
			fallback.base_color[1] = 1.0f;
			fallback.base_color[2] = 1.0f;
			fallback.base_color[3] = 1.0f;
			scene.materials.push_back(fallback);
		}
		for (Material& material : scene.materials) {
			const Texture& base = scene.textures[material.base_color_texture];
			if (base.compressed() && ktx2::format_info(base.vk_format).srgb) { material.flags |= kBaseColorLinear; }
			const Texture& emissive = scene.textures[material.emissive_texture];
			if (emissive.compressed() && ktx2::format_info(emissive.vk_format).srgb) { material.flags |= kEmissiveLinear; }
		}

		NAB_ASSERT(!scene.materials.empty(), "scene must contain at least one material");
	}

	static void append_primitive_draw(const cgltf_data& data, const cgltf_primitive& primitive, const Mat4& world, const std::string& path, Scene& scene, std::vector<Draw>& opaque, std::vector<Draw>& masked) {
		NAB_ASSERT(primitive.type == cgltf_primitive_type_triangles, "primitive must contain triangles");
		NAB_ASSERT(primitive.indices != nullptr, "primitive must contain an index accessor");

		const cgltf_accessor* positions = nullptr;
		const cgltf_accessor* normals = nullptr;
		const cgltf_accessor* tangents = nullptr;
		const cgltf_accessor* texcoords = nullptr;
		for (size_t i = 0; i < primitive.attributes_count; ++i) {
			const cgltf_attribute& attribute = primitive.attributes[i];
			if (attribute.type == cgltf_attribute_type_position) {
				positions = attribute.data;
			} else if (attribute.type == cgltf_attribute_type_normal) {
				normals = attribute.data;
			} else if (attribute.type == cgltf_attribute_type_tangent) {
				tangents = attribute.data;
			} else if (attribute.type == cgltf_attribute_type_texcoord && attribute.index == 0) {
				texcoords = attribute.data;
			}
		}
		if (positions == nullptr || normals == nullptr || texcoords == nullptr) { throw std::runtime_error(std::format("{}: a primitive lacks positions, normals or texture coordinates", path)); }

		Draw draw;
		draw.first_index = static_cast<uint32_t>(scene.indices.size());
		draw.index_count = static_cast<uint32_t>(primitive.indices->count);
		draw.vertex_offset = static_cast<int32_t>(scene.vertices.size());
		draw.material = primitive.material != nullptr ? static_cast<uint32_t>(primitive.material - data.materials) : 0u;
		draw.bmin = { 1e30f, 1e30f, 1e30f };
		draw.bmax = { -1e30f, -1e30f, -1e30f };
		for (size_t vertex_index = 0; vertex_index < positions->count; ++vertex_index) {
			Vertex vertex { };
			float pos_raw[3] = { };
			float nrm_raw[3] = { };
			float tan_raw[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
			cgltf_accessor_read_float(positions, vertex_index, pos_raw, 3);
			cgltf_accessor_read_float(normals, vertex_index, nrm_raw, 3);
			cgltf_accessor_read_float(texcoords, vertex_index, vertex.uv, 2);
			if (tangents != nullptr) { cgltf_accessor_read_float(tangents, vertex_index, tan_raw, 4); }
			const std::array<float, 3> world_pos = transform_point(world, pos_raw);
			const std::array<float, 3> world_nrm = transform_direction(world, nrm_raw);
			const std::array<float, 3> world_tan = transform_direction(world, tan_raw);
			for (int k = 0; k < 3; ++k) {
				vertex.position[k] = world_pos[k];
				vertex.normal[k] = world_nrm[k];
				vertex.tangent[k] = world_tan[k];
				draw.bmin[k] = std::min(draw.bmin[k], world_pos[k]);
				draw.bmax[k] = std::max(draw.bmax[k], world_pos[k]);
			}
			vertex.tangent[3] = tan_raw[3] < 0.0f ? -1.0f : 1.0f;
			scene.vertices.push_back(vertex);
		}
		for (size_t k = 0; k < primitive.indices->count; ++k) { scene.indices.push_back(static_cast<uint32_t>(cgltf_accessor_read_index(primitive.indices, k))); }
		for (int k = 0; k < 3; ++k) {
			scene.bmin[k] = std::min(scene.bmin[k], draw.bmin[k]);
			scene.bmax[k] = std::max(scene.bmax[k], draw.bmax[k]);
		}
		if ((scene.materials[draw.material].flags & kAlphaMask) != 0) {
			masked.push_back(draw);
		} else {
			opaque.push_back(draw);
		}
	}

	static void load_geometry(const cgltf_data& data, const std::string& path, Scene& scene) {
		NAB_ASSERT(!scene.materials.empty(), "materials must be loaded before geometry");

		std::vector<Draw> opaque;
		std::vector<Draw> masked;
		scene.bmin = { 1e30f, 1e30f, 1e30f };
		scene.bmax = { -1e30f, -1e30f, -1e30f };
		for (size_t node_index = 0; node_index < data.nodes_count; ++node_index) {
			const cgltf_node& node = data.nodes[node_index];
			if (node.mesh == nullptr) { continue; }
			Mat4 world { };
			cgltf_node_transform_world(&node, world.data());
			for (size_t prim_index = 0; prim_index < node.mesh->primitives_count; ++prim_index) {
				const cgltf_primitive& primitive = node.mesh->primitives[prim_index];
				if (primitive.type != cgltf_primitive_type_triangles || primitive.indices == nullptr) { continue; }
				append_primitive_draw(data, primitive, world, path, scene, opaque, masked);
			}
		}
		scene.opaque_draws = static_cast<uint32_t>(opaque.size());
		scene.draws = std::move(opaque);
		scene.draws.insert(scene.draws.end(), masked.begin(), masked.end());

		NAB_ASSERT(scene.opaque_draws <= scene.draws.size(), "opaque draw count cannot exceed total draw count");
	}

	static void validate_invariants(const Scene& scene) {
		NAB_ASSERT(!scene.vertices.empty(), "loaded scene must contain vertices");
		NAB_ASSERT(!scene.indices.empty(), "loaded scene must contain indices");
		NAB_ASSERT(scene.indices.size() % 3 == 0, "triangle index count must be divisible by 3");
		NAB_ASSERT(!scene.draws.empty(), "loaded scene must contain draws");
		NAB_ASSERT(scene.opaque_draws <= scene.draws.size(), "opaque draw count must not exceed total draw count");
		NAB_ASSERT(!scene.materials.empty(), "loaded scene must contain materials");
		NAB_ASSERT(scene.textures.size() >= 2, "loaded scene must include default white and normal textures");
	}

} // namespace nab::scene
