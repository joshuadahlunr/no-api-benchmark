#include <nab/scene.h>
#include <nab/ktx2.h>

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <stdexcept>
#include <thread>

namespace nab::scene {

uint32_t mip_count(uint32_t width, uint32_t height) {
	uint32_t n = 1;
	while((std::max(width, height) >> n) > 0) ++n;
	return n;
}

std::string asset_dir() {
	if(const char* env = std::getenv("NAB_ASSETS"); env && *env) return env;
	return NAB_ASSET_DIR;
}

namespace {

using Mat4 = std::array<float, 16>;  // column major, as glTF stores it

void transform_point(const Mat4& m, const float* p, float* out) {
	for(int r = 0; r < 3; ++r) out[r] = m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r];
}

// Directions by the upper 3x3. Normals would want the inverse transpose; glTF scenes like Sponza
// only scale uniformly, where the two agree once renormalized.
void transform_dir(const Mat4& m, const float* d, float* out) {
	float v[3];
	for(int r = 0; r < 3; ++r) v[r] = m[r] * d[0] + m[4 + r] * d[1] + m[8 + r] * d[2];
	float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	for(int r = 0; r < 3; ++r) out[r] = len > 0 ? v[r] / len : 0.0f;
}

Texture solid(uint8_t r, uint8_t g, uint8_t b) { return {1, 1, false, {r, g, b, 255}}; }

}  // namespace

Scene load_gltf(const std::string& path) {
	if(!std::filesystem::exists(path))
		throw std::runtime_error(std::format("{} is missing; run assets/fetch.py to download it", path));
	cgltf_options options{};
	cgltf_data* data = nullptr;
	if(cgltf_parse_file(&options, path.c_str(), &data) != cgltf_result_success) throw std::runtime_error("cgltf: cannot parse " + path);
	struct Free {
		cgltf_data* d;
		~Free() { cgltf_free(d); }
	} guard{data};
	if(cgltf_load_buffers(&options, data, path.c_str()) != cgltf_result_success) throw std::runtime_error("cgltf: cannot load the buffers of " + path);

	Scene s;
	s.textures.push_back(solid(255, 255, 255));  // kDefaultWhite
	s.textures.push_back(solid(128, 128, 255));  // kDefaultNormal

	// Images, decoded in parallel: they are most of the load time
	const std::string dir = std::filesystem::path(path).parent_path().string();
	std::vector<Texture> images(data->images_count);
	{
		std::vector<std::string> errors(data->images_count);
		auto decode_worker = [&](uint32_t w, uint32_t step) {
			for(size_t i = w; i < data->images_count; i += step) {
				const cgltf_image& im = data->images[i];
				if(!im.uri) { errors[i] = "embedded images are not supported"; continue; }
				std::string file = dir + "/" + im.uri;
				bool ktx2 = (im.mime_type && std::string_view(im.mime_type) == "image/ktx2") || file.ends_with(".ktx2");
				if(ktx2) {
					try {
						auto k = ktx2::read(file);
						if(k.layers != 1 || k.faces != 1 || k.depth != 1) { errors[i] = file + ": a scene texture has to be a single 2D image"; continue; }
						images[i] = {k.width, k.height, false, {}, k.vk_format, std::move(k.levels)};
					} catch(const std::exception& e) { errors[i] = e.what(); }
					continue;
				}
				int x, y, n;
				stbi_uc* px = stbi_load(file.c_str(), &x, &y, &n, 4);
				if(!px) { errors[i] = std::format("cannot decode {}: {}", file, stbi_failure_reason()); continue; }
				images[i] = {(uint32_t)x, (uint32_t)y, false, std::vector<uint8_t>(px, px + (size_t)x * y * 4)};
				stbi_image_free(px);
			}
		};
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
		decode_worker(0, 1);
#else
		const uint32_t workers = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
		if(workers <= 1) {
			decode_worker(0, 1);
		} else {
			std::vector<std::thread> threads;
			for(uint32_t w = 0; w < workers; ++w) threads.emplace_back(decode_worker, w, workers);
			for(auto& t: threads) t.join();
		}
#endif
		for(auto& e: errors)
			if(!e.empty()) throw std::runtime_error(e);
	}
	// A glTF texture names an image; each image used becomes one scene texture, marked sRGB when
	// it is some material's base color
	std::map<size_t, uint32_t> image_texture;
	auto texture_of = [&](const cgltf_texture_view& view, uint32_t fallback, bool srgb) -> uint32_t {
		// A KTX2 image is reached through KHR_texture_basisu, which leaves the core source unset when there's no fallback
		const cgltf_image* source = view.texture ? (view.texture->image ? view.texture->image : view.texture->basisu_image) : nullptr;
		if(!source) return fallback;
		size_t image = (size_t)(source - data->images);
		auto [it, added] = image_texture.try_emplace(image, (uint32_t)s.textures.size());
		if(added) s.textures.push_back(images[image]);
		if(srgb) s.textures[it->second].srgb = true;
		return it->second;
	};

	for(size_t i = 0; i < data->materials_count; ++i) {
		const cgltf_material& m = data->materials[i];
		Material out;
		const auto& pbr = m.pbr_metallic_roughness;
		std::memcpy(out.base_color, pbr.base_color_factor, sizeof out.base_color);
		out.base_color_texture = texture_of(pbr.base_color_texture, kDefaultWhite, true);
		out.metal_rough_texture = texture_of(pbr.metallic_roughness_texture, kDefaultWhite, false);
		out.normal_texture = texture_of(m.normal_texture, kDefaultNormal, false);
		out.metallic = pbr.metallic_factor;
		out.roughness = pbr.roughness_factor;
		// Bistro packs roughness and metalness into its KHR_materials_specular texture, in the channels a
		// metallic-roughness texture uses. Its factors were never meant to scale that map (the source
		// renderer, Falcor, ignores them), so the texture alone decides. Its red channel is no ambient
		// occlusion: it is zero across many of the maps (walls and pavements would go black under the sky).
		if(!pbr.metallic_roughness_texture.texture && m.has_specular && m.specular.specular_texture.texture) {
			out.metal_rough_texture = texture_of(m.specular.specular_texture, kDefaultWhite, false);
			out.metallic = out.roughness = 1.0f;
		}
		out.alpha_cutoff = m.alpha_cutoff;
		out.flags |= (m.alpha_mode == cgltf_alpha_mode_mask ? kAlphaMask : 0) | (m.double_sided ? kDoubleSided : 0);
		out.emissive_texture = texture_of(m.emissive_texture, kDefaultWhite, true);
		const float strength = m.has_emissive_strength ? m.emissive_strength.emissive_strength : 1.0f;
		for(int k = 0; k < 3; ++k) out.emissive[k] = m.emissive_factor[k] * strength;
		s.materials.push_back(out);
	}
	if(s.materials.empty()) s.materials.push_back({{1, 1, 1, 1}});
	for(auto& m: s.materials) {
		const Texture& base = s.textures[m.base_color_texture];
		if(base.compressed() && ktx2::format_info(base.vk_format).srgb) m.flags |= kBaseColorLinear;
		const Texture& emissive = s.textures[m.emissive_texture];
		if(emissive.compressed() && ktx2::format_info(emissive.vk_format).srgb) m.flags |= kEmissiveLinear;
	}

	std::vector<Draw> opaque, masked;
	s.bmin = {1e30f, 1e30f, 1e30f}, s.bmax = {-1e30f, -1e30f, -1e30f};
	for(size_t ni = 0; ni < data->nodes_count; ++ni) {
		const cgltf_node& node = data->nodes[ni];
		if(!node.mesh) continue;
		Mat4 world;
		cgltf_node_transform_world(&node, world.data());
		for(size_t pi = 0; pi < node.mesh->primitives_count; ++pi) {
			const cgltf_primitive& prim = node.mesh->primitives[pi];
			if(prim.type != cgltf_primitive_type_triangles || !prim.indices) continue;
			const cgltf_accessor *pos = nullptr, *nrm = nullptr, *tan = nullptr, *uv = nullptr;
			for(size_t a = 0; a < prim.attributes_count; ++a) {
				const auto& at = prim.attributes[a];
				if(at.type == cgltf_attribute_type_position) pos = at.data;
				else if(at.type == cgltf_attribute_type_normal) nrm = at.data;
				else if(at.type == cgltf_attribute_type_tangent) tan = at.data;
				else if(at.type == cgltf_attribute_type_texcoord && at.index == 0) uv = at.data;
			}
			if(!pos || !nrm || !uv) throw std::runtime_error(std::format("{}: a primitive lacks positions, normals or texture coordinates", path));

			Draw d;
			d.first_index = (uint32_t)s.indices.size();
			d.index_count = (uint32_t)prim.indices->count;
			d.vertex_offset = (int32_t)s.vertices.size();
			d.material = prim.material ? (uint32_t)(prim.material - data->materials) : 0;
			d.bmin = {1e30f, 1e30f, 1e30f}, d.bmax = {-1e30f, -1e30f, -1e30f};
			for(size_t v = 0; v < pos->count; ++v) {
				Vertex out{};
				float p[3], n[3], t[4] = {1, 0, 0, 1};
				cgltf_accessor_read_float(pos, v, p, 3);
				cgltf_accessor_read_float(nrm, v, n, 3);
				cgltf_accessor_read_float(uv, v, out.uv, 2);
				if(tan) cgltf_accessor_read_float(tan, v, t, 4);
				transform_point(world, p, out.position);
				transform_dir(world, n, out.normal);
				transform_dir(world, t, out.tangent);
				out.tangent[3] = t[3] < 0 ? -1.0f : 1.0f;
				for(int k = 0; k < 3; ++k) {
					d.bmin[k] = std::min(d.bmin[k], out.position[k]);
					d.bmax[k] = std::max(d.bmax[k], out.position[k]);
				}
				s.vertices.push_back(out);
			}
			for(size_t k = 0; k < prim.indices->count; ++k) s.indices.push_back((uint32_t)cgltf_accessor_read_index(prim.indices, k));
			for(int k = 0; k < 3; ++k) s.bmin[k] = std::min(s.bmin[k], d.bmin[k]), s.bmax[k] = std::max(s.bmax[k], d.bmax[k]);
			(s.materials[d.material].flags & kAlphaMask ? masked : opaque).push_back(d);
		}
	}
	s.opaque_draws = (uint32_t)opaque.size();
	s.draws = std::move(opaque);
	s.draws.insert(s.draws.end(), masked.begin(), masked.end());
	if(s.draws.empty()) throw std::runtime_error(path + ": no triangles");
	return s;
}

}  // namespace nab::scene
