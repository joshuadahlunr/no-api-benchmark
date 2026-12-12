#include <nab/tests/bistro.h>
#include <nab/tests/sponza.h>

#include "verify.h"

#include <stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <format>
#include <stdexcept>

namespace nab {
	namespace sponza {

		struct Vec3 {
			float x = 0.0f;
			float y = 0.0f;
			float z = 0.0f;
		};

		struct Matrix4x4 { float rows[4][4] { }; };

		struct Basis3x4 { float rows[3][4] { }; };

		// Camera down the nave above head height with the sun high over the courtyard.
		constexpr View kSponzaView {
			.eye = { -6.5f, 1.7f, -0.45f },
			.target = { 6.0f, 3.6f, 0.35f },
			.fov_y = 1.0f,
			.near = 0.1f,
			.far = 60.0f,
			.sun_towards = { 0.12f, 1.0f, 0.22f },
			.shadow_size = 2048,
		};

		// Camera across the square from the terrace at eye height with the sun behind it.
		constexpr View kBistroView {
			.eye = { -20.0f, 3.0f, -5.0f },
			.target = { 10.0f, 4.0f, 0.0f },
			.fov_y = 1.0f,
			.near = 0.1f,
			.far = 250.0f,
			.sun_towards = { -0.45f, 0.75f, -0.35f },
			.fog_density = 0.004f,
			.ao_radius = 1.0f,
			.shadow_size = 4096,
			.shadow_distance = 45.0f,
			.emissive_strength = 6.0f,
		};

		// Clear-day sky delivers roughly a third of the sun's horizontal irradiance.
		constexpr float kSkyShareOfSun = 0.35f;

		static float compute_sky_scale(const View& view, const environment::Environment& sky);
		static void fill_camera_constants(const Config& config, const View& view, const environment::Environment& sky, float sky_scale, FrameConstants& constants);
		static void fill_sun_constants(const scene::Scene& scene, const Config& config, const View& view, FrameConstants& constants);
		static void validate_invariants(const Config& config);

		Config parse(const Params& params, RasterScene which) {
			Config config;
			config.height = static_cast<uint32_t>(param_range(params, "height", 1080, 64, 4320));
			config.width = (config.height * 16 + 8) / 9;
			config.shadow_size = (which == RasterScene::bistro ? kBistroView : kSponzaView).shadow_size;
			config.samples = static_cast<uint32_t>(std::stoul(param_choice(params, "samples", "4", { "1", "4" })));

			validate_invariants(config);
			return config;
		}

		Loaded load(RasterScene which, const Config& config) {
			validate_invariants(config);

			const bool is_bistro = which == RasterScene::bistro;
			const View& view = is_bistro ? kBistroView : kSponzaView;
			const std::string gltf_path = scene::asset_dir() + (is_bistro ? "/bistro/BistroExterior.gltf" : "/sponza/Sponza.gltf");
			Loaded loaded { scene::load_gltf(gltf_path), { }, { } };
			/// Bistro normal maps use DirectX +green-down orientation regardless of glTF metadata.
			/// Confirmed by measuring curl-free slope integrability on cobblestone, concrete, and sign maps.
			if (is_bistro) {
				for (scene::Material& material : loaded.scene.materials) {
					if (material.normal_texture != scene::kDefaultNormal) { material.flags |= scene::kNormalGreenDown; }
				}
			}
			for (scene::Material& material : loaded.scene.materials) {
				for (float& emission : material.emissive) { emission *= view.emissive_strength; }
			}
			environment::Environment sky = environment::load({ view.sun_towards[0], view.sun_towards[1], view.sun_towards[2] });
			loaded.constants = frame_constants(loaded.scene, config, view, sky);
			loaded.sky = std::move(sky.texture);

			NAB_ASSERT(!loaded.scene.draws.empty(), "loaded scene must contain draws");
			NAB_ASSERT(loaded.sky.width > 0, "loaded sky environment texture must have positive width");
			return loaded;
		}

		FrameConstants frame_constants(const scene::Scene& scene, const Config& config, const View& view, const environment::Environment& sky) {
			validate_invariants(config);
			NAB_ASSERT(view.far > view.near, "camera far plane must exceed near plane");

			const float sky_scale = compute_sky_scale(view, sky);
			FrameConstants constants { };
			fill_camera_constants(config, view, sky, sky_scale, constants);
			fill_sun_constants(scene, config, view, constants);

			for (int k = 0; k < 3; ++k) { constants.sun_color[k] = view.sun_color[k]; }
			for (int i = 0; i < 9; ++i) {
				for (int k = 0; k < 4; ++k) { constants.sh[i][k] = sky.sh[i][k]; }
			}
			// Sun disc angular radius is slightly wider than the real 0.27 degrees.
			constants.lighting[0] = view.exposure;
			constants.lighting[1] = sky_scale;
			constants.lighting[2] = std::cos(0.0047f * 2.0f);
			constants.lighting[3] = view.fog_density;
			constants.effects[0] = view.bloom_strength;
			constants.effects[1] = view.ao_radius;
			constants.effects[2] = view.ao_strength;
			constants.effects[3] = static_cast<float>(environment::kLevels - 1);

			NAB_ASSERT(constants.sun_dir[3] == static_cast<float>(config.shadow_size), "shadow map size must be stored in sun_dir.w");
			NAB_ASSERT(constants.projection[3] > constants.projection[2], "projection far plane must exceed near plane");
			return constants;
		}

		// --- helpers ---

		static Vec3 vec3_from_array(const float (&values)[3]) { return { values[0], values[1], values[2] }; }

		static Vec3 sub(Vec3 a, Vec3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }

		static float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

		static Vec3 cross(Vec3 a, Vec3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }

		static Vec3 normalize(Vec3 vector) {
			const float length = std::sqrt(dot(vector, vector));
			NAB_ASSERT(length > 0.0f, "vector length must be positive before normalization");

			return { vector.x / length, vector.y / length, vector.z / length };
		}

		// Inverts a row-major 4x4 matrix by cofactors.
		static Matrix4x4 invert_matrix(const float matrix[4][4]) {
			float elem[16] = { };
			float inv[16] = { };
			for (int i = 0; i < 16; ++i) { elem[i] = matrix[i / 4][i % 4]; }
			inv[0] = elem[5] * elem[10] * elem[15] - elem[5] * elem[11] * elem[14] - elem[9] * elem[6] * elem[15] + elem[9] * elem[7] * elem[14] + elem[13] * elem[6] * elem[11] - elem[13] * elem[7] * elem[10];
			inv[4] = -elem[4] * elem[10] * elem[15] + elem[4] * elem[11] * elem[14] + elem[8] * elem[6] * elem[15] - elem[8] * elem[7] * elem[14] - elem[12] * elem[6] * elem[11] + elem[12] * elem[7] * elem[10];
			inv[8] = elem[4] * elem[9] * elem[15] - elem[4] * elem[11] * elem[13] - elem[8] * elem[5] * elem[15] + elem[8] * elem[7] * elem[13] + elem[12] * elem[5] * elem[11] - elem[12] * elem[7] * elem[9];
			inv[12] = -elem[4] * elem[9] * elem[14] + elem[4] * elem[10] * elem[13] + elem[8] * elem[5] * elem[14] - elem[8] * elem[6] * elem[13] - elem[12] * elem[5] * elem[10] + elem[12] * elem[6] * elem[9];
			inv[1] = -elem[1] * elem[10] * elem[15] + elem[1] * elem[11] * elem[14] + elem[9] * elem[2] * elem[15] - elem[9] * elem[3] * elem[14] - elem[13] * elem[2] * elem[11] + elem[13] * elem[3] * elem[10];
			inv[5] = elem[0] * elem[10] * elem[15] - elem[0] * elem[11] * elem[14] - elem[8] * elem[2] * elem[15] + elem[8] * elem[3] * elem[14] + elem[12] * elem[2] * elem[11] - elem[12] * elem[3] * elem[10];
			inv[9] = -elem[0] * elem[9] * elem[15] + elem[0] * elem[11] * elem[13] + elem[8] * elem[1] * elem[15] - elem[8] * elem[3] * elem[13] - elem[12] * elem[1] * elem[11] + elem[12] * elem[3] * elem[9];
			inv[13] = elem[0] * elem[9] * elem[14] - elem[0] * elem[10] * elem[13] - elem[8] * elem[1] * elem[14] + elem[8] * elem[2] * elem[13] + elem[12] * elem[1] * elem[10] - elem[12] * elem[2] * elem[9];
			inv[2] = elem[1] * elem[6] * elem[15] - elem[1] * elem[7] * elem[14] - elem[5] * elem[2] * elem[15] + elem[5] * elem[3] * elem[14] + elem[13] * elem[2] * elem[7] - elem[13] * elem[3] * elem[6];
			inv[6] = -elem[0] * elem[6] * elem[15] + elem[0] * elem[7] * elem[14] + elem[4] * elem[2] * elem[15] - elem[4] * elem[3] * elem[14] - elem[12] * elem[2] * elem[7] + elem[12] * elem[3] * elem[6];
			inv[10] = elem[0] * elem[5] * elem[15] - elem[0] * elem[7] * elem[13] - elem[4] * elem[1] * elem[15] + elem[4] * elem[3] * elem[13] + elem[12] * elem[1] * elem[7] - elem[12] * elem[3] * elem[5];
			inv[14] = -elem[0] * elem[5] * elem[14] + elem[0] * elem[6] * elem[13] + elem[4] * elem[1] * elem[14] - elem[4] * elem[2] * elem[13] - elem[12] * elem[1] * elem[6] + elem[12] * elem[2] * elem[5];
			inv[3] = -elem[1] * elem[6] * elem[11] + elem[1] * elem[7] * elem[10] + elem[5] * elem[2] * elem[11] - elem[5] * elem[3] * elem[10] - elem[9] * elem[2] * elem[7] + elem[9] * elem[3] * elem[6];
			inv[7] = elem[0] * elem[6] * elem[11] - elem[0] * elem[7] * elem[10] - elem[4] * elem[2] * elem[11] + elem[4] * elem[3] * elem[10] + elem[8] * elem[2] * elem[7] - elem[8] * elem[3] * elem[6];
			inv[11] = -elem[0] * elem[5] * elem[11] + elem[0] * elem[7] * elem[9] + elem[4] * elem[1] * elem[11] - elem[4] * elem[3] * elem[9] - elem[8] * elem[1] * elem[7] + elem[8] * elem[3] * elem[5];
			inv[15] = elem[0] * elem[5] * elem[10] - elem[0] * elem[6] * elem[9] - elem[4] * elem[1] * elem[10] + elem[4] * elem[2] * elem[9] + elem[8] * elem[1] * elem[6] - elem[8] * elem[2] * elem[5];
			const float determinant = elem[0] * inv[0] + elem[1] * inv[4] + elem[2] * inv[8] + elem[3] * inv[12];
			NAB_ASSERT(std::abs(determinant) > 0.0f, "projection matrix determinant must be non-zero");

			Matrix4x4 result;
			for (int i = 0; i < 16; ++i) { result.rows[i / 4][i % 4] = inv[i] / determinant; }
			return result;
		}

		// Builds three view-space basis rows around origin.
		static Basis3x4 make_basis_rows(Vec3 right, Vec3 up, Vec3 forward, Vec3 origin) {
			const Vec3 axes[3] = { right, up, forward };
			Basis3x4 basis;
			for (int row = 0; row < 3; ++row) {
				basis.rows[row][0] = axes[row].x;
				basis.rows[row][1] = axes[row].y;
				basis.rows[row][2] = axes[row].z;
				basis.rows[row][3] = -dot(axes[row], origin);
			}
			return basis;
		}

		// Scales sky radiance so an upward surface receives a fixed share of sun irradiance.
		static float compute_sky_scale(const View& view, const environment::Environment& sky) {
			const auto luma = [](const float* rgb) { return 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2]; };
			float upward_irradiance[3] = { };
			for (int k = 0; k < 3; ++k) { upward_irradiance[k] = sky.sh[0][k] * 0.282095f + sky.sh[1][k] * 0.488603f + sky.sh[6][k] * 0.315392f * -1.0f + sky.sh[8][k] * 0.546274f * -1.0f; }
			const Vec3 sun = normalize(vec3_from_array(view.sun_towards));
			const float scale = kSkyShareOfSun * luma(view.sun_color) * std::max(sun.y, 0.1f) / std::max(luma(upward_irradiance), 1e-6f) * view.sky_intensity;

			NAB_ASSERT(scale >= 0.0f, "sky scale must be non-negative");
			return scale;
		}

		// Fills perspective camera matrices (z in 0..1, +y up) and level-horizon fog color.
		static void fill_camera_constants(const Config& config, const View& view, const environment::Environment& sky, float sky_scale, FrameConstants& constants) {
			validate_invariants(config);
			NAB_ASSERT(view.far > view.near, "camera far plane must exceed near plane");

			const Vec3 eye = vec3_from_array(view.eye);
			const Vec3 target = vec3_from_array(view.target);
			// glTF is right-handed, so right is forward cross up.
			const Vec3 forward = normalize(sub(target, eye));
			const Vec3 right = normalize(cross(forward, { 0.0f, 1.0f, 0.0f }));
			const Vec3 up = cross(right, forward);
			const Basis3x4 view_basis = make_basis_rows(right, up, forward, eye);
			const float tan_half_fov = std::tan(view.fov_y * 0.5f);
			const float aspect = static_cast<float>(config.width) / static_cast<float>(config.height);
			const float depth_scale = view.far / (view.far - view.near);
			const float depth_offset = -view.near * view.far / (view.far - view.near);
			for (int k = 0; k < 4; ++k) {
				constants.view_proj[0][k] = view_basis.rows[0][k] / (aspect * tan_half_fov);
				constants.view_proj[1][k] = view_basis.rows[1][k] / tan_half_fov;
				constants.view_proj[2][k] = view_basis.rows[2][k] * depth_scale + (k == 3 ? depth_offset : 0.0f);
				constants.view_proj[3][k] = view_basis.rows[2][k];
			}
			constants.camera_pos[0] = eye.x;
			constants.camera_pos[1] = eye.y;
			constants.camera_pos[2] = eye.z;
			constants.camera_pos[3] = 1.0f;
			for (int row = 0; row < 3; ++row) {
				for (int k = 0; k < 4; ++k) { constants.view[row][k] = view_basis.rows[row][k]; }
			}
			constants.view[3][3] = 1.0f;
			const Matrix4x4 inverted = invert_matrix(constants.view_proj);
			for (int row = 0; row < 4; ++row) {
				for (int k = 0; k < 4; ++k) { constants.inv_view_proj[row][k] = inverted.rows[row][k]; }
			}
			constants.projection[0] = aspect * tan_half_fov;
			constants.projection[1] = tan_half_fov;
			constants.projection[2] = view.near;
			constants.projection[3] = view.far;

			// Fog takes the sky color looking level along the view direction.
			const Vec3 level = normalize({ forward.x, 0.0f, forward.z });
			const float sh_basis[9] = {
				0.282095f,
				0.488603f * level.y,
				0.488603f * level.z,
				0.488603f * level.x,
				1.092548f * level.x * level.y,
				1.092548f * level.y * level.z,
				0.315392f * (3.0f * level.z * level.z - 1.0f),
				1.092548f * level.x * level.z,
				0.546274f * (level.x * level.x - level.y * level.y),
			};
			for (int k = 0; k < 3; ++k) {
				float irradiance = 0.0f;
				for (int i = 0; i < 9; ++i) { irradiance += sky.sh[i][k] * sh_basis[i]; }
				constants.ambient[k] = std::max(irradiance, 0.0f) / 3.14159265f * sky_scale;
			}
		}

		static float project_light_axis(const Basis3x4& light_view, Vec3 point, int row) {
			NAB_ASSERT(row >= 0, "projection row must be non-negative");
			NAB_ASSERT(row < 3, "projection row must be below 3");

			return light_view.rows[row][0] * point.x + light_view.rows[row][1] * point.y + light_view.rows[row][2] * point.z + light_view.rows[row][3];
		}

		static void clamp_shadow_xy_to_camera(const Config& config, const View& view, const Basis3x4& light_view, float lo[3], float hi[3]) {
			validate_invariants(config);
			NAB_ASSERT(view.shadow_distance > 0.0f, "shadow distance must be positive when clamping to camera");

			const Vec3 eye = vec3_from_array(view.eye);
			const Vec3 cam_forward = normalize(sub(vec3_from_array(view.target), eye));
			const Vec3 cam_right = normalize(cross(cam_forward, { 0.0f, 1.0f, 0.0f }));
			const Vec3 cam_up = cross(cam_right, cam_forward);
			const float tan_half = std::tan(view.fov_y * 0.5f);
			const float aspect = static_cast<float>(config.width) / static_cast<float>(config.height);
			float view_lo[2] = { 1e30f, 1e30f };
			float view_hi[2] = { -1e30f, -1e30f };
			for (int corner = 0; corner < 8; ++corner) {
				const float depth = (corner & 4) != 0 ? view.shadow_distance : view.near;
				const float sign_x = (corner & 1) != 0 ? 1.0f : -1.0f;
				const float sign_y = (corner & 2) != 0 ? 1.0f : -1.0f;
				const float sx = sign_x * depth * tan_half * aspect;
				const float sy = sign_y * depth * tan_half;
				const Vec3 point = {
					eye.x + cam_forward.x * depth + cam_right.x * sx + cam_up.x * sy,
					eye.y + cam_forward.y * depth + cam_right.y * sx + cam_up.y * sy,
					eye.z + cam_forward.z * depth + cam_right.z * sx + cam_up.z * sy,
				};
				for (int row = 0; row < 2; ++row) {
					const float projected = project_light_axis(light_view, point, row);
					view_lo[row] = std::min(view_lo[row], projected);
					view_hi[row] = std::max(view_hi[row], projected);
				}
			}
			for (int row = 0; row < 2; ++row) {
				lo[row] = std::max(lo[row], view_lo[row]);
				hi[row] = std::min(hi[row], view_hi[row]);
			}
		}

		/// Fills orthographic sun shadow projection and world-unit shadow biases.
		/// Covers the camera frustum out to shadow_distance across rays, clamped to scene bounds, and the whole scene along rays.
		static void fill_sun_constants(const scene::Scene& scene, const Config& config, const View& view, FrameConstants& constants) {
			validate_invariants(config);
			NAB_ASSERT(config.shadow_size > 0, "shadow map size must be positive");

			const Vec3 towards = normalize(vec3_from_array(view.sun_towards));
			const Vec3 forward = { -towards.x, -towards.y, -towards.z };
			const Vec3 right = normalize(cross(forward, { 0.0f, 0.0f, 1.0f }));
			const Vec3 up = cross(right, forward);
			const Basis3x4 light_view = make_basis_rows(right, up, forward, { 0.0f, 0.0f, 0.0f });
			float lo[3] = { 1e30f, 1e30f, 1e30f };
			float hi[3] = { -1e30f, -1e30f, -1e30f };
			for (int corner = 0; corner < 8; ++corner) {
				const float cx = (corner & 1) != 0 ? scene.bmax[0] : scene.bmin[0];
				const float cy = (corner & 2) != 0 ? scene.bmax[1] : scene.bmin[1];
				const float cz = (corner & 4) != 0 ? scene.bmax[2] : scene.bmin[2];
				const Vec3 point = { cx, cy, cz };
				for (int row = 0; row < 3; ++row) {
					const float projected = project_light_axis(light_view, point, row);
					lo[row] = std::min(lo[row], projected);
					hi[row] = std::max(hi[row], projected);
				}
			}
			if (view.shadow_distance > 0.0f) { clamp_shadow_xy_to_camera(config, view, light_view, lo, hi); }
			for (int row = 0; row < 3; ++row) {
				NAB_ASSERT(hi[row] > lo[row], "shadow frustum axis extent must be positive");
				// Map x and y onto -1..1 and depth onto 0..1.
				const float range = hi[row] - lo[row];
				const float scale = row < 2 ? 2.0f / range : 1.0f / range;
				const float offset = row < 2 ? -(hi[row] + lo[row]) / range : -lo[row] / range;
				for (int k = 0; k < 4; ++k) { constants.light_view_proj[row][k] = light_view.rows[row][k] * scale + (k == 3 ? offset : 0.0f); }
			}
			constants.light_view_proj[3][3] = 1.0f;
			constants.sun_dir[0] = towards.x;
			constants.sun_dir[1] = towards.y;
			constants.sun_dir[2] = towards.z;
			constants.sun_dir[3] = static_cast<float>(config.shadow_size);
			// Express depth bias and normal offset in world units so they scale cleanly across scenes.
			constants.sun_color[3] = view.shadow_bias / (hi[2] - lo[2]);
			constants.ambient[3] = 1.5f * std::max(hi[0] - lo[0], hi[1] - lo[1]) / static_cast<float>(config.shadow_size);
		}

		static void validate_invariants(const Config& config) {
			NAB_ASSERT(config.height > 0, "render height must be positive");
			NAB_ASSERT(config.width > 0, "render width must be positive");
			NAB_ASSERT(config.shadow_size > 0, "shadow map size must be positive");
			NAB_ASSERT(config.samples == 1 || config.samples == 4, "MSAA sample count must be 1 or 4");
		}

	} // namespace sponza

	namespace bistro {

		static bool box_inside_frustum(const float rows[4][4], const std::array<float, 3>& bmin, const std::array<float, 3>& bmax);

		Variant parse_variant(const Params& params) { return param_choice(params, "variant", "gpu", { "gpu", "cpu" }) == "cpu" ? Variant::cpu : Variant::gpu; }

		std::vector<CullDraw> cull_draws(const scene::Scene& scene) {
			NAB_ASSERT(scene.opaque_draws <= scene.draws.size(), "opaque draw count must not exceed total draw count");

			std::vector<CullDraw> output(scene.draws.size());
			for (uint32_t i = 0; i < scene.draws.size(); ++i) {
				const scene::Draw& draw = scene.draws[i];
				const bool is_masked = i >= scene.opaque_draws;
				const uint32_t main_slot = is_masked ? i - scene.opaque_draws : i;
				const uint32_t masked_flag = is_masked ? 1u : 0u;
				output[i] = {
					{ draw.bmin[0], draw.bmin[1], draw.bmin[2] },
					draw.index_count,
					{ draw.bmax[0], draw.bmax[1], draw.bmax[2] },
					draw.first_index,
					draw.vertex_offset,
					draw.material,
					main_slot,
					masked_flag,
				};
			}

			NAB_ASSERT(output.size() == scene.draws.size(), "cull draw list must match scene draw count");
			return output;
		}

		void cull_cpu(const sponza::FrameConstants& constants, const std::vector<scene::Draw>& draws, std::vector<uint32_t>& shadow, std::vector<uint32_t>& main) {
			shadow.clear();
			main.clear();
			for (uint32_t i = 0; i < draws.size(); ++i) {
				if (box_inside_frustum(constants.light_view_proj, draws[i].bmin, draws[i].bmax)) { shadow.push_back(i); }
				if (box_inside_frustum(constants.view_proj, draws[i].bmin, draws[i].bmax)) { main.push_back(i); }
			}

			NAB_ASSERT(shadow.size() <= draws.size(), "visible shadow draws cannot exceed total draws");
			NAB_ASSERT(main.size() <= draws.size(), "visible main draws cannot exceed total draws");
		}

		// --- helpers ---

		static bool box_inside_frustum(const float rows[4][4], const std::array<float, 3>& bmin, const std::array<float, 3>& bmax) {
			NAB_ASSERT(bmin[0] <= bmax[0], "bounding box x min must not exceed max");
			NAB_ASSERT(bmin[1] <= bmax[1], "bounding box y min must not exceed max");
			NAB_ASSERT(bmin[2] <= bmax[2], "bounding box z min must not exceed max");

			float planes[6][4] = { };
			for (int k = 0; k < 4; ++k) {
				planes[0][k] = rows[3][k] + rows[0][k];
				planes[1][k] = rows[3][k] - rows[0][k];
				planes[2][k] = rows[3][k] + rows[1][k];
				planes[3][k] = rows[3][k] - rows[1][k];
				planes[4][k] = rows[2][k];
				planes[5][k] = rows[3][k] - rows[2][k];
			}
			for (const auto& plane : planes) {
				float distance = plane[3];
				for (int k = 0; k < 3; ++k) { distance += plane[k] * (plane[k] >= 0.0f ? bmax[k] : bmin[k]); }
				if (distance < 0.0f) { return false; }
			}
			return true;
		}

	} // namespace bistro

	static double compute_psnr(const Image& first, const Image& second);

	// Same-GPU comparison allows minor per-backend mip generation differences.
	constexpr double kMinPsnrSameRun = 40.0;
	// Cross-GPU committed reference allows minor texture filtering and rounding differences.
	constexpr double kMinPsnrCommitted = 28.0;

	VerifyResult verify_raster_reference(const std::string& test, const Image& image, const Image* reference, uint32_t height, uint32_t samples) {
		NAB_ASSERT(!test.empty(), "test name must not be empty");
		NAB_ASSERT(image.rgba.size() % 4 == 0, "RGBA buffer length must be divisible by four");
		NAB_ASSERT(!image.rgba.empty(), "rendered image buffer must not be empty");

		// Reject blank or blown-out frames by checking mean RGB brightness.
		double sum = 0.0;
		for (size_t i = 0; i < image.rgba.size(); i += 4) { sum += image.rgba[i] + image.rgba[i + 1] + image.rgba[i + 2]; }
		const double mean = sum / (static_cast<double>(image.rgba.size() / 4) * 3.0);
		if (mean < 8.0 || mean > 247.0) { return { false, std::format("mean brightness {:.1f} of 255: nothing rendered", mean) }; }

		Image committed;
		double min_psnr = kMinPsnrSameRun;
		const char* against = "the reference backend's image";
		if (reference == nullptr) {
			// 4x MSAA references omit a suffix while other sample counts append -<N>x.
			const std::string path = samples == 4 ? std::format("{}/tests/reference/{}-{}.png", NAB_SOURCE_DIR, test, height) : std::format("{}/tests/reference/{}-{}-{}x.png", NAB_SOURCE_DIR, test, height, samples);
			int ref_width = 0;
			int ref_height = 0;
			int channels = 0;
			stbi_uc* pixels = stbi_load(path.c_str(), &ref_width, &ref_height, &channels, 4);
			if (pixels == nullptr) { return { false, std::format("no --reference given and {} is missing", path) }; }
			NAB_DEFER(stbi_image_free(pixels));
			committed = {
				static_cast<uint32_t>(ref_width),
				static_cast<uint32_t>(ref_height),
				std::vector<uint8_t>(pixels, pixels + static_cast<size_t>(ref_width) * static_cast<size_t>(ref_height) * 4),
			};
			reference = &committed;
			min_psnr = kMinPsnrCommitted;
			against = "the committed reference";
		}
		if (reference->width != image.width || reference->height != image.height) { return { false, std::format("{}x{}, but {} is {}x{}", image.width, image.height, against, reference->width, reference->height) }; }
		const double psnr_db = compute_psnr(image, *reference);
		return { psnr_db >= min_psnr, std::format("PSNR {:.1f} dB against {} (needs {:.0f}); mean brightness {:.1f}", psnr_db, against, min_psnr, mean) };
	}

	VerifyResult verify_sponza(const Params& params, const Image& image, const Image* reference) {
		const sponza::Config config = sponza::parse(params);
		return verify_raster_reference(sponza::kName, image, reference, config.height, config.samples);
	}

	VerifyResult verify_bistro(const Params& params, const Image& image, const Image* reference) {
		const sponza::Config config = sponza::parse(params);
		return verify_raster_reference(bistro::kName, image, reference, config.height, config.samples);
	}

	// --- helpers ---

	static double compute_psnr(const Image& first, const Image& second) {
		NAB_ASSERT(first.width == second.width, "compared images must have identical width");
		NAB_ASSERT(first.height == second.height, "compared images must have identical height");
		NAB_ASSERT(first.rgba.size() == second.rgba.size(), "compared images must have identical buffer size");

		double squared_error = 0.0;
		const size_t pixels = static_cast<size_t>(first.width) * first.height;
		for (size_t i = 0; i < pixels; ++i) {
			for (int channel = 0; channel < 3; ++channel) {
				const double diff = static_cast<double>(first.rgba[i * 4 + channel]) - static_cast<double>(second.rgba[i * 4 + channel]);
				squared_error += diff * diff;
			}
		}
		const double mse = squared_error / (static_cast<double>(pixels) * 3.0);
		return mse == 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
	}

} // namespace nab
