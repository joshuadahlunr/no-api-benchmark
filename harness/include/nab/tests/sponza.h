#pragma once
/// Sponza (Khronos glTF-Sample-Assets, assets/fetch.py sponza): forward PBR shading with a sun shadow map (25 materials, 103 draws, 69 textures, 262k triangles).
///
/// Each frame records three stages consistently across backends:
/// 1. Shadow: draws from the sun into a Config::shadow_size^2 RGBA8 color target (depth packed via scenePackDepth) plus a depth buffer.
/// 2. Main: draws into a width x height RGBA16F target with D32 depth and Config::samples MSAA (opaque draws, alpha-masked draws, then sky fullscreen triangle), resolving at the end.
/// 3. Composite: exposes, tone-maps, and sRGB-encodes the resolved radiance into the RGBA8 output image.
/// Shading (shaders/common/scene_common.slang) samples textures with explicit SampleGrad derivatives and kMaxAnisotropy anisotropic filtering.
/// Raw Vulkan's output serves as the same-GPU reference when comparing backends; standalone runs compare more loosely against tests/reference/sponza.png.

#include <nab/environment.h>
#include <nab/scene.h>
#include <nab/tests/common.h>

namespace nab::sponza {

	inline constexpr const char* kName = "sponza";
	// Fixed at 4x anisotropy across backends to match NoGraphicsAPI's fixed anisotropic sampler profile.
	inline constexpr uint32_t kMaxAnisotropy = 4;
	// Scenes sharing this renderer: Sponza and Bistro (differing in assets, camera, shadow map, and texture format).
	enum class RasterScene { sponza, bistro };

	struct Config {
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t shadow_size = 0; // shadow map side length, set by the scene
		uint32_t samples = 4; // main pass MSAA samples (1 renders directly without resolve)
	};

	// Reads height (default 1080, 16:9 width) and samples (4 default or 1 for non-MSAA backends).
	[[nodiscard]] Config parse(const Params& params, RasterScene which = RasterScene::sponza);

	/// Per-frame 512-byte constant buffer read by every scene shader.
	/// Matrices are stored as four float4 rows.
	struct FrameConstants {
		float view_proj[4][4];
		float light_view_proj[4][4]; // world -> shadow map clip space
		float camera_pos[4];
		float sun_dir[4]; // xyz towards sun, w shadow map size
		float sun_color[4]; // w shadow depth bias in shadow map depth units
		float ambient[4]; // xyz fog color, w normal offset for shadow lookup in world units
		float inv_view_proj[4][4]; // clip -> world for sky view directions
		float view[4][4]; // world -> view space (+x right, +y up, +z forward)
		float sh[9][4]; // sky irradiance (nab/environment.h), rgb
		float lighting[4]; // x exposure, y sky intensity, z cos sun disc angular radius, w fog density
		float projection[4]; // x tan(fov_y / 2) * aspect, y tan(fov_y / 2), z near, w far
		float effects[4]; // x bloom strength, y AO radius, z AO strength, w last sky mip level
	};
	static_assert(sizeof(FrameConstants) == 512);

	/// Camera, sky environment, and directional sun parameters for a scene.
	/// Rotates and scales the sky to match sun_towards while drawing the sun disc analytically.
	struct View {
		float eye[3];
		float target[3];
		float fov_y = 1.0f; // radians
		float near = 0.1f;
		float far = 60.0f;
		float sun_towards[3];
		float sun_color[3] = { 9.0f, 8.4f, 7.4f };
		float sky_intensity = 1.0f;
		float exposure = 1.0f;
		float fog_density = 0.0f;
		float bloom_strength = 0.04f;
		float ao_radius = 0.5f; // world units
		float ao_strength = 1.0f;
		uint32_t shadow_size = 2048;
		float shadow_distance = 0.0f; // how far out the shadow map covers the view; 0 covers the whole scene
		float shadow_bias = 0.02f; // world units along the sun
		float emissive_strength = 1.0f; // scales every material's emission in sun-color units
	};

	[[nodiscard]] FrameConstants frame_constants(const scene::Scene& scene, const Config& config, const View& view, const environment::Environment& sky);

	struct Loaded {
		scene::Scene scene;
		FrameConstants constants;
		scene::Texture sky; // RGBA16F prefiltered levels (nab/environment.h)
	};

	// Loads the scene, sky, and frame constants; throws naming the fetch command if missing.
	[[nodiscard]] Loaded load(RasterScene which, const Config& config);

} // namespace nab::sponza
