#pragma once
// Sponza (Khronos glTF-Sample-Assets, assets/fetch.py sponza): a frame of forward PBR shading with
// a sun shadow map, the realistic version of binding_changes (25 materials, 103 draws, 69 textures,
// 262k triangles) at a resolution where the GPU has real work to do.
//
// Each frame is two passes, recorded the same way on every backend:
//   1. Shadow: every draw from the sun into a Config::shadow_size^2 RGBA8 target (+ its own depth buffer).
//      The depth is written packed into the color channels (scenePackDepth) rather than read back
//      from a depth texture, because no-api/WebGPU can only sample filterable color formats.
//   2. Main: every draw from the camera into a width x height RGBA16F target with a D32 depth buffer,
//      both Config::samples MSAA, opaque draws with one pipeline, then the alpha-masked ones with a
//      second that discards, then the sky as a fullscreen triangle at depth 1; resolved at the end.
//   3. Composite: the resolved radiance exposed, tone mapped and sRGB encoded into the RGBA8 image.
//      Each draw binds its material's three textures however the API does that.
// The shading (shaders/common/scene_common.slang) samples the material textures with SampleGrad and
// explicit uv derivatives, through a linear, repeating sampler with kMaxAnisotropy anisotropic
// filtering on every backend. Every texture is RGBA8 UNORM with a full mip chain the backend builds
// its usual way (Bistro's are BC7 with the mips they ship with instead; see bistro.h).
//
// Verification: raw Vulkan's image of the same run is the reference the others are compared with
// (run_all.py passes it as --reference); raw Vulkan itself, or any backend run alone, is checked
// against tests/reference/sponza.png more loosely, since that was rendered on another GPU.

#include <nab/environment.h>
#include <nab/scene.h>
#include <nab/tests/common.h>

namespace nab::sponza {

inline constexpr const char* kName = "sponza";
// The material sampler's anisotropy on every backend: 4x, because NoGraphicsAPI's sampler has one
// anisotropic profile, fixed at 4x, and the images have to match
inline constexpr uint32_t kMaxAnisotropy = 4;
// The scenes this renderer draws, each its own test with its own camera: Sponza here, and Bistro
// (nab/tests/bistro.h), which differs only in scene, camera, shadow map and texture format
enum class RasterScene { sponza, bistro };

struct Config {
	uint32_t width = 0, height = 0;
	uint32_t shadow_size = 0;  // the shadow map's side, set by the scene
	uint32_t samples = 4;      // the main pass's MSAA samples, resolved before anything reads the image; 1 renders straight into it
};

// height (default 1080; width is 16:9 of it), samples (4 or 1, default 4: NoGraphicsAPI has no
// multisampling, so the 1x configuration is the one every backend can run)
Config parse(const Params& params, RasterScene which = RasterScene::sponza);

// The per-frame constants every shader reads, 512 bytes. Matrices are four float4 rows.
struct FrameConstants {
	float view_proj[4][4];
	float light_view_proj[4][4];  // world -> the shadow map's clip space
	float camera_pos[4];
	float sun_dir[4];             // xyz towards the sun, w the shadow map size
	float sun_color[4];           // w: the shadow depth bias, in the shadow map's depth units
	float ambient[4];             // xyz: the fog's color; w: how far along the normal the shadow lookup starts, in world units
	float inv_view_proj[4][4];    // clip -> world, for the sky's view directions
	float view[4][4];             // world -> view space (+x right, +y up, +z forward)
	float sh[9][4];               // the sky's irradiance (nab/environment.h), rgb
	float lighting[4];            // x exposure, y sky intensity, z cos of the sun disc's angular radius, w fog density per world unit
	float projection[4];          // x tan(fov_y / 2) * aspect, y tan(fov_y / 2), z near, w far
	float effects[4];             // x bloom strength, y AO radius in world units, z AO strength, w the sky's last mip level
};
static_assert(sizeof(FrameConstants) == 512);

// Where a scene is seen from and lit by: a perspective camera, the sky (nab/environment.h), and a
// sun whose shadow map is fitted around what the camera sees. The sky is turned to put its sun at
// the same azimuth, and scaled so what it delivers to an upward facing surface is a fixed share of
// what the sun does (times sky_intensity); its own sun is taken out and drawn at sun_towards instead.
struct View {
	float eye[3], target[3];
	float fov_y = 1.0f;  // radians
	float near = 0.1f, far = 60.0f;
	float sun_towards[3];
	float sun_color[3] = {9.0f, 8.4f, 7.4f};
	float sky_intensity = 1.0f;
	float exposure = 1.0f;
	float fog_density = 0.0f;
	float bloom_strength = 0.04f;
	float ao_radius = 0.5f;   // world units
	float ao_strength = 1.0f;
	uint32_t shadow_size = 2048;
	float shadow_distance = 0;  // how far out the shadow map covers the view; 0 for the whole scene
	float shadow_bias = 0.02f;  // world units along the sun
	float emissive_strength = 1.0f;  // scales every material's emission, in the units the sun's color is in
};

FrameConstants frame_constants(const scene::Scene& s, const Config& c, const View& v, const environment::Environment& sky);

struct Loaded {
	scene::Scene scene;
	FrameConstants constants;
	scene::Texture sky;  // RGBA16F, its prefiltered levels (nab/environment.h)
};

// The scene loaded and its frame constants; throws naming the fetch command when it's missing
Loaded load(RasterScene which, const Config& c);

}  // namespace nab::sponza
