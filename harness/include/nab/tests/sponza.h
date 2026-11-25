#pragma once
// Sponza (Khronos glTF-Sample-Assets, assets/fetch.py sponza): a frame of forward PBR shading with
// a sun shadow map, the realistic version of binding_changes (25 materials, 103 draws, 69 textures,
// 262k triangles) at a resolution where the GPU has real work to do.
//
// Each frame is two passes, recorded the same way on every backend:
//   1. Shadow: every draw from the sun into a kShadowSize^2 RGBA8 target (+ its own depth buffer).
//      The depth is written packed into the color channels (scenePackDepth) rather than read back
//      from a depth texture, because no-api/WebGPU can only sample filterable color formats.
//   2. Main: every draw from the camera into a width x height RGBA8 target with a D32 depth buffer,
//      opaque draws with one pipeline, then the alpha-masked ones with a second that discards.
//      Each draw binds its material's three textures however the API does that.
// The shading (shaders/common/scene_common.slang) samples at an explicit mip level derived from
// the uv derivatives, since no-api samples at an explicit level only; no anisotropic filtering
// anywhere. Every texture is RGBA8 UNORM with a full mip chain the backend builds its usual way.
//
// Verification: raw Vulkan's image of the same run is the reference the others are compared with
// (run_all.py passes it as --reference); raw Vulkan itself, or any backend run alone, is checked
// against tests/reference/sponza.png more loosely, since that was rendered on another GPU.

#include <nab/scene.h>
#include <nab/tests/common.h>

namespace nab::sponza {

inline constexpr const char* kName = "sponza";
inline constexpr uint32_t kShadowSize = 2048;

struct Config {
	uint32_t width = 0, height = 0;
};

// height (default 1080; width is 16:9 of it)
Config parse(const Params& params);

// The per-frame constants every shader reads, 192 bytes. Matrices are four float4 rows.
struct FrameConstants {
	float view_proj[4][4];
	float light_view_proj[4][4];  // world -> the shadow map's clip space
	float camera_pos[4];
	float sun_dir[4];             // xyz towards the sun, w the shadow map size
	float sun_color[4];
	float ambient[4];
};
static_assert(sizeof(FrameConstants) == 192);

FrameConstants frame_constants(const scene::Scene& s, const Config& c);

// assets/data/sponza/Sponza.gltf, loaded; throws naming the fetch command when it's missing
scene::Scene load();

}  // namespace nab::sponza
