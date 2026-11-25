#pragma once
// The sky the large raster workloads are lit by and see (assets/fetch.py sky): an equirectangular
// HDR image, prepared once at load so every backend samples the same texels.
//
//   - Turned about the vertical so the sky's sun lies at the azimuth the scene asks for, so the
//     bright part of the sky is where the scene's sun is.
//   - The sun itself is taken out (clamped to the sky around it): the analytic sun light does the
//     direct lighting, and the sky shader draws the disc.
//   - Diffuse lighting from it: 9 spherical harmonic coefficients of the irradiance, E(n).
//   - Specular: an RGBA16F mip chain prefiltered for GGX with n = v = r, level k for a roughness
//     of k / (kLevels - 1), level 0 the sky itself.
// Directions map to the image as dir_to_uv in scene_common.slang: +y up, u from atan2(x, -z).

#include <nab/scene.h>

#include <array>
#include <cstdint>

namespace nab::environment {

inline constexpr uint32_t kLevels = 6;

struct Environment {
	scene::Texture texture;                       // RGBA16F (VkFormat 97), kLevels levels
	std::array<std::array<float, 4>, 9> sh{};     // irradiance coefficients (rgb, w 0), in sceneShIrradiance's basis order
	std::array<float, 3> sun_towards{};           // unit vector towards the sky's own sun, after turning it
};

// sun_azimuth_towards: any direction whose horizontal part points where the sun should be.
// Throws naming the fetch command when the image is missing.
Environment load(const std::array<float, 3>& sun_azimuth_towards);

}  // namespace nab::environment
