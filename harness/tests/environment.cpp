#include <nab/environment.h>

#include <nab/assert.h>

#include "parallel.h"

#include <stb_image.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <vector>

namespace nab::environment {

	struct HdrImage {
		uint32_t width = 0;
		uint32_t height = 0;
		std::vector<float> rgb; // rows top (+y) down
	};

	struct Vec3 {
		float x = 0.0f;
		float y = 0.0f;
		float z = 0.0f;
	};

	struct Uv {
		float u = 0.0f;
		float v = 0.0f;
	};

	struct RotatedSky {
		HdrImage image;
		Vec3 sun_direction { };
	};

	constexpr float kPi = 3.14159265358979f;
	constexpr const char* kSkyFile = "/sky/kloofendal_48d_partly_cloudy_puresky_2k.hdr";
	constexpr uint32_t kGgxSamples = 64; // GGX samples per prefiltered texel
	constexpr uint32_t kVkFormatRgba16Sfloat = 97;

	static HdrImage load_hdr_image(const std::string& path);
	static RotatedSky rotate_sun_to_azimuth(const HdrImage& source, const std::array<float, 3>& sun_azimuth_towards);
	static void clamp_sun_disc(HdrImage& sky, Vec3 sun_direction);
	static std::vector<HdrImage> build_mip_pyramid(const HdrImage& base);
	static std::array<std::array<float, 4>, 9> compute_sh_irradiance(const std::vector<HdrImage>& pyramid);
	static scene::Texture build_specular_texture(const HdrImage& base, const std::vector<HdrImage>& pyramid);
	static void validate_invariants(const Environment& env);

	Environment load(const std::array<float, 3>& sun_azimuth_towards) {
		const std::string path = scene::asset_dir() + kSkyFile;
		const HdrImage source = load_hdr_image(path);
		RotatedSky rotated = rotate_sun_to_azimuth(source, sun_azimuth_towards);
		clamp_sun_disc(rotated.image, rotated.sun_direction);
		const std::vector<HdrImage> pyramid = build_mip_pyramid(rotated.image);

		Environment env;
		env.sun_towards = { rotated.sun_direction.x, rotated.sun_direction.y, rotated.sun_direction.z };
		env.sh = compute_sh_irradiance(pyramid);
		env.texture = build_specular_texture(rotated.image, pyramid);

		validate_invariants(env);
		return env;
	}

	// --- helpers ---

	static const float* pixel_at(const HdrImage& image, uint32_t x, uint32_t y) {
		NAB_ASSERT(x < image.width, "texel x must lie within image width");
		NAB_ASSERT(y < image.height, "texel y must lie within image height");

		return &image.rgb[(static_cast<size_t>(y) * image.width + x) * 3];
	}

	// Inverse of dir_to_uv in shaders/common/scene_common.slang.
	static Vec3 uv_to_dir(float coord_u, float coord_v) {
		const float phi = (coord_u - 0.5f) * 2.0f * kPi;
		const float theta = coord_v * kPi;
		return { std::sin(theta) * std::sin(phi), std::cos(theta), -std::sin(theta) * std::cos(phi) };
	}

	static Uv dir_to_uv(Vec3 direction) {
		const float coord_u = std::atan2(direction.x, -direction.z) / (2.0f * kPi) + 0.5f;
		const float coord_v = std::acos(std::clamp(direction.y, -1.0f, 1.0f)) / kPi;
		return { coord_u, coord_v };
	}

	static float luminance(const float* rgb) {
		NAB_ASSERT(rgb != nullptr, "RGB pointer must not be null");

		return 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2];
	}

	static uint32_t wrap_column(int column, uint32_t width) {
		NAB_ASSERT(width > 0, "image width must be positive for column wrapping");

		const auto signed_width = static_cast<int>(width);
		return static_cast<uint32_t>(((column % signed_width) + signed_width) % signed_width);
	}

	static HdrImage load_hdr_image(const std::string& path) {
		NAB_ASSERT(!path.empty(), "sky asset path must not be empty");

		if (!std::filesystem::exists(path)) { throw std::runtime_error(std::format("{} is missing; run assets/fetch.py sky to download it", path)); }
		int width = 0;
		int height = 0;
		int channels = 0;
		float* pixels = stbi_loadf(path.c_str(), &width, &height, &channels, 3);
		if (pixels == nullptr) { throw std::runtime_error(std::format("cannot decode {}: {}", path, stbi_failure_reason())); }
		NAB_DEFER(stbi_image_free(pixels));

		HdrImage image;
		image.width = static_cast<uint32_t>(width);
		image.height = static_cast<uint32_t>(height);
		image.rgb.assign(pixels, pixels + static_cast<size_t>(width) * static_cast<size_t>(height) * 3);

		NAB_ASSERT(image.width > 0, "decoded HDR image width must be positive");
		NAB_ASSERT(image.height > 0, "decoded HDR image height must be positive");
		return image;
	}

	static RotatedSky rotate_sun_to_azimuth(const HdrImage& source, const std::array<float, 3>& sun_azimuth_towards) {
		NAB_ASSERT(source.width > 0, "source sky width must be positive");
		NAB_ASSERT(source.height > 0, "source sky height must be positive");

		// Locate the sun at the brightest texel.
		uint32_t sun_x = 0;
		uint32_t sun_y = 0;
		float brightest = -1.0f;
		for (uint32_t py = 0; py < source.height; ++py) {
			for (uint32_t px = 0; px < source.width; ++px) {
				const float lum = luminance(pixel_at(source, px, py));
				if (lum > brightest) {
					brightest = lum;
					sun_x = px;
					sun_y = py;
				}
			}
		}

		// Shift by an integer column count so the sun matches the target azimuth.
		const Uv target_uv = dir_to_uv({ sun_azimuth_towards[0], 0.0f, sun_azimuth_towards[2] });
		const int shift = static_cast<int>(std::lround(target_uv.u * static_cast<float>(source.width) - (static_cast<float>(sun_x) + 0.5f)));
		HdrImage turned { source.width, source.height, std::vector<float>(source.rgb.size()) };
		for (uint32_t py = 0; py < source.height; ++py) {
			for (uint32_t px = 0; px < source.width; ++px) {
				const uint32_t target_x = wrap_column(static_cast<int>(px) + shift, source.width);
				std::memcpy(&turned.rgb[(static_cast<size_t>(py) * source.width + target_x) * 3], pixel_at(source, px, py), 3 * sizeof(float));
			}
		}
		const uint32_t sun_column = wrap_column(static_cast<int>(sun_x) + shift, source.width);
		const Vec3 sun = uv_to_dir((static_cast<float>(sun_column) + 0.5f) / static_cast<float>(source.width), (static_cast<float>(sun_y) + 0.5f) / static_cast<float>(source.height));
		return { std::move(turned), sun };
	}

	// Clamps the sun disc to the brightest sky texel more than five degrees away.
	static void clamp_sun_disc(HdrImage& sky, Vec3 sun_direction) {
		NAB_ASSERT(sky.width > 0, "sky image width must be positive");
		NAB_ASSERT(sky.height > 0, "sky image height must be positive");

		const float cos_margin = std::cos(5.0f * kPi / 180.0f);
		float luminance_cap = 0.0f;
		for (uint32_t py = 0; py < sky.height; ++py) {
			for (uint32_t px = 0; px < sky.width; ++px) {
				const Vec3 direction = uv_to_dir((static_cast<float>(px) + 0.5f) / static_cast<float>(sky.width), (static_cast<float>(py) + 0.5f) / static_cast<float>(sky.height));
				const float cos_angle = direction.x * sun_direction.x + direction.y * sun_direction.y + direction.z * sun_direction.z;
				if (cos_angle < cos_margin) { luminance_cap = std::max(luminance_cap, luminance(pixel_at(sky, px, py))); }
			}
		}
		for (size_t i = 0; i < sky.rgb.size(); i += 3) {
			const float lum = luminance(&sky.rgb[i]);
			if (lum > luminance_cap) {
				const float scale = luminance_cap / lum;
				for (size_t channel = 0; channel < 3; ++channel) { sky.rgb[i + channel] *= scale; }
			}
		}
	}

	static HdrImage downsample_half(const HdrImage& input) {
		NAB_ASSERT(input.width > 0, "input width must be positive");
		NAB_ASSERT(input.height > 0, "input height must be positive");

		HdrImage output { std::max(input.width / 2, 1u), std::max(input.height / 2, 1u), { } };
		output.rgb.resize(static_cast<size_t>(output.width) * output.height * 3);
		for (uint32_t py = 0; py < output.height; ++py) {
			for (uint32_t px = 0; px < output.width; ++px) {
				for (uint32_t channel = 0; channel < 3; ++channel) {
					float sum = 0.0f;
					for (uint32_t dy = 0; dy < 2; ++dy) {
						for (uint32_t dx = 0; dx < 2; ++dx) {
							const uint32_t sample_x = std::min(2 * px + dx, input.width - 1);
							const uint32_t sample_y = std::min(2 * py + dy, input.height - 1);
							sum += pixel_at(input, sample_x, sample_y)[channel];
						}
					}
					output.rgb[(static_cast<size_t>(py) * output.width + px) * 3 + channel] = sum / 4.0f;
				}
			}
		}
		return output;
	}

	static std::vector<HdrImage> build_mip_pyramid(const HdrImage& base) {
		NAB_ASSERT(base.height > 0, "pyramid base height must be positive");

		std::vector<HdrImage> pyramid { base };
		while (pyramid.back().height > 1) { pyramid.push_back(downsample_half(pyramid.back())); }

		NAB_ASSERT(!pyramid.empty(), "mip pyramid must contain at least the base level");
		return pyramid;
	}

	/// Projects sky radiance onto the first nine spherical harmonics and convolves with the cosine lobe.
	static std::array<std::array<float, 4>, 9> compute_sh_irradiance(const std::vector<HdrImage>& pyramid) {
		NAB_ASSERT(!pyramid.empty(), "mip pyramid must not be empty");

		const HdrImage& level = pyramid[std::min<size_t>(4, pyramid.size() - 1)];
		double coefficients[9][3] = { };
		for (uint32_t py = 0; py < level.height; ++py) {
			const float theta = (static_cast<float>(py) + 0.5f) / static_cast<float>(level.height) * kPi;
			const float solid_angle = (2.0f * kPi / static_cast<float>(level.width)) * (kPi / static_cast<float>(level.height)) * std::sin(theta);
			for (uint32_t px = 0; px < level.width; ++px) {
				const Vec3 dir = uv_to_dir((static_cast<float>(px) + 0.5f) / static_cast<float>(level.width), (static_cast<float>(py) + 0.5f) / static_cast<float>(level.height));
				const float basis[9] = {
					0.282095f,
					0.488603f * dir.y,
					0.488603f * dir.z,
					0.488603f * dir.x,
					1.092548f * dir.x * dir.y,
					1.092548f * dir.y * dir.z,
					0.315392f * (3.0f * dir.z * dir.z - 1.0f),
					1.092548f * dir.x * dir.z,
					0.546274f * (dir.x * dir.x - dir.y * dir.y),
				};
				const float* radiance = pixel_at(level, px, py);
				for (int i = 0; i < 9; ++i) {
					for (int k = 0; k < 3; ++k) { coefficients[i][k] += static_cast<double>(radiance[k] * basis[i] * solid_angle); }
				}
			}
		}
		const float band_scale[9] = {
			kPi,
			2.0f * kPi / 3.0f,
			2.0f * kPi / 3.0f,
			2.0f * kPi / 3.0f,
			kPi / 4.0f,
			kPi / 4.0f,
			kPi / 4.0f,
			kPi / 4.0f,
			kPi / 4.0f,
		};
		std::array<std::array<float, 4>, 9> irradiance { };
		for (int i = 0; i < 9; ++i) {
			irradiance[i] = {
				static_cast<float>(coefficients[i][0] * band_scale[i]),
				static_cast<float>(coefficients[i][1] * band_scale[i]),
				static_cast<float>(coefficients[i][2] * band_scale[i]),
				0.0f,
			};
		}
		return irradiance;
	}

	// Bilinear sample wrapping in u and clamping in v.
	static Vec3 sample_bilinear(const HdrImage& image, float coord_u, float coord_v) {
		NAB_ASSERT(image.width > 0, "sampled image width must be positive");
		NAB_ASSERT(image.height > 0, "sampled image height must be positive");

		const float fx = coord_u * static_cast<float>(image.width) - 0.5f;
		const float fy = std::clamp(coord_v * static_cast<float>(image.height) - 0.5f, 0.0f, static_cast<float>(image.height) - 1.0f);
		const auto x0 = static_cast<int>(std::floor(fx));
		const auto y0 = static_cast<int>(std::floor(fy));
		const float tx = fx - static_cast<float>(x0);
		const float ty = fy - static_cast<float>(y0);
		const auto row0 = static_cast<uint32_t>(y0);
		const uint32_t row1 = std::min<uint32_t>(row0 + 1, image.height - 1);
		const float* sample00 = pixel_at(image, wrap_column(x0, image.width), row0);
		const float* sample10 = pixel_at(image, wrap_column(x0 + 1, image.width), row0);
		const float* sample01 = pixel_at(image, wrap_column(x0, image.width), row1);
		const float* sample11 = pixel_at(image, wrap_column(x0 + 1, image.width), row1);
		float result[3] = { };
		for (int k = 0; k < 3; ++k) {
			const float top = sample00[k] * (1.0f - tx) + sample10[k] * tx;
			const float bottom = sample01[k] * (1.0f - tx) + sample11[k] * tx;
			result[k] = top * (1.0f - ty) + bottom * ty;
		}
		return { result[0], result[1], result[2] };
	}

	static uint16_t float_to_half(float value) {
		const float clamped = std::clamp(value, -65504.0f, 65504.0f);
		const uint32_t bits = std::bit_cast<uint32_t>(clamped);
		const uint32_t sign = (bits >> 16) & 0x8000u;
		const int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
		const uint32_t mantissa = bits & 0x7fffffu;
		if (exponent <= 0) {
			return static_cast<uint16_t>(sign); // flush subnormals to zero
		}
		// Round to nearest; mantissa carry bumps the exponent as IEEE-754 requires.
		uint32_t half = sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
		if ((mantissa & 0x1000u) != 0) { ++half; }
		return static_cast<uint16_t>(half);
	}

	// Van der Corput radical inverse mirroring bits about the binary point.
	static float radical_inverse(uint32_t bits) {
		bits = (bits << 16u) | (bits >> 16u);
		bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
		bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
		bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
		bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
		return static_cast<float>(bits) * 2.3283064365386963e-10f;
	}

	// One GGX importance sample; everything here depends only on roughness, not on the texel.
	struct GgxSample {
		float hx = 0.0f; // half vector in tangent space
		float hy = 0.0f;
		float cos_theta = 0.0f;
		float mip_level = 0.0f;
	};

	static std::array<GgxSample, kGgxSamples> build_ggx_samples(const std::vector<HdrImage>& pyramid, float roughness) {
		NAB_ASSERT(!pyramid.empty(), "mip pyramid must not be empty");
		NAB_ASSERT(roughness > 0.0f, "roughness must be positive");

		const float alpha = roughness * roughness;
		const float texel_solid_angle = 4.0f * kPi / static_cast<float>(static_cast<size_t>(pyramid[0].width) * pyramid[0].height);
		std::array<GgxSample, kGgxSamples> samples { };
		for (uint32_t i = 0; i < kGgxSamples; ++i) {
			const float xi1 = (static_cast<float>(i) + 0.5f) / static_cast<float>(kGgxSamples);
			const float xi2 = radical_inverse(i);
			const float cos_theta = std::sqrt((1.0f - xi2) / (1.0f + (alpha * alpha - 1.0f) * xi2));
			const float sin_theta = std::sqrt(1.0f - cos_theta * cos_theta);
			const float phi = 2.0f * kPi * xi1;
			const float ggx_d = alpha * alpha / (kPi * std::pow(cos_theta * cos_theta * (alpha * alpha - 1.0f) + 1.0f, 2.0f));
			const float pdf = ggx_d / 4.0f; // D * nh / (4 vh), and vh = nh with v = n
			const float sample_solid_angle = 1.0f / (static_cast<float>(kGgxSamples) * pdf + 1e-6f);
			samples[i] = {
				.hx = sin_theta * std::cos(phi),
				.hy = sin_theta * std::sin(phi),
				.cos_theta = cos_theta,
				.mip_level = std::clamp(0.5f * std::log2(sample_solid_angle / texel_solid_angle) + 1.0f, 0.0f, static_cast<float>(pyramid.size() - 1)),
			};
		}
		return samples;
	}

	/// Computes GGX prefiltered radiance around normal for the samples' roughness under the n = v split-sum assumption.
	/// Reads each importance sample from the mip pyramid level covering its solid-angle footprint.
	static Vec3 prefilter_ggx(const std::vector<HdrImage>& pyramid, Vec3 normal, const std::array<GgxSample, kGgxSamples>& samples) {
		NAB_ASSERT(!pyramid.empty(), "mip pyramid must not be empty");

		const Vec3 up = std::abs(normal.y) < 0.999f ? Vec3 { 0.0f, 1.0f, 0.0f } : Vec3 { 1.0f, 0.0f, 0.0f };
		Vec3 tangent_x { up.y * normal.z - up.z * normal.y, up.z * normal.x - up.x * normal.z, up.x * normal.y - up.y * normal.x };
		const float tangent_length = std::sqrt(tangent_x.x * tangent_x.x + tangent_x.y * tangent_x.y + tangent_x.z * tangent_x.z);
		tangent_x = { tangent_x.x / tangent_length, tangent_x.y / tangent_length, tangent_x.z / tangent_length };
		const Vec3 tangent_y {
			normal.y * tangent_x.z - normal.z * tangent_x.y,
			normal.z * tangent_x.x - normal.x * tangent_x.z,
			normal.x * tangent_x.y - normal.y * tangent_x.x,
		};
		Vec3 sum { };
		float weight = 0.0f;
		for (const GgxSample& sample : samples) {
			const Vec3 half_vec {
				tangent_x.x * sample.hx + tangent_y.x * sample.hy + normal.x * sample.cos_theta,
				tangent_x.y * sample.hx + tangent_y.y * sample.hy + normal.y * sample.cos_theta,
				tangent_x.z * sample.hx + tangent_y.z * sample.hy + normal.z * sample.cos_theta,
			};
			const float n_dot_h = sample.cos_theta;
			const Vec3 light { 2.0f * n_dot_h * half_vec.x - normal.x, 2.0f * n_dot_h * half_vec.y - normal.y, 2.0f * n_dot_h * half_vec.z - normal.z };
			const float n_dot_l = light.x * normal.x + light.y * normal.y + light.z * normal.z;
			if (n_dot_l <= 0.0f) { continue; }
			const Uv sample_uv = dir_to_uv(light);
			const Vec3 radiance = sample_bilinear(pyramid[static_cast<size_t>(std::lround(sample.mip_level))], sample_uv.u, sample_uv.v);
			sum.x += radiance.x * n_dot_l;
			sum.y += radiance.y * n_dot_l;
			sum.z += radiance.z * n_dot_l;
			weight += n_dot_l;
		}
		if (weight <= 0.0f) { return { 0.0f, 0.0f, 0.0f }; }
		return { sum.x / weight, sum.y / weight, sum.z / weight };
	}

	static scene::Texture build_specular_texture(const HdrImage& base, const std::vector<HdrImage>& pyramid) {
		NAB_ASSERT(base.width > 0, "specular base width must be positive");
		NAB_ASSERT(base.height > 0, "specular base height must be positive");
		NAB_ASSERT(!pyramid.empty(), "mip pyramid must not be empty");

		scene::Texture texture;
		texture.width = base.width;
		texture.height = base.height;
		texture.vk_format = kVkFormatRgba16Sfloat;
		texture.levels.resize(kLevels);
		const uint16_t one_half = float_to_half(1.0f);
		for (uint32_t level = 0; level < kLevels; ++level) {
			const uint32_t level_width = std::max(base.width >> level, 1u);
			const uint32_t level_height = std::max(base.height >> level, 1u);
			std::vector<uint8_t>& level_bytes = texture.levels[level];
			level_bytes.resize(static_cast<size_t>(level_width) * level_height * 8);
			std::array<GgxSample, kGgxSamples> samples { };
			if (level > 0) { samples = build_ggx_samples(pyramid, static_cast<float>(level) / static_cast<float>(kLevels - 1)); }
			parallel_for(level_height, 16, [&](size_t row) {
				const auto py = static_cast<uint32_t>(row);
				for (uint32_t px = 0; px < level_width; ++px) {
					Vec3 radiance { };
					if (level == 0) {
						const float* source_rgb = pixel_at(base, px, py);
						radiance = { source_rgb[0], source_rgb[1], source_rgb[2] };
					} else {
						const Vec3 dir = uv_to_dir((static_cast<float>(px) + 0.5f) / static_cast<float>(level_width), (static_cast<float>(py) + 0.5f) / static_cast<float>(level_height));
						radiance = prefilter_ggx(pyramid, dir, samples);
					}
					const uint16_t texel[4] = {
						float_to_half(radiance.x),
						float_to_half(radiance.y),
						float_to_half(radiance.z),
						one_half,
					};
					const size_t byte_offset = (static_cast<size_t>(py) * level_width + px) * 8;
					std::memcpy(&level_bytes[byte_offset], texel, sizeof(texel));
				}
			});
		}

		NAB_ASSERT(texture.levels.size() == kLevels, "specular texture must populate kLevels mip levels");
		return texture;
	}

	static void validate_invariants(const Environment& env) {
		NAB_ASSERT(env.texture.width > 0, "environment texture width must be positive");
		NAB_ASSERT(env.texture.height > 0, "environment texture height must be positive");
		NAB_ASSERT(env.texture.vk_format == kVkFormatRgba16Sfloat, "environment texture must use RGBA16F format");
		NAB_ASSERT(env.texture.levels.size() == kLevels, "environment texture must contain kLevels mips");
		const float sun_length = std::sqrt(env.sun_towards[0] * env.sun_towards[0] + env.sun_towards[1] * env.sun_towards[1] + env.sun_towards[2] * env.sun_towards[2]);
		NAB_ASSERT(std::abs(sun_length - 1.0f) < 1e-3f, "sun_towards vector must be unit length");
	}

} // namespace nab::environment
