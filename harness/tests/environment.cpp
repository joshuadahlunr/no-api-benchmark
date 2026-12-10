#include <nab/environment.h>

#include <stb_image.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <thread>
#include <vector>

namespace nab::environment {

namespace {

constexpr float kPi = 3.14159265358979f;
constexpr const char* kFile = "/sky/kloofendal_48d_partly_cloudy_puresky_2k.hdr";
constexpr uint32_t kSamples = 64;  // GGX samples per prefiltered texel

struct Image {
	uint32_t width = 0, height = 0;
	std::vector<float> rgb;  // rows top (+y) down
	const float* at(uint32_t x, uint32_t y) const { return &rgb[((size_t)y * width + x) * 3]; }
};

struct V3 {
	float x, y, z;
};

// The inverse of dir_to_uv in scene_common.slang
V3 uv_to_dir(float u, float v) {
	const float phi = (u - 0.5f) * 2 * kPi, theta = v * kPi;
	return {std::sin(theta) * std::sin(phi), std::cos(theta), -std::sin(theta) * std::cos(phi)};
}

void dir_to_uv(V3 d, float& u, float& v) {
	u = std::atan2(d.x, -d.z) / (2 * kPi) + 0.5f;
	v = std::acos(std::clamp(d.y, -1.0f, 1.0f)) / kPi;
}

float luminance(const float* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }

Image half_size(const Image& in) {
	Image out{std::max(in.width / 2, 1u), std::max(in.height / 2, 1u), {}};
	out.rgb.resize((size_t)out.width * out.height * 3);
	for(uint32_t y = 0; y < out.height; ++y)
		for(uint32_t x = 0; x < out.width; ++x)
			for(int c = 0; c < 3; ++c) {
				float sum = 0;
				for(uint32_t dy = 0; dy < 2; ++dy)
					for(uint32_t dx = 0; dx < 2; ++dx) sum += in.at(std::min(2 * x + dx, in.width - 1), std::min(2 * y + dy, in.height - 1))[c];
				out.rgb[((size_t)y * out.width + x) * 3 + c] = sum / 4;
			}
	return out;
}

// Bilinear, wrapping in u and clamped in v
void sample(const Image& img, float u, float v, float* out) {
	const float fx = u * img.width - 0.5f, fy = std::clamp(v * img.height - 0.5f, 0.0f, img.height - 1.0f);
	const int x0 = (int)std::floor(fx), y0 = (int)std::floor(fy);
	const float tx = fx - x0, ty = fy - y0;
	auto wrap = [&](int x) { return (uint32_t)(((x % (int)img.width) + (int)img.width) % (int)img.width); };
	const uint32_t y1 = std::min<uint32_t>(y0 + 1, img.height - 1);
	const float *a = img.at(wrap(x0), y0), *b = img.at(wrap(x0 + 1), y0), *c = img.at(wrap(x0), y1), *d = img.at(wrap(x0 + 1), y1);
	for(int k = 0; k < 3; ++k) out[k] = (a[k] * (1 - tx) + b[k] * tx) * (1 - ty) + (c[k] * (1 - tx) + d[k] * tx) * ty;
}

uint16_t to_half(float f) {
	f = std::clamp(f, -65504.0f, 65504.0f);
	const uint32_t bits = std::bit_cast<uint32_t>(f);
	const uint32_t sign = (bits >> 16) & 0x8000u;
	const int exponent = int((bits >> 23) & 0xff) - 127 + 15;
	uint32_t mantissa = bits & 0x7fffffu;
	if(exponent <= 0) return (uint16_t)sign;  // flushed: nothing the sky holds is that small and still matters
	// Rounded to nearest; a carry out of the mantissa bumps the exponent, which is what it should do
	uint32_t half = sign | (uint32_t(exponent) << 10) | (mantissa >> 13);
	if(mantissa & 0x1000u) ++half;
	return (uint16_t)half;
}

template<typename F>
void parallel_rows(uint32_t rows, F&& row) {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
	for(uint32_t y = 0; y < rows; ++y) row(y);
#else
	const uint32_t workers = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
	if(workers <= 1) {
		for(uint32_t y = 0; y < rows; ++y) row(y);
		return;
	}
	std::vector<std::thread> threads;
	for(uint32_t w = 0; w < workers; ++w)
		threads.emplace_back([&, w] {
			for(uint32_t y = w; y < rows; y += workers) row(y);
		});
	for(auto& t: threads) t.join();
#endif
}

// The Van der Corput sequence: i's bits mirrored about the binary point
float radical_inverse(uint32_t b) {
	b = (b << 16u) | (b >> 16u);
	b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
	b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
	b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
	b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
	return float(b) * 2.3283064365386963e-10f;
}

// The GGX prefiltered radiance around n for roughness r, importance sampling with n = v (the split
// sum's assumption) and reading each sample from the pyramid level its footprint covers
void prefilter(const std::vector<Image>& pyramid, V3 n, float roughness, float* out) {
	const float a = roughness * roughness;
	const V3 up = std::abs(n.y) < 0.999f ? V3{0, 1, 0} : V3{1, 0, 0};
	V3 tx{up.y * n.z - up.z * n.y, up.z * n.x - up.x * n.z, up.x * n.y - up.y * n.x};
	const float tl = std::sqrt(tx.x * tx.x + tx.y * tx.y + tx.z * tx.z);
	tx = {tx.x / tl, tx.y / tl, tx.z / tl};
	const V3 ty{n.y * tx.z - n.z * tx.y, n.z * tx.x - n.x * tx.z, n.x * tx.y - n.y * tx.x};
	const float texel_solid_angle = 4 * kPi / float((size_t)pyramid[0].width * pyramid[0].height);
	float sum[3] = {}, weight = 0;
	for(uint32_t i = 0; i < kSamples; ++i) {
		const float e1 = (i + 0.5f) / kSamples, e2 = radical_inverse(i);
		const float cos_theta = std::sqrt((1 - e2) / (1 + (a * a - 1) * e2)), sin_theta = std::sqrt(1 - cos_theta * cos_theta);
		const float phi = 2 * kPi * e1;
		const float hx = sin_theta * std::cos(phi), hy = sin_theta * std::sin(phi);
		const V3 h{tx.x * hx + ty.x * hy + n.x * cos_theta, tx.y * hx + ty.y * hy + n.y * cos_theta, tx.z * hx + ty.z * hy + n.z * cos_theta};
		const float nh = cos_theta;
		const V3 l{2 * nh * h.x - n.x, 2 * nh * h.y - n.y, 2 * nh * h.z - n.z};
		const float nl = l.x * n.x + l.y * n.y + l.z * n.z;
		if(nl <= 0) continue;
		const float d = a * a / (kPi * std::pow(nh * nh * (a * a - 1) + 1, 2.0f));
		const float pdf = d / 4;  // D * nh / (4 vh), and vh = nh with v = n
		const float sample_solid_angle = 1 / (kSamples * pdf + 1e-6f);
		const float level = std::clamp(0.5f * std::log2(sample_solid_angle / texel_solid_angle) + 1, 0.0f, float(pyramid.size() - 1));
		float u, v, c[3];
		dir_to_uv(l, u, v);
		sample(pyramid[(size_t)std::lround(level)], u, v, c);
		for(int k = 0; k < 3; ++k) sum[k] += c[k] * nl;
		weight += nl;
	}
	for(int k = 0; k < 3; ++k) out[k] = weight > 0 ? sum[k] / weight : 0;
}

}  // namespace

Environment load(const std::array<float, 3>& sun_azimuth_towards) {
	const std::string path = scene::asset_dir() + kFile;
	if(!std::filesystem::exists(path)) throw std::runtime_error(std::format("{} is missing; run assets/fetch.py sky to download it", path));
	int w, h, n;
	float* pixels = stbi_loadf(path.c_str(), &w, &h, &n, 3);
	if(!pixels) throw std::runtime_error(std::format("cannot decode {}: {}", path, stbi_failure_reason()));
	Image source{(uint32_t)w, (uint32_t)h, std::vector<float>(pixels, pixels + (size_t)w * h * 3)};
	stbi_image_free(pixels);

	// The sun: the brightest texel
	uint32_t sun_x = 0, sun_y = 0;
	float brightest = -1;
	for(uint32_t y = 0; y < source.height; ++y)
		for(uint32_t x = 0; x < source.width; ++x)
			if(float l = luminance(source.at(x, y)); l > brightest) brightest = l, sun_x = x, sun_y = y;

	// Turned so it lies at the asked for azimuth: a whole number of columns
	float want_u, want_v;
	dir_to_uv({sun_azimuth_towards[0], 0, sun_azimuth_towards[2]}, want_u, want_v);
	const int shift = (int)std::lround(want_u * source.width - (sun_x + 0.5f));
	Image turned{source.width, source.height, std::vector<float>(source.rgb.size())};
	for(uint32_t y = 0; y < source.height; ++y)
		for(uint32_t x = 0; x < source.width; ++x) {
			const uint32_t to = (uint32_t)((((int)x + shift) % (int)source.width + (int)source.width) % (int)source.width);
			std::memcpy(&turned.rgb[((size_t)y * source.width + to) * 3], source.at(x, y), 3 * sizeof(float));
		}
	Environment env;
	const uint32_t sun_column = (uint32_t)((((int)sun_x + shift) % (int)source.width + (int)source.width) % (int)source.width);
	const V3 sun = uv_to_dir((sun_column + 0.5f) / source.width, (sun_y + 0.5f) / source.height);
	env.sun_towards = {sun.x, sun.y, sun.z};

	// The sun out: no texel brighter than the brightest sky a few degrees off it
	float cap = 0;
	for(uint32_t y = 0; y < turned.height; ++y)
		for(uint32_t x = 0; x < turned.width; ++x) {
			const V3 d = uv_to_dir((x + 0.5f) / turned.width, (y + 0.5f) / turned.height);
			if(d.x * sun.x + d.y * sun.y + d.z * sun.z < std::cos(5.0f * kPi / 180)) cap = std::max(cap, luminance(turned.at(x, y)));
		}
	for(size_t i = 0; i < turned.rgb.size(); i += 3)
		if(float l = luminance(&turned.rgb[i]); l > cap)
			for(int k = 0; k < 3; ++k) turned.rgb[i + k] *= cap / l;

	std::vector<Image> pyramid{turned};
	while(pyramid.back().height > 1) pyramid.push_back(half_size(pyramid.back()));

	// Irradiance: the radiance projected onto the first 9 spherical harmonics, then convolved with
	// the cosine lobe (pi, 2pi/3, pi/4 per band)
	{
		const Image& small = pyramid[std::min<size_t>(4, pyramid.size() - 1)];
		double coefficients[9][3] = {};
		for(uint32_t y = 0; y < small.height; ++y) {
			const float theta = (y + 0.5f) / small.height * kPi;
			const float solid_angle = (2 * kPi / small.width) * (kPi / small.height) * std::sin(theta);
			for(uint32_t x = 0; x < small.width; ++x) {
				const V3 d = uv_to_dir((x + 0.5f) / small.width, (y + 0.5f) / small.height);
				const float basis[9] = {0.282095f, 0.488603f * d.y, 0.488603f * d.z, 0.488603f * d.x, 1.092548f * d.x * d.y,
					1.092548f * d.y * d.z, 0.315392f * (3 * d.z * d.z - 1), 1.092548f * d.x * d.z, 0.546274f * (d.x * d.x - d.y * d.y)};
				for(int i = 0; i < 9; ++i)
					for(int k = 0; k < 3; ++k) coefficients[i][k] += small.at(x, y)[k] * basis[i] * solid_angle;
			}
		}
		const float band[9] = {kPi, 2 * kPi / 3, 2 * kPi / 3, 2 * kPi / 3, kPi / 4, kPi / 4, kPi / 4, kPi / 4, kPi / 4};
		for(int i = 0; i < 9; ++i) env.sh[i] = {float(coefficients[i][0] * band[i]), float(coefficients[i][1] * band[i]), float(coefficients[i][2] * band[i]), 0};
	}

	// The specular chain, RGBA16F
	env.texture.width = turned.width;
	env.texture.height = turned.height;
	env.texture.vk_format = 97;  // VK_FORMAT_R16G16B16A16_SFLOAT
	env.texture.levels.resize(kLevels);
	for(uint32_t level = 0; level < kLevels; ++level) {
		const uint32_t lw = std::max(turned.width >> level, 1u), lh = std::max(turned.height >> level, 1u);
		auto& out = env.texture.levels[level];
		out.resize((size_t)lw * lh * 8);
		auto* halves = reinterpret_cast<uint16_t*>(out.data());
		const float roughness = float(level) / (kLevels - 1);
		parallel_rows(lh, [&](uint32_t y) {
			for(uint32_t x = 0; x < lw; ++x) {
				float c[3];
				if(level == 0) std::memcpy(c, turned.at(x, y), sizeof c);
				else prefilter(pyramid, uv_to_dir((x + 0.5f) / lw, (y + 0.5f) / lh), roughness, c);
				uint16_t* texel = halves + ((size_t)y * lw + x) * 4;
				for(int k = 0; k < 3; ++k) texel[k] = to_half(c[k]);
				texel[3] = to_half(1.0f);
			}
		});
	}
	return env;
}

}  // namespace nab::environment
