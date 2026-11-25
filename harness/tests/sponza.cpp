#include <nab/tests/sponza.h>

#include "verify.h"

#include <stb_image.h>

#include <cmath>
#include <filesystem>
#include <format>
#include <stdexcept>

namespace nab {
namespace sponza {

namespace {

struct V3 {
	float x, y, z;
};
V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V3 normalize(V3 a) {
	float l = std::sqrt(dot(a, a));
	return {a.x / l, a.y / l, a.z / l};
}

// Camera down the nave, a little above head height, and the sun high over the courtyard
constexpr V3 kEye = {-6.5f, 1.7f, -0.45f}, kTarget = {6.0f, 3.6f, 0.35f};
constexpr float kFovY = 1.0f;  // radians
constexpr float kNear = 0.1f, kFar = 60.0f;
constexpr V3 kSunTowards = {0.12f, 1.0f, 0.22f};

// Row r of the matrix taking world space to a view basis (right, up, forward) around `origin`
void basis_rows(V3 right, V3 up, V3 fwd, V3 origin, float rows[3][4]) {
	const V3 axes[3] = {right, up, fwd};
	for(int r = 0; r < 3; ++r) {
		rows[r][0] = axes[r].x, rows[r][1] = axes[r].y, rows[r][2] = axes[r].z;
		rows[r][3] = -dot(axes[r], origin);
	}
}

}  // namespace

Config parse(const Params& params) {
	Config c;
	c.height = (uint32_t)param_range(params, "height", 1080, 64, 4320);
	c.width = (c.height * 16 + 8) / 9;
	return c;
}

scene::Scene load() { return scene::load_gltf(scene::asset_dir() + "/sponza/Sponza.gltf"); }

FrameConstants frame_constants(const scene::Scene& s, const Config& c) {
	FrameConstants f{};
	// Camera: a perspective projection with z running 0 (near) to 1 (far) and +y up in clip space
	{
		V3 fwd = normalize(sub(kTarget, kEye));
		V3 right = normalize(cross({0, 1, 0}, fwd));
		V3 up = cross(fwd, right);
		float view[3][4];
		basis_rows(right, up, fwd, kEye, view);
		const float t = std::tan(kFovY * 0.5f), aspect = float(c.width) / float(c.height);
		const float a = kFar / (kFar - kNear), b = -kNear * kFar / (kFar - kNear);
		for(int k = 0; k < 4; ++k) {
			f.view_proj[0][k] = view[0][k] / (aspect * t);
			f.view_proj[1][k] = view[1][k] / t;
			f.view_proj[2][k] = view[2][k] * a + (k == 3 ? b : 0.0f);
			f.view_proj[3][k] = view[2][k];
		}
		f.camera_pos[0] = kEye.x, f.camera_pos[1] = kEye.y, f.camera_pos[2] = kEye.z, f.camera_pos[3] = 1;
	}
	// Sun: an orthographic projection fitted around the scene's bounds as seen from the sun
	{
		V3 towards = normalize(kSunTowards);
		V3 fwd = {-towards.x, -towards.y, -towards.z};
		V3 right = normalize(cross({0, 0, 1}, fwd));
		V3 up = cross(fwd, right);
		float view[3][4];
		basis_rows(right, up, fwd, {0, 0, 0}, view);
		float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
		for(int corner = 0; corner < 8; ++corner) {
			V3 p = {corner & 1 ? s.bmax[0] : s.bmin[0], corner & 2 ? s.bmax[1] : s.bmin[1], corner & 4 ? s.bmax[2] : s.bmin[2]};
			for(int r = 0; r < 3; ++r) {
				float v = view[r][0] * p.x + view[r][1] * p.y + view[r][2] * p.z + view[r][3];
				lo[r] = std::min(lo[r], v), hi[r] = std::max(hi[r], v);
			}
		}
		for(int r = 0; r < 3; ++r) {
			// x and y onto -1..1, depth onto 0..1
			const float scale = r < 2 ? 2.0f / (hi[r] - lo[r]) : 1.0f / (hi[r] - lo[r]);
			const float offset = r < 2 ? -(hi[r] + lo[r]) / (hi[r] - lo[r]) : -lo[r] / (hi[r] - lo[r]);
			for(int k = 0; k < 4; ++k) f.light_view_proj[r][k] = view[r][k] * scale + (k == 3 ? offset : 0.0f);
		}
		f.light_view_proj[3][3] = 1;
		f.sun_dir[0] = towards.x, f.sun_dir[1] = towards.y, f.sun_dir[2] = towards.z, f.sun_dir[3] = float(kShadowSize);
	}
	f.sun_color[0] = 9.0f, f.sun_color[1] = 8.4f, f.sun_color[2] = 7.4f;
	f.ambient[0] = 0.40f, f.ambient[1] = 0.44f, f.ambient[2] = 0.50f;
	return f;
}

}  // namespace sponza

namespace {

double psnr(const Image& a, const Image& b) {
	double sq = 0;
	const size_t pixels = (size_t)a.width * a.height;
	for(size_t i = 0; i < pixels; ++i)
		for(int ch = 0; ch < 3; ++ch) {
			double d = double(a.rgba[i * 4 + ch]) - double(b.rgba[i * 4 + ch]);
			sq += d * d;
		}
	const double mse = sq / (pixels * 3.0);
	return mse == 0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}

}  // namespace

// Same GPU, same shaders, same data: what differs between backends is only how each built its mip
// chains, which moves a few texels by a step or two
constexpr double kMinPsnrSameRun = 40.0;
// A reference rendered on another GPU: texture filtering and rounding differ in the last bits
constexpr double kMinPsnrCommitted = 28.0;

VerifyResult verify_raster_reference(const std::string& test, const Image& image, const Image* reference, uint32_t height) {
	// Something drawn at all: a mean brightness that is neither black nor blown out
	double sum = 0;
	for(size_t i = 0; i < image.rgba.size(); i += 4) sum += image.rgba[i] + image.rgba[i + 1] + image.rgba[i + 2];
	const double mean = sum / (image.rgba.size() / 4 * 3.0);
	if(mean < 8 || mean > 247) return {false, std::format("mean brightness {:.1f} of 255: nothing rendered", mean)};

	Image committed;
	double min_psnr = kMinPsnrSameRun;
	const char* against = "the reference backend's image";
	if(!reference) {
		const std::string path = std::format("{}/tests/reference/{}-{}.png", NAB_SOURCE_DIR, test, height);
		int w, h, n;
		stbi_uc* px = stbi_load(path.c_str(), &w, &h, &n, 4);
		if(!px) return {false, std::format("no --reference given and {} is missing", path)};
		committed = {(uint32_t)w, (uint32_t)h, std::vector<uint8_t>(px, px + (size_t)w * h * 4)};
		stbi_image_free(px);
		reference = &committed;
		min_psnr = kMinPsnrCommitted;
		against = "the committed reference";
	}
	if(reference->width != image.width || reference->height != image.height)
		return {false, std::format("{}x{}, but {} is {}x{}", image.width, image.height, against, reference->width, reference->height)};
	const double p = psnr(image, *reference);
	return {p >= min_psnr, std::format("PSNR {:.1f} dB against {} (needs {:.0f}); mean brightness {:.1f}", p, against, min_psnr, mean)};
}

VerifyResult verify_sponza(const Params& params, const Image& image, const Image* reference) {
	auto c = sponza::parse(params);
	return verify_raster_reference(sponza::kName, image, reference, c.height);
}

}  // namespace nab
