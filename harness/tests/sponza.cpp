#include <nab/tests/bistro.h>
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
constexpr View kSponzaView{.eye = {-6.5f, 1.7f, -0.45f}, .target = {6.0f, 3.6f, 0.35f}, .fov_y = 1.0f, .near = 0.1f, .far = 60.0f,
	.sun_towards = {0.12f, 1.0f, 0.22f}, .shadow_size = 2048};

// Camera across the square from the bistro's terrace, at eye height; the sun over the street behind it
constexpr View kBistroView{.eye = {-20.0f, 3.0f, -5.0f}, .target = {10.0f, 4.0f, 0.0f}, .fov_y = 1.0f, .near = 0.1f, .far = 250.0f,
	.sun_towards = {-0.45f, 0.75f, -0.35f}, .fog_density = 0.004f, .ao_radius = 1.0f, .shadow_size = 4096, .shadow_distance = 45.0f,
	.emissive_strength = 6.0f};

V3 v3(const float (&a)[3]) { return {a[0], a[1], a[2]}; }

// A clear day's sky lights a horizontal surface with about a third of what the sun does
constexpr float kSkyShareOfSun = 0.35f;

// The inverse of a 4x4 matrix of rows, by cofactors
void invert(const float m[4][4], float out[4][4]) {
	float a[16], inv[16];
	for(int i = 0; i < 16; ++i) a[i] = m[i / 4][i % 4];
	inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
	inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
	inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
	inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
	inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
	inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
	inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
	inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
	inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
	inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
	inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
	inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
	inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
	inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
	inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
	inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];
	const float det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
	for(int i = 0; i < 16; ++i) out[i / 4][i % 4] = inv[i] / det;
}

// Row r of the matrix taking world space to a view basis (right, up, forward) around `origin`
void basis_rows(V3 right, V3 up, V3 fwd, V3 origin, float rows[3][4]) {
	const V3 axes[3] = {right, up, fwd};
	for(int r = 0; r < 3; ++r) {
		rows[r][0] = axes[r].x, rows[r][1] = axes[r].y, rows[r][2] = axes[r].z;
		rows[r][3] = -dot(axes[r], origin);
	}
}

}  // namespace

Config parse(const Params& params, RasterScene which) {
	Config c;
	c.height = (uint32_t)param_range(params, "height", 1080, 64, 4320);
	c.width = (c.height * 16 + 8) / 9;
	c.shadow_size = (which == RasterScene::bistro ? kBistroView : kSponzaView).shadow_size;
	c.samples = (uint32_t)std::stoul(param_choice(params, "samples", "4", {"1", "4"}));
	return c;
}

Loaded load(RasterScene which, const Config& c) {
	const bool bistro = which == RasterScene::bistro;
	const View& view = bistro ? kBistroView : kSponzaView;
	Loaded out{scene::load_gltf(scene::asset_dir() + (bistro ? "/bistro/BistroExterior.gltf" : "/sponza/Sponza.gltf")), {}, {}};
	// Bistro's normal maps are DirectX's way up, whatever glTF says; measured by which reading of green
	// leaves the slopes curl free (integrable), on its cobblestone, concrete and sign maps
	if(bistro)
		for(auto& m: out.scene.materials)
			if(m.normal_texture != scene::kDefaultNormal) m.flags |= scene::kNormalGreenDown;
	for(auto& m: out.scene.materials)
		for(float& e: m.emissive) e *= view.emissive_strength;
	auto sky = environment::load({view.sun_towards[0], view.sun_towards[1], view.sun_towards[2]});
	out.constants = frame_constants(out.scene, c, view, sky);
	out.sky = std::move(sky.texture);
	return out;
}

FrameConstants frame_constants(const scene::Scene& s, const Config& c, const View& v, const environment::Environment& sky) {
	const V3 kEye = v3(v.eye), kTarget = v3(v.target), kSunTowards = v3(v.sun_towards);
	// The sky in the same units as the sun: what it delivers to an upward facing surface is a fixed share of what the sun does
	float sky_scale;
	{
		auto luma = [](const float* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; };
		float up[3];
		for(int k = 0; k < 3; ++k) up[k] = sky.sh[0][k] * 0.282095f + sky.sh[1][k] * 0.488603f + sky.sh[6][k] * 0.315392f * -1.0f + sky.sh[8][k] * 0.546274f * -1.0f;
		const V3 sun = normalize(kSunTowards);
		sky_scale = kSkyShareOfSun * luma(v.sun_color) * std::max(sun.y, 0.1f) / std::max(luma(up), 1e-6f) * v.sky_intensity;
	}
	const float kFovY = v.fov_y, kNear = v.near, kFar = v.far;
	FrameConstants f{};
	// Camera: a perspective projection with z running 0 (near) to 1 (far) and +y up in clip space
	{
		// glTF is right handed: right is forward x up (up x forward, used until 2026-11-27, mirrored the image)
		V3 fwd = normalize(sub(kTarget, kEye));
		V3 right = normalize(cross(fwd, {0, 1, 0}));
		V3 up = cross(right, fwd);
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
		for(int r = 0; r < 3; ++r)
			for(int k = 0; k < 4; ++k) f.view[r][k] = view[r][k];
		f.view[3][3] = 1;
		invert(f.view_proj, f.inv_view_proj);
		f.projection[0] = aspect * t, f.projection[1] = t, f.projection[2] = kNear, f.projection[3] = kFar;
		// The fog takes the sky's color looking level along the view: its irradiance there, over pi
		const V3 level = normalize({fwd.x, 0, fwd.z});
		const float basis[9] = {0.282095f, 0.488603f * level.y, 0.488603f * level.z, 0.488603f * level.x, 1.092548f * level.x * level.y,
			1.092548f * level.y * level.z, 0.315392f * (3 * level.z * level.z - 1), 1.092548f * level.x * level.z, 0.546274f * (level.x * level.x - level.y * level.y)};
		for(int k = 0; k < 3; ++k) {
			float e = 0;
			for(int i = 0; i < 9; ++i) e += sky.sh[i][k] * basis[i];
			f.ambient[k] = std::max(e, 0.0f) / 3.14159265f * sky_scale;
		}
	}
	// Sun: an orthographic projection as seen from the sun. Across the sun's rays it covers what the
	// camera sees out to shadow_distance (the whole scene when that is 0), but no more of it than the
	// scene fills; along them, the whole scene, so a caster outside the view still shadows into it.
	{
		V3 towards = normalize(kSunTowards);
		V3 fwd = {-towards.x, -towards.y, -towards.z};
		V3 right = normalize(cross(fwd, {0, 0, 1}));
		V3 up = cross(right, fwd);
		float view[3][4];
		basis_rows(right, up, fwd, {0, 0, 0}, view);
		auto to_light = [&](V3 p, int r) { return view[r][0] * p.x + view[r][1] * p.y + view[r][2] * p.z + view[r][3]; };
		float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
		for(int corner = 0; corner < 8; ++corner) {
			V3 p = {corner & 1 ? s.bmax[0] : s.bmin[0], corner & 2 ? s.bmax[1] : s.bmin[1], corner & 4 ? s.bmax[2] : s.bmin[2]};
			for(int r = 0; r < 3; ++r) lo[r] = std::min(lo[r], to_light(p, r)), hi[r] = std::max(hi[r], to_light(p, r));
		}
		if(v.shadow_distance > 0) {
			V3 cfwd = normalize(sub(kTarget, kEye));
			V3 cright = normalize(cross(cfwd, {0, 1, 0}));
			V3 cup = cross(cright, cfwd);
			const float t = std::tan(kFovY * 0.5f), aspect = float(c.width) / float(c.height);
			float vlo[2] = {1e30f, 1e30f}, vhi[2] = {-1e30f, -1e30f};
			for(int corner = 0; corner < 8; ++corner) {
				const float d = corner & 4 ? v.shadow_distance : kNear;
				const float sx = (corner & 1 ? 1.0f : -1.0f) * d * t * aspect, sy = (corner & 2 ? 1.0f : -1.0f) * d * t;
				V3 p = {kEye.x + cfwd.x * d + cright.x * sx + cup.x * sy, kEye.y + cfwd.y * d + cright.y * sx + cup.y * sy,
					kEye.z + cfwd.z * d + cright.z * sx + cup.z * sy};
				for(int r = 0; r < 2; ++r) vlo[r] = std::min(vlo[r], to_light(p, r)), vhi[r] = std::max(vhi[r], to_light(p, r));
			}
			for(int r = 0; r < 2; ++r) lo[r] = std::max(lo[r], vlo[r]), hi[r] = std::min(hi[r], vhi[r]);
		}
		for(int r = 0; r < 3; ++r) {
			// x and y onto -1..1, depth onto 0..1
			const float scale = r < 2 ? 2.0f / (hi[r] - lo[r]) : 1.0f / (hi[r] - lo[r]);
			const float offset = r < 2 ? -(hi[r] + lo[r]) / (hi[r] - lo[r]) : -lo[r] / (hi[r] - lo[r]);
			for(int k = 0; k < 4; ++k) f.light_view_proj[r][k] = view[r][k] * scale + (k == 3 ? offset : 0.0f);
		}
		f.light_view_proj[3][3] = 1;
		f.sun_dir[0] = towards.x, f.sun_dir[1] = towards.y, f.sun_dir[2] = towards.z, f.sun_dir[3] = float(c.shadow_size);
		// Biases in world units, so they don't grow with the scene: the depth one as a fraction of the
		// map's depth range, and the offset along the normal a texel and a half wide
		f.sun_color[3] = v.shadow_bias / (hi[2] - lo[2]);
		f.ambient[3] = 1.5f * std::max(hi[0] - lo[0], hi[1] - lo[1]) / float(c.shadow_size);
	}
	for(int k = 0; k < 3; ++k) f.sun_color[k] = v.sun_color[k];
	for(int i = 0; i < 9; ++i)
		for(int k = 0; k < 4; ++k) f.sh[i][k] = sky.sh[i][k];
	f.lighting[0] = v.exposure, f.lighting[1] = sky_scale, f.lighting[2] = std::cos(0.0047f * 2), f.lighting[3] = v.fog_density;  // the sun's disc a little larger than the real one's 0.27 degrees
	f.effects[0] = v.bloom_strength, f.effects[1] = v.ao_radius, f.effects[2] = v.ao_strength, f.effects[3] = float(environment::kLevels - 1);
	return f;
}

}  // namespace sponza

namespace bistro {

Variant parse_variant(const Params& params) {
	return param_choice(params, "variant", "gpu", {"gpu", "cpu"}) == "cpu" ? Variant::cpu : Variant::gpu;
}

std::vector<CullDraw> cull_draws(const scene::Scene& s) {
	std::vector<CullDraw> out(s.draws.size());
	for(uint32_t i = 0; i < s.draws.size(); ++i) {
		const auto& d = s.draws[i];
		const bool masked = i >= s.opaque_draws;
		out[i] = {{d.bmin[0], d.bmin[1], d.bmin[2]}, d.index_count, {d.bmax[0], d.bmax[1], d.bmax[2]}, d.first_index, d.vertex_offset,
			d.material, masked ? i - s.opaque_draws : i, masked ? 1u : 0u};
	}
	return out;
}

namespace {

bool inside(const float rows[4][4], const std::array<float, 3>& bmin, const std::array<float, 3>& bmax) {
	float planes[6][4];
	for(int k = 0; k < 4; ++k) {
		planes[0][k] = rows[3][k] + rows[0][k], planes[1][k] = rows[3][k] - rows[0][k];
		planes[2][k] = rows[3][k] + rows[1][k], planes[3][k] = rows[3][k] - rows[1][k];
		planes[4][k] = rows[2][k], planes[5][k] = rows[3][k] - rows[2][k];
	}
	for(auto& p: planes) {
		float d = p[3];
		for(int k = 0; k < 3; ++k) d += p[k] * (p[k] >= 0 ? bmax[k] : bmin[k]);
		if(d < 0) return false;
	}
	return true;
}

}  // namespace

void cull_cpu(const sponza::FrameConstants& f, const std::vector<scene::Draw>& draws, std::vector<uint32_t>& shadow, std::vector<uint32_t>& main) {
	shadow.clear();
	main.clear();
	for(uint32_t i = 0; i < draws.size(); ++i) {
		if(inside(f.light_view_proj, draws[i].bmin, draws[i].bmax)) shadow.push_back(i);
		if(inside(f.view_proj, draws[i].bmin, draws[i].bmax)) main.push_back(i);
	}
}

}  // namespace bistro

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

VerifyResult verify_raster_reference(const std::string& test, const Image& image, const Image* reference, uint32_t height, uint32_t samples) {
	// Something drawn at all: a mean brightness that is neither black nor blown out
	double sum = 0;
	for(size_t i = 0; i < image.rgba.size(); i += 4) sum += image.rgba[i] + image.rgba[i + 1] + image.rgba[i + 2];
	const double mean = sum / (image.rgba.size() / 4 * 3.0);
	if(mean < 8 || mean > 247) return {false, std::format("mean brightness {:.1f} of 255: nothing rendered", mean)};

	Image committed;
	double min_psnr = kMinPsnrSameRun;
	const char* against = "the reference backend's image";
	if(!reference) {
		// 4x MSAA's has no suffix; others are named for their sample count
		const std::string path = samples == 4 ? std::format("{}/tests/reference/{}-{}.png", NAB_SOURCE_DIR, test, height)
			: std::format("{}/tests/reference/{}-{}-{}x.png", NAB_SOURCE_DIR, test, height, samples);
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
	return verify_raster_reference(sponza::kName, image, reference, c.height, c.samples);
}

VerifyResult verify_bistro(const Params& params, const Image& image, const Image* reference) {
	auto c = sponza::parse(params);
	return verify_raster_reference(bistro::kName, image, reference, c.height, c.samples);
}

}  // namespace nab
