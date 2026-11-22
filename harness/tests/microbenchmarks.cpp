// Parsing, data and verification for the microbenchmarks other than drawcalls
#include <nab/tests/binding_changes.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/dispatch_chain.h>
#include <nab/tests/pipeline_create.h>
#include <nab/tests/postprocess.h>
#include <nab/tests/transfer.h>

#include "../src/verify.h"

#include <format>
#include <stdexcept>

namespace nab {

namespace {

VerifyResult compare_words(const std::vector<uint32_t>& got, const std::vector<uint32_t>& expected, const char* what) {
	if(got.size() != expected.size())
		return {false, std::format("{} has {} words, expected {}", what, got.size(), expected.size())};
	uint64_t wrong = 0;
	std::string first;
	for(size_t i = 0; i < got.size(); ++i)
		if(got[i] != expected[i] && wrong++ == 0)
			first = std::format("first at word {}: got {:08x}, expected {:08x}", i, got[i], expected[i]);
	if(wrong) return {false, std::format("{} of {} words of the {} wrong; {}", wrong, got.size(), what, first)};
	return {true, std::format("all {} words of the {} match", got.size(), what)};
}

VerifyResult compare_image(const Image& image, uint32_t width, uint32_t height, auto&& expected_at) {
	if(image.width != width || image.height != height)
		return {false, std::format("render target is {}x{}, expected {}x{}", image.width, image.height, width, height)};
	uint64_t wrong = 0;
	std::string first;
	for(uint32_t y = 0; y < height; ++y)
		for(uint32_t x = 0; x < width; ++x) {
			const uint8_t* p = &image.rgba[((size_t)y * width + x) * 4];
			uint32_t got = p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24);
			uint32_t want = expected_at(x, y);
			if(got != want && wrong++ == 0)
				first = std::format("first at ({}, {}): got {:08x}, expected {:08x}", x, y, got, want);
		}
	if(wrong) return {false, std::format("{} of {} pixels wrong; {}", wrong, (uint64_t)width * height, first)};
	return {true, std::format("all {} pixels match", (uint64_t)width * height)};
}

}  // namespace

// ---------------------------------------------------------------------------
// dispatch_chain
// ---------------------------------------------------------------------------

namespace dispatch_chain {

Config parse(const Params& params) {
	Config c;
	c.dispatches = (uint32_t)param_range(params, "dispatches", 100, 1, 1 << 16);
	c.dependent = param_choice(params, "variant", "dependent", {"dependent", "independent"}) == "dependent";
	return c;
}

}  // namespace dispatch_chain

VerifyResult verify_dispatch_chain(const Params& params, const Image& image) {
	auto c = dispatch_chain::parse(params);
	std::vector<uint32_t> expected(dispatch_chain::result_words(c));
	if(c.dependent) {
		for(uint32_t t = 0; t < dispatch_chain::kThreads; ++t) {
			uint32_t v = t;
			for(uint32_t i = 1; i < c.dispatches; ++i) v = v * 3u + i;
			expected[t] = v;
		}
	} else {
		for(uint32_t i = 0; i < expected.size(); ++i) expected[i] = hash32(i);
	}
	return compare_words(image_words(image), expected, "result buffer");
}

// ---------------------------------------------------------------------------
// binding_changes
// ---------------------------------------------------------------------------

namespace binding_changes {

Config parse(const Params& params) {
	Config c;
	// drawcalls::parse reads draws and target; its variant is not this test's
	Params grid = params;
	grid.values["variant"] = "native";
	c.grid = drawcalls::parse(grid);
	(void)params.get("draws", "");
	(void)params.get("target", "");
	c.variant = param_choice(params, "variant", "both", {"pipeline", "texture", "both"});
	c.distinct = (uint32_t)param_range(params, "distinct", 16, 1, 256);
	c.switch_pipeline = c.variant != "texture";
	c.switch_texture = c.variant != "pipeline";
	return c;
}

std::vector<uint32_t> make_texture(uint32_t texture) {
	return std::vector<uint32_t>(kTextureSize * kTextureSize, texture_color(texture) | 0xff000000u);
}

}  // namespace binding_changes

VerifyResult verify_binding_changes(const Params& params, const Image& image) {
	auto c = binding_changes::parse(params);
	const auto& g = c.grid;
	return compare_image(image, g.width, g.height, [&](uint32_t x, uint32_t y) {
		uint32_t object = (y / g.cell_px) * g.grid + (x / g.cell_px);
		if(object >= g.draws) return drawcalls::kClearColor;
		return drawcalls::color_of(object) ^ binding_changes::texture_color(binding_changes::texture_of(c, object))
			^ binding_changes::pipeline_color(binding_changes::pipeline_of(c, object));
	});
}

// ---------------------------------------------------------------------------
// create_destroy
// ---------------------------------------------------------------------------

namespace create_destroy {

Config parse(const Params& params) {
	Config c;
	c.texture = param_choice(params, "kind", "buffer", {"buffer", "texture"}) == "texture";
	c.count = (uint32_t)param_range(params, "count", 100, 1, 100000);
	c.bytes = (uint64_t)param_range(params, "bytes", 65536, 256, 1ll << 30);
	if(c.bytes % 256) throw std::invalid_argument("bytes must be a multiple of 256");
	c.edge = (uint32_t)param_range(params, "edge", 256, 1, 8192);
	if(c.texture) (void)params.get("bytes", ""); else (void)params.get("edge", "");
	return c;
}

std::vector<uint32_t> pattern(const Config& c) {
	size_t words = c.texture ? (size_t)c.edge * c.edge : c.bytes / 4;
	std::vector<uint32_t> out(words);
	for(size_t i = 0; i < words; ++i) out[i] = hash32((uint32_t)i ^ 0x5a5a0000u);
	return out;
}

}  // namespace create_destroy

VerifyResult verify_create_destroy(const Params& params, const Image& image) {
	auto c = create_destroy::parse(params);
	return compare_words(image_words(image), create_destroy::pattern(c), c.texture ? "texture" : "buffer");
}

// ---------------------------------------------------------------------------
// transfer
// ---------------------------------------------------------------------------

namespace transfer {

Config parse(const Params& params) {
	Config c;
	c.upload = param_choice(params, "direction", "upload", {"upload", "readback"}) == "upload";
	c.bytes = (uint64_t)param_range(params, "bytes", 1 << 20, 256, 1ll << 30);
	if(c.bytes % 256) throw std::invalid_argument("bytes must be a multiple of 256");
	return c;
}

std::vector<uint32_t> pattern(const Config& c) {
	std::vector<uint32_t> out(c.bytes / 4);
	for(size_t i = 0; i < out.size(); ++i) out[i] = hash32((uint32_t)i);
	return out;
}

}  // namespace transfer

VerifyResult verify_transfer(const Params& params, const Image& image) {
	auto c = transfer::parse(params);
	return compare_words(image_words(image), transfer::pattern(c), c.upload ? "GPU buffer" : "host array");
}

// ---------------------------------------------------------------------------
// postprocess
// ---------------------------------------------------------------------------

namespace postprocess {

Config parse(const Params& params) {
	Config c;
	c.passes = (uint32_t)param_range(params, "passes", 8, 1, 4096);
	c.width = c.height = (uint32_t)param_range(params, "target", 1024, 1, 8192);
	return c;
}

}  // namespace postprocess

VerifyResult verify_postprocess(const Params& params, const Image& image) {
	auto c = postprocess::parse(params);
	const uint32_t add = (c.passes - 1) & 0xffu;
	return compare_image(image, c.width, c.height, [&](uint32_t x, uint32_t y) {
		uint32_t p = postprocess::pattern(x, y), out = 0xff000000u;
		for(uint32_t ch = 0; ch < 3; ++ch) out |= ((((p >> (8 * ch)) & 0xffu) + add) & 0xffu) << (8 * ch);
		return out;
	});
}

// ---------------------------------------------------------------------------
// pipeline_create
// ---------------------------------------------------------------------------

namespace pipeline_create {

Config parse(const Params& params) {
	Config c;
	c.graphics = param_choice(params, "kind", "compute", {"compute", "graphics"}) == "graphics";
	c.cold = param_choice(params, "cache", "cold", {"cold", "warm"}) == "cold";
	return c;
}

}  // namespace pipeline_create

VerifyResult verify_pipeline_create(const Params& params, const Image& image) {
	auto c = pipeline_create::parse(params);
	if(c.graphics)
		return compare_image(image, pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge,
			[](uint32_t, uint32_t) { return pipeline_create::kGraphicsColor; });
	std::vector<uint32_t> expected(pipeline_create::kComputeWords);
	for(uint32_t t = 0; t < expected.size(); ++t) expected[t] = t * 2 + 1;
	return compare_words(image_words(image), expected, "compute output");
}

}  // namespace nab
