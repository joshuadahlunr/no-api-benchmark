#include <nab/tests/drawcalls.h>

#include "../src/verify.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace nab::drawcalls {

Config parse(const Params& params) {
	Config c;
	int64_t draws = params.get_int("draws", 10000);
	if(draws < 1 || draws > (1 << 24)) throw std::invalid_argument("draws must be in [1, 2^24]");
	c.draws = (uint32_t)draws;
	c.variant = params.get("variant", "push");
	if(c.variant != "push" && c.variant != "baseinstance" && c.variant != "indirect" && c.variant != "native")
		throw std::invalid_argument("unknown drawcalls variant '" + c.variant + "'");
	int64_t target = params.get_int("target", 1024);
	if(target < 1 || target > 8192) throw std::invalid_argument("target must be in [1, 8192]");

	c.grid = (uint32_t)std::ceil(std::sqrt((double)c.draws));
	while((uint64_t)c.grid * c.grid < c.draws) ++c.grid;  // guard against sqrt rounding down
	c.cell_px = std::max<uint32_t>(1, (uint32_t)target / c.grid);
	c.width = c.height = c.grid * c.cell_px;
	return c;
}

uint32_t color_of(uint32_t object) {
	// lowbias32 (Chris Wellons): well mixed, so neighbouring cells never share a color by accident
	uint32_t x = object + 0x9e3779b9u;
	x ^= x >> 16; x *= 0x7feb352du;
	x ^= x >> 15; x *= 0x846ca68bu;
	x ^= x >> 16;
	return (x & 0x00ffffffu) | 0xff000000u;
}

std::vector<Object> make_objects(const Config& c) {
	std::vector<Object> objects(c.draws);
	const float sx = 2.0f * (float)c.cell_px / (float)c.width;
	const float sy = 2.0f * (float)c.cell_px / (float)c.height;
	for(uint32_t i = 0; i < c.draws; ++i) {
		uint32_t col = i % c.grid, row = i / c.grid;
		auto& o = objects[i];
		o.rect[0] = -1.0f + sx * (float)col;
		o.rect[1] = 1.0f - sy * (float)(row + 1);  // Y up: row 0 is the top row
		o.rect[2] = sx;
		o.rect[3] = sy;
		o.color[0] = color_of(i);
		o.color[1] = o.color[2] = o.color[3] = 0;
	}
	return objects;
}

std::vector<float> make_vertices(const Config& c) {
	static constexpr float quad[kVerticesPerDraw * 2] = {0, 0, 1, 0, 0, 1, 1, 1};
	std::vector<float> v((size_t)c.draws * kVerticesPerDraw * 2);
	for(size_t i = 0; i < c.draws; ++i)
		std::copy(std::begin(quad), std::end(quad), v.begin() + i * std::size(quad));
	return v;
}

std::vector<uint32_t> make_indices() {
	return {0, 1, 2, 2, 1, 3};
}

std::vector<DrawIndexedIndirect> make_indirect(const Config& c) {
	std::vector<DrawIndexedIndirect> cmds(c.draws);
	for(uint32_t i = 0; i < c.draws; ++i)
		cmds[i] = {kIndicesPerDraw, 1, 0, (int32_t)(i * kVerticesPerDraw), i};
	return cmds;
}

}  // namespace nab::drawcalls

namespace nab {

VerifyResult verify_drawcalls(const Params& params, const Image& image) {
	auto c = drawcalls::parse(params);
	if(image.width != c.width || image.height != c.height)
		return {false, std::format("render target is {}x{}, expected {}x{}", image.width, image.height, c.width, c.height)};

	uint64_t mismatches = 0;
	std::string first;
	for(uint32_t y = 0; y < c.height; ++y)
		for(uint32_t x = 0; x < c.width; ++x) {
			uint32_t object = (y / c.cell_px) * c.grid + (x / c.cell_px);
			uint32_t expected = object < c.draws ? drawcalls::color_of(object) : drawcalls::kClearColor;
			const uint8_t* p = &image.rgba[((size_t)y * c.width + x) * 4];
			uint32_t got = p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24);
			if(got != expected) {
				if(mismatches++ == 0)
					first = std::format("first at ({}, {}): got {:08x}, expected {:08x}", x, y, got, expected);
			}
		}
	if(mismatches)
		return {false, std::format("{} of {} pixels wrong; {}", mismatches, (uint64_t)c.width * c.height, first)};
	return {true, std::format("all {} pixels match", (uint64_t)c.width * c.height)};
}

}  // namespace nab
