#include <nab/tests/drawcalls.h>

#include "verify.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace nab::drawcalls {

	static void validate_invariants(const Config& config);

	Config parse(const Params& params) {
		Config config;
		const int64_t draws = params.get_int("draws", 10000);
		if (draws < 1 || draws > (1 << 24)) { throw std::invalid_argument("draws must be in [1, 2^24]"); }
		config.draws = static_cast<uint32_t>(draws);
		config.variant = params.get("variant", "push");
		if (config.variant != "push" && config.variant != "baseinstance" && config.variant != "indirect" && config.variant != "native") { throw std::invalid_argument("unknown drawcalls variant '" + config.variant + "'"); }
		const int64_t target = params.get_int("target", 1024);
		if (target < 1 || target > 8192) { throw std::invalid_argument("target must be in [1, 8192]"); }

		config.grid = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(config.draws))));
		while (static_cast<uint64_t>(config.grid) * config.grid < config.draws) {
			++config.grid; // guard against sqrt rounding down
		}
		config.cell_px = std::max<uint32_t>(1, static_cast<uint32_t>(target) / config.grid);
		config.width = config.grid * config.cell_px;
		config.height = config.width;

		validate_invariants(config);
		return config;
	}

	uint32_t color_of(uint32_t object) {
		// Well-mixed lowbias32 hash (Chris Wellons) prevents neighboring cells from colliding.
		uint32_t value = object + 0x9e3779b9u;
		value ^= value >> 16;
		value *= 0x7feb352du;
		value ^= value >> 15;
		value *= 0x846ca68bu;
		value ^= value >> 16;
		const uint32_t rgba = (value & 0x00ffffffu) | 0xff000000u;

		NAB_ASSERT((rgba >> 24) == 0xffu, "object color alpha channel must be opaque");
		return rgba;
	}

	std::vector<Object> make_objects(const Config& config) {
		validate_invariants(config);

		std::vector<Object> objects(config.draws);
		const float scale_x = 2.0f * static_cast<float>(config.cell_px) / static_cast<float>(config.width);
		const float scale_y = 2.0f * static_cast<float>(config.cell_px) / static_cast<float>(config.height);
		for (uint32_t i = 0; i < config.draws; ++i) {
			const uint32_t column = i % config.grid;
			const uint32_t row = i / config.grid;
			Object& entry = objects[i];
			entry.rect[0] = -1.0f + scale_x * static_cast<float>(column);
			entry.rect[1] = 1.0f - scale_y * static_cast<float>(row + 1); // Y up: row 0 is the top row
			entry.rect[2] = scale_x;
			entry.rect[3] = scale_y;
			entry.color[0] = color_of(i);
			entry.color[1] = 0;
			entry.color[2] = 0;
			entry.color[3] = 0;
		}

		NAB_ASSERT(objects.size() == config.draws, "object count must equal draw count");
		return objects;
	}

	std::vector<float> make_vertices(const Config& config) {
		validate_invariants(config);

		static constexpr float kQuad[kVerticesPerDraw * 2] = { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f };
		std::vector<float> vertices(static_cast<size_t>(config.draws) * kVerticesPerDraw * 2);
		for (size_t i = 0; i < config.draws; ++i) {
			const auto offset = static_cast<std::ptrdiff_t>(i * std::size(kQuad));
			std::copy(std::begin(kQuad), std::end(kQuad), vertices.begin() + offset);
		}

		NAB_ASSERT(vertices.size() == static_cast<size_t>(config.draws) * kVerticesPerDraw * 2, "vertex float count must match draws times quad vertices");
		return vertices;
	}

	std::vector<uint32_t> make_indices() {
		const std::vector<uint32_t> indices = { 0, 1, 2, 2, 1, 3 };

		NAB_ASSERT(indices.size() == kIndicesPerDraw, "quad index count must match kIndicesPerDraw");
		return indices;
	}

	std::vector<DrawIndexedIndirect> make_indirect(const Config& config) {
		validate_invariants(config);

		std::vector<DrawIndexedIndirect> commands(config.draws);
		for (uint32_t i = 0; i < config.draws; ++i) { commands[i] = { kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * kVerticesPerDraw), i }; }

		NAB_ASSERT(commands.size() == config.draws, "indirect command count must equal draw count");
		return commands;
	}

	// --- helpers ---

	static void validate_invariants(const Config& config) {
		NAB_ASSERT(config.draws > 0, "draw count must be positive");
		NAB_ASSERT(config.grid > 0, "grid dimension must be positive");
		NAB_ASSERT(static_cast<uint64_t>(config.grid) * config.grid >= config.draws, "grid cells must cover every draw");
		NAB_ASSERT(config.cell_px > 0, "cell pixel edge must be positive");
		NAB_ASSERT(config.width == config.grid * config.cell_px, "target width must equal grid times cell edge");
		NAB_ASSERT(config.height == config.width, "target image must be square");
	}

} // namespace nab::drawcalls

namespace nab {

	VerifyResult verify_drawcalls(const Params& params, const Image& image) {
		const drawcalls::Config config = drawcalls::parse(params);
		if (image.width != config.width || image.height != config.height) { return { false, std::format("render target is {}x{}, expected {}x{}", image.width, image.height, config.width, config.height) }; }
		NAB_ASSERT(image.rgba.size() == static_cast<size_t>(config.width) * config.height * 4, "RGBA byte buffer must match render target dimensions");

		uint64_t mismatches = 0;
		std::string first_mismatch;
		for (uint32_t py = 0; py < config.height; ++py) {
			for (uint32_t px = 0; px < config.width; ++px) {
				const uint32_t object = (py / config.cell_px) * config.grid + (px / config.cell_px);
				const uint32_t expected = object < config.draws ? drawcalls::color_of(object) : drawcalls::kClearColor;
				const uint8_t* pixel = &image.rgba[(static_cast<size_t>(py) * config.width + px) * 4];
				const uint32_t actual = static_cast<uint32_t>(pixel[0]) | (static_cast<uint32_t>(pixel[1]) << 8) | (static_cast<uint32_t>(pixel[2]) << 16) | (static_cast<uint32_t>(pixel[3]) << 24);
				if (actual != expected) {
					if (mismatches == 0) { first_mismatch = std::format("first at ({}, {}): got {:08x}, expected {:08x}", px, py, actual, expected); }
					++mismatches;
				}
			}
		}
		const uint64_t total_pixels = static_cast<uint64_t>(config.width) * config.height;
		if (mismatches > 0) { return { false, std::format("{} of {} pixels wrong; {}", mismatches, total_pixels, first_mismatch) }; }
		return { true, std::format("all {} pixels match", total_pixels) };
	}

} // namespace nab
