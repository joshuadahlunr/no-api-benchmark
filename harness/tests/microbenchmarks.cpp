// Parsing, data, and verification for microbenchmarks other than drawcalls.

#include <nab/tests/binding_changes.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/dispatch_chain.h>
#include <nab/tests/pipeline_create.h>
#include <nab/tests/postprocess.h>
#include <nab/tests/transfer.h>

#include "verify.h"

#include <format>
#include <stdexcept>

namespace nab {

	static VerifyResult compare_words(const std::vector<uint32_t>& actual, const std::vector<uint32_t>& expected, const char* label);
	template <typename ExpectedAt> static VerifyResult compare_image(const Image& image, uint32_t width, uint32_t height, ExpectedAt&& expected_at);

	// --- dispatch_chain ---

	namespace dispatch_chain {

		Config parse(const Params& params) {
			Config config;
			config.dispatches = static_cast<uint32_t>(param_range(params, "dispatches", 100, 1, 1 << 16));
			config.dependent = param_choice(params, "variant", "dependent", { "dependent", "independent" }) == "dependent";

			NAB_ASSERT(config.dispatches > 0, "dispatch count must be positive");
			return config;
		}

	} // namespace dispatch_chain

	VerifyResult verify_dispatch_chain(const Params& params, const Image& image) {
		const dispatch_chain::Config config = dispatch_chain::parse(params);
		std::vector<uint32_t> expected(dispatch_chain::result_words(config));
		NAB_ASSERT(!expected.empty(), "dispatch chain expected output must not be empty");
		if (config.dependent) {
			for (uint32_t thread = 0; thread < dispatch_chain::kThreads; ++thread) {
				uint32_t value = thread;
				for (uint32_t i = 1; i < config.dispatches; ++i) { value = value * 3u + i; }
				expected[thread] = value;
			}
		} else {
			for (uint32_t i = 0; i < expected.size(); ++i) { expected[i] = hash32(i); }
		}
		return compare_words(image_words(image), expected, "result buffer");
	}

	// --- binding_changes ---

	namespace binding_changes {

		Config parse(const Params& params) {
			Config config;
			// Forward draws and target to drawcalls::parse while ignoring its variant.
			Params grid_params = params;
			grid_params.values["variant"] = "native";
			config.grid = drawcalls::parse(grid_params);
			(void)params.get("draws", "");
			(void)params.get("target", "");
			config.variant = param_choice(params, "variant", "both", { "pipeline", "texture", "both" });
			config.distinct = static_cast<uint32_t>(param_range(params, "distinct", 16, 1, 256));
			config.switch_pipeline = config.variant != "texture";
			config.switch_texture = config.variant != "pipeline";

			NAB_ASSERT(config.distinct > 0, "distinct resource count must be positive");
			NAB_ASSERT(config.switch_pipeline || config.switch_texture, "at least one binding dimension must vary");
			return config;
		}

		std::vector<uint32_t> make_texture(uint32_t texture) {
			const uint32_t texel = texture_color(texture) | 0xff000000u;
			std::vector<uint32_t> texels(kTextureSize * kTextureSize, texel);

			NAB_ASSERT(texels.size() == kTextureSize * kTextureSize, "solid texture must fill kTextureSize squared texels");
			NAB_ASSERT((texel >> 24) == 0xffu, "solid texture alpha must be opaque");
			return texels;
		}

	} // namespace binding_changes

	VerifyResult verify_binding_changes(const Params& params, const Image& image) {
		const binding_changes::Config config = binding_changes::parse(params);
		const drawcalls::Config& grid = config.grid;
		NAB_ASSERT(grid.cell_px > 0, "grid cell edge must be positive");
		return compare_image(image, grid.width, grid.height, [&](uint32_t x, uint32_t y) {
			const uint32_t object = (y / grid.cell_px) * grid.grid + (x / grid.cell_px);
			if (object >= grid.draws) { return drawcalls::kClearColor; }
			return drawcalls::color_of(object) ^ binding_changes::texture_color(binding_changes::texture_of(config, object)) ^ binding_changes::pipeline_color(binding_changes::pipeline_of(config, object));
		});
	}

	// --- create_destroy ---

	namespace create_destroy {

		Config parse(const Params& params) {
			Config config;
			config.texture = param_choice(params, "kind", "buffer", { "buffer", "texture" }) == "texture";
			config.count = static_cast<uint32_t>(param_range(params, "count", 100, 1, 100000));
			config.bytes = static_cast<uint64_t>(param_range(params, "bytes", 65536, 256, 1ll << 30));
			if (config.bytes % 256 != 0) { throw std::invalid_argument("bytes must be a multiple of 256"); }
			config.edge = static_cast<uint32_t>(param_range(params, "edge", 256, 1, 8192));

			NAB_ASSERT(config.count > 0, "resource count must be positive");
			NAB_ASSERT(config.bytes % 256 == 0, "buffer byte size must be a multiple of 256");
			NAB_ASSERT(config.edge > 0, "texture edge must be positive");
			return config;
		}

		std::vector<uint32_t> pattern(const Config& config) {
			NAB_ASSERT(config.bytes % 4 == 0, "buffer byte size must be word-aligned");
			NAB_ASSERT(config.edge > 0, "texture edge must be positive");

			const size_t words = config.texture ? static_cast<size_t>(config.edge) * config.edge : config.bytes / 4;
			std::vector<uint32_t> values(words);
			for (size_t i = 0; i < words; ++i) { values[i] = hash32(static_cast<uint32_t>(i) ^ 0x5a5a0000u); }

			NAB_ASSERT(!values.empty(), "verification pattern must not be empty");
			return values;
		}

	} // namespace create_destroy

	VerifyResult verify_create_destroy(const Params& params, const Image& image) {
		const create_destroy::Config config = create_destroy::parse(params);
		const char* label = config.texture ? "texture" : "buffer";
		return compare_words(image_words(image), create_destroy::pattern(config), label);
	}

	// --- transfer ---

	namespace transfer {

		Config parse(const Params& params) {
			Config config;
			config.upload = param_choice(params, "direction", "upload", { "upload", "readback" }) == "upload";
			config.bytes = static_cast<uint64_t>(param_range(params, "bytes", 1 << 20, 256, 1ll << 30));
			if (config.bytes % 256 != 0) { throw std::invalid_argument("bytes must be a multiple of 256"); }

			NAB_ASSERT(config.bytes >= 256, "transfer byte count must be at least 256");
			NAB_ASSERT(config.bytes % 256 == 0, "transfer byte count must be a multiple of 256");
			return config;
		}

		std::vector<uint32_t> pattern(const Config& config) {
			NAB_ASSERT(config.bytes > 0, "transfer byte count must be positive");
			NAB_ASSERT(config.bytes % 4 == 0, "transfer byte count must be word-aligned");

			std::vector<uint32_t> values(config.bytes / 4);
			for (size_t i = 0; i < values.size(); ++i) { values[i] = hash32(static_cast<uint32_t>(i)); }

			NAB_ASSERT(values.size() * 4 == config.bytes, "pattern word size must equal transfer byte count");
			return values;
		}

	} // namespace transfer

	VerifyResult verify_transfer(const Params& params, const Image& image) {
		const transfer::Config config = transfer::parse(params);
		const char* label = config.upload ? "GPU buffer" : "host array";
		return compare_words(image_words(image), transfer::pattern(config), label);
	}

	// --- postprocess ---

	namespace postprocess {

		Config parse(const Params& params) {
			Config config;
			config.passes = static_cast<uint32_t>(param_range(params, "passes", 8, 1, 4096));
			config.width = static_cast<uint32_t>(param_range(params, "target", 1024, 1, 8192));
			config.height = config.width;

			NAB_ASSERT(config.passes > 0, "postprocess pass count must be positive");
			NAB_ASSERT(config.width > 0, "postprocess target dimension must be positive");
			return config;
		}

	} // namespace postprocess

	VerifyResult verify_postprocess(const Params& params, const Image& image) {
		const postprocess::Config config = postprocess::parse(params);
		NAB_ASSERT(config.passes > 0, "postprocess pass count must be positive");
		const uint32_t increment = (config.passes - 1) & 0xffu;
		return compare_image(image, config.width, config.height, [&](uint32_t x, uint32_t y) {
			const uint32_t base_pixel = postprocess::pattern(x, y);
			uint32_t expected_pixel = 0xff000000u;
			for (uint32_t channel = 0; channel < 3; ++channel) {
				const uint32_t component = (((base_pixel >> (8 * channel)) & 0xffu) + increment) & 0xffu;
				expected_pixel |= component << (8 * channel);
			}
			return expected_pixel;
		});
	}

	// --- pipeline_create ---

	namespace pipeline_create {

		Config parse(const Params& params) {
			Config config;
			config.graphics = param_choice(params, "kind", "compute", { "compute", "graphics" }) == "graphics";
			config.cold = param_choice(params, "cache", "cold", { "cold", "warm" }) == "cold";
			return config;
		}

	} // namespace pipeline_create

	VerifyResult verify_pipeline_create(const Params& params, const Image& image) {
		const pipeline_create::Config config = pipeline_create::parse(params);
		if (config.graphics) {
			return compare_image(image, pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge, [](uint32_t, uint32_t) { return pipeline_create::kGraphicsColor; });
		}
		std::vector<uint32_t> expected(pipeline_create::kComputeWords);
		for (uint32_t thread = 0; thread < expected.size(); ++thread) { expected[thread] = thread * 2 + 1; }
		return compare_words(image_words(image), expected, "compute output");
	}

	// --- helpers ---

	static VerifyResult compare_words(const std::vector<uint32_t>& actual, const std::vector<uint32_t>& expected, const char* label) {
		NAB_ASSERT(label != nullptr, "comparison label must not be null");

		if (actual.size() != expected.size()) { return { false, std::format("{} has {} words, expected {}", label, actual.size(), expected.size()) }; }
		uint64_t mismatches = 0;
		std::string first_mismatch;
		for (size_t i = 0; i < actual.size(); ++i) {
			if (actual[i] != expected[i]) {
				if (mismatches == 0) { first_mismatch = std::format("first at word {}: got {:08x}, expected {:08x}", i, actual[i], expected[i]); }
				++mismatches;
			}
		}
		if (mismatches > 0) { return { false, std::format("{} of {} words of the {} wrong; {}", mismatches, actual.size(), label, first_mismatch) }; }
		return { true, std::format("all {} words of the {} match", actual.size(), label) };
	}

	template <typename ExpectedAt> static VerifyResult compare_image(const Image& image, uint32_t width, uint32_t height, ExpectedAt&& expected_at) {
		NAB_ASSERT(width > 0, "expected image width must be positive");
		NAB_ASSERT(height > 0, "expected image height must be positive");

		if (image.width != width || image.height != height) { return { false, std::format("render target is {}x{}, expected {}x{}", image.width, image.height, width, height) }; }
		NAB_ASSERT(image.rgba.size() == static_cast<size_t>(width) * height * 4, "RGBA byte buffer must match render target dimensions");
		uint64_t mismatches = 0;
		std::string first_mismatch;
		for (uint32_t py = 0; py < height; ++py) {
			for (uint32_t px = 0; px < width; ++px) {
				const uint8_t* pixel = &image.rgba[(static_cast<size_t>(py) * width + px) * 4];
				const uint32_t actual = static_cast<uint32_t>(pixel[0]) | (static_cast<uint32_t>(pixel[1]) << 8) | (static_cast<uint32_t>(pixel[2]) << 16) | (static_cast<uint32_t>(pixel[3]) << 24);
				const uint32_t expected = expected_at(px, py);
				if (actual != expected) {
					if (mismatches == 0) { first_mismatch = std::format("first at ({}, {}): got {:08x}, expected {:08x}", px, py, actual, expected); }
					++mismatches;
				}
			}
		}
		const uint64_t total_pixels = static_cast<uint64_t>(width) * height;
		if (mismatches > 0) { return { false, std::format("{} of {} pixels wrong; {}", mismatches, total_pixels, first_mismatch) }; }
		return { true, std::format("all {} pixels match", total_pixels) };
	}

} // namespace nab
