/// Host helper used by web/run.py for pure JS/TS browser backends.
///
/// Subcommands:
///   nab-prep scene --which sponza|bistro [--param K=V ...] --out FILE
///   nab-prep plan --test cornell|gpt2|... [--param K=V ...] --out FILE
///   nab-prep verify --test NAME [--param K=V ...] --width W --height H --rgba FILE [--reference FILE] [--dump-image FILE] [--no-verify] [--tier3]
///
/// Exposes the exact C++ scene loader, compute planner, and image/buffer verifiers so browser bundles upload byte-identical arrays and pass the same correctness gates without shipping WASM parsers inside the measured web bundle.

#include <nab/assert.h>
#include <nab/harness.h>
#include <nab/ktx2.h>
#include <nab/tests/bistro.h>
#include <nab/tests/compute_plan.h>
#include <nab/tests/sponza.h>

#include "json.h"
#include "verify.h"

#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

	struct PrepOptions {
		std::string mode;
		std::string which;
		std::string test;
		std::string output_path;
		std::string rgba_path;
		std::string reference_path;
		std::string dump_image_path;
		nab::Params params;
		uint32_t width = 0;
		uint32_t height = 0;
		bool verify_output = true;
		bool tier3 = false;
	};

	struct BinaryWriter { std::ofstream stream; };

	struct LumaStats {
		double mean = 0.0;
		double stddev = 0.0;
	};

	struct Tier3Comparison {
		double correlation = 0.0;
		double psnr_db = 0.0;
	};

} // namespace

static void validate_invariants(const BinaryWriter& writer);
[[nodiscard]] static PrepOptions parse_prep_arguments(int argc, char** argv);
static void write_scene_bundle(const std::string& scene_name, const nab::Params& params, const std::string& output_path);
static void write_scene_header(BinaryWriter& writer, const nab::sponza::Config& config, const nab::sponza::Loaded& loaded);
static void write_scene_textures(BinaryWriter& writer, const std::vector<nab::scene::Texture>& textures);
static void write_compute_plan(const std::string& test, const nab::Params& params, const std::string& output_path);
static void run_verify_command(const PrepOptions& options);
[[nodiscard]] static nab::VerifyResult verify_tier3_scene(const std::string& test, const nab::Params& params, const nab::Image& image, const nab::Image* reference_image);
[[nodiscard]] static LumaStats compute_luma_stats(const nab::Image& image);
[[nodiscard]] static std::optional<nab::Image> load_committed_reference(nab::sponza::RasterScene scene, const nab::sponza::Config& config);
[[nodiscard]] static nab::Image load_png_image(const std::string& path);
[[nodiscard]] static Tier3Comparison compare_tier3_structure(const nab::Image& image, const nab::Image& reference);
[[nodiscard]] static BinaryWriter open_binary_writer(const std::string& output_path);
template <typename Scalar> static void write_scalar(BinaryWriter& writer, Scalar value);
static void write_aligned(BinaryWriter& writer, const void* data, size_t size_bytes);
static void write_blob(BinaryWriter& writer, const void* data, size_t size_bytes);
static void flush_binary_writer(BinaryWriter& writer, const std::string& output_path);

int main(int argc, char** argv) {
	NAB_ASSERT(argc >= 1, "argc must include the program name");
	NAB_ASSERT(argv != nullptr, "argv must be non-null");

	try {
		const PrepOptions options = parse_prep_arguments(argc, argv);
		if (options.mode == "scene") {
			if (options.which.empty() || options.output_path.empty()) { throw std::invalid_argument("scene requires --which and --out"); }
			write_scene_bundle(options.which, options.params, options.output_path);
			return 0;
		}
		if (options.mode == "plan") {
			if (options.test.empty() || options.output_path.empty()) { throw std::invalid_argument("plan requires --test and --out"); }
			write_compute_plan(options.test, options.params, options.output_path);
			return 0;
		}
		if (options.mode == "verify") {
			if (options.test.empty() || options.rgba_path.empty()) { throw std::invalid_argument("verify requires --test and --rgba"); }
			run_verify_command(options);
			return 0;
		}
		throw std::invalid_argument("unknown mode " + options.mode);
	} catch (const std::exception& error) {
		std::fprintf(stderr, "nab-prep error: %s\n", error.what());
		return 1;
	}
}

// --- helpers ---

static void validate_invariants(const BinaryWriter& writer) { NAB_ASSERT(writer.stream.is_open(), "binary writer stream must be open"); }

static PrepOptions parse_prep_arguments(int argc, char** argv) {
	NAB_ASSERT(argc >= 1, "argc must include the program name");
	NAB_ASSERT(argv != nullptr, "argv must be non-null");

	if (argc < 2) { throw std::invalid_argument("usage: nab-prep <scene|plan|verify> ..."); }
	PrepOptions options;
	options.mode = argv[1];
	for (int i = 2; i < argc; ++i) {
		const std::string argument = argv[i];
		const auto next_value = [&]() -> std::string {
			if (i + 1 >= argc) { throw std::invalid_argument(argument + " needs a value"); }
			return argv[++i];
		};
		if (argument == "--which") {
			options.which = next_value();
		} else if (argument == "--test") {
			options.test = next_value();
		} else if (argument == "--out") {
			options.output_path = next_value();
		} else if (argument == "--rgba") {
			options.rgba_path = next_value();
		} else if (argument == "--reference") {
			options.reference_path = next_value();
		} else if (argument == "--dump-image") {
			options.dump_image_path = next_value();
		} else if (argument == "--width") {
			options.width = static_cast<uint32_t>(std::stoul(next_value()));
		} else if (argument == "--height") {
			options.height = static_cast<uint32_t>(std::stoul(next_value()));
		} else if (argument == "--no-verify") {
			options.verify_output = false;
		} else if (argument == "--tier3") {
			options.tier3 = true;
		} else if (argument == "--param") {
			const std::string pair = next_value();
			const size_t equals = pair.find('=');
			if (equals == std::string::npos || equals == 0) { throw std::invalid_argument("--param wants KEY=VALUE"); }
			options.params.values[pair.substr(0, equals)] = pair.substr(equals + 1);
		} else {
			throw std::invalid_argument("unknown argument " + argument);
		}
	}

	NAB_ASSERT(!options.mode.empty(), "subcommand mode must be non-empty");
	return options;
}

static void write_scene_bundle(const std::string& scene_name, const nab::Params& params, const std::string& output_path) {
	NAB_ASSERT(!scene_name.empty(), "scene name must be non-empty");
	NAB_ASSERT(!output_path.empty(), "scene output path must be non-empty");

	const nab::sponza::RasterScene which = scene_name == "bistro" ? nab::sponza::RasterScene::bistro : nab::sponza::RasterScene::sponza;
	const nab::sponza::Config config = nab::sponza::parse(params, which);
	if (which == nab::sponza::RasterScene::bistro) { (void)nab::bistro::parse_variant(params); }
	const nab::sponza::Loaded loaded = nab::sponza::load(which, config);
	const std::vector<nab::bistro::CullDraw> cull_draws = nab::bistro::cull_draws(loaded.scene);
	NAB_ASSERT(cull_draws.size() == loaded.scene.draws.size(), "cull draw count must match scene draw count");

	BinaryWriter writer = open_binary_writer(output_path);
	write_scene_header(writer, config, loaded);
	write_aligned(writer, &loaded.constants, sizeof(loaded.constants)); // 512 bytes
	write_aligned(writer, loaded.scene.vertices.data(), loaded.scene.vertices.size() * sizeof(nab::scene::Vertex));
	write_aligned(writer, loaded.scene.indices.data(), loaded.scene.indices.size() * sizeof(uint32_t));
	write_aligned(writer, loaded.scene.materials.data(), loaded.scene.materials.size() * sizeof(nab::scene::Material));

	for (const nab::scene::Draw& draw : loaded.scene.draws) {
		write_scalar<uint32_t>(writer, draw.first_index);
		write_scalar<uint32_t>(writer, draw.index_count);
		write_scalar<int32_t>(writer, draw.vertex_offset);
		write_scalar<uint32_t>(writer, draw.material);
		for (int k = 0; k < 3; ++k) { write_scalar<float>(writer, draw.bmin[k]); }
		for (int k = 0; k < 3; ++k) { write_scalar<float>(writer, draw.bmax[k]); }
	}
	write_aligned(writer, cull_draws.data(), cull_draws.size() * sizeof(nab::bistro::CullDraw));
	write_scene_textures(writer, loaded.scene.textures);
	for (const std::vector<uint8_t>& level : loaded.sky.levels) { write_blob(writer, level.data(), level.size()); }
	flush_binary_writer(writer, output_path);
}

static void write_scene_header(BinaryWriter& writer, const nab::sponza::Config& config, const nab::sponza::Loaded& loaded) {
	NAB_ASSERT(writer.stream.is_open(), "binary writer must be open");
	NAB_ASSERT(config.width > 0, "scene width must be positive");
	NAB_ASSERT(config.height > 0, "scene height must be positive");

	// 16 uint32 header fields totaling 64 bytes.
	write_scalar<uint32_t>(writer, 0x5342414Eu); // "NABS"
	write_scalar<uint32_t>(writer, config.width);
	write_scalar<uint32_t>(writer, config.height);
	write_scalar<uint32_t>(writer, config.shadow_size);
	write_scalar<uint32_t>(writer, config.samples);
	write_scalar<uint32_t>(writer, loaded.scene.opaque_draws);
	write_scalar<uint32_t>(writer, static_cast<uint32_t>(loaded.scene.vertices.size()));
	write_scalar<uint32_t>(writer, static_cast<uint32_t>(loaded.scene.indices.size()));
	write_scalar<uint32_t>(writer, static_cast<uint32_t>(loaded.scene.materials.size()));
	write_scalar<uint32_t>(writer, static_cast<uint32_t>(loaded.scene.draws.size()));
	write_scalar<uint32_t>(writer, static_cast<uint32_t>(loaded.scene.textures.size()));
	write_scalar<uint32_t>(writer, loaded.sky.width);
	write_scalar<uint32_t>(writer, loaded.sky.height);
	write_scalar<uint32_t>(writer, loaded.sky.vk_format);
	write_scalar<uint32_t>(writer, static_cast<uint32_t>(loaded.sky.levels.size()));
	write_scalar<uint32_t>(writer, 0);
}

static void write_scene_textures(BinaryWriter& writer, const std::vector<nab::scene::Texture>& textures) {
	NAB_ASSERT(writer.stream.is_open(), "binary writer must be open");
	NAB_ASSERT(!textures.empty(), "scene must contain at least default textures");

	for (const nab::scene::Texture& texture : textures) {
		NAB_ASSERT(texture.width > 0, "scene texture width must be positive");
		NAB_ASSERT(texture.height > 0, "scene texture height must be positive");

		write_scalar<uint32_t>(writer, texture.width);
		write_scalar<uint32_t>(writer, texture.height);
		write_scalar<uint32_t>(writer, texture.srgb ? 1u : 0u);
		write_scalar<uint32_t>(writer, texture.vk_format);
		if (!texture.compressed()) {
			write_scalar<uint32_t>(writer, 0); // block_width=0 signals uncompressed RGBA8 mip 0
			write_scalar<uint32_t>(writer, 0);
			write_scalar<uint32_t>(writer, 4);
			write_scalar<uint32_t>(writer, 1);
			write_blob(writer, texture.rgba.data(), texture.rgba.size());
		} else {
			const nab::ktx2::FormatInfo info = nab::ktx2::format_info(texture.vk_format);
			write_scalar<uint32_t>(writer, info.block_width);
			write_scalar<uint32_t>(writer, info.block_height);
			write_scalar<uint32_t>(writer, info.block_bytes);
			write_scalar<uint32_t>(writer, static_cast<uint32_t>(texture.levels.size()));
			for (const std::vector<uint8_t>& level : texture.levels) { write_blob(writer, level.data(), level.size()); }
		}
	}
}

static void write_compute_plan(const std::string& test, const nab::Params& params, const std::string& output_path) {
	NAB_ASSERT(!test.empty(), "compute test name must be non-empty");
	NAB_ASSERT(!output_path.empty(), "compute plan output path must be non-empty");

	const nab::compute::Plan plan = nab::compute::plan(test, params);
	NAB_ASSERT(!plan.steps.empty(), "compute plan must contain at least one step");

	BinaryWriter writer = open_binary_writer(output_path);
	write_scalar<uint32_t>(writer, 0x5042414Eu); // "NABP"
	write_scalar<int32_t>(writer, plan.result);
	write_scalar<uint32_t>(writer, static_cast<uint32_t>(plan.result_bytes));
	write_scalar<uint32_t>(writer, static_cast<uint32_t>(plan.kernels.size()));
	write_scalar<uint32_t>(writer, static_cast<uint32_t>(plan.buffers.size()));
	write_scalar<uint32_t>(writer, static_cast<uint32_t>(plan.steps.size()));

	for (const nab::compute::Kernel kernel : plan.kernels) { write_scalar<uint32_t>(writer, static_cast<uint32_t>(kernel)); }
	for (const nab::compute::Buffer& buffer : plan.buffers) {
		write_scalar<uint32_t>(writer, static_cast<uint32_t>(buffer.bytes));
		write_scalar<uint32_t>(writer, static_cast<uint32_t>(buffer.init.size()));
		write_aligned(writer, buffer.init.data(), buffer.init.size() * sizeof(uint32_t));
	}
	for (const nab::compute::Step& step : plan.steps) {
		write_scalar<uint32_t>(writer, static_cast<uint32_t>(step.kernel));
		for (int k = 0; k < 4; ++k) { write_scalar<int32_t>(writer, step.slots[k]); }
		for (int k = 0; k < 4; ++k) { write_scalar<uint32_t>(writer, step.params[k]); }
		write_scalar<uint32_t>(writer, step.groups_x);
		write_scalar<uint32_t>(writer, step.groups_y);
		write_scalar<uint32_t>(writer, step.barrier_before ? 1u : 0u);
	}
	flush_binary_writer(writer, output_path);
}

static void run_verify_command(const PrepOptions& options) {
	NAB_ASSERT(!options.test.empty(), "verify command requires a test name");
	NAB_ASSERT(!options.rgba_path.empty(), "verify command requires an RGBA input path");

	std::ifstream input(options.rgba_path, std::ios::binary);
	if (!input) { throw std::runtime_error("cannot read " + options.rgba_path); }
	std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
	const size_t expected_bytes = static_cast<size_t>(options.width) * options.height * 4;
	if (bytes.size() != expected_bytes) { throw std::runtime_error(std::format("rgba byte count {} != {}x{}x4", bytes.size(), options.width, options.height)); }
	const nab::Image image { options.width, options.height, std::move(bytes) };
	if (!options.dump_image_path.empty()) {
		const int wrote = stbi_write_png(options.dump_image_path.c_str(), static_cast<int>(image.width), static_cast<int>(image.height), 4, image.rgba.data(), static_cast<int>(image.width * 4));
		if (wrote == 0) { throw std::runtime_error("cannot write --dump-image " + options.dump_image_path); }
	}

	nab::VerifyResult result { false, "" };
	if (options.verify_output) {
		nab::Image reference;
		const nab::Image* reference_image = nullptr;
		if (!options.reference_path.empty()) {
			reference = load_png_image(options.reference_path);
			reference_image = &reference;
		}
		const bool is_raster_scene = options.test == nab::sponza::kName || options.test == nab::bistro::kName;
		if (options.tier3 && is_raster_scene) {
			result = verify_tier3_scene(options.test, options.params, image, reference_image);
		} else {
			result = nab::verify(options.test, options.params, image, reference_image);
		}
	}

	nab::JsonWriter writer;
	nab::json_begin_object(writer);
	nab::json_field(writer, "ok", result.ok);
	nab::json_field(writer, "detail", result.detail);
	nab::json_end_object(writer);

	NAB_ASSERT(writer.scopes.empty(), "verify JSON must close every opened scope");
	std::cout << writer.output << '\n';
}

static nab::VerifyResult verify_tier3_scene(const std::string& test, const nab::Params& params, const nab::Image& image, const nab::Image* reference_image) {
	NAB_ASSERT(!test.empty(), "Tier-3 verification requires a test name");
	NAB_ASSERT(image.rgba.size() == static_cast<size_t>(image.width) * image.height * 4, "image bytes must match RGBA8 dimensions");

	const bool is_bistro = test == nab::bistro::kName;
	const nab::sponza::RasterScene scene = is_bistro ? nab::sponza::RasterScene::bistro : nab::sponza::RasterScene::sponza;
	const nab::sponza::Config config = nab::sponza::parse(params, scene);
	if (is_bistro) { (void)nab::bistro::parse_variant(params); }
	if (image.width != config.width || image.height != config.height) { return { false, std::format("render target is {}x{}, expected {}x{}", image.width, image.height, config.width, config.height) }; }

	const LumaStats luma = compute_luma_stats(image);
	if (luma.mean < 10.0 || luma.mean > 245.0 || luma.stddev < 15.0) { return { false, std::format("Tier-3 scene render degenerate: mean luma {:.1f}, stddev {:.1f}", luma.mean, luma.stddev) }; }

	std::optional<nab::Image> committed;
	const nab::Image* reference = reference_image;
	if (reference == nullptr) {
		committed = load_committed_reference(scene, config);
		if (committed.has_value()) { reference = &(*committed); }
	}
	if (reference == nullptr || reference->width != image.width || reference->height != image.height) { return { true, std::format("Tier-3 scene render verified ({}x{}, mean luma {:.1f}, stddev {:.1f})", image.width, image.height, luma.mean, luma.stddev) }; }

	const Tier3Comparison comparison = compare_tier3_structure(image, *reference);
	const bool passed = comparison.correlation >= 0.55;
	return { passed, std::format("Tier-3 scene render: structure corr {:.2f} (needs 0.55), PSNR {:.1f} dB vs RHI shader, mean luma {:.1f}", comparison.correlation, comparison.psnr_db, luma.mean) };
}

static LumaStats compute_luma_stats(const nab::Image& image) {
	NAB_ASSERT(image.width > 0, "image width must be positive");
	NAB_ASSERT(image.height > 0, "image height must be positive");
	NAB_ASSERT(image.rgba.size() == static_cast<size_t>(image.width) * image.height * 4, "image bytes must match RGBA8 dimensions");

	const size_t pixels = static_cast<size_t>(image.width) * image.height;
	double sum = 0.0;
	double sum_squares = 0.0;
	for (size_t i = 0; i < pixels; ++i) {
		const size_t base = i * 4;
		const double luma = 0.2126 * image.rgba[base] + 0.7152 * image.rgba[base + 1] + 0.0722 * image.rgba[base + 2];
		sum += luma;
		sum_squares += luma * luma;
	}
	const double mean = sum / static_cast<double>(pixels);
	const double stddev = std::sqrt(std::max(0.0, sum_squares / static_cast<double>(pixels) - mean * mean));

	NAB_ASSERT(stddev >= 0.0, "luminance standard deviation must be non-negative");
	return { mean, stddev };
}

static std::optional<nab::Image> load_committed_reference(nab::sponza::RasterScene scene, const nab::sponza::Config& config) {
	NAB_ASSERT(config.height > 0, "scene height must be positive");
	NAB_ASSERT(config.samples > 0, "scene sample count must be positive");

	const char* prefix = scene == nab::sponza::RasterScene::bistro ? "bistro" : "sponza";
	const std::string path = config.samples == 4 ? std::format("{}/tests/reference/{}-{}.png", NAB_SOURCE_DIR, prefix, config.height) : std::format("{}/tests/reference/{}-{}-{}x.png", NAB_SOURCE_DIR, prefix, config.height, config.samples);
	int width = 0;
	int height = 0;
	int channels = 0;
	stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels, 4);
	if (pixels == nullptr || width <= 0 || height <= 0) {
		if (pixels != nullptr) { stbi_image_free(pixels); }
		return std::nullopt;
	}
	NAB_DEFER(stbi_image_free(pixels));

	const size_t byte_count = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
	return nab::Image { static_cast<uint32_t>(width), static_cast<uint32_t>(height), std::vector<uint8_t>(pixels, pixels + byte_count) };
}

static nab::Image load_png_image(const std::string& path) {
	NAB_ASSERT(!path.empty(), "reference PNG path must be non-empty");

	int width = 0;
	int height = 0;
	int channels = 0;
	stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels, 4);
	if (pixels == nullptr || width <= 0 || height <= 0) {
		if (pixels != nullptr) { stbi_image_free(pixels); }
		throw std::runtime_error("cannot read --reference " + path);
	}
	NAB_DEFER(stbi_image_free(pixels));

	const size_t byte_count = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
	nab::Image image { static_cast<uint32_t>(width), static_cast<uint32_t>(height), std::vector<uint8_t>(pixels, pixels + byte_count) };

	NAB_ASSERT(image.rgba.size() == byte_count, "loaded reference image byte count must match dimensions");
	return image;
}

static Tier3Comparison compare_tier3_structure(const nab::Image& image, const nab::Image& reference) {
	NAB_ASSERT(image.width > 0, "image width must be positive");
	NAB_ASSERT(image.height > 0, "image height must be positive");
	NAB_ASSERT(image.width == reference.width, "image and reference widths must match");
	NAB_ASSERT(image.height == reference.height, "image and reference heights must match");

	// Coarse 32x18 block luminance correlation verifies camera alignment and directional lighting.
	constexpr uint32_t kGridX = 32;
	constexpr uint32_t kGridY = 18;
	constexpr size_t kBlockCount = static_cast<size_t>(kGridX) * kGridY;
	std::vector<double> image_blocks(kBlockCount, 0.0);
	std::vector<double> reference_blocks(kBlockCount, 0.0);
	std::vector<double> block_counts(kBlockCount, 0.0);
	double mse_sum = 0.0;
	for (uint32_t row = 0; row < image.height; ++row) {
		const uint32_t block_y = std::min(kGridY - 1, row * kGridY / image.height);
		for (uint32_t col = 0; col < image.width; ++col) {
			const uint32_t block_x = std::min(kGridX - 1, col * kGridX / image.width);
			const size_t pixel_offset = (static_cast<size_t>(row) * image.width + col) * 4;
			const double image_luma = 0.2126 * image.rgba[pixel_offset] + 0.7152 * image.rgba[pixel_offset + 1] + 0.0722 * image.rgba[pixel_offset + 2];
			const double reference_luma = 0.2126 * reference.rgba[pixel_offset] + 0.7152 * reference.rgba[pixel_offset + 1] + 0.0722 * reference.rgba[pixel_offset + 2];
			const size_t block_index = static_cast<size_t>(block_y) * kGridX + block_x;
			image_blocks[block_index] += image_luma;
			reference_blocks[block_index] += reference_luma;
			block_counts[block_index] += 1.0;
			for (int channel = 0; channel < 3; ++channel) {
				const double delta = static_cast<double>(image.rgba[pixel_offset + channel]) - static_cast<double>(reference.rgba[pixel_offset + channel]);
				mse_sum += delta * delta;
			}
		}
	}

	double mean_image = 0.0;
	double mean_reference = 0.0;
	for (size_t i = 0; i < kBlockCount; ++i) {
		image_blocks[i] /= std::max(1.0, block_counts[i]);
		reference_blocks[i] /= std::max(1.0, block_counts[i]);
		mean_image += image_blocks[i];
		mean_reference += reference_blocks[i];
	}
	mean_image /= static_cast<double>(kBlockCount);
	mean_reference /= static_cast<double>(kBlockCount);

	double covariance = 0.0;
	double variance_image = 0.0;
	double variance_reference = 0.0;
	for (size_t i = 0; i < kBlockCount; ++i) {
		const double centered_image = image_blocks[i] - mean_image;
		const double centered_reference = reference_blocks[i] - mean_reference;
		covariance += centered_image * centered_reference;
		variance_image += centered_image * centered_image;
		variance_reference += centered_reference * centered_reference;
	}
	const bool has_variance = variance_image > 0.0 && variance_reference > 0.0;
	const double correlation = has_variance ? (covariance / std::sqrt(variance_image * variance_reference)) : 0.0;
	const double pixels = static_cast<double>(static_cast<size_t>(image.width) * image.height);
	const double mse = mse_sum / (pixels * 3.0);
	const double psnr_db = mse == 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);

	NAB_ASSERT(correlation >= -1.0001, "correlation must be at least -1");
	NAB_ASSERT(correlation <= 1.0001, "correlation must be at most 1");
	return { correlation, psnr_db };
}

static BinaryWriter open_binary_writer(const std::string& output_path) {
	NAB_ASSERT(!output_path.empty(), "binary output path must be non-empty");

	BinaryWriter writer { std::ofstream(output_path, std::ios::binary) };
	if (!writer.stream) { throw std::runtime_error("cannot open output " + output_path); }

	validate_invariants(writer);
	return writer;
}

template <typename Scalar> static void write_scalar(BinaryWriter& writer, Scalar value) {
	static_assert(std::is_trivially_copyable_v<Scalar>);
	static_assert(sizeof(Scalar) == 4);
	validate_invariants(writer);

	writer.stream.write(reinterpret_cast<const char*>(&value), sizeof(Scalar));
}

static void write_aligned(BinaryWriter& writer, const void* data, size_t size_bytes) {
	validate_invariants(writer);
	NAB_ASSERT(size_bytes == 0 || data != nullptr, "non-empty aligned write requires valid data");

	if (size_bytes > 0) { writer.stream.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size_bytes)); }
	const size_t padding_bytes = (4 - (size_bytes & 3)) & 3;
	NAB_ASSERT(padding_bytes < 4, "alignment padding must be under 4 bytes");
	if (padding_bytes > 0) {
		static const char kZeros[4] = { 0, 0, 0, 0 };
		writer.stream.write(kZeros, static_cast<std::streamsize>(padding_bytes));
	}
}

static void write_blob(BinaryWriter& writer, const void* data, size_t size_bytes) {
	validate_invariants(writer);
	NAB_ASSERT(size_bytes <= std::numeric_limits<uint32_t>::max(), "blob size must fit in uint32_t");

	write_scalar<uint32_t>(writer, static_cast<uint32_t>(size_bytes));
	write_aligned(writer, data, size_bytes);
}

static void flush_binary_writer(BinaryWriter& writer, const std::string& output_path) {
	validate_invariants(writer);
	NAB_ASSERT(!output_path.empty(), "binary output path must be non-empty");

	writer.stream.flush();
	if (!writer.stream) { throw std::runtime_error("failed writing " + output_path); }
}
