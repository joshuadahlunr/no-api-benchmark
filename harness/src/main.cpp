/// Benchmark driver shared by every backend executable.
///
/// Usage: nab-<backend> --test drawcalls --param draws=10000 --param variant=push --out result.json
/// Runs warmup and measured frames, verifies the final image, and writes one JSON object.
/// Exit codes: 0 ok, 1 error, 2 verification failed, 3 unsupported on this backend.

#include <nab/assert.h>
#include <nab/harness.h>

#include "host_info.h"
#include "json.h"
#include "stats.h"
#include "verify.h"

#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef NAB_BUILD_TYPE
#define NAB_BUILD_TYPE "unknown"
#endif
#ifndef NAB_BACKEND_SUFFIX
#define NAB_BACKEND_SUFFIX ""
#endif

namespace {

	using Clock = std::chrono::steady_clock;

	struct Options {
		std::string test;
		nab::Params params;
		nab::BackendOptions backend;
		uint64_t warmup = 100;
		uint64_t frames = 1000;
		std::string output_path;
		std::string dump_image_path;
		std::string reference_path;
		bool include_samples = false;
		bool verify_output = true;
		bool list_tests = false;
	};

	/// Time to first frame split into its three phases.
	/// Tracks backend setup, test setup, and recording plus submitting the first frame.
	struct Startup {
		double backend_ns = 0.0;
		double test_ns = 0.0;
		double first_frame_ns = 0.0;
		double to_first_frame_ns = 0.0;
	};

	struct Outcome {
		std::string status = "error"; // ok | verify_failed | unsupported | error
		std::string detail;
		std::vector<double> cpu;
		std::vector<double> frame;
		std::vector<double> gpu;
		bool verified = false;
	};

	struct BenchmarkResult {
		Startup startup;
		Outcome outcome;
	};

} // namespace

static void validate_invariants(const Options& options);
static void validate_invariants(const Startup& startup);
static void validate_invariants(const Outcome& outcome);
[[noreturn]] static void print_usage(const char* program, int code);
[[nodiscard]] static Options parse_arguments(int argc, char** argv);
[[nodiscard]] static BenchmarkResult run_benchmark(nab::Backend& backend, const Options& options, Clock::time_point process_start, double backend_ns);
static void verify_and_dump_image(const Options& options, const nab::Image& image, Outcome& outcome);
[[nodiscard]] static nab::Image load_png_image(const std::string& path);
[[nodiscard]] static std::string build_result_json(const nab::Backend& backend, const Options& options, const Startup& startup, const Outcome& outcome);
static void write_device_json(nab::JsonWriter& writer, const nab::DeviceInfo& device);
static void write_metrics_json(nab::JsonWriter& writer, const Options& options, const Startup& startup, const Outcome& outcome);
static void write_stats(nab::JsonWriter& writer, std::string_view name, const nab::Stats& stats);
[[nodiscard]] static int write_output(const Options& options, const Outcome& outcome, const std::string& json);
[[nodiscard]] static std::string utc_now();
[[nodiscard]] static int exit_code(const std::string& status);

int main(int argc, char** argv) {
	NAB_ASSERT(argc >= 1, "argc must include the program name");
	NAB_ASSERT(argv != nullptr, "argv must be non-null");

	const Clock::time_point process_start = Clock::now();
	const Options options = parse_arguments(argc, argv);

	std::unique_ptr<nab::Backend> backend;
	double backend_ns = 0.0;
	try {
		backend = nab::create_backend(options.backend);
		backend_ns = std::chrono::duration<double, std::nano>(Clock::now() - process_start).count();
	} catch (const std::exception& error) {
		std::fprintf(stderr, "failed to create backend: %s\n", error.what());
		return 1;
	}
	if (backend == nullptr) {
		std::fprintf(stderr, "failed to create backend: null backend returned\n");
		return 1;
	}

	if (options.list_tests) {
		for (const std::string& test_name : backend->tests()) { std::printf("%s\n", test_name.c_str()); }
		return 0;
	}

	const BenchmarkResult result = run_benchmark(*backend, options, process_start, backend_ns);
	const std::string json = build_result_json(*backend, options, result.startup, result.outcome);
	const int code = write_output(options, result.outcome, json);

	NAB_ASSERT(code >= 0, "process exit code must be non-negative");
	NAB_ASSERT(code <= 3, "process exit code must be within defined range");
	return code;
}

// --- helpers ---

static void validate_invariants(const Options& options) {
	NAB_ASSERT(options.frames >= 1, "measured frame count must be at least 1");
	NAB_ASSERT(options.list_tests || !options.test.empty(), "test name is required unless listing tests");
}

static void validate_invariants(const Startup& startup) {
	NAB_ASSERT(startup.backend_ns >= 0.0, "backend startup duration must be non-negative");
	NAB_ASSERT(startup.test_ns >= 0.0, "test startup duration must be non-negative");
	NAB_ASSERT(startup.first_frame_ns >= 0.0, "first frame duration must be non-negative");
	NAB_ASSERT(startup.to_first_frame_ns >= 0.0, "total startup duration must be non-negative");
}

static void validate_invariants(const Outcome& outcome) {
	NAB_ASSERT(!outcome.status.empty(), "outcome status must be non-empty");
	NAB_ASSERT(outcome.cpu.size() == outcome.frame.size(), "CPU and frame sample counts must match");
	NAB_ASSERT(!outcome.verified || outcome.status == "ok", "verified flag must only be true when status is ok");
}

[[noreturn]] static void print_usage(const char* program, int code) {
	NAB_ASSERT(program != nullptr, "program name must be non-null");
	NAB_ASSERT(code >= 0, "exit code must be non-negative");

	std::fprintf(code != 0 ? stderr : stdout,
		"usage: %s --test NAME [options]\n"
		"  --list               list the tests this backend implements\n"
		"  --param KEY=VALUE    test parameter (repeatable)\n"
		"  --warmup N           frames run before measuring (default 100)\n"
		"  --frames N           measured frames (default 1000)\n"
		"  --out FILE           write the JSON result here instead of stdout\n"
		"  --device SUBSTRING   pick the GPU whose name contains SUBSTRING\n"
		"  --validation         enable API validation (results are marked invalid)\n"
		"  --samples            include every per-frame sample in the JSON\n"
		"  --dump-image FILE    write the final render target as PNG\n"
		"  --reference FILE     PNG the final image is compared with, for tests verified against\n"
		"                       another backend's output (run_all.py passes raw Vulkan's)\n"
		"  --no-verify          skip verifying the final image\n",
		program);
	std::exit(code);
}

static Options parse_arguments(int argc, char** argv) {
	NAB_ASSERT(argc >= 1, "argc must include the program name");
	NAB_ASSERT(argv != nullptr, "argv must be non-null");

	Options options;
	for (int i = 1; i < argc; ++i) {
		const std::string argument = argv[i];
		const auto next_value = [&]() -> std::string {
			if (i + 1 >= argc) {
				std::fprintf(stderr, "%s needs a value\n", argument.c_str());
				print_usage(argv[0], 1);
			}
			return argv[++i];
		};
		if (argument == "--help" || argument == "-h") { print_usage(argv[0], 0); }
		if (argument == "--list") {
			options.list_tests = true;
		} else if (argument == "--test") {
			options.test = next_value();
		} else if (argument == "--param") {
			const std::string pair = next_value();
			const size_t equals = pair.find('=');
			if (equals == std::string::npos || equals == 0) {
				std::fprintf(stderr, "--param wants KEY=VALUE\n");
				print_usage(argv[0], 1);
			}
			options.params.values[pair.substr(0, equals)] = pair.substr(equals + 1);
		} else if (argument == "--warmup") {
			options.warmup = std::stoull(next_value());
		} else if (argument == "--frames") {
			options.frames = std::stoull(next_value());
		} else if (argument == "--out") {
			options.output_path = next_value();
		} else if (argument == "--device") {
			options.backend.device = next_value();
		} else if (argument == "--validation") {
			options.backend.validation = true;
		} else if (argument == "--samples") {
			options.include_samples = true;
		} else if (argument == "--dump-image") {
			options.dump_image_path = next_value();
		} else if (argument == "--reference") {
			options.reference_path = next_value();
		} else if (argument == "--no-verify") {
			options.verify_output = false;
		} else {
			std::fprintf(stderr, "unknown option %s\n", argument.c_str());
			print_usage(argv[0], 1);
		}
	}
	if (!options.list_tests && options.test.empty()) { print_usage(argv[0], 1); }
	if (options.frames == 0) {
		std::fprintf(stderr, "--frames must be at least 1\n");
		std::exit(1);
	}

	validate_invariants(options);
	return options;
}

static BenchmarkResult run_benchmark(nab::Backend& backend, const Options& options, Clock::time_point process_start, double backend_ns) {
	validate_invariants(options);
	NAB_ASSERT(!options.test.empty(), "benchmark run requires a test name");
	NAB_ASSERT(backend_ns >= 0.0, "backend startup duration must be non-negative");

	BenchmarkResult result;
	result.startup.backend_ns = backend_ns;
	try {
		const Clock::time_point test_start = Clock::now();
		const std::unique_ptr<nab::Test> test = backend.create_test(options.test, options.params);
		result.startup.test_ns = std::chrono::duration<double, std::nano>(Clock::now() - test_start).count();
		if (const std::vector<std::string> unused = options.params.unused(); !unused.empty()) {
			std::string names;
			for (const std::string& unused_key : unused) { names += (names.empty() ? "" : ", ") + unused_key; }
			throw std::invalid_argument("unknown parameter(s) for " + options.test + ": " + names);
		}

		const uint64_t total_frames = options.warmup + options.frames;
		result.outcome.cpu.reserve(options.frames);
		result.outcome.frame.reserve(options.frames);
		result.outcome.gpu.reserve(options.frames);
		const auto take_gpu = [&](const std::vector<nab::GpuSample>& gpu_samples) {
			for (const nab::GpuSample& sample : gpu_samples) {
				if (sample.frame >= options.warmup) { result.outcome.gpu.push_back(sample.ns); }
			}
		};
		for (uint64_t frame_index = 0; frame_index < total_frames; ++frame_index) {
			const Clock::time_point frame_start = Clock::now();
			const nab::FrameResult frame_result = test->frame(frame_index);
			const Clock::time_point frame_end = Clock::now();
			if (frame_index == 0) {
				result.startup.first_frame_ns = std::chrono::duration<double, std::nano>(frame_end - frame_start).count();
				result.startup.to_first_frame_ns = std::chrono::duration<double, std::nano>(frame_end - process_start).count();
			}
			if (frame_index >= options.warmup) {
				result.outcome.cpu.push_back(frame_result.cpu_ns);
				result.outcome.frame.push_back(std::chrono::duration<double, std::nano>(frame_end - frame_start).count());
			}
			take_gpu(frame_result.gpu);
		}
		take_gpu(test->drain());

		result.outcome.status = "ok";
		if (options.verify_output || !options.dump_image_path.empty()) {
			const nab::Image image = test->readback();
			verify_and_dump_image(options, image, result.outcome);
		}
	} catch (const nab::Unsupported& error) {
		result.outcome.status = "unsupported";
		result.outcome.detail = error.what();
	} catch (const std::exception& error) {
		result.outcome.status = "error";
		result.outcome.detail = error.what();
	}

	validate_invariants(result.startup);
	validate_invariants(result.outcome);
	return result;
}

static void verify_and_dump_image(const Options& options, const nab::Image& image, Outcome& outcome) {
	validate_invariants(options);
	NAB_ASSERT(image.rgba.size() == static_cast<size_t>(image.width) * image.height * 4, "readback image bytes must match RGBA8 dimensions");

	if (!options.dump_image_path.empty()) {
		const int wrote = stbi_write_png(options.dump_image_path.c_str(), static_cast<int>(image.width), static_cast<int>(image.height), 4, image.rgba.data(), static_cast<int>(image.width * 4));
		if (wrote == 0) { throw std::runtime_error("cannot write --dump-image " + options.dump_image_path); }
	}
	if (!options.verify_output) { return; }
	nab::Image reference;
	const nab::Image* reference_image = nullptr;
	if (!options.reference_path.empty()) {
		reference = load_png_image(options.reference_path);
		reference_image = &reference;
	}
	const nab::VerifyResult verification = nab::verify(options.test, options.params, image, reference_image);
	outcome.verified = verification.ok;
	outcome.detail = verification.detail;
	if (!verification.ok) { outcome.status = "verify_failed"; }

	validate_invariants(outcome);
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

static std::string build_result_json(const nab::Backend& backend, const Options& options, const Startup& startup, const Outcome& outcome) {
	validate_invariants(options);
	validate_invariants(startup);
	validate_invariants(outcome);

	nab::JsonWriter writer;
	nab::json_begin_object(writer);
	nab::json_field(writer, "schema", 1);
	nab::json_field(writer, "timestamp", utc_now());
	nab::json_field(writer, "backend", backend.name() + NAB_BACKEND_SUFFIX);
	nab::json_field(writer, "test", options.test);
	nab::json_key(writer, "params");
	nab::json_begin_object(writer);
	for (const auto& [param_key, param_value] : options.params.values) { nab::json_field(writer, param_key, param_value); }
	nab::json_end_object(writer);
	nab::json_field(writer, "status", outcome.status);
	nab::json_field(writer, "detail", outcome.detail);
	nab::json_field(writer, "verified", outcome.verified);

	write_device_json(writer, backend.device_info());

	const std::map<std::string, std::string> host = nab::host_info();
	nab::json_key(writer, "host");
	nab::json_begin_object(writer);
	for (const auto& [host_key, host_value] : host) { nab::json_field(writer, host_key, host_value); }
	nab::json_end_object(writer);

	nab::json_key(writer, "config");
	nab::json_begin_object(writer);
	nab::json_field(writer, "warmup", options.warmup);
	nab::json_field(writer, "frames", options.frames);
	nab::json_field(writer, "validation", options.backend.validation);
	nab::json_field(writer, "build_type", NAB_BUILD_TYPE);
	nab::json_field(writer, "compiler", nab::compiler_id());
	nab::json_end_object(writer);

	if (outcome.status == "ok" || outcome.status == "verify_failed") { write_metrics_json(writer, options, startup, outcome); }
	nab::json_end_object(writer);

	NAB_ASSERT(writer.scopes.empty(), "result JSON must close every opened scope");
	NAB_ASSERT(!writer.output.empty(), "result JSON output must be non-empty");
	return writer.output;
}

static void write_device_json(nab::JsonWriter& writer, const nab::DeviceInfo& device) {
	nab::validate_invariants(writer);
	NAB_ASSERT(!writer.scopes.empty(), "device JSON must be written inside a root object");

	nab::json_key(writer, "device");
	nab::json_begin_object(writer);
	nab::json_field(writer, "api", device.api);
	nab::json_field(writer, "api_version", device.api_version);
	nab::json_field(writer, "name", device.device_name);
	nab::json_field(writer, "driver_name", device.driver_name);
	nab::json_field(writer, "driver_info", device.driver_info);
	nab::json_field(writer, "driver_version", device.driver_version);
	nab::json_field(writer, "vendor_id", device.vendor_id);
	nab::json_field(writer, "device_id", device.device_id);
	for (const auto& [extra_key, extra_value] : device.extra) { nab::json_field(writer, extra_key, extra_value); }
	nab::json_end_object(writer);

	nab::validate_invariants(writer);
}

static void write_metrics_json(nab::JsonWriter& writer, const Options& options, const Startup& startup, const Outcome& outcome) {
	nab::validate_invariants(writer);
	validate_invariants(options);
	validate_invariants(startup);
	validate_invariants(outcome);
	NAB_ASSERT(!writer.scopes.empty(), "metrics JSON must be written inside a root object");

	nab::json_key(writer, "metrics");
	nab::json_begin_object(writer);
	write_stats(writer, "cpu_ns", nab::compute_stats(outcome.cpu));
	write_stats(writer, "gpu_ns", nab::compute_stats(outcome.gpu));
	write_stats(writer, "frame_ns", nab::compute_stats(outcome.frame));
	nab::json_end_object(writer);

	nab::json_key(writer, "startup");
	nab::json_begin_object(writer);
	nab::json_field(writer, "backend_ns", startup.backend_ns);
	nab::json_field(writer, "test_ns", startup.test_ns);
	nab::json_field(writer, "first_frame_ns", startup.first_frame_ns);
	nab::json_field(writer, "to_first_frame_ns", startup.to_first_frame_ns);
	nab::json_end_object(writer);

	if (options.include_samples) {
		nab::json_key(writer, "samples");
		nab::json_begin_object(writer);
		nab::json_array(writer, "cpu_ns", outcome.cpu);
		nab::json_array(writer, "gpu_ns", outcome.gpu);
		nab::json_array(writer, "frame_ns", outcome.frame);
		nab::json_end_object(writer);
	}

	nab::validate_invariants(writer);
}

static void write_stats(nab::JsonWriter& writer, std::string_view name, const nab::Stats& stats) {
	NAB_ASSERT(!name.empty(), "stats metric name must be non-empty");
	nab::validate_invariants(stats);

	nab::json_key(writer, name);
	nab::json_begin_object(writer);
	nab::json_field(writer, "n", static_cast<uint64_t>(stats.count));
	nab::json_field(writer, "mean", stats.mean);
	nab::json_field(writer, "stddev", stats.stddev);
	nab::json_field(writer, "min", stats.min);
	nab::json_field(writer, "p5", stats.p5);
	nab::json_field(writer, "median", stats.median);
	nab::json_field(writer, "p95", stats.p95);
	nab::json_field(writer, "p99", stats.p99);
	nab::json_field(writer, "max", stats.max);
	nab::json_end_object(writer);
}

static int write_output(const Options& options, const Outcome& outcome, const std::string& json) {
	NAB_ASSERT(!json.empty(), "JSON payload must be non-empty");
	validate_invariants(outcome);

	if (options.output_path.empty()) {
		std::cout << json << '\n';
	} else {
		std::ofstream stream(options.output_path);
		stream << json << '\n';
		if (!stream) {
			std::fprintf(stderr, "failed to write %s\n", options.output_path.c_str());
			return 1;
		}
	}
	if (outcome.status != "ok") { std::fprintf(stderr, "%s: %s\n", outcome.status.c_str(), outcome.detail.c_str()); }
	return exit_code(outcome.status);
}

static std::string utc_now() {
	const std::time_t now = std::time(nullptr);
	const std::tm* utc = std::gmtime(&now);
	NAB_ASSERT(utc != nullptr, "gmtime must return a valid UTC breakdown");

	char buffer[32] { };
	const size_t written = std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", utc);

	NAB_ASSERT(written > 0, "UTC timestamp formatting must succeed");
	return std::string(buffer, written);
}

static int exit_code(const std::string& status) {
	NAB_ASSERT(!status.empty(), "outcome status must be non-empty");

	if (status == "ok") { return 0; }
	if (status == "verify_failed") { return 2; }
	if (status == "unsupported") { return 3; }
	return 1;
}
