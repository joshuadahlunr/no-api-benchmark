#pragma once
/// The interface between the benchmark driver and a backend.
///
/// Each framework under test builds its own executable: the driver (main, timing, statistics, verification, JSON output) is a static library, and the backend supplies create_backend().
/// Separate executables keep frameworks that vendor conflicting copies of the same dependency from ever being linked together.

#include <nab/assert.h>

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab {

	/// Test parameters as given on the command line (--param key=value).
	/// Every key has to be read by the test, so a typo in a sweep definition is an error rather than a silently ignored setting.
	struct Params {
		std::map<std::string, std::string> values;
		mutable std::set<std::string> read_keys;

		[[nodiscard]] std::string get(const std::string& key, const std::string& fallback) const;
		[[nodiscard]] int64_t get_int(const std::string& key, int64_t fallback) const;
		[[nodiscard]] std::vector<std::string> unused() const;
	};

	struct DeviceInfo {
		std::string api; // "vulkan", "webgpu", "metal", ...
		std::string api_version;
		std::string device_name;
		std::string driver_name;
		std::string driver_info;
		std::string driver_version;
		uint32_t vendor_id = 0;
		uint32_t device_id = 0;
		std::map<std::string, std::string> extra;
	};

	/// GPU time of one frame.
	/// Timestamps can only be read once the GPU has finished, so they arrive a few frames late and carry the index of the frame they belong to.
	struct GpuSample {
		uint64_t frame = 0;
		double ns = 0.0;
	};

	struct FrameResult {
		/// CPU time spent recording and submitting this frame's work, excluding any wait for the GPU.
		/// This is the number that measures the API's overhead.
		double cpu_ns = 0.0;
		std::vector<GpuSample> gpu;
	};

	struct Image {
		uint32_t width = 0;
		uint32_t height = 0;
		std::vector<uint8_t> rgba; // tightly packed RGBA8, top row first
	};

	/// One configured instance of a test.
	/// Created once, then frame() is called warmup + measured times.
	struct Test {
		virtual ~Test() = default;
		virtual FrameResult frame(uint64_t index) = 0;
		// Waits for all in-flight frames and returns their GPU samples.
		virtual std::vector<GpuSample> drain() = 0;
		// Contents of the render target after the last frame, for verification.
		virtual Image readback() = 0;
	};

	struct BackendOptions {
		bool validation = false;
		std::string device; // substring of the device name to select; empty picks the default
	};

	struct Backend {
		virtual ~Backend() = default;
		[[nodiscard]] virtual std::string name() const = 0; // e.g. "vulkan", "noapi-vulkan"
		[[nodiscard]] virtual DeviceInfo device_info() const = 0;
		[[nodiscard]] virtual std::vector<std::string> tests() const = 0;
		[[nodiscard]] virtual std::unique_ptr<Test> create_test(const std::string& test, const Params& params) = 0;
	};

	/// Thrown when a backend cannot run a test or variant (missing feature, API has no equivalent).
	/// Recorded in the results as unsupported rather than as a failure.
	struct Unsupported : std::runtime_error { using std::runtime_error::runtime_error; };

	// Implemented by each backend executable.
	[[nodiscard]] std::unique_ptr<Backend> create_backend(const BackendOptions& options);

} // namespace nab
