#pragma once
/// Instance, adapter, and device creation shared by every backend running on WebGPU (raw Dawn and no-api/WebGPU).
/// Both backends receive the same adapter, limits, features, and toggles so measurements differ only in API overhead.
///
/// The device mirrors no-api's gpuSetupDefaultWebGPUEXT (adapter limits and supported optional features) plus measurement settings:
/// - timestamp-query (required because GPU time comes from timestamp queries)
/// - allow_unsafe_apis (allows command-encoder timestamps between passes, matching the Vulkan backends)
/// - timestamp_quantization disabled (prevents Dawn from rounding timestamps to a coarse grid)

#include <nab/harness.h>

#include <webgpu/webgpu.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nab::wgpudev {

	/// Asynchronous errors reported by Dawn outside direct API calls, such as validation failures or device loss.
	/// Tests inspect this log in readback() so an invalid frame cannot pass verification.
	struct ErrorLog {
		std::atomic<uint64_t> count { 0 };
		std::mutex mutex;
		std::string first;
	};

	/// In-memory pipeline and shader blob cache for native Dawn (WGPUDawnCacheDeviceDescriptor).
	/// Matches Chrome's cache so warm pipeline creation does not recompile WGSL through Tint on every call.
	struct BlobCache {
		std::mutex mutex;
		std::unordered_map<std::string, std::vector<uint8_t>> entries;
	};

	struct Device {
		WGPUInstance instance = nullptr;
		WGPUAdapter adapter = nullptr;
		WGPUDevice device = nullptr;
		WGPUQueue queue = nullptr;
		WGPULimits limits { };
		std::unique_ptr<ErrorLog> errors;
		std::unique_ptr<BlobCache> cache;
		DeviceInfo info;
	};

	/// Creates a high-performance WebGPU device on Dawn's native backend or the browser adapter under Emscripten.
	/// When options.device is non-empty, it must match the chosen adapter name because Dawn's C API cannot enumerate adapters.
	/// Setting options.validation enables the underlying Vulkan validation layer while WebGPU validation always stays active.
	[[nodiscard]] Device create_device(const BackendOptions& options);
	void destroy_device(Device& device);

	/// Throws if Dawn has reported any asynchronous error since device creation.
	void check_errors(const Device& device);

	/// Blocks until the given WebGPU future completes.
	void wait(const Device& device, WGPUFuture future);

	void validate_invariants(const Device& device);

	/// Two GPU timestamps written on the command encoder, resolved, and copied to a mappable buffer per frame.
	/// Allocate one instance per frame in flight.
	struct FrameTimestamps {
		const Device& device;
		WGPUQuerySet queries = nullptr;
		WGPUBuffer resolve_buffer = nullptr;
		WGPUBuffer readback_buffer = nullptr;
		WGPUFuture map_future { };
		WGPUMapAsyncStatus map_status = WGPUMapAsyncStatus_Error;

		explicit FrameTimestamps(const Device& owner_device);
		~FrameTimestamps();
		FrameTimestamps(const FrameTimestamps&) = delete;
		FrameTimestamps& operator=(const FrameTimestamps&) = delete;

		void begin(WGPUCommandEncoder encoder); // before the frame's first pass
		void end(WGPUCommandEncoder encoder); // after its last pass: timestamp, resolve, copy
		void submitted(); // after submit: starts mapping the results
		[[nodiscard]] double read_ns(); // waits for mapping and returns elapsed GPU time
	};

	void validate_invariants(const FrameTimestamps& timestamps);

} // namespace nab::wgpudev
