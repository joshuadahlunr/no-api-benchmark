#pragma once
// Instance, adapter and device creation shared by every backend that runs on WebGPU (raw Dawn,
// no-api/WebGPU). Like vk_device.h for Vulkan: both rows get the same adapter, limits, features and
// toggles, so they differ only in what sits between the application and Dawn.
//
// The device is what no-api's gpuSetupDefaultWebGPUEXT creates (the adapter's own limits, no-api's
// optional features where the adapter has them), plus two things only measurement needs:
//   timestamp-query        required: GPU time comes from timestamp queries
//   allow_unsafe_apis      lets a timestamp be written on the command encoder, between passes, which
//                          is where the Vulkan backends write theirs; no-api opens its render pass
//                          itself, so pass timestampWrites can't be used on both rows alike
//   timestamp_quantization off, or Dawn rounds every timestamp to a coarse grid

#include <webgpu/webgpu.h>

#include <nab/harness.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nab::wgpudev {

// Errors Dawn reports outside any call (validation, device loss). The tests fail their run on any
// of them in readback(), so an invalid frame can't pass verification by accident.
struct ErrorLog {
	std::atomic<uint64_t> count{0};
	std::mutex mutex;
	std::string first;
};

// In-memory pipeline/shader blob cache for native Dawn (WGPUDawnCacheDeviceDescriptor), matching
// the cache Chrome attaches to Dawn in the browser. Without it, native Dawn's BlobCache is a no-op
// and warm pipeline creation recompiles WGSL through Tint on every call.
struct BlobCache {
	std::mutex mutex;
	std::unordered_map<std::string, std::vector<uint8_t>> entries;
};

struct Device {
	WGPUInstance instance = nullptr;
	WGPUAdapter adapter = nullptr;
	WGPUDevice device = nullptr;
	WGPUQueue queue = nullptr;
	WGPULimits limits{};
	std::unique_ptr<ErrorLog> errors;
	std::unique_ptr<BlobCache> cache;
	DeviceInfo info;
};

// Dawn on its Vulkan backend, high-performance adapter. options.device, when given, has to match
// that adapter's name: Dawn's C API offers no way to enumerate and pick among adapters.
// options.validation turns on the Vulkan validation layer underneath Dawn (Dawn's own WebGPU
// validation is always on: it is part of the API being measured).
Device create_device(const BackendOptions& options);
void destroy_device(Device& device);

// Throws if Dawn has reported an error since the device was created
void check_errors(const Device& device);

// Blocks until the future completes
void wait(const Device& device, WGPUFuture future);

// Two timestamps around one frame's work, written on the command encoder, resolved and copied to a
// mappable buffer in the same command buffer. One per frame in flight.
class FrameTimestamps {
public:
	explicit FrameTimestamps(const Device& device);
	~FrameTimestamps();
	FrameTimestamps(const FrameTimestamps&) = delete;
	FrameTimestamps& operator=(const FrameTimestamps&) = delete;

	void begin(WGPUCommandEncoder encoder);     // before the frame's first pass
	void end(WGPUCommandEncoder encoder);       // after its last pass: timestamp, resolve, copy
	void submitted();                           // after the submit: starts mapping the results
	double read_ns();                           // waits for the mapping, so for the frame's GPU work

private:
	const Device& device_;
	WGPUQuerySet queries_ = nullptr;
	WGPUBuffer resolve_ = nullptr;
	WGPUBuffer readback_ = nullptr;
	WGPUFuture map_{};
	WGPUMapAsyncStatus map_status_ = WGPUMapAsyncStatus_Error;
};

}  // namespace nab::wgpudev
