#include "wgpu_device.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
#include <unistd.h>
#endif

#ifndef NAB_DAWN_VERSION
#define NAB_DAWN_VERSION "unknown"
#endif

namespace nab::wgpudev {

namespace {

#ifndef __EMSCRIPTEN__
size_t cache_load(size_t key_size, const uint8_t* key, size_t value_size, uint8_t* value, void* userdata, void*) {
	auto* cache = static_cast<BlobCache*>(userdata);
	std::lock_guard lock(cache->mutex);
	auto it = cache->entries.find(std::string(reinterpret_cast<const char*>(key), key_size));
	if(it == cache->entries.end()) return 0;
	if(value && value_size >= it->second.size()) std::memcpy(value, it->second.data(), it->second.size());
	return it->second.size();
}

void cache_store(size_t key_size, const uint8_t* key, size_t value_size, const uint8_t* value, void* userdata, void*) {
	auto* cache = static_cast<BlobCache*>(userdata);
	std::lock_guard lock(cache->mutex);
	cache->entries[std::string(reinterpret_cast<const char*>(key), key_size)].assign(value, value + value_size);
}
#endif

std::string_view view(WGPUStringView s) {
	if(!s.data) return {};
	return s.length == WGPU_STRLEN ? std::string_view(s.data) : std::string_view(s.data, s.length);
}

// What no-api's gpuSetupDefaultWebGPUEXT asks for where the adapter has it (GPU::optional_features
// in third_party/no-api/webgpu/noapi.cpp). Given to both WebGPU rows so their devices match.
constexpr WGPUFeatureName kNoapiOptionalFeatures[] = {
	WGPUFeatureName_Depth32FloatStencil8,
	WGPUFeatureName_DualSourceBlending,
	WGPUFeatureName_IndirectFirstInstance,
	WGPUFeatureName_TextureFormatsTier1,
	WGPUFeatureName_TextureCompressionBC,
	WGPUFeatureName_TextureCompressionETC2,
	WGPUFeatureName_TextureCompressionASTC,
};

void record_error(ErrorLog* log, std::string_view kind, std::string_view message) {
	std::fprintf(stderr, "[dawn %.*s] %.*s\n", (int)kind.size(), kind.data(), (int)message.size(), message.data());
	std::lock_guard lock(log->mutex);
	if(log->count++ == 0) log->first = std::format("{}: {}", kind, message);
}

#ifndef __EMSCRIPTEN__
// The validation layer announces where it logs on stdout, which carries the JSON result; while it
// starts up, stdout goes to stderr instead
class StdoutToStderr {
public:
	StdoutToStderr() {
#if defined(__unix__) || defined(__APPLE__)
		std::fflush(stdout);
		saved_ = dup(STDOUT_FILENO);
		if(saved_ >= 0) (void)dup2(STDERR_FILENO, STDOUT_FILENO);
#endif
	}
	~StdoutToStderr() {
#if defined(__unix__) || defined(__APPLE__)
		std::fflush(stdout);
		if(saved_ >= 0) {
			(void)dup2(saved_, STDOUT_FILENO);
			close(saved_);
		}
#endif
	}
	StdoutToStderr(const StdoutToStderr&) = delete;
	StdoutToStderr& operator=(const StdoutToStderr&) = delete;

private:
	int saved_ = -1;
};
#endif

const char* adapter_type(WGPUAdapterType t) {
	switch(t) {
	case WGPUAdapterType_DiscreteGPU: return "discrete";
	case WGPUAdapterType_IntegratedGPU: return "integrated";
	case WGPUAdapterType_CPU: return "cpu";
	default: return "unknown";
	}
}

}  // namespace

Device create_device(const BackendOptions& options) {
	Device out;
	out.errors = std::make_unique<ErrorLog>();
	out.cache = std::make_unique<BlobCache>();

#ifdef __EMSCRIPTEN__
	// The browser has no toggles: web/run.py starts Chrome with allow_unsafe_apis and timestamp_quantization off
	// instead, and its WebGPU validation is always on
	(void)options.validation;
#else
	std::optional<StdoutToStderr> quiet;
	if(options.validation) {
		// Dawn creates its VkInstance from the loader, which honours these; messages go to stderr so
		// they can't end up inside the JSON on stdout
		setenv("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation", 1);
		setenv("VK_KHRONOS_VALIDATION_LOG_FILENAME", "/dev/stderr", 1);
		quiet.emplace();
	}

	const char* instance_toggles[] = {"allow_unsafe_apis"};
	WGPUDawnTogglesDescriptor instance_toggle_desc = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
	instance_toggle_desc.enabledToggleCount = std::size(instance_toggles);
	instance_toggle_desc.enabledToggles = instance_toggles;
#endif
	WGPUInstanceFeatureName instance_features[] = {WGPUInstanceFeatureName_TimedWaitAny};
	WGPUInstanceDescriptor instance_desc = WGPU_INSTANCE_DESCRIPTOR_INIT;
#ifndef __EMSCRIPTEN__
	instance_desc.nextInChain = &instance_toggle_desc.chain;
#endif
	instance_desc.requiredFeatureCount = std::size(instance_features);
	instance_desc.requiredFeatures = instance_features;
	out.instance = wgpuCreateInstance(&instance_desc);
	if(!out.instance) throw std::runtime_error("wgpuCreateInstance failed");

	WGPURequestAdapterOptions adapter_options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
	adapter_options.featureLevel = WGPUFeatureLevel_Core;
	adapter_options.powerPreference = WGPUPowerPreference_HighPerformance;
#if defined(__APPLE__)
	adapter_options.backendType = WGPUBackendType_Metal;
#elif !defined(__EMSCRIPTEN__)
	adapter_options.backendType = WGPUBackendType_Vulkan;
#endif
	struct AdapterResult { WGPUAdapter adapter = nullptr; std::string message; } adapter_result;
	WGPURequestAdapterCallbackInfo adapter_callback = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
	adapter_callback.mode = WGPUCallbackMode_WaitAnyOnly;
	adapter_callback.callback = [](WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView message, void* userdata, void*) {
		auto* result = static_cast<AdapterResult*>(userdata);
		if(status == WGPURequestAdapterStatus_Success) result->adapter = adapter;
		else result->message = std::string(view(message));
	};
	adapter_callback.userdata1 = &adapter_result;
	WGPUFutureWaitInfo adapter_wait{.future = wgpuInstanceRequestAdapter(out.instance, &adapter_options, adapter_callback)};
	if(wgpuInstanceWaitAny(out.instance, 1, &adapter_wait, UINT64_MAX) != WGPUWaitStatus_Success || !adapter_result.adapter) {
		wgpuInstanceRelease(out.instance);
		throw std::runtime_error("no WebGPU adapter: " + adapter_result.message);
	}
	out.adapter = adapter_result.adapter;

	WGPUAdapterInfo adapter_info = WGPU_ADAPTER_INFO_INIT;
	if(wgpuAdapterGetInfo(out.adapter, &adapter_info) != WGPUStatus_Success) {
		destroy_device(out);
		throw std::runtime_error("wgpuAdapterGetInfo failed");
	}
	std::string device_name(view(adapter_info.device));
	auto& info = out.info;
	info.api = "webgpu";
#ifdef __EMSCRIPTEN__
	info.api_version = "browser";
	// Chrome masks the device name to its PCI id ("0xa721"); the description is the name native Dawn reports
	info.extra["browser_device"] = device_name;
	if(!view(adapter_info.description).empty()) device_name = std::string(view(adapter_info.description));
#else
	info.api_version = "dawn chromium/" NAB_DAWN_VERSION;
#endif
	info.device_name = device_name;
	info.driver_name = std::string(view(adapter_info.architecture));
	info.driver_info = std::string(view(adapter_info.description));
	info.vendor_id = adapter_info.vendorID;
	info.device_id = adapter_info.deviceID;
#ifndef __EMSCRIPTEN__
	info.extra["dawn_backend"] = adapter_info.backendType == WGPUBackendType_Vulkan ? "vulkan"
		: adapter_info.backendType == WGPUBackendType_Metal ? "metal"
		: adapter_info.backendType == WGPUBackendType_D3D12 ? "d3d12" : "other";
#endif
	info.extra["adapter_type"] = adapter_type(adapter_info.adapterType);
	info.extra["adapter_vendor"] = std::string(view(adapter_info.vendor));
	const bool cpu_adapter = adapter_info.adapterType == WGPUAdapterType_CPU;
	wgpuAdapterInfoFreeMembers(adapter_info);

	if(!options.device.empty() && device_name.find(options.device) == std::string::npos) {
		destroy_device(out);
		throw std::runtime_error("the high-performance adapter is '" + device_name + "', not '" + options.device +
			"'; WebGPU cannot pick another one");
	}
	if(cpu_adapter && options.device.empty()) {
		destroy_device(out);
		throw std::runtime_error("only a CPU WebGPU adapter found; pass --device to use it anyway");
	}
	if(!wgpuAdapterHasFeature(out.adapter, WGPUFeatureName_TimestampQuery)) {
		destroy_device(out);
		throw std::runtime_error("adapter lacks timestamp-query, so GPU time can't be measured");
	}

	if(wgpuAdapterGetLimits(out.adapter, &out.limits) != WGPUStatus_Success) {
		destroy_device(out);
		throw std::runtime_error("wgpuAdapterGetLimits failed");
	}

	std::vector<WGPUFeatureName> features{WGPUFeatureName_TimestampQuery};
	for(auto feature: kNoapiOptionalFeatures)
		if(wgpuAdapterHasFeature(out.adapter, feature)) features.push_back(feature);

	WGPUDeviceDescriptor device_desc = WGPU_DEVICE_DESCRIPTOR_INIT;
#ifndef __EMSCRIPTEN__
	const char* device_disabled[] = {"timestamp_quantization"};
	WGPUDawnTogglesDescriptor device_toggles = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
	device_toggles.disabledToggleCount = std::size(device_disabled);
	device_toggles.disabledToggles = device_disabled;
	WGPUDawnCacheDeviceDescriptor cache_desc = WGPU_DAWN_CACHE_DEVICE_DESCRIPTOR_INIT;
	cache_desc.dawnLoadCacheDataCallbackInfo.callback = cache_load;
	cache_desc.dawnLoadCacheDataCallbackInfo.userdata1 = out.cache.get();
	cache_desc.dawnStoreCacheDataCallbackInfo.callback = cache_store;
	cache_desc.dawnStoreCacheDataCallbackInfo.userdata1 = out.cache.get();
	device_toggles.chain.next = &cache_desc.chain;
	device_desc.nextInChain = &device_toggles.chain;
#endif
	device_desc.requiredFeatureCount = features.size();
	device_desc.requiredFeatures = features.data();
	device_desc.requiredLimits = &out.limits;
	device_desc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
	device_desc.deviceLostCallbackInfo.callback = [](WGPUDevice const*, WGPUDeviceLostReason reason, WGPUStringView message, void* userdata, void*) {
		if(reason == WGPUDeviceLostReason_Destroyed || reason == WGPUDeviceLostReason_CallbackCancelled) return;
		record_error(static_cast<ErrorLog*>(userdata), "device lost", view(message));
	};
	device_desc.deviceLostCallbackInfo.userdata1 = out.errors.get();
	device_desc.uncapturedErrorCallbackInfo.callback = [](WGPUDevice const*, WGPUErrorType, WGPUStringView message, void* userdata, void*) {
		record_error(static_cast<ErrorLog*>(userdata), "error", view(message));
	};
	device_desc.uncapturedErrorCallbackInfo.userdata1 = out.errors.get();

	struct DeviceResult { WGPUDevice device = nullptr; std::string message; } device_result;
	WGPURequestDeviceCallbackInfo device_callback = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
	device_callback.mode = WGPUCallbackMode_WaitAnyOnly;
	device_callback.callback = [](WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView message, void* userdata, void*) {
		auto* result = static_cast<DeviceResult*>(userdata);
		if(status == WGPURequestDeviceStatus_Success) result->device = device;
		else result->message = std::string(view(message));
	};
	device_callback.userdata1 = &device_result;
	WGPUFutureWaitInfo device_wait{.future = wgpuAdapterRequestDevice(out.adapter, &device_desc, device_callback)};
	if(wgpuInstanceWaitAny(out.instance, 1, &device_wait, UINT64_MAX) != WGPUWaitStatus_Success || !device_result.device) {
		destroy_device(out);
		throw std::runtime_error("WebGPU device creation failed: " + device_result.message);
	}
	out.device = device_result.device;
	out.queue = wgpuDeviceGetQueue(out.device);

	std::string enabled;
	for(auto feature: features) enabled += std::format("{}{:#x}", enabled.empty() ? "" : ",", (uint32_t)feature);
	info.extra["webgpu_features"] = enabled;
	info.extra["indirect_first_instance"] = wgpuDeviceHasFeature(out.device, WGPUFeatureName_IndirectFirstInstance) ? "true" : "false";
	return out;
}

void destroy_device(Device& d) {
	if(d.queue) wgpuQueueRelease(d.queue);
	if(d.device) {
		wgpuDeviceDestroy(d.device);
		wgpuDeviceRelease(d.device);
	}
	if(d.adapter) wgpuAdapterRelease(d.adapter);
	if(d.instance) {
		wgpuInstanceProcessEvents(d.instance);
		wgpuInstanceRelease(d.instance);
	}
	d.queue = nullptr;
	d.device = nullptr;
	d.adapter = nullptr;
	d.instance = nullptr;
	d.cache.reset();
}

void check_errors(const Device& d) {
	if(d.errors->count.load() == 0) return;
	std::lock_guard lock(d.errors->mutex);
	throw std::runtime_error(std::format("Dawn reported {} error(s); first: {}", d.errors->count.load(), d.errors->first));
}

void wait(const Device& d, WGPUFuture future) {
	WGPUFutureWaitInfo info{.future = future};
	if(wgpuInstanceWaitAny(d.instance, 1, &info, UINT64_MAX) != WGPUWaitStatus_Success)
		throw std::runtime_error("wgpuInstanceWaitAny failed");
}

FrameTimestamps::FrameTimestamps(const Device& device) : device_(device) {
	WGPUQuerySetDescriptor query_desc = WGPU_QUERY_SET_DESCRIPTOR_INIT;
	query_desc.type = WGPUQueryType_Timestamp;
	query_desc.count = 2;
	queries_ = wgpuDeviceCreateQuerySet(device.device, &query_desc);
	WGPUBufferDescriptor resolve_desc = WGPU_BUFFER_DESCRIPTOR_INIT;
	resolve_desc.usage = WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc;
	resolve_desc.size = 2 * sizeof(uint64_t);
	resolve_ = wgpuDeviceCreateBuffer(device.device, &resolve_desc);
	WGPUBufferDescriptor readback_desc = WGPU_BUFFER_DESCRIPTOR_INIT;
	readback_desc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
	readback_desc.size = 2 * sizeof(uint64_t);
	readback_ = wgpuDeviceCreateBuffer(device.device, &readback_desc);
	if(!queries_ || !resolve_ || !readback_) throw std::runtime_error("creating the timestamp query set or its buffers failed");
}

FrameTimestamps::~FrameTimestamps() {
	if(readback_) wgpuBufferRelease(readback_);
	if(resolve_) wgpuBufferRelease(resolve_);
	if(queries_) wgpuQuerySetRelease(queries_);
}

void FrameTimestamps::begin(WGPUCommandEncoder encoder) {
	wgpuCommandEncoderWriteTimestamp(encoder, queries_, 0);
}

void FrameTimestamps::end(WGPUCommandEncoder encoder) {
	wgpuCommandEncoderWriteTimestamp(encoder, queries_, 1);
	wgpuCommandEncoderResolveQuerySet(encoder, queries_, 0, 2, resolve_, 0);
	wgpuCommandEncoderCopyBufferToBuffer(encoder, resolve_, 0, readback_, 0, 2 * sizeof(uint64_t));
}

void FrameTimestamps::submitted() {
	WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
	callback.mode = WGPUCallbackMode_WaitAnyOnly;
	callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* userdata, void*) {
		*static_cast<WGPUMapAsyncStatus*>(userdata) = status;
	};
	callback.userdata1 = &map_status_;
	map_status_ = WGPUMapAsyncStatus_Error;
	map_ = wgpuBufferMapAsync(readback_, WGPUMapMode_Read, 0, 2 * sizeof(uint64_t), callback);
}

double FrameTimestamps::read_ns() {
	wait(device_, map_);
	if(map_status_ != WGPUMapAsyncStatus_Success) throw std::runtime_error("mapping the timestamp readback buffer failed");
	auto* ts = static_cast<const uint64_t*>(wgpuBufferGetConstMappedRange(readback_, 0, 2 * sizeof(uint64_t)));
	// WebGPU resolves timestamps to nanoseconds
	double ns = ts[1] >= ts[0] ? (double)(ts[1] - ts[0]) : 0.0;
	wgpuBufferUnmap(readback_);
	return ns;
}

}  // namespace nab::wgpudev
