#include "wgpu_device.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
#include <unistd.h>
#endif

#ifndef NAB_DAWN_VERSION
#define NAB_DAWN_VERSION "unknown"
#endif

namespace nab::wgpudev {

	struct AdapterSummary {
		DeviceInfo info;
		std::string device_name;
		bool is_cpu = false;
	};

	static constexpr uint32_t kTimestampQueryCount = 2;
	static constexpr uint64_t kTimestampBufferBytes = kTimestampQueryCount * sizeof(uint64_t);
	static_assert(kTimestampBufferBytes == 16);

#ifndef __EMSCRIPTEN__
	[[nodiscard]] static int enable_native_validation();
	static void restore_stdout(int saved_fd);
#endif
	[[nodiscard]] static WGPUInstance create_instance();
	[[nodiscard]] static WGPUAdapter request_adapter(WGPUInstance instance);
	[[nodiscard]] static AdapterSummary query_adapter_summary(WGPUAdapter adapter);
	static void validate_adapter_selection(WGPUAdapter adapter, const AdapterSummary& summary, const BackendOptions& options);
	[[nodiscard]] static std::vector<WGPUFeatureName> collect_device_features(WGPUAdapter adapter);
	[[nodiscard]] static WGPUDevice request_device(const Device& device, const std::vector<WGPUFeatureName>& features);
	[[nodiscard]] static std::string format_enabled_features(const std::vector<WGPUFeatureName>& features);
	static void release_handles(Device& device);
	static void release_timestamp_handles(FrameTimestamps& timestamps);

	Device create_device(const BackendOptions& options) {
#ifdef __EMSCRIPTEN__
		// Chrome launches with allow_unsafe_apis and unquantized timestamps instead of Dawn toggles.
		(void)options.validation;
#else
		int saved_stdout_fd = -1;
		NAB_DEFER(restore_stdout(saved_stdout_fd));
		if (options.validation) { saved_stdout_fd = enable_native_validation(); }
#endif

		Device device;
		device.errors = std::make_unique<ErrorLog>();
		device.cache = std::make_unique<BlobCache>();
		bool committed = false;
		NAB_DEFER(if (!committed) { release_handles(device); });

		device.instance = create_instance();
		device.adapter = request_adapter(device.instance);
		const AdapterSummary summary = query_adapter_summary(device.adapter);
		device.info = summary.info;
		validate_adapter_selection(device.adapter, summary, options);

		if (wgpuAdapterGetLimits(device.adapter, &device.limits) != WGPUStatus_Success) { throw std::runtime_error("wgpuAdapterGetLimits failed"); }

		const std::vector<WGPUFeatureName> features = collect_device_features(device.adapter);
		device.device = request_device(device, features);
		device.queue = wgpuDeviceGetQueue(device.device);
		if (device.queue == nullptr) { throw std::runtime_error("wgpuDeviceGetQueue failed"); }

		device.info.extra["webgpu_features"] = format_enabled_features(features);
		const bool has_first_instance = wgpuDeviceHasFeature(device.device, WGPUFeatureName_IndirectFirstInstance) != WGPU_FALSE;
		device.info.extra["indirect_first_instance"] = has_first_instance ? "true" : "false";
		committed = true;

		validate_invariants(device);
		return device;
	}

	void destroy_device(Device& device) {
		NAB_ASSERT(device.queue == nullptr || device.device != nullptr, "WebGPU queue requires a live device");
		NAB_ASSERT(device.device == nullptr || device.adapter != nullptr, "WebGPU device requires a live adapter");
		NAB_ASSERT(device.adapter == nullptr || device.instance != nullptr, "WebGPU adapter requires a live instance");

		if (device.device != nullptr) { validate_invariants(device); }
		release_handles(device);

		NAB_ASSERT(device.queue == nullptr, "destroyed WebGPU queue must be null");
		NAB_ASSERT(device.device == nullptr, "destroyed WebGPU device must be null");
		NAB_ASSERT(device.adapter == nullptr, "destroyed WebGPU adapter must be null");
		NAB_ASSERT(device.instance == nullptr, "destroyed WebGPU instance must be null");
	}

	void check_errors(const Device& device) {
		validate_invariants(device);
		NAB_ASSERT(device.errors != nullptr, "WebGPU error log must be allocated");

		if (device.errors->count.load() == 0) { return; }
		const std::lock_guard lock(device.errors->mutex);
		throw std::runtime_error(std::format("Dawn reported {} error(s); first: {}", device.errors->count.load(), device.errors->first));
	}

	void wait(const Device& device, WGPUFuture future) {
		validate_invariants(device);
		NAB_ASSERT(future.id != 0, "WebGPU future id must be non-zero");

		WGPUFutureWaitInfo wait_info = WGPU_FUTURE_WAIT_INFO_INIT;
		wait_info.future = future;
		if (wgpuInstanceWaitAny(device.instance, 1, &wait_info, UINT64_MAX) != WGPUWaitStatus_Success) { throw std::runtime_error("wgpuInstanceWaitAny failed"); }

		NAB_ASSERT(wait_info.completed != WGPU_FALSE, "waited WebGPU future must be completed");
	}

	void validate_invariants(const Device& device) {
		NAB_ASSERT(device.instance != nullptr, "WebGPU instance must be initialized");
		NAB_ASSERT(device.adapter != nullptr, "WebGPU adapter must be acquired");
		NAB_ASSERT(device.device != nullptr, "WebGPU device must be created");
		NAB_ASSERT(device.queue != nullptr, "WebGPU queue must be acquired");
		NAB_ASSERT(device.errors != nullptr, "WebGPU error log must be allocated");
		NAB_ASSERT(device.cache != nullptr, "WebGPU blob cache must be allocated");
		NAB_ASSERT(device.limits.maxBufferSize > 0, "WebGPU adapter limits must be queried");
		NAB_ASSERT(device.info.api == "webgpu", "WebGPU device info API must be webgpu");
	}

	FrameTimestamps::FrameTimestamps(const Device& owner_device) : device(owner_device) {
		validate_invariants(device);

		bool committed = false;
		NAB_DEFER(if (!committed) { release_timestamp_handles(*this); });

		WGPUQuerySetDescriptor query_descriptor = WGPU_QUERY_SET_DESCRIPTOR_INIT;
		query_descriptor.type = WGPUQueryType_Timestamp;
		query_descriptor.count = kTimestampQueryCount;
		queries = wgpuDeviceCreateQuerySet(device.device, &query_descriptor);

		WGPUBufferDescriptor resolve_descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
		resolve_descriptor.usage = WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc;
		resolve_descriptor.size = kTimestampBufferBytes;
		resolve_buffer = wgpuDeviceCreateBuffer(device.device, &resolve_descriptor);

		WGPUBufferDescriptor readback_descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
		readback_descriptor.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
		readback_descriptor.size = kTimestampBufferBytes;
		readback_buffer = wgpuDeviceCreateBuffer(device.device, &readback_descriptor);

		if (queries == nullptr || resolve_buffer == nullptr || readback_buffer == nullptr) { throw std::runtime_error("creating the timestamp query set or its buffers failed"); }
		committed = true;

		validate_invariants(*this);
	}

	FrameTimestamps::~FrameTimestamps() {
		validate_invariants(*this);

		release_timestamp_handles(*this);

		NAB_ASSERT(readback_buffer == nullptr, "released timestamp readback buffer must be null");
		NAB_ASSERT(resolve_buffer == nullptr, "released timestamp resolve buffer must be null");
		NAB_ASSERT(queries == nullptr, "released timestamp query set must be null");
	}

	void FrameTimestamps::begin(WGPUCommandEncoder encoder) {
		validate_invariants(*this);
		NAB_ASSERT(encoder != nullptr, "command encoder must be non-null");
		NAB_ASSERT(map_future.id == 0, "timestamp map must be consumed before reuse");

		wgpuCommandEncoderWriteTimestamp(encoder, queries, 0);
	}

	void FrameTimestamps::end(WGPUCommandEncoder encoder) {
		validate_invariants(*this);
		NAB_ASSERT(encoder != nullptr, "command encoder must be non-null");
		NAB_ASSERT(map_future.id == 0, "timestamp map must not be pending during end");

		wgpuCommandEncoderWriteTimestamp(encoder, queries, 1);
		wgpuCommandEncoderResolveQuerySet(encoder, queries, 0, kTimestampQueryCount, resolve_buffer, 0);
		wgpuCommandEncoderCopyBufferToBuffer(encoder, resolve_buffer, 0, readback_buffer, 0, kTimestampBufferBytes);
	}

	void FrameTimestamps::submitted() {
		validate_invariants(*this);
		NAB_ASSERT(map_future.id == 0, "timestamp map must not already be pending");

		WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
		callback.mode = WGPUCallbackMode_WaitAnyOnly;
		callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* userdata, void*) { *static_cast<WGPUMapAsyncStatus*>(userdata) = status; };
		callback.userdata1 = &map_status;
		map_status = WGPUMapAsyncStatus_Error;
		map_future = wgpuBufferMapAsync(readback_buffer, WGPUMapMode_Read, 0, kTimestampBufferBytes, callback);

		NAB_ASSERT(map_future.id != 0, "timestamp map future must be non-zero");
	}

	double FrameTimestamps::read_ns() {
		validate_invariants(*this);
		NAB_ASSERT(map_future.id != 0, "timestamp map must be submitted before readback");

		const WGPUFuture pending_future = map_future;
		map_future = WGPU_FUTURE_INIT;
		wait(device, pending_future);
		if (map_status != WGPUMapAsyncStatus_Success) { throw std::runtime_error("mapping the timestamp readback buffer failed"); }
		NAB_DEFER(wgpuBufferUnmap(readback_buffer));

		const auto* timestamps = static_cast<const uint64_t*>(wgpuBufferGetConstMappedRange(readback_buffer, 0, kTimestampBufferBytes));
		if (timestamps == nullptr) { throw std::runtime_error("reading mapped timestamp readback buffer failed"); }
		// WebGPU resolves timestamps directly to nanoseconds.
		const double elapsed_ns = timestamps[1] >= timestamps[0] ? static_cast<double>(timestamps[1] - timestamps[0]) : 0.0;

		NAB_ASSERT(elapsed_ns >= 0.0, "elapsed GPU time must be non-negative");
		NAB_ASSERT(map_future.id == 0, "timestamp map future must be cleared after readback");
		return elapsed_ns;
	}

	void validate_invariants(const FrameTimestamps& timestamps) {
		wgpudev::validate_invariants(timestamps.device);
		NAB_ASSERT(timestamps.queries != nullptr, "timestamp query set must be allocated");
		NAB_ASSERT(timestamps.resolve_buffer != nullptr, "timestamp resolve buffer must be allocated");
		NAB_ASSERT(timestamps.readback_buffer != nullptr, "timestamp readback buffer must be allocated");
	}

	// --- helpers ---

	// Optional features requested by no-api's gpuSetupDefaultWebGPUEXT so both WebGPU rows share one device config.
	static constexpr std::array<WGPUFeatureName, 7> kNoapiOptionalFeatures = {
		WGPUFeatureName_Depth32FloatStencil8,
		WGPUFeatureName_DualSourceBlending,
		WGPUFeatureName_IndirectFirstInstance,
		WGPUFeatureName_TextureFormatsTier1,
		WGPUFeatureName_TextureCompressionBC,
		WGPUFeatureName_TextureCompressionETC2,
		WGPUFeatureName_TextureCompressionASTC,
	};

	static constexpr std::array<const char*, 5> kAdapterTypeNames = {
		"unknown", // 0 (undefined)
		"discrete", // WGPUAdapterType_DiscreteGPU (1)
		"integrated", // WGPUAdapterType_IntegratedGPU (2)
		"cpu", // WGPUAdapterType_CPU (3)
		"unknown", // WGPUAdapterType_Unknown (4)
	};
	static_assert(WGPUAdapterType_DiscreteGPU == 1);
	static_assert(WGPUAdapterType_IntegratedGPU == 2);
	static_assert(WGPUAdapterType_CPU == 3);
	static_assert(WGPUAdapterType_Unknown == 4);
	static_assert(kAdapterTypeNames.size() == 5);

	static std::string_view string_view_from_wgpu(WGPUStringView text) {
		if (text.data == nullptr) { return { }; }
		if (text.length == WGPU_STRLEN) { return std::string_view(text.data); }
		return std::string_view(text.data, text.length);
	}

	static const char* adapter_type_name(WGPUAdapterType adapter_type) {
		const auto index = static_cast<size_t>(adapter_type);
		const char* name = index < kAdapterTypeNames.size() ? kAdapterTypeNames[index] : "unknown";

		NAB_ASSERT(name != nullptr, "adapter type name must be non-null");
		return name;
	}

	static void record_error(ErrorLog* log, std::string_view kind, std::string_view message) {
		NAB_ASSERT(log != nullptr, "WebGPU error log pointer must be non-null");
		NAB_ASSERT(!kind.empty(), "WebGPU error kind must be non-empty");

		std::fprintf(stderr, "[dawn %.*s] %.*s\n", static_cast<int>(kind.size()), kind.data(), static_cast<int>(message.size()), message.data());
		const std::lock_guard lock(log->mutex);
		if (log->count++ == 0) { log->first = std::format("{}: {}", kind, message); }

		NAB_ASSERT(log->count.load() > 0, "recorded WebGPU error count must be positive");
	}

	static void on_device_lost(WGPUDevice const* /*device*/, WGPUDeviceLostReason reason, WGPUStringView message, void* userdata, void* /*userdata2*/) {
		NAB_ASSERT(userdata != nullptr, "device lost callback userdata must be non-null");

		if (reason == WGPUDeviceLostReason_Destroyed || reason == WGPUDeviceLostReason_CallbackCancelled) { return; }
		record_error(static_cast<ErrorLog*>(userdata), "device lost", string_view_from_wgpu(message));
	}

	static void on_uncaptured_error(WGPUDevice const* /*device*/, WGPUErrorType /*error_type*/, WGPUStringView message, void* userdata, void* /*userdata2*/) {
		NAB_ASSERT(userdata != nullptr, "uncaptured error callback userdata must be non-null");

		record_error(static_cast<ErrorLog*>(userdata), "error", string_view_from_wgpu(message));
	}

#ifndef __EMSCRIPTEN__
	static constexpr std::array<const char*, 9> kBackendTypeNames = {
		"other", // WGPUBackendType_Undefined (0)
		"other", // WGPUBackendType_Null (1)
		"other", // WGPUBackendType_WebGPU (2)
		"other", // WGPUBackendType_D3D11 (3)
		"d3d12", // WGPUBackendType_D3D12 (4)
		"metal", // WGPUBackendType_Metal (5)
		"vulkan", // WGPUBackendType_Vulkan (6)
		"other", // WGPUBackendType_OpenGL (7)
		"other", // WGPUBackendType_OpenGLES (8)
	};
	static_assert(WGPUBackendType_D3D12 == 4);
	static_assert(WGPUBackendType_Metal == 5);
	static_assert(WGPUBackendType_Vulkan == 6);
	static_assert(kBackendTypeNames.size() == 9);

	static int enable_native_validation() {
		// Route Vulkan loader validation logs to stderr so stdout stays pure benchmark JSON.
		if (setenv("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation", 1) != 0) { throw std::runtime_error("failed to set VK_INSTANCE_LAYERS"); }
		if (setenv("VK_KHRONOS_VALIDATION_LOG_FILENAME", "/dev/stderr", 1) != 0) { throw std::runtime_error("failed to set VK_KHRONOS_VALIDATION_LOG_FILENAME"); }
		int saved_fd = -1;
#if defined(__unix__) || defined(__APPLE__)
		(void)std::fflush(stdout);
		saved_fd = dup(STDOUT_FILENO);
		if (saved_fd >= 0) { (void)dup2(STDERR_FILENO, STDOUT_FILENO); }
#endif

		NAB_ASSERT(saved_fd >= -1, "saved stdout descriptor must be -1 or non-negative");
		return saved_fd;
	}

	static void restore_stdout(int saved_fd) {
		NAB_ASSERT(saved_fd >= -1, "saved stdout descriptor must be -1 or non-negative");

#if defined(__unix__) || defined(__APPLE__)
		if (saved_fd >= 0) {
			(void)std::fflush(stdout);
			(void)dup2(saved_fd, STDOUT_FILENO);
			(void)close(saved_fd);
		}
#else
		(void)saved_fd;
#endif
	}

	static size_t cache_load(size_t key_size, const uint8_t* key, size_t value_size, uint8_t* value, void* userdata, void* /*userdata2*/) {
		NAB_ASSERT(userdata != nullptr, "blob cache userdata must be non-null");
		NAB_ASSERT(key != nullptr || key_size == 0, "blob cache key must be non-null when non-empty");

		auto* cache = static_cast<BlobCache*>(userdata);
		const std::lock_guard lock(cache->mutex);
		const std::string key_text = key_size > 0 ? std::string(reinterpret_cast<const char*>(key), key_size) : std::string();
		const auto entry = cache->entries.find(key_text);
		if (entry == cache->entries.end()) { return 0; }
		if (value != nullptr && value_size >= entry->second.size()) { std::memcpy(value, entry->second.data(), entry->second.size()); }
		return entry->second.size();
	}

	static void cache_store(size_t key_size, const uint8_t* key, size_t value_size, const uint8_t* value, void* userdata, void* /*userdata2*/) {
		NAB_ASSERT(userdata != nullptr, "blob cache userdata must be non-null");
		NAB_ASSERT(key != nullptr || key_size == 0, "blob cache key must be non-null when non-empty");
		NAB_ASSERT(value != nullptr || value_size == 0, "blob cache value must be non-null when non-empty");

		auto* cache = static_cast<BlobCache*>(userdata);
		const std::lock_guard lock(cache->mutex);
		const std::string key_text = key_size > 0 ? std::string(reinterpret_cast<const char*>(key), key_size) : std::string();
		auto& slot = cache->entries[key_text];
		if (value_size > 0) {
			slot.assign(value, value + value_size);
		} else {
			slot.clear();
		}
	}

	static const char* backend_type_name(WGPUBackendType backend_type) {
		const auto index = static_cast<size_t>(backend_type);
		const char* name = index < kBackendTypeNames.size() ? kBackendTypeNames[index] : "other";

		NAB_ASSERT(name != nullptr, "backend type name must be non-null");
		return name;
	}
#endif

	static WGPUInstance create_instance() {
#ifndef __EMSCRIPTEN__
		const char* instance_toggles[] = { "allow_unsafe_apis" };
		WGPUDawnTogglesDescriptor instance_toggle_descriptor = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
		instance_toggle_descriptor.enabledToggleCount = std::size(instance_toggles);
		instance_toggle_descriptor.enabledToggles = instance_toggles;
#endif
		const std::array<WGPUInstanceFeatureName, 1> instance_features = { WGPUInstanceFeatureName_TimedWaitAny };
		WGPUInstanceDescriptor instance_descriptor = WGPU_INSTANCE_DESCRIPTOR_INIT;
#ifndef __EMSCRIPTEN__
		instance_descriptor.nextInChain = &instance_toggle_descriptor.chain;
#endif
		instance_descriptor.requiredFeatureCount = instance_features.size();
		instance_descriptor.requiredFeatures = instance_features.data();

		const WGPUInstance instance = wgpuCreateInstance(&instance_descriptor);
		if (instance == nullptr) { throw std::runtime_error("wgpuCreateInstance failed"); }

		NAB_ASSERT(instance != nullptr, "created WebGPU instance must be non-null");
		return instance;
	}

	static WGPUAdapter request_adapter(WGPUInstance instance) {
		NAB_ASSERT(instance != nullptr, "WebGPU instance must be non-null");

		WGPURequestAdapterOptions adapter_options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
		adapter_options.featureLevel = WGPUFeatureLevel_Core;
		adapter_options.powerPreference = WGPUPowerPreference_HighPerformance;
#if defined(__APPLE__)
		adapter_options.backendType = WGPUBackendType_Metal;
#elif !defined(__EMSCRIPTEN__)
		adapter_options.backendType = WGPUBackendType_Vulkan;
#endif

		struct AdapterResult {
			WGPUAdapter adapter = nullptr;
			std::string message;
		};
		AdapterResult adapter_result;
		WGPURequestAdapterCallbackInfo adapter_callback = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
		adapter_callback.mode = WGPUCallbackMode_WaitAnyOnly;
		adapter_callback.callback = [](WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView message, void* userdata, void*) {
			auto* result = static_cast<AdapterResult*>(userdata);
			if (status == WGPURequestAdapterStatus_Success) {
				result->adapter = adapter;
			} else {
				result->message = std::string(string_view_from_wgpu(message));
			}
		};
		adapter_callback.userdata1 = &adapter_result;

		WGPUFutureWaitInfo adapter_wait = WGPU_FUTURE_WAIT_INFO_INIT;
		adapter_wait.future = wgpuInstanceRequestAdapter(instance, &adapter_options, adapter_callback);
		if (wgpuInstanceWaitAny(instance, 1, &adapter_wait, UINT64_MAX) != WGPUWaitStatus_Success || adapter_result.adapter == nullptr) { throw std::runtime_error("no WebGPU adapter: " + adapter_result.message); }

		NAB_ASSERT(adapter_result.adapter != nullptr, "acquired WebGPU adapter must be non-null");
		return adapter_result.adapter;
	}

	static AdapterSummary query_adapter_summary(WGPUAdapter adapter) {
		NAB_ASSERT(adapter != nullptr, "WebGPU adapter must be non-null");

		WGPUAdapterInfo adapter_info = WGPU_ADAPTER_INFO_INIT;
		if (wgpuAdapterGetInfo(adapter, &adapter_info) != WGPUStatus_Success) { throw std::runtime_error("wgpuAdapterGetInfo failed"); }
		NAB_DEFER(wgpuAdapterInfoFreeMembers(adapter_info));

		const std::string_view raw_device = string_view_from_wgpu(adapter_info.device);
		const std::string_view description = string_view_from_wgpu(adapter_info.description);
		AdapterSummary summary;
		summary.info.api = "webgpu";
#ifdef __EMSCRIPTEN__
		summary.info.api_version = "browser";
		// Chrome masks adapter_info.device to a PCI id while description holds the GPU name.
		summary.info.extra["browser_device"] = std::string(raw_device);
		summary.device_name = std::string(description.empty() ? raw_device : description);
#else
		summary.info.api_version = "dawn chromium/" NAB_DAWN_VERSION;
		summary.device_name = std::string(raw_device);
#endif
		summary.info.device_name = summary.device_name;
		summary.info.driver_name = std::string(string_view_from_wgpu(adapter_info.architecture));
		summary.info.driver_info = std::string(description);
		summary.info.vendor_id = adapter_info.vendorID;
		summary.info.device_id = adapter_info.deviceID;
#ifndef __EMSCRIPTEN__
		summary.info.extra["dawn_backend"] = backend_type_name(adapter_info.backendType);
#endif
		summary.info.extra["adapter_type"] = adapter_type_name(adapter_info.adapterType);
		summary.info.extra["adapter_vendor"] = std::string(string_view_from_wgpu(adapter_info.vendor));
		summary.is_cpu = adapter_info.adapterType == WGPUAdapterType_CPU;

		NAB_ASSERT(summary.info.api == "webgpu", "adapter summary API must be webgpu");
		return summary;
	}

	static void validate_adapter_selection(WGPUAdapter adapter, const AdapterSummary& summary, const BackendOptions& options) {
		NAB_ASSERT(adapter != nullptr, "WebGPU adapter must be non-null");
		NAB_ASSERT(summary.info.api == "webgpu", "adapter summary API must be webgpu");

		if (!options.device.empty() && summary.device_name.find(options.device) == std::string::npos) { throw std::runtime_error("the high-performance adapter is '" + summary.device_name + "', not '" + options.device + "'; WebGPU cannot pick another one"); }
		if (summary.is_cpu && options.device.empty()) { throw std::runtime_error("only a CPU WebGPU adapter found; pass --device to use it anyway"); }
		if (wgpuAdapterHasFeature(adapter, WGPUFeatureName_TimestampQuery) == WGPU_FALSE) { throw std::runtime_error("adapter lacks timestamp-query, so GPU time can't be measured"); }

		NAB_ASSERT(wgpuAdapterHasFeature(adapter, WGPUFeatureName_TimestampQuery) != WGPU_FALSE, "validated adapter must support timestamp queries");
	}

	static std::vector<WGPUFeatureName> collect_device_features(WGPUAdapter adapter) {
		NAB_ASSERT(adapter != nullptr, "WebGPU adapter must be non-null");

		std::vector<WGPUFeatureName> features { WGPUFeatureName_TimestampQuery };
		for (const WGPUFeatureName feature : kNoapiOptionalFeatures) {
			if (wgpuAdapterHasFeature(adapter, feature) != WGPU_FALSE) { features.push_back(feature); }
		}

		NAB_ASSERT(!features.empty(), "device feature list must include timestamp query");
		NAB_ASSERT(features.front() == WGPUFeatureName_TimestampQuery, "first device feature must be timestamp query");
		return features;
	}

	static WGPUDevice request_device(const Device& device, const std::vector<WGPUFeatureName>& features) {
		NAB_ASSERT(device.instance != nullptr, "WebGPU instance must be non-null");
		NAB_ASSERT(device.adapter != nullptr, "WebGPU adapter must be non-null");
		NAB_ASSERT(device.errors != nullptr, "WebGPU error log must be allocated");
		NAB_ASSERT(device.cache != nullptr, "WebGPU blob cache must be allocated");
		NAB_ASSERT(!features.empty(), "WebGPU device feature list must be non-empty");

		WGPUDeviceDescriptor device_descriptor = WGPU_DEVICE_DESCRIPTOR_INIT;
#ifndef __EMSCRIPTEN__
		const char* device_disabled[] = { "timestamp_quantization" };
		WGPUDawnTogglesDescriptor device_toggles = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
		device_toggles.disabledToggleCount = std::size(device_disabled);
		device_toggles.disabledToggles = device_disabled;
		WGPUDawnCacheDeviceDescriptor cache_descriptor = WGPU_DAWN_CACHE_DEVICE_DESCRIPTOR_INIT;
		cache_descriptor.dawnLoadCacheDataCallbackInfo.callback = cache_load;
		cache_descriptor.dawnLoadCacheDataCallbackInfo.userdata1 = device.cache.get();
		cache_descriptor.dawnStoreCacheDataCallbackInfo.callback = cache_store;
		cache_descriptor.dawnStoreCacheDataCallbackInfo.userdata1 = device.cache.get();
		device_toggles.chain.next = &cache_descriptor.chain;
		device_descriptor.nextInChain = &device_toggles.chain;
#endif
		device_descriptor.requiredFeatureCount = features.size();
		device_descriptor.requiredFeatures = features.data();
		device_descriptor.requiredLimits = &device.limits;
		device_descriptor.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
		device_descriptor.deviceLostCallbackInfo.callback = on_device_lost;
		device_descriptor.deviceLostCallbackInfo.userdata1 = device.errors.get();
		device_descriptor.uncapturedErrorCallbackInfo.callback = on_uncaptured_error;
		device_descriptor.uncapturedErrorCallbackInfo.userdata1 = device.errors.get();

		struct DeviceResult {
			WGPUDevice device = nullptr;
			std::string message;
		};
		DeviceResult device_result;
		WGPURequestDeviceCallbackInfo device_callback = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
		device_callback.mode = WGPUCallbackMode_WaitAnyOnly;
		device_callback.callback = [](WGPURequestDeviceStatus status, WGPUDevice created_device, WGPUStringView message, void* userdata, void*) {
			auto* result = static_cast<DeviceResult*>(userdata);
			if (status == WGPURequestDeviceStatus_Success) {
				result->device = created_device;
			} else {
				result->message = std::string(string_view_from_wgpu(message));
			}
		};
		device_callback.userdata1 = &device_result;

		WGPUFutureWaitInfo device_wait = WGPU_FUTURE_WAIT_INFO_INIT;
		device_wait.future = wgpuAdapterRequestDevice(device.adapter, &device_descriptor, device_callback);
		if (wgpuInstanceWaitAny(device.instance, 1, &device_wait, UINT64_MAX) != WGPUWaitStatus_Success || device_result.device == nullptr) { throw std::runtime_error("WebGPU device creation failed: " + device_result.message); }

		NAB_ASSERT(device_result.device != nullptr, "created WebGPU device must be non-null");
		return device_result.device;
	}

	static std::string format_enabled_features(const std::vector<WGPUFeatureName>& features) {
		NAB_ASSERT(!features.empty(), "enabled WebGPU feature list must be non-empty");

		std::string enabled;
		for (const WGPUFeatureName feature : features) {
			const char* separator = enabled.empty() ? "" : ",";
			enabled += std::format("{}{:#x}", separator, static_cast<uint32_t>(feature));
		}

		NAB_ASSERT(!enabled.empty(), "formatted WebGPU feature list must be non-empty");
		return enabled;
	}

	static void release_handles(Device& device) {
		NAB_ASSERT(device.queue == nullptr || device.device != nullptr, "WebGPU queue requires a live device");
		NAB_ASSERT(device.adapter == nullptr || device.instance != nullptr, "WebGPU adapter requires a live instance");

		if (device.queue != nullptr) { wgpuQueueRelease(device.queue); }
		if (device.device != nullptr) {
			wgpuDeviceDestroy(device.device);
			wgpuDeviceRelease(device.device);
		}
		if (device.adapter != nullptr) { wgpuAdapterRelease(device.adapter); }
		if (device.instance != nullptr) {
			wgpuInstanceProcessEvents(device.instance);
			wgpuInstanceRelease(device.instance);
		}
		device.queue = nullptr;
		device.device = nullptr;
		device.adapter = nullptr;
		device.instance = nullptr;
		device.cache.reset();

		NAB_ASSERT(device.queue == nullptr, "released WebGPU queue must be null");
		NAB_ASSERT(device.device == nullptr, "released WebGPU device must be null");
		NAB_ASSERT(device.adapter == nullptr, "released WebGPU adapter must be null");
		NAB_ASSERT(device.instance == nullptr, "released WebGPU instance must be null");
	}

	static void release_timestamp_handles(FrameTimestamps& timestamps) {
		if (timestamps.readback_buffer != nullptr) {
			wgpuBufferRelease(timestamps.readback_buffer);
			timestamps.readback_buffer = nullptr;
		}
		if (timestamps.resolve_buffer != nullptr) {
			wgpuBufferRelease(timestamps.resolve_buffer);
			timestamps.resolve_buffer = nullptr;
		}
		if (timestamps.queries != nullptr) {
			wgpuQuerySetRelease(timestamps.queries);
			timestamps.queries = nullptr;
		}
		timestamps.map_future = WGPU_FUTURE_INIT;

		NAB_ASSERT(timestamps.readback_buffer == nullptr, "released timestamp readback buffer must be null");
		NAB_ASSERT(timestamps.resolve_buffer == nullptr, "released timestamp resolve buffer must be null");
		NAB_ASSERT(timestamps.queries == nullptr, "released timestamp query set must be null");
	}

} // namespace nab::wgpudev
