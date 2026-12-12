#include "context.h"

#include <lvk/vulkan/VulkanClasses.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <stdexcept>

namespace nab::lvkb {

	static void configure_minilog();
	[[nodiscard]] static int device_rank(lvk::HWDeviceType device_type);
	[[nodiscard]] static int select_device_index(const lvk::HWDeviceDesc* devices, uint32_t device_count, const BackendOptions& options);
	[[nodiscard]] static uint64_t query_timestamp_mask(VkPhysicalDevice physical_device, uint32_t graphics_family);
	[[nodiscard]] static std::string format_driver_version(uint32_t vendor_id, uint32_t raw_version);
	[[nodiscard]] static DeviceInfo build_device_info(const lvk::VulkanContext& vulkan_context, const VkPhysicalDeviceProperties& properties);
	[[nodiscard]] static TimestampMode resolve_timestamp_mode(const Context& context, TimestampMode requested_mode);
	[[nodiscard]] static std::optional<GpuSample> collect_slot(Frames& frames, FrameSlot& slot);

	void check_result(const lvk::Result& result, const char* operation) {
		NAB_ASSERT(operation != nullptr, "LightweightVK operation name must be non-null");
		NAB_ASSERT(operation[0] != '\0', "LightweightVK operation name must be non-empty");

		if (!result.isOk()) {
			const char* const detail = result.message != nullptr ? result.message : "(no message)";
			throw std::runtime_error(std::format("{} failed: {}", operation, detail));
		}
	}

	Context::Context(const BackendOptions& options) {
		configure_minilog();

		constexpr size_t kMaxStagingBufferBytes = 256u * 1024u * 1024u;
		constexpr uint32_t kMaxDevices = 16;
		const lvk::ContextConfig context_config {
			.enableValidation = options.validation,
			.enableValidationGpuAV = false,
			.enableValidationSync = false,
			.generateSPIRVDebugInfo = false,
			.maxStagingBufferSize = kMaxStagingBufferBytes,
		};
		auto vulkan_context = std::make_unique<lvk::VulkanContext>(context_config, nullptr);

		std::array<lvk::HWDeviceDesc, kMaxDevices> devices { };
		const uint32_t device_count = vulkan_context->queryDevices(devices.data(), kMaxDevices);
		NAB_ASSERT(device_count <= kMaxDevices, "queried device count exceeds buffer capacity");
		const int chosen_index = select_device_index(devices.data(), device_count, options);
		if (chosen_index < 0) { throw std::runtime_error("lightweightvk: no matching device"); }
		if (const lvk::Result init_result = vulkan_context->initContext(devices[static_cast<size_t>(chosen_index)]); !init_result.isOk()) {
			// LVK's destructor assumes initContext succeeded, so keep the failed context alive.
			lvk::VulkanContext* const leaked_context = vulkan_context.release();
			(void)leaked_context;
			check_result(init_result, "lvk::VulkanContext::initContext");
		}

		const VkPhysicalDeviceProperties& properties = vulkan_context->getVkPhysicalDeviceProperties();
		timestamp_ns = vulkan_context->getTimestampPeriodToMs() * 1e6;
		max_draw_indirect_count = std::max(1u, properties.limits.maxDrawIndirectCount);
		timestamp_mask = query_timestamp_mask(vulkan_context->getVkPhysicalDevice(), vulkan_context->deviceQueues_.graphicsQueueFamilyIndex);
		info = build_device_info(*vulkan_context, properties);
		lvk_context = std::move(vulkan_context);

		validate_invariants(*this);
	}

	Context::~Context() {
		if (lvk_context != nullptr) { lvk_context->wait({ }); }
	}

	lvk::Holder<lvk::ShaderModuleHandle> create_shader(Context& context, const unsigned char* spirv, size_t size_bytes, lvk::ShaderStage stage) {
		validate_invariants(context);
		NAB_ASSERT(spirv != nullptr, "SPIR-V byte pointer must be non-null");
		NAB_ASSERT(size_bytes > 0, "SPIR-V byte size must be positive");
		NAB_ASSERT(size_bytes % 4 == 0, "SPIR-V byte size must be 4-byte aligned");

		lvk::Result result;
		auto module = context.lvk_context->createShaderModule(lvk::ShaderModuleDesc(spirv, size_bytes, stage, nullptr), &result);
		check_result(result, "createShaderModule");

		NAB_ASSERT(module.valid(), "created shader module handle must be valid");
		return module;
	}

	lvk::Holder<lvk::BufferHandle> create_device_buffer(Context& context, size_t size_bytes, const void* initial_data, uint8_t extra_usage) {
		validate_invariants(context);
		NAB_ASSERT(size_bytes > 0, "device buffer size must be positive");

		lvk::Result result;
		const auto usage = static_cast<uint8_t>(lvk::BufferUsageBits_Storage | extra_usage);
		auto buffer = context.lvk_context->createBuffer({ .usage = usage, .storage = lvk::StorageType_Device, .size = size_bytes, .data = initial_data }, "nab", &result);
		check_result(result, "createBuffer");

		NAB_ASSERT(buffer.valid(), "created device buffer handle must be valid");
		return buffer;
	}

	std::vector<uint8_t> read_buffer(Context& context, lvk::BufferHandle buffer, size_t size_bytes) {
		validate_invariants(context);
		NAB_ASSERT(buffer.valid(), "source buffer handle must be initialized");
		NAB_ASSERT(size_bytes > 0, "buffer readback size must be positive");

		lvk::Result result;
		const auto host_buffer = context.lvk_context->createBuffer({ .usage = lvk::BufferUsageBits_Storage, .storage = lvk::StorageType_HostVisible, .size = size_bytes }, "nab readback", &result);
		check_result(result, "createBuffer");
		lvk::ICommandBuffer& command_buffer = context.lvk_context->acquireCommandBuffer();
		command_buffer.cmdCopyBuffer(buffer, host_buffer, 0, 0, size_bytes);
		context.lvk_context->wait(context.lvk_context->submit(command_buffer));
		std::vector<uint8_t> bytes(size_bytes);
		check_result(context.lvk_context->download(host_buffer, bytes.data(), size_bytes, 0), "download");

		NAB_ASSERT(bytes.size() == size_bytes, "readback buffer byte count must match requested size");
		return bytes;
	}

	nab::Image read_texture(Context& context, lvk::TextureHandle texture, uint32_t width, uint32_t height) {
		validate_invariants(context);
		NAB_ASSERT(texture.valid(), "source texture handle must be initialized");
		NAB_ASSERT(width > 0, "texture readback width must be positive");
		NAB_ASSERT(height > 0, "texture readback height must be positive");

		context.lvk_context->wait({ });
		nab::Image image;
		image.width = width;
		image.height = height;
		const size_t expected_bytes = static_cast<size_t>(width) * height * 4;
		image.rgba.resize(expected_bytes);
		check_result(context.lvk_context->download(texture, { .dimensions = { width, height, 1 } }, image.rgba.data()), "download");

		NAB_ASSERT(image.rgba.size() == expected_bytes, "readback RGBA buffer size must match texture extent");
		return image;
	}

	void finish(Context& context) {
		validate_invariants(context);

		lvk::ICommandBuffer& command_buffer = context.lvk_context->acquireCommandBuffer();
		context.lvk_context->wait(context.lvk_context->submit(command_buffer));

		validate_invariants(context);
	}

	void validate_invariants(const Context& context) {
		NAB_ASSERT(context.lvk_context != nullptr, "LightweightVK context must be initialized");
		NAB_ASSERT(context.timestamp_ns >= 0.0, "timestamp period must be non-negative");
		NAB_ASSERT(std::isfinite(context.timestamp_ns), "timestamp period must be finite");
		NAB_ASSERT(context.max_draw_indirect_count >= 1, "max draw indirect count must be at least 1");
		NAB_ASSERT(context.info.api == "vulkan", "LightweightVK device info API must be vulkan");
	}

	Frames::Frames(Context& owner_context, TimestampMode mode) : context(owner_context), timestamp_mode(resolve_timestamp_mode(owner_context, mode)) {
		validate_invariants(context);

		if (timestamp_mode == TimestampMode::ENABLED) {
			for (FrameSlot& slot : slots) {
				lvk::Result result;
				slot.queries = context.lvk_context->createQueryPool(2, "nab timestamps", &result);
				check_result(result, "createQueryPool");
			}
		}

		validate_invariants(*this);
	}

	Frames::~Frames() {
		NAB_ASSERT(context.lvk_context != nullptr, "owner context must outlive Frames");

		context.lvk_context->wait({ });
	}

	std::optional<GpuSample> acquire_frame(Frames& frames, uint64_t frame_index) {
		validate_invariants(frames);
		NAB_ASSERT(frames.command_buffer == nullptr, "previous frame must be submitted before acquiring next frame");

		frames.current = &frames.slots[frame_index % Frames::kInFlight];
		std::optional<GpuSample> sample;
		if (frames.current->pending) { sample = collect_slot(frames, *frames.current); }
		frames.current->frame = frame_index;

		NAB_ASSERT(frames.current != nullptr, "acquired frame slot must be non-null");
		NAB_ASSERT(!frames.current->pending, "acquired frame slot must not remain pending");
		validate_invariants(frames);
		return sample;
	}

	lvk::ICommandBuffer& begin_frame(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.current != nullptr, "frame slot must be acquired before begin_frame");
		NAB_ASSERT(frames.command_buffer == nullptr, "command buffer must not already be active");

		frames.command_buffer = &frames.context.lvk_context->acquireCommandBuffer();
		if (frames.timestamp_mode == TimestampMode::ENABLED) {
			frames.command_buffer->cmdResetQueryPool(frames.current->queries, 0, 2);
			frames.command_buffer->cmdWriteTimestamp(frames.current->queries, 0);
		}

		NAB_ASSERT(frames.command_buffer != nullptr, "acquired command buffer must be non-null");
		return *frames.command_buffer;
	}

	void submit_frame(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.current != nullptr, "frame slot must be acquired before submit_frame");
		NAB_ASSERT(frames.command_buffer != nullptr, "command buffer must be active before submit_frame");

		if (frames.timestamp_mode == TimestampMode::ENABLED) { frames.command_buffer->cmdWriteTimestamp(frames.current->queries, 1); }
		frames.current->submit_handle = frames.context.lvk_context->submit(*frames.command_buffer);
		frames.current->pending = true;
		frames.command_buffer = nullptr;

		NAB_ASSERT(frames.command_buffer == nullptr, "command buffer must be cleared after submit");
		validate_invariants(frames);
	}

	std::vector<GpuSample> drain_frames(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.command_buffer == nullptr, "cannot drain frames while command buffer is active");

		std::vector<GpuSample> samples;
		std::array<FrameSlot*, Frames::kInFlight> ordered_slots { };
		for (uint32_t i = 0; i < Frames::kInFlight; ++i) { ordered_slots[i] = &frames.slots[i]; }
		std::sort(ordered_slots.begin(), ordered_slots.end(), [](const FrameSlot* left, const FrameSlot* right) { return left->frame < right->frame; });
		for (FrameSlot* const slot : ordered_slots) {
			if (slot->pending) {
				if (const std::optional<GpuSample> sample = collect_slot(frames, *slot)) { samples.push_back(*sample); }
			}
		}

		validate_invariants(frames);
		for (const FrameSlot& slot : frames.slots) { NAB_ASSERT(!slot.pending, "all frame slots must be idle after drain_frames"); }
		return samples;
	}

	void validate_invariants(const Frames& frames) {
		lvkb::validate_invariants(frames.context);
		NAB_ASSERT(frames.command_buffer == nullptr || frames.current != nullptr, "active command buffer requires an acquired frame slot");
		if (frames.timestamp_mode == TimestampMode::ENABLED) {
			NAB_ASSERT(frames.context.timestamp_mask != 0, "enabled timestamps require non-zero timestamp mask");
			NAB_ASSERT(frames.context.timestamp_ns > 0.0, "enabled timestamps require positive timestamp period");
			for (const FrameSlot& slot : frames.slots) { NAB_ASSERT(slot.queries.valid(), "enabled timestamps require initialized query pool per slot"); }
		} else {
			for (const FrameSlot& slot : frames.slots) { NAB_ASSERT(slot.queries.empty(), "disabled timestamps must not hold query pools"); }
		}
	}

	// --- helpers ---

	static constexpr uint32_t kNvidiaVendorId = 0x10deu;

	static constexpr std::array<int, 5> kDeviceTypeRank = {
		4, // unknown (0)
		1, // HWDeviceType_Integrated (1)
		0, // HWDeviceType_Discrete (2)
		2, // HWDeviceType_External (3)
		3, // HWDeviceType_Software (4)
	};
	static_assert(lvk::HWDeviceType_Integrated == 1);
	static_assert(lvk::HWDeviceType_Discrete == 2);
	static_assert(lvk::HWDeviceType_External == 3);
	static_assert(lvk::HWDeviceType_Software == 4);
	static_assert(kDeviceTypeRank.size() == 5);

	static void configure_minilog() {
#if defined(LVK_WITH_MINILOG)
		static const bool initialized = [] {
			minilog::LogConfig log_config { };
			log_config.logLevel = minilog::Warning;
			// Keep stdout clean for benchmark JSON output.
			log_config.logLevelPrintToConsole = static_cast<minilog::eLogLevel>(minilog::FatalError + 1);
			log_config.writeIntro = false;
			log_config.writeOutro = false;
			log_config.coloredConsole = false;
			log_config.threadNames = false;
			minilog::initialize(nullptr, log_config);
			minilog::LogCallback callback { };
			const auto log_to_stderr = [](void* /*userdata*/, const char* message) {
				if (message == nullptr || message[0] == '\0') { return; }
				const size_t length = std::strlen(message);
				const char* const suffix = message[length - 1] == '\n' ? "" : "\n";
				std::fprintf(stderr, "[lvk] %s%s", message, suffix);
			};
			callback.funcs[minilog::Warning] = log_to_stderr;
			callback.funcs[minilog::FatalError] = log_to_stderr;
			minilog::callbackAdd(callback);
			return true;
		}();
		NAB_ASSERT(initialized, "minilog initialization must succeed");
#endif
	}

	static int device_rank(lvk::HWDeviceType device_type) {
		const auto table_index = static_cast<size_t>(device_type);
		const int rank = table_index < kDeviceTypeRank.size() ? kDeviceTypeRank[table_index] : 4;

		NAB_ASSERT(rank >= 0, "device rank must be non-negative");
		NAB_ASSERT(rank <= 4, "device rank must not exceed fallback rank");
		return rank;
	}

	static int select_device_index(const lvk::HWDeviceDesc* devices, uint32_t device_count, const BackendOptions& options) {
		NAB_ASSERT(devices != nullptr || device_count == 0, "device descriptor array must be non-null when non-empty");

		int chosen_index = -1;
		int best_rank = 100;
		for (uint32_t i = 0; i < device_count; ++i) {
			const std::string device_name = devices[i].name;
			if (!options.device.empty()) {
				if (device_name.find(options.device) != std::string::npos) {
					chosen_index = static_cast<int>(i);
					break;
				}
				continue;
			}
			if (devices[i].type == lvk::HWDeviceType_Software) { continue; }
			const int rank = device_rank(devices[i].type);
			if (rank < best_rank) {
				best_rank = rank;
				chosen_index = static_cast<int>(i);
			}
		}

		NAB_ASSERT(chosen_index < static_cast<int>(device_count), "chosen device index must be within enumerated range");
		return chosen_index;
	}

	static uint64_t query_timestamp_mask(VkPhysicalDevice physical_device, uint32_t graphics_family) {
		NAB_ASSERT(physical_device != VK_NULL_HANDLE, "Vulkan physical device must be non-null");

		uint32_t family_count = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, nullptr);
		std::vector<VkQueueFamilyProperties> families(family_count);
		vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, families.data());
		uint32_t valid_bits = 0;
		if (graphics_family < family_count) { valid_bits = families[graphics_family].timestampValidBits; }

		NAB_ASSERT(valid_bits <= 64, "timestamp valid bit count cannot exceed 64");
		if (valid_bits == 0) { return 0ull; }
		if (valid_bits >= 64) { return ~0ull; }
		return (1ull << valid_bits) - 1;
	}

	static std::string format_driver_version(uint32_t vendor_id, uint32_t raw_version) {
		if (vendor_id == kNvidiaVendorId) {
			const std::string formatted = std::format("{}.{}.{}.{}", (raw_version >> 22) & 0x3ffu, (raw_version >> 14) & 0xffu, (raw_version >> 6) & 0xffu, raw_version & 0x3fu);

			NAB_ASSERT(!formatted.empty(), "formatted NVIDIA driver version must be non-empty");
			return formatted;
		}

		const std::string formatted = std::format("{}.{}.{}", VK_API_VERSION_MAJOR(raw_version), VK_API_VERSION_MINOR(raw_version), VK_API_VERSION_PATCH(raw_version));

		NAB_ASSERT(!formatted.empty(), "formatted driver version must be non-empty");
		return formatted;
	}

	static DeviceInfo build_device_info(const lvk::VulkanContext& vulkan_context, const VkPhysicalDeviceProperties& properties) {
		NAB_ASSERT(properties.apiVersion != 0, "Vulkan API version must be non-zero");

		DeviceInfo info;
		info.api = "vulkan";
		info.api_version = std::format("{}.{}.{}", VK_API_VERSION_MAJOR(properties.apiVersion), VK_API_VERSION_MINOR(properties.apiVersion), VK_API_VERSION_PATCH(properties.apiVersion));
		info.device_name = properties.deviceName;
		info.vendor_id = properties.vendorID;
		info.device_id = properties.deviceID;
		info.driver_version = format_driver_version(properties.vendorID, properties.driverVersion);
		info.driver_name = vulkan_context.vkPhysicalDeviceDriverProperties_.driverName;
		info.driver_info = vulkan_context.vkPhysicalDeviceDriverProperties_.driverInfo;
		info.extra["framework"] = "lightweightvk";
		info.extra["lvk_version"] = NAB_LVK_VERSION;
		info.extra["lvk_patches"] = NAB_LVK_PATCHES; // local patches, see cmake/lightweightvk.cmake

		NAB_ASSERT(info.api == "vulkan", "populated device info API must be vulkan");
		NAB_ASSERT(!info.api_version.empty(), "populated Vulkan API version must be non-empty");
		return info;
	}

	static TimestampMode resolve_timestamp_mode(const Context& context, TimestampMode requested_mode) {
		validate_invariants(context);

		if (requested_mode == TimestampMode::DISABLED) { return TimestampMode::DISABLED; }
		if (context.timestamp_mask == 0 || context.timestamp_ns <= 0.0) { return TimestampMode::DISABLED; }
		return TimestampMode::ENABLED;
	}

	static std::optional<GpuSample> collect_slot(Frames& frames, FrameSlot& slot) {
		validate_invariants(frames);
		NAB_ASSERT(slot.pending, "collect_slot requires a pending frame slot");

		frames.context.lvk_context->wait(slot.submit_handle);
		std::optional<GpuSample> sample;
		if (frames.timestamp_mode == TimestampMode::ENABLED) {
			std::array<uint64_t, 2> timestamps { };
			const bool query_ok = frames.context.lvk_context->getQueryPoolResults(slot.queries, 0, 2, sizeof(timestamps), timestamps.data(), sizeof(uint64_t));
			if (!query_ok) { throw std::runtime_error("getQueryPoolResults failed"); }
			const uint64_t mask = frames.context.timestamp_mask;
			const uint64_t ticks = ((timestamps[1] & mask) - (timestamps[0] & mask)) & mask;
			sample = GpuSample { slot.frame, static_cast<double>(ticks) * frames.context.timestamp_ns };
		}
		slot.pending = false;

		NAB_ASSERT(!slot.pending, "collected frame slot must be marked idle");
		return sample;
	}

} // namespace nab::lvkb
