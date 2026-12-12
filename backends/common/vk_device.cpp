#include "vk_device.h"

#include <VkBootstrap.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::vkdev {

	struct LogicalDeviceResult {
		VkDevice device = VK_NULL_HANDLE;
		VkQueue queue = VK_NULL_HANDLE;
		uint32_t queue_family = 0;
	};

	struct TimestampConfig {
		uint64_t mask = 0;
		double period_ns = 0.0;
	};

	[[nodiscard]] static vkb::Instance create_instance(const BackendOptions& options, const Requirements& requirements);
	[[nodiscard]] static vkb::PhysicalDevice select_physical_device(const vkb::Instance& instance, const BackendOptions& options, const Requirements& requirements);
	static void enable_optional_features(vkb::PhysicalDevice& physical_device, const VkPhysicalDeviceFeatures& optional_features);
	[[nodiscard]] static LogicalDeviceResult create_logical_device(const vkb::PhysicalDevice& physical_device, void* device_pnext);
	[[nodiscard]] static TimestampConfig query_timestamp_config(VkPhysicalDevice physical_device, uint32_t queue_family, const VkPhysicalDeviceProperties& properties);
	[[nodiscard]] static DeviceInfo build_device_info(VkPhysicalDevice physical_device, const VkPhysicalDeviceProperties& properties, const VkPhysicalDeviceFeatures& features);
	static void release_handles(Device& device);
	static void check_vk(VkResult result, const char* operation);

	Device create_device(const BackendOptions& options, const Requirements& requirements) {
		NAB_ASSERT(requirements.api_minor >= 1, "Vulkan minor version must be at least 1");
		NAB_ASSERT(requirements.api_minor <= 4, "Vulkan minor version exceeds supported 1.4");
		NAB_ASSERT(requirements.features11.sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, "Vulkan 1.1 features struct has wrong sType");
		NAB_ASSERT(requirements.features12.sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, "Vulkan 1.2 features struct has wrong sType");
		NAB_ASSERT(requirements.features13.sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, "Vulkan 1.3 features struct has wrong sType");
		NAB_ASSERT(requirements.features14.sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, "Vulkan 1.4 features struct has wrong sType");

		check_vk(volkInitialize(), "volkInitialize");

		Device device;
		bool committed = false;
		NAB_DEFER(if (!committed) { release_handles(device); });

		const vkb::Instance vkb_instance = create_instance(options, requirements);
		device.instance = vkb_instance.instance;
		device.messenger = vkb_instance.debug_messenger;
		volkLoadInstance(device.instance);

		vkb::PhysicalDevice physical_device = select_physical_device(vkb_instance, options, requirements);
		enable_optional_features(physical_device, requirements.optional_features);
		if (requirements.configure) { requirements.configure(physical_device); }

		const LogicalDeviceResult logical = create_logical_device(physical_device, requirements.device_pnext);
		device.device = logical.device;
		device.physical_device = physical_device.physical_device;
		device.properties = physical_device.properties;
		device.features = physical_device.features;
		device.queue = logical.queue;
		device.queue_family = logical.queue_family;
		// Load device-level entry points straight from the driver to bypass loader dispatch.
		volkLoadDevice(device.device);

		const TimestampConfig timestamps = query_timestamp_config(device.physical_device, device.queue_family, device.properties);
		device.timestamp_mask = timestamps.mask;
		device.timestamp_period_ns = timestamps.period_ns;
		device.info = build_device_info(device.physical_device, device.properties, device.features);
		committed = true;

		validate_invariants(device);
		return device;
	}

	void destroy_device(Device& device) {
		NAB_ASSERT(device.messenger == VK_NULL_HANDLE || device.instance != VK_NULL_HANDLE, "debug messenger requires a live Vulkan instance");
		NAB_ASSERT(device.device == VK_NULL_HANDLE || device.instance != VK_NULL_HANDLE, "logical device requires a live Vulkan instance");

		if (device.device != VK_NULL_HANDLE) { validate_invariants(device); }
		release_handles(device);

		NAB_ASSERT(device.instance == VK_NULL_HANDLE, "destroyed Vulkan instance must be null");
		NAB_ASSERT(device.device == VK_NULL_HANDLE, "destroyed Vulkan device must be null");
		NAB_ASSERT(device.queue == VK_NULL_HANDLE, "destroyed Vulkan queue must be null");
	}

	void validate_invariants(const Device& device) {
		NAB_ASSERT(device.instance != VK_NULL_HANDLE, "Vulkan instance must be initialized");
		NAB_ASSERT(device.physical_device != VK_NULL_HANDLE, "Vulkan physical device must be selected");
		NAB_ASSERT(device.device != VK_NULL_HANDLE, "Vulkan logical device must be created");
		NAB_ASSERT(device.queue != VK_NULL_HANDLE, "Vulkan graphics queue must be acquired");
		NAB_ASSERT(device.queue_family != VK_QUEUE_FAMILY_IGNORED, "Vulkan graphics queue family must be resolved");
		NAB_ASSERT(device.properties.apiVersion != 0, "Vulkan device properties must be populated");
		NAB_ASSERT(device.timestamp_period_ns > 0.0, "Vulkan timestamp period must be positive");
		NAB_ASSERT(std::isfinite(device.timestamp_period_ns), "Vulkan timestamp period must be finite");
		NAB_ASSERT(device.timestamp_mask != 0, "Vulkan timestamp mask must have valid bits");
		NAB_ASSERT(device.info.api == "vulkan", "Vulkan device info API must be vulkan");
	}

	// --- helpers ---

	static constexpr uint32_t kNvidiaVendorId = 0x10DEu;
#if defined(_WIN32)
	static constexpr uint32_t kIntelVendorId = 0x8086u;
#endif

	static constexpr std::array<int, 5> kDeviceTypeRank = {
		3, // VK_PHYSICAL_DEVICE_TYPE_OTHER (0)
		1, // VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU (1)
		0, // VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU (2)
		2, // VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU (3)
		4, // VK_PHYSICAL_DEVICE_TYPE_CPU (4)
	};
	static_assert(VK_PHYSICAL_DEVICE_TYPE_OTHER == 0);
	static_assert(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU == 1);
	static_assert(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU == 2);
	static_assert(VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU == 3);
	static_assert(VK_PHYSICAL_DEVICE_TYPE_CPU == 4);
	static_assert(kDeviceTypeRank.size() == 5);

	static int device_type_rank(VkPhysicalDeviceType device_type) {
		const auto index = static_cast<size_t>(device_type);
		const int rank = index < kDeviceTypeRank.size() ? kDeviceTypeRank[index] : 4;

		NAB_ASSERT(rank >= 0, "device type rank must be non-negative");
		NAB_ASSERT(rank <= 4, "device type rank must not exceed CPU fallback rank");
		return rank;
	}

	static std::string version_string(uint32_t packed_version) {
		const std::string formatted = std::format("{}.{}.{}", VK_API_VERSION_MAJOR(packed_version), VK_API_VERSION_MINOR(packed_version), VK_API_VERSION_PATCH(packed_version));

		NAB_ASSERT(!formatted.empty(), "formatted Vulkan version must be non-empty");
		return formatted;
	}

	// Decode vendor-specific Vulkan driverVersion bit layouts.
	static std::string driver_version_string(uint32_t vendor_id, uint32_t driver_version) {
		if (vendor_id == kNvidiaVendorId) {
			// NVIDIA encodes driver versions as 10.8.8.6 bits.
			return std::format("{}.{}.{}.{}", driver_version >> 22, (driver_version >> 14) & 0xffu, (driver_version >> 6) & 0xffu, driver_version & 0x3fu);
		}
#if defined(_WIN32)
		if (vendor_id == kIntelVendorId) {
			// Intel on Windows encodes driver versions as 18.14 bits.
			return std::format("{}.{}", driver_version >> 14, driver_version & 0x3fffu);
		}
#endif
		return version_string(driver_version);
	}

	static VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT /*message_type*/, const VkDebugUtilsMessengerCallbackDataEXT* callback_data, void* /*userdata*/) {
		NAB_ASSERT(callback_data != nullptr, "Vulkan debug callback data must be non-null");

		if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT && callback_data->pMessage != nullptr) { std::fprintf(stderr, "[vulkan] %s\n", callback_data->pMessage); }
		return VK_FALSE;
	}

	static vkb::Instance create_instance(const BackendOptions& options, const Requirements& requirements) {
		NAB_ASSERT(requirements.api_minor >= 1, "Vulkan minor version must be at least 1");
		NAB_ASSERT(requirements.api_minor <= 4, "Vulkan minor version exceeds supported 1.4");

		vkb::InstanceBuilder instance_builder(vkGetInstanceProcAddr);
		instance_builder.set_app_name("no-api-bench").set_headless(true).require_api_version(1, requirements.api_minor, 0).request_validation_layers(options.validation);
		if (options.validation) { instance_builder.set_debug_callback(debug_callback); }
		const auto built = instance_builder.build();
		if (!built) { throw std::runtime_error("instance creation failed: " + built.error().message()); }

		NAB_ASSERT(built->instance != VK_NULL_HANDLE, "created Vulkan instance must be non-null");
		return *built;
	}

	static vkb::PhysicalDevice select_physical_device(const vkb::Instance& instance, const BackendOptions& options, const Requirements& requirements) {
		NAB_ASSERT(instance.instance != VK_NULL_HANDLE, "Vulkan instance must be non-null");
		NAB_ASSERT(requirements.api_minor >= 1, "Vulkan minor version must be at least 1");

		vkb::PhysicalDeviceSelector selector(instance);
		selector.set_minimum_version(1, requirements.api_minor).set_required_features(requirements.features).set_required_features_11(requirements.features11).set_required_features_12(requirements.features12).set_required_features_13(requirements.features13).add_required_extensions(requirements.extensions).allow_any_gpu_device_type(true);
		if (requirements.api_minor >= 4) { selector.set_required_features_14(requirements.features14); }
		const auto candidates = selector.select_devices();
		if (!candidates || candidates->empty()) {
			const std::string detail = candidates ? "" : ": " + candidates.error().message();
			throw std::runtime_error(std::format("no Vulkan 1.{} device with the required features and extensions{}", requirements.api_minor, detail));
		}

		std::vector<vkb::PhysicalDevice> devices = *candidates;
		if (!options.device.empty()) {
			for (const auto& candidate : devices) {
				if (candidate.name.find(options.device) != std::string::npos) {
					NAB_ASSERT(candidate.physical_device != VK_NULL_HANDLE, "matched physical device must be non-null");
					return candidate;
				}
			}
			throw std::runtime_error("no suitable Vulkan device matching '" + options.device + "'");
		}

		std::stable_sort(devices.begin(), devices.end(), [](const vkb::PhysicalDevice& left, const vkb::PhysicalDevice& right) { return device_type_rank(left.properties.deviceType) < device_type_rank(right.properties.deviceType); });
		if (devices.front().properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) { throw std::runtime_error("only CPU Vulkan devices found; pass --device to use one anyway"); }

		NAB_ASSERT(devices.front().physical_device != VK_NULL_HANDLE, "selected physical device must be non-null");
		return devices.front();
	}

	static void enable_optional_features(vkb::PhysicalDevice& physical_device, const VkPhysicalDeviceFeatures& optional_features) {
		NAB_ASSERT(physical_device.physical_device != VK_NULL_HANDLE, "Vulkan physical device must be non-null");

		// Enable features one at a time because vk-bootstrap enables each feature struct all-or-nothing.
		constexpr size_t kFeatureCount = sizeof(VkPhysicalDeviceFeatures) / sizeof(VkBool32);
		static_assert(sizeof(VkPhysicalDeviceFeatures) == kFeatureCount * sizeof(VkBool32));
		using FeatureArray = std::array<VkBool32, kFeatureCount>;
		static_assert(sizeof(FeatureArray) == sizeof(VkPhysicalDeviceFeatures));

		const FeatureArray wanted = std::bit_cast<FeatureArray>(optional_features);
		for (size_t i = 0; i < kFeatureCount; ++i) {
			NAB_ASSERT(wanted[i] == VK_FALSE || wanted[i] == VK_TRUE, "optional feature flag must be VK_FALSE or VK_TRUE");
			if (wanted[i] == VK_FALSE) { continue; }
			FeatureArray single_bits { };
			single_bits[i] = VK_TRUE;
			const VkPhysicalDeviceFeatures single_feature = std::bit_cast<VkPhysicalDeviceFeatures>(single_bits);
			(void)physical_device.enable_features_if_present(single_feature);
		}
	}

	static LogicalDeviceResult create_logical_device(const vkb::PhysicalDevice& physical_device, void* device_pnext) {
		NAB_ASSERT(physical_device.physical_device != VK_NULL_HANDLE, "Vulkan physical device must be non-null");

		vkb::DeviceBuilder device_builder(physical_device);
		if (device_pnext != nullptr) { device_builder.add_pNext(device_pnext); }
		const auto built = device_builder.build();
		if (!built) { throw std::runtime_error("device creation failed: " + built.error().message()); }

		bool committed = false;
		NAB_DEFER(if (!committed) { vkDestroyDevice(built->device, nullptr); });

		const auto queue_result = built->get_queue(vkb::QueueType::graphics);
		if (!queue_result) { throw std::runtime_error("graphics queue lookup failed: " + queue_result.error().message()); }
		const auto family_result = built->get_queue_index(vkb::QueueType::graphics);
		if (!family_result) { throw std::runtime_error("graphics queue family lookup failed: " + family_result.error().message()); }

		const LogicalDeviceResult result {
			.device = built->device,
			.queue = *queue_result,
			.queue_family = *family_result,
		};
		committed = true;

		NAB_ASSERT(result.device != VK_NULL_HANDLE, "created logical device must be non-null");
		NAB_ASSERT(result.queue != VK_NULL_HANDLE, "acquired graphics queue must be non-null");
		return result;
	}

	static TimestampConfig query_timestamp_config(VkPhysicalDevice physical_device, uint32_t queue_family, const VkPhysicalDeviceProperties& properties) {
		NAB_ASSERT(physical_device != VK_NULL_HANDLE, "Vulkan physical device must be non-null");
		NAB_ASSERT(queue_family != VK_QUEUE_FAMILY_IGNORED, "graphics queue family must be resolved");

		uint32_t family_count = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, nullptr);
		NAB_ASSERT(queue_family < family_count, "graphics queue family index out of range");
		std::vector<VkQueueFamilyProperties> families(family_count);
		vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, families.data());
		const uint32_t valid_bits = families[queue_family].timestampValidBits;
		if (valid_bits == 0) { throw std::runtime_error("graphics queue does not support timestamps"); }
		NAB_ASSERT(valid_bits <= 64, "timestamp valid bit count cannot exceed 64");

		const TimestampConfig config {
			.mask = valid_bits >= 64 ? ~0ull : ((1ull << valid_bits) - 1),
			.period_ns = static_cast<double>(properties.limits.timestampPeriod),
		};

		NAB_ASSERT(config.mask != 0, "computed timestamp mask must be non-zero");
		NAB_ASSERT(config.period_ns > 0.0, "timestamp period must be positive");
		return config;
	}

	static DeviceInfo build_device_info(VkPhysicalDevice physical_device, const VkPhysicalDeviceProperties& properties, const VkPhysicalDeviceFeatures& features) {
		NAB_ASSERT(physical_device != VK_NULL_HANDLE, "Vulkan physical device must be non-null");
		NAB_ASSERT(properties.apiVersion != 0, "Vulkan API version must be non-zero");

		VkPhysicalDeviceDriverProperties driver { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
		VkPhysicalDeviceProperties2 properties2 {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
			.pNext = &driver,
		};
		vkGetPhysicalDeviceProperties2(physical_device, &properties2);

		DeviceInfo info;
		info.api = "vulkan";
		info.api_version = version_string(properties.apiVersion);
		info.device_name = properties.deviceName;
		info.driver_name = driver.driverName;
		info.driver_info = driver.driverInfo;
		info.driver_version = driver_version_string(properties.vendorID, properties.driverVersion);
		info.vendor_id = properties.vendorID;
		info.device_id = properties.deviceID;
		info.extra["loader_version"] = version_string(volkGetInstanceVersion());
		info.extra["multi_draw_indirect"] = features.multiDrawIndirect != VK_FALSE ? "true" : "false";

		NAB_ASSERT(info.api == "vulkan", "populated device info API must be vulkan");
		NAB_ASSERT(!info.api_version.empty(), "populated Vulkan API version must be non-empty");
		return info;
	}

	static void release_handles(Device& device) {
		NAB_ASSERT(device.messenger == VK_NULL_HANDLE || device.instance != VK_NULL_HANDLE, "debug messenger requires a live Vulkan instance");
		NAB_ASSERT(device.device == VK_NULL_HANDLE || device.instance != VK_NULL_HANDLE, "logical device requires a live Vulkan instance");

		if (device.device != VK_NULL_HANDLE) {
			(void)vkDeviceWaitIdle(device.device);
			vkDestroyDevice(device.device, nullptr);
		}
		if (device.messenger != VK_NULL_HANDLE) { vkDestroyDebugUtilsMessengerEXT(device.instance, device.messenger, nullptr); }
		if (device.instance != VK_NULL_HANDLE) { vkDestroyInstance(device.instance, nullptr); }
		device = { };

		NAB_ASSERT(device.instance == VK_NULL_HANDLE, "released Vulkan instance must be null");
		NAB_ASSERT(device.device == VK_NULL_HANDLE, "released Vulkan device must be null");
	}

	static void check_vk(VkResult result, const char* operation) {
		NAB_ASSERT(operation != nullptr, "Vulkan operation name must be non-null");

		if (result != VK_SUCCESS) { throw std::runtime_error(std::format("{} failed with VkResult {}", operation, static_cast<int>(result))); }
	}

} // namespace nab::vkdev
