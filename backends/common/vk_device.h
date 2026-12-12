#pragma once
/// Instance and device creation shared by every backend running on Vulkan (raw Vulkan and no-api/Vulkan).
/// Each backend states its required features and extensions while selection, creation, and reported DeviceInfo stay identical across rows.

#include <nab/harness.h>

#include <volk.h>

#include <cstdint>
#include <functional>
#include <vector>

namespace vkb { struct PhysicalDevice; } // namespace vkb

namespace nab::vkdev {

	struct Requirements {
		uint32_t api_minor = 3; // Vulkan 1.<api_minor> instance and device
		VkPhysicalDeviceFeatures features { };
		VkPhysicalDeviceVulkan11Features features11 { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
		VkPhysicalDeviceVulkan12Features features12 { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
		VkPhysicalDeviceVulkan13Features features13 { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
		VkPhysicalDeviceVulkan14Features features14 { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES };
		std::vector<const char*> extensions;
		/// Extension feature structs chained into VkDeviceCreateInfo::pNext.
		/// Feature bits are not checked separately because their owning extensions are validated on the device.
		void* device_pnext = nullptr;
		/// Optional features enabled when supported by the device.
		/// Tests needing a missing optional feature throw nab::Unsupported.
		VkPhysicalDeviceFeatures optional_features { };
		/// Final hook over the selected physical device before logical device creation.
		/// Use this for optional extensions with feature structs via vkb::PhysicalDevice::enable_extension_features_if_present.
		std::function<void(vkb::PhysicalDevice&)> configure;
	};

	struct Device {
		VkInstance instance = VK_NULL_HANDLE;
		VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
		VkPhysicalDevice physical_device = VK_NULL_HANDLE;
		VkDevice device = VK_NULL_HANDLE;
		VkQueue queue = VK_NULL_HANDLE;
		uint32_t queue_family = 0;

		VkPhysicalDeviceProperties properties { };
		VkPhysicalDeviceFeatures features { }; // enabled subset rather than full device capabilities
		double timestamp_period_ns = 1.0;
		uint64_t timestamp_mask = ~0ull;

		DeviceInfo info;
	};

	/// Picks options.device by substring match, or else the first discrete then integrated GPU meeting requirements.
	/// Loads both instance-level and device-level entry points into volk.
	[[nodiscard]] Device create_device(const BackendOptions& options, const Requirements& requirements);
	void destroy_device(Device& device);
	void validate_invariants(const Device& device);

} // namespace nab::vkdev
