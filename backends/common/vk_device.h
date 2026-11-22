#pragma once
// Instance and device creation shared by every backend that runs on Vulkan (raw Vulkan,
// no-api/Vulkan, ...). Each backend states what it needs from the device; selection, creation and
// the DeviceInfo reported in the results are the same code for all of them, so two Vulkan rows
// never differ in which device they picked or how it was set up beyond what each API requires.

#include <volk.h>

#include <nab/harness.h>

#include <functional>
#include <vector>

namespace vkb { struct PhysicalDevice; }

namespace nab::vkdev {

struct Requirements {
	uint32_t api_minor = 3;  // Vulkan 1.<api_minor> instance and device
	VkPhysicalDeviceFeatures features{};
	VkPhysicalDeviceVulkan11Features features11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
	VkPhysicalDeviceVulkan12Features features12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
	VkPhysicalDeviceVulkan13Features features13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
	VkPhysicalDeviceVulkan14Features features14{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
	std::vector<const char*> extensions;
	// Extension feature structs for VkDeviceCreateInfo, as a pNext chain. Not checked against the
	// device: the extensions they belong to are, and a device that has those has the bits.
	void* device_pnext = nullptr;
	// Enabled when the device has them; tests that need one throw nab::Unsupported otherwise
	VkPhysicalDeviceFeatures optional_features{};
	// Last say over the chosen device before it is created, for optional extensions that come with
	// feature structs (vkb::PhysicalDevice::enable_extension_features_if_present)
	std::function<void(vkb::PhysicalDevice&)> configure;
};

struct Device {
	VkInstance instance = VK_NULL_HANDLE;
	VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
	VkPhysicalDevice physical_device = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	uint32_t queue_family = 0;

	VkPhysicalDeviceProperties properties{};
	VkPhysicalDeviceFeatures features{};  // what was enabled, not everything the device has
	double timestamp_period_ns = 1.0;
	uint64_t timestamp_mask = ~0ull;

	DeviceInfo info;
};

// Picks options.device by name, or else the first discrete, then integrated, ... GPU that meets
// the requirements. Loads instance- and device-level entry points into volk.
Device create_device(const BackendOptions& options, const Requirements& requirements);
void destroy_device(Device& device);

}  // namespace nab::vkdev
