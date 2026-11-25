#include "vk_device.h"

#include <VkBootstrap.h>

#include <algorithm>
#include <cstdio>
#include <format>
#include <stdexcept>
#include <string>

namespace nab::vkdev {

namespace {

std::string version_string(uint32_t v) {
	return std::format("{}.{}.{}", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
}

// Vendors that don't follow the Vulkan version encoding for driverVersion
std::string driver_version_string(uint32_t vendor, uint32_t v) {
	if(vendor == 0x10DE)  // NVIDIA: 10.8.8.6
		return std::format("{}.{}.{}.{}", v >> 22, (v >> 14) & 0xff, (v >> 6) & 0xff, v & 0x3f);
#if defined(_WIN32)
	if(vendor == 0x8086)  // Intel on Windows: 18.14
		return std::format("{}.{}", v >> 14, v & 0x3fff);
#endif
	return version_string(v);
}

int device_type_rank(VkPhysicalDeviceType t) {
	switch(t) {
	case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 0;
	case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 1;
	case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
	case VK_PHYSICAL_DEVICE_TYPE_OTHER: return 3;
	default: return 4;  // CPU: only ever picked when asked for by name
	}
}

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
		const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
	if(severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
		std::fprintf(stderr, "[vulkan] %s\n", data->pMessage);
	return VK_FALSE;
}

void check(VkResult result, const char* what) {
	if(result != VK_SUCCESS) throw std::runtime_error(std::format("{} failed with VkResult {}", what, (int)result));
}

}  // namespace

Device create_device(const BackendOptions& options, const Requirements& req) {
	Device out;
	check(volkInitialize(), "volkInitialize");

	vkb::InstanceBuilder instance_builder(vkGetInstanceProcAddr);
	instance_builder.set_app_name("no-api-bench")
		.set_headless(true)
		.require_api_version(1, req.api_minor, 0)
		.request_validation_layers(options.validation);
	if(options.validation) instance_builder.set_debug_callback(debug_callback);
	auto inst = instance_builder.build();
	if(!inst) throw std::runtime_error("instance creation failed: " + inst.error().message());
	out.instance = inst->instance;
	out.messenger = inst->debug_messenger;
	volkLoadInstance(out.instance);

	vkb::PhysicalDeviceSelector selector(*inst);
	selector.set_minimum_version(1, req.api_minor)
		.set_required_features(req.features)
		.set_required_features_11(req.features11)
		.set_required_features_12(req.features12)
		.set_required_features_13(req.features13)
		.add_required_extensions(req.extensions)
		.allow_any_gpu_device_type(true);
	if(req.api_minor >= 4) selector.set_required_features_14(req.features14);
	auto candidates = selector.select_devices();
	if(!candidates || candidates->empty())
		throw std::runtime_error(std::format("no Vulkan 1.{} device with the required features and extensions{}", req.api_minor,
			candidates ? "" : ": " + candidates.error().message()));

	std::vector<vkb::PhysicalDevice> devices = *candidates;
	vkb::PhysicalDevice* chosen = nullptr;
	if(!options.device.empty()) {
		for(auto& d: devices)
			if(d.name.find(options.device) != std::string::npos) { chosen = &d; break; }
		if(!chosen) throw std::runtime_error("no suitable Vulkan device matching '" + options.device + "'");
	} else {
		std::stable_sort(devices.begin(), devices.end(), [](auto& a, auto& b) {
			return device_type_rank(a.properties.deviceType) < device_type_rank(b.properties.deviceType);
		});
		if(devices.front().properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
			throw std::runtime_error("only CPU Vulkan devices found; pass --device to use one anyway");
		chosen = &devices.front();
	}
	// One at a time: vk-bootstrap enables a struct all or nothing, so one feature a device lacks would cost the rest
	{
		constexpr size_t count = sizeof(VkPhysicalDeviceFeatures) / sizeof(VkBool32);
		const auto* wanted = reinterpret_cast<const VkBool32*>(&req.optional_features);
		for(size_t i = 0; i < count; ++i) {
			if(!wanted[i]) continue;
			VkPhysicalDeviceFeatures one{};
			reinterpret_cast<VkBool32*>(&one)[i] = VK_TRUE;
			(void)chosen->enable_features_if_present(one);
		}
	}
	if(req.configure) req.configure(*chosen);

	vkb::DeviceBuilder device_builder(*chosen);
	// The head of the chain, as gpuSetupDefaultVulkanEXT hands it over
	if(req.device_pnext) device_builder.add_pNext(req.device_pnext);
	auto dev = device_builder.build();
	if(!dev) throw std::runtime_error("device creation failed: " + dev.error().message());
	out.device = dev->device;
	out.physical_device = chosen->physical_device;
	out.properties = chosen->properties;
	out.features = chosen->features;
	out.queue = dev->get_queue(vkb::QueueType::graphics).value();
	out.queue_family = dev->get_queue_index(vkb::QueueType::graphics).value();
	// Device-level entry points straight from the driver, skipping the loader's dispatch
	volkLoadDevice(out.device);

	uint32_t family_count = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(out.physical_device, &family_count, nullptr);
	std::vector<VkQueueFamilyProperties> families(family_count);
	vkGetPhysicalDeviceQueueFamilyProperties(out.physical_device, &family_count, families.data());
	uint32_t valid_bits = families[out.queue_family].timestampValidBits;
	if(valid_bits == 0) throw std::runtime_error("graphics queue does not support timestamps");
	out.timestamp_mask = valid_bits >= 64 ? ~0ull : ((1ull << valid_bits) - 1);
	out.timestamp_period_ns = out.properties.limits.timestampPeriod;

	VkPhysicalDeviceDriverProperties driver{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
	VkPhysicalDeviceProperties2 props2{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &driver};
	vkGetPhysicalDeviceProperties2(out.physical_device, &props2);
	auto& info = out.info;
	info.api = "vulkan";
	info.api_version = version_string(out.properties.apiVersion);
	info.device_name = out.properties.deviceName;
	info.driver_name = driver.driverName;
	info.driver_info = driver.driverInfo;
	info.driver_version = driver_version_string(out.properties.vendorID, out.properties.driverVersion);
	info.vendor_id = out.properties.vendorID;
	info.device_id = out.properties.deviceID;
	info.extra["loader_version"] = version_string(volkGetInstanceVersion());
	info.extra["multi_draw_indirect"] = out.features.multiDrawIndirect ? "true" : "false";
	return out;
}

void destroy_device(Device& d) {
	if(d.device) {
		vkDeviceWaitIdle(d.device);
		vkDestroyDevice(d.device, nullptr);
	}
	if(d.messenger) vkDestroyDebugUtilsMessengerEXT(d.instance, d.messenger, nullptr);
	if(d.instance) vkDestroyInstance(d.instance, nullptr);
	d = {};
}

}  // namespace nab::vkdev
