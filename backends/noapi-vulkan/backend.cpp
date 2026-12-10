#include "common.h"

#include <nab/tests/all.h>

#include <VkBootstrap.h>

#include <cstdio>
#include <format>
#include <stdexcept>
#include <string>

namespace nab {

namespace noapi {

Context::Context(const BackendOptions& options) {
	vkdev::Requirements req;
	req.api_minor = 4;  // what gpuSetupDefaultVulkanEXT asks for
	req.features = gpuEnableRequiredVulkanFeaturesEXT({});
	req.features11 = gpuEnableRequiredVulkan11FeaturesEXT({});
	req.features12 = gpuEnableRequiredVulkan12FeaturesEXT({});
	req.features13 = gpuEnableRequiredVulkan13FeaturesEXT({});
	req.features14 = gpuEnableRequiredVulkan14FeaturesEXT({});
	auto required = gpuRequiredVulkanDeviceExtensionsEXT();
	req.extensions.assign(required.begin(), required.end());
	req.device_pnext = gpuRequiredVulkanDeviceCreateInfoPnextEXT();
	// Same optional features as the raw Vulkan baseline. gpuDrawIndexedInstancedIndirect issues one
	// vkCmdDrawIndexedIndirect over every argument struct it is given, which needs multiDrawIndirect,
	// and the drawcalls test tells its draws apart by firstInstance.
	req.optional_features.multiDrawIndirect = VK_TRUE;
	req.optional_features.drawIndirectFirstInstance = VK_TRUE;
	// The compressed texture families and optional features, as gpuSetupDefaultVulkanEXT enables them
	req.optional_features.textureCompressionBC = VK_TRUE;
	req.optional_features.textureCompressionETC2 = VK_TRUE;
	req.optional_features.textureCompressionASTC_LDR = VK_TRUE;
	req.optional_features.samplerAnisotropy = VK_TRUE;
	req.optional_features.dualSrcBlend = VK_TRUE;
	// no-api decides what to use from what the physical device reports, so its optional extensions
	// are enabled whenever the device has them, as gpuSetupDefaultVulkanEXT does. The swapchain one
	// is left out: there is no surface here.
	req.configure = [](vkb::PhysicalDevice& gpu) {
		VkPhysicalDeviceMeshShaderFeaturesEXT mesh{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT, .meshShader = VK_TRUE};
		if(gpu.enable_extension_features_if_present(mesh)) gpu.enable_extension_if_present("VK_EXT_mesh_shader");
	};
	device = vkdev::create_device(options, req);

	suffix = apply_ablations();
	queue = gpuCreateQueue(device.instance, device.physical_device, device.device, device.queue, device.queue_family);
	if(!queue) throw std::runtime_error("gpuCreateQueue failed");
	// Unsupported or emulated paths would mean the test isn't measuring what it says it is
	gpuSetDiagnosticCallbackEXT(queue, +[](GpuQueue*, GPU_DIAGNOSTIC kind, GpuStringView message, void* user) {
		std::fprintf(stderr, "[no-api %s] %.*s\n", kind == GPU_DIAGNOSTIC_UNSUPPORTED ? "unsupported" : "emulated",
			(int)message.size(), message.data());
		if(kind == GPU_DIAGNOSTIC_UNSUPPORTED && user)
			static_cast<Context*>(user)->record_unsupported({message.data(), message.size()});
	}, this);

	info = device.info;
	info.extra["framework"] = "no-api";
	info.extra["noapi_backend"] = "vulkan";
	record_ablations(queue, info);
	auto caps = gpuGetCapabilitiesEXT(queue);
	info.extra["noapi_mesh_shaders"] = caps.mesh_shaders ? "true" : "false";
	info.extra["noapi_descriptor_heap_in_any_memory"] = caps.descriptor_heap_in_any_memory ? "true" : "false";
}

Context::~Context() {
	if(queue) {
		gpuWaitIdleEXT(queue);
		gpuFreeQueue(queue);
	}
	vkdev::destroy_device(device);
}

void Context::record_unsupported(std::string_view message) {
	std::lock_guard lock(diag_mutex_);
	unsupported_.emplace_back(message);
}

void Context::throw_if_unsupported() {
	std::lock_guard lock(diag_mutex_);
	if(unsupported_.empty()) return;
	std::string msg = unsupported_.front();
	unsupported_.clear();
	throw std::runtime_error("no-api reported unsupported operation: " + msg);
}

FrameTimer::FrameTimer(Context& ctx) : ctx_(ctx) {
	VkQueryPoolCreateInfo info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
	if(VkResult r = vkCreateQueryPool(ctx_.device.device, &info, nullptr, &queries_); r != VK_SUCCESS)
		throw std::runtime_error(std::format("vkCreateQueryPool failed with VkResult {}", (int)r));
}

FrameTimer::~FrameTimer() {
	vkDestroyQueryPool(ctx_.device.device, queries_, nullptr);
}

void FrameTimer::begin(GpuCommandBuffer* cmd) {
	VkCommandBuffer vk = cmd->command_buffer;
	vkCmdResetQueryPool(vk, queries_, 0, 2);
	// ALL_COMMANDS waits for the previous frame to finish, so the interval is this frame alone
	vkCmdWriteTimestamp2(vk, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries_, 0);
}

void FrameTimer::end(GpuCommandBuffer* cmd) {
	vkCmdWriteTimestamp2(cmd->command_buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries_, 1);
}

double FrameTimer::read_ns() {
	uint64_t ts[2];
	if(VkResult r = vkGetQueryPoolResults(ctx_.device.device, queries_, 0, 2, sizeof ts, ts, sizeof(uint64_t),
		VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT); r != VK_SUCCESS)
		throw std::runtime_error(std::format("vkGetQueryPoolResults failed with VkResult {}", (int)r));
	const uint64_t mask = ctx_.device.timestamp_mask;
	uint64_t ticks = ((ts[1] & mask) - (ts[0] & mask)) & mask;
	return (double)ticks * ctx_.device.timestamp_period_ns;
}

void require_indirect(Context& ctx) {
	// More than one argument struct per call needs multiDrawIndirect, and the test's non-zero
	// firstInstance needs drawIndirectFirstInstance; no-api leaves both to the device
	if(!ctx.device.features.multiDrawIndirect) throw Unsupported("device lacks multiDrawIndirect");
	if(!ctx.device.features.drawIndirectFirstInstance) throw Unsupported("device lacks drawIndirectFirstInstance");
}

}  // namespace noapi

namespace {

class NoapiVulkanBackend final : public Backend {
public:
	explicit NoapiVulkanBackend(const BackendOptions& options) : ctx_(options) {}

	std::string name() const override { return "noapi-vulkan" + ctx_.suffix; }
	DeviceInfo device_info() const override { return ctx_.info; }
	std::vector<std::string> tests() const override { return all_tests(); }

	std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
		if(test == drawcalls::kName) return noapi::create_drawcalls(ctx_, params);
		if(compute::is_compute(test)) return noapi::create_compute(ctx_, test, params);
		if(test == binding_changes::kName) return noapi::create_binding_changes(ctx_, params);
		if(test == create_destroy::kName) return noapi::create_create_destroy(ctx_, params);
		if(test == transfer::kName) return noapi::create_transfer(ctx_, params);
		if(test == postprocess::kName) return noapi::create_postprocess(ctx_, params);
		if(test == pipeline_create::kName) return noapi::create_pipeline_create(ctx_, params);
		if(test == sponza::kName) return noapi::create_sponza(ctx_, params);
		if(test == bistro::kName) return noapi::create_bistro(ctx_, params);
		throw Unsupported("noapi-vulkan backend does not implement '" + test + "'");
	}

private:
	noapi::Context ctx_;
};

}  // namespace

std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
	return std::make_unique<NoapiVulkanBackend>(options);
}

}  // namespace nab
