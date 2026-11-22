#include "context.h"

#include <lvk/vulkan/VulkanClasses.h>

#include <algorithm>
#include <cstring>
#include <format>
#include <stdexcept>

namespace nab::lvkb {

void check(const lvk::Result& result, const char* what) {
	if(!result.isOk()) throw std::runtime_error(std::format("{} failed: {}", what, result.message ? result.message : "(no message)"));
}

Context::Context(const BackendOptions& options) {
	lvk::ContextConfig config{
		.enableValidation = options.validation,
		.enableValidationGpuAV = false,
		.enableValidationSync = false,
		.generateSPIRVDebugInfo = false,
	};
	auto vk = std::make_unique<lvk::VulkanContext>(config, nullptr);

	lvk::HWDeviceDesc devices[16];
	uint32_t count = vk->queryDevices(devices, 16);
	int chosen = -1;
	for(uint32_t i = 0; i < count; ++i) {
		std::string name = devices[i].name;
		if(!options.device.empty() ? name.find(options.device) != std::string::npos : devices[i].type != lvk::HWDeviceType_Software) {
			chosen = (int)i;
			break;
		}
	}
	if(chosen < 0) throw std::runtime_error("lightweightvk: no matching device");
	if(auto r = vk->initContext(devices[chosen]); !r.isOk()) {
		// lvk's destructor assumes a device exists, so a context whose device was never made is not destroyed
		(void)vk.release();
		check(r, "lvk::VulkanContext::initContext");
	}

	const auto& props = vk->getVkPhysicalDeviceProperties();
	timestamp_ns = vk->getTimestampPeriodToMs() * 1e6;
	info.api = "vulkan";
	info.api_version = std::format("{}.{}.{}", VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion), VK_API_VERSION_PATCH(props.apiVersion));
	info.device_name = props.deviceName;
	info.vendor_id = props.vendorID;
	info.device_id = props.deviceID;
	info.driver_version = std::to_string(props.driverVersion);
	VkPhysicalDeviceDriverProperties driver{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
	VkPhysicalDeviceProperties2 props2{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &driver};
	vkGetPhysicalDeviceProperties2(vk->getVkPhysicalDevice(), &props2);
	info.driver_name = driver.driverName;
	info.driver_info = driver.driverInfo;
	info.extra["framework"] = "lightweightvk";
	info.extra["lvk_version"] = NAB_LVK_VERSION;
	info.extra["lvk_patches"] = NAB_LVK_PATCHES;  // local patches, see cmake/lightweightvk.cmake
	ctx = std::move(vk);
}

Context::~Context() {
	if(ctx) ctx->wait({});
}

lvk::Holder<lvk::ShaderModuleHandle> Context::shader(const unsigned char* spirv, size_t size, lvk::ShaderStage stage) {
	lvk::Result result;
	auto module = ctx->createShaderModule(lvk::ShaderModuleDesc(spirv, size, stage, "nab"), &result);
	check(result, "createShaderModule");
	return module;
}

lvk::Holder<lvk::BufferHandle> Context::device_buffer(size_t size, const void* data, uint8_t extra_usage) {
	lvk::Result result;
	auto buffer = ctx->createBuffer({.usage = (uint8_t)(lvk::BufferUsageBits_Storage | extra_usage), .storage = lvk::StorageType_Device, .size = size, .data = data}, "nab", &result);
	check(result, "createBuffer");
	return buffer;
}

void Context::finish() {
	auto& cmd = ctx->acquireCommandBuffer();
	ctx->wait(ctx->submit(cmd));
}

std::vector<uint8_t> Context::read_buffer(lvk::BufferHandle buffer, size_t size) {
	lvk::Result result;
	auto host = ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage, .storage = lvk::StorageType_HostVisible, .size = size}, "nab readback", &result);
	check(result, "createBuffer");
	auto& cmd = ctx->acquireCommandBuffer();
	cmd.cmdCopyBuffer(buffer, host, 0, 0, size);
	ctx->wait(ctx->submit(cmd));
	std::vector<uint8_t> out(size);
	check(ctx->download(host, out.data(), size, 0), "download");
	return out;
}

nab::Image Context::read_texture(lvk::TextureHandle texture, uint32_t width, uint32_t height) {
	finish();
	nab::Image out;
	out.width = width;
	out.height = height;
	out.rgba.resize((size_t)width * height * 4);
	check(ctx->download(texture, {.dimensions = {width, height, 1}}, out.rgba.data()), "download");
	return out;
}

Frames::Frames(Context& ctx, bool timestamps) : ctx_(ctx), timestamps_(timestamps) {
	if(timestamps_)
		for(auto& s: slots_) {
			lvk::Result result;
			s.queries = ctx_.ctx->createQueryPool(2, "nab timestamps", &result);
			check(result, "createQueryPool");
		}
}

Frames::~Frames() { ctx_.ctx->wait({}); }

void Frames::collect(Slot& s, std::vector<GpuSample>& out) {
	ctx_.ctx->wait(s.handle);
	if(timestamps_) {
		uint64_t ts[2];
		ctx_.ctx->getQueryPoolResults(s.queries, 0, 2, sizeof ts, ts, sizeof(uint64_t));
		out.push_back({s.frame, (double)(ts[1] - ts[0]) * ctx_.timestamp_ns});
	}
	s.pending = false;
}

void Frames::acquire(uint64_t index, std::vector<GpuSample>& out) {
	current_ = &slots_[index % kInFlight];
	if(current_->pending) collect(*current_, out);
	current_->frame = index;
}

lvk::ICommandBuffer& Frames::begin() {
	cmd_ = &ctx_.ctx->acquireCommandBuffer();
	if(timestamps_) {
		cmd_->cmdResetQueryPool(current_->queries, 0, 2);
		cmd_->cmdWriteTimestamp(current_->queries, 0);
	}
	return *cmd_;
}

void Frames::submit() {
	if(timestamps_) cmd_->cmdWriteTimestamp(current_->queries, 1);
	current_->handle = ctx_.ctx->submit(*cmd_);
	current_->pending = true;
	cmd_ = nullptr;
}

std::vector<GpuSample> Frames::drain() {
	std::vector<GpuSample> out;
	std::array<Slot*, kInFlight> order{};
	for(uint32_t i = 0; i < kInFlight; ++i) order[i] = &slots_[i];
	std::sort(order.begin(), order.end(), [](auto* a, auto* b) { return a->frame < b->frame; });
	for(auto* s: order)
		if(s->pending) collect(*s, out);
	return out;
}

}  // namespace nab::lvkb
