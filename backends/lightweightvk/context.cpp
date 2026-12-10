#include "context.h"

#include <lvk/vulkan/VulkanClasses.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>
#include <stdexcept>

namespace nab::lvkb {

namespace {

int device_rank(lvk::HWDeviceType type) {
	switch(type) {
	case lvk::HWDeviceType_Discrete: return 0;
	case lvk::HWDeviceType_Integrated: return 1;
	case lvk::HWDeviceType_External: return 2;
	case lvk::HWDeviceType_Software: return 3;
	}
	return 4;
}

std::string format_driver_version(uint32_t vendor, uint32_t raw) {
	if(vendor == 0x10de)
		return std::format("{}.{}.{}.{}", (raw >> 22) & 0x3ff, (raw >> 14) & 0xff, (raw >> 6) & 0xff, raw & 0x3f);
	return std::format("{}.{}.{}", VK_API_VERSION_MAJOR(raw), VK_API_VERSION_MINOR(raw), VK_API_VERSION_PATCH(raw));
}

void configure_minilog() {
#if defined(LVK_WITH_MINILOG)
	static const bool done = [] {
		minilog::LogConfig cfg{};
		cfg.logLevel = minilog::Warning;
		cfg.logLevelPrintToConsole = (minilog::eLogLevel)(minilog::FatalError + 1);  // keep stdout clean for JSON
		cfg.writeIntro = false;
		cfg.writeOutro = false;
		cfg.coloredConsole = false;
		cfg.threadNames = false;
		minilog::initialize(nullptr, cfg);
		minilog::LogCallback cb{};
		auto to_stderr = [](void*, const char* msg) {
			if(msg && *msg) std::fprintf(stderr, "[lvk] %s%s", msg, msg[std::strlen(msg) - 1] == '\n' ? "" : "\n");
		};
		cb.funcs[minilog::Warning] = to_stderr;
		cb.funcs[minilog::FatalError] = to_stderr;
		minilog::callbackAdd(cb);
		return true;
	}();
	(void)done;
#endif
}

}  // namespace

void check(const lvk::Result& result, const char* what) {
	if(!result.isOk()) throw std::runtime_error(std::format("{} failed: {}", what, result.message ? result.message : "(no message)"));
}

Context::Context(const BackendOptions& options) {
	configure_minilog();
	lvk::ContextConfig config{
		.enableValidation = options.validation,
		.enableValidationGpuAV = false,
		.enableValidationSync = false,
		.generateSPIRVDebugInfo = false,
		.maxStagingBufferSize = 256u * 1024u * 1024u,
	};
	auto vk = std::make_unique<lvk::VulkanContext>(config, nullptr);

	lvk::HWDeviceDesc devices[16];
	uint32_t count = vk->queryDevices(devices, 16);
	int chosen = -1;
	int best_rank = 100;
	for(uint32_t i = 0; i < count; ++i) {
		std::string name = devices[i].name;
		if(!options.device.empty()) {
			if(name.find(options.device) != std::string::npos) {
				chosen = (int)i;
				break;
			}
			continue;
		}
		if(devices[i].type == lvk::HWDeviceType_Software) continue;
		int rank = device_rank(devices[i].type);
		if(rank < best_rank) {
			best_rank = rank;
			chosen = (int)i;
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
	max_draw_indirect_count = std::max(1u, props.limits.maxDrawIndirectCount);
	{
		uint32_t family_count = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(vk->getVkPhysicalDevice(), &family_count, nullptr);
		std::vector<VkQueueFamilyProperties> families(family_count);
		vkGetPhysicalDeviceQueueFamilyProperties(vk->getVkPhysicalDevice(), &family_count, families.data());
		uint32_t bits = 0;
		if(vk->deviceQueues_.graphicsQueueFamilyIndex < family_count)
			bits = families[vk->deviceQueues_.graphicsQueueFamilyIndex].timestampValidBits;
		timestamp_mask = bits == 0 ? 0ull : (bits >= 64 ? ~0ull : ((1ull << bits) - 1));
	}
	info.api = "vulkan";
	info.api_version = std::format("{}.{}.{}", VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion), VK_API_VERSION_PATCH(props.apiVersion));
	info.device_name = props.deviceName;
	info.vendor_id = props.vendorID;
	info.device_id = props.deviceID;
	info.driver_version = format_driver_version(props.vendorID, props.driverVersion);
	info.driver_name = vk->vkPhysicalDeviceDriverProperties_.driverName;
	info.driver_info = vk->vkPhysicalDeviceDriverProperties_.driverInfo;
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
	auto module = ctx->createShaderModule(lvk::ShaderModuleDesc(spirv, size, stage, nullptr), &result);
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
	ctx->wait({});
	nab::Image out;
	out.width = width;
	out.height = height;
	out.rgba.resize((size_t)width * height * 4);
	check(ctx->download(texture, {.dimensions = {width, height, 1}}, out.rgba.data()), "download");
	return out;
}

Frames::Frames(Context& ctx, bool timestamps) : ctx_(ctx), timestamps_(timestamps && ctx.timestamp_mask != 0 && ctx.timestamp_ns > 0.0) {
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
		const uint64_t mask = ctx_.timestamp_mask;
		const uint64_t ticks = ((ts[1] & mask) - (ts[0] & mask)) & mask;
		out.push_back({s.frame, (double)ticks * ctx_.timestamp_ns});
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
