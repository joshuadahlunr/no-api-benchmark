#include "context.h"

#include <NoGraphicsAPIUtility/texture_upload.hpp>
#include <NoGraphicsAPIUtility/upload_queue.hpp>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <stdexcept>

namespace nab::nga {

namespace {

// NoGraphicsAPI reports failures through a thread-local callback rather than return codes
std::mutex g_errors_mutex;
std::vector<std::string> g_errors;

void on_error(const char* message, bool fatal) noexcept {
	std::lock_guard lock(g_errors_mutex);
	g_errors.push_back(std::string(fatal ? "fatal: " : "") + (message ? message : "(no message)"));
}

std::string take_errors() {
	std::lock_guard lock(g_errors_mutex);
	std::string out;
	for(auto& e: g_errors) out += (out.empty() ? "" : "; ") + e;
	g_errors.clear();
	return out;
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// NoGraphicsAPI reports its device's name only; the driver details come from Vulkan itself, read
// from the physical device of that name through a separate instance
void describe(DeviceInfo& info, const char* name) {
	info.api = "vulkan";
	info.device_name = name;
	VkApplicationInfo app{.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_4};
	VkInstanceCreateInfo ci{.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	if(vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS) return;
	uint32_t count = 0;
	vkEnumeratePhysicalDevices(instance, &count, nullptr);
	std::vector<VkPhysicalDevice> devices(count);
	vkEnumeratePhysicalDevices(instance, &count, devices.data());
	for(auto pd: devices) {
		VkPhysicalDeviceDriverProperties driver{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
		VkPhysicalDeviceProperties2 props{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &driver};
		vkGetPhysicalDeviceProperties2(pd, &props);
		if(std::strcmp(props.properties.deviceName, name) != 0) continue;
		const auto& p = props.properties;
		info.api_version = std::format("{}.{}.{}", VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion));
		info.vendor_id = p.vendorID;
		info.device_id = p.deviceID;
		info.driver_version = std::to_string(p.driverVersion);
		info.driver_name = driver.driverName;
		info.driver_info = driver.driverInfo;
		break;
	}
	vkDestroyInstance(instance, nullptr);
}

}  // namespace

void fail(const char* what) {
	auto errors = take_errors();
	throw std::runtime_error(errors.empty() ? std::format("{} failed", what) : std::format("{} failed: {}", what, errors));
}

void check_errors(const char* where) {
	auto errors = take_errors();
	if(!errors.empty()) throw std::runtime_error(std::format("NoGraphicsAPI reported errors ({}): {}", where, errors));
}

// --- HeapPool -----------------------------------------------------------------------------------

HeapPool::HeapPool(gpu::Device* device, gpu::MemoryType memory, uint64_t chunk)
	: device_(device), memory_(memory), chunk_(chunk ? chunk : memory == gpu::MemoryType::cpu_visible ? 16ull << 20 : 256ull << 20) {}

HeapPool::~HeapPool() {
	for(auto& h: heaps_) gpu::destroy_gpu_heap(h);
}

gpu::GpuCpuRange<gpu::byte> HeapPool::allocate(uint64_t bytes, uint64_t alignment) {
	bytes = std::max<uint64_t>(bytes, 16);
	uint64_t offset = align_up(used_, alignment);
	if(heaps_.empty() || offset + bytes > heaps_.back().range.size) {
		heaps_.push_back(gpu::create_gpu_heap(device_, align_up(std::max(bytes, chunk_), 256), memory_));
		if(!heaps_.back().owner) {
			heaps_.pop_back();
			fail("create_gpu_heap");
		}
		offset = 0;
	}
	auto& h = heaps_.back();
	used_ = offset + bytes;
	return {.cpu = h.range.cpu ? h.range.cpu + offset : nullptr, .gpu = h.range.gpu + offset, .size = bytes};
}

// --- TexturePool --------------------------------------------------------------------------------

TexturePool::TexturePool(gpu::Device* device, uint64_t chunk) : device_(device), chunk_(chunk) {}

TexturePool::~TexturePool() {
	for(auto* t: textures_) gpu::destroy_texture(t);
	for(auto& h: heaps_) gpu::destroy_texture_heap(h);
}

gpu::Texture* TexturePool::create(const gpu::TextureDesc& desc) {
	const gpu::SizeAlign sa = gpu::get_texture_size_align(device_, desc);
	if(!sa.size) fail("get_texture_size_align");
	uint64_t offset = align_up(used_, sa.align);
	if(heaps_.empty() || offset + sa.size > heaps_.back().size) {
		heaps_.push_back(gpu::create_texture_heap(device_, std::max(sa.size, chunk_)));
		if(!heaps_.back().owner) {
			heaps_.pop_back();
			fail("create_texture_heap");
		}
		offset = 0;
	}
	auto* t = check(gpu::create_texture(device_, desc, heaps_.back(), offset), "create_texture");
	used_ = offset + sa.size;
	textures_.push_back(t);
	return t;
}

// --- SlotAllocator ------------------------------------------------------------------------------

uint32_t SlotAllocator::allocate(uint32_t count) {
	uint32_t run = 0;
	for(uint32_t i = 0; i < free_.size(); ++i) {
		run = free_[i] ? run + 1 : 0;
		if(run == count) {
			const uint32_t first = i + 1 - count;
			for(uint32_t k = first; k <= i; ++k) free_[k] = false;
			return first;
		}
	}
	throw std::runtime_error("NoGraphicsAPI backend: out of descriptor slots");
}

void SlotAllocator::release(uint32_t first, uint32_t count) {
	for(uint32_t k = first; k < first + count; ++k) free_[k] = true;
}

// --- Context ------------------------------------------------------------------------------------

Context::Context(const BackendOptions& options) {
	gpu::set_error_callback(on_error);
	if(options.validation) setenv("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation", 1);
	gpu::DeviceInit init = gpu::create_device({.timestamp_query_count = 16});
	if(init.error != gpu::Error::none || !init.device) fail("create_device");
	device = init.device;
	const gpu::DeviceCaps& caps = gpu::get_device_caps(device);
	if(!options.device.empty() && std::string(caps.device_name).find(options.device) == std::string::npos) {
		const std::string name = caps.device_name;
		gpu::destroy_device(device);
		device = nullptr;
		throw std::runtime_error(std::format("NoGraphicsAPI chose '{}', which does not match --device {}; it has no device selection", name, options.device));
	}
	timestamp_ns = caps.timestamp_period_ns;
	describe(info, caps.device_name);
	info.extra["framework"] = "nographicsapi";
	info.extra["nga_version"] = NAB_NGA_VERSION;
	info.extra["nga_patches"] = NAB_NGA_PATCHES;  // local patches, see cmake/nographicsapi.cmake
	info.extra["mesh_shaders"] = caps.indirect_mesh_draw ? "yes" : "no";

	texture_heap = check(gpu::create_texture_descriptor_heap(device, kTextureSlots), "create_texture_descriptor_heap");
	sampler_heap = check(gpu::create_sampler_descriptor_heap(device, kSamplerSlots), "create_sampler_descriptor_heap");
	timeline = check(gpu::create_timeline_semaphore(device), "create_timeline_semaphore");
	pool_ = check(gpu::create_command_pool(device), "create_command_pool");
	check_errors("device setup");
}

Context::~Context() {
	if(!device) return;
	gpu::wait_idle(device);
	gpu::destroy_command_pool(pool_);
	gpu::destroy_timeline_semaphore(timeline);
	gpu::destroy_sampler_descriptor_heap(sampler_heap);
	gpu::destroy_texture_descriptor_heap(texture_heap);
	gpu::destroy_device(device);
}

uint64_t Context::submit(gpu::CommandBuffer* commands) {
	gpu::CommandBuffer* list[] = {commands};
	gpu::submit(device, {.commands = list, .completion = {timeline, ++submitted}});
	return submitted;
}

void Context::wait(uint64_t value) {
	if(value) gpu::wait_timeline({timeline, value});
}

void Context::bind_heaps(gpu::CommandBuffer* commands) {
	gpu::set_texture_descriptor_heap(commands, texture_heap);
	gpu::set_sampler_descriptor_heap(commands, sampler_heap);
}

void Context::run(const std::function<void(gpu::CommandBuffer*)>& record) {
	finish();
	gpu::reset_command_pool(pool_);
	gpu::CommandBuffer* c = check(gpu::begin_commands(pool_), "begin_commands");
	bind_heaps(c);
	barrier_all(c);
	record(c);
	barrier_all(c);
	gpu::end_commands(c);
	wait(submit(c));
	check_errors("one-shot commands");
}

void Context::upload(gpu::GpuRange destination, const void* data, uint64_t bytes) {
	finish();
	gpu::UploadQueue uploads(device, std::clamp<uint64_t>(align_up(bytes, 16), 1 << 20, 32ull << 20));
	if(!uploads.valid()) fail("UploadQueue");
	uploads.upload_buffer({destination.gpu, bytes}, {data, bytes});
	uploads.wait();
	uploads.destroy();
	check_errors("upload");
}

void Context::upload_texture(gpu::Texture* texture, const gpu::TextureDesc& desc, std::span<const std::vector<uint8_t>> levels) {
	run([&](gpu::CommandBuffer* c) { gpu::initialize_texture(c, texture); });
	uint64_t largest = 0;
	for(auto& l: levels) largest = std::max<uint64_t>(largest, l.size());
	gpu::UploadQueue uploads(device, std::clamp<uint64_t>(align_up(largest, 16), 1 << 20, 32ull << 20));
	if(!uploads.valid()) fail("UploadQueue");
	for(uint32_t m = 0; m < levels.size(); ++m)
		gpu::upload_texture(uploads, texture, desc, {levels[m].data(), levels[m].size()}, {.mip_level = m});
	uploads.wait();
	uploads.destroy();
	check_errors("texture upload");
}

std::vector<uint8_t> Context::read(gpu::GpuRange source) {
	gpu::GpuHeap host = gpu::create_gpu_heap(device, align_up(source.size, 256), gpu::MemoryType::readback);
	if(!host.owner) fail("create_gpu_heap (readback)");
	run([&](gpu::CommandBuffer* c) { gpu::copy_memory(c, source, {host.range.gpu, source.size}); });
	std::vector<uint8_t> out(host.range.cpu, host.range.cpu + source.size);
	gpu::destroy_gpu_heap(host);
	return out;
}

nab::Image Context::read_texture(gpu::Texture* texture, uint32_t width, uint32_t height) {
	const uint64_t size = (uint64_t)width * height * 4;
	gpu::GpuHeap host = gpu::create_gpu_heap(device, align_up(size, 256), gpu::MemoryType::readback);
	if(!host.owner) fail("create_gpu_heap (readback)");
	run([&](gpu::CommandBuffer* c) { gpu::copy_texture_to_memory(c, texture, {host.range.gpu, size}); });
	nab::Image out;
	out.width = width;
	out.height = height;
	out.rgba.assign(host.range.cpu, host.range.cpu + size);
	gpu::destroy_gpu_heap(host);
	return out;
}

gpu::PSO* Context::compute_pso(std::span<const unsigned char> spirv, const char* entry) {
	return check(gpu::create_compute_pso(device, stage(spirv, entry)), "create_compute_pso");
}

// --- Frames -------------------------------------------------------------------------------------

Frames::Frames(Context& ctx, bool timestamps) : ctx_(ctx), timestamps_(timestamps && ctx.timestamp_ns > 0) {
	for(auto& s: slots_) s.pool = check(gpu::create_command_pool(ctx_.device), "create_command_pool");
}

Frames::~Frames() {
	ctx_.finish();
	for(auto& s: slots_) gpu::destroy_command_pool(s.pool);
}

void Frames::collect(Slot& s, std::vector<GpuSample>& out) {
	ctx_.wait(s.value);
	gpu::read_timestamps(s.pool);
	if(timestamps_) out.push_back({s.frame, (double)(s.ts[1] - s.ts[0]) * ctx_.timestamp_ns});
	s.pending = false;
}

void Frames::acquire(uint64_t index, std::vector<GpuSample>& out) {
	current_ = (uint32_t)(index % kInFlight);
	auto& s = slots_[current_];
	if(s.pending) collect(s, out);
	ctx_.wait(s.value);
	gpu::reset_command_pool(s.pool);
	s.frame = index;
}

gpu::CommandBuffer* Frames::begin() {
	auto& s = slots_[current_];
	commands_ = gpu::begin_commands(s.pool);
	ctx_.bind_heaps(commands_);
	if(timestamps_) gpu::write_timestamp(commands_, &s.ts[0]);
	return commands_;
}

void Frames::submit() {
	auto& s = slots_[current_];
	if(timestamps_) gpu::write_timestamp(commands_, &s.ts[1]);
	gpu::end_commands(commands_);
	s.value = ctx_.submit(commands_);
	s.pending = true;
	commands_ = nullptr;
}

std::vector<GpuSample> Frames::drain() {
	std::vector<GpuSample> out;
	std::array<Slot*, kInFlight> order{};
	for(uint32_t i = 0; i < kInFlight; ++i) order[i] = &slots_[i];
	std::sort(order.begin(), order.end(), [](auto* a, auto* b) { return a->frame < b->frame; });
	for(auto* s: order)
		if(s->pending) collect(*s, out);
	check_errors("frames");
	return out;
}

// --- Barriers -----------------------------------------------------------------------------------

void barrier_compute(gpu::CommandBuffer* c) {
	gpu::barrier(c, gpu::Stage::compute, gpu::Access::shader_write, gpu::Stage::compute, gpu::Access::shader_read | gpu::Access::shader_write);
}

void barrier_color_to_sampled(gpu::CommandBuffer* c) {
	gpu::barrier(c, gpu::Stage::color_output, gpu::Access::color_write, gpu::Stage::fragment, gpu::Access::shader_read);
}

void barrier_all(gpu::CommandBuffer* c) {
	constexpr auto all = gpu::Access::shader_read | gpu::Access::shader_write | gpu::Access::transfer_read | gpu::Access::transfer_write |
		gpu::Access::color_read | gpu::Access::color_write | gpu::Access::depth_stencil_read | gpu::Access::depth_stencil_write |
		gpu::Access::indirect_read | gpu::Access::index_read;
	gpu::barrier(c, gpu::Stage::all_commands, all, gpu::Stage::all_commands, all);
}

}  // namespace nab::nga
