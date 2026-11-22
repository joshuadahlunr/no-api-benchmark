#include "common.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace nab::noapi {

std::string apply_ablations() {
#ifdef NAB_NOAPI_ABLATIONS
	gpuSetAblationsEXT((ABLATION_FLAGS_EXT)(NAB_NOAPI_ABLATIONS));
	return NAB_NOAPI_SUFFIX;
#else
	return "";
#endif
}

void record_ablations(GpuQueue* q, nab::DeviceInfo& info) {
#ifdef NAB_NOAPI_ABLATIONS
	auto got = gpuGetQueueAblationsEXT(q);
	if(got != (ABLATION_FLAGS_EXT)(NAB_NOAPI_ABLATIONS)) throw std::runtime_error("the queue did not get this build's ablations");
	info.extra["noapi_ablations"] = std::to_string((unsigned)got);
#else
	(void)q;
	info.extra["noapi_ablations"] = "0";
#endif
}

void add_module(const char* name, std::string_view source) {
	gpuAddShaderModuleEXT(name, GpuStringView{source.data(), source.size()});
}

void wait(GpuQueue* q, uint64_t submission) {
	gpuWaitSemaphore(q, gpuGetSubmissionSemaphoreEXT(q), submission);
}

gpu* upload_default(GpuQueue* q, const void* data, size_t bytes, std::vector<void*>& owned) {
	void* host = gpuMalloc(q, bytes, 16, MEMORY_DEFAULT);
	if(!host) throw std::runtime_error("gpuMalloc failed");
	std::memcpy(host, data, bytes);
	owned.push_back(host);
	gpu* device = gpuHostToDevicePointer(q, host);
	gpuSyncMemoryEXT(q, device);
	return device;
}

gpu* upload_gpu(GpuQueue* q, const void* data, size_t bytes) {
	gpu* device = static_cast<gpu*>(gpuMalloc(q, bytes, 16, MEMORY_GPU));
	if(!device) throw std::runtime_error("gpuMalloc(MEMORY_GPU) failed");
	if(!data) return device;
	void* staging = gpuMalloc(q, bytes, 16, MEMORY_DEFAULT);
	std::memcpy(staging, data, bytes);
	gpu* staging_gpu = gpuHostToDevicePointer(q, staging);
	GpuCommandBuffer* cmd = gpuStartCommandRecording(q);
	gpuSyncMemoryEXT(cmd, staging_gpu);
	gpuMemCpy(cmd, device, staging_gpu, bytes);
	gpuBarrier(cmd, STAGE_TRANSFER, STAGE_ALL);
	wait(q, gpuSubmit(q, {&cmd, 1}));
	gpuFree(q, staging);
	return device;
}

std::vector<uint8_t> read_memory(Context& ctx, gpu* src, size_t bytes) {
	GpuQueue* q = ctx.queue;
	gpuWaitIdleEXT(q);
	auto* host = static_cast<uint8_t*>(gpuMalloc(q, bytes, 16, MEMORY_READBACK));
	gpu* dest = gpuHostToDevicePointer(q, host);
	GpuCommandBuffer* cmd = gpuStartCommandRecording(q);
	gpuBarrier(cmd, STAGE_ALL, STAGE_TRANSFER);
	gpuMemCpy(cmd, dest, src, bytes);
	gpuSyncMemoryEXT(cmd, dest);
	wait(q, gpuSubmit(q, {&cmd, 1}));
	std::vector<uint8_t> out(host, host + bytes);
	gpuFree(q, host);
	check_errors(ctx);
	return out;
}

Texture create_texture(GpuQueue* q, uint32_t width, uint32_t height, TEXTURE_USAGE_FLAGS usage) {
	Texture t;
	t.width = width;
	t.height = height;
	GpuTextureDesc desc{.type = TEXTURE_2D, .dimensions = {width, height, 1}, .format = FORMAT_RGBA8_UNORM, .usage = usage};
	t.memory = static_cast<gpu*>(gpuMalloc(q, gpuTextureSizeAlign(q, desc), MEMORY_TEXTURE));
	t.texture = t.memory ? gpuCreateTexture(q, desc, t.memory) : nullptr;
	if(!t.texture) throw std::runtime_error("gpuCreateTexture failed");
	return t;
}

void free_texture(GpuQueue* q, Texture& t) {
	// no-api has no call to destroy a GpuTexture; freeing its memory is all the samples do
	if(t.memory) gpuFree(q, t.memory);
	t = {};
}

void upload_texture(GpuQueue* q, const Texture& t, const void* rgba) {
	const size_t bytes = (size_t)t.width * t.height * 4;
	void* staging = gpuMalloc(q, bytes, 256, MEMORY_DEFAULT);
	std::memcpy(staging, rgba, bytes);
	gpu* staging_gpu = gpuHostToDevicePointer(q, staging);
	GpuCommandBuffer* cmd = gpuStartCommandRecording(q);
	gpuSyncMemoryEXT(cmd, staging_gpu);
	gpuCopyToTexture(cmd, t.memory, staging_gpu, t.texture);
	gpuBarrier(cmd, STAGE_TRANSFER, STAGE_ALL);
	wait(q, gpuSubmit(q, {&cmd, 1}));
	gpuFree(q, staging);
}

nab::Image read_texture(Context& ctx, const Texture& t) {
	GpuQueue* q = ctx.queue;
	gpuWaitIdleEXT(q);
	const size_t bytes = (size_t)t.width * t.height * 4;
	auto* host = static_cast<uint8_t*>(gpuMalloc(q, bytes, 16, MEMORY_READBACK));
	gpu* dest = gpuHostToDevicePointer(q, host);
	GpuCommandBuffer* cmd = gpuStartCommandRecording(q);
	gpuBarrier(cmd, STAGE_ALL, STAGE_TRANSFER);
	gpuCopyFromTexture(cmd, dest, t.memory, t.texture);
	gpuSyncMemoryEXT(cmd, dest);
	wait(q, gpuSubmit(q, {&cmd, 1}));
	nab::Image out;
	out.width = t.width;
	out.height = t.height;
	out.rgba.assign(host, host + bytes);
	gpuFree(q, host);
	check_errors(ctx);
	return out;
}

Frames::Frames(Context& ctx) : ctx_(ctx) {
	for(auto& s: slots_) s.timer = std::make_unique<FrameTimer>(ctx);
}

Frames::~Frames() {
	gpuWaitIdleEXT(ctx_.queue);
}

void Frames::collect(Slot& s, std::vector<GpuSample>& out) {
	wait(ctx_.queue, s.submission);
	out.push_back({s.frame, s.timer->read_ns()});
	s.pending = false;
}

void Frames::acquire(uint64_t index, std::vector<GpuSample>& out) {
	current_ = &slots_[index % kInFlight];
	if(current_->pending) collect(*current_, out);
	current_->frame = index;
}

GpuCommandBuffer* Frames::begin() {
	cmd_ = gpuStartCommandRecording(ctx_.queue);
	current_->timer->begin(cmd_);
	return cmd_;
}

void Frames::submit() {
	current_->timer->end(cmd_);
	current_->submission = gpuSubmit(ctx_.queue, {&cmd_, 1});
	cmd_ = nullptr;
}

void Frames::submitted() {
	current_->timer->submitted();
	current_->pending = true;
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

}  // namespace nab::noapi
