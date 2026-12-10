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

uint64_t submit_checked(GpuQueue* q, GpuCommandBuffer* cmd) {
	uint64_t s = gpuSubmit(q, {&cmd, 1});
	if(!s) throw std::runtime_error("gpuSubmit failed");
	return s;
}

void wait(GpuQueue* q, uint64_t submission) {
	gpuWaitSemaphore(q, gpuGetSubmissionSemaphoreEXT(q), submission);
}

GpuTextureDescriptor* alloc_descriptor_heap(Context& ctx, size_t count) {
	const size_t bytes = std::max(count * sizeof(GpuTextureDescriptor), ctx.min_heap_bytes());
	auto* heap = static_cast<GpuTextureDescriptor*>(gpuMalloc(ctx.queue, bytes, alignof(GpuTextureDescriptor), MEMORY_DESCRIPTOR_HEAP));
	if(!heap) throw std::runtime_error("gpuMalloc(MEMORY_DESCRIPTOR_HEAP) failed");
	return heap;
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
	if(!staging) {
		gpuFree(q, device);
		throw std::runtime_error("gpuMalloc(staging) failed");
	}
	std::memcpy(staging, data, bytes);
	gpu* staging_gpu = gpuHostToDevicePointer(q, staging);
	GpuCommandBuffer* cmd = gpuStartCommandRecording(q);
	gpuSyncMemoryEXT(cmd, staging_gpu);
	gpuMemCpy(cmd, device, staging_gpu, bytes);
	gpuBarrier(cmd, STAGE_TRANSFER, STAGE_ALL);
	wait(q, submit_checked(q, cmd));
	gpuFree(q, staging);
	return device;
}

std::vector<uint8_t> read_memory(Context& ctx, gpu* src, size_t bytes) {
	GpuQueue* q = ctx.queue;
	gpuWaitIdleEXT(q);
	auto* host = static_cast<uint8_t*>(gpuMalloc(q, bytes, 16, MEMORY_READBACK));
	if(!host) throw std::runtime_error("gpuMalloc(MEMORY_READBACK) failed");
	gpu* dest = gpuHostToDevicePointer(q, host);
	GpuCommandBuffer* cmd = gpuStartCommandRecording(q);
	gpuBarrier(cmd, STAGE_ALL, STAGE_TRANSFER);
	gpuMemCpy(cmd, dest, src, bytes);
	gpuSyncMemoryEXT(cmd, dest);
	wait(q, submit_checked(q, cmd));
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
	if(!staging) throw std::runtime_error("gpuMalloc(staging) failed");
	std::memcpy(staging, rgba, bytes);
	gpu* staging_gpu = gpuHostToDevicePointer(q, staging);
	GpuCommandBuffer* cmd = gpuStartCommandRecording(q);
	gpuSyncMemoryEXT(cmd, staging_gpu);
	gpuCopyToTexture(cmd, t.memory, staging_gpu, t.texture);
	gpuBarrier(cmd, STAGE_TRANSFER, STAGE_ALL);
	wait(q, submit_checked(q, cmd));
	gpuFree(q, staging);
}

nab::Image read_texture(Context& ctx, const Texture& t) {
	GpuQueue* q = ctx.queue;
	gpuWaitIdleEXT(q);
	const size_t bytes = (size_t)t.width * t.height * 4;
	auto* host = static_cast<uint8_t*>(gpuMalloc(q, bytes, 16, MEMORY_READBACK));
	if(!host) throw std::runtime_error("gpuMalloc(MEMORY_READBACK) failed");
	gpu* dest = gpuHostToDevicePointer(q, host);
	GpuCommandBuffer* cmd = gpuStartCommandRecording(q);
	gpuBarrier(cmd, STAGE_ALL, STAGE_TRANSFER);
	gpuCopyFromTexture(cmd, dest, t.memory, t.texture);
	gpuSyncMemoryEXT(cmd, dest);
	wait(q, submit_checked(q, cmd));
	nab::Image out;
	out.width = t.width;
	out.height = t.height;
	out.rgba.assign(host, host + bytes);
	gpuFree(q, host);
	check_errors(ctx);
	return out;
}

namespace {
size_t align_up_256(size_t n) { return (n + 255) & ~size_t(255); }
}  // namespace

gpu* UploadBatch::add_buffer(const void* data, size_t bytes) {
	gpu* device = static_cast<gpu*>(gpuMalloc(q_, bytes, 16, MEMORY_GPU));
	if(!device) throw std::runtime_error("gpuMalloc(MEMORY_GPU) failed");
	if(data && bytes) buffers_.push_back({device, data, bytes});
	return device;
}

void UploadBatch::add_texture(const Texture& t, uint32_t mip, const void* data, size_t bytes, bool gen_mips) {
	textures_.push_back({t, mip, data, bytes, gen_mips});
}

void UploadBatch::flush_chunk(size_t b0, size_t b1, size_t t0, size_t t1, size_t staging_bytes) {
	if(b0 == b1 && t0 == t1) return;
	auto* staging = static_cast<uint8_t*>(gpuMalloc(q_, staging_bytes, 256, MEMORY_DEFAULT));
	if(!staging) throw std::runtime_error("gpuMalloc(staging) failed");
	gpu* staging_gpu = gpuHostToDevicePointer(q_, staging);
	size_t off = 0;
	std::vector<size_t> b_offs, t_offs;
	b_offs.reserve(b1 - b0);
	t_offs.reserve(t1 - t0);
	for(size_t i = b0; i < b1; ++i) {
		b_offs.push_back(off);
		std::memcpy(staging + off, buffers_[i].src, buffers_[i].bytes);
		off = align_up_256(off + buffers_[i].bytes);
	}
	for(size_t i = t0; i < t1; ++i) {
		t_offs.push_back(off);
		std::memcpy(staging + off, textures_[i].src, textures_[i].bytes);
		off = align_up_256(off + textures_[i].bytes);
	}
	GpuCommandBuffer* cmd = gpuStartCommandRecording(q_);
	gpuSyncMemoryEXT(cmd, staging_gpu);
	for(size_t i = b0; i < b1; ++i)
		gpuMemCpy(cmd, buffers_[i].dst, staging_gpu + b_offs[i - b0], buffers_[i].bytes);
	bool any_mips = false;
	for(size_t i = t0; i < t1; ++i) {
		gpuCopyToTexture(cmd, textures_[i].tex.memory, staging_gpu + t_offs[i - t0], textures_[i].tex.texture, textures_[i].mip);
		if(textures_[i].gen_mips) any_mips = true;
	}
	gpuBarrier(cmd, STAGE_TRANSFER, STAGE_ALL);
	if(any_mips) {
		for(size_t i = t0; i < t1; ++i)
			if(textures_[i].gen_mips) gpuGenerateMipmapsEXT(cmd, textures_[i].tex.texture);
		gpuBarrier(cmd, STAGE_ALL, STAGE_ALL);
	}
	wait(q_, submit_checked(q_, cmd));
	gpuFree(q_, staging);
}

void UploadBatch::flush() {
	size_t bi = 0, ti = 0;
	while(bi < buffers_.size() || ti < textures_.size()) {
		size_t b0 = bi, t0 = ti, used = 0;
		while(bi < buffers_.size()) {
			size_t need = align_up_256(buffers_[bi].bytes);
			if(used > 0 && used + need > chunk_bytes_) break;
			used += need;
			++bi;
		}
		if(bi == buffers_.size()) {
			while(ti < textures_.size()) {
				size_t need = align_up_256(textures_[ti].bytes);
				if(used > 0 && used + need > chunk_bytes_) break;
				used += need;
				++ti;
			}
		}
		flush_chunk(b0, bi, t0, ti, used);
	}
	buffers_.clear();
	textures_.clear();
}

Frames::Frames(Context& ctx) : ctx_(ctx) {
	for(auto& s: slots_) s.timer = std::make_unique<FrameTimer>(ctx);
}

Frames::~Frames() {
	gpuWaitIdleEXT(ctx_.queue);
}

void Frames::collect(Slot& s, std::vector<GpuSample>& out) {
	if constexpr(Context::kTimerWaitsSubmission) {
		out.push_back({s.frame, s.timer->read_ns()});
		wait(ctx_.queue, s.submission);  // already complete; retires no-api chunks without spinning
	} else {
		wait(ctx_.queue, s.submission);
		out.push_back({s.frame, s.timer->read_ns()});
	}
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
	current_->submission = submit_checked(ctx_.queue, cmd_);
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
