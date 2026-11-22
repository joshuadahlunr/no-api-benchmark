#include "context.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace nab::dawn {

WGPUBuffer create_buffer(wgpudev::Device& d, uint64_t size, WGPUBufferUsage usage, const void* data) {
	WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
	desc.usage = usage | WGPUBufferUsage_CopyDst;
	desc.size = align_up(size, 4);
	WGPUBuffer buffer = wgpuDeviceCreateBuffer(d.device, &desc);
	if(!buffer) throw std::runtime_error("wgpuDeviceCreateBuffer failed");
	if(data) wgpuQueueWriteBuffer(d.queue, buffer, 0, data, size);
	return buffer;
}

void map_read(wgpudev::Device& d, WGPUBuffer buffer, void* out, uint64_t size) {
	WGPUMapAsyncStatus status = WGPUMapAsyncStatus_Error;
	WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
	callback.mode = WGPUCallbackMode_WaitAnyOnly;
	callback.callback = [](WGPUMapAsyncStatus s, WGPUStringView, void* userdata, void*) { *static_cast<WGPUMapAsyncStatus*>(userdata) = s; };
	callback.userdata1 = &status;
	wgpudev::wait(d, wgpuBufferMapAsync(buffer, WGPUMapMode_Read, 0, size, callback));
	if(status != WGPUMapAsyncStatus_Success) throw std::runtime_error("mapping a readback buffer failed");
	std::memcpy(out, wgpuBufferGetConstMappedRange(buffer, 0, size), size);
	wgpuBufferUnmap(buffer);
}

std::vector<uint8_t> read_buffer(wgpudev::Device& d, WGPUBuffer buffer, uint64_t size) {
	WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
	desc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
	desc.size = size;
	WGPUBuffer staging = wgpuDeviceCreateBuffer(d.device, &desc);
	WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(d.device, nullptr);
	wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer, 0, staging, 0, size);
	WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
	wgpuCommandEncoderRelease(encoder);
	wgpuQueueSubmit(d.queue, 1, &commands);
	wgpuCommandBufferRelease(commands);
	std::vector<uint8_t> out(size);
	map_read(d, staging, out.data(), size);
	wgpuBufferRelease(staging);
	wgpudev::check_errors(d);
	return out;
}

void wait_idle(wgpudev::Device& d) {
	WGPUQueueWorkDoneCallbackInfo callback = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
	callback.mode = WGPUCallbackMode_WaitAnyOnly;
	callback.callback = [](WGPUQueueWorkDoneStatus, WGPUStringView, void*, void*) {};
	wgpudev::wait(d, wgpuQueueOnSubmittedWorkDone(d.queue, callback));
}

WGPUShaderModule create_shader(wgpudev::Device& d, WGPUStringView code) {
	WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
	wgsl.code = code;
	WGPUShaderModuleDescriptor desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
	desc.nextInChain = &wgsl.chain;
	WGPUShaderModule module = wgpuDeviceCreateShaderModule(d.device, &desc);
	if(!module) throw std::runtime_error("wgpuDeviceCreateShaderModule failed");
	return module;
}

WGPUSampler create_nearest_sampler(wgpudev::Device& d) {
	WGPUSamplerDescriptor desc = WGPU_SAMPLER_DESCRIPTOR_INIT;
	desc.magFilter = WGPUFilterMode_Nearest;
	desc.minFilter = WGPUFilterMode_Nearest;
	desc.mipmapFilter = WGPUMipmapFilterMode_Nearest;
	desc.addressModeU = desc.addressModeV = desc.addressModeW = WGPUAddressMode_ClampToEdge;
	return wgpuDeviceCreateSampler(d.device, &desc);
}

Texture create_texture(wgpudev::Device& d, uint32_t width, uint32_t height, WGPUTextureUsage usage) {
	Texture t;
	t.width = width;
	t.height = height;
	WGPUTextureDescriptor desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
	desc.usage = usage;
	desc.dimension = WGPUTextureDimension_2D;
	desc.size = {width, height, 1};
	desc.format = WGPUTextureFormat_RGBA8Unorm;
	t.texture = wgpuDeviceCreateTexture(d.device, &desc);
	t.view = t.texture ? wgpuTextureCreateView(t.texture, nullptr) : nullptr;
	if(!t.texture || !t.view) throw std::runtime_error("creating a texture failed");
	return t;
}

void destroy(Texture& t) {
	if(t.view) wgpuTextureViewRelease(t.view);
	if(t.texture) {
		wgpuTextureDestroy(t.texture);
		wgpuTextureRelease(t.texture);
	}
	t = {};
}

void write_texture(wgpudev::Device& d, const Texture& t, const void* rgba) {
	WGPUTexelCopyTextureInfo dest = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
	dest.texture = t.texture;
	WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
	layout.bytesPerRow = t.width * 4;
	layout.rowsPerImage = t.height;
	WGPUExtent3D extent{t.width, t.height, 1};
	wgpuQueueWriteTexture(d.queue, &dest, rgba, (size_t)t.width * t.height * 4, &layout, &extent);
}

nab::Image read_texture(wgpudev::Device& d, const Texture& t) {
	const uint32_t row_bytes = t.width * 4;
	const uint32_t padded_row = (uint32_t)align_up(row_bytes, 256);
	WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
	desc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
	desc.size = (uint64_t)padded_row * t.height;
	WGPUBuffer buffer = wgpuDeviceCreateBuffer(d.device, &desc);
	WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(d.device, nullptr);
	WGPUTexelCopyTextureInfo source = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
	source.texture = t.texture;
	WGPUTexelCopyBufferInfo dest = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
	dest.buffer = buffer;
	dest.layout.bytesPerRow = padded_row;
	dest.layout.rowsPerImage = t.height;
	WGPUExtent3D extent{t.width, t.height, 1};
	wgpuCommandEncoderCopyTextureToBuffer(encoder, &source, &dest, &extent);
	WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
	wgpuCommandEncoderRelease(encoder);
	wgpuQueueSubmit(d.queue, 1, &commands);
	wgpuCommandBufferRelease(commands);
	std::vector<uint8_t> padded(desc.size);
	map_read(d, buffer, padded.data(), desc.size);
	wgpuBufferRelease(buffer);
	nab::Image out;
	out.width = t.width;
	out.height = t.height;
	out.rgba.resize((size_t)row_bytes * t.height);
	for(uint32_t y = 0; y < t.height; ++y)
		std::memcpy(out.rgba.data() + (size_t)y * row_bytes, padded.data() + (size_t)y * padded_row, row_bytes);
	wgpudev::check_errors(d);
	return out;
}

WGPURenderPassEncoder begin_pass(WGPUCommandEncoder encoder, WGPUTextureView view) {
	WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
	color.view = view;
	color.loadOp = WGPULoadOp_Clear;
	color.storeOp = WGPUStoreOp_Store;
	color.clearValue = {0, 0, 0, 0};
	WGPURenderPassDescriptor desc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
	desc.colorAttachmentCount = 1;
	desc.colorAttachments = &color;
	return wgpuCommandEncoderBeginRenderPass(encoder, &desc);
}

Frames::Frames(wgpudev::Device& d) : dev_(d) {
	for(auto& s: slots_) s.timestamps = std::make_unique<wgpudev::FrameTimestamps>(d);
}

Frames::~Frames() {
	for(auto& s: slots_)
		if(s.pending) (void)s.timestamps->read_ns();
}

void Frames::acquire(uint64_t index, std::vector<GpuSample>& out) {
	current_ = &slots_[index % kInFlight];
	if(current_->pending) {
		out.push_back({current_->frame, current_->timestamps->read_ns()});
		current_->pending = false;
	}
	current_->frame = index;
}

WGPUCommandEncoder Frames::begin() {
	encoder_ = wgpuDeviceCreateCommandEncoder(dev_.device, nullptr);
	current_->timestamps->begin(encoder_);
	return encoder_;
}

void Frames::submit() {
	current_->timestamps->end(encoder_);
	WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder_, nullptr);
	wgpuCommandEncoderRelease(encoder_);
	encoder_ = nullptr;
	wgpuQueueSubmit(dev_.queue, 1, &commands);
	wgpuCommandBufferRelease(commands);
}

void Frames::submitted() {
	current_->timestamps->submitted();
	current_->pending = true;
}

std::vector<GpuSample> Frames::drain() {
	std::vector<GpuSample> out;
	std::array<Slot*, kInFlight> order{};
	for(uint32_t i = 0; i < kInFlight; ++i) order[i] = &slots_[i];
	std::sort(order.begin(), order.end(), [](auto* a, auto* b) { return a->frame < b->frame; });
	for(auto* s: order)
		if(s->pending) {
			out.push_back({s->frame, s->timestamps->read_ns()});
			s->pending = false;
		}
	return out;
}

}  // namespace nab::dawn
