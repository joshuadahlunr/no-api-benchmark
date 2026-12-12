/// Shared raw WebGPU (Dawn) resource, synchronization, and frame-ring helpers.

#include "context.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>

namespace nab::dawn {

	static void submit_encoder(wgpudev::Device& device, WGPUCommandEncoder encoder);

	WGPUBuffer create_buffer(wgpudev::Device& device, uint64_t size_bytes, WGPUBufferUsage usage, const void* initial_data) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(size_bytes > 0, "buffer size must be positive");
		NAB_ASSERT(usage != WGPUBufferUsage_None, "buffer usage flags must be non-zero");
		NAB_ASSERT(initial_data == nullptr || size_bytes % 4 == 0, "initial upload size must be a multiple of 4");

		WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
		descriptor.usage = usage | WGPUBufferUsage_CopyDst;
		descriptor.size = align_up(size_bytes, 4);
		const WGPUBuffer buffer = wgpuDeviceCreateBuffer(device.device, &descriptor);
		if (buffer == nullptr) { throw std::runtime_error("wgpuDeviceCreateBuffer failed"); }
		if (initial_data != nullptr) { wgpuQueueWriteBuffer(device.queue, buffer, 0, initial_data, size_bytes); }

		NAB_ASSERT(buffer != nullptr, "created WebGPU buffer must be non-null");
		return buffer;
	}

	void map_read(wgpudev::Device& device, WGPUBuffer buffer, void* destination, uint64_t size_bytes) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(buffer != nullptr, "readback buffer must be non-null");
		NAB_ASSERT(destination != nullptr, "readback destination must be non-null");
		NAB_ASSERT(size_bytes > 0, "readback size must be positive");

		WGPUMapAsyncStatus status = WGPUMapAsyncStatus_Error;
		WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
		callback.mode = WGPUCallbackMode_WaitAnyOnly;
		callback.callback = [](WGPUMapAsyncStatus map_status, WGPUStringView, void* userdata, void*) { *static_cast<WGPUMapAsyncStatus*>(userdata) = map_status; };
		callback.userdata1 = &status;
		wgpudev::wait(device, wgpuBufferMapAsync(buffer, WGPUMapMode_Read, 0, size_bytes, callback));
		if (status != WGPUMapAsyncStatus_Success) { throw std::runtime_error("mapping a readback buffer failed"); }
		NAB_DEFER(wgpuBufferUnmap(buffer));

		const void* mapped = wgpuBufferGetConstMappedRange(buffer, 0, size_bytes);
		if (mapped == nullptr) { throw std::runtime_error("reading mapped readback buffer failed"); }
		std::memcpy(destination, mapped, size_bytes);

		NAB_ASSERT(status == WGPUMapAsyncStatus_Success, "completed map status must be success");
	}

	std::vector<uint8_t> read_buffer(wgpudev::Device& device, WGPUBuffer buffer, uint64_t size_bytes) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(buffer != nullptr, "source buffer must be non-null");
		NAB_ASSERT(size_bytes > 0, "readback size must be positive");

		WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
		descriptor.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
		descriptor.size = size_bytes;
		const WGPUBuffer staging = wgpuDeviceCreateBuffer(device.device, &descriptor);
		if (staging == nullptr) { throw std::runtime_error("wgpuDeviceCreateBuffer failed"); }
		NAB_DEFER(wgpuBufferRelease(staging));

		const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device.device, nullptr);
		if (encoder == nullptr) { throw std::runtime_error("wgpuDeviceCreateCommandEncoder failed"); }
		wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer, 0, staging, 0, size_bytes);
		submit_encoder(device, encoder);

		std::vector<uint8_t> bytes(size_bytes);
		map_read(device, staging, bytes.data(), size_bytes);
		wgpudev::check_errors(device);

		NAB_ASSERT(bytes.size() == size_bytes, "readback byte count must match requested size");
		return bytes;
	}

	void wait_idle(wgpudev::Device& device) {
		wgpudev::validate_invariants(device);

		WGPUQueueWorkDoneCallbackInfo callback = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
		callback.mode = WGPUCallbackMode_WaitAnyOnly;
		callback.callback = [](WGPUQueueWorkDoneStatus, WGPUStringView, void*, void*) { };
		const WGPUFuture done = wgpuQueueOnSubmittedWorkDone(device.queue, callback);
		wgpudev::wait(device, done);

		NAB_ASSERT(done.id != 0, "queue work-done future must be non-zero");
	}

	WGPUShaderModule create_shader(wgpudev::Device& device, WGPUStringView code) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(code.data != nullptr, "WGSL source pointer must be non-null");
		NAB_ASSERT(code.length > 0, "WGSL source length must be positive");

		WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
		wgsl.code = code;
		WGPUShaderModuleDescriptor descriptor = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
		descriptor.nextInChain = &wgsl.chain;
		const WGPUShaderModule shader_module = wgpuDeviceCreateShaderModule(device.device, &descriptor);
		if (shader_module == nullptr) { throw std::runtime_error("wgpuDeviceCreateShaderModule failed"); }

		NAB_ASSERT(shader_module != nullptr, "created shader module must be non-null");
		return shader_module;
	}

	WGPUSampler create_nearest_sampler(wgpudev::Device& device) {
		wgpudev::validate_invariants(device);

		WGPUSamplerDescriptor descriptor = WGPU_SAMPLER_DESCRIPTOR_INIT;
		descriptor.magFilter = WGPUFilterMode_Nearest;
		descriptor.minFilter = WGPUFilterMode_Nearest;
		descriptor.mipmapFilter = WGPUMipmapFilterMode_Nearest;
		descriptor.addressModeU = WGPUAddressMode_ClampToEdge;
		descriptor.addressModeV = WGPUAddressMode_ClampToEdge;
		descriptor.addressModeW = WGPUAddressMode_ClampToEdge;
		const WGPUSampler sampler = wgpuDeviceCreateSampler(device.device, &descriptor);
		if (sampler == nullptr) { throw std::runtime_error("wgpuDeviceCreateSampler failed"); }

		NAB_ASSERT(sampler != nullptr, "created nearest sampler must be non-null");
		return sampler;
	}

	void validate_invariants(const Texture& texture) {
		NAB_ASSERT(texture.texture != nullptr, "WebGPU texture handle must be non-null");
		NAB_ASSERT(texture.view != nullptr, "WebGPU texture view handle must be non-null");
		NAB_ASSERT(texture.width > 0, "texture width must be positive");
		NAB_ASSERT(texture.height > 0, "texture height must be positive");
	}

	Texture create_texture(wgpudev::Device& device, uint32_t width, uint32_t height, WGPUTextureUsage usage) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(width > 0, "texture width must be positive");
		NAB_ASSERT(height > 0, "texture height must be positive");
		NAB_ASSERT(usage != WGPUTextureUsage_None, "texture usage flags must be non-zero");

		Texture result;
		bool committed = false;
		NAB_DEFER(if (!committed) { destroy_texture(result); });

		result.width = width;
		result.height = height;
		WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
		descriptor.usage = usage;
		descriptor.dimension = WGPUTextureDimension_2D;
		descriptor.size = { width, height, 1 };
		descriptor.format = WGPUTextureFormat_RGBA8Unorm;
		result.texture = wgpuDeviceCreateTexture(device.device, &descriptor);
		if (result.texture == nullptr) { throw std::runtime_error("creating a texture failed"); }
		result.view = wgpuTextureCreateView(result.texture, nullptr);
		if (result.view == nullptr) { throw std::runtime_error("creating a texture failed"); }
		committed = true;

		validate_invariants(result);
		return result;
	}

	void destroy_texture(Texture& texture) {
		NAB_ASSERT(texture.view == nullptr || texture.texture != nullptr, "texture view requires a live texture handle");

		if (texture.view != nullptr) { wgpuTextureViewRelease(texture.view); }
		if (texture.texture != nullptr) {
			wgpuTextureDestroy(texture.texture);
			wgpuTextureRelease(texture.texture);
		}
		texture = { };

		NAB_ASSERT(texture.texture == nullptr, "destroyed texture handle must be null");
		NAB_ASSERT(texture.view == nullptr, "destroyed texture view must be null");
	}

	void write_texture(wgpudev::Device& device, const Texture& texture, const void* rgba) {
		wgpudev::validate_invariants(device);
		validate_invariants(texture);
		NAB_ASSERT(rgba != nullptr, "RGBA source data must be non-null");

		WGPUTexelCopyTextureInfo destination = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		destination.texture = texture.texture;
		WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
		layout.bytesPerRow = texture.width * 4;
		layout.rowsPerImage = texture.height;
		const WGPUExtent3D extent { texture.width, texture.height, 1 };
		const size_t byte_count = static_cast<size_t>(texture.width) * texture.height * 4;
		wgpuQueueWriteTexture(device.queue, &destination, rgba, byte_count, &layout, &extent);
	}

	nab::Image read_texture(wgpudev::Device& device, const Texture& texture) {
		wgpudev::validate_invariants(device);
		validate_invariants(texture);

		const uint32_t row_bytes = texture.width * 4;
		const uint32_t padded_row_bytes = static_cast<uint32_t>(align_up(row_bytes, 256));
		const uint64_t buffer_bytes = static_cast<uint64_t>(padded_row_bytes) * texture.height;
		WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
		descriptor.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
		descriptor.size = buffer_bytes;
		const WGPUBuffer staging = wgpuDeviceCreateBuffer(device.device, &descriptor);
		if (staging == nullptr) { throw std::runtime_error("wgpuDeviceCreateBuffer failed"); }
		NAB_DEFER(wgpuBufferRelease(staging));

		const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device.device, nullptr);
		if (encoder == nullptr) { throw std::runtime_error("wgpuDeviceCreateCommandEncoder failed"); }
		WGPUTexelCopyTextureInfo source = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		source.texture = texture.texture;
		WGPUTexelCopyBufferInfo destination = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
		destination.buffer = staging;
		destination.layout.bytesPerRow = padded_row_bytes;
		destination.layout.rowsPerImage = texture.height;
		const WGPUExtent3D extent { texture.width, texture.height, 1 };
		wgpuCommandEncoderCopyTextureToBuffer(encoder, &source, &destination, &extent);
		submit_encoder(device, encoder);

		std::vector<uint8_t> padded(buffer_bytes);
		map_read(device, staging, padded.data(), buffer_bytes);

		nab::Image image;
		image.width = texture.width;
		image.height = texture.height;
		image.rgba.resize(static_cast<size_t>(row_bytes) * texture.height);
		for (uint32_t row = 0; row < texture.height; ++row) { std::memcpy(image.rgba.data() + (static_cast<size_t>(row) * row_bytes), padded.data() + (static_cast<size_t>(row) * padded_row_bytes), row_bytes); }
		wgpudev::check_errors(device);

		NAB_ASSERT(image.width == texture.width, "readback image width must match texture");
		NAB_ASSERT(image.height == texture.height, "readback image height must match texture");
		NAB_ASSERT(image.rgba.size() == static_cast<size_t>(row_bytes) * texture.height, "readback byte count must match RGBA8 extent");
		return image;
	}

	WGPURenderPassEncoder begin_pass(WGPUCommandEncoder encoder, WGPUTextureView color_view) {
		NAB_ASSERT(encoder != nullptr, "command encoder must be non-null");
		NAB_ASSERT(color_view != nullptr, "render pass color view must be non-null");

		WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
		color.view = color_view;
		color.loadOp = WGPULoadOp_Clear;
		color.storeOp = WGPUStoreOp_Store;
		color.clearValue = { 0.0, 0.0, 0.0, 0.0 };
		WGPURenderPassDescriptor descriptor = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
		descriptor.colorAttachmentCount = 1;
		descriptor.colorAttachments = &color;
		const WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &descriptor);
		if (pass == nullptr) { throw std::runtime_error("wgpuCommandEncoderBeginRenderPass failed"); }

		NAB_ASSERT(pass != nullptr, "begun render pass encoder must be non-null");
		return pass;
	}

	void validate_invariants(const Frames& frames) {
		NAB_ASSERT(frames.device != nullptr, "frame tracker must reference a live device");
		wgpudev::validate_invariants(*frames.device);
		for (const FrameSlot& slot : frames.slots) {
			NAB_ASSERT(slot.timestamps != nullptr, "frame slot must own timestamp state");
			wgpudev::validate_invariants(*slot.timestamps);
		}
		NAB_ASSERT(frames.encoder == nullptr || frames.current != nullptr, "active encoder requires an acquired frame slot");
		NAB_ASSERT(frames.current == nullptr || frames.current == &frames.slots[0] || frames.current == &frames.slots[1], "current frame slot pointer must reference one of the ring slots");
	}

	Frames create_frames(wgpudev::Device& device) {
		wgpudev::validate_invariants(device);

		Frames frames;
		frames.device = &device;
		for (FrameSlot& slot : frames.slots) { slot.timestamps = std::make_unique<wgpudev::FrameTimestamps>(device); }

		validate_invariants(frames);
		return frames;
	}

	void destroy_frames(Frames& frames) {
		NAB_ASSERT(frames.encoder == nullptr || frames.device != nullptr, "active encoder requires a live device");
		NAB_ASSERT(frames.current == nullptr || frames.device != nullptr, "active frame slot requires a live device");

		if (frames.encoder != nullptr) {
			wgpuCommandEncoderRelease(frames.encoder);
			frames.encoder = nullptr;
		}
		for (FrameSlot& slot : frames.slots) {
			if (slot.pending) {
				NAB_ASSERT(slot.timestamps != nullptr, "pending frame slot must own timestamps");
				(void)slot.timestamps->read_ns();
				slot.pending = false;
			}
			slot.timestamps.reset();
			slot.frame_index = 0;
		}
		frames.current = nullptr;
		frames.device = nullptr;

		NAB_ASSERT(frames.device == nullptr, "destroyed frame tracker device must be null");
		NAB_ASSERT(frames.current == nullptr, "destroyed frame tracker current slot must be null");
		NAB_ASSERT(frames.encoder == nullptr, "destroyed frame tracker encoder must be null");
	}

	std::optional<GpuSample> acquire_frame(Frames& frames, uint64_t frame_index) {
		validate_invariants(frames);
		NAB_ASSERT(frames.encoder == nullptr, "previous frame encoder must be submitted before acquire");

		std::optional<GpuSample> completed;
		frames.current = &frames.slots[frame_index % Frames::kInFlight];
		if (frames.current->pending) {
			completed = GpuSample { frames.current->frame_index, frames.current->timestamps->read_ns() };
			frames.current->pending = false;
		}
		frames.current->frame_index = frame_index;

		NAB_ASSERT(frames.current != nullptr, "acquired frame slot must be non-null");
		NAB_ASSERT(!frames.current->pending, "acquired frame slot must not still be pending");
		return completed;
	}

	WGPUCommandEncoder begin_frame(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.current != nullptr, "frame slot must be acquired before begin");
		NAB_ASSERT(frames.encoder == nullptr, "command encoder must not already be active");

		frames.encoder = wgpuDeviceCreateCommandEncoder(frames.device->device, nullptr);
		if (frames.encoder == nullptr) { throw std::runtime_error("wgpuDeviceCreateCommandEncoder failed"); }
		frames.current->timestamps->begin(frames.encoder);

		NAB_ASSERT(frames.encoder != nullptr, "begun command encoder must be non-null");
		return frames.encoder;
	}

	void submit_frame(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.current != nullptr, "frame slot must be active during submit");
		NAB_ASSERT(frames.encoder != nullptr, "command encoder must be active during submit");

		frames.current->timestamps->end(frames.encoder);
		const WGPUCommandEncoder active_encoder = frames.encoder;
		frames.encoder = nullptr;
		submit_encoder(*frames.device, active_encoder);

		NAB_ASSERT(frames.encoder == nullptr, "command encoder must be cleared after submit");
	}

	void mark_frame_submitted(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.current != nullptr, "frame slot must be active after submit");
		NAB_ASSERT(frames.encoder == nullptr, "command encoder must be finished before mapping timestamps");
		NAB_ASSERT(!frames.current->pending, "frame slot must not already be pending");

		frames.current->timestamps->submitted();
		frames.current->pending = true;

		NAB_ASSERT(frames.current->pending, "frame slot must be marked pending after submission");
	}

	std::vector<GpuSample> drain_frames(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.encoder == nullptr, "command encoder must be finished before draining");

		std::vector<GpuSample> samples;
		std::array<FrameSlot*, Frames::kInFlight> ordered { };
		for (uint32_t i = 0; i < Frames::kInFlight; ++i) { ordered[i] = &frames.slots[i]; }
		std::sort(ordered.begin(), ordered.end(), [](const FrameSlot* left, const FrameSlot* right) { return left->frame_index < right->frame_index; });
		for (FrameSlot* slot : ordered) {
			if (slot->pending) {
				samples.push_back({ slot->frame_index, slot->timestamps->read_ns() });
				slot->pending = false;
			}
		}

		for (const FrameSlot& slot : frames.slots) { NAB_ASSERT(!slot.pending, "all frame slots must be idle after drain"); }
		return samples;
	}

	// --- helpers ---

	static void submit_encoder(wgpudev::Device& device, WGPUCommandEncoder encoder) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(encoder != nullptr, "command encoder to submit must be non-null");

		NAB_DEFER(wgpuCommandEncoderRelease(encoder));
		const WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		if (commands == nullptr) { throw std::runtime_error("wgpuCommandEncoderFinish failed"); }
		NAB_DEFER(wgpuCommandBufferRelease(commands));
		wgpuQueueSubmit(device.queue, 1, &commands);

		NAB_ASSERT(commands != nullptr, "finished command buffer must be non-null");
	}

} // namespace nab::dawn
