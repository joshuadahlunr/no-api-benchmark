#include "common.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::noapi {

	static constexpr size_t kBufferAlignmentBytes = 16;
	static constexpr size_t kStagingAlignmentBytes = 256;
	static constexpr size_t kRgbaBytesPerPixel = 4;

	[[nodiscard]] static size_t align_up(size_t value, size_t alignment_bytes);
	static void flush_chunk(UploadBatch& batch, size_t buffer_begin, size_t buffer_end, size_t texture_begin, size_t texture_end, size_t staging_bytes);
	static void collect_slot(Frames& frames, FrameSlot& slot, std::vector<GpuSample>& samples);

	std::string apply_ablations() {
#ifdef NAB_NOAPI_ABLATIONS
		const auto flags = static_cast<ABLATION_FLAGS_EXT>(NAB_NOAPI_ABLATIONS);
		gpuSetAblationsEXT(flags);
		const std::string suffix = NAB_NOAPI_SUFFIX;

		NAB_ASSERT(!suffix.empty(), "ablation build must define a non-empty suffix");
		return suffix;
#else
		return { };
#endif
	}

	void record_ablations(GpuQueue* queue, DeviceInfo& info) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null when recording ablations");

#ifdef NAB_NOAPI_ABLATIONS
		const auto expected = static_cast<ABLATION_FLAGS_EXT>(NAB_NOAPI_ABLATIONS);
		const ABLATION_FLAGS_EXT applied = gpuGetQueueAblationsEXT(queue);
		if (applied != expected) { throw std::runtime_error("the queue did not get this build's ablations"); }
		info.extra["noapi_ablations"] = std::to_string(static_cast<unsigned>(applied));
#else
		(void)queue;
		info.extra["noapi_ablations"] = "0";
#endif

		NAB_ASSERT(!info.extra["noapi_ablations"].empty(), "recorded ablation flags must be non-empty");
	}

	void add_module(const char* name, std::string_view source) {
		NAB_ASSERT(name != nullptr, "shader module name must be non-null");
		NAB_ASSERT(name[0] != '\0', "shader module name must be non-empty");
		NAB_ASSERT(!source.empty(), "shader module source must be non-empty");

		gpuAddShaderModuleEXT(name, GpuStringView { source.data(), source.size() });
	}

	uint64_t submit_checked(GpuQueue* queue, GpuCommandBuffer* command_buffer) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null");
		NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");

		const uint64_t submission = gpuSubmit(queue, { &command_buffer, 1 });
		if (submission == 0) { throw std::runtime_error("gpuSubmit failed"); }

		NAB_ASSERT(submission > 0, "successful submission index must be positive");
		return submission;
	}

	void wait(GpuQueue* queue, uint64_t submission) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null");
		NAB_ASSERT(submission > 0, "submission index to wait on must be positive");

		gpuWaitSemaphore(queue, gpuGetSubmissionSemaphoreEXT(queue), submission);
	}

	GpuTextureDescriptor* alloc_descriptor_heap(Context& context, size_t count) {
		validate_invariants(context);
		NAB_ASSERT(count > 0, "descriptor heap entry count must be positive");

		const size_t bytes = std::max(count * sizeof(GpuTextureDescriptor), min_heap_bytes(context));
		auto* heap = static_cast<GpuTextureDescriptor*>(gpuMalloc(context.queue, bytes, alignof(GpuTextureDescriptor), MEMORY_DESCRIPTOR_HEAP));
		if (heap == nullptr) { throw std::runtime_error("gpuMalloc(MEMORY_DESCRIPTOR_HEAP) failed"); }

		NAB_ASSERT(heap != nullptr, "allocated descriptor heap must be non-null");
		return heap;
	}

	gpu* upload_default(GpuQueue* queue, const void* data, size_t bytes, std::vector<void*>& owned) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null");
		NAB_ASSERT(data != nullptr, "default upload source data must be non-null");
		NAB_ASSERT(bytes > 0, "default upload byte size must be positive");

		void* host = gpuMalloc(queue, bytes, kBufferAlignmentBytes, MEMORY_DEFAULT);
		if (host == nullptr) { throw std::runtime_error("gpuMalloc failed"); }
		std::memcpy(host, data, bytes);
		owned.push_back(host);
		gpu* device = gpuHostToDevicePointer(queue, host);
		gpuSyncMemoryEXT(queue, device);

		NAB_ASSERT(device != nullptr, "device pointer for default upload must be non-null");
		NAB_ASSERT(!owned.empty(), "owned allocation list must record host pointer");
		return device;
	}

	gpu* upload_gpu(GpuQueue* queue, const void* data, size_t bytes) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null");
		NAB_ASSERT(bytes > 0, "GPU upload byte size must be positive");

		gpu* device = static_cast<gpu*>(gpuMalloc(queue, bytes, kBufferAlignmentBytes, MEMORY_GPU));
		if (device == nullptr) { throw std::runtime_error("gpuMalloc(MEMORY_GPU) failed"); }
		if (data == nullptr) {
			NAB_ASSERT(device != nullptr, "allocated GPU memory pointer must be non-null");
			return device;
		}
		bool committed = false;
		NAB_DEFER(if (!committed) { gpuFree(queue, device); });

		void* staging = gpuMalloc(queue, bytes, kBufferAlignmentBytes, MEMORY_DEFAULT);
		if (staging == nullptr) { throw std::runtime_error("gpuMalloc(staging) failed"); }
		NAB_DEFER(gpuFree(queue, staging));

		std::memcpy(staging, data, bytes);
		gpu* staging_gpu = gpuHostToDevicePointer(queue, staging);
		GpuCommandBuffer* command_buffer = gpuStartCommandRecording(queue);
		gpuSyncMemoryEXT(command_buffer, staging_gpu);
		gpuMemCpy(command_buffer, device, staging_gpu, bytes);
		gpuBarrier(command_buffer, STAGE_TRANSFER, STAGE_ALL);
		wait(queue, submit_checked(queue, command_buffer));
		committed = true;

		NAB_ASSERT(device != nullptr, "uploaded GPU memory pointer must be non-null");
		return device;
	}

	std::vector<uint8_t> read_memory(Context& context, gpu* source, size_t bytes) {
		validate_invariants(context);
		NAB_ASSERT(source != nullptr, "readback source pointer must be non-null");
		NAB_ASSERT(bytes > 0, "readback byte size must be positive");

		GpuQueue* queue = context.queue;
		gpuWaitIdleEXT(queue);
		auto* host = static_cast<uint8_t*>(gpuMalloc(queue, bytes, kBufferAlignmentBytes, MEMORY_READBACK));
		if (host == nullptr) { throw std::runtime_error("gpuMalloc(MEMORY_READBACK) failed"); }
		NAB_DEFER(gpuFree(queue, host));

		gpu* destination = gpuHostToDevicePointer(queue, host);
		GpuCommandBuffer* command_buffer = gpuStartCommandRecording(queue);
		gpuBarrier(command_buffer, STAGE_ALL, STAGE_TRANSFER);
		gpuMemCpy(command_buffer, destination, source, bytes);
		gpuSyncMemoryEXT(command_buffer, destination);
		wait(queue, submit_checked(queue, command_buffer));
		std::vector<uint8_t> output(host, host + bytes);
		check_errors(context);

		NAB_ASSERT(output.size() == bytes, "readback byte count must match requested size");
		return output;
	}

	Texture create_texture(GpuQueue* queue, uint32_t width, uint32_t height, TEXTURE_USAGE_FLAGS usage, FORMAT format, uint32_t mips, uint32_t samples) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null");
		NAB_ASSERT(width > 0, "texture width must be positive");
		NAB_ASSERT(height > 0, "texture height must be positive");
		NAB_ASSERT(usage != 0, "texture usage flags must be non-zero");
		NAB_ASSERT(mips > 0, "texture mip count must be positive");
		NAB_ASSERT(samples > 0, "texture sample count must be positive");

		Texture texture;
		texture.width = width;
		texture.height = height;
		const GpuTextureDesc descriptor {
			.type = TEXTURE_2D,
			.dimensions = { width, height, 1 },
			.mipCount = mips,
			.sampleCount = samples,
			.format = format,
			.usage = usage,
		};
		texture.memory = static_cast<gpu*>(gpuMalloc(queue, gpuTextureSizeAlign(queue, descriptor), MEMORY_TEXTURE));
		bool committed = false;
		NAB_DEFER(if (!committed && texture.memory != nullptr) { gpuFree(queue, texture.memory); });

		texture.texture = texture.memory != nullptr ? gpuCreateTexture(queue, descriptor, texture.memory) : nullptr;
		if (texture.texture == nullptr) { throw std::runtime_error(std::format("gpuCreateTexture failed for a {}x{} texture of format {} with {} mips and usage {:#x}", width, height, static_cast<int>(format), mips, static_cast<unsigned>(usage))); }
		committed = true;

		validate_invariants(texture);
		return texture;
	}

	void free_texture(GpuQueue* queue, Texture& texture) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null");
		NAB_ASSERT(texture.texture == nullptr || texture.memory != nullptr, "texture handle requires backing memory");

		// no-api frees textures by releasing their backing memory allocation.
		if (texture.memory != nullptr) { gpuFree(queue, texture.memory); }
		texture = { };

		NAB_ASSERT(texture.texture == nullptr, "freed texture handle must be null");
		NAB_ASSERT(texture.memory == nullptr, "freed texture memory must be null");
	}

	void upload_texture(GpuQueue* queue, const Texture& texture, const void* rgba) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null");
		validate_invariants(texture);
		NAB_ASSERT(rgba != nullptr, "texture upload pixels must be non-null");

		const size_t bytes = static_cast<size_t>(texture.width) * texture.height * kRgbaBytesPerPixel;
		void* staging = gpuMalloc(queue, bytes, kStagingAlignmentBytes, MEMORY_DEFAULT);
		if (staging == nullptr) { throw std::runtime_error("gpuMalloc(staging) failed"); }
		NAB_DEFER(gpuFree(queue, staging));

		std::memcpy(staging, rgba, bytes);
		gpu* staging_gpu = gpuHostToDevicePointer(queue, staging);
		GpuCommandBuffer* command_buffer = gpuStartCommandRecording(queue);
		gpuSyncMemoryEXT(command_buffer, staging_gpu);
		gpuCopyToTexture(command_buffer, texture.memory, staging_gpu, texture.texture);
		gpuBarrier(command_buffer, STAGE_TRANSFER, STAGE_ALL);
		wait(queue, submit_checked(queue, command_buffer));
	}

	Image read_texture(Context& context, const Texture& texture) {
		validate_invariants(context);
		validate_invariants(texture);

		GpuQueue* queue = context.queue;
		gpuWaitIdleEXT(queue);
		const size_t bytes = static_cast<size_t>(texture.width) * texture.height * kRgbaBytesPerPixel;
		auto* host = static_cast<uint8_t*>(gpuMalloc(queue, bytes, kBufferAlignmentBytes, MEMORY_READBACK));
		if (host == nullptr) { throw std::runtime_error("gpuMalloc(MEMORY_READBACK) failed"); }
		NAB_DEFER(gpuFree(queue, host));

		gpu* destination = gpuHostToDevicePointer(queue, host);
		GpuCommandBuffer* command_buffer = gpuStartCommandRecording(queue);
		gpuBarrier(command_buffer, STAGE_ALL, STAGE_TRANSFER);
		gpuCopyFromTexture(command_buffer, destination, texture.memory, texture.texture);
		gpuSyncMemoryEXT(command_buffer, destination);
		wait(queue, submit_checked(queue, command_buffer));
		Image output;
		output.width = texture.width;
		output.height = texture.height;
		output.rgba.assign(host, host + bytes);
		check_errors(context);

		NAB_ASSERT(output.width == texture.width, "readback image width must match texture width");
		NAB_ASSERT(output.height == texture.height, "readback image height must match texture height");
		NAB_ASSERT(output.rgba.size() == bytes, "readback image byte size must match RGBA8 dimensions");
		return output;
	}

	void validate_invariants(const Texture& texture) {
		NAB_ASSERT(texture.texture != nullptr, "texture handle must be non-null");
		NAB_ASSERT(texture.memory != nullptr, "texture backing memory must be non-null");
		NAB_ASSERT(texture.width > 0, "texture width must be positive");
		NAB_ASSERT(texture.height > 0, "texture height must be positive");
	}

	gpu* batch_add_buffer(UploadBatch& batch, const void* data, size_t bytes) {
		validate_invariants(batch);
		NAB_ASSERT(bytes > 0, "batched buffer byte size must be positive");

		gpu* device = static_cast<gpu*>(gpuMalloc(batch.queue, bytes, kBufferAlignmentBytes, MEMORY_GPU));
		if (device == nullptr) { throw std::runtime_error("gpuMalloc(MEMORY_GPU) failed"); }
		if (data != nullptr) { batch.buffers.push_back({ device, data, bytes }); }

		NAB_ASSERT(device != nullptr, "batched GPU buffer pointer must be non-null");
		return device;
	}

	void batch_add_texture(UploadBatch& batch, const Texture& texture, uint32_t mip, const void* data, size_t bytes, MipMode mip_mode) {
		validate_invariants(batch);
		validate_invariants(texture);
		NAB_ASSERT(data != nullptr, "batched texture source data must be non-null");
		NAB_ASSERT(bytes > 0, "batched texture byte size must be positive");

		batch.textures.push_back({ texture, data, bytes, mip, mip_mode });

		NAB_ASSERT(!batch.textures.empty(), "batch texture queue must be non-empty after enqueue");
	}

	void batch_flush(UploadBatch& batch) {
		validate_invariants(batch);

		size_t buffer_index = 0;
		size_t texture_index = 0;
		while (buffer_index < batch.buffers.size() || texture_index < batch.textures.size()) {
			const size_t buffer_begin = buffer_index;
			const size_t texture_begin = texture_index;
			size_t used_bytes = 0;
			while (buffer_index < batch.buffers.size()) {
				const size_t needed_bytes = align_up(batch.buffers[buffer_index].bytes, kStagingAlignmentBytes);
				if (used_bytes > 0 && used_bytes + needed_bytes > batch.chunk_bytes) { break; }
				used_bytes += needed_bytes;
				++buffer_index;
			}
			if (buffer_index == batch.buffers.size()) {
				while (texture_index < batch.textures.size()) {
					const size_t needed_bytes = align_up(batch.textures[texture_index].bytes, kStagingAlignmentBytes);
					if (used_bytes > 0 && used_bytes + needed_bytes > batch.chunk_bytes) { break; }
					used_bytes += needed_bytes;
					++texture_index;
				}
			}
			flush_chunk(batch, buffer_begin, buffer_index, texture_begin, texture_index, used_bytes);
		}
		batch.buffers.clear();
		batch.textures.clear();

		NAB_ASSERT(batch.buffers.empty(), "flushed batch buffer list must be empty");
		NAB_ASSERT(batch.textures.empty(), "flushed batch texture list must be empty");
	}

	void validate_invariants(const UploadBatch& batch) {
		NAB_ASSERT(batch.queue != nullptr, "upload batch queue must be non-null");
		NAB_ASSERT(batch.chunk_bytes >= kStagingAlignmentBytes, "upload batch chunk size must fit staging alignment");
	}

	Frames::Frames(Context& owner_context) : context(owner_context) {
		validate_invariants(context);

		for (FrameSlot& slot : slots) { slot.timer = std::make_unique<FrameTimer>(context); }

		validate_invariants(*this);
	}

	Frames::~Frames() {
		validate_invariants(*this);

		gpuWaitIdleEXT(context.queue);
	}

	std::vector<GpuSample> acquire_frame(Frames& frames, uint64_t index) {
		validate_invariants(frames);
		NAB_ASSERT(frames.command_buffer == nullptr, "previous frame command buffer must be submitted before acquire");

		std::vector<GpuSample> samples;
		frames.current = &frames.slots[index % Frames::kInFlight];
		if (frames.current->pending) { collect_slot(frames, *frames.current, samples); }
		frames.current->frame = index;

		NAB_ASSERT(frames.current != nullptr, "acquired frame slot must be non-null");
		NAB_ASSERT(!frames.current->pending, "acquired frame slot must no longer be pending");
		NAB_ASSERT(frames.current->frame == index, "acquired frame slot must track current frame index");
		return samples;
	}

	GpuCommandBuffer* begin_frame(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.current != nullptr, "frame slot must be acquired before begin");
		NAB_ASSERT(frames.command_buffer == nullptr, "command buffer must not already be open");
		NAB_ASSERT(!frames.current->pending, "frame slot must not be pending before begin");

		frames.command_buffer = gpuStartCommandRecording(frames.context.queue);
		begin_timer(*frames.current->timer, frames.command_buffer);

		NAB_ASSERT(frames.command_buffer != nullptr, "started command buffer must be non-null");
		return frames.command_buffer;
	}

	void submit_frame(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.current != nullptr, "frame slot must be acquired before submit");
		NAB_ASSERT(frames.command_buffer != nullptr, "command buffer must be open before submit");

		end_timer(*frames.current->timer, frames.command_buffer);
		frames.current->submission = submit_checked(frames.context.queue, frames.command_buffer);
		frames.command_buffer = nullptr;

		NAB_ASSERT(frames.current->submission > 0, "submitted frame must record a positive submission index");
		NAB_ASSERT(frames.command_buffer == nullptr, "command buffer must be cleared after submit");
	}

	void mark_frame_submitted(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.current != nullptr, "frame slot must be acquired before marking submitted");
		NAB_ASSERT(frames.command_buffer == nullptr, "command buffer must be submitted before marking submitted");
		NAB_ASSERT(frames.current->submission > 0, "frame slot must have a positive submission index");

		mark_timer_submitted(*frames.current->timer);
		frames.current->pending = true;

		NAB_ASSERT(frames.current->pending, "submitted frame slot must be marked pending");
	}

	std::vector<GpuSample> drain_frames(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.command_buffer == nullptr, "command buffer must be submitted before draining frames");

		std::vector<GpuSample> samples;
		std::array<FrameSlot*, Frames::kInFlight> order { };
		for (uint32_t i = 0; i < Frames::kInFlight; ++i) { order[i] = &frames.slots[i]; }
		std::sort(order.begin(), order.end(), [](const FrameSlot* left, const FrameSlot* right) { return left->frame < right->frame; });
		for (FrameSlot* slot : order) {
			if (slot->pending) { collect_slot(frames, *slot, samples); }
		}

		for (const FrameSlot& slot : frames.slots) { NAB_ASSERT(!slot.pending, "drained frame slots must have no pending submissions"); }
		return samples;
	}

	void validate_invariants(const Frames& frames) {
		noapi::validate_invariants(frames.context);
		for (const FrameSlot& slot : frames.slots) {
			NAB_ASSERT(slot.timer != nullptr, "every frame slot must own a FrameTimer");
			noapi::validate_invariants(*slot.timer);
			NAB_ASSERT(!slot.pending || slot.submission > 0, "pending frame slot requires a positive submission index");
		}
	}

	// --- helpers ---

	static size_t align_up(size_t value, size_t alignment_bytes) {
		NAB_ASSERT(alignment_bytes > 0, "alignment must be positive");
		NAB_ASSERT((alignment_bytes & (alignment_bytes - 1)) == 0, "alignment must be a power of two");

		const size_t mask = alignment_bytes - 1;
		const size_t aligned = (value + mask) & ~mask;

		NAB_ASSERT(aligned >= value, "aligned size must not be smaller than input");
		NAB_ASSERT((aligned & mask) == 0, "aligned size must satisfy alignment");
		return aligned;
	}

	static void flush_chunk(UploadBatch& batch, size_t buffer_begin, size_t buffer_end, size_t texture_begin, size_t texture_end, size_t staging_bytes) {
		validate_invariants(batch);
		NAB_ASSERT(buffer_begin <= buffer_end, "buffer chunk range must be ordered");
		NAB_ASSERT(buffer_end <= batch.buffers.size(), "buffer chunk end out of range");
		NAB_ASSERT(texture_begin <= texture_end, "texture chunk range must be ordered");
		NAB_ASSERT(texture_end <= batch.textures.size(), "texture chunk end out of range");

		if (buffer_begin == buffer_end && texture_begin == texture_end) { return; }
		NAB_ASSERT(staging_bytes > 0, "non-empty staging chunk must require positive bytes");

		auto* staging = static_cast<uint8_t*>(gpuMalloc(batch.queue, staging_bytes, kStagingAlignmentBytes, MEMORY_DEFAULT));
		if (staging == nullptr) { throw std::runtime_error("gpuMalloc(staging) failed"); }
		NAB_DEFER(gpuFree(batch.queue, staging));

		gpu* staging_gpu = gpuHostToDevicePointer(batch.queue, staging);
		size_t offset_bytes = 0;
		std::vector<size_t> buffer_offsets;
		std::vector<size_t> texture_offsets;
		buffer_offsets.reserve(buffer_end - buffer_begin);
		texture_offsets.reserve(texture_end - texture_begin);
		for (size_t i = buffer_begin; i < buffer_end; ++i) {
			buffer_offsets.push_back(offset_bytes);
			std::memcpy(staging + offset_bytes, batch.buffers[i].source, batch.buffers[i].bytes);
			offset_bytes = align_up(offset_bytes + batch.buffers[i].bytes, kStagingAlignmentBytes);
		}
		for (size_t i = texture_begin; i < texture_end; ++i) {
			texture_offsets.push_back(offset_bytes);
			std::memcpy(staging + offset_bytes, batch.textures[i].source, batch.textures[i].bytes);
			offset_bytes = align_up(offset_bytes + batch.textures[i].bytes, kStagingAlignmentBytes);
		}
		NAB_ASSERT(offset_bytes == staging_bytes, "packed staging bytes must match precomputed chunk size");

		GpuCommandBuffer* command_buffer = gpuStartCommandRecording(batch.queue);
		gpuSyncMemoryEXT(command_buffer, staging_gpu);
		for (size_t i = buffer_begin; i < buffer_end; ++i) { gpuMemCpy(command_buffer, batch.buffers[i].destination, staging_gpu + buffer_offsets[i - buffer_begin], batch.buffers[i].bytes); }
		bool any_mips = false;
		for (size_t i = texture_begin; i < texture_end; ++i) {
			const TextureCopy& copy = batch.textures[i];
			gpuCopyToTexture(command_buffer, copy.texture.memory, staging_gpu + texture_offsets[i - texture_begin], copy.texture.texture, copy.mip);
			if (copy.mip_mode == MipMode::GENERATE) { any_mips = true; }
		}
		gpuBarrier(command_buffer, STAGE_TRANSFER, STAGE_ALL);
		if (any_mips) {
			for (size_t i = texture_begin; i < texture_end; ++i) {
				if (batch.textures[i].mip_mode == MipMode::GENERATE) { gpuGenerateMipmapsEXT(command_buffer, batch.textures[i].texture.texture); }
			}
			gpuBarrier(command_buffer, STAGE_ALL, STAGE_ALL);
		}
		wait(batch.queue, submit_checked(batch.queue, command_buffer));
	}

	static void collect_slot(Frames& frames, FrameSlot& slot, std::vector<GpuSample>& samples) {
		validate_invariants(frames);
		NAB_ASSERT(slot.pending, "only pending frame slots may be collected");
		NAB_ASSERT(slot.submission > 0, "pending frame slot must hold a positive submission index");

		if constexpr (Context::kTimerWaitsSubmission) {
			samples.push_back({ slot.frame, read_timer_ns(*slot.timer) });
			wait(frames.context.queue, slot.submission); // already complete; retires no-api chunks without spinning
		} else {
			wait(frames.context.queue, slot.submission);
			samples.push_back({ slot.frame, read_timer_ns(*slot.timer) });
		}
		slot.pending = false;

		NAB_ASSERT(!slot.pending, "collected frame slot must be cleared");
		NAB_ASSERT(!samples.empty(), "collecting a pending slot must append a GPU sample");
	}

} // namespace nab::noapi
