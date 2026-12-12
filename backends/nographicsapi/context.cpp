#include "context.h"

#include <NoGraphicsAPIUtility/texture_upload.hpp>
#include <NoGraphicsAPIUtility/upload_queue.hpp>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::nga {

	struct UploaderImpl {
		gpu::UploadQueue queue;

		UploaderImpl(gpu::Device* device, uint64_t capacity_bytes) : queue(device, capacity_bytes) { }
	};

	[[nodiscard]] static std::string take_errors();
	[[nodiscard]] static uint64_t align_up(uint64_t value, uint64_t alignment);
	[[nodiscard]] static uint64_t compute_timestamp_mask(uint32_t valid_bits);
	[[nodiscard]] static gpu::Device* create_nga_device(const BackendOptions& options);
	static void release_context_handles(Context& context);
	static void describe_vulkan_device(DeviceInfo& info, const char* device_name);
	[[nodiscard]] static std::optional<GpuSample> collect_frame_slot(Frames& frames, FrameSlot& slot);

	void fail(const char* operation) {
		NAB_ASSERT(operation != nullptr, "operation label must be non-null");

		const std::string errors = take_errors();
		if (errors.empty()) { throw std::runtime_error(std::format("{} failed", operation)); }
		throw std::runtime_error(std::format("{} failed: {}", operation, errors));
	}

	void check_errors(const char* location) {
		NAB_ASSERT(location != nullptr, "error check location must be non-null");

		const std::string errors = take_errors();
		if (!errors.empty()) { throw std::runtime_error(std::format("NoGraphicsAPI reported errors ({}): {}", location, errors)); }
	}

	HeapPool create_heap_pool(gpu::Device* device, gpu::MemoryType memory_type, uint64_t chunk_size_bytes) {
		NAB_ASSERT(device != nullptr, "device must be non-null for heap pool");

		uint64_t resolved_chunk_bytes = chunk_size_bytes;
		if (resolved_chunk_bytes == 0) {
			const bool is_cpu_visible = memory_type == gpu::MemoryType::cpu_visible;
			resolved_chunk_bytes = is_cpu_visible ? (1ull << 20) : (16ull << 20);
		}
		HeapPool pool { };
		pool.device = device;
		pool.memory_type = memory_type;
		pool.chunk_size_bytes = resolved_chunk_bytes;

		validate_invariants(pool);
		return pool;
	}

	void destroy_heap_pool(HeapPool& pool) {
		NAB_ASSERT(pool.heaps.empty() || pool.device != nullptr, "non-empty heap pool requires a device");

		if (pool.device != nullptr) { validate_invariants(pool); }
		for (const gpu::GpuHeap& heap : pool.heaps) { gpu::destroy_gpu_heap(heap); }
		pool.heaps.clear();
		pool.used_bytes = 0;
		pool.device = nullptr;

		NAB_ASSERT(pool.heaps.empty(), "destroyed heap pool must hold no heaps");
		NAB_ASSERT(pool.device == nullptr, "destroyed heap pool device must be null");
	}

	gpu::GpuCpuRange<gpu::byte> allocate_heap(HeapPool& pool, uint64_t bytes, uint64_t alignment_bytes) {
		validate_invariants(pool);
		NAB_ASSERT(alignment_bytes > 0, "heap allocation alignment must be positive");

		const uint64_t alloc_bytes = std::max<uint64_t>(bytes, 16);
		const uint64_t alloc_alignment = std::max<uint64_t>(alignment_bytes, 16);
		uint64_t offset = 0;
		bool need_new = pool.heaps.empty();
		if (!need_new) {
			const uintptr_t base = reinterpret_cast<uintptr_t>(pool.heaps.back().range.gpu);
			offset = align_up(base + pool.used_bytes, alloc_alignment) - base;
			need_new = offset + alloc_bytes > pool.heaps.back().range.size;
		}
		if (need_new) {
			const uint64_t heap_size = align_up(std::max(alloc_bytes + alloc_alignment, pool.chunk_size_bytes), 256);
			const gpu::GpuHeap created = gpu::create_gpu_heap(pool.device, heap_size, pool.memory_type);
			if (created.owner == nullptr) { fail("create_gpu_heap"); }
			pool.heaps.push_back(created);
			const uintptr_t base = reinterpret_cast<uintptr_t>(pool.heaps.back().range.gpu);
			offset = align_up(base, alloc_alignment) - base;
		}
		const gpu::GpuHeap& active_heap = pool.heaps.back();
		pool.used_bytes = offset + alloc_bytes;
		gpu::byte* const cpu_ptr = active_heap.range.cpu != nullptr ? active_heap.range.cpu + offset : nullptr;
		const gpu::GpuCpuRange<gpu::byte> range {
			.cpu = cpu_ptr,
			.gpu = active_heap.range.gpu + offset,
			.size = alloc_bytes,
		};

		validate_invariants(pool);
		NAB_ASSERT(range.gpu != nullptr, "allocated GPU address must be non-null");
		NAB_ASSERT(range.size == alloc_bytes, "allocated range size must match request");
		return range;
	}

	void validate_invariants(const HeapPool& pool) {
		NAB_ASSERT(pool.device != nullptr, "heap pool device must be non-null");
		NAB_ASSERT(pool.chunk_size_bytes > 0, "heap pool chunk size must be positive");
		NAB_ASSERT(pool.heaps.empty() || pool.used_bytes <= pool.heaps.back().range.size, "heap pool cursor must fit active heap");
		NAB_ASSERT(pool.heaps.empty() || pool.heaps.back().owner != nullptr, "active GPU heap must have an owner");
	}

	TexturePool create_texture_pool(gpu::Device* device, uint64_t chunk_size_bytes) {
		NAB_ASSERT(device != nullptr, "device must be non-null for texture pool");

		TexturePool pool { };
		pool.device = device;
		pool.chunk_size_bytes = chunk_size_bytes;

		validate_invariants(pool);
		return pool;
	}

	void destroy_texture_pool(TexturePool& pool) {
		NAB_ASSERT(pool.textures.empty() || pool.device != nullptr, "non-empty texture pool requires a device");
		NAB_ASSERT(pool.heaps.empty() || pool.device != nullptr, "texture pool heaps require a device");

		if (pool.device != nullptr) { validate_invariants(pool); }
		for (gpu::Texture* texture : pool.textures) { gpu::destroy_texture(texture); }
		for (const gpu::TextureHeap& heap : pool.heaps) { gpu::destroy_texture_heap(heap); }
		pool.textures.clear();
		pool.heaps.clear();
		pool.used_bytes = 0;
		pool.device = nullptr;

		NAB_ASSERT(pool.textures.empty(), "destroyed texture pool must hold no textures");
		NAB_ASSERT(pool.heaps.empty(), "destroyed texture pool must hold no heaps");
	}

	gpu::Texture* create_pooled_texture(TexturePool& pool, const gpu::TextureDesc& descriptor) {
		validate_invariants(pool);
		NAB_ASSERT(descriptor.extent.x > 0, "texture width must be positive");
		NAB_ASSERT(descriptor.extent.y > 0, "texture height must be positive");

		const gpu::SizeAlign size_align = gpu::get_texture_size_align(pool.device, descriptor);
		if (size_align.size == 0) { fail("get_texture_size_align"); }
		uint64_t offset = align_up(pool.used_bytes, size_align.align);
		if (pool.heaps.empty() || offset + size_align.size > pool.heaps.back().size) {
			const gpu::TextureHeap created = gpu::create_texture_heap(pool.device, std::max(size_align.size, pool.chunk_size_bytes));
			if (created.owner == nullptr) { fail("create_texture_heap"); }
			pool.heaps.push_back(created);
			offset = 0;
		}
		gpu::Texture* const texture = check(gpu::create_texture(pool.device, descriptor, pool.heaps.back(), offset), "create_texture");
		pool.used_bytes = offset + size_align.size;
		pool.textures.push_back(texture);

		validate_invariants(pool);
		NAB_ASSERT(texture != nullptr, "created texture pointer must be non-null");
		return texture;
	}

	void validate_invariants(const TexturePool& pool) {
		NAB_ASSERT(pool.device != nullptr, "texture pool device must be non-null");
		NAB_ASSERT(pool.heaps.empty() || pool.used_bytes <= pool.heaps.back().size, "texture pool cursor must fit active heap");
		NAB_ASSERT(pool.heaps.empty() || pool.heaps.back().owner != nullptr, "active texture heap must have an owner");
		NAB_ASSERT(!pool.heaps.empty() || pool.textures.empty(), "placed textures require at least one texture heap");
	}

	SlotAllocator create_slot_allocator(uint32_t capacity) {
		NAB_ASSERT(capacity > 0, "slot allocator capacity must be positive");

		SlotAllocator allocator { };
		allocator.free_slots.assign(capacity, true);

		validate_invariants(allocator);
		return allocator;
	}

	uint32_t allocate_slots(SlotAllocator& allocator, uint32_t count) {
		validate_invariants(allocator);
		NAB_ASSERT(count > 0, "slot allocation count must be positive");
		NAB_ASSERT(count <= allocator.free_slots.size(), "slot allocation count exceeds heap capacity");

		uint32_t run = 0;
		for (uint32_t i = 0; i < allocator.free_slots.size(); ++i) {
			run = allocator.free_slots[i] ? run + 1 : 0;
			if (run == count) {
				const uint32_t first = i + 1 - count;
				for (uint32_t k = first; k <= i; ++k) { allocator.free_slots[k] = false; }

				NAB_ASSERT(first + count <= allocator.free_slots.size(), "allocated slot range must fit capacity");
				return first;
			}
		}
		throw std::runtime_error("NoGraphicsAPI backend: out of descriptor slots");
	}

	void release_slots(SlotAllocator& allocator, uint32_t first, uint32_t count) {
		validate_invariants(allocator);
		NAB_ASSERT(count > 0, "slot release count must be positive");
		NAB_ASSERT(first + count <= allocator.free_slots.size(), "released slot range must fit capacity");

		for (uint32_t k = first; k < first + count; ++k) {
			NAB_ASSERT(!allocator.free_slots[k], "released descriptor slot must currently be allocated");
			allocator.free_slots[k] = true;
		}
	}

	void validate_invariants(const SlotAllocator& allocator) { NAB_ASSERT(!allocator.free_slots.empty(), "slot allocator capacity must be non-zero"); }

	Context create_context(const BackendOptions& options) {
		Context context { };
		bool committed = false;
		NAB_DEFER(if (!committed) { release_context_handles(context); });

		context.device = create_nga_device(options);
		const gpu::DeviceCaps& capabilities = gpu::get_device_caps(context.device);
		if (!options.device.empty() && std::string(capabilities.device_name).find(options.device) == std::string::npos) { throw std::runtime_error(std::format("NoGraphicsAPI chose '{}', which does not match --device {}; it has no device selection", capabilities.device_name, options.device)); }
		context.timestamp_period_ns = capabilities.timestamp_period_ns;
		context.timestamp_mask = compute_timestamp_mask(capabilities.timestamp_valid_bits);
		context.device_name = capabilities.device_name;
		context.mesh_shaders = capabilities.indirect_mesh_draw;
		context.texture_slots = create_slot_allocator(kTextureSlotCapacity);
		context.sampler_slots = create_slot_allocator(kSamplerSlotCapacity);

		context.texture_heap = check(gpu::create_texture_descriptor_heap(context.device, kTextureSlotCapacity), "create_texture_descriptor_heap");
		context.sampler_heap = check(gpu::create_sampler_descriptor_heap(context.device, kSamplerSlotCapacity), "create_sampler_descriptor_heap");
		context.timeline = check(gpu::create_timeline_semaphore(context.device), "create_timeline_semaphore");
		context.command_pool = check(gpu::create_command_pool(context.device), "create_command_pool");
		check_errors("device setup");
		committed = true;

		validate_invariants(context);
		return context;
	}

	void destroy_context(Context& context) {
		NAB_ASSERT(context.command_pool == nullptr || context.device != nullptr, "command pool requires a live device");
		NAB_ASSERT(context.timeline == nullptr || context.device != nullptr, "timeline semaphore requires a live device");

		if (context.device == nullptr) { return; }
		validate_invariants(context);
		gpu::wait_idle(context.device);
		release_context_handles(context);

		NAB_ASSERT(context.device == nullptr, "destroyed context device must be null");
		NAB_ASSERT(context.command_pool == nullptr, "destroyed context command pool must be null");
	}

	DeviceInfo query_device_info(const Context& context) {
		validate_invariants(context);

		if (!context.info_populated) {
			describe_vulkan_device(context.cached_info, context.device_name.c_str());
			context.cached_info.extra["framework"] = "nographicsapi";
			context.cached_info.extra["nga_version"] = NAB_NGA_VERSION;
			context.cached_info.extra["nga_patches"] = NAB_NGA_PATCHES; // local patches, see cmake/nographicsapi.cmake
			context.cached_info.extra["mesh_shaders"] = context.mesh_shaders ? "yes" : "no";
			context.info_populated = true;
		}

		NAB_ASSERT(context.info_populated, "device info must be populated before return");
		return context.cached_info;
	}

	uint64_t submit_commands(Context& context, gpu::CommandBuffer* commands) {
		validate_invariants(context);
		NAB_ASSERT(commands != nullptr, "command buffer to submit must be non-null");

		gpu::CommandBuffer* const list[] = { commands };
		++context.submitted_value;
		gpu::submit(context.device, { .commands = list, .completion = { context.timeline, context.submitted_value } });

		NAB_ASSERT(context.submitted_value > 0, "submitted timeline value must be positive");
		return context.submitted_value;
	}

	void wait_timeline(Context& context, uint64_t value) {
		validate_invariants(context);
		NAB_ASSERT(value <= context.submitted_value, "wait timeline value cannot exceed submitted value");

		if (value > 0) { gpu::wait_timeline({ context.timeline, value }); }
	}

	void finish_context(Context& context) {
		validate_invariants(context);

		wait_timeline(context, context.submitted_value);
	}

	void bind_descriptor_heaps(const Context& context, gpu::CommandBuffer* commands) {
		validate_invariants(context);
		NAB_ASSERT(commands != nullptr, "command buffer for heap binding must be non-null");

		gpu::set_texture_descriptor_heap(commands, context.texture_heap);
		gpu::set_sampler_descriptor_heap(commands, context.sampler_heap);
	}

	void run_commands(Context& context, const std::function<void(gpu::CommandBuffer*)>& record) {
		validate_invariants(context);
		NAB_ASSERT(static_cast<bool>(record), "one-shot command callback must be callable");

		finish_context(context);
		gpu::reset_command_pool(context.command_pool);
		gpu::CommandBuffer* const commands = check(gpu::begin_commands(context.command_pool), "begin_commands");
		bind_descriptor_heaps(context, commands);
		barrier_all(commands);
		record(commands);
		barrier_all(commands);
		gpu::end_commands(commands);
		wait_timeline(context, submit_commands(context, commands));
		check_errors("one-shot commands");
	}

	void upload_buffer(Context& context, gpu::GpuRange destination, const void* data, uint64_t bytes) {
		validate_invariants(context);
		NAB_ASSERT(destination.gpu != nullptr, "upload destination GPU address must be non-null");
		NAB_ASSERT(data != nullptr, "upload source data pointer must be non-null");
		NAB_ASSERT(bytes > 0, "upload byte count must be positive");

		finish_context(context);
		const uint64_t queue_capacity = std::clamp<uint64_t>(align_up(bytes, 16), 1ull << 20, 32ull << 20);
		{
			gpu::UploadQueue uploads(context.device, queue_capacity);
			if (!uploads.valid()) { fail("UploadQueue"); }
			NAB_DEFER(uploads.destroy());
			uploads.upload_buffer({ destination.gpu, bytes }, { data, bytes });
			uploads.wait();
		}
		check_errors("upload");
	}

	void upload_texture(Context& context, gpu::Texture* texture, const gpu::TextureDesc& descriptor, std::span<const std::vector<uint8_t>> levels) {
		validate_invariants(context);
		NAB_ASSERT(texture != nullptr, "upload target texture must be non-null");
		NAB_ASSERT(!levels.empty(), "texture upload requires at least one mip level");

		run_commands(context, [&](gpu::CommandBuffer* commands) { gpu::initialize_texture(commands, texture); });
		uint64_t largest_bytes = 0;
		for (const std::vector<uint8_t>& level : levels) { largest_bytes = std::max<uint64_t>(largest_bytes, level.size()); }
		const uint64_t queue_capacity = std::clamp<uint64_t>(align_up(largest_bytes, 16), 1ull << 20, 32ull << 20);
		{
			gpu::UploadQueue uploads(context.device, queue_capacity);
			if (!uploads.valid()) { fail("UploadQueue"); }
			NAB_DEFER(uploads.destroy());
			for (uint32_t mip_level = 0; mip_level < levels.size(); ++mip_level) { gpu::upload_texture(uploads, texture, descriptor, { levels[mip_level].data(), levels[mip_level].size() }, { .mip_level = mip_level }); }
			uploads.wait();
		}
		check_errors("texture upload");
	}

	std::vector<uint8_t> read_buffer(Context& context, gpu::GpuRange source) {
		validate_invariants(context);
		NAB_ASSERT(source.gpu != nullptr, "readback source GPU address must be non-null");
		NAB_ASSERT(source.size > 0, "readback source size must be positive");

		const gpu::GpuHeap host_heap = gpu::create_gpu_heap(context.device, align_up(source.size, 256), gpu::MemoryType::readback);
		if (host_heap.owner == nullptr) { fail("create_gpu_heap (readback)"); }
		NAB_DEFER(gpu::destroy_gpu_heap(host_heap));

		run_commands(context, [&](gpu::CommandBuffer* commands) {
			gpu::copy_memory(commands, source, { host_heap.range.gpu, source.size });
			gpu::barrier(commands, gpu::Stage::transfer, gpu::Access::transfer_write, gpu::Stage::host, gpu::Access::host_read);
		});
		std::vector<uint8_t> bytes(host_heap.range.cpu, host_heap.range.cpu + source.size);

		NAB_ASSERT(bytes.size() == source.size, "readback byte count must match source range");
		return bytes;
	}

	nab::Image read_texture(Context& context, gpu::Texture* texture, uint32_t width, uint32_t height) {
		validate_invariants(context);
		NAB_ASSERT(texture != nullptr, "readback source texture must be non-null");
		NAB_ASSERT(width > 0, "readback width must be positive");
		NAB_ASSERT(height > 0, "readback height must be positive");

		const uint64_t byte_size = static_cast<uint64_t>(width) * height * 4;
		const gpu::GpuHeap host_heap = gpu::create_gpu_heap(context.device, align_up(byte_size, 256), gpu::MemoryType::readback);
		if (host_heap.owner == nullptr) { fail("create_gpu_heap (readback)"); }
		NAB_DEFER(gpu::destroy_gpu_heap(host_heap));

		run_commands(context, [&](gpu::CommandBuffer* commands) {
			gpu::copy_texture_to_memory(commands, texture, { host_heap.range.gpu, byte_size });
			gpu::barrier(commands, gpu::Stage::transfer, gpu::Access::transfer_write, gpu::Stage::host, gpu::Access::host_read);
		});
		nab::Image image { };
		image.width = width;
		image.height = height;
		image.rgba.assign(host_heap.range.cpu, host_heap.range.cpu + byte_size);

		NAB_ASSERT(image.rgba.size() == byte_size, "readback RGBA8 size must match dimensions");
		return image;
	}

	gpu::PSO* create_compute_pso(const Context& context, std::span<const unsigned char> spirv, const char* entry) {
		validate_invariants(context);
		NAB_ASSERT(!spirv.empty(), "compute SPIR-V bytecode must be non-empty");
		NAB_ASSERT(entry != nullptr, "compute entry point must be non-null");

		gpu::PSO* const pso = check(gpu::create_compute_pso(context.device, shader_stage(spirv, entry)), "create_compute_pso");

		NAB_ASSERT(pso != nullptr, "created compute PSO must be non-null");
		return pso;
	}

	void validate_invariants(const Context& context) {
		NAB_ASSERT(context.device != nullptr, "NoGraphicsAPI device must be created");
		NAB_ASSERT(context.texture_heap != nullptr, "texture descriptor heap must be created");
		NAB_ASSERT(context.sampler_heap != nullptr, "sampler descriptor heap must be created");
		NAB_ASSERT(context.timeline != nullptr, "timeline semaphore must be created");
		NAB_ASSERT(context.command_pool != nullptr, "utility command pool must be created");
		NAB_ASSERT(!context.device_name.empty(), "device name must be populated");
		NAB_ASSERT(std::isfinite(context.timestamp_period_ns), "timestamp period must be finite");
		NAB_ASSERT(context.timestamp_period_ns >= 0.0, "timestamp period must be non-negative");
		nga::validate_invariants(context.texture_slots);
		nga::validate_invariants(context.sampler_slots);
	}

	Uploader create_uploader(Context& context, uint64_t capacity_bytes) {
		validate_invariants(context);

		finish_context(context);
		const uint64_t resolved_capacity = std::max<uint64_t>(align_up(capacity_bytes, 16), 1ull << 20);
		auto impl = std::make_unique<UploaderImpl>(context.device, resolved_capacity);
		if (!impl->queue.valid()) { fail("UploadQueue"); }
		Uploader uploader { };
		uploader.context = &context;
		uploader.impl = impl.release();

		validate_invariants(uploader);
		return uploader;
	}

	void destroy_uploader(Uploader& uploader) {
		NAB_ASSERT(uploader.impl == nullptr || uploader.context != nullptr, "active uploader requires an owning context");

		if (uploader.impl != nullptr) {
			uploader.impl->queue.destroy();
			delete uploader.impl;
			uploader.impl = nullptr;
		}
		uploader.context = nullptr;

		NAB_ASSERT(uploader.impl == nullptr, "destroyed uploader implementation must be null");
	}

	void enqueue_buffer_upload(Uploader& uploader, gpu::GpuRange destination, const void* data, uint64_t bytes) {
		validate_invariants(uploader);
		NAB_ASSERT(destination.gpu != nullptr, "buffer upload destination must be non-null");
		NAB_ASSERT(data != nullptr, "buffer upload source must be non-null");
		NAB_ASSERT(bytes > 0, "buffer upload byte count must be positive");

		uploader.impl->queue.upload_buffer({ destination.gpu, bytes }, { data, bytes });
	}

	void enqueue_texture_upload(Uploader& uploader, gpu::Texture* texture, const gpu::TextureDesc& descriptor, std::span<const std::vector<uint8_t>> levels) {
		validate_invariants(uploader);
		NAB_ASSERT(texture != nullptr, "texture upload destination must be non-null");
		NAB_ASSERT(!levels.empty(), "texture upload requires at least one mip level");

		for (uint32_t mip_level = 0; mip_level < levels.size(); ++mip_level) { gpu::upload_texture(uploader.impl->queue, texture, descriptor, { levels[mip_level].data(), levels[mip_level].size() }, { .mip_level = mip_level }); }
	}

	void finish_uploader(Uploader& uploader) {
		validate_invariants(uploader);

		uploader.impl->queue.wait();
		check_errors("upload batch");
	}

	void validate_invariants(const Uploader& uploader) {
		NAB_ASSERT(uploader.context != nullptr, "uploader context pointer must be non-null");
		NAB_ASSERT(uploader.impl != nullptr, "uploader queue implementation must be non-null");
		NAB_ASSERT(uploader.impl->queue.valid(), "uploader queue must be initialized");
		nga::validate_invariants(*uploader.context);
	}

	Frames create_frames(Context& context, TimestampMode timestamp_mode, HeapBindMode heap_bind_mode) {
		validate_invariants(context);

		Frames frames { };
		frames.context = &context;
		const bool can_timestamp = context.timestamp_period_ns > 0.0 && context.timestamp_mask != 0;
		frames.timestamps_enabled = timestamp_mode == TimestampMode::ENABLED && can_timestamp;
		frames.bind_heaps_enabled = heap_bind_mode == HeapBindMode::BIND_ON_BEGIN;

		bool committed = false;
		NAB_DEFER(if (!committed) {
			for (FrameSlot& slot : frames.slots) {
				if (slot.command_pool != nullptr) {
					gpu::destroy_command_pool(slot.command_pool);
					slot.command_pool = nullptr;
				}
			}
		});
		for (FrameSlot& slot : frames.slots) { slot.command_pool = check(gpu::create_command_pool(context.device), "create_command_pool"); }
		committed = true;

		validate_invariants(frames);
		return frames;
	}

	void destroy_frames(Frames& frames) {
		NAB_ASSERT(frames.commands == nullptr, "destroying frames while recording is in progress");

		if (frames.context == nullptr) { return; }
		finish_context(*frames.context);
		for (FrameSlot& slot : frames.slots) {
			if (slot.command_pool != nullptr) {
				gpu::destroy_command_pool(slot.command_pool);
				slot.command_pool = nullptr;
			}
			slot.pending = false;
		}
		frames.context = nullptr;

		NAB_ASSERT(frames.context == nullptr, "destroyed frames context must be null");
	}

	std::optional<GpuSample> acquire_frame(Frames& frames, uint64_t index) {
		validate_invariants(frames);
		NAB_ASSERT(frames.commands == nullptr, "previous frame must be submitted before acquire");

		frames.current_slot = static_cast<uint32_t>(index % kFramesInFlight);
		FrameSlot& slot = frames.slots[frames.current_slot];
		std::optional<GpuSample> sample;
		if (slot.pending) { sample = collect_frame_slot(frames, slot); }
		slot.frame_index = index;

		NAB_ASSERT(!slot.pending, "acquired frame slot must no longer be pending");
		return sample;
	}

	gpu::CommandBuffer* begin_frame(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.commands == nullptr, "begin_frame called while already recording");

		FrameSlot& slot = frames.slots[frames.current_slot];
		gpu::reset_command_pool(slot.command_pool);
		frames.commands = check(gpu::begin_commands(slot.command_pool), "begin_commands");
		if (frames.bind_heaps_enabled) { bind_descriptor_heaps(*frames.context, frames.commands); }
		if (frames.timestamps_enabled) { gpu::write_timestamp(frames.commands, &slot.timestamps[0]); }

		NAB_ASSERT(frames.commands != nullptr, "active frame command buffer must be non-null");
		return frames.commands;
	}

	void submit_frame(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.commands != nullptr, "submit_frame requires an active command buffer");

		FrameSlot& slot = frames.slots[frames.current_slot];
		if (frames.timestamps_enabled) { gpu::write_timestamp(frames.commands, &slot.timestamps[1]); }
		gpu::end_commands(frames.commands);
		slot.timeline_value = submit_commands(*frames.context, frames.commands);
		slot.pending = true;
		frames.commands = nullptr;

		NAB_ASSERT(frames.commands == nullptr, "active command buffer must reset after submit");
		NAB_ASSERT(slot.pending, "submitted frame slot must be marked pending");
	}

	std::vector<GpuSample> drain_frames(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.commands == nullptr, "cannot drain frames while recording");

		std::vector<GpuSample> samples;
		std::array<FrameSlot*, kFramesInFlight> ordered_slots { };
		for (uint32_t i = 0; i < kFramesInFlight; ++i) { ordered_slots[i] = &frames.slots[i]; }
		std::sort(ordered_slots.begin(), ordered_slots.end(), [](const FrameSlot* first, const FrameSlot* second) { return first->frame_index < second->frame_index; });
		for (FrameSlot* slot : ordered_slots) {
			if (slot->pending) {
				if (const std::optional<GpuSample> sample = collect_frame_slot(frames, *slot)) { samples.push_back(*sample); }
			}
		}
		check_errors("frames");

		for (const FrameSlot& slot : frames.slots) { NAB_ASSERT(!slot.pending, "drained frame slots must not remain pending"); }
		return samples;
	}

	void validate_invariants(const Frames& frames) {
		NAB_ASSERT(frames.context != nullptr, "frames context pointer must be non-null");
		NAB_ASSERT(frames.current_slot < kFramesInFlight, "current frame slot index out of range");
		for (const FrameSlot& slot : frames.slots) { NAB_ASSERT(slot.command_pool != nullptr, "each frame slot requires a command pool"); }
		NAB_ASSERT(!frames.timestamps_enabled || frames.context->timestamp_period_ns > 0.0, "enabled timestamps require positive timestamp period");
		NAB_ASSERT(!frames.timestamps_enabled || frames.context->timestamp_mask != 0, "enabled timestamps require non-zero timestamp mask");
	}

	void barrier_compute(gpu::CommandBuffer* commands) {
		NAB_ASSERT(commands != nullptr, "compute barrier requires a command buffer");

		gpu::barrier(commands, gpu::Stage::compute, gpu::Access::shader_write, gpu::Stage::compute, gpu::Access::shader_read | gpu::Access::shader_write);
	}

	void barrier_color_to_sampled(gpu::CommandBuffer* commands) {
		NAB_ASSERT(commands != nullptr, "color-to-sampled barrier requires a command buffer");

		gpu::barrier(commands, gpu::Stage::color_output, gpu::Access::color_write, gpu::Stage::fragment, gpu::Access::shader_read);
	}

	void barrier_all(gpu::CommandBuffer* commands) {
		NAB_ASSERT(commands != nullptr, "full barrier requires a command buffer");

		constexpr gpu::Access kAllAccess = gpu::Access::shader_read | gpu::Access::shader_write | gpu::Access::transfer_read | gpu::Access::transfer_write | gpu::Access::color_read | gpu::Access::color_write | gpu::Access::depth_stencil_read | gpu::Access::depth_stencil_write | gpu::Access::indirect_read | gpu::Access::index_read;
		gpu::barrier(commands, gpu::Stage::all_commands, kAllAccess, gpu::Stage::all_commands, kAllAccess);
	}

	// --- helpers ---

	// NoGraphicsAPI reports failures through a thread-local callback rather than return codes.
	static std::mutex g_errors_mutex;
	static std::vector<std::string> g_errors;

	// wrapper: NoGraphicsAPI error callback signature
	static void on_error(const char* message, bool fatal) noexcept {
		const std::lock_guard lock(g_errors_mutex);
		const char* const prefix = fatal ? "fatal: " : "";
		const char* const body = message != nullptr ? message : "(no message)";
		g_errors.push_back(std::string(prefix) + body);
	}

	static std::string take_errors() {
		const std::lock_guard lock(g_errors_mutex);
		std::string combined;
		for (const std::string& entry : g_errors) {
			if (!combined.empty()) { combined += "; "; }
			combined += entry;
		}
		g_errors.clear();

		NAB_ASSERT(g_errors.empty(), "error buffer must be empty after drain");
		return combined;
	}

	static uint64_t align_up(uint64_t value, uint64_t alignment) {
		NAB_ASSERT(alignment > 0, "alignment divisor must be positive");

		const uint64_t aligned = (value + alignment - 1) / alignment * alignment;

		NAB_ASSERT(aligned >= value, "aligned value must not be smaller than input");
		NAB_ASSERT(aligned % alignment == 0, "aligned value must be a multiple of alignment");
		return aligned;
	}

	static uint64_t compute_timestamp_mask(uint32_t valid_bits) {
		if (valid_bits == 0) { return 0ull; }
		if (valid_bits >= 64) { return ~0ull; }
		const uint64_t mask = (1ull << valid_bits) - 1;

		NAB_ASSERT(mask != 0, "positive timestamp bit width must produce non-zero mask");
		return mask;
	}

	static std::string format_driver_version(uint32_t vendor_id, uint32_t raw_version) {
		constexpr uint32_t kNvidiaVendorId = 0x10deu;
		if (vendor_id == kNvidiaVendorId) { return std::format("{}.{}.{}.{}", (raw_version >> 22) & 0x3ffu, (raw_version >> 14) & 0xffu, (raw_version >> 6) & 0xffu, raw_version & 0x3fu); }
		return std::format("{}.{}.{}", VK_API_VERSION_MAJOR(raw_version), VK_API_VERSION_MINOR(raw_version), VK_API_VERSION_PATCH(raw_version));
	}

	/// Reads Vulkan driver properties for the named physical device through a temporary instance.
	/// Called lazily outside startup timing because NoGraphicsAPI exposes only the device name.
	static void describe_vulkan_device(DeviceInfo& info, const char* device_name) {
		NAB_ASSERT(device_name != nullptr, "device name must be non-null");

		info.api = "vulkan";
		info.device_name = device_name;
		const VkApplicationInfo application_info {
			.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
			.apiVersion = VK_API_VERSION_1_4,
		};
		const VkInstanceCreateInfo create_info {
			.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
			.pApplicationInfo = &application_info,
		};
		VkInstance instance = VK_NULL_HANDLE;
		if (vkCreateInstance(&create_info, nullptr, &instance) != VK_SUCCESS) { return; }
		NAB_DEFER(vkDestroyInstance(instance, nullptr));

		uint32_t device_count = 0;
		if (vkEnumeratePhysicalDevices(instance, &device_count, nullptr) != VK_SUCCESS || device_count == 0) { return; }
		std::vector<VkPhysicalDevice> devices(device_count);
		if (vkEnumeratePhysicalDevices(instance, &device_count, devices.data()) != VK_SUCCESS) { return; }
		for (const VkPhysicalDevice physical_device : devices) {
			VkPhysicalDeviceDriverProperties driver { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
			VkPhysicalDeviceProperties2 properties2 { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &driver };
			vkGetPhysicalDeviceProperties2(physical_device, &properties2);
			if (std::strcmp(properties2.properties.deviceName, device_name) != 0) { continue; }
			const VkPhysicalDeviceProperties& properties = properties2.properties;
			info.api_version = std::format("{}.{}.{}", VK_API_VERSION_MAJOR(properties.apiVersion), VK_API_VERSION_MINOR(properties.apiVersion), VK_API_VERSION_PATCH(properties.apiVersion));
			info.vendor_id = properties.vendorID;
			info.device_id = properties.deviceID;
			info.driver_version = format_driver_version(properties.vendorID, properties.driverVersion);
			info.driver_name = driver.driverName;
			info.driver_info = driver.driverInfo;
			break;
		}
	}

	static gpu::Device* create_nga_device(const BackendOptions& options) {
		gpu::set_error_callback(on_error);
		const char* const previous_layers = std::getenv("VK_INSTANCE_LAYERS");
		const std::string saved_layers = previous_layers != nullptr ? previous_layers : "";
		if (options.validation) { (void)setenv("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation", 1); }
		NAB_DEFER(if (options.validation) {
			if (previous_layers != nullptr) {
				(void)setenv("VK_INSTANCE_LAYERS", saved_layers.c_str(), 1);
			} else {
				(void)unsetenv("VK_INSTANCE_LAYERS");
			}
		});
		const gpu::DeviceInit init = gpu::create_device({ .timestamp_query_count = 2 });
		if (init.error != gpu::Error::none || init.device == nullptr) {
			gpu::set_error_callback(nullptr);
			fail("create_device");
		}

		NAB_ASSERT(init.device != nullptr, "created NoGraphicsAPI device must be non-null");
		return init.device;
	}

	static void release_context_handles(Context& context) {
		if (context.command_pool != nullptr) {
			gpu::destroy_command_pool(context.command_pool);
			context.command_pool = nullptr;
		}
		if (context.timeline != nullptr) {
			gpu::destroy_timeline_semaphore(context.timeline);
			context.timeline = nullptr;
		}
		if (context.sampler_heap != nullptr) {
			gpu::destroy_sampler_descriptor_heap(context.sampler_heap);
			context.sampler_heap = nullptr;
		}
		if (context.texture_heap != nullptr) {
			gpu::destroy_texture_descriptor_heap(context.texture_heap);
			context.texture_heap = nullptr;
		}
		if (context.device != nullptr) {
			gpu::destroy_device(context.device);
			context.device = nullptr;
			gpu::set_error_callback(nullptr);
		}

		NAB_ASSERT(context.device == nullptr, "released context device must be null");
		NAB_ASSERT(context.texture_heap == nullptr, "released texture heap must be null");
	}

	static std::optional<GpuSample> collect_frame_slot(Frames& frames, FrameSlot& slot) {
		validate_invariants(frames);
		NAB_ASSERT(slot.pending, "collecting a frame slot requires pending work");

		wait_timeline(*frames.context, slot.timeline_value);
		gpu::read_timestamps(slot.command_pool);
		std::optional<GpuSample> sample;
		if (frames.timestamps_enabled) {
			const uint64_t mask = frames.context->timestamp_mask;
			const uint64_t ticks = ((slot.timestamps[1] & mask) - (slot.timestamps[0] & mask)) & mask;
			sample = GpuSample { slot.frame_index, static_cast<double>(ticks) * frames.context->timestamp_period_ns };
		}
		slot.pending = false;

		NAB_ASSERT(!slot.pending, "collected frame slot must be cleared");
		return sample;
	}

} // namespace nab::nga
