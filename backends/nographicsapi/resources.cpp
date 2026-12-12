/// NoGraphicsAPI create_destroy and transfer benchmarks.
///
/// create_destroy measures application-side suballocation through NoGraphicsAPIUtility allocators over pre-allocated gpu_only and texture heaps, matching VMA on raw Vulkan without submitting commands.
/// transfer uses a reusable staging heap with copy_memory, a single barrier, and a timeline wait to avoid UploadQueue's extra all_commands barrier, falling back to UploadQueue only above 64 MiB.

#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/transfer.h>

#include <NoGraphicsAPIUtility/heap_allocator.hpp>
#include <NoGraphicsAPIUtility/texture_allocator.hpp>
#include <NoGraphicsAPIUtility/upload_queue.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace nab::nga {

	static constexpr uint64_t kDirectUploadMaxBytes = 64ull << 20;

	struct CreateDestroy final : Test {
		Context& context;
		create_destroy::Config config { };
		gpu::TextureDesc texture_descriptor { };
		gpu::GpuHeap buffer_heap { };
		gpu::TextureHeap texture_heap { };
		std::unique_ptr<gpu::HeapAllocator> buffer_allocator;
		std::unique_ptr<gpu::TextureAllocator> texture_allocator;
		std::vector<gpu::HeapAllocation<gpu::byte>> allocations;
		std::vector<gpu::PlacedTexture> textures;
		uint32_t texture_slot = 0;
		uint32_t texture_slot_count = 0;

		explicit CreateDestroy(Context& owner_context) : context(owner_context) { }
		~CreateDestroy() override;
		FrameResult frame(uint64_t index) override;
		std::vector<GpuSample> drain() override;
		nab::Image readback() override;
	};

	struct Transfer final : Test {
		Context& context;
		transfer::Config config { };
		std::vector<uint32_t> host_words;
		HeapPool gpu_pool { };
		gpu::GpuRange device_range { };
		std::unique_ptr<gpu::UploadQueue> upload_queue;
		gpu::GpuHeap staging_heap { };
		gpu::CommandPool* command_pool = nullptr;

		explicit Transfer(Context& owner_context) : context(owner_context) { }
		~Transfer() override;
		FrameResult frame(uint64_t index) override;
		std::vector<GpuSample> drain() override;
		nab::Image readback() override;
	};

	static void destroy_create_destroy(CreateDestroy& state);
	static void validate_invariants(const CreateDestroy& state);
	static void setup_create_destroy_textures(CreateDestroy& state);
	static void setup_create_destroy_buffers(CreateDestroy& state);
	static void destroy_transfer(Transfer& state);
	static void validate_invariants(const Transfer& state);
	static void record_direct_upload(Transfer& state);
	static void record_direct_readback(Transfer& state);

	std::unique_ptr<Test> create_create_destroy(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<CreateDestroy>(context);
		test->config = create_destroy::parse(params);
		test->allocations.resize(test->config.count);
		test->textures.resize(test->config.count);
		test->texture_descriptor = {
			.extent = { test->config.edge, test->config.edge, 1 },
			.format = gpu::Format::rgba8_unorm,
			.usage = gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_source | gpu::TextureUsage::transfer_destination,
		};
		// Reserve one heap with room for twice a frame's resources, suballocated by utility allocators.
		if (test->config.texture) {
			setup_create_destroy_textures(*test);
		} else {
			setup_create_destroy_buffers(*test);
		}
		check_errors("create_destroy setup");

		validate_invariants(*test);
		return test;
	}

	CreateDestroy::~CreateDestroy() { destroy_create_destroy(*this); }

	FrameResult CreateDestroy::frame(uint64_t /*index*/) {
		validate_invariants(*this);

		FrameResult result;
		const auto start_time = std::chrono::steady_clock::now();
		if (config.texture) {
			for (uint32_t i = 0; i < config.count; ++i) {
				textures[i] = texture_allocator->allocate(texture_descriptor);
				if (textures[i].texture == nullptr) { fail("TextureAllocator::allocate"); }
				gpu::write_texture_descriptor(context.texture_heap, texture_slot + i, textures[i].texture, gpu::TextureDescriptorType::sampled);
			}
			for (gpu::PlacedTexture& placed : textures) {
				texture_allocator->free(placed);
				placed = { };
			}
		} else {
			for (gpu::HeapAllocation<gpu::byte>& allocation : allocations) {
				allocation = buffer_allocator->allocate(config.bytes);
				if (allocation.range.size == 0) { fail("HeapAllocator::allocate"); }
			}
			for (const gpu::HeapAllocation<gpu::byte>& allocation : allocations) { buffer_allocator->free(allocation); }
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured create_destroy CPU time must be non-negative");
		return result;
	}

	std::vector<GpuSample> CreateDestroy::drain() {
		validate_invariants(*this);

		return { };
	}

	nab::Image CreateDestroy::readback() {
		validate_invariants(*this);

		const std::vector<uint32_t> pattern_words = create_destroy::pattern(config);
		std::vector<uint8_t> bytes(pattern_words.size() * sizeof(uint32_t));
		std::memcpy(bytes.data(), pattern_words.data(), bytes.size());
		if (config.texture) {
			TexturePool pool = create_texture_pool(context.device, 1);
			NAB_DEFER(destroy_texture_pool(pool));
			gpu::Texture* const texture = create_pooled_texture(pool, texture_descriptor);
			upload_texture(context, texture, texture_descriptor, { &bytes, 1 });
			const nab::Image image = read_texture(context, texture, config.edge, config.edge);
			return words_image(image.rgba.data(), image.rgba.size());
		}
		const gpu::HeapAllocation<gpu::byte> allocation = buffer_allocator->allocate(config.bytes);
		if (allocation.range.size == 0) { fail("HeapAllocator::allocate"); }
		NAB_DEFER(buffer_allocator->free(allocation));
		upload_buffer(context, { allocation.range.gpu, config.bytes }, bytes.data(), config.bytes);
		const std::vector<uint8_t> readback_bytes = read_buffer(context, { allocation.range.gpu, config.bytes });

		NAB_ASSERT(readback_bytes.size() == config.bytes, "create_destroy buffer readback size mismatch");
		return words_image(readback_bytes.data(), readback_bytes.size());
	}

	std::unique_ptr<Test> create_transfer(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<Transfer>(context);
		test->config = transfer::parse(params);
		test->host_words = transfer::pattern(test->config);
		test->gpu_pool = create_heap_pool(context.device, gpu::MemoryType::gpu_only, 1);

		const gpu::GpuCpuRange<gpu::byte> allocated = allocate_heap(test->gpu_pool, test->config.bytes);
		test->device_range = { allocated.gpu, test->config.bytes };
		if (test->config.upload && test->config.bytes > kDirectUploadMaxBytes) {
			test->upload_queue = std::make_unique<gpu::UploadQueue>(context.device, kDirectUploadMaxBytes);
			if (!test->upload_queue->valid()) { fail("UploadQueue"); }
		} else if (test->config.upload) {
			test->staging_heap = gpu::create_gpu_heap(context.device, test->config.bytes, gpu::MemoryType::cpu_visible);
			if (test->staging_heap.owner == nullptr) { fail("create_gpu_heap (staging)"); }
			test->command_pool = check(gpu::create_command_pool(context.device), "create_command_pool");
		} else {
			upload_buffer(context, test->device_range, test->host_words.data(), test->config.bytes);
			test->staging_heap = gpu::create_gpu_heap(context.device, test->config.bytes, gpu::MemoryType::readback);
			if (test->staging_heap.owner == nullptr) { fail("create_gpu_heap (readback)"); }
			test->command_pool = check(gpu::create_command_pool(context.device), "create_command_pool");
			std::fill(test->host_words.begin(), test->host_words.end(), 0u);
		}
		check_errors("transfer setup");

		validate_invariants(*test);
		return test;
	}

	Transfer::~Transfer() { destroy_transfer(*this); }

	FrameResult Transfer::frame(uint64_t /*index*/) {
		validate_invariants(*this);

		FrameResult result;
		const auto start_time = std::chrono::steady_clock::now();
		if (upload_queue != nullptr) {
			upload_queue->upload_buffer(device_range, { host_words.data(), config.bytes });
			upload_queue->wait();
		} else if (config.upload) {
			record_direct_upload(*this);
		} else {
			record_direct_readback(*this);
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured transfer CPU time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Transfer::drain() {
		validate_invariants(*this);

		return { };
	}

	nab::Image Transfer::readback() {
		validate_invariants(*this);

		if (!config.upload) { return words_image(host_words.data(), config.bytes); }
		const std::vector<uint8_t> readback_bytes = read_buffer(context, device_range);
		return words_image(readback_bytes.data(), readback_bytes.size());
	}

	// --- helpers ---

	static void destroy_create_destroy(CreateDestroy& state) {
		if (state.texture_allocator != nullptr) {
			for (gpu::PlacedTexture& placed : state.textures) {
				if (placed.texture != nullptr) {
					state.texture_allocator->free(placed);
					placed = { };
				}
			}
		}
		state.texture_allocator.reset();
		state.buffer_allocator.reset();
		if (state.texture_heap.owner != nullptr) {
			gpu::destroy_texture_heap(state.texture_heap);
			state.texture_heap = { };
		}
		if (state.buffer_heap.owner != nullptr) {
			gpu::destroy_gpu_heap(state.buffer_heap);
			state.buffer_heap = { };
		}
		if (state.texture_slot_count > 0) {
			release_slots(state.context.texture_slots, state.texture_slot, state.texture_slot_count);
			state.texture_slot_count = 0;
		}

		NAB_ASSERT(state.texture_heap.owner == nullptr, "destroyed texture heap must have null owner");
		NAB_ASSERT(state.buffer_heap.owner == nullptr, "destroyed buffer heap must have null owner");
	}

	static void validate_invariants(const CreateDestroy& state) {
		nga::validate_invariants(state.context);
		NAB_ASSERT(state.config.count > 0, "create_destroy resource count must be positive");
		NAB_ASSERT(state.allocations.size() == state.config.count, "allocation vector size must match count");
		NAB_ASSERT(state.textures.size() == state.config.count, "placed texture vector size must match count");
		if (state.config.texture) {
			NAB_ASSERT(state.texture_allocator != nullptr, "texture mode requires a TextureAllocator");
			NAB_ASSERT(state.texture_heap.owner != nullptr, "texture mode requires a live TextureHeap");
			NAB_ASSERT(state.texture_slot_count == state.config.count, "texture mode requires descriptor slots");
		} else {
			NAB_ASSERT(state.buffer_allocator != nullptr, "buffer mode requires a HeapAllocator");
			NAB_ASSERT(state.buffer_heap.owner != nullptr, "buffer mode requires a live GpuHeap");
		}
	}

	static void setup_create_destroy_textures(CreateDestroy& state) {
		NAB_ASSERT(state.config.texture, "texture setup requires texture mode");
		NAB_ASSERT(state.config.edge > 0, "texture edge must be positive");

		state.texture_slot = allocate_slots(state.context.texture_slots, state.config.count);
		state.texture_slot_count = state.config.count;
		const uint64_t heap_alignment = gpu::get_device_caps(state.context.device).texture_heap_alignment;
		const gpu::SizeAlign size_align = gpu::get_texture_size_align(state.context.device, state.texture_descriptor);
		if (size_align.size == 0) { fail("get_texture_size_align"); }
		const uint64_t aligned_size = (size_align.size + heap_alignment - 1) / heap_alignment * heap_alignment;
		state.texture_heap = gpu::create_texture_heap(state.context.device, 2 * state.config.count * aligned_size);
		if (state.texture_heap.owner == nullptr) { fail("create_texture_heap"); }
		state.texture_allocator = std::make_unique<gpu::TextureAllocator>(state.context.device, state.texture_heap, state.config.count);

		NAB_ASSERT(state.texture_allocator != nullptr, "created texture allocator must be non-null");
	}

	static void setup_create_destroy_buffers(CreateDestroy& state) {
		NAB_ASSERT(!state.config.texture, "buffer setup requires buffer mode");
		NAB_ASSERT(state.config.bytes > 0, "buffer byte size must be positive");

		state.buffer_heap = gpu::create_gpu_heap(state.context.device, 2 * state.config.count * state.config.bytes, gpu::MemoryType::gpu_only);
		if (state.buffer_heap.owner == nullptr) { fail("create_gpu_heap"); }
		state.buffer_allocator = std::make_unique<gpu::HeapAllocator>(state.buffer_heap.range, state.config.count);

		NAB_ASSERT(state.buffer_allocator != nullptr, "created heap allocator must be non-null");
	}

	static void destroy_transfer(Transfer& state) {
		finish_context(state.context);
		if (state.upload_queue != nullptr) {
			state.upload_queue->destroy();
			state.upload_queue.reset();
		}
		if (state.command_pool != nullptr) {
			gpu::destroy_command_pool(state.command_pool);
			state.command_pool = nullptr;
		}
		if (state.staging_heap.owner != nullptr) {
			gpu::destroy_gpu_heap(state.staging_heap);
			state.staging_heap = { };
		}
		destroy_heap_pool(state.gpu_pool);

		NAB_ASSERT(state.command_pool == nullptr, "destroyed transfer command pool must be null");
		NAB_ASSERT(state.staging_heap.owner == nullptr, "destroyed staging heap must have null owner");
	}

	static void validate_invariants(const Transfer& state) {
		nga::validate_invariants(state.context);
		nga::validate_invariants(state.gpu_pool);
		NAB_ASSERT(state.config.bytes > 0, "transfer byte size must be positive");
		NAB_ASSERT(state.host_words.size() * sizeof(uint32_t) == state.config.bytes, "host buffer size must match config bytes");
		NAB_ASSERT(state.device_range.gpu != nullptr, "device transfer range must be non-null");
		if (state.upload_queue != nullptr) {
			NAB_ASSERT(state.upload_queue->valid(), "fallback UploadQueue must be initialized");
		} else {
			NAB_ASSERT(state.staging_heap.owner != nullptr, "direct transfer requires a live staging heap");
			NAB_ASSERT(state.command_pool != nullptr, "direct transfer requires a command pool");
		}
	}

	static void record_direct_upload(Transfer& state) {
		NAB_ASSERT(state.staging_heap.range.cpu != nullptr, "upload staging heap must be CPU-mapped");
		NAB_ASSERT(state.command_pool != nullptr, "upload requires a command pool");

		std::memcpy(state.staging_heap.range.cpu, state.host_words.data(), state.config.bytes);
		gpu::reset_command_pool(state.command_pool);
		gpu::CommandBuffer* const commands = check(gpu::begin_commands(state.command_pool), "begin_commands");
		gpu::copy_memory(commands, { state.staging_heap.range.gpu, state.config.bytes }, state.device_range);
		gpu::barrier(commands, gpu::Stage::transfer, gpu::Access::transfer_write, gpu::Stage::all_commands, gpu::Access::transfer_read | gpu::Access::shader_read);
		gpu::end_commands(commands);
		wait_timeline(state.context, submit_commands(state.context, commands));
	}

	static void record_direct_readback(Transfer& state) {
		NAB_ASSERT(state.staging_heap.range.cpu != nullptr, "readback staging heap must be CPU-mapped");
		NAB_ASSERT(state.command_pool != nullptr, "readback requires a command pool");

		gpu::reset_command_pool(state.command_pool);
		gpu::CommandBuffer* const commands = check(gpu::begin_commands(state.command_pool), "begin_commands");
		gpu::copy_memory(commands, state.device_range, { state.staging_heap.range.gpu, state.config.bytes });
		gpu::barrier(commands, gpu::Stage::transfer, gpu::Access::transfer_write, gpu::Stage::host, gpu::Access::host_read);
		gpu::end_commands(commands);
		wait_timeline(state.context, submit_commands(state.context, commands));
		std::memcpy(state.host_words.data(), state.staging_heap.range.cpu, state.config.bytes);
	}

} // namespace nab::nga
