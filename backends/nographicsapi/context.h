#pragma once
/// sebbbi/NoGraphicsAPI backend: device setup and shared test helpers.
///
/// Everything goes through NoGraphicsAPI's public API and its utility library, matching its cube and deferred_renderer examples:
/// - Memory lives in GPU heaps suballocated by the application: buffers are GpuRanges in large gpu_only heaps filled via UploadQueue, while CPU-written roots live in cpu_visible heaps written in place.
/// - Textures are placed in application-owned TextureHeaps and addressed by slot in one texture descriptor heap, and samplers by slot in one sampler descriptor heap.
/// - Every draw and dispatch takes a GPU pointer to its root struct (`GPU_ROOT` in shaders).
/// - Barriers name stages and access masks, never resources or layouts.
///
/// NoGraphicsAPI has no device selection and picks the first suitable discrete GPU (or first suitable device), which Context verifies against `--device`.
/// Because its built-in validation layer is tied to debug builds, `--validation` enables the Khronos layer via `VK_INSTANCE_LAYERS` during device creation.
/// Nothing in this header runs inside a timed frame except `Frames` recording and barrier calls.

#include <nab/harness.h>

#include <NoGraphicsAPI/NoGraphicsAPI.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace nab::nga {

	inline constexpr uint32_t kTextureSlotCapacity = 16384;
	inline constexpr uint32_t kSamplerSlotCapacity = 64;
	inline constexpr uint32_t kFramesInFlight = 2;

	enum class TimestampMode {
		DISABLED,
		ENABLED,
	};

	enum class HeapBindMode {
		NONE,
		BIND_ON_BEGIN,
	};

	// Throws when a creation call returns null or empty, appending the last NoGraphicsAPI error message.
	[[noreturn]] void fail(const char* operation);

	template <typename T> [[nodiscard]] T* check(T* object, const char* operation) {
		NAB_ASSERT(operation != nullptr, "operation label must be non-null");

		if (object == nullptr) { fail(operation); }
		return object;
	}

	// Throws if NoGraphicsAPI reported any errors through its error callback since the last check.
	void check_errors(const char* location);

	/// Suballocates GPU heaps of one memory type in chunks, aligned against each heap's GPU address.
	/// Allocations are freed all at once with the pool.
	/// Because cpu_visible memory is device-local and host-visible (often a 256 MiB heap without resizable BAR), its default chunk stays small.
	/// Passing chunk_size_bytes 0 picks the memory type's default chunk size, while 1 sizes each heap to its allocation.
	struct HeapPool {
		std::vector<gpu::GpuHeap> heaps;
		gpu::Device* device = nullptr;
		uint64_t chunk_size_bytes = 0;
		uint64_t used_bytes = 0;
		gpu::MemoryType memory_type = gpu::MemoryType::gpu_only;
	};

	[[nodiscard]] HeapPool create_heap_pool(gpu::Device* device, gpu::MemoryType memory_type, uint64_t chunk_size_bytes = 0);
	void destroy_heap_pool(HeapPool& pool);
	[[nodiscard]] gpu::GpuCpuRange<gpu::byte> allocate_heap(HeapPool& pool, uint64_t bytes, uint64_t alignment_bytes = 256);
	void validate_invariants(const HeapPool& pool);

	// Places textures into chunk_size_bytes TextureHeaps, allocating a new heap when the current one fills.
	struct TexturePool {
		std::vector<gpu::TextureHeap> heaps;
		std::vector<gpu::Texture*> textures;
		gpu::Device* device = nullptr;
		uint64_t chunk_size_bytes = 0;
		uint64_t used_bytes = 0;
	};

	[[nodiscard]] TexturePool create_texture_pool(gpu::Device* device, uint64_t chunk_size_bytes = 256ull << 20);
	void destroy_texture_pool(TexturePool& pool);
	[[nodiscard]] gpu::Texture* create_pooled_texture(TexturePool& pool, const gpu::TextureDesc& descriptor);
	void validate_invariants(const TexturePool& pool);

	// Tracks contiguous free ranges in a descriptor heap; callers release what they allocate.
	struct SlotAllocator { std::vector<bool> free_slots; };

	[[nodiscard]] SlotAllocator create_slot_allocator(uint32_t capacity);
	[[nodiscard]] uint32_t allocate_slots(SlotAllocator& allocator, uint32_t count = 1);
	void release_slots(SlotAllocator& allocator, uint32_t first, uint32_t count = 1);
	void validate_invariants(const SlotAllocator& allocator);

	/// Shared NoGraphicsAPI device state, global descriptor heaps, and queue timeline.
	/// DeviceInfo is populated lazily so Vulkan physical-device queries do not inflate startup.backend_ns.
	struct Context {
		gpu::Device* device = nullptr;
		gpu::TextureDescriptorHeap* texture_heap = nullptr;
		gpu::SamplerDescriptorHeap* sampler_heap = nullptr;
		gpu::TimelineSemaphore* timeline = nullptr;
		gpu::CommandPool* command_pool = nullptr;
		double timestamp_period_ns = 0.0;
		uint64_t timestamp_mask = 0;
		uint64_t submitted_value = 0;
		SlotAllocator texture_slots;
		SlotAllocator sampler_slots;
		std::string device_name;
		mutable DeviceInfo cached_info;
		bool mesh_shaders = false;
		mutable bool info_populated = false;
	};

	[[nodiscard]] Context create_context(const BackendOptions& options);
	void destroy_context(Context& context);
	[[nodiscard]] DeviceInfo query_device_info(const Context& context);
	[[nodiscard]] uint64_t submit_commands(Context& context, gpu::CommandBuffer* commands);
	void wait_timeline(Context& context, uint64_t value);
	void finish_context(Context& context);
	void bind_descriptor_heaps(const Context& context, gpu::CommandBuffer* commands);
	// Records with `record` into a one-shot command buffer, submits it, and waits for completion.
	void run_commands(Context& context, const std::function<void(gpu::CommandBuffer*)>& record);
	// Copies `bytes` into device-local memory through an UploadQueue and waits for completion.
	void upload_buffer(Context& context, gpu::GpuRange destination, const void* data, uint64_t bytes);
	// Initializes a transfer_destination texture and uploads every tightly packed mip level.
	void upload_texture(Context& context, gpu::Texture* texture, const gpu::TextureDesc& descriptor, std::span<const std::vector<uint8_t>> levels);
	// Copies `source` bytes from GPU memory to the CPU and waits for completion.
	[[nodiscard]] std::vector<uint8_t> read_buffer(Context& context, gpu::GpuRange source);
	// Reads RGBA8 mip 0 from a transfer_source texture and waits for completion.
	[[nodiscard]] nab::Image read_texture(Context& context, gpu::Texture* texture, uint32_t width, uint32_t height);
	[[nodiscard]] gpu::PSO* create_compute_pso(const Context& context, std::span<const unsigned char> spirv, const char* entry);
	void validate_invariants(const Context& context);

	struct UploaderImpl;

	// Batches setup uploads onto one UploadQueue instead of creating and waiting on a queue per resource.
	struct Uploader {
		Context* context = nullptr;
		UploaderImpl* impl = nullptr;
	};

	[[nodiscard]] Uploader create_uploader(Context& context, uint64_t capacity_bytes = 32ull << 20);
	void destroy_uploader(Uploader& uploader);
	void enqueue_buffer_upload(Uploader& uploader, gpu::GpuRange destination, const void* data, uint64_t bytes);
	// Texture must already have been initialized via gpu::initialize_texture before enqueueing.
	void enqueue_texture_upload(Uploader& uploader, gpu::Texture* texture, const gpu::TextureDesc& descriptor, std::span<const std::vector<uint8_t>> levels);
	void finish_uploader(Uploader& uploader);
	void validate_invariants(const Uploader& uploader);

	// Builds a ShaderStage view over embedded SPIR-V generated by nab_slang_spirv_nga.
	[[nodiscard]] inline gpu::ShaderStage shader_stage(std::span<const unsigned char> spirv, const char* entry) {
		NAB_ASSERT(!spirv.empty(), "SPIR-V span must be non-empty");
		NAB_ASSERT(entry != nullptr, "shader entry point must be non-null");

		return { .code = { spirv.data(), spirv.size() }, .entry_point = entry };
	}

#define NAB_SPIRV(symbol) std::span<const unsigned char>(symbol, sizeof(symbol))

	struct FrameSlot {
		gpu::CommandPool* command_pool = nullptr;
		uint64_t timeline_value = 0;
		uint64_t frame_index = 0;
		std::array<uint64_t, 2> timestamps { };
		bool pending = false;
	};

	/// Two frames in flight, each owning a command pool and a timestamp pair.
	/// Timestamps use write_timestamp at all_commands, matching the other backends' frame timing pairs.
	struct Frames {
		Context* context = nullptr;
		gpu::CommandBuffer* commands = nullptr;
		std::array<FrameSlot, kFramesInFlight> slots { };
		uint32_t current_slot = 0;
		bool timestamps_enabled = false;
		bool bind_heaps_enabled = false;
	};

	[[nodiscard]] Frames create_frames(Context& context, TimestampMode timestamp_mode = TimestampMode::ENABLED, HeapBindMode heap_bind_mode = HeapBindMode::NONE);
	void destroy_frames(Frames& frames);
	// Waits outside the timed region for the slot used by frame `index` and returns its GPU sample if pending.
	[[nodiscard]] std::optional<GpuSample> acquire_frame(Frames& frames, uint64_t index);
	// Resets the current slot's command pool, begins recording, binds heaps if enabled, and writes the start timestamp.
	[[nodiscard]] gpu::CommandBuffer* begin_frame(Frames& frames);
	void submit_frame(Frames& frames);
	[[nodiscard]] std::vector<GpuSample> drain_frames(Frames& frames);
	void validate_invariants(const Frames& frames);

	// Barrier shorthands shared by the NoGraphicsAPI tests.
	void barrier_compute(gpu::CommandBuffer* commands); // compute writes -> compute reads/writes
	void barrier_color_to_sampled(gpu::CommandBuffer* commands); // render target writes -> fragment reads
	void barrier_all(gpu::CommandBuffer* commands); // everything before -> everything after

} // namespace nab::nga
