#pragma once
/// Shared helpers for the no-api tests, covering setup, readback, batched staging uploads, and per-frame command submission.
/// Built into both no-api/Vulkan and no-api/WebGPU against each backend's noapi_backend.h.

#include "noapi_backend.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace nab::noapi {

	template <size_t N> [[nodiscard]] std::string_view embedded(const unsigned char (&text)[N]) { return { reinterpret_cast<const char*>(text), N }; }

	[[nodiscard]] inline GpuByteSpan slang_bytes(std::string_view source) {
		// wrapper: bridges std::string_view to no-api's GpuByteSpan at shader compile callsites
		return string_to_bytes(source);
	}

	/// Applies the build's NAB_NOAPI_ABLATIONS flags before queue creation.
	/// Returns the backend name suffix, or an empty string when ablations are inactive.
	[[nodiscard]] std::string apply_ablations();
	/// Records the queue's active ablation flags in device info and verifies they match this build.
	void record_ablations(GpuQueue* queue, DeviceInfo& info);

	// Registers an embedded Slang module imported by test shaders.
	void add_module(const char* name, std::string_view source);

	[[nodiscard]] uint64_t submit_checked(GpuQueue* queue, GpuCommandBuffer* command_buffer);
	void wait(GpuQueue* queue, uint64_t submission);

	/// Allocates a texture descriptor heap padded to min_heap_bytes(context).
	/// Padding lets Vulkan bind the heap in place instead of snapshotting per frame.
	[[nodiscard]] GpuTextureDescriptor* alloc_descriptor_heap(Context& context, size_t count);

	/// Copies data into a MEMORY_DEFAULT allocation synced for GPU reads.
	/// Appends the host pointer to owned for cleanup and returns the device pointer.
	[[nodiscard]] gpu* upload_default(GpuQueue* queue, const void* data, size_t bytes, std::vector<void*>& owned);
	/// Allocates MEMORY_GPU memory and optionally fills it via a synchronous MEMORY_DEFAULT staging copy.
	/// Passing a null data pointer leaves the allocation uninitialized.
	[[nodiscard]] gpu* upload_gpu(GpuQueue* queue, const void* data, size_t bytes);
	// Copies bytes of GPU memory back to the CPU through MEMORY_READBACK synchronously.
	[[nodiscard]] std::vector<uint8_t> read_memory(Context& context, gpu* source, size_t bytes);

	struct Texture {
		GpuTexture* texture = nullptr;
		gpu* memory = nullptr;
		uint32_t width = 0;
		uint32_t height = 0;
	};

	[[nodiscard]] Texture create_texture(GpuQueue* queue, uint32_t width, uint32_t height, TEXTURE_USAGE_FLAGS usage, FORMAT format = FORMAT_RGBA8_UNORM, uint32_t mips = 1, uint32_t samples = 1);
	void free_texture(GpuQueue* queue, Texture& texture);
	// Uploads tightly packed RGBA8 pixels synchronously via staging and gpuCopyToTexture.
	void upload_texture(GpuQueue* queue, const Texture& texture, const void* rgba);
	[[nodiscard]] Image read_texture(Context& context, const Texture& texture);
	void validate_invariants(const Texture& texture);

	enum class MipMode {
		PRESERVE,
		GENERATE,
	};

	struct BufferCopy {
		gpu* destination = nullptr;
		const void* source = nullptr;
		size_t bytes = 0;
	};

	struct TextureCopy {
		Texture texture;
		const void* source = nullptr;
		size_t bytes = 0;
		uint32_t mip = 0;
		MipMode mip_mode = MipMode::PRESERVE;
	};

	/// Batches static MEMORY_GPU buffer and texture uploads into staging chunks with one submit per chunk.
	struct UploadBatch {
		static constexpr size_t kDefaultChunkBytes = 64ull << 20;

		GpuQueue* queue = nullptr;
		size_t chunk_bytes = kDefaultChunkBytes;
		std::vector<BufferCopy> buffers;
		std::vector<TextureCopy> textures;
	};

	[[nodiscard]] gpu* batch_add_buffer(UploadBatch& batch, const void* data, size_t bytes);
	void batch_add_texture(UploadBatch& batch, const Texture& texture, uint32_t mip, const void* data, size_t bytes, MipMode mip_mode = MipMode::PRESERVE);
	void batch_flush(UploadBatch& batch);
	void validate_invariants(const UploadBatch& batch);

	// Nearest clamped sampler matching the description requested by sampling test shaders.
	inline constexpr GpuSamplerDesc kNearest {
		.address_mode_u = ADDRESS_MODE_CLAMP,
		.address_mode_v = ADDRESS_MODE_CLAMP,
		.address_mode_w = ADDRESS_MODE_CLAMP,
		.mag_filter = FILTER_NEAREST,
		.min_filter = FILTER_NEAREST,
		.mip_filter = FILTER_NEAREST,
	};

	struct FrameSlot {
		std::unique_ptr<FrameTimer> timer;
		uint64_t submission = 0;
		uint64_t frame = 0;
		bool pending = false;
	};

	/// Per-frame command buffer, submission, and timestamp ring with two frames in flight.
	struct Frames {
		static constexpr uint32_t kInFlight = 2;

		Context& context;
		std::array<FrameSlot, kInFlight> slots;
		FrameSlot* current = nullptr;
		GpuCommandBuffer* command_buffer = nullptr;

		explicit Frames(Context& owner_context);
		~Frames();
		Frames(const Frames&) = delete;
		Frames& operator=(const Frames&) = delete;
	};

	[[nodiscard]] std::vector<GpuSample> acquire_frame(Frames& frames, uint64_t index);
	[[nodiscard]] GpuCommandBuffer* begin_frame(Frames& frames);
	void submit_frame(Frames& frames);
	void mark_frame_submitted(Frames& frames);
	[[nodiscard]] std::vector<GpuSample> drain_frames(Frames& frames);
	void validate_invariants(const Frames& frames);

	[[nodiscard]] std::unique_ptr<Test> create_drawcalls(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_compute(Context& context, const std::string& test, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_binding_changes(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_create_destroy(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_transfer(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_postprocess(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_pipeline_create(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_sponza(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_bistro(Context& context, const Params& params);

} // namespace nab::noapi
