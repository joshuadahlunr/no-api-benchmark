#pragma once
// Helpers the no-api tests share (setup and verification only, plus Frames, which is the per-frame
// command buffer and submission every no-api program has). Built into both no-api backends.

#include "noapi_backend.h"

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace nab::noapi {

template<size_t N>
std::string_view embedded(const unsigned char (&text)[N]) { return {reinterpret_cast<const char*>(text), N}; }

inline GpuByteSpan slang_bytes(std::string_view source) { return string_to_bytes(source); }

// The ablation build of this executable (NAB_NOAPI_ABLATIONS, see backends/noapi/tests.cmake):
// gpuCreateQueue picks it up, so this runs first. Returns the backend name's suffix, empty when none.
std::string apply_ablations();
// Records the queue's ablations in the results and checks they are the ones this build asked for
void record_ablations(GpuQueue* q, nab::DeviceInfo& info);

// Registers a Slang module the tests' shaders import, from an embedded source
void add_module(const char* name, std::string_view source);

uint64_t submit_checked(GpuQueue* q, GpuCommandBuffer* cmd);
void wait(GpuQueue* q, uint64_t submission);

// Allocates a texture descriptor heap padded to ctx.min_heap_bytes() so Vulkan binds it in place
// instead of falling back to an emulated per-frame snapshot copy.
GpuTextureDescriptor* alloc_descriptor_heap(Context& ctx, size_t count);

// MEMORY_DEFAULT copy of `data`, synced for the GPU. Returns the device pointer; the host pointer goes
// into `owned` for gpuFree.
gpu* upload_default(GpuQueue* q, const void* data, size_t bytes, std::vector<void*>& owned);
// MEMORY_GPU allocation filled through a MEMORY_DEFAULT staging copy (or left uninitialized when
// data is null); waits for the copy
gpu* upload_gpu(GpuQueue* q, const void* data, size_t bytes);
// Copies `bytes` of any GPU memory to the CPU through MEMORY_READBACK; waits
std::vector<uint8_t> read_memory(Context& ctx, gpu* src, size_t bytes);

struct Texture {
	GpuTexture* texture = nullptr;
	gpu* memory = nullptr;
	uint32_t width = 0, height = 0;
};
Texture create_texture(GpuQueue* q, uint32_t width, uint32_t height, TEXTURE_USAGE_FLAGS usage);
void free_texture(GpuQueue* q, Texture& t);
// RGBA8 through gpuCopyToTexture from a staging copy; waits
void upload_texture(GpuQueue* q, const Texture& t, const void* rgba);
nab::Image read_texture(Context& ctx, const Texture& t);

// Batches static MEMORY_GPU buffer and texture uploads into ~64 MiB staging chunks (one submit per chunk)
class UploadBatch {
public:
	explicit UploadBatch(GpuQueue* q, size_t chunk_bytes = 64ull << 20) : q_(q), chunk_bytes_(chunk_bytes) {}

	gpu* add_buffer(const void* data, size_t bytes);
	void add_texture(const Texture& t, uint32_t mip, const void* data, size_t bytes, bool gen_mips = false);
	void flush();

private:
	struct BufferCopy {
		gpu* dst;
		const void* src;
		size_t bytes;
	};
	struct TextureCopy {
		Texture tex;
		uint32_t mip;
		const void* src;
		size_t bytes;
		bool gen_mips;
	};
	void flush_chunk(size_t b0, size_t b1, size_t t0, size_t t1, size_t staging_bytes);

	GpuQueue* q_;
	size_t chunk_bytes_;
	std::vector<BufferCopy> buffers_;
	std::vector<TextureCopy> textures_;
};

// The nearest, clamped sampler the tests that sample use; the shaders ask for the same description
inline constexpr GpuSamplerDesc kNearest{
	.address_mode_u = ADDRESS_MODE_CLAMP,
	.address_mode_v = ADDRESS_MODE_CLAMP,
	.address_mode_w = ADDRESS_MODE_CLAMP,
	.mag_filter = FILTER_NEAREST,
	.min_filter = FILTER_NEAREST,
	.mip_filter = FILTER_NEAREST,
};

// Per-frame command buffer, submission and timing, two frames in flight (drawcalls.cpp's scheme)
class Frames {
public:
	static constexpr uint32_t kInFlight = 2;

	explicit Frames(Context& ctx);
	~Frames();
	Frames(const Frames&) = delete;
	Frames& operator=(const Frames&) = delete;

	void acquire(uint64_t index, std::vector<GpuSample>& out);  // untimed
	GpuCommandBuffer* begin();                                  // timed: gpuStartCommandRecording + timestamp
	void submit();                                              // timed: timestamp + gpuSubmit
	void submitted();                                           // untimed
	std::vector<GpuSample> drain();

private:
	struct Slot {
		std::unique_ptr<FrameTimer> timer;
		uint64_t submission = 0;
		bool pending = false;
		uint64_t frame = 0;
	};
	void collect(Slot& s, std::vector<GpuSample>& out);

	Context& ctx_;
	std::array<Slot, kInFlight> slots_;
	Slot* current_ = nullptr;
	GpuCommandBuffer* cmd_ = nullptr;
};

std::unique_ptr<Test> create_compute(Context& ctx, const std::string& test, const Params& params);
std::unique_ptr<Test> create_binding_changes(Context& ctx, const Params& params);
std::unique_ptr<Test> create_create_destroy(Context& ctx, const Params& params);
std::unique_ptr<Test> create_transfer(Context& ctx, const Params& params);
std::unique_ptr<Test> create_postprocess(Context& ctx, const Params& params);
std::unique_ptr<Test> create_pipeline_create(Context& ctx, const Params& params);
std::unique_ptr<Test> create_sponza(Context& ctx, const Params& params);
std::unique_ptr<Test> create_bistro(Context& ctx, const Params& params);

}  // namespace nab::noapi
