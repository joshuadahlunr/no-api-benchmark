#pragma once
// sebbbi/NoGraphicsAPI backend: device setup and the helpers its tests share.
//
// Everything goes through NoGraphicsAPI's public API and its utility library, the way its examples
// (examples/cube, examples/deferred_renderer) use them:
//   - memory is GPU heaps the application suballocates: buffers are GpuRanges in a few large
//     gpu_only heaps, filled through the utility UploadQueue; CPU-written data (roots, per-frame
//     records) lives in cpu_visible heaps written in place;
//   - textures are placed in application-owned TextureHeaps and named by their slot in one texture
//     descriptor heap, samplers by their slot in one sampler descriptor heap;
//   - every draw and dispatch takes a GPU pointer to its root struct (GPU_ROOT in the shaders);
//   - barriers name stages and access, never resources or layouts.
// NoGraphicsAPI has no device selection: it picks the first discrete GPU with the features it needs,
// or the first such device. The context checks the result against --device. Its validation layer is
// tied to debug builds of the library, so --validation turns on the Khronos layer through the loader
// (VK_INSTANCE_LAYERS) instead. Nothing in here runs inside a measured frame.

#include <NoGraphicsAPI/NoGraphicsAPI.hpp>

#include <nab/harness.h>

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace nab::nga {

// Throws when a creation call returned null / empty, adding the last message NoGraphicsAPI reported
[[noreturn]] void fail(const char* what);
template<typename T>
T* check(T* object, const char* what) {
	if(!object) fail(what);
	return object;
}
// Throws on errors NoGraphicsAPI reported through its error callback since the last call
void check_errors(const char* where);

struct Buffer {
	gpu::GpuRange range{};
	template<typename T = void>
	T* gpu() const { return static_cast<T*>(range.gpu); }
};

template<typename T>
struct Mapped {
	gpu::GpuCpuRange<T> range{};
	T* cpu() const { return range.cpu; }
	T* gpu() const { return range.gpu; }
	gpu::GpuRange gpu_range() const { return gpu::gpu_range(range); }
};

// Suballocates GPU heaps of one memory type in chunks, the way NoGraphicsAPI leaves allocation to the
// application. Allocations are 16-byte aligned (256 for anything indirect or index data might use).
// Freed only all at once, with the pool. cpu_visible memory is device-local and host-visible, which
// without resizable BAR (NVIDIA's default on Linux) is a 256 MiB heap for the whole process, so its
// chunks are small; chunk 0 picks the default for the memory type, 1 sizes each heap to its allocation.
class HeapPool {
public:
	HeapPool(gpu::Device* device, gpu::MemoryType memory, uint64_t chunk = 0);
	~HeapPool();
	HeapPool(const HeapPool&) = delete;
	HeapPool& operator=(const HeapPool&) = delete;

	gpu::GpuCpuRange<gpu::byte> allocate(uint64_t bytes, uint64_t alignment = 256);

private:
	gpu::Device* device_;
	gpu::MemoryType memory_;
	uint64_t chunk_;
	std::vector<gpu::GpuHeap> heaps_;
	uint64_t used_ = 0;
};

// Places textures in TextureHeaps of `chunk` bytes, a new one when the current one is full
class TexturePool {
public:
	TexturePool(gpu::Device* device, uint64_t chunk = 256ull << 20);
	~TexturePool();
	TexturePool(const TexturePool&) = delete;
	TexturePool& operator=(const TexturePool&) = delete;

	gpu::Texture* create(const gpu::TextureDesc& desc);

private:
	gpu::Device* device_;
	uint64_t chunk_;
	std::vector<gpu::TextureHeap> heaps_;
	std::vector<gpu::Texture*> textures_;
	uint64_t used_ = 0;
};

// A slot range in a descriptor heap; freed by the owner
class SlotAllocator {
public:
	explicit SlotAllocator(uint32_t capacity) : free_(capacity, true) {}
	uint32_t allocate(uint32_t count = 1);
	void release(uint32_t first, uint32_t count = 1);

private:
	std::vector<bool> free_;
};

class Context {
public:
	static constexpr uint32_t kTextureSlots = 16384;
	static constexpr uint32_t kSamplerSlots = 64;

	explicit Context(const BackendOptions& options);
	~Context();
	Context(const Context&) = delete;
	Context& operator=(const Context&) = delete;

	gpu::Device* device = nullptr;
	DeviceInfo info;
	double timestamp_ns = 1.0;

	gpu::TextureDescriptorHeap* texture_heap = nullptr;
	gpu::SamplerDescriptorHeap* sampler_heap = nullptr;
	SlotAllocator texture_slots{kTextureSlots};
	SlotAllocator sampler_slots{kSamplerSlots};

	// The one queue's timeline: every submission signals the next value
	gpu::TimelineSemaphore* timeline = nullptr;
	uint64_t submitted = 0;
	uint64_t submit(gpu::CommandBuffer* commands);
	void wait(uint64_t value);
	void finish() { wait(submitted); }

	// Records with `record` into a one-shot command buffer, submits it and waits
	void run(const std::function<void(gpu::CommandBuffer*)>& record);

	// Device-local copies of `bytes` through the UploadQueue; waits for it
	void upload(gpu::GpuRange destination, const void* data, uint64_t bytes);
	// Each level of a texture created with transfer_destination, tightly packed; initializes it first
	void upload_texture(gpu::Texture* texture, const gpu::TextureDesc& desc, std::span<const std::vector<uint8_t>> levels);
	// Copies `bytes` from GPU memory to the CPU; waits
	std::vector<uint8_t> read(gpu::GpuRange source);
	// RGBA8 contents of mip 0 of a texture created with transfer_source; waits
	nab::Image read_texture(gpu::Texture* texture, uint32_t width, uint32_t height);

	// The command buffer state every recording starts with: both descriptor heaps bound
	void bind_heaps(gpu::CommandBuffer* commands);

	gpu::PSO* compute_pso(std::span<const unsigned char> spirv, const char* entry);

private:
	gpu::CommandPool* pool_ = nullptr;
};

// Embedded SPIR-V (shaders/*.h from nab_slang_spirv_nga)
inline gpu::ShaderStage stage(std::span<const unsigned char> spirv, const char* entry) {
	return {.code = {spirv.data(), spirv.size()}, .entry_point = entry};
}
#define NAB_SPIRV(symbol) std::span<const unsigned char>(symbol, sizeof symbol)

// Two frames in flight, each with its own command pool and a timestamp pair. The timestamps are
// write_timestamp at all_commands, the first waiting for everything before it, as the other backends' pairs.
class Frames {
public:
	static constexpr uint32_t kInFlight = 2;

	explicit Frames(Context& ctx, bool timestamps = true);
	~Frames();

	// Outside the timed region: waits for the slot frame `index` uses, collecting its GPU time, and resets its pool
	void acquire(uint64_t index, std::vector<GpuSample>& out);
	// Inside it: begins a command buffer with the heaps bound and writes the first timestamp
	gpu::CommandBuffer* begin();
	void submit();
	std::vector<GpuSample> drain();
	uint32_t slot() const { return current_; }

private:
	struct Slot {
		gpu::CommandPool* pool = nullptr;
		uint64_t value = 0;
		bool pending = false;
		uint64_t frame = 0;
		uint64_t ts[2]{};
	};
	void collect(Slot& slot, std::vector<GpuSample>& out);

	Context& ctx_;
	bool timestamps_;
	std::array<Slot, kInFlight> slots_{};
	uint32_t current_ = 0;
	gpu::CommandBuffer* commands_ = nullptr;
};

// Shorthands for the barriers the tests use
void barrier_compute(gpu::CommandBuffer* c);                // compute writes -> compute reads/writes
void barrier_color_to_sampled(gpu::CommandBuffer* c);       // render target writes -> fragment reads
void barrier_all(gpu::CommandBuffer* c);                    // everything before -> everything after

}  // namespace nab::nga
