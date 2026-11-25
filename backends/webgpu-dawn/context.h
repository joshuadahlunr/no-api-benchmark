#pragma once
// Raw WebGPU (Dawn) baseline: the tests, and the small set of helpers they share. Nothing in here
// runs inside a measured frame except Frames::begin/submit, which is the per-frame encoder and
// submission every WebGPU renderer has.

#include <wgpu_device.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace nab::dawn {

std::unique_ptr<Test> create_drawcalls(wgpudev::Device& device, const Params& params);
std::unique_ptr<Test> create_compute(wgpudev::Device& device, const std::string& test, const Params& params);
std::unique_ptr<Test> create_binding_changes(wgpudev::Device& device, const Params& params);
std::unique_ptr<Test> create_create_destroy(wgpudev::Device& device, const Params& params);
std::unique_ptr<Test> create_transfer(wgpudev::Device& device, const Params& params);
std::unique_ptr<Test> create_postprocess(wgpudev::Device& device, const Params& params);
std::unique_ptr<Test> create_pipeline_create(wgpudev::Device& device, const Params& params);
std::unique_ptr<Test> create_sponza(wgpudev::Device& device, const Params& params);
std::unique_ptr<Test> create_bistro(wgpudev::Device& device, const Params& params);

template<size_t N>
WGPUStringView text(const unsigned char (&source)[N]) { return {reinterpret_cast<const char*>(source), N}; }

inline uint64_t align_up(uint64_t value, uint64_t alignment) { return (value + alignment - 1) / alignment * alignment; }

// Buffer of `size` (rounded up to 4) with `usage | CopyDst`, filled with wgpuQueueWriteBuffer when data is given
WGPUBuffer create_buffer(wgpudev::Device& d, uint64_t size, WGPUBufferUsage usage, const void* data = nullptr);
// Copies the first `size` bytes of a buffer with CopySrc usage to the CPU; waits
std::vector<uint8_t> read_buffer(wgpudev::Device& d, WGPUBuffer buffer, uint64_t size);
// Waits until everything submitted so far has finished
void wait_idle(wgpudev::Device& d);
// Maps a MapRead buffer and copies `size` bytes out; waits
void map_read(wgpudev::Device& d, WGPUBuffer buffer, void* out, uint64_t size);

WGPUShaderModule create_shader(wgpudev::Device& d, WGPUStringView wgsl);
WGPUSampler create_nearest_sampler(wgpudev::Device& d);

struct Texture {
	WGPUTexture texture = nullptr;
	WGPUTextureView view = nullptr;
	uint32_t width = 0, height = 0;
};
Texture create_texture(wgpudev::Device& d, uint32_t width, uint32_t height, WGPUTextureUsage usage);
void destroy(Texture& t);
void write_texture(wgpudev::Device& d, const Texture& t, const void* rgba);
// RGBA8 texture with CopySrc usage to the CPU, rows tightly packed; waits
nab::Image read_texture(wgpudev::Device& d, const Texture& t);

// One RGBA8 render pass into `view`, cleared to transparent black
WGPURenderPassEncoder begin_pass(WGPUCommandEncoder encoder, WGPUTextureView view);

// The per-frame boilerplate: an encoder per frame and timestamps per frame in flight (drawcalls.cpp's scheme)
class Frames {
public:
	static constexpr uint32_t kInFlight = 2;

	explicit Frames(wgpudev::Device& d);
	~Frames();
	Frames(const Frames&) = delete;
	Frames& operator=(const Frames&) = delete;

	void acquire(uint64_t index, std::vector<GpuSample>& out);  // untimed: collects the slot's last frame
	WGPUCommandEncoder begin();                                 // timed: new encoder, first timestamp
	void submit();                                              // timed: timestamps, finish, submit
	void submitted();                                           // untimed: starts mapping the timestamps
	std::vector<GpuSample> drain();

private:
	struct Slot {
		std::unique_ptr<wgpudev::FrameTimestamps> timestamps;
		bool pending = false;
		uint64_t frame = 0;
	};
	wgpudev::Device& dev_;
	std::array<Slot, kInFlight> slots_;
	Slot* current_ = nullptr;
	WGPUCommandEncoder encoder_ = nullptr;
};

}  // namespace nab::dawn
