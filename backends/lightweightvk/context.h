#pragma once
// LightweightVK backend: device setup and the helpers its tests share.
//
// The context is LightweightVK's own, created the way its headless mode creates one (VulkanContext with
// no window, queryDevices, initContext), with validation and SPIR-V debug info off as for every other
// framework. Everything else goes through lvk's public API: buffers reached by device address through
// push constants, bindless textures, Dependencies for barriers, and lvk's own command buffer ring.
// Nothing in here runs inside a measured frame.

#include <lvk/LVK.h>

#include <nab/harness.h>

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace nab::lvkb {

// Throws when an lvk call reports failure
void check(const lvk::Result& result, const char* what);

class Context {
public:
	explicit Context(const BackendOptions& options);
	~Context();
	Context(const Context&) = delete;
	Context& operator=(const Context&) = delete;

	std::unique_ptr<lvk::IContext> ctx;
	DeviceInfo info;
	double timestamp_ns = 1.0;          // nanoseconds per timestamp tick
	uint64_t timestamp_mask = ~0ull;    // valid bit mask for queue timestamps (0 if unsupported)
	uint32_t max_draw_indirect_count = 1;

	lvk::Holder<lvk::ShaderModuleHandle> shader(const unsigned char* spirv, size_t size, lvk::ShaderStage stage);
	// Device-local storage buffer, filled through lvk's staging upload when data is non-null
	lvk::Holder<lvk::BufferHandle> device_buffer(size_t size, const void* data = nullptr, uint8_t extra_usage = 0);
	// Copies the first `size` bytes of a buffer to the CPU; waits for the GPU
	std::vector<uint8_t> read_buffer(lvk::BufferHandle buffer, size_t size);
	// RGBA8 texture contents, tightly packed; waits for the GPU
	nab::Image read_texture(lvk::TextureHandle texture, uint32_t width, uint32_t height);
	// Submits an empty command buffer and waits for it: everything submitted before has finished
	void finish();
};

// Two frames in flight on lvk's command buffer ring, with a timestamp pair per frame. The timestamps
// are lvk's cmdWriteTimestamp (BOTTOM_OF_PIPE), so the first waits for the previous frame's work and
// the interval is this frame alone, as with the other backends' ALL_COMMANDS pair.
class Frames {
public:
	static constexpr uint32_t kInFlight = 2;

	explicit Frames(Context& ctx, bool timestamps = true);
	~Frames();

	// Outside the timed region: waits for the slot frame `index` uses, collecting its GPU time
	void acquire(uint64_t index, std::vector<GpuSample>& out);
	// Inside it: acquires lvk's command buffer and writes the first timestamp
	lvk::ICommandBuffer& begin();
	// Second timestamp and submit
	void submit();
	std::vector<GpuSample> drain();

private:
	struct Slot {
		lvk::Holder<lvk::QueryPoolHandle> queries;
		lvk::SubmitHandle handle;
		bool pending = false;
		uint64_t frame = 0;
	};
	void collect(Slot& slot, std::vector<GpuSample>& out);

	Context& ctx_;
	bool timestamps_;
	std::array<Slot, kInFlight> slots_{};
	Slot* current_ = nullptr;
	lvk::ICommandBuffer* cmd_ = nullptr;
};

}  // namespace nab::lvkb
