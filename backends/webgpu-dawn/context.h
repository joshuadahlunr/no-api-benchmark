#pragma once
/// Raw WebGPU (Dawn) baseline test factories and shared helpers.
/// Only the per-frame encoder and timestamp functions run inside a measured frame.

#include <wgpu_device.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace nab::dawn {

	[[nodiscard]] std::unique_ptr<Test> create_drawcalls(wgpudev::Device& device, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_compute(wgpudev::Device& device, const std::string& test, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_binding_changes(wgpudev::Device& device, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_create_destroy(wgpudev::Device& device, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_transfer(wgpudev::Device& device, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_postprocess(wgpudev::Device& device, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_pipeline_create(wgpudev::Device& device, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_sponza(wgpudev::Device& device, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_bistro(wgpudev::Device& device, const Params& params);

	template <size_t Length> [[nodiscard]] inline WGPUStringView wgsl_text(const unsigned char (&source)[Length]) { return { reinterpret_cast<const char*>(source), Length }; }

	[[nodiscard]] inline uint64_t align_up(uint64_t value, uint64_t alignment) {
		NAB_ASSERT(alignment > 0, "alignment must be positive");

		const uint64_t aligned = ((value + alignment - 1) / alignment) * alignment;

		NAB_ASSERT(aligned >= value, "aligned value must not shrink");
		NAB_ASSERT(aligned % alignment == 0, "aligned value must match alignment");
		return aligned;
	}

	// Creates a buffer sized up to a 4-byte multiple with CopyDst and optional upload.
	[[nodiscard]] WGPUBuffer create_buffer(wgpudev::Device& device, uint64_t size_bytes, WGPUBufferUsage usage, const void* initial_data = nullptr);

	// Copies the leading bytes of a CopySrc buffer back to the CPU and waits.
	[[nodiscard]] std::vector<uint8_t> read_buffer(wgpudev::Device& device, WGPUBuffer buffer, uint64_t size_bytes);

	// Blocks until all previously submitted queue work has completed.
	void wait_idle(wgpudev::Device& device);

	// Maps a MapRead buffer, copies its bytes into destination, and unmaps it.
	void map_read(wgpudev::Device& device, WGPUBuffer buffer, void* destination, uint64_t size_bytes);

	// Finishes and submits the encoder, releasing it even on failure.
	void submit_encoder(wgpudev::Device& device, WGPUCommandEncoder encoder);

	[[nodiscard]] WGPUShaderModule create_shader(wgpudev::Device& device, WGPUStringView code);
	[[nodiscard]] WGPUSampler create_nearest_sampler(wgpudev::Device& device);

	struct Texture {
		WGPUTexture texture = nullptr;
		WGPUTextureView view = nullptr;
		uint32_t width = 0;
		uint32_t height = 0;
	};

	void validate_invariants(const Texture& texture);
	[[nodiscard]] Texture create_texture(wgpudev::Device& device, uint32_t width, uint32_t height, WGPUTextureUsage usage);
	void destroy_texture(Texture& texture);
	void write_texture(wgpudev::Device& device, const Texture& texture, const void* rgba);
	// Reads an RGBA8 CopySrc texture back to tightly packed CPU rows and waits.
	[[nodiscard]] nab::Image read_texture(wgpudev::Device& device, const Texture& texture);

	// Begins a single RGBA8 render pass cleared to transparent black.
	[[nodiscard]] WGPURenderPassEncoder begin_pass(WGPUCommandEncoder encoder, WGPUTextureView color_view);

	struct FrameSlot {
		std::unique_ptr<wgpudev::FrameTimestamps> timestamps;
		uint64_t frame_index = 0;
		bool pending = false;
	};

	/// Per-frame encoder and timestamp ring across two frames in flight.
	/// Only begin_frame and submit_frame run inside the timed CPU window.
	struct Frames {
		static constexpr uint32_t kInFlight = 2;

		wgpudev::Device* device = nullptr;
		std::array<FrameSlot, kInFlight> slots { };
		FrameSlot* current = nullptr;
		WGPUCommandEncoder encoder = nullptr;
	};

	void validate_invariants(const Frames& frames);
	[[nodiscard]] Frames create_frames(wgpudev::Device& device);
	void destroy_frames(Frames& frames);
	// Untimed: selects the next slot and returns its completed GPU timestamp if pending.
	[[nodiscard]] std::optional<GpuSample> acquire_frame(Frames& frames, uint64_t frame_index);
	// Timed: creates a fresh command encoder and writes the opening GPU timestamp.
	[[nodiscard]] WGPUCommandEncoder begin_frame(Frames& frames);
	// Timed: writes the closing timestamp, finishes the encoder, and submits the commands.
	void submit_frame(Frames& frames);
	// Untimed: starts asynchronous mapping of the submitted slot's timestamp buffer.
	void mark_frame_submitted(Frames& frames);
	[[nodiscard]] std::vector<GpuSample> drain_frames(Frames& frames);

} // namespace nab::dawn
