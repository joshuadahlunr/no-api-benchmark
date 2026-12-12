#pragma once
/// LightweightVK backend device setup and shared helpers.
///
/// The context is created headless through VulkanContext, queryDevices, and initContext with validation and SPIR-V debug info disabled to match other backends.
/// All benchmark work goes through lvk's public API: device-addressed buffers in push constants, bindless textures, Dependencies for barriers, and lvk's command buffer ring.
/// Nothing in this header runs inside a measured frame except frame recording helpers.

#include <nab/harness.h>

#include <lvk/LVK.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace nab::lvkb {

	enum class TimestampMode {
		DISABLED,
		ENABLED,
	};

	struct Context {
		std::unique_ptr<lvk::IContext> lvk_context;
		DeviceInfo info;
		double timestamp_ns = 1.0; // nanoseconds per timestamp tick
		uint64_t timestamp_mask = ~0ull; // valid bit mask for queue timestamps (0 if unsupported)
		uint32_t max_draw_indirect_count = 1;

		explicit Context(const BackendOptions& options);
		~Context();
		Context(const Context&) = delete;
		Context& operator=(const Context&) = delete;
	};

	// Throws std::runtime_error when an lvk call reports failure.
	void check_result(const lvk::Result& result, const char* operation);
	[[nodiscard]] lvk::Holder<lvk::ShaderModuleHandle> create_shader(Context& context, const unsigned char* spirv, size_t size_bytes, lvk::ShaderStage stage);
	// Creates a device-local storage buffer, uploading initial_data through staging when non-null.
	[[nodiscard]] lvk::Holder<lvk::BufferHandle> create_device_buffer(Context& context, size_t size_bytes, const void* initial_data = nullptr, uint8_t extra_usage = 0);
	// Copies the leading size_bytes of buffer to host memory and waits for GPU completion.
	[[nodiscard]] std::vector<uint8_t> read_buffer(Context& context, lvk::BufferHandle buffer, size_t size_bytes);
	// Downloads a tightly packed RGBA8 image from texture after waiting for GPU completion.
	[[nodiscard]] nab::Image read_texture(Context& context, lvk::TextureHandle texture, uint32_t width, uint32_t height);
	// Submits an empty command buffer and waits for completion so prior submissions finish.
	void finish(Context& context);
	void validate_invariants(const Context& context);

	struct FrameSlot {
		lvk::Holder<lvk::QueryPoolHandle> queries;
		lvk::SubmitHandle submit_handle;
		uint64_t frame = 0;
		bool pending = false;
	};

	/// Two frames in flight on lvk's command buffer ring with a timestamp pair per frame.
	/// Timestamps use cmdWriteTimestamp (BOTTOM_OF_PIPE), so the first waits for the previous frame and the interval measures this frame alone.
	struct Frames {
		static constexpr uint32_t kInFlight = 2;

		Context& context;
		std::array<FrameSlot, kInFlight> slots { };
		FrameSlot* current = nullptr;
		lvk::ICommandBuffer* command_buffer = nullptr;
		TimestampMode timestamp_mode = TimestampMode::ENABLED;

		explicit Frames(Context& owner_context, TimestampMode mode = TimestampMode::ENABLED);
		~Frames();
		Frames(const Frames&) = delete;
		Frames& operator=(const Frames&) = delete;
	};

	// Waits for the slot reused by frame_index outside the timed region and returns any completed GPU sample.
	[[nodiscard]] std::optional<GpuSample> acquire_frame(Frames& frames, uint64_t frame_index);
	// Acquires lvk's command buffer inside the timed region and writes the opening timestamp.
	[[nodiscard]] lvk::ICommandBuffer& begin_frame(Frames& frames);
	// Writes the closing timestamp and submits the active command buffer.
	void submit_frame(Frames& frames);
	// Waits for every pending frame slot in submission order and returns their GPU samples.
	[[nodiscard]] std::vector<GpuSample> drain_frames(Frames& frames);
	void validate_invariants(const Frames& frames);

} // namespace nab::lvkb
