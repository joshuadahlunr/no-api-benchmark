#pragma once
/// Per-frame command pool, command buffer, fence, and timestamp query pair shared by raw Vulkan tests.
///
/// Each frame in flight resets its command pool as a whole and brackets its recorded work with two ALL_COMMANDS timestamps so the interval measures that frame alone.

#include "context.h"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace nab::vk {

	enum class TimestampMode : uint8_t {
		DISABLED,
		ENABLED,
	};

	struct FrameSlot {
		VkCommandPool pool = VK_NULL_HANDLE;
		VkCommandBuffer command_buffer = VK_NULL_HANDLE;
		VkFence fence = VK_NULL_HANDLE;
		VkQueryPool queries = VK_NULL_HANDLE;
		uint64_t frame = 0;
		bool pending = false;
	};

	struct Frames {
		static constexpr uint32_t kInFlight = 2;

		Context* context = nullptr;
		std::array<FrameSlot, kInFlight> slots { };
		FrameSlot* current = nullptr;
		TimestampMode timestamp_mode = TimestampMode::ENABLED;
	};

	[[nodiscard]] Frames create_frames(Context& context, TimestampMode timestamp_mode = TimestampMode::ENABLED);
	void destroy_frames(Frames& frames);
	// Runs outside the timed region to wait on the slot for index and return any completed GPU sample.
	[[nodiscard]] std::optional<GpuSample> acquire_frame(Frames& frames, uint64_t index);
	// Resets the active slot, begins its command buffer, and records the opening timestamp.
	[[nodiscard]] VkCommandBuffer begin_frame(Frames& frames);
	// Records the closing timestamp, ends the command buffer, and submits it with the slot fence.
	void submit_frame(Frames& frames);
	// Waits for every in-flight frame from oldest to newest and returns their GPU samples.
	[[nodiscard]] std::vector<GpuSample> drain_frames(Frames& frames);
	void validate_invariants(const Frames& frames);

	// Emits a compute-to-compute storage memory barrier between dependent dispatches.
	void compute_barrier(VkCommandBuffer command_buffer);

} // namespace nab::vk
