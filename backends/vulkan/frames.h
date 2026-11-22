#pragma once
// The per-frame boilerplate every raw Vulkan test shares: a command pool, command buffer, fence and
// timestamp pair per frame in flight. Same scheme as drawcalls.cpp: the pool is reset whole each
// frame, and the two timestamps (ALL_COMMANDS, so the interval is this frame alone) bracket the work.

#include "context.h"

#include <array>
#include <vector>

namespace nab::vk {

class Frames {
public:
	static constexpr uint32_t kInFlight = 2;

	explicit Frames(Context& ctx, bool timestamps = true);
	~Frames();
	Frames(const Frames&) = delete;
	Frames& operator=(const Frames&) = delete;

	// Outside the timed region: waits for the slot frame `index` uses, collecting its GPU time
	void acquire(uint64_t index, std::vector<GpuSample>& out);
	// Inside it: resets the slot, begins its command buffer and writes the first timestamp
	VkCommandBuffer begin();
	// Second timestamp, end, submit with the slot's fence
	void submit();
	// Waits for every frame in flight, oldest first
	std::vector<GpuSample> drain();

private:
	struct Slot {
		VkCommandPool pool = VK_NULL_HANDLE;
		VkCommandBuffer cmd = VK_NULL_HANDLE;
		VkFence fence = VK_NULL_HANDLE;
		VkQueryPool queries = VK_NULL_HANDLE;
		bool pending = false;
		uint64_t frame = 0;
	};
	void collect(Slot& slot, std::vector<GpuSample>& out);

	Context& ctx_;
	bool timestamps_;
	std::array<Slot, kInFlight> slots_{};
	Slot* current_ = nullptr;
};

// The memory barrier between two compute dispatches where the second reads or overwrites what the
// first wrote
void compute_barrier(VkCommandBuffer cmd);

}  // namespace nab::vk
