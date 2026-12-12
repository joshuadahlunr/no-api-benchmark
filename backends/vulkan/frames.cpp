#include "frames.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <vector>

namespace nab::vk {

	[[nodiscard]] static std::optional<GpuSample> collect_slot(const Context& context, TimestampMode timestamp_mode, FrameSlot& slot);
	static void release_frames(Frames& frames);

	Frames create_frames(Context& context, TimestampMode timestamp_mode) {
		validate_invariants(context);

		Frames frames;
		frames.context = &context;
		frames.timestamp_mode = timestamp_mode;
		bool committed = false;
		NAB_DEFER(if (!committed) { release_frames(frames); });

		for (FrameSlot& slot : frames.slots) {
			const VkCommandPoolCreateInfo pool_info {
				.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
				.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
				.queueFamilyIndex = context.queue_family,
			};
			NAB_VK(vkCreateCommandPool(context.device, &pool_info, nullptr, &slot.pool));

			const VkCommandBufferAllocateInfo allocate_info {
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
				.commandPool = slot.pool,
				.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
				.commandBufferCount = 1,
			};
			NAB_VK(vkAllocateCommandBuffers(context.device, &allocate_info, &slot.command_buffer));

			const VkFenceCreateInfo fence_info { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
			NAB_VK(vkCreateFence(context.device, &fence_info, nullptr, &slot.fence));

			const VkQueryPoolCreateInfo query_info {
				.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
				.queryType = VK_QUERY_TYPE_TIMESTAMP,
				.queryCount = 2,
			};
			NAB_VK(vkCreateQueryPool(context.device, &query_info, nullptr, &slot.queries));
		}
		committed = true;

		validate_invariants(frames);
		return frames;
	}

	void destroy_frames(Frames& frames) {
		if (frames.context != nullptr) { validate_invariants(frames); }
		release_frames(frames);

		NAB_ASSERT(frames.context == nullptr, "destroyed frames context pointer must be null");
		NAB_ASSERT(frames.current == nullptr, "destroyed frames current slot must be null");
	}

	std::optional<GpuSample> acquire_frame(Frames& frames, uint64_t index) {
		validate_invariants(frames);

		std::optional<GpuSample> sample;
		frames.current = &frames.slots[index % Frames::kInFlight];
		if (frames.current->pending) { sample = collect_slot(*frames.context, frames.timestamp_mode, *frames.current); }
		frames.current->frame = index;

		NAB_ASSERT(frames.current != nullptr, "acquired frame slot must be active");
		NAB_ASSERT(!frames.current->pending, "acquired frame slot must not be pending");
		return sample;
	}

	VkCommandBuffer begin_frame(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.current != nullptr, "begin_frame requires an acquired slot");
		NAB_ASSERT(!frames.current->pending, "cannot begin a frame slot that is still pending");

		FrameSlot& slot = *frames.current;
		NAB_VK(vkResetCommandPool(frames.context->device, slot.pool, 0));
		const VkCommandBufferBeginInfo begin_info {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		};
		NAB_VK(vkBeginCommandBuffer(slot.command_buffer, &begin_info));
		if (frames.timestamp_mode == TimestampMode::ENABLED) {
			vkCmdResetQueryPool(slot.command_buffer, slot.queries, 0, 2);
			vkCmdWriteTimestamp2(slot.command_buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot.queries, 0);
		}

		NAB_ASSERT(slot.command_buffer != VK_NULL_HANDLE, "begun command buffer must be non-null");
		return slot.command_buffer;
	}

	void submit_frame(Frames& frames) {
		validate_invariants(frames);
		NAB_ASSERT(frames.current != nullptr, "submit_frame requires an active slot");
		NAB_ASSERT(!frames.current->pending, "cannot submit a slot that is already pending");

		FrameSlot& slot = *frames.current;
		if (frames.timestamp_mode == TimestampMode::ENABLED) { vkCmdWriteTimestamp2(slot.command_buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot.queries, 1); }
		// Drivers cap command buffer capacity (such as Mesa anv on 1M draws), so report OOM as unsupported.
		const VkResult end_result = vkEndCommandBuffer(slot.command_buffer);
		if (end_result == VK_ERROR_OUT_OF_DEVICE_MEMORY || end_result == VK_ERROR_OUT_OF_HOST_MEMORY) { throw Unsupported(std::format("driver cannot record frame in one command buffer (VkResult {})", static_cast<int>(end_result))); }
		if (end_result != VK_SUCCESS) { fail(end_result, "vkEndCommandBuffer"); }
		const VkCommandBufferSubmitInfo command_submit {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
			.commandBuffer = slot.command_buffer,
		};
		const VkSubmitInfo2 submit_info {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
			.commandBufferInfoCount = 1,
			.pCommandBufferInfos = &command_submit,
		};
		NAB_VK(vkQueueSubmit2(frames.context->queue, 1, &submit_info, slot.fence));
		slot.pending = true;

		NAB_ASSERT(slot.pending, "submitted frame slot must be marked pending");
	}

	std::vector<GpuSample> drain_frames(Frames& frames) {
		validate_invariants(frames);

		std::vector<GpuSample> samples;
		std::array<FrameSlot*, Frames::kInFlight> order { };
		for (uint32_t i = 0; i < Frames::kInFlight; ++i) { order[i] = &frames.slots[i]; }
		std::sort(order.begin(), order.end(), [](const FrameSlot* left, const FrameSlot* right) { return left->frame < right->frame; });
		for (FrameSlot* slot : order) {
			if (slot->pending) {
				if (const std::optional<GpuSample> sample = collect_slot(*frames.context, frames.timestamp_mode, *slot); sample.has_value()) { samples.push_back(*sample); }
			}
		}

		for (const FrameSlot& slot : frames.slots) { NAB_ASSERT(!slot.pending, "drained frame slots must not remain pending"); }
		return samples;
	}

	void validate_invariants(const Frames& frames) {
		NAB_ASSERT(frames.context != nullptr, "frames must reference a live Vulkan context");
		vk::validate_invariants(*frames.context);
		for (const FrameSlot& slot : frames.slots) {
			NAB_ASSERT(slot.pool != VK_NULL_HANDLE, "frame slot command pool must be non-null");
			NAB_ASSERT(slot.command_buffer != VK_NULL_HANDLE, "frame slot command buffer must be non-null");
			NAB_ASSERT(slot.fence != VK_NULL_HANDLE, "frame slot fence must be non-null");
			NAB_ASSERT(slot.queries != VK_NULL_HANDLE, "frame slot query pool must be non-null");
		}
	}

	void compute_barrier(VkCommandBuffer command_buffer) {
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "compute barrier requires a non-null command buffer");

		const VkMemoryBarrier2 barrier {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		};
		const VkDependencyInfo dependency {
			.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			.memoryBarrierCount = 1,
			.pMemoryBarriers = &barrier,
		};
		vkCmdPipelineBarrier2(command_buffer, &dependency);
	}

	// --- helpers ---

	static std::optional<GpuSample> collect_slot(const Context& context, TimestampMode timestamp_mode, FrameSlot& slot) {
		validate_invariants(context);
		NAB_ASSERT(slot.pending, "collect_slot requires a pending frame slot");
		NAB_ASSERT(slot.fence != VK_NULL_HANDLE, "frame slot fence must be non-null");

		NAB_VK(vkWaitForFences(context.device, 1, &slot.fence, VK_TRUE, UINT64_MAX));
		NAB_VK(vkResetFences(context.device, 1, &slot.fence));
		std::optional<GpuSample> sample;
		if (timestamp_mode == TimestampMode::ENABLED) {
			std::array<uint64_t, 2> timestamps { };
			NAB_VK(vkGetQueryPoolResults(context.device, slot.queries, 0, 2, sizeof(timestamps), timestamps.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
			const uint64_t ticks = ((timestamps[1] & context.timestamp_mask) - (timestamps[0] & context.timestamp_mask)) & context.timestamp_mask;
			sample = GpuSample { slot.frame, static_cast<double>(ticks) * context.timestamp_period_ns };
		}
		slot.pending = false;

		NAB_ASSERT(!slot.pending, "collected frame slot must be marked idle");
		return sample;
	}

	static void release_frames(Frames& frames) {
		if (frames.context != nullptr && frames.context->device != VK_NULL_HANDLE) {
			const VkDevice device = frames.context->device;
			(void)vkDeviceWaitIdle(device);
			for (FrameSlot& slot : frames.slots) {
				if (slot.queries != VK_NULL_HANDLE) { vkDestroyQueryPool(device, slot.queries, nullptr); }
				if (slot.fence != VK_NULL_HANDLE) { vkDestroyFence(device, slot.fence, nullptr); }
				if (slot.pool != VK_NULL_HANDLE) { vkDestroyCommandPool(device, slot.pool, nullptr); }
			}
		}
		frames = { };

		NAB_ASSERT(frames.context == nullptr, "released frames context must be null");
		NAB_ASSERT(frames.current == nullptr, "released frames current slot must be null");
	}

} // namespace nab::vk
