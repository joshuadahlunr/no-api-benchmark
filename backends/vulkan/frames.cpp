#include "frames.h"

#include <algorithm>
#include <format>

namespace nab::vk {

Frames::Frames(Context& ctx, bool timestamps) : ctx_(ctx), timestamps_(timestamps) {
	for(auto& s: slots_) {
		VkCommandPoolCreateInfo pool_info{
			.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
			.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
			.queueFamilyIndex = ctx_.queue_family,
		};
		NAB_VK(vkCreateCommandPool(ctx_.device, &pool_info, nullptr, &s.pool));
		VkCommandBufferAllocateInfo alloc{
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = s.pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1,
		};
		NAB_VK(vkAllocateCommandBuffers(ctx_.device, &alloc, &s.cmd));
		VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		NAB_VK(vkCreateFence(ctx_.device, &fence_info, nullptr, &s.fence));
		VkQueryPoolCreateInfo query_info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
		NAB_VK(vkCreateQueryPool(ctx_.device, &query_info, nullptr, &s.queries));
	}
}

Frames::~Frames() {
	vkDeviceWaitIdle(ctx_.device);
	for(auto& s: slots_) {
		vkDestroyQueryPool(ctx_.device, s.queries, nullptr);
		vkDestroyFence(ctx_.device, s.fence, nullptr);
		vkDestroyCommandPool(ctx_.device, s.pool, nullptr);
	}
}

void Frames::collect(Slot& s, std::vector<GpuSample>& out) {
	NAB_VK(vkWaitForFences(ctx_.device, 1, &s.fence, VK_TRUE, UINT64_MAX));
	NAB_VK(vkResetFences(ctx_.device, 1, &s.fence));
	if(timestamps_) {
		uint64_t ts[2];
		NAB_VK(vkGetQueryPoolResults(ctx_.device, s.queries, 0, 2, sizeof ts, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
		uint64_t ticks = ((ts[1] & ctx_.timestamp_mask) - (ts[0] & ctx_.timestamp_mask)) & ctx_.timestamp_mask;
		out.push_back({s.frame, (double)ticks * ctx_.timestamp_period_ns});
	}
	s.pending = false;
}

void Frames::acquire(uint64_t index, std::vector<GpuSample>& out) {
	current_ = &slots_[index % kInFlight];
	if(current_->pending) collect(*current_, out);
	current_->frame = index;
}

VkCommandBuffer Frames::begin() {
	auto& s = *current_;
	NAB_VK(vkResetCommandPool(ctx_.device, s.pool, 0));
	VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	NAB_VK(vkBeginCommandBuffer(s.cmd, &begin));
	if(timestamps_) {
		vkCmdResetQueryPool(s.cmd, s.queries, 0, 2);
		vkCmdWriteTimestamp2(s.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, s.queries, 0);
	}
	return s.cmd;
}

void Frames::submit() {
	auto& s = *current_;
	if(timestamps_) vkCmdWriteTimestamp2(s.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, s.queries, 1);
	// Drivers cap how much one command buffer can hold (e.g. Mesa anv on 1M push-constant draws).
	// That is a device limit rather than a bug, so report it as unsupported.
	if(VkResult end = vkEndCommandBuffer(s.cmd); end == VK_ERROR_OUT_OF_DEVICE_MEMORY || end == VK_ERROR_OUT_OF_HOST_MEMORY)
		throw Unsupported(std::format("driver cannot record frame in one command buffer (VkResult {})", (int)end));
	else if(end != VK_SUCCESS)
		fail(end, "vkEndCommandBuffer");
	VkCommandBufferSubmitInfo cmd_info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = s.cmd};
	VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cmd_info};
	NAB_VK(vkQueueSubmit2(ctx_.queue, 1, &submit, s.fence));
	s.pending = true;
}

std::vector<GpuSample> Frames::drain() {
	std::vector<GpuSample> out;
	std::array<Slot*, kInFlight> order{};
	for(uint32_t i = 0; i < kInFlight; ++i) order[i] = &slots_[i];
	std::sort(order.begin(), order.end(), [](auto* a, auto* b) { return a->frame < b->frame; });
	for(auto* s: order)
		if(s->pending) collect(*s, out);
	return out;
}

void compute_barrier(VkCommandBuffer cmd) {
	VkMemoryBarrier2 barrier{
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
		.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
	};
	VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
	vkCmdPipelineBarrier2(cmd, &dep);
}

}  // namespace nab::vk
