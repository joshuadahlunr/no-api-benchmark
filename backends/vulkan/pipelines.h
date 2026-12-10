#pragma once
// Graphics pipeline and render pass helpers for the raw Vulkan tests beyond drawcalls. Same state as
// drawcalls.cpp's pipeline: dynamic rendering, dynamic viewport and scissor, no blending, no culling.

#include "context.h"

#include <span>

namespace nab::vk {

struct Spirv {
	const unsigned char* data = nullptr;
	size_t size = 0;
};
#define NAB_SPIRV(symbol) ::nab::vk::Spirv{symbol, sizeof symbol}

struct GraphicsDesc {
	VkPipelineLayout layout = VK_NULL_HANDLE;
	Spirv vs, fs;
	bool float2_vertices = false;  // one float2 attribute at location 0 from vertex buffer binding 0
	VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;
	const uint32_t* fs_specialization = nullptr;  // value of constant_id 0 in the fragment shader
};

VkPipeline create_graphics_pipeline(Context& ctx, const GraphicsDesc& desc);

// Begins dynamic rendering into one color attachment, cleared or loaded, and sets viewport and scissor
void begin_rendering(VkCommandBuffer cmd, VkImageView view, uint32_t width, uint32_t height, bool clear);

inline VkImageMemoryBarrier2 make_image_barrier(VkImage image, VkImageLayout from, VkImageLayout to,
	VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
	VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT, uint32_t base_mip = 0, uint32_t mip_count = 1) {
	return {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
		.srcStageMask = src_stage,
		.srcAccessMask = src_access,
		.dstStageMask = dst_stage,
		.dstAccessMask = dst_access,
		.oldLayout = from,
		.newLayout = to,
		.image = image,
		.subresourceRange = {aspect, base_mip, mip_count, 0, 1},
	};
}

inline void image_barriers(VkCommandBuffer cmd, std::span<const VkImageMemoryBarrier2> barriers) {
	if(barriers.empty()) return;
	VkDependencyInfo dep{
		.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.imageMemoryBarrierCount = (uint32_t)barriers.size(),
		.pImageMemoryBarriers = barriers.data(),
	};
	vkCmdPipelineBarrier2(cmd, &dep);
}

void image_barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to,
	VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);

}  // namespace nab::vk
