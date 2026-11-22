#pragma once
// Graphics pipeline and render pass helpers for the raw Vulkan tests beyond drawcalls. Same state as
// drawcalls.cpp's pipeline: dynamic rendering, dynamic viewport and scissor, no blending, no culling.

#include "context.h"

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

void image_barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to,
	VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);

}  // namespace nab::vk
