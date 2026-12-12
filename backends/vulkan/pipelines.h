#pragma once
/// Graphics pipeline, dynamic rendering, and image barrier helpers shared by raw Vulkan tests.
///
/// Pipelines mirror drawcalls.cpp state: dynamic rendering, dynamic viewport and scissor, no blending, and no culling.

#include "context.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace nab::vk {

	struct Spirv {
		const unsigned char* data = nullptr;
		size_t size_bytes = 0;
	};

#define NAB_SPIRV(symbol) \
	::nab::vk::Spirv { symbol, sizeof(symbol) }

	enum class VertexLayout : uint8_t {
		NONE,
		FLOAT2, // one float2 attribute at location 0 from vertex buffer binding 0
	};

	enum class LoadAction : uint8_t {
		DONT_CARE,
		CLEAR,
	};

	struct GraphicsPipelineConfig {
		VkPipelineLayout layout = VK_NULL_HANDLE;
		Spirv vertex_shader;
		Spirv fragment_shader;
		const uint32_t* fragment_specialization = nullptr; // value of constant_id 0 in the fragment shader
		VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;
		VertexLayout vertex_layout = VertexLayout::NONE;
	};

	[[nodiscard]] VkPipeline create_graphics_pipeline(const Context& context, const GraphicsPipelineConfig& config);
	void validate_invariants(const GraphicsPipelineConfig& config);

	// Begins dynamic rendering into one color attachment and sets full-target viewport and scissor.
	void begin_rendering(VkCommandBuffer command_buffer, VkImageView view, uint32_t width, uint32_t height, LoadAction load_action);

	[[nodiscard]] inline VkImageMemoryBarrier2 make_image_barrier(VkImage image, VkImageLayout old_layout, VkImageLayout new_layout, VkPipelineStageFlags2 source_stage, VkAccessFlags2 source_access, VkPipelineStageFlags2 destination_stage, VkAccessFlags2 destination_access, VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT, uint32_t base_mip = 0, uint32_t mip_count = 1) {
		NAB_ASSERT(aspect != 0, "image barrier aspect mask must be non-zero");
		NAB_ASSERT(mip_count > 0, "image barrier mip count must be positive");

		return {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
			.srcStageMask = source_stage,
			.srcAccessMask = source_access,
			.dstStageMask = destination_stage,
			.dstAccessMask = destination_access,
			.oldLayout = old_layout,
			.newLayout = new_layout,
			.image = image,
			.subresourceRange = { aspect, base_mip, mip_count, 0, 1 },
		};
	}

	inline void image_barriers(VkCommandBuffer command_buffer, std::span<const VkImageMemoryBarrier2> barriers) {
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "image barriers require a non-null command buffer");

		if (barriers.empty()) { return; }
		const VkDependencyInfo dependency {
			.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
			.pImageMemoryBarriers = barriers.data(),
		};
		vkCmdPipelineBarrier2(command_buffer, &dependency);
	}

	void image_barrier(VkCommandBuffer command_buffer, VkImage image, VkImageLayout old_layout, VkImageLayout new_layout, VkPipelineStageFlags2 source_stage, VkAccessFlags2 source_access, VkPipelineStageFlags2 destination_stage, VkAccessFlags2 destination_access);

} // namespace nab::vk
