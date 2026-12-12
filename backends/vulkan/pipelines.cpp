#include "pipelines.h"

#include <array>
#include <cstdint>
#include <span>

namespace nab::vk {

	[[nodiscard]] static VkPipeline create_graphics_pipeline_with_stages(const Context& context, const GraphicsPipelineConfig& config, std::span<const VkPipelineShaderStageCreateInfo> stages);

	VkPipeline create_graphics_pipeline(const Context& context, const GraphicsPipelineConfig& config) {
		validate_invariants(context);
		validate_invariants(config);

		const VkSpecializationMapEntry entry { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) };
		const VkSpecializationInfo specialization_info {
			.mapEntryCount = 1,
			.pMapEntries = &entry,
			.dataSize = sizeof(uint32_t),
			.pData = config.fragment_specialization,
		};
		const VkSpecializationInfo* specialization_pointer = config.fragment_specialization != nullptr ? &specialization_info : nullptr;
#if NAB_VK14
		const VkShaderModuleCreateInfo vertex_module_info {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = config.vertex_shader.size_bytes,
			.pCode = reinterpret_cast<const uint32_t*>(config.vertex_shader.data),
		};
		const VkShaderModuleCreateInfo fragment_module_info {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = config.fragment_shader.size_bytes,
			.pCode = reinterpret_cast<const uint32_t*>(config.fragment_shader.data),
		};
		const std::array<VkPipelineShaderStageCreateInfo, 2> stages { {
			{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				.pNext = &vertex_module_info,
				.stage = VK_SHADER_STAGE_VERTEX_BIT,
				.pName = "main",
			},
			{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				.pNext = &fragment_module_info,
				.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
				.pName = "main",
				.pSpecializationInfo = specialization_pointer,
			},
		} };
		const VkPipeline pipeline = create_graphics_pipeline_with_stages(context, config, stages);
#else
		const VkShaderModule vertex_module = create_shader(context, config.vertex_shader.data, config.vertex_shader.size_bytes);
		NAB_DEFER(vkDestroyShaderModule(context.device, vertex_module, nullptr));
		const VkShaderModule fragment_module = create_shader(context, config.fragment_shader.data, config.fragment_shader.size_bytes);
		NAB_DEFER(vkDestroyShaderModule(context.device, fragment_module, nullptr));
		const std::array<VkPipelineShaderStageCreateInfo, 2> stages { {
			{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				.stage = VK_SHADER_STAGE_VERTEX_BIT,
				.module = vertex_module,
				.pName = "main",
			},
			{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
				.module = fragment_module,
				.pName = "main",
				.pSpecializationInfo = specialization_pointer,
			},
		} };
		const VkPipeline pipeline = create_graphics_pipeline_with_stages(context, config, stages);
#endif

		NAB_ASSERT(pipeline != VK_NULL_HANDLE, "created graphics pipeline must be non-null");
		return pipeline;
	}

	void validate_invariants(const GraphicsPipelineConfig& config) {
		NAB_ASSERT(config.layout != VK_NULL_HANDLE, "graphics pipeline layout must be non-null");
		NAB_ASSERT(config.vertex_shader.data != nullptr, "vertex shader SPIR-V must be non-null");
		NAB_ASSERT(config.vertex_shader.size_bytes > 0, "vertex shader SPIR-V size must be positive");
		NAB_ASSERT(config.vertex_shader.size_bytes % sizeof(uint32_t) == 0, "vertex shader SPIR-V must be 4-byte aligned");
		NAB_ASSERT(config.fragment_shader.data != nullptr, "fragment shader SPIR-V must be non-null");
		NAB_ASSERT(config.fragment_shader.size_bytes > 0, "fragment shader SPIR-V size must be positive");
		NAB_ASSERT(config.fragment_shader.size_bytes % sizeof(uint32_t) == 0, "fragment shader SPIR-V must be 4-byte aligned");
		NAB_ASSERT(config.color_format != VK_FORMAT_UNDEFINED, "graphics pipeline color format must be defined");
	}

	void begin_rendering(VkCommandBuffer command_buffer, VkImageView view, uint32_t width, uint32_t height, LoadAction load_action) {
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "begin_rendering requires a non-null command buffer");
		NAB_ASSERT(view != VK_NULL_HANDLE, "begin_rendering requires a non-null attachment view");
		NAB_ASSERT(width > 0, "render area width must be positive");
		NAB_ASSERT(height > 0, "render area height must be positive");

		const VkAttachmentLoadOp load_op = load_action == LoadAction::CLEAR ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		const VkRenderingAttachmentInfo color_attachment {
			.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
			.imageView = view,
			.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			.loadOp = load_op,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.clearValue = { .color = { { 0.0f, 0.0f, 0.0f, 0.0f } } },
		};
		const VkRenderingInfo rendering_info {
			.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
			.renderArea = { { 0, 0 }, { width, height } },
			.layerCount = 1,
			.colorAttachmentCount = 1,
			.pColorAttachments = &color_attachment,
		};
		vkCmdBeginRendering(command_buffer, &rendering_info);
		const VkViewport viewport { 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
		const VkRect2D scissor { { 0, 0 }, { width, height } };
		vkCmdSetViewport(command_buffer, 0, 1, &viewport);
		vkCmdSetScissor(command_buffer, 0, 1, &scissor);
	}

	void image_barrier(VkCommandBuffer command_buffer, VkImage image, VkImageLayout old_layout, VkImageLayout new_layout, VkPipelineStageFlags2 source_stage, VkAccessFlags2 source_access, VkPipelineStageFlags2 destination_stage, VkAccessFlags2 destination_access) {
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "image barrier requires a non-null command buffer");
		NAB_ASSERT(image != VK_NULL_HANDLE, "image barrier requires a non-null image handle");

		const VkImageMemoryBarrier2 barrier = make_image_barrier(image, old_layout, new_layout, source_stage, source_access, destination_stage, destination_access);
		image_barriers(command_buffer, { &barrier, 1 });
	}

	// --- helpers ---

	static VkPipeline create_graphics_pipeline_with_stages(const Context& context, const GraphicsPipelineConfig& config, std::span<const VkPipelineShaderStageCreateInfo> stages) {
		validate_invariants(context);
		validate_invariants(config);
		NAB_ASSERT(stages.size() == 2, "graphics pipeline expects vertex and fragment shader stages");

		const VkVertexInputBindingDescription binding { 0, 2 * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX };
		const VkVertexInputAttributeDescription attribute { 0, 0, VK_FORMAT_R32G32_SFLOAT, 0 };
		const uint32_t vertex_count = config.vertex_layout == VertexLayout::FLOAT2 ? 1u : 0u;
		const VkPipelineVertexInputStateCreateInfo vertex_input {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
			.vertexBindingDescriptionCount = vertex_count,
			.pVertexBindingDescriptions = &binding,
			.vertexAttributeDescriptionCount = vertex_count,
			.pVertexAttributeDescriptions = &attribute,
		};
		const VkPipelineInputAssemblyStateCreateInfo input_assembly { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
		const VkPipelineViewportStateCreateInfo viewport { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1 };
		const VkPipelineRasterizationStateCreateInfo rasterization {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
			.polygonMode = VK_POLYGON_MODE_FILL,
			.cullMode = VK_CULL_MODE_NONE,
			.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
			.lineWidth = 1.0f,
		};
		const VkPipelineMultisampleStateCreateInfo multisample { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
		const VkPipelineColorBlendAttachmentState blend_attachment { .colorWriteMask = 0xf };
		const VkPipelineColorBlendStateCreateInfo blend { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &blend_attachment };
		const std::array<VkDynamicState, 2> dynamic_states = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		const VkPipelineDynamicStateCreateInfo dynamic {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
			.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size()),
			.pDynamicStates = dynamic_states.data(),
		};
		const VkPipelineRenderingCreateInfo rendering {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
			.colorAttachmentCount = 1,
			.pColorAttachmentFormats = &config.color_format,
		};
		const VkGraphicsPipelineCreateInfo pipeline_info {
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.pNext = &rendering,
			.stageCount = static_cast<uint32_t>(stages.size()),
			.pStages = stages.data(),
			.pVertexInputState = &vertex_input,
			.pInputAssemblyState = &input_assembly,
			.pViewportState = &viewport,
			.pRasterizationState = &rasterization,
			.pMultisampleState = &multisample,
			.pColorBlendState = &blend,
			.pDynamicState = &dynamic,
			.layout = config.layout,
		};
		VkPipeline pipeline = VK_NULL_HANDLE;
		NAB_VK(vkCreateGraphicsPipelines(context.device, context.pipeline_cache, 1, &pipeline_info, nullptr, &pipeline));

		NAB_ASSERT(pipeline != VK_NULL_HANDLE, "created graphics pipeline must be non-null");
		return pipeline;
	}

} // namespace nab::vk
