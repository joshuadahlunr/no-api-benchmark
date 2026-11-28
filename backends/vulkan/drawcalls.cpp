// Raw Vulkan drawcalls: the reference every other backend's overhead is measured against.
//
// Written the way a performance-minded Vulkan 1.3 renderer would: one descriptor set bound once,
// dynamic rendering, synchronization2, device-level function pointers via volk, command pools
// reset whole each frame rather than per command buffer, two frames in flight.
//
// nab-vulkan-1.4 (NAB_VK14) binds no descriptor set: the push constants carry a buffer
// device address, the draw's own object for native / push, the object array for baseinstance and
// indirect (indexed by the instance index as before).

#include "context.h"
#include "tests.h"

#include <nab/tests/drawcalls.h>

#include <drawcalls_fs.h>
#include <drawcalls_vs_instance.h>
#include <drawcalls_vs_instance_pointer.h>
#include <drawcalls_vs_pointer.h>
#include <drawcalls_vs_push.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <format>

namespace nab::vk {

namespace {

constexpr uint32_t kFramesInFlight = 2;

class Drawcalls final : public Test {
public:
	Drawcalls(Context& ctx, const Params& params) : ctx_(ctx), cfg_(drawcalls::parse(params)) {
		// Raw Vulkan's idiomatic per-draw data is a push constant
		if(cfg_.variant == "push" || cfg_.variant == "native") variant_ = Variant::Push;
		else if(cfg_.variant == "baseinstance") variant_ = Variant::BaseInstance;
		else variant_ = Variant::Indirect;

		if(variant_ == Variant::Indirect && !ctx_.features.multiDrawIndirect)
			throw Unsupported("device lacks multiDrawIndirect");
		if(variant_ == Variant::Indirect && !ctx_.features.drawIndirectFirstInstance)
			throw Unsupported("device lacks drawIndirectFirstInstance");

		create_buffers();
		create_pipeline();
		create_frames();
		target_ = ctx_.create_render_target(cfg_.width, cfg_.height, VK_FORMAT_R8G8B8A8_UNORM);
	}

	~Drawcalls() override {
		vkDeviceWaitIdle(ctx_.device);
		for(auto& f: frames_) {
			vkDestroyQueryPool(ctx_.device, f.queries, nullptr);
			vkDestroyFence(ctx_.device, f.fence, nullptr);
			vkDestroyCommandPool(ctx_.device, f.pool, nullptr);
		}
		vkDestroyPipeline(ctx_.device, pipeline_, nullptr);
		vkDestroyPipelineLayout(ctx_.device, layout_, nullptr);
		vkDestroyDescriptorPool(ctx_.device, descriptor_pool_, nullptr);
		vkDestroyDescriptorSetLayout(ctx_.device, set_layout_, nullptr);
		ctx_.destroy(target_);
		ctx_.destroy(vertices_);
		ctx_.destroy(indices_);
		ctx_.destroy(objects_);
		ctx_.destroy(indirect_);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		auto& f = frames_[index % kFramesInFlight];
		if(f.pending) collect(f, result.gpu);

		auto t0 = std::chrono::steady_clock::now();

		NAB_VK(vkResetCommandPool(ctx_.device, f.pool, 0));
		VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
		NAB_VK(vkBeginCommandBuffer(f.cmd, &begin));
		VkCommandBuffer cmd = f.cmd;

		vkCmdResetQueryPool(cmd, f.queries, 0, 2);
		// ALL_COMMANDS waits for the previous frame to finish, so the interval is this frame alone
		vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, f.queries, 0);

		VkImageMemoryBarrier2 to_attachment{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
			.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			.image = target_.image,
			.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
		};
		VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &to_attachment};
		vkCmdPipelineBarrier2(cmd, &dep);

		VkRenderingAttachmentInfo color{
			.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
			.imageView = target_.view,
			.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.clearValue = {.color = {{0, 0, 0, 0}}},  // drawcalls::kClearColor
		};
		VkRenderingInfo rendering{
			.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
			.renderArea = {{0, 0}, {cfg_.width, cfg_.height}},
			.layerCount = 1,
			.colorAttachmentCount = 1,
			.pColorAttachments = &color,
		};
		vkCmdBeginRendering(cmd, &rendering);

		VkViewport viewport{0, 0, (float)cfg_.width, (float)cfg_.height, 0, 1};
		VkRect2D scissor{{0, 0}, {cfg_.width, cfg_.height}};
		vkCmdSetViewport(cmd, 0, 1, &viewport);
		vkCmdSetScissor(cmd, 0, 1, &scissor);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
#if NAB_VK14
		if(variant_ != Variant::Push)
			vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(VkDeviceAddress), &objects_address_);
#else
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &set_, 0, nullptr);
#endif
		VkDeviceSize zero = 0;
		vkCmdBindVertexBuffers(cmd, 0, 1, &vertices_.buffer, &zero);
		vkCmdBindIndexBuffer(cmd, indices_.buffer, 0, VK_INDEX_TYPE_UINT32);

		const uint32_t n = cfg_.draws;
		switch(variant_) {
		case Variant::Push:
			for(uint32_t i = 0; i < n; ++i) {
#if NAB_VK14
				const VkDeviceAddress object = objects_address_ + i * sizeof(drawcalls::Object);
				vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof object, &object);
#else
				vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &i);
#endif
				vkCmdDrawIndexed(cmd, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), 0);
			}
			break;
		case Variant::BaseInstance:
			for(uint32_t i = 0; i < n; ++i)
				vkCmdDrawIndexed(cmd, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), i);
			break;
		case Variant::Indirect: {
			// drawCount is capped by maxDrawIndirectCount, so very large counts go in chunks
			const uint32_t limit = std::max<uint32_t>(1, ctx_.properties.limits.maxDrawIndirectCount);
			for(uint32_t first = 0; first < n; first += limit) {
				uint32_t count = std::min(limit, n - first);
				vkCmdDrawIndexedIndirect(cmd, indirect_.buffer, (VkDeviceSize)first * sizeof(drawcalls::DrawIndexedIndirect),
					count, sizeof(drawcalls::DrawIndexedIndirect));
			}
			break;
		}
		}

		vkCmdEndRendering(cmd);
		vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, f.queries, 1);
		// Drivers cap how much one command buffer can hold (Mesa's anv runs out somewhere
		// between 750k and 1M push-constant draws). That is a limit of the device, not a bug, so
		// it is reported as unsupported for this size rather than as an error.
		if(VkResult end = vkEndCommandBuffer(cmd); end == VK_ERROR_OUT_OF_DEVICE_MEMORY || end == VK_ERROR_OUT_OF_HOST_MEMORY)
			throw Unsupported(std::format("driver cannot record {} {} draws in one command buffer (VkResult {})", n, cfg_.variant, (int)end));
		else if(end != VK_SUCCESS)
			fail(end, "vkEndCommandBuffer");

		VkCommandBufferSubmitInfo cmd_info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
		VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cmd_info};
		NAB_VK(vkQueueSubmit2(ctx_.queue, 1, &submit, f.fence));

		auto t1 = std::chrono::steady_clock::now();
		result.cpu_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
		f.pending = true;
		f.frame = index;
		return result;
	}

	std::vector<GpuSample> drain() override {
		std::vector<GpuSample> out;
		// Oldest first, so samples come back in frame order
		std::array<FrameSlot*, kFramesInFlight> order{};
		for(uint32_t i = 0; i < kFramesInFlight; ++i) order[i] = &frames_[i];
		std::sort(order.begin(), order.end(), [](auto* a, auto* b) { return a->frame < b->frame; });
		for(auto* f: order)
			if(f->pending) collect(*f, out);
		return out;
	}

	nab::Image readback() override {
		vkDeviceWaitIdle(ctx_.device);
		return ctx_.read_image(target_);
	}

private:
	enum class Variant { Push, BaseInstance, Indirect };

	struct FrameSlot {
		VkCommandPool pool = VK_NULL_HANDLE;
		VkCommandBuffer cmd = VK_NULL_HANDLE;
		VkFence fence = VK_NULL_HANDLE;
		VkQueryPool queries = VK_NULL_HANDLE;
		bool pending = false;
		uint64_t frame = 0;
	};

	void collect(FrameSlot& f, std::vector<GpuSample>& out) {
		NAB_VK(vkWaitForFences(ctx_.device, 1, &f.fence, VK_TRUE, UINT64_MAX));
		NAB_VK(vkResetFences(ctx_.device, 1, &f.fence));
		uint64_t ts[2];
		NAB_VK(vkGetQueryPoolResults(ctx_.device, f.queries, 0, 2, sizeof ts, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT));
		uint64_t ticks = ((ts[1] & ctx_.timestamp_mask) - (ts[0] & ctx_.timestamp_mask)) & ctx_.timestamp_mask;
		out.push_back({f.frame, (double)ticks * ctx_.timestamp_period_ns});
		f.pending = false;
	}

	void create_buffers() {
		auto vertices = drawcalls::make_vertices(cfg_);
		auto indices = drawcalls::make_indices();
		auto objects = drawcalls::make_objects(cfg_);
		vertices_ = ctx_.upload_buffer(vertices.data(), vertices.size() * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
		indices_ = ctx_.upload_buffer(indices.data(), indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
#if NAB_VK14
		objects_ = ctx_.upload_buffer(objects.data(), objects.size() * sizeof(drawcalls::Object), VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
		objects_address_ = ctx_.address(objects_);
#else
		objects_ = ctx_.upload_buffer(objects.data(), objects.size() * sizeof(drawcalls::Object), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
#endif
		if(variant_ == Variant::Indirect) {
			auto cmds = drawcalls::make_indirect(cfg_);
			indirect_ = ctx_.upload_buffer(cmds.data(), cmds.size() * sizeof(drawcalls::DrawIndexedIndirect), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
		}
	}

	void create_pipeline() {
#if NAB_VK14
		VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(VkDeviceAddress)};
		VkPipelineLayoutCreateInfo layout_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push,
		};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &layout_));
		VkShaderModule vs = variant_ == Variant::Push
			? ctx_.create_shader(drawcalls_vs_pointer, sizeof drawcalls_vs_pointer)
			: ctx_.create_shader(drawcalls_vs_instance_pointer, sizeof drawcalls_vs_instance_pointer);
#else
		VkDescriptorSetLayoutBinding binding{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
		};
		VkDescriptorSetLayoutCreateInfo set_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &binding};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &set_info, nullptr, &set_layout_));

		VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
		VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &pool_size};
		NAB_VK(vkCreateDescriptorPool(ctx_.device, &pool_info, nullptr, &descriptor_pool_));
		VkDescriptorSetAllocateInfo alloc{
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = descriptor_pool_,
			.descriptorSetCount = 1,
			.pSetLayouts = &set_layout_,
		};
		NAB_VK(vkAllocateDescriptorSets(ctx_.device, &alloc, &set_));
		VkDescriptorBufferInfo buffer_info{objects_.buffer, 0, VK_WHOLE_SIZE};
		VkWriteDescriptorSet write{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = set_,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &buffer_info,
		};
		vkUpdateDescriptorSets(ctx_.device, 1, &write, 0, nullptr);

		VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t)};
		VkPipelineLayoutCreateInfo layout_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &set_layout_,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push,
		};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &layout_));

		VkShaderModule vs = variant_ == Variant::Push
			? ctx_.create_shader(drawcalls_vs_push, sizeof drawcalls_vs_push)
			: ctx_.create_shader(drawcalls_vs_instance, sizeof drawcalls_vs_instance);
#endif
		VkShaderModule fs = ctx_.create_shader(drawcalls_fs, sizeof drawcalls_fs);
		VkPipelineShaderStageCreateInfo stages[2]{
			{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
			{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
		};

		VkVertexInputBindingDescription vertex_binding{0, 2 * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX};
		VkVertexInputAttributeDescription vertex_attribute{0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
		VkPipelineVertexInputStateCreateInfo vertex_input{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
			.vertexBindingDescriptionCount = 1,
			.pVertexBindingDescriptions = &vertex_binding,
			.vertexAttributeDescriptionCount = 1,
			.pVertexAttributeDescriptions = &vertex_attribute,
		};
		VkPipelineInputAssemblyStateCreateInfo input_assembly{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
			.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		};
		VkPipelineViewportStateCreateInfo viewport{.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
		VkPipelineRasterizationStateCreateInfo raster{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
			.polygonMode = VK_POLYGON_MODE_FILL,
			.cullMode = VK_CULL_MODE_NONE,
			.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
			.lineWidth = 1.0f,
		};
		VkPipelineMultisampleStateCreateInfo multisample{.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
		VkPipelineColorBlendAttachmentState blend_attachment{.colorWriteMask = 0xf};
		VkPipelineColorBlendStateCreateInfo blend{.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &blend_attachment};
		VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
		VkPipelineDynamicStateCreateInfo dynamic{.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dynamic_states};
		VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;
		VkPipelineRenderingCreateInfo rendering{.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &color_format};

		VkGraphicsPipelineCreateInfo info{
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.pNext = &rendering,
			.stageCount = 2,
			.pStages = stages,
			.pVertexInputState = &vertex_input,
			.pInputAssemblyState = &input_assembly,
			.pViewportState = &viewport,
			.pRasterizationState = &raster,
			.pMultisampleState = &multisample,
			.pColorBlendState = &blend,
			.pDynamicState = &dynamic,
			.layout = layout_,
		};
		NAB_VK(vkCreateGraphicsPipelines(ctx_.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline_));
		vkDestroyShaderModule(ctx_.device, vs, nullptr);
		vkDestroyShaderModule(ctx_.device, fs, nullptr);
	}

	void create_frames() {
		for(auto& f: frames_) {
			VkCommandPoolCreateInfo pool_info{
				.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
				.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
				.queueFamilyIndex = ctx_.queue_family,
			};
			NAB_VK(vkCreateCommandPool(ctx_.device, &pool_info, nullptr, &f.pool));
			VkCommandBufferAllocateInfo alloc{
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
				.commandPool = f.pool,
				.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
				.commandBufferCount = 1,
			};
			NAB_VK(vkAllocateCommandBuffers(ctx_.device, &alloc, &f.cmd));
			VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
			NAB_VK(vkCreateFence(ctx_.device, &fence_info, nullptr, &f.fence));
			VkQueryPoolCreateInfo query_info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
			NAB_VK(vkCreateQueryPool(ctx_.device, &query_info, nullptr, &f.queries));
		}
	}

	Context& ctx_;
	drawcalls::Config cfg_;
	Variant variant_ = Variant::Push;

	Buffer vertices_, indices_, objects_, indirect_;
	vk::Image target_;
	VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
	VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
	VkDescriptorSet set_ = VK_NULL_HANDLE;
	VkDeviceAddress objects_address_ = 0;
	VkPipelineLayout layout_ = VK_NULL_HANDLE;
	VkPipeline pipeline_ = VK_NULL_HANDLE;
	std::array<FrameSlot, kFramesInFlight> frames_{};
};

}  // namespace

std::unique_ptr<Test> create_drawcalls(Context& ctx, const Params& params) {
	return std::make_unique<Drawcalls>(ctx, params);
}

}  // namespace nab::vk
