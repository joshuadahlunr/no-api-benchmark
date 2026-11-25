// Raw Vulkan sponza (harness/include/nab/tests/sponza.h), written the way a small Vulkan renderer
// usually is: interleaved vertices through vertex input, one index buffer, a descriptor set per
// material (its three textures) in set 1, the frame's constants, shadow map and samplers in set 0,
// material constants as push constants, dynamic rendering, and mips made with vkCmdBlitImage.

#include "frames.h"
#include "pipelines.h"
#include "tests.h"

#include <nab/tests/sponza.h>

#include <sponza_fs_masked.h>
#include <sponza_fs_opaque.h>
#include <sponza_fs_shadow.h>
#include <sponza_vs.h>
#include <sponza_vs_shadow.h>

#include <chrono>
#include <cstring>

namespace nab::vk {

namespace {

constexpr VkFormat kColor = VK_FORMAT_R8G8B8A8_UNORM, kDepth = VK_FORMAT_D32_SFLOAT;

struct Target {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
	VkImageView view = VK_NULL_HANDLE;
};

struct PipelineDesc {
	Spirv vs, fs;
	bool full_vertex = true;  // all four attributes, or the position alone (the shadow pass)
};

class Sponza final : public Test {
public:
	Sponza(Context& ctx, const Params& params) : ctx_(ctx), cfg_(sponza::parse(params)), frames_(ctx) {
		auto scene = sponza::load();
		draws_ = scene.draws;
		opaque_ = scene.opaque_draws;
		materials_ = scene.materials;
		auto constants = sponza::frame_constants(scene, cfg_);

		vertices_ = ctx_.upload_buffer(scene.vertices.data(), scene.vertices.size() * sizeof(scene::Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
		indices_ = ctx_.upload_buffer(scene.indices.data(), scene.indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
		constants_ = ctx_.upload_buffer(&constants, sizeof constants, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		for(auto& t: scene.textures) textures_.push_back(upload_texture(t));

		shadow_color_ = create_target(sponza::kShadowSize, sponza::kShadowSize, kColor, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		shadow_depth_ = create_target(sponza::kShadowSize, sponza::kShadowSize, kDepth, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
		color_ = ctx_.create_render_target(cfg_.width, cfg_.height, kColor);
		depth_ = create_target(cfg_.width, cfg_.height, kDepth, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
		// Every target starts in the layout a frame leaves it in, so a frame's barriers are the same each time
		ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
			image_barrier(cmd, shadow_color_.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			depth_barrier(cmd, shadow_depth_.image);
			depth_barrier(cmd, depth_.image);
		});

		VkSamplerCreateInfo nearest{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
		NAB_VK(vkCreateSampler(ctx_.device, &nearest, nullptr, &shadow_sampler_));
		VkSamplerCreateInfo linear{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR, .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT, .maxLod = VK_LOD_CLAMP_NONE};
		NAB_VK(vkCreateSampler(ctx_.device, &linear, nullptr, &material_sampler_));

		const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
		VkDescriptorSetLayoutBinding frame_bindings[4]{
			{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, both},
			{1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{3, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
		};
		VkDescriptorSetLayoutCreateInfo frame_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = frame_bindings};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &frame_info, nullptr, &set_layouts_[0]));
		VkDescriptorSetLayoutBinding material_bindings[3]{
			{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
		};
		VkDescriptorSetLayoutCreateInfo material_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = material_bindings};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &material_info, nullptr, &set_layouts_[1]));
		VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(scene::Material)};
		VkPipelineLayoutCreateInfo layout_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 2, .pSetLayouts = set_layouts_,
			.pushConstantRangeCount = 1, .pPushConstantRanges = &push};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &layout_));

		const uint32_t sets = 1 + (uint32_t)materials_.size();
		VkDescriptorPoolSize sizes[3]{
			{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
			{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1 + 3 * (uint32_t)materials_.size()},
			{VK_DESCRIPTOR_TYPE_SAMPLER, 2},
		};
		VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = sets, .poolSizeCount = 3, .pPoolSizes = sizes};
		NAB_VK(vkCreateDescriptorPool(ctx_.device, &pool_info, nullptr, &pool_));

		frame_set_ = allocate(set_layouts_[0]);
		{
			VkDescriptorBufferInfo ubo{constants_.buffer, 0, VK_WHOLE_SIZE};
			VkDescriptorImageInfo shadow{.imageView = shadow_color_.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
			VkDescriptorImageInfo samplers[2]{{.sampler = shadow_sampler_}, {.sampler = material_sampler_}};
			VkWriteDescriptorSet writes[4]{
				{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = frame_set_, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ubo},
				{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = frame_set_, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &shadow},
				{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = frame_set_, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = &samplers[0]},
				{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = frame_set_, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = &samplers[1]},
			};
			vkUpdateDescriptorSets(ctx_.device, 4, writes, 0, nullptr);
		}
		for(auto& m: materials_) {
			VkDescriptorSet set = allocate(set_layouts_[1]);
			const uint32_t which[3] = {m.base_color_texture, m.normal_texture, m.metal_rough_texture};
			VkDescriptorImageInfo images[3];
			VkWriteDescriptorSet writes[3];
			for(uint32_t k = 0; k < 3; ++k) {
				images[k] = {.imageView = textures_[which[k]].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
				writes[k] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = k, .descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &images[k]};
			}
			vkUpdateDescriptorSets(ctx_.device, 3, writes, 0, nullptr);
			material_sets_.push_back(set);
		}

		shadow_pipeline_ = create_pipeline({NAB_SPIRV(sponza_vs_shadow), NAB_SPIRV(sponza_fs_shadow), false});
		opaque_pipeline_ = create_pipeline({NAB_SPIRV(sponza_vs), NAB_SPIRV(sponza_fs_opaque), true});
		masked_pipeline_ = create_pipeline({NAB_SPIRV(sponza_vs), NAB_SPIRV(sponza_fs_masked), true});
	}

	~Sponza() override {
		vkDeviceWaitIdle(ctx_.device);
		for(auto p: {shadow_pipeline_, opaque_pipeline_, masked_pipeline_}) vkDestroyPipeline(ctx_.device, p, nullptr);
		vkDestroyPipelineLayout(ctx_.device, layout_, nullptr);
		vkDestroyDescriptorPool(ctx_.device, pool_, nullptr);
		for(auto l: set_layouts_) vkDestroyDescriptorSetLayout(ctx_.device, l, nullptr);
		vkDestroySampler(ctx_.device, shadow_sampler_, nullptr);
		vkDestroySampler(ctx_.device, material_sampler_, nullptr);
		for(auto& t: textures_) destroy(t);
		destroy(shadow_color_);
		destroy(shadow_depth_);
		destroy(depth_);
		ctx_.destroy(color_);
		ctx_.destroy(vertices_);
		ctx_.destroy(indices_);
		ctx_.destroy(constants_);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		VkCommandBuffer cmd = frames_.begin();
		VkDeviceSize zero = 0;
		// Both depth buffers are cleared and rewritten by every pass that uses them: order that after
		// the previous use (the frame before)
		VkMemoryBarrier2 depth_reuse{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
			.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
		VkDependencyInfo depth_dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &depth_reuse};
		vkCmdPipelineBarrier2(cmd, &depth_dep);

		// Shadow pass
		image_barrier(cmd, shadow_color_.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		begin(cmd, shadow_color_.view, shadow_depth_.view, sponza::kShadowSize, sponza::kShadowSize, {1, 1, 1, 1});
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline_);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &frame_set_, 0, nullptr);
		vkCmdBindVertexBuffers(cmd, 0, 1, &vertices_.buffer, &zero);
		vkCmdBindIndexBuffer(cmd, indices_.buffer, 0, VK_INDEX_TYPE_UINT32);
		for(const auto& d: draws_) vkCmdDrawIndexed(cmd, d.index_count, 1, d.first_index, d.vertex_offset, 0);
		vkCmdEndRendering(cmd);
		image_barrier(cmd, shadow_color_.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

		// Main pass: opaque draws, then the alpha-masked ones
		image_barrier(cmd, color_.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		begin(cmd, color_.view, depth_.view, cfg_.width, cfg_.height, {0.5f, 0.6f, 0.75f, 1});
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaque_pipeline_);
		uint32_t bound = UINT32_MAX;
		for(uint32_t i = 0; i < draws_.size(); ++i) {
			const auto& d = draws_[i];
			if(i == opaque_) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, masked_pipeline_);
			if(d.material != bound) {
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 1, 1, &material_sets_[d.material], 0, nullptr);
				vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(scene::Material), &materials_[d.material]);
				bound = d.material;
			}
			vkCmdDrawIndexed(cmd, d.index_count, 1, d.first_index, d.vertex_offset, 0);
		}
		vkCmdEndRendering(cmd);
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override {
		vkDeviceWaitIdle(ctx_.device);
		return ctx_.read_image(color_);
	}

private:
	Target create_target(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage, uint32_t mips = 1) {
		Target t;
		VkImageCreateInfo info{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = format,
			.extent = {width, height, 1}, .mipLevels = mips, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
			.tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
		VmaAllocationCreateInfo alloc{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
		NAB_VK(vmaCreateImage(ctx_.allocator, &info, &alloc, &t.image, &t.allocation, nullptr));
		VkImageViewCreateInfo view{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t.image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
			.subresourceRange = {format == kDepth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}};
		NAB_VK(vkCreateImageView(ctx_.device, &view, nullptr, &t.view));
		return t;
	}

	void destroy(Target& t) {
		vkDestroyImageView(ctx_.device, t.view, nullptr);
		vmaDestroyImage(ctx_.allocator, t.image, t.allocation);
		t = {};
	}

	// Mip 0 through a staging copy, then each level blitted from the one above
	Target upload_texture(const scene::Texture& tex) {
		const uint32_t mips = scene::mip_count(tex.width, tex.height);
		Target t = create_target(tex.width, tex.height, kColor,
			VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, mips);
		Buffer staging = ctx_.staging_buffer(tex.rgba.size());
		std::memcpy(staging.mapped, tex.rgba.data(), tex.rgba.size());
		NAB_VK(vmaFlushAllocation(ctx_.allocator, staging.allocation, 0, VK_WHOLE_SIZE));
		ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
			auto barrier = [&](uint32_t mip, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
				VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access) {
				VkImageMemoryBarrier2 b{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = src, .srcAccessMask = src_access,
					.dstStageMask = dst, .dstAccessMask = dst_access, .oldLayout = from, .newLayout = to, .image = t.image,
					.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 1}};
				VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
				vkCmdPipelineBarrier2(cmd, &dep);
			};
			for(uint32_t m = 0; m < mips; ++m)
				barrier(m, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
			VkBufferImageCopy copy{.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {tex.width, tex.height, 1}};
			vkCmdCopyBufferToImage(cmd, staging.buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
			for(uint32_t m = 1; m < mips; ++m) {
				barrier(m - 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
					VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
				const int32_t sw = (int32_t)std::max(1u, tex.width >> (m - 1)), sh = (int32_t)std::max(1u, tex.height >> (m - 1));
				VkImageBlit blit{
					.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1},
					.srcOffsets = {{0, 0, 0}, {sw, sh, 1}},
					.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1},
					.dstOffsets = {{0, 0, 0}, {std::max(1, sw / 2), std::max(1, sh / 2), 1}},
				};
				vkCmdBlitImage(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
			}
			for(uint32_t m = 0; m < mips; ++m)
				barrier(m, m + 1 < mips ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		});
		ctx_.destroy(staging);
		return t;
	}

	static void depth_barrier(VkCommandBuffer cmd, VkImage image) {
		VkImageMemoryBarrier2 b{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
			.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
			.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, .image = image,
			.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
		VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
		vkCmdPipelineBarrier2(cmd, &dep);
	}

	// Dynamic rendering into a color and a depth attachment, both cleared. The depth buffers stay in
	// DEPTH_ATTACHMENT_OPTIMAL; frame() orders each frame's depth writes after the last frame's.
	static void begin(VkCommandBuffer cmd, VkImageView color, VkImageView depth, uint32_t width, uint32_t height, VkClearColorValue clear) {
		VkRenderingAttachmentInfo c{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = color,
			.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE, .clearValue = {.color = clear}};
		VkRenderingAttachmentInfo d{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = depth,
			.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .clearValue = {.depthStencil = {1.0f, 0}}};
		VkRenderingInfo info{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {width, height}}, .layerCount = 1,
			.colorAttachmentCount = 1, .pColorAttachments = &c, .pDepthAttachment = &d};
		vkCmdBeginRendering(cmd, &info);
		VkViewport viewport{0, 0, (float)width, (float)height, 0, 1};
		VkRect2D scissor{{0, 0}, {width, height}};
		vkCmdSetViewport(cmd, 0, 1, &viewport);
		vkCmdSetScissor(cmd, 0, 1, &scissor);
	}

	VkPipeline create_pipeline(const PipelineDesc& p) {
		VkShaderModule vs = ctx_.create_shader(p.vs.data, p.vs.size);
		VkShaderModule fs = ctx_.create_shader(p.fs.data, p.fs.size);
		VkPipelineShaderStageCreateInfo stages[2]{
			{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
			{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
		};
		VkVertexInputBindingDescription binding{0, sizeof(scene::Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
		VkVertexInputAttributeDescription attributes[4]{
			{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(scene::Vertex, position)},
			{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(scene::Vertex, normal)},
			{2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(scene::Vertex, tangent)},
			{3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(scene::Vertex, uv)},
		};
		VkPipelineVertexInputStateCreateInfo vertex_input{.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
			.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
			.vertexAttributeDescriptionCount = p.full_vertex ? 4u : 1u, .pVertexAttributeDescriptions = attributes};
		VkPipelineInputAssemblyStateCreateInfo input_assembly{.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
		VkPipelineViewportStateCreateInfo viewport{.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
		VkPipelineRasterizationStateCreateInfo raster{.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL,
			.cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f};
		VkPipelineMultisampleStateCreateInfo multisample{.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
		VkPipelineDepthStencilStateCreateInfo depth{.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
			.depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS};
		VkPipelineColorBlendAttachmentState blend_attachment{.colorWriteMask = 0xf};
		VkPipelineColorBlendStateCreateInfo blend{.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &blend_attachment};
		VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
		VkPipelineDynamicStateCreateInfo dynamic{.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dynamic_states};
		VkPipelineRenderingCreateInfo rendering{.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1,
			.pColorAttachmentFormats = &kColor, .depthAttachmentFormat = kDepth};
		VkGraphicsPipelineCreateInfo info{.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rendering, .stageCount = 2, .pStages = stages,
			.pVertexInputState = &vertex_input, .pInputAssemblyState = &input_assembly, .pViewportState = &viewport,
			.pRasterizationState = &raster, .pMultisampleState = &multisample, .pDepthStencilState = &depth,
			.pColorBlendState = &blend, .pDynamicState = &dynamic, .layout = layout_};
		VkPipeline pipeline = VK_NULL_HANDLE;
		VkResult r = vkCreateGraphicsPipelines(ctx_.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
		vkDestroyShaderModule(ctx_.device, vs, nullptr);
		vkDestroyShaderModule(ctx_.device, fs, nullptr);
		if(r != VK_SUCCESS) fail(r, "vkCreateGraphicsPipelines");
		return pipeline;
	}

	VkDescriptorSet allocate(VkDescriptorSetLayout layout) {
		VkDescriptorSetAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool_, .descriptorSetCount = 1, .pSetLayouts = &layout};
		VkDescriptorSet set;
		NAB_VK(vkAllocateDescriptorSets(ctx_.device, &alloc, &set));
		return set;
	}

	Context& ctx_;
	sponza::Config cfg_;
	Frames frames_;
	std::vector<scene::Draw> draws_;
	uint32_t opaque_ = 0;
	std::vector<scene::Material> materials_;
	Buffer vertices_, indices_, constants_;
	std::vector<Target> textures_;
	Target shadow_color_, shadow_depth_, depth_;
	vk::Image color_;
	VkSampler shadow_sampler_ = VK_NULL_HANDLE, material_sampler_ = VK_NULL_HANDLE;
	VkDescriptorSetLayout set_layouts_[2]{};
	VkPipelineLayout layout_ = VK_NULL_HANDLE;
	VkDescriptorPool pool_ = VK_NULL_HANDLE;
	VkDescriptorSet frame_set_ = VK_NULL_HANDLE;
	std::vector<VkDescriptorSet> material_sets_;
	VkPipeline shadow_pipeline_ = VK_NULL_HANDLE, opaque_pipeline_ = VK_NULL_HANDLE, masked_pipeline_ = VK_NULL_HANDLE;
};

}  // namespace

std::unique_ptr<Test> create_sponza(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params); }

}  // namespace nab::vk
