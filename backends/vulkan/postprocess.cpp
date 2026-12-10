// Raw Vulkan postprocess: a render pass per pass into one of two targets, the other bound as a sampled
// image through its own descriptor set, with the layout transitions between passes that Vulkan's
// image layouts require (COLOR_ATTACHMENT <-> SHADER_READ_ONLY).

#include "frames.h"
#include "pipelines.h"
#include "tests.h"

#include <nab/tests/postprocess.h>

#include <postprocess_fs_pattern.h>
#include <postprocess_fs_step.h>
#include <postprocess_vs.h>

#include <chrono>

namespace nab::vk {

namespace {

class Postprocess final : public Test {
public:
	Postprocess(Context& ctx, const Params& params) : ctx_(ctx), cfg_(postprocess::parse(params)), frames_(ctx) {
		for(auto& t: targets_)
			t = ctx_.create_image(cfg_.width, cfg_.height, VK_FORMAT_R8G8B8A8_UNORM,
				VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
		sampler_ = ctx_.create_nearest_sampler();

		VkDescriptorSetLayoutBinding bindings[2]{
			{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &sampler_},
		};
		VkDescriptorSetLayoutCreateInfo set_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bindings};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &set_info, nullptr, &set_layout_));
		VkPipelineLayoutCreateInfo layout_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout_};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &layout_));

		VkDescriptorPoolSize sizes[2]{{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2}, {VK_DESCRIPTOR_TYPE_SAMPLER, 2}};
		VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 2, .pPoolSizes = sizes};
		NAB_VK(vkCreateDescriptorPool(ctx_.device, &pool_info, nullptr, &pool_));
		for(uint32_t i = 0; i < 2; ++i) {
			VkDescriptorSetAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool_, .descriptorSetCount = 1, .pSetLayouts = &set_layout_};
			NAB_VK(vkAllocateDescriptorSets(ctx_.device, &alloc, &sets_[i]));
			VkDescriptorImageInfo image{.imageView = targets_[i].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
			VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets_[i], .dstBinding = 0, .descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &image};
			vkUpdateDescriptorSets(ctx_.device, 1, &write, 0, nullptr);
		}
		pattern_ = create_graphics_pipeline(ctx_, {.layout = layout_, .vs = NAB_SPIRV(postprocess_vs), .fs = NAB_SPIRV(postprocess_fs_pattern)});
		step_ = create_graphics_pipeline(ctx_, {.layout = layout_, .vs = NAB_SPIRV(postprocess_vs), .fs = NAB_SPIRV(postprocess_fs_step)});
	}

	~Postprocess() override {
		vkDeviceWaitIdle(ctx_.device);
		vkDestroyPipeline(ctx_.device, pattern_, nullptr);
		vkDestroyPipeline(ctx_.device, step_, nullptr);
		vkDestroyPipelineLayout(ctx_.device, layout_, nullptr);
		vkDestroyDescriptorPool(ctx_.device, pool_, nullptr);
		vkDestroyDescriptorSetLayout(ctx_.device, set_layout_, nullptr);
		vkDestroySampler(ctx_.device, sampler_, nullptr);
		for(auto& t: targets_) ctx_.destroy(t);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		VkCommandBuffer cmd = frames_.begin();
		for(uint32_t p = 0; p < cfg_.passes; ++p) {
			const uint32_t dst = p % 2, src = 1 - dst;
			// For p < 2, targets_[dst] may still carry a previous frame's color write; from p >= 2 on,
			// its last use was sampling in pass p - 1 so an execution-only WAR barrier suffices.
			const VkPipelineStageFlags2 dst_src_stage = p < 2
				? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)
				: VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
			const VkAccessFlags2 dst_src_access = p < 2 ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT : VK_ACCESS_2_NONE;
			VkImageMemoryBarrier2 barriers[2]{
				make_image_barrier(targets_[dst].image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					dst_src_stage, dst_src_access,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
				make_image_barrier(targets_[src].image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
			};
			image_barriers(cmd, {barriers, p > 0 ? 2u : 1u});
			begin_rendering(cmd, targets_[dst].view, cfg_.width, cfg_.height, false);
			if(p == 0) {
				vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pattern_);
			} else {
				if(p == 1) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, step_);
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &sets_[src], 0, nullptr);
			}
			vkCmdDraw(cmd, 3, 1, 0, 0);
			vkCmdEndRendering(cmd);
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override {
		vkDeviceWaitIdle(ctx_.device);
		return ctx_.read_image(targets_[postprocess::final_target(cfg_)], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	}

private:
	Context& ctx_;
	postprocess::Config cfg_;
	Frames frames_;
	vk::Image targets_[2];
	VkSampler sampler_ = VK_NULL_HANDLE;
	VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
	VkPipelineLayout layout_ = VK_NULL_HANDLE;
	VkDescriptorPool pool_ = VK_NULL_HANDLE;
	VkDescriptorSet sets_[2]{};
	VkPipeline pattern_ = VK_NULL_HANDLE, step_ = VK_NULL_HANDLE;
};

}  // namespace

std::unique_ptr<Test> create_postprocess(Context& ctx, const Params& params) {
	return std::make_unique<Postprocess>(ctx, params);
}

}  // namespace nab::vk
