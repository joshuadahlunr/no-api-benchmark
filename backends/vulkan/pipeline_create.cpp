// Raw Vulkan pipeline_create: vkCreate*Pipelines from precompiled SPIR-V with ctx_.pipeline_cache
// (and inline VkShaderModuleCreateInfo via maintenance5 on nab-vulkan-1.4), then destroy, per
// frame. A cold frame's specialization constant is new so the cache misses; a warm frame hits
// ctx_.pipeline_cache on every driver.

#include "pipelines.h"
#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/pipeline_create.h>

#include <pipeline_create_cs.h>
#include <pipeline_create_fs.h>
#include <pipeline_create_vs.h>

#include <chrono>

namespace nab::vk {

namespace {

class PipelineCreate final : public Test {
public:
	PipelineCreate(Context& ctx, const Params& params) : ctx_(ctx), cfg_(pipeline_create::parse(params)) {
		VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
		VkDescriptorSetLayoutCreateInfo set_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = cfg_.graphics ? 0u : 1u, .pBindings = &binding};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &set_info, nullptr, &set_layout_));
		VkPipelineLayoutCreateInfo layout_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout_};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &layout_));
	}

	~PipelineCreate() override {
		vkDeviceWaitIdle(ctx_.device);
		vkDestroyPipelineLayout(ctx_.device, layout_, nullptr);
		vkDestroyDescriptorSetLayout(ctx_.device, set_layout_, nullptr);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		uint32_t salt = pipeline_create::salt(cfg_, index);
		auto t0 = std::chrono::steady_clock::now();
		VkPipeline pipeline = create(salt);
		vkDestroyPipeline(ctx_.device, pipeline, nullptr);
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		VkPipeline pipeline = create(0);
		nab::Image out;
		if(cfg_.graphics) {
			const uint32_t edge = pipeline_create::kGraphicsEdge;
			auto target = ctx_.create_render_target(edge, edge, VK_FORMAT_R8G8B8A8_UNORM);
			ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
				image_barrier(cmd, target.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
				begin_rendering(cmd, target.view, edge, edge, true);
				vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
				vkCmdDraw(cmd, 3, 1, 0, 0);
				vkCmdEndRendering(cmd);
			});
			out = ctx_.read_image(target);
			ctx_.destroy(target);
		} else {
			auto buffer = ctx_.device_buffer(pipeline_create::kComputeWords * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
			VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
			VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &size};
			VkDescriptorPool pool;
			NAB_VK(vkCreateDescriptorPool(ctx_.device, &pool_info, nullptr, &pool));
			VkDescriptorSetAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &set_layout_};
			VkDescriptorSet set;
			NAB_VK(vkAllocateDescriptorSets(ctx_.device, &alloc, &set));
			VkDescriptorBufferInfo info{buffer.buffer, 0, VK_WHOLE_SIZE};
			VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 0, .descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &info};
			vkUpdateDescriptorSets(ctx_.device, 1, &write, 0, nullptr);
			ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
				vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
				vkCmdDispatch(cmd, 1, 1, 1);
			});
			auto bytes = ctx_.read_buffer(buffer, pipeline_create::kComputeWords * 4);
			out = words_image(bytes.data(), bytes.size());
			vkDestroyDescriptorPool(ctx_.device, pool, nullptr);
			ctx_.destroy(buffer);
		}
		vkDestroyPipeline(ctx_.device, pipeline, nullptr);
		return out;
	}

private:
	VkPipeline create(uint32_t salt) {
		if(cfg_.graphics)
			return create_graphics_pipeline(ctx_, {.layout = layout_, .vs = NAB_SPIRV(pipeline_create_vs), .fs = NAB_SPIRV(pipeline_create_fs), .fs_specialization = &salt});
		return ctx_.create_compute_pipeline(layout_, pipeline_create_cs, sizeof pipeline_create_cs, &salt);
	}

	Context& ctx_;
	pipeline_create::Config cfg_;
	VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
	VkPipelineLayout layout_ = VK_NULL_HANDLE;
};

}  // namespace

std::unique_ptr<Test> create_pipeline_create(Context& ctx, const Params& params) {
	return std::make_unique<PipelineCreate>(ctx, params);
}

}  // namespace nab::vk
