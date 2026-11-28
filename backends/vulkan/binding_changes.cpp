// Raw Vulkan binding_changes: the drawcalls scene (push-constant object index) with a pipeline and/or
// texture switch per draw. Textures are bound the conventional way, a descriptor set per texture in
// set 1, rebound with vkCmdBindDescriptorSets; pipelines are one shader specialized per index,
// switched with vkCmdBindPipeline. Both are skipped when the draw uses what is already bound.
//
// nab-vulkan-1.4 (NAB_VK14) binds one set once: every texture in an array, and the sampler.
// Each draw pushes its object's buffer device address and its texture's index, so a texture switch
// binds nothing; pipeline switches are unchanged.

#include "frames.h"
#include "pipelines.h"
#include "tests.h"

#include <nab/tests/binding_changes.h>

#include <binding_changes_fs.h>
#include <binding_changes_fs_bindless.h>
#include <binding_changes_vs.h>
#include <binding_changes_vs_bindless.h>

#include <chrono>

namespace nab::vk {

namespace {

#if NAB_VK14
// Must match BindlessPush in shaders/binding_changes.slang
struct BindlessPush {
	VkDeviceAddress object;
	uint32_t texture;
};
#endif

class BindingChanges final : public Test {
public:
	BindingChanges(Context& ctx, const Params& params) : ctx_(ctx), cfg_(binding_changes::parse(params)), frames_(ctx) {
		const auto& g = cfg_.grid;
		auto vertices = drawcalls::make_vertices(g);
		auto indices = drawcalls::make_indices();
		auto objects = drawcalls::make_objects(g);
		vertices_ = ctx_.upload_buffer(vertices.data(), vertices.size() * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
		indices_ = ctx_.upload_buffer(indices.data(), indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
#if NAB_VK14
		objects_ = ctx_.upload_buffer(objects.data(), objects.size() * sizeof(drawcalls::Object), VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
		objects_address_ = ctx_.address(objects_);
#else
		objects_ = ctx_.upload_buffer(objects.data(), objects.size() * sizeof(drawcalls::Object), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
#endif
		for(uint32_t t = 0; t < cfg_.distinct; ++t) {
			auto image = ctx_.create_image(binding_changes::kTextureSize, binding_changes::kTextureSize, VK_FORMAT_R8G8B8A8_UNORM,
				VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
			ctx_.upload_image(image, binding_changes::make_texture(t).data(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			textures_.push_back(image);
		}
		sampler_ = ctx_.create_nearest_sampler();
		target_ = ctx_.create_render_target(g.width, g.height, VK_FORMAT_R8G8B8A8_UNORM);

#if NAB_VK14
		create_bindless();
#else
		VkDescriptorSetLayoutBinding object_binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT};
		VkDescriptorSetLayoutCreateInfo object_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &object_binding};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &object_info, nullptr, &layouts_[0]));
		VkDescriptorSetLayoutBinding texture_bindings[2]{
			{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
		};
		VkDescriptorSetLayoutCreateInfo texture_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = texture_bindings};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &texture_info, nullptr, &layouts_[1]));

		VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t)};
		VkPipelineLayoutCreateInfo layout_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 2, .pSetLayouts = layouts_,
			.pushConstantRangeCount = 1, .pPushConstantRanges = &push};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &layout_));

		VkDescriptorPoolSize sizes[3]{
			{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
			{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, cfg_.distinct},
			{VK_DESCRIPTOR_TYPE_SAMPLER, cfg_.distinct},
		};
		VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1 + cfg_.distinct, .poolSizeCount = 3, .pPoolSizes = sizes};
		NAB_VK(vkCreateDescriptorPool(ctx_.device, &pool_info, nullptr, &pool_));
		object_set_ = allocate(layouts_[0]);
		VkDescriptorBufferInfo object_buffer{objects_.buffer, 0, VK_WHOLE_SIZE};
		VkWriteDescriptorSet object_write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = object_set_, .dstBinding = 0, .descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &object_buffer};
		vkUpdateDescriptorSets(ctx_.device, 1, &object_write, 0, nullptr);
		for(auto& texture: textures_) {
			VkDescriptorSet set = allocate(layouts_[1]);
			VkDescriptorImageInfo image{.imageView = texture.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
			VkDescriptorImageInfo sampler{.sampler = sampler_};
			VkWriteDescriptorSet writes[2]{
				{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &image},
				{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = &sampler},
			};
			vkUpdateDescriptorSets(ctx_.device, 2, writes, 0, nullptr);
			texture_sets_.push_back(set);
		}
#endif

		for(uint32_t p = 0; p < cfg_.distinct; ++p)
#if NAB_VK14
			pipelines_.push_back(create_graphics_pipeline(ctx_, {.layout = layout_, .vs = NAB_SPIRV(binding_changes_vs_bindless),
				.fs = NAB_SPIRV(binding_changes_fs_bindless), .float2_vertices = true, .fs_specialization = &p}));
#else
			pipelines_.push_back(create_graphics_pipeline(ctx_, {.layout = layout_, .vs = NAB_SPIRV(binding_changes_vs),
				.fs = NAB_SPIRV(binding_changes_fs), .float2_vertices = true, .fs_specialization = &p}));
#endif
	}

	~BindingChanges() override {
		vkDeviceWaitIdle(ctx_.device);
		for(auto p: pipelines_) vkDestroyPipeline(ctx_.device, p, nullptr);
		vkDestroyPipelineLayout(ctx_.device, layout_, nullptr);
		vkDestroyDescriptorPool(ctx_.device, pool_, nullptr);
		for(auto l: layouts_) vkDestroyDescriptorSetLayout(ctx_.device, l, nullptr);
		vkDestroySampler(ctx_.device, sampler_, nullptr);
		for(auto& t: textures_) ctx_.destroy(t);
		ctx_.destroy(target_);
		ctx_.destroy(vertices_);
		ctx_.destroy(indices_);
		ctx_.destroy(objects_);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		VkCommandBuffer cmd = frames_.begin();
		image_barrier(cmd, target_.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		begin_rendering(cmd, target_.view, cfg_.grid.width, cfg_.grid.height, true);
		VkDeviceSize zero = 0;
		vkCmdBindVertexBuffers(cmd, 0, 1, &vertices_.buffer, &zero);
		vkCmdBindIndexBuffer(cmd, indices_.buffer, 0, VK_INDEX_TYPE_UINT32);
#if NAB_VK14
		uint32_t bound_pipeline = UINT32_MAX;
		for(uint32_t i = 0; i < cfg_.grid.draws; ++i) {
			const uint32_t p = binding_changes::pipeline_of(cfg_, i);
			if(p != bound_pipeline) {
				vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines_[p]);
				if(bound_pipeline == UINT32_MAX) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &bindless_set_, 0, nullptr);
				bound_pipeline = p;
			}
			const BindlessPush push{objects_address_ + i * sizeof(drawcalls::Object), binding_changes::texture_of(cfg_, i)};
			vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof push, &push);
			vkCmdDrawIndexed(cmd, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), 0);
		}
#else
		uint32_t bound_pipeline = UINT32_MAX, bound_texture = UINT32_MAX;
		for(uint32_t i = 0; i < cfg_.grid.draws; ++i) {
			uint32_t p = binding_changes::pipeline_of(cfg_, i), t = binding_changes::texture_of(cfg_, i);
			if(p != bound_pipeline) {
				vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines_[p]);
				if(bound_pipeline == UINT32_MAX) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &object_set_, 0, nullptr);
				bound_pipeline = p;
			}
			if(t != bound_texture) {
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 1, 1, &texture_sets_[t], 0, nullptr);
				bound_texture = t;
			}
			vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &i);
			vkCmdDrawIndexed(cmd, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), 0);
		}
#endif
		vkCmdEndRendering(cmd);
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override {
		vkDeviceWaitIdle(ctx_.device);
		return ctx_.read_image(target_);
	}

private:
#if NAB_VK14
	// Set 0: every texture (binding 0, an array) and the sampler (1); one push range both stages read
	void create_bindless() {
		VkDescriptorSetLayoutBinding bindings[2]{
			{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, cfg_.distinct, VK_SHADER_STAGE_FRAGMENT_BIT},
			{1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
		};
		VkDescriptorSetLayoutCreateInfo set_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bindings};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &set_info, nullptr, &layouts_[0]));
		VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(BindlessPush)};
		VkPipelineLayoutCreateInfo layout_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = layouts_,
			.pushConstantRangeCount = 1, .pPushConstantRanges = &push};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &layout_));

		VkDescriptorPoolSize sizes[2]{{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, cfg_.distinct}, {VK_DESCRIPTOR_TYPE_SAMPLER, 1}};
		VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = sizes};
		NAB_VK(vkCreateDescriptorPool(ctx_.device, &pool_info, nullptr, &pool_));
		bindless_set_ = allocate(layouts_[0]);
		std::vector<VkDescriptorImageInfo> images;
		for(auto& t: textures_) images.push_back({.imageView = t.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
		VkDescriptorImageInfo sampler{.sampler = sampler_};
		VkWriteDescriptorSet writes[2]{
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bindless_set_, .dstBinding = 0, .descriptorCount = cfg_.distinct,
				.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = images.data()},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bindless_set_, .dstBinding = 1, .descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = &sampler},
		};
		vkUpdateDescriptorSets(ctx_.device, 2, writes, 0, nullptr);
	}
#endif

	VkDescriptorSet allocate(VkDescriptorSetLayout layout) {
		VkDescriptorSetAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool_, .descriptorSetCount = 1, .pSetLayouts = &layout};
		VkDescriptorSet set;
		NAB_VK(vkAllocateDescriptorSets(ctx_.device, &alloc, &set));
		return set;
	}

	Context& ctx_;
	binding_changes::Config cfg_;
	Frames frames_;
	Buffer vertices_, indices_, objects_;
	std::vector<vk::Image> textures_;
	vk::Image target_;
	VkSampler sampler_ = VK_NULL_HANDLE;
	VkDescriptorSetLayout layouts_[2]{};
	VkPipelineLayout layout_ = VK_NULL_HANDLE;
	VkDescriptorPool pool_ = VK_NULL_HANDLE;
	VkDescriptorSet object_set_ = VK_NULL_HANDLE, bindless_set_ = VK_NULL_HANDLE;
	VkDeviceAddress objects_address_ = 0;
	std::vector<VkDescriptorSet> texture_sets_;
	std::vector<VkPipeline> pipelines_;
};

}  // namespace

std::unique_ptr<Test> create_binding_changes(Context& ctx, const Params& params) {
	return std::make_unique<BindingChanges>(ctx, params);
}

}  // namespace nab::vk
