// Raw Vulkan sponza (harness/include/nab/tests/sponza.h), written the way a small Vulkan renderer
// usually is: interleaved vertices through vertex input, one index buffer, a descriptor set per
// material (its three textures) in set 1, the frame's constants, shadow map and samplers in set 0,
// material constants as push constants, dynamic rendering, and mips made with vkCmdBlitImage
// (Bistro's compressed textures come with theirs, each level copied in).
//
// Bistro's gpu variant (nab/tests/bistro.h, shaders/bistro.slang) goes GPU driven the usual Vulkan
// way: a compute shader writes the arguments, vkCmdDrawIndexedIndirect draws each array in one call
// (multiDrawIndirect, drawIndirectFirstInstance), and descriptor indexing replaces the per-material
// sets: one set holds every texture, the materials and the draws' materials in storage buffers.
//
// nab-vulkan-1.4 (NAB_VK14) does the same for the per-draw paths (sponza, bistro's cpu
// variant): every material texture is an array in the frame's set 0 (binding 5), bound once, and a
// material change is its push constants alone, whose texture indices pick from the array. There is no
// set 1. The passes after the main one keep a set per pass: they bind once each, not per draw.

#include "frames.h"
#include "pipelines.h"
#include "tests.h"

#include <nab/tests/bistro.h>
#include <nab/tests/sponza.h>

#include <bistro_cs_cull.h>
#include <bistro_fs_masked.h>
#include <bistro_fs_opaque.h>
#include <bistro_vs.h>
#include <post_fs_bloom_down.h>
#include <post_fs_bloom_up.h>
#include <post_fs_composite.h>
#include <post_fs_gtao.h>
#include <post_vs.h>
#include <sponza_fs_masked.h>
#include <sponza_fs_masked_bindless.h>
#include <sponza_fs_opaque_bindless.h>
#include <sponza_fs_sky.h>
#include <sponza_vs_fullscreen.h>
#include <sponza_fs_opaque.h>
#include <sponza_fs_shadow.h>
#include <sponza_vs.h>
#include <sponza_vs_shadow.h>

#include <chrono>
#include <cstring>
#include <array>
#include <initializer_list>
#include <span>
#include <utility>
#include <format>

namespace nab::vk {

namespace {

constexpr VkFormat kColor = VK_FORMAT_R8G8B8A8_UNORM, kDepth = VK_FORMAT_D32_SFLOAT, kHdr = VK_FORMAT_R16G16B16A16_SFLOAT;

struct Target {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
	VkImageView view = VK_NULL_HANDLE;
};

enum class DepthMode { write, sky, none };  // tested and written (less), tested only (less or equal, for the sky at depth 1), or no depth buffer

struct PipelineDesc {
	Spirv vs, fs;
	uint32_t attributes = 4;  // all four, the position alone (the shadow pass), or none (a fullscreen triangle)
	VkPipelineLayout layout = VK_NULL_HANDLE;  // sponza's when null
	VkFormat color = kHdr;
	DepthMode depth = DepthMode::write;
	uint32_t samples = 1;
	uint32_t colors = 1;  // targets, all of `color`: the main pass has two (radiance, ambient and depth)
};

constexpr uint32_t kBloomLevels = 6;

#if NAB_VK14
constexpr bool kBindless = true;
#else
constexpr bool kBindless = false;
#endif

// A fullscreen pass after the main one (shaders/scene_post.slang): what it runs, reads and writes
struct PostPass {
	VkPipeline pipeline = VK_NULL_HANDLE;
	VkDescriptorSet set = VK_NULL_HANDLE;
	VkImage image = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	uint32_t width = 0, height = 0;
	float params[4]{};
	bool final = false;  // the image read back, left as a color attachment
};

class Sponza final : public Test {
public:
	Sponza(Context& ctx, const Params& params, sponza::RasterScene which) : ctx_(ctx), cfg_(sponza::parse(params, which)), frames_(ctx) {
		gpu_driven_ = which == sponza::RasterScene::bistro && bistro::parse_variant(params) == bistro::Variant::gpu;
		cpu_culled_ = which == sponza::RasterScene::bistro && !gpu_driven_;
		if(gpu_driven_ && !ctx_.features.multiDrawIndirect) throw Unsupported("device lacks multiDrawIndirect");
		if(gpu_driven_ && !ctx_.features.drawIndirectFirstInstance) throw Unsupported("device lacks drawIndirectFirstInstance");
		auto [scene, constants, sky] = sponza::load(which, cfg_);
		draws_ = scene.draws;
		opaque_ = scene.opaque_draws;
		materials_ = scene.materials;
		frame_constants_ = constants;
		for(uint32_t i = 0; i < draws_.size(); ++i) shadow_list_.push_back(i), main_list_.push_back(i);

		vertices_ = ctx_.upload_buffer(scene.vertices.data(), scene.vertices.size() * sizeof(scene::Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
		indices_ = ctx_.upload_buffer(scene.indices.data(), scene.indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
		constants_ = ctx_.upload_buffer(&constants, sizeof constants, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		upload_textures(scene.textures, sky);

		shadow_color_ = create_target(cfg_.shadow_size, cfg_.shadow_size, kColor, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		shadow_depth_ = create_target(cfg_.shadow_size, cfg_.shadow_size, kDepth, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
		color_ = ctx_.create_render_target(cfg_.width, cfg_.height, kColor);
		depth_ = create_target(cfg_.width, cfg_.height, kDepth, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 1, cfg_.samples);
		if(cfg_.samples > 1) {  // at 1x the main pass renders straight into hdr_ and ambient_
			hdr_msaa_ = create_target(cfg_.width, cfg_.height, kHdr, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 1, cfg_.samples);
			ambient_msaa_ = create_target(cfg_.width, cfg_.height, kHdr, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 1, cfg_.samples);
		}
		const VkImageUsageFlags post_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
		hdr_ = create_target(cfg_.width, cfg_.height, kHdr, post_usage);
		ambient_ = create_target(cfg_.width, cfg_.height, kHdr, post_usage);
		ao_ = create_target(cfg_.width, cfg_.height, kColor, post_usage);
		for(uint32_t i = 0; i < kBloomLevels; ++i) {
			bloom_size_[i] = {std::max(cfg_.width >> (i + 1), 1u), std::max(cfg_.height >> (i + 1), 1u)};
			bloom_down_[i] = create_target(bloom_size_[i][0], bloom_size_[i][1], kHdr, post_usage);
			if(i + 1 < kBloomLevels) bloom_up_[i] = create_target(bloom_size_[i][0], bloom_size_[i][1], kHdr, post_usage);
		}
		// Every target starts in the layout a frame leaves it in, so a frame's barriers are the same each time
		ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
			std::vector<VkImageMemoryBarrier2> barriers;
			auto add_sampled = [&](VkImage image) {
				barriers.push_back(make_image_barrier(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT));
			};
			for(VkImage image: {shadow_color_.image, hdr_.image, ambient_.image, ao_.image}) add_sampled(image);
			for(uint32_t i = 0; i < kBloomLevels; ++i) {
				add_sampled(bloom_down_[i].image);
				if(i + 1 < kBloomLevels) add_sampled(bloom_up_[i].image);
			}
			for(VkImage image: {shadow_depth_.image, depth_.image})
				barriers.push_back(make_image_barrier(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
					VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
					VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
					VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
					VK_IMAGE_ASPECT_DEPTH_BIT));
			image_barriers(cmd, barriers);
		});

		VkSamplerCreateInfo nearest{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
		NAB_VK(vkCreateSampler(ctx_.device, &nearest, nullptr, &shadow_sampler_));
		VkSamplerCreateInfo linear{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR, .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.anisotropyEnable = ctx_.features.samplerAnisotropy ? VK_TRUE : VK_FALSE,
			.maxAnisotropy = ctx_.features.samplerAnisotropy ? std::min((float)sponza::kMaxAnisotropy, ctx_.properties.limits.maxSamplerAnisotropy) : 1.0f,
			.maxLod = VK_LOD_CLAMP_NONE};
		NAB_VK(vkCreateSampler(ctx_.device, &linear, nullptr, &material_sampler_));

		const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
		const uint32_t texture_count = (uint32_t)textures_.size();
		VkDescriptorSetLayoutBinding frame_bindings[6]{
			{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, both},
			{1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &shadow_sampler_},
			{3, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &material_sampler_},
			{4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, texture_count, VK_SHADER_STAGE_FRAGMENT_BIT},  // NAB_VK14 only
		};
		VkDescriptorSetLayoutCreateInfo frame_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = kBindless ? 6u : 5u,
			.pBindings = frame_bindings};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &frame_info, nullptr, &set_layouts_[0]));
		if(!kBindless) {
			VkDescriptorSetLayoutBinding material_bindings[4]{
				{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
				{1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
				{2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
				{3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			};
			VkDescriptorSetLayoutCreateInfo material_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = material_bindings};
			NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &material_info, nullptr, &set_layouts_[1]));
		}
		VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(scene::Material)};
		VkPipelineLayoutCreateInfo layout_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = kBindless ? 1u : 2u, .pSetLayouts = set_layouts_,
			.pushConstantRangeCount = 1, .pPushConstantRanges = &push};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &layout_));
		VkSamplerCreateInfo clamped{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
		NAB_VK(vkCreateSampler(ctx_.device, &clamped, nullptr, &post_sampler_));
		// The passes after the main one: the constants, four textures, a linear clamped sampler; parameters as push constants
		VkDescriptorSetLayoutBinding post_bindings[6]{
			{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{5, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &post_sampler_},
		};
		VkDescriptorSetLayoutCreateInfo post_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = post_bindings};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &post_info, nullptr, &post_set_layout_));
		VkPushConstantRange post_push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4 * sizeof(float)};
		VkPipelineLayoutCreateInfo post_layout_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &post_set_layout_,
			.pushConstantRangeCount = 1, .pPushConstantRanges = &post_push};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &post_layout_info, nullptr, &post_layout_));

		constexpr uint32_t kPostPasses = 2 + 2 * kBloomLevels;  // GTAO, the bloom down and up chains, the composite
		const uint32_t material_sets = kBindless ? 0 : (uint32_t)materials_.size();
		const uint32_t sets = 1 + kPostPasses + material_sets;
		VkDescriptorPoolSize sizes[3]{
			{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 + kPostPasses},
			{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 + 4 * kPostPasses + 4 * material_sets + (kBindless ? texture_count : 0)},
			{VK_DESCRIPTOR_TYPE_SAMPLER, 2 + kPostPasses},
		};
		VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = sets, .poolSizeCount = 3, .pPoolSizes = sizes};
		NAB_VK(vkCreateDescriptorPool(ctx_.device, &pool_info, nullptr, &pool_));

		frame_set_ = allocate(set_layouts_[0]);
		{
			VkDescriptorBufferInfo ubo{constants_.buffer, 0, VK_WHOLE_SIZE};
			VkDescriptorImageInfo shadow{.imageView = shadow_color_.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
			VkDescriptorImageInfo sky_image{.imageView = sky_.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
			VkWriteDescriptorSet writes[3]{
				{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = frame_set_, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ubo},
				{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = frame_set_, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &shadow},
				{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = frame_set_, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &sky_image},
			};
			vkUpdateDescriptorSets(ctx_.device, 3, writes, 0, nullptr);
		}
		if(kBindless) {
			std::vector<VkDescriptorImageInfo> images;
			for(auto& t: textures_) images.push_back({.imageView = t.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
			VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = frame_set_, .dstBinding = 5, .descriptorCount = texture_count,
				.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = images.data()};
			vkUpdateDescriptorSets(ctx_.device, 1, &write, 0, nullptr);
		}
		for(auto& m: kBindless ? std::span<const scene::Material>() : std::span<const scene::Material>(materials_)) {
			VkDescriptorSet set = allocate(set_layouts_[1]);
			const uint32_t which[4] = {m.base_color_texture, m.normal_texture, m.metal_rough_texture, m.emissive_texture};
			VkDescriptorImageInfo images[4];
			VkWriteDescriptorSet writes[4];
			for(uint32_t k = 0; k < 4; ++k) {
				images[k] = {.imageView = textures_[which[k]].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
				writes[k] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = k, .descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &images[k]};
			}
			vkUpdateDescriptorSets(ctx_.device, 4, writes, 0, nullptr);
			material_sets_.push_back(set);
		}

		shadow_pipeline_ = create_pipeline({NAB_SPIRV(sponza_vs_shadow), NAB_SPIRV(sponza_fs_shadow), 1, VK_NULL_HANDLE, kColor});
		opaque_pipeline_ = create_pipeline({NAB_SPIRV(sponza_vs), kBindless ? NAB_SPIRV(sponza_fs_opaque_bindless) : NAB_SPIRV(sponza_fs_opaque), 4,
			VK_NULL_HANDLE, kHdr, DepthMode::write, cfg_.samples, 2});
		masked_pipeline_ = create_pipeline({NAB_SPIRV(sponza_vs), kBindless ? NAB_SPIRV(sponza_fs_masked_bindless) : NAB_SPIRV(sponza_fs_masked), 4,
			VK_NULL_HANDLE, kHdr, DepthMode::write, cfg_.samples, 2});
		sky_pipeline_ = create_pipeline({NAB_SPIRV(sponza_vs_fullscreen), NAB_SPIRV(sponza_fs_sky), 0, VK_NULL_HANDLE, kHdr, DepthMode::sky, cfg_.samples, 2});
		make_post_passes();
		if(gpu_driven_) make_gpu_driven(scene);
	}

	~Sponza() override {
		vkDeviceWaitIdle(ctx_.device);
		for(auto p: {shadow_pipeline_, opaque_pipeline_, masked_pipeline_, sky_pipeline_, gtao_pipeline_, down_pipeline_, up_pipeline_, composite_pipeline_,
				cull_pipeline_, gd_opaque_, gd_masked_})
			vkDestroyPipeline(ctx_.device, p, nullptr);
		for(auto l: {layout_, post_layout_, gd_layout_, cull_layout_}) vkDestroyPipelineLayout(ctx_.device, l, nullptr);
		vkDestroyDescriptorPool(ctx_.device, gd_pool_, nullptr);
		for(auto l: {post_set_layout_, gd_set_layout_, cull_set_layout_}) vkDestroyDescriptorSetLayout(ctx_.device, l, nullptr);
		destroy(sky_);
		for(auto* t: {&hdr_, &hdr_msaa_, &ambient_, &ambient_msaa_, &ao_}) destroy(*t);
		for(auto& t: bloom_down_) destroy(t);
		for(auto& t: bloom_up_)
			if(t.image) destroy(t);
		vkDestroySampler(ctx_.device, post_sampler_, nullptr);
		for(auto* b: {&gd_materials_, &draw_materials_, &cull_draws_, &shadow_args_, &opaque_args_, &masked_args_})
			if(b->buffer) ctx_.destroy(*b);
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

		if(cpu_culled_) bistro::cull_cpu(frame_constants_, draws_, shadow_list_, main_list_);
		VkCommandBuffer cmd = frames_.begin();
		VkDeviceSize zero = 0;
		if(gpu_driven_) cull(cmd);
		// Order both depth buffers after last frame's writes and transition shadow_color_ in one barrier
		{
			VkMemoryBarrier2 depth_reuse{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
				.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
				.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
			VkImageMemoryBarrier2 shadow_to_att = make_image_barrier(shadow_color_.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &depth_reuse,
				.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &shadow_to_att};
			vkCmdPipelineBarrier2(cmd, &dep);
		}

		// Shadow pass
		begin(cmd, {{shadow_color_.view, VK_NULL_HANDLE}}, shadow_depth_.view, cfg_.shadow_size, cfg_.shadow_size, true, {1, 1, 1, 1});
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline_);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &frame_set_, 0, nullptr);
		vkCmdBindVertexBuffers(cmd, 0, 1, &vertices_.buffer, &zero);
		vkCmdBindIndexBuffer(cmd, indices_.buffer, 0, VK_INDEX_TYPE_UINT32);
		if(gpu_driven_) draw_indirect(cmd, shadow_args_, (uint32_t)draws_.size());
		else
			for(uint32_t i: shadow_list_) vkCmdDrawIndexed(cmd, draws_[i].index_count, 1, draws_[i].first_index, draws_[i].vertex_offset, 0);
		vkCmdEndRendering(cmd);

		// Main pass: batch shadow_color_ -> sampled with hdr_/ambient_ (and MSAA targets) -> attachment
		{
			VkImageMemoryBarrier2 pre_main[5]{
				make_image_barrier(shadow_color_.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
				make_image_barrier(hdr_.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
				make_image_barrier(ambient_.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
				make_image_barrier(hdr_msaa_.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
				make_image_barrier(ambient_msaa_.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
			};
			image_barriers(cmd, {pre_main, cfg_.samples > 1 ? 5u : 3u});
		}
		if(cfg_.samples > 1)
			begin(cmd, {{hdr_msaa_.view, hdr_.view}, {ambient_msaa_.view, ambient_.view}}, depth_.view, cfg_.width, cfg_.height);
		else
			begin(cmd, {{hdr_.view, VK_NULL_HANDLE}, {ambient_.view, VK_NULL_HANDLE}}, depth_.view, cfg_.width, cfg_.height);
		if(gpu_driven_) {
			vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gd_layout_, 0, 1, &gd_set_, 0, nullptr);
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gd_opaque_);
			draw_indirect(cmd, opaque_args_, opaque_);
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gd_masked_);
			draw_indirect(cmd, masked_args_, (uint32_t)draws_.size() - opaque_);
		}
		if(!gpu_driven_) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaque_pipeline_);
		uint32_t bound = UINT32_MAX;
		bool masked = false;
		for(uint32_t i: gpu_driven_ ? std::span<const uint32_t>() : std::span<const uint32_t>(main_list_)) {
			const auto& d = draws_[i];
			if(!masked && i >= opaque_) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, masked_pipeline_), masked = true;
			if(d.material != bound) {
				if(!kBindless) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 1, 1, &material_sets_[d.material], 0, nullptr);
				vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(scene::Material), &materials_[d.material]);
				bound = d.material;
			}
			vkCmdDrawIndexed(cmd, d.index_count, 1, d.first_index, d.vertex_offset, 0);
		}
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sky_pipeline_);
		if(gpu_driven_) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &frame_set_, 0, nullptr);
		vkCmdDraw(cmd, 3, 1, 0, 0);
		vkCmdEndRendering(cmd);

		// GTAO, the bloom chains, the composite: a fullscreen triangle each (DONT_CARE loadOp, batched barriers)
		auto to_post_attachment = [](const PostPass& p) {
			return make_image_barrier(p.image, p.final ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				p.final ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
				p.final ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT : VK_ACCESS_2_NONE,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		};
		{
			VkImageMemoryBarrier2 post_main[3]{
				make_image_barrier(hdr_.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
				make_image_barrier(ambient_.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
				to_post_attachment(post_passes_[0]),
			};
			image_barriers(cmd, post_main);
		}
		for(size_t i = 0; i < post_passes_.size(); ++i) {
			const auto& p = post_passes_[i];
			begin(cmd, {{p.view, VK_NULL_HANDLE}}, VK_NULL_HANDLE, p.width, p.height, false);
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.pipeline);
			vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post_layout_, 0, 1, &p.set, 0, nullptr);
			vkCmdPushConstants(cmd, post_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof p.params, p.params);
			vkCmdDraw(cmd, 3, 1, 0, 0);
			vkCmdEndRendering(cmd);
			if(i + 1 < post_passes_.size()) {
				VkImageMemoryBarrier2 step[2]{
					make_image_barrier(p.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
						VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
						VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
					to_post_attachment(post_passes_[i + 1]),
				};
				image_barriers(cmd, step);
			}
		}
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
	// The passes after the main one, in order: GTAO, the bloom down chain, back up, the composite
	void make_post_passes() {
		gtao_pipeline_ = create_pipeline({NAB_SPIRV(post_vs), NAB_SPIRV(post_fs_gtao), 0, post_layout_, kColor, DepthMode::none});
		down_pipeline_ = create_pipeline({NAB_SPIRV(post_vs), NAB_SPIRV(post_fs_bloom_down), 0, post_layout_, kHdr, DepthMode::none});
		up_pipeline_ = create_pipeline({NAB_SPIRV(post_vs), NAB_SPIRV(post_fs_bloom_up), 0, post_layout_, kHdr, DepthMode::none});
		composite_pipeline_ = create_pipeline({NAB_SPIRV(post_vs), NAB_SPIRV(post_fs_composite), 0, post_layout_, kColor, DepthMode::none});
		// The inputs a pass doesn't read get the sky, which no pass renders to
		auto pass = [&](VkPipeline pipeline, std::array<VkImageView, 4> inputs, const Target& target, uint32_t width, uint32_t height,
			float tx = 0, float ty = 0) {
			PostPass p{pipeline, allocate(post_set_layout_), target.image, target.view, width, height, {tx, ty, float(width), float(height)}};
			VkDescriptorBufferInfo ubo{constants_.buffer, 0, VK_WHOLE_SIZE};
			VkDescriptorImageInfo images[4];
			VkWriteDescriptorSet writes[5]{{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p.set, .dstBinding = 0, .descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ubo}};
			for(uint32_t k = 0; k < 4; ++k) {
				images[k] = {.imageView = inputs[k] ? inputs[k] : sky_.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
				writes[1 + k] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p.set, .dstBinding = 1 + k, .descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &images[k]};
			}
			vkUpdateDescriptorSets(ctx_.device, 5, writes, 0, nullptr);
			post_passes_.push_back(p);
		};
		pass(gtao_pipeline_, {ambient_.view}, ao_, cfg_.width, cfg_.height);
		for(uint32_t i = 0; i < kBloomLevels; ++i) {
			const uint32_t sw = i ? bloom_size_[i - 1][0] : cfg_.width, sh = i ? bloom_size_[i - 1][1] : cfg_.height;
			pass(down_pipeline_, {i ? bloom_down_[i - 1].view : hdr_.view}, bloom_down_[i], bloom_size_[i][0], bloom_size_[i][1], 1.0f / sw, 1.0f / sh);
		}
		for(uint32_t i = kBloomLevels - 1; i-- > 0;) {
			const Target& below = i + 2 < kBloomLevels ? bloom_up_[i + 1] : bloom_down_[i + 1];
			pass(up_pipeline_, {bloom_down_[i].view, below.view}, bloom_up_[i], bloom_size_[i][0], bloom_size_[i][1],
				1.0f / bloom_size_[i + 1][0], 1.0f / bloom_size_[i + 1][1]);
		}
		Target final{color_.image, nullptr, color_.view};
		pass(composite_pipeline_, {hdr_.view, ambient_.view, ao_.view, bloom_up_[0].view}, final, cfg_.width, cfg_.height);
		post_passes_.back().final = true;
	}

	void make_gpu_driven(const scene::Scene& scene) {
		auto draws = bistro::cull_draws(scene);
		const uint32_t n = (uint32_t)draws.size();
		std::vector<uint32_t> draw_materials;
		for(auto& d: draws) draw_materials.push_back(d.material);
		gd_materials_ = ctx_.upload_buffer(materials_.data(), materials_.size() * sizeof(scene::Material), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		draw_materials_ = ctx_.upload_buffer(draw_materials.data(), draw_materials.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		cull_draws_ = ctx_.upload_buffer(draws.data(), draws.size() * sizeof(bistro::CullDraw), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		const VkBufferUsageFlags args = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
		// At least one struct each, so every binding has a buffer
		shadow_args_ = ctx_.device_buffer(n * sizeof(bistro::DrawArgs), args);
		opaque_args_ = ctx_.device_buffer(std::max(opaque_, 1u) * sizeof(bistro::DrawArgs), args);
		masked_args_ = ctx_.device_buffer(std::max(n - opaque_, 1u) * sizeof(bistro::DrawArgs), args);
		cull_groups_ = (n + bistro::kCullGroupSize - 1) / bistro::kCullGroupSize;

		const VkShaderStageFlags graphics = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
		const uint32_t texture_count = (uint32_t)textures_.size();
		VkDescriptorSetLayoutBinding draw_bindings[8]{
			{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, graphics},
			{1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &shadow_sampler_},
			{3, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &material_sampler_},
			{4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, texture_count, VK_SHADER_STAGE_FRAGMENT_BIT},
			{5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
			{11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
		};
		VkDescriptorSetLayoutCreateInfo draw_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 8, .pBindings = draw_bindings};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &draw_info, nullptr, &gd_set_layout_));
		VkPipelineLayoutCreateInfo draw_layout{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &gd_set_layout_};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &draw_layout, nullptr, &gd_layout_));

		VkDescriptorSetLayoutBinding cull_bindings[5]{
			{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
			{7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
			{8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
			{9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
			{10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
		};
		VkDescriptorSetLayoutCreateInfo cull_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 5, .pBindings = cull_bindings};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &cull_info, nullptr, &cull_set_layout_));
		VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bistro::CullParams)};
		VkPipelineLayoutCreateInfo cull_layout{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &cull_set_layout_,
			.pushConstantRangeCount = 1, .pPushConstantRanges = &push};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &cull_layout, nullptr, &cull_layout_));

		VkDescriptorPoolSize sizes[4]{
			{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
			{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 + texture_count},
			{VK_DESCRIPTOR_TYPE_SAMPLER, 2},
			{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6},
		};
		VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 4, .pPoolSizes = sizes};
		NAB_VK(vkCreateDescriptorPool(ctx_.device, &pool_info, nullptr, &gd_pool_));
		VkDescriptorSetLayout set_layouts[2] = {gd_set_layout_, cull_set_layout_};
		VkDescriptorSet sets[2];
		VkDescriptorSetAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = gd_pool_, .descriptorSetCount = 2, .pSetLayouts = set_layouts};
		NAB_VK(vkAllocateDescriptorSets(ctx_.device, &alloc, sets));
		gd_set_ = sets[0], cull_set_ = sets[1];

		VkDescriptorBufferInfo ubo{constants_.buffer, 0, VK_WHOLE_SIZE};
		VkDescriptorImageInfo shadow{.imageView = shadow_color_.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		std::vector<VkDescriptorImageInfo> images;
		for(auto& t: textures_) images.push_back({.imageView = t.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
		VkDescriptorBufferInfo buffers[6]{{gd_materials_.buffer, 0, VK_WHOLE_SIZE}, {draw_materials_.buffer, 0, VK_WHOLE_SIZE},
			{cull_draws_.buffer, 0, VK_WHOLE_SIZE}, {shadow_args_.buffer, 0, VK_WHOLE_SIZE}, {opaque_args_.buffer, 0, VK_WHOLE_SIZE}, {masked_args_.buffer, 0, VK_WHOLE_SIZE}};
		auto write = [](VkDescriptorSet set, uint32_t binding, VkDescriptorType type, uint32_t count = 1) {
			return VkWriteDescriptorSet{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = binding, .descriptorCount = count, .descriptorType = type};
		};
		VkDescriptorImageInfo sky_image{.imageView = sky_.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		VkWriteDescriptorSet writes[11]{
			write(gd_set_, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), write(gd_set_, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
			write(gd_set_, 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, texture_count), write(gd_set_, 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
			write(gd_set_, 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), write(cull_set_, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
			write(cull_set_, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), write(cull_set_, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
			write(cull_set_, 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), write(cull_set_, 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
			write(gd_set_, 11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
		};
		writes[0].pBufferInfo = writes[5].pBufferInfo = &ubo;
		writes[1].pImageInfo = &shadow;
		writes[2].pImageInfo = images.data();
		writes[3].pBufferInfo = &buffers[0];
		writes[4].pBufferInfo = &buffers[1];
		for(int k = 0; k < 4; ++k) writes[6 + k].pBufferInfo = &buffers[2 + k];
		writes[10].pImageInfo = &sky_image;
		vkUpdateDescriptorSets(ctx_.device, 11, writes, 0, nullptr);

		cull_pipeline_ = ctx_.create_compute_pipeline(cull_layout_, bistro_cs_cull, sizeof bistro_cs_cull);
		gd_opaque_ = create_pipeline({NAB_SPIRV(bistro_vs), NAB_SPIRV(bistro_fs_opaque), 4, gd_layout_, kHdr, DepthMode::write, cfg_.samples, 2});
		gd_masked_ = create_pipeline({NAB_SPIRV(bistro_vs), NAB_SPIRV(bistro_fs_masked), 4, gd_layout_, kHdr, DepthMode::write, cfg_.samples, 2});
	}

	// The arguments, once last frame's indirect draws have read them
	void cull(VkCommandBuffer cmd) {
		auto barrier = [&](VkPipelineStageFlags2 src, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access) {
			VkMemoryBarrier2 b{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = src, .srcAccessMask = src_access, .dstStageMask = dst, .dstAccessMask = dst_access};
			VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &b};
			vkCmdPipelineBarrier2(cmd, &dep);
		};
		barrier(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipeline_);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_layout_, 0, 1, &cull_set_, 0, nullptr);
		bistro::CullParams params{(uint32_t)draws_.size(), {}};
		vkCmdPushConstants(cmd, cull_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
		vkCmdDispatch(cmd, cull_groups_, 1, 1);
		barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
	}

	// drawCount is capped by maxDrawIndirectCount, so a long array goes in chunks
	void draw_indirect(VkCommandBuffer cmd, const Buffer& args, uint32_t count) {
		const uint32_t limit = std::max<uint32_t>(1, ctx_.properties.limits.maxDrawIndirectCount);
		for(uint32_t first = 0; first < count; first += limit)
			vkCmdDrawIndexedIndirect(cmd, args.buffer, (VkDeviceSize)first * sizeof(bistro::DrawArgs), std::min(limit, count - first), sizeof(bistro::DrawArgs));
	}

	Target create_target(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage, uint32_t mips = 1, uint32_t samples = 1) {
		Target t;
		VkImageCreateInfo info{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = format,
			.extent = {width, height, 1}, .mipLevels = mips, .arrayLayers = 1, .samples = (VkSampleCountFlagBits)samples,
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

	// Upload all scene textures plus the sky in batched submissions (flushing staging chunks at ~64 MiB)
	void upload_textures(const std::vector<scene::Texture>& scene_textures, const scene::Texture& sky) {
		struct Pending {
			const scene::Texture* src;
			Target* dst;
			Buffer staging;
			std::vector<VkBufferImageCopy> copies;
			uint32_t mips = 1;
		};
		textures_.resize(scene_textures.size());
		std::vector<std::pair<const scene::Texture*, Target*>> all;
		all.reserve(scene_textures.size() + 1);
		for(size_t i = 0; i < scene_textures.size(); ++i) all.push_back({&scene_textures[i], &textures_[i]});
		all.push_back({&sky, &sky_});

		std::vector<Pending> batch;
		size_t batch_bytes = 0;
		constexpr size_t kMaxBatchBytes = 64ull << 20;
		auto flush = [&] {
			if(batch.empty()) return;
			ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
				std::vector<VkImageMemoryBarrier2> barriers;
				barriers.reserve(batch.size());
				for(auto& p: batch)
					barriers.push_back(make_image_barrier(p.dst->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
						VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
						VK_IMAGE_ASPECT_COLOR_BIT, 0, p.mips));
				image_barriers(cmd, barriers);
				for(auto& p: batch)
					vkCmdCopyBufferToImage(cmd, p.staging.buffer, p.dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, (uint32_t)p.copies.size(), p.copies.data());
				// Blit mip chains for uncompressed textures
				for(auto& p: batch) {
					if(p.src->compressed() || p.mips <= 1) continue;
					for(uint32_t m = 1; m < p.mips; ++m) {
						VkImageMemoryBarrier2 b = make_image_barrier(p.dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
							VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
							VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 1);
						image_barriers(cmd, {&b, 1});
						const int32_t sw = (int32_t)std::max(1u, p.src->width >> (m - 1)), sh = (int32_t)std::max(1u, p.src->height >> (m - 1));
						VkImageBlit blit{
							.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1},
							.srcOffsets = {{0, 0, 0}, {sw, sh, 1}},
							.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1},
							.dstOffsets = {{0, 0, 0}, {std::max(1, sw / 2), std::max(1, sh / 2), 1}},
						};
						vkCmdBlitImage(cmd, p.dst->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, p.dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
					}
				}
				barriers.clear();
				for(auto& p: batch) {
					if(!p.src->compressed() && p.mips > 1) {
						barriers.push_back(make_image_barrier(p.dst->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
							VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
							VK_IMAGE_ASPECT_COLOR_BIT, 0, p.mips - 1));
						barriers.push_back(make_image_barrier(p.dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
							VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
							VK_IMAGE_ASPECT_COLOR_BIT, p.mips - 1, 1));
					} else {
						barriers.push_back(make_image_barrier(p.dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
							VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
							VK_IMAGE_ASPECT_COLOR_BIT, 0, p.mips));
					}
				}
				image_barriers(cmd, barriers);
			});
			for(auto& p: batch) ctx_.destroy(p.staging);
			batch.clear();
			batch_bytes = 0;
		};

		for(auto [tex, out]: all) {
			Pending p{.src = tex, .dst = out};
			size_t bytes = 0;
			if(tex->compressed()) {
				const auto format = (VkFormat)tex->vk_format;
				VkFormatProperties props;
				vkGetPhysicalDeviceFormatProperties(ctx_.physical_device, format, &props);
				if(!(props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
					throw Unsupported(std::format("device can't sample VkFormat {} textures", tex->vk_format));
				p.mips = (uint32_t)tex->levels.size();
				*out = create_target(tex->width, tex->height, format, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, p.mips);
				for(auto& l: tex->levels) bytes += l.size();
				p.staging = ctx_.staging_buffer(bytes);
				size_t offset = 0;
				for(uint32_t m = 0; m < p.mips; ++m) {
					std::memcpy((uint8_t*)p.staging.mapped + offset, tex->levels[m].data(), tex->levels[m].size());
					p.copies.push_back({.bufferOffset = offset, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1},
						.imageExtent = {std::max(tex->width >> m, 1u), std::max(tex->height >> m, 1u), 1}});
					offset += tex->levels[m].size();
				}
			} else {
				p.mips = scene::mip_count(tex->width, tex->height);
				*out = create_target(tex->width, tex->height, kColor,
					VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, p.mips);
				bytes = tex->rgba.size();
				p.staging = ctx_.staging_buffer(bytes);
				std::memcpy(p.staging.mapped, tex->rgba.data(), bytes);
				p.copies.push_back({.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {tex->width, tex->height, 1}});
			}
			NAB_VK(vmaFlushAllocation(ctx_.allocator, p.staging.allocation, 0, VK_WHOLE_SIZE));
			batch_bytes += bytes;
			batch.push_back(std::move(p));
			if(batch_bytes >= kMaxBatchBytes) flush();
		}
		flush();
	}

	// Dynamic rendering into color attachments (cleared or DONT_CARE for fullscreen passes) and optional depth.
	// The depth buffers stay in DEPTH_ATTACHMENT_OPTIMAL; frame() orders each frame's depth writes after the last frame's.
	// Each color as {view, resolve}: with a resolve, the view is multisampled and averaged into it at the end, and itself not kept.
	static void begin(VkCommandBuffer cmd, std::initializer_list<std::pair<VkImageView, VkImageView>> colors, VkImageView depth, uint32_t width, uint32_t height,
		bool clear = true, VkClearColorValue clear_value = {.float32 = {0, 0, 0, 1}}) {
		VkRenderingAttachmentInfo c[2];
		uint32_t count = 0;
		for(auto [view, resolve]: colors)
			c[count++] = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				.resolveMode = resolve ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE, .resolveImageView = resolve,
				.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
				.storeOp = resolve ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE, .clearValue = {.color = clear_value}};
		VkRenderingAttachmentInfo d{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = depth,
			.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .clearValue = {.depthStencil = {1.0f, 0}}};
		VkRenderingInfo info{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {width, height}}, .layerCount = 1,
			.colorAttachmentCount = count, .pColorAttachments = c, .pDepthAttachment = depth ? &d : nullptr};
		vkCmdBeginRendering(cmd, &info);
		VkViewport viewport{0, 0, (float)width, (float)height, 0, 1};
		VkRect2D scissor{{0, 0}, {width, height}};
		vkCmdSetViewport(cmd, 0, 1, &viewport);
		vkCmdSetScissor(cmd, 0, 1, &scissor);
	}

	VkPipeline create_pipeline(const PipelineDesc& p) {
#if NAB_VK14
		VkShaderModuleCreateInfo vs_mod{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = p.vs.size, .pCode = reinterpret_cast<const uint32_t*>(p.vs.data)};
		VkShaderModuleCreateInfo fs_mod{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = p.fs.size, .pCode = reinterpret_cast<const uint32_t*>(p.fs.data)};
		VkPipelineShaderStageCreateInfo stages[2]{
			{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &vs_mod, .stage = VK_SHADER_STAGE_VERTEX_BIT, .pName = "main"},
			{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &fs_mod, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .pName = "main"},
		};
#else
		VkShaderModule vs = ctx_.create_shader(p.vs.data, p.vs.size);
		VkShaderModule fs = ctx_.create_shader(p.fs.data, p.fs.size);
		VkPipelineShaderStageCreateInfo stages[2]{
			{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
			{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
		};
#endif
		VkVertexInputBindingDescription binding{0, sizeof(scene::Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
		VkVertexInputAttributeDescription attributes[4]{
			{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(scene::Vertex, position)},
			{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(scene::Vertex, normal)},
			{2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(scene::Vertex, tangent)},
			{3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(scene::Vertex, uv)},
		};
		VkPipelineVertexInputStateCreateInfo vertex_input{.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
			.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
			.vertexAttributeDescriptionCount = p.attributes, .pVertexAttributeDescriptions = attributes};
		if(p.attributes == 0) vertex_input.vertexBindingDescriptionCount = 0;
		VkPipelineInputAssemblyStateCreateInfo input_assembly{.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
		VkPipelineViewportStateCreateInfo viewport{.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
		VkPipelineRasterizationStateCreateInfo raster{.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL,
			.cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f};
		VkPipelineMultisampleStateCreateInfo multisample{.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = (VkSampleCountFlagBits)p.samples};
		VkPipelineDepthStencilStateCreateInfo depth{.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
			.depthTestEnable = p.depth != DepthMode::none, .depthWriteEnable = p.depth == DepthMode::write,
			.depthCompareOp = p.depth == DepthMode::sky ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_LESS};
		VkPipelineColorBlendAttachmentState blend_attachments[2]{{.colorWriteMask = 0xf}, {.colorWriteMask = 0xf}};
		VkPipelineColorBlendStateCreateInfo blend{.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = p.colors, .pAttachments = blend_attachments};
		const VkFormat formats[2] = {p.color, p.color};
		VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
		VkPipelineDynamicStateCreateInfo dynamic{.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dynamic_states};
		VkPipelineRenderingCreateInfo rendering{.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = p.colors,
			.pColorAttachmentFormats = formats, .depthAttachmentFormat = p.depth == DepthMode::none ? VK_FORMAT_UNDEFINED : kDepth};
		VkGraphicsPipelineCreateInfo info{.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rendering, .stageCount = 2, .pStages = stages,
			.pVertexInputState = &vertex_input, .pInputAssemblyState = &input_assembly, .pViewportState = &viewport,
			.pRasterizationState = &raster, .pMultisampleState = &multisample, .pDepthStencilState = &depth,
			.pColorBlendState = &blend, .pDynamicState = &dynamic, .layout = p.layout ? p.layout : layout_};
		VkPipeline pipeline = VK_NULL_HANDLE;
		VkResult r = vkCreateGraphicsPipelines(ctx_.device, ctx_.pipeline_cache, 1, &info, nullptr, &pipeline);
#if !NAB_VK14
		vkDestroyShaderModule(ctx_.device, vs, nullptr);
		vkDestroyShaderModule(ctx_.device, fs, nullptr);
#endif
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
	Target sky_, hdr_, hdr_msaa_, ambient_, ambient_msaa_, ao_;
	Target bloom_down_[kBloomLevels], bloom_up_[kBloomLevels];  // the last up level is the last down level
	std::array<uint32_t, 2> bloom_size_[kBloomLevels];
	VkDescriptorSetLayout post_set_layout_ = VK_NULL_HANDLE;
	VkPipelineLayout post_layout_ = VK_NULL_HANDLE;
	VkSampler post_sampler_ = VK_NULL_HANDLE;
	std::vector<PostPass> post_passes_;
	VkPipeline sky_pipeline_ = VK_NULL_HANDLE, gtao_pipeline_ = VK_NULL_HANDLE, down_pipeline_ = VK_NULL_HANDLE, up_pipeline_ = VK_NULL_HANDLE,
		composite_pipeline_ = VK_NULL_HANDLE;
	// Every draw, or bistro's cpu variant's culled each frame
	bool cpu_culled_ = false;
	sponza::FrameConstants frame_constants_{};
	std::vector<uint32_t> shadow_list_, main_list_;
	// The gpu variant's
	bool gpu_driven_ = false;
	uint32_t cull_groups_ = 0;
	Buffer gd_materials_, draw_materials_, cull_draws_, shadow_args_, opaque_args_, masked_args_;
	VkDescriptorSetLayout gd_set_layout_ = VK_NULL_HANDLE, cull_set_layout_ = VK_NULL_HANDLE;
	VkPipelineLayout gd_layout_ = VK_NULL_HANDLE, cull_layout_ = VK_NULL_HANDLE;
	VkDescriptorPool gd_pool_ = VK_NULL_HANDLE;
	VkDescriptorSet gd_set_ = VK_NULL_HANDLE, cull_set_ = VK_NULL_HANDLE;
	VkPipeline cull_pipeline_ = VK_NULL_HANDLE, gd_opaque_ = VK_NULL_HANDLE, gd_masked_ = VK_NULL_HANDLE;
};

}  // namespace

std::unique_ptr<Test> create_sponza(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params, sponza::RasterScene::sponza); }
std::unique_ptr<Test> create_bistro(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params, sponza::RasterScene::bistro); }

}  // namespace nab::vk
