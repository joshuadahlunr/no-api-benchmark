/// Raw Vulkan postprocess: runs a ping-pong chain of fullscreen render passes across two sampled color targets.
///
/// Each pass binds the other target via its own descriptor set and emits explicit COLOR_ATTACHMENT <-> SHADER_READ_ONLY layout transitions.

#include "frames.h"
#include "pipelines.h"
#include "tests.h"

#include <nab/tests/postprocess.h>

#include <postprocess_fs_pattern.h>
#include <postprocess_fs_step.h>
#include <postprocess_vs.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace nab::vk {

	namespace {

		struct Postprocess final : Test {
			Context* context = nullptr;
			postprocess::Config config;
			Frames frames;
			std::array<vk::Image, 2> targets;
			VkSampler sampler = VK_NULL_HANDLE;
			VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
			VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
			VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
			std::array<VkDescriptorSet, 2> descriptor_sets { };
			VkPipeline pattern_pipeline = VK_NULL_HANDLE;
			VkPipeline step_pipeline = VK_NULL_HANDLE;

			~Postprocess() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	static void init_targets_and_descriptors(Postprocess& test);
	static void init_pipelines(Postprocess& test);
	static void record_passes(const Postprocess& test, VkCommandBuffer command_buffer);
	static void validate_invariants(const Postprocess& test);

	std::unique_ptr<Test> create_postprocess(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<Postprocess>();
		test->context = &context;
		test->config = postprocess::parse(params);
		test->frames = create_frames(context);
		init_targets_and_descriptors(*test);
		init_pipelines(*test);

		validate_invariants(*test);
		return test;
	}

	namespace {

		Postprocess::~Postprocess() {
			if (context == nullptr || context->device == VK_NULL_HANDLE) { return; }
			const VkDevice device = context->device;
			(void)vkDeviceWaitIdle(device);
			destroy_frames(frames);
			vkDestroyPipeline(device, pattern_pipeline, nullptr);
			vkDestroyPipeline(device, step_pipeline, nullptr);
			vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
			vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
			vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
			vkDestroySampler(device, sampler, nullptr);
			for (vk::Image& target : targets) { destroy_image(*context, target); }
		}

		FrameResult Postprocess::frame(uint64_t index) {
			validate_invariants(*this);

			FrameResult result;
			if (const std::optional<GpuSample> sample = acquire_frame(frames, index); sample.has_value()) { result.gpu.push_back(*sample); }
			const auto start_time = std::chrono::steady_clock::now();

			const VkCommandBuffer command_buffer = begin_frame(frames);
			record_passes(*this, command_buffer);
			submit_frame(frames);

			result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

			NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
			return result;
		}

		std::vector<GpuSample> Postprocess::drain() {
			validate_invariants(*this);

			return drain_frames(frames);
		}

		nab::Image Postprocess::readback() {
			validate_invariants(*this);

			NAB_VK(vkDeviceWaitIdle(context->device));
			const uint32_t final_index = postprocess::final_target(config);
			const nab::Image image = read_image(*context, targets[final_index], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

			NAB_ASSERT(image.width == config.width, "readback image width must match target width");
			NAB_ASSERT(image.height == config.height, "readback image height must match target height");
			return image;
		}

	} // namespace

	// --- helpers ---

	static void init_targets_and_descriptors(Postprocess& test) {
		NAB_ASSERT(test.context != nullptr, "postprocess test must reference a live context");
		NAB_ASSERT(test.config.passes > 0, "postprocess pass count must be positive");

		const VkDevice device = test.context->device;
		const VkImageUsageFlags target_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		for (vk::Image& target : test.targets) { target = create_image(*test.context, test.config.width, test.config.height, VK_FORMAT_R8G8B8A8_UNORM, target_usage); }
		test.sampler = create_nearest_sampler(*test.context);

		const std::array<VkDescriptorSetLayoutBinding, 2> bindings { {
			{ 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &test.sampler },
		} };
		const VkDescriptorSetLayoutCreateInfo set_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = static_cast<uint32_t>(bindings.size()),
			.pBindings = bindings.data(),
		};
		NAB_VK(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &test.set_layout));

		const VkPipelineLayoutCreateInfo layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &test.set_layout,
		};
		NAB_VK(vkCreatePipelineLayout(device, &layout_info, nullptr, &test.pipeline_layout));

		const std::array<VkDescriptorPoolSize, 2> pool_sizes { {
			{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 },
			{ VK_DESCRIPTOR_TYPE_SAMPLER, 2 },
		} };
		const VkDescriptorPoolCreateInfo pool_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = 2,
			.poolSizeCount = static_cast<uint32_t>(pool_sizes.size()),
			.pPoolSizes = pool_sizes.data(),
		};
		NAB_VK(vkCreateDescriptorPool(device, &pool_info, nullptr, &test.descriptor_pool));

		for (uint32_t i = 0; i < 2; ++i) {
			const VkDescriptorSetAllocateInfo allocate_info {
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = test.descriptor_pool,
				.descriptorSetCount = 1,
				.pSetLayouts = &test.set_layout,
			};
			NAB_VK(vkAllocateDescriptorSets(device, &allocate_info, &test.descriptor_sets[i]));
			const VkDescriptorImageInfo image_info {
				.imageView = test.targets[i].view,
				.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			};
			const VkWriteDescriptorSet write {
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = test.descriptor_sets[i],
				.dstBinding = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
				.pImageInfo = &image_info,
			};
			vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
		}

		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "postprocess pipeline layout must be non-null");
		NAB_ASSERT(test.descriptor_sets[0] != VK_NULL_HANDLE, "first postprocess descriptor set must be non-null");
	}

	static void init_pipelines(Postprocess& test) {
		NAB_ASSERT(test.context != nullptr, "postprocess test must reference a live context");
		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "pipeline layout must exist before creating pipelines");

		test.pattern_pipeline = create_graphics_pipeline(*test.context,
			{
				.layout = test.pipeline_layout,
				.vertex_shader = NAB_SPIRV(postprocess_vs),
				.fragment_shader = NAB_SPIRV(postprocess_fs_pattern),
			});
		test.step_pipeline = create_graphics_pipeline(*test.context,
			{
				.layout = test.pipeline_layout,
				.vertex_shader = NAB_SPIRV(postprocess_vs),
				.fragment_shader = NAB_SPIRV(postprocess_fs_step),
			});

		NAB_ASSERT(test.pattern_pipeline != VK_NULL_HANDLE, "pattern pipeline must be non-null");
		NAB_ASSERT(test.step_pipeline != VK_NULL_HANDLE, "step pipeline must be non-null");
	}

	static void record_passes(const Postprocess& test, VkCommandBuffer command_buffer) {
		validate_invariants(test);
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "postprocess recording requires a non-null command buffer");

		for (uint32_t pass_index = 0; pass_index < test.config.passes; ++pass_index) {
			const uint32_t destination = pass_index % 2;
			const uint32_t source = 1 - destination;
			// Passes 0 and 1 may overlap previous frame writes, while pass 2 onward only needs a WAR barrier after sampling.
			const VkPipelineStageFlags2 destination_source_stage = pass_index < 2 ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
			const VkAccessFlags2 destination_source_access = pass_index < 2 ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT : VK_ACCESS_2_NONE;
			const std::array<VkImageMemoryBarrier2, 2> barriers { {
				make_image_barrier(test.targets[destination].image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, destination_source_stage, destination_source_access, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
				make_image_barrier(test.targets[source].image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
			} };
			image_barriers(command_buffer, { barriers.data(), pass_index > 0 ? 2u : 1u });
			begin_rendering(command_buffer, test.targets[destination].view, test.config.width, test.config.height, LoadAction::DONT_CARE);
			if (pass_index == 0) {
				vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.pattern_pipeline);
			} else {
				if (pass_index == 1) { vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.step_pipeline); }
				vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.pipeline_layout, 0, 1, &test.descriptor_sets[source], 0, nullptr);
			}
			vkCmdDraw(command_buffer, 3, 1, 0, 0);
			vkCmdEndRendering(command_buffer);
		}
	}

	static void validate_invariants(const Postprocess& test) {
		NAB_ASSERT(test.context != nullptr, "postprocess test must reference a live context");
		vk::validate_invariants(*test.context);
		vk::validate_invariants(test.frames);
		NAB_ASSERT(test.config.passes > 0, "postprocess pass count must be positive");
		for (const vk::Image& target : test.targets) { vk::validate_invariants(target); }
		NAB_ASSERT(test.sampler != VK_NULL_HANDLE, "postprocess sampler must be non-null");
		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "postprocess pipeline layout must be non-null");
		NAB_ASSERT(test.descriptor_sets[0] != VK_NULL_HANDLE, "first postprocess descriptor set must be non-null");
		NAB_ASSERT(test.descriptor_sets[1] != VK_NULL_HANDLE, "second postprocess descriptor set must be non-null");
		NAB_ASSERT(test.pattern_pipeline != VK_NULL_HANDLE, "pattern pipeline must be non-null");
		NAB_ASSERT(test.step_pipeline != VK_NULL_HANDLE, "step pipeline must be non-null");
	}

} // namespace nab::vk
