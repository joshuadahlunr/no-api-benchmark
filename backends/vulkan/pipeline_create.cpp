/// Raw Vulkan pipeline_create: creates and destroys one graphics or compute pipeline per frame from precompiled SPIR-V using the context pipeline cache.
///
/// Cold frames vary a specialization constant so the cache misses, while warm frames repeat salt 0 to hit the driver pipeline cache.
/// On nab-vulkan-1.4 (NAB_VK14), shaders are passed inline via maintenance5 VkShaderModuleCreateInfo.

#include "pipelines.h"
#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/pipeline_create.h>

#include <pipeline_create_cs.h>
#include <pipeline_create_fs.h>
#include <pipeline_create_vs.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace nab::vk {

	namespace {

		struct PipelineCreate final : Test {
			Context* context = nullptr;
			pipeline_create::Config config;
			VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
			VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;

			~PipelineCreate() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static VkPipeline create_salted_pipeline(const PipelineCreate& test, uint32_t salt);
	[[nodiscard]] static nab::Image readback_graphics(const PipelineCreate& test, VkPipeline pipeline);
	[[nodiscard]] static nab::Image readback_compute(const PipelineCreate& test, VkPipeline pipeline);
	static void validate_invariants(const PipelineCreate& test);

	std::unique_ptr<Test> create_pipeline_create(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<PipelineCreate>();
		test->context = &context;
		test->config = pipeline_create::parse(params);

		const VkDescriptorSetLayoutBinding binding { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT };
		const VkDescriptorSetLayoutCreateInfo set_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = test->config.graphics ? 0u : 1u,
			.pBindings = &binding,
		};
		NAB_VK(vkCreateDescriptorSetLayout(context.device, &set_info, nullptr, &test->set_layout));

		const VkPipelineLayoutCreateInfo layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &test->set_layout,
		};
		NAB_VK(vkCreatePipelineLayout(context.device, &layout_info, nullptr, &test->pipeline_layout));

		validate_invariants(*test);
		NAB_ASSERT(test->set_layout != VK_NULL_HANDLE, "created pipeline_create set layout must be non-null");
		NAB_ASSERT(test->pipeline_layout != VK_NULL_HANDLE, "created pipeline_create pipeline layout must be non-null");
		return test;
	}

	namespace {

		PipelineCreate::~PipelineCreate() {
			if (context == nullptr || context->device == VK_NULL_HANDLE) { return; }
			const VkDevice device = context->device;
			(void)vkDeviceWaitIdle(device);
			vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
			vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
		}

		FrameResult PipelineCreate::frame(uint64_t index) {
			validate_invariants(*this);

			FrameResult result;
			const uint32_t salt = pipeline_create::salt(config, index);
			const auto start_time = std::chrono::steady_clock::now();
			const VkPipeline pipeline = create_salted_pipeline(*this, salt);
			NAB_ASSERT(pipeline != VK_NULL_HANDLE, "timed frame must create a non-null pipeline");
			vkDestroyPipeline(context->device, pipeline, nullptr);
			result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

			NAB_ASSERT(result.cpu_ns >= 0.0, "measured pipeline create time must be non-negative");
			return result;
		}

		std::vector<GpuSample> PipelineCreate::drain() {
			validate_invariants(*this);

			return { };
		}

		nab::Image PipelineCreate::readback() {
			validate_invariants(*this);

			const VkPipeline pipeline = create_salted_pipeline(*this, 0);
			NAB_DEFER(vkDestroyPipeline(context->device, pipeline, nullptr));
			const nab::Image image = config.graphics ? readback_graphics(*this, pipeline) : readback_compute(*this, pipeline);

			NAB_ASSERT(image.width > 0, "pipeline_create verification image width must be positive");
			NAB_ASSERT(image.height > 0, "pipeline_create verification image height must be positive");
			return image;
		}

	} // namespace

	// --- helpers ---

	static VkPipeline create_salted_pipeline(const PipelineCreate& test, uint32_t salt) {
		validate_invariants(test);

		VkPipeline pipeline = VK_NULL_HANDLE;
		if (test.config.graphics) {
			const GraphicsPipelineConfig pipeline_config {
				.layout = test.pipeline_layout,
				.vertex_shader = NAB_SPIRV(pipeline_create_vs),
				.fragment_shader = NAB_SPIRV(pipeline_create_fs),
				.fragment_specialization = &salt,
			};
			pipeline = create_graphics_pipeline(*test.context, pipeline_config);
		} else {
			pipeline = create_compute_pipeline(*test.context, test.pipeline_layout, pipeline_create_cs, sizeof(pipeline_create_cs), &salt);
		}

		NAB_ASSERT(pipeline != VK_NULL_HANDLE, "created salted pipeline must be non-null");
		return pipeline;
	}

	static nab::Image readback_graphics(const PipelineCreate& test, VkPipeline pipeline) {
		validate_invariants(test);
		NAB_ASSERT(pipeline != VK_NULL_HANDLE, "graphics verification requires a live pipeline");

		const uint32_t edge = pipeline_create::kGraphicsEdge;
		vk::Image target = create_render_target(*test.context, edge, edge, VK_FORMAT_R8G8B8A8_UNORM);
		NAB_DEFER(destroy_image(*test.context, target));
		submit_and_wait(*test.context, [&](VkCommandBuffer command_buffer) {
			image_barrier(command_buffer, target.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			begin_rendering(command_buffer, target.view, edge, edge, LoadAction::CLEAR);
			vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
			vkCmdDraw(command_buffer, 3, 1, 0, 0);
			vkCmdEndRendering(command_buffer);
		});
		const nab::Image image = read_image(*test.context, target);

		NAB_ASSERT(image.width == edge, "graphics verification image width must match target edge");
		NAB_ASSERT(image.height == edge, "graphics verification image height must match target edge");
		return image;
	}

	static nab::Image readback_compute(const PipelineCreate& test, VkPipeline pipeline) {
		validate_invariants(test);
		NAB_ASSERT(pipeline != VK_NULL_HANDLE, "compute verification requires a live pipeline");

		const VkDeviceSize byte_count = static_cast<VkDeviceSize>(pipeline_create::kComputeWords) * sizeof(uint32_t);
		Buffer buffer = device_buffer(*test.context, byte_count, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
		NAB_DEFER(destroy_buffer(*test.context, buffer));

		const VkDescriptorPoolSize pool_size { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
		const VkDescriptorPoolCreateInfo pool_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = 1,
			.poolSizeCount = 1,
			.pPoolSizes = &pool_size,
		};
		VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
		NAB_VK(vkCreateDescriptorPool(test.context->device, &pool_info, nullptr, &descriptor_pool));
		NAB_DEFER(vkDestroyDescriptorPool(test.context->device, descriptor_pool, nullptr));

		const VkDescriptorSetAllocateInfo allocate_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = descriptor_pool,
			.descriptorSetCount = 1,
			.pSetLayouts = &test.set_layout,
		};
		VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
		NAB_VK(vkAllocateDescriptorSets(test.context->device, &allocate_info, &descriptor_set));

		const VkDescriptorBufferInfo buffer_info { buffer.buffer, 0, VK_WHOLE_SIZE };
		const VkWriteDescriptorSet write {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &buffer_info,
		};
		vkUpdateDescriptorSets(test.context->device, 1, &write, 0, nullptr);

		submit_and_wait(*test.context, [&](VkCommandBuffer command_buffer) {
			vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
			vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, test.pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);
			vkCmdDispatch(command_buffer, 1, 1, 1);
		});
		const std::vector<uint8_t> bytes = read_buffer(*test.context, buffer, byte_count);
		const nab::Image image = words_image(bytes.data(), bytes.size());

		NAB_ASSERT(bytes.size() == static_cast<size_t>(byte_count), "compute verification readback size must match word buffer");
		return image;
	}

	static void validate_invariants(const PipelineCreate& test) {
		NAB_ASSERT(test.context != nullptr, "pipeline_create test must reference a live context");
		vk::validate_invariants(*test.context);
		NAB_ASSERT(test.set_layout != VK_NULL_HANDLE, "pipeline_create descriptor set layout must be non-null");
		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "pipeline_create pipeline layout must be non-null");
	}

} // namespace nab::vk
