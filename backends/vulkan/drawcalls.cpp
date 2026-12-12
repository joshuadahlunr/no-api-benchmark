/// Raw Vulkan drawcalls: the reference baseline every other backend's CPU overhead is measured against.
///
/// Uses one descriptor set bound once, dynamic rendering, synchronization2, device-level volk pointers, per-frame command pool resets, and two frames in flight.
/// On nab-vulkan-1.4 (NAB_VK14), push constants carry buffer device addresses directly with no descriptor sets: the draw's object address for push/native, or the object array base for baseinstance and indirect.

#include "frames.h"
#include "pipelines.h"
#include "tests.h"

#include <nab/tests/drawcalls.h>

#include <drawcalls_fs.h>
#if NAB_VK14
#include <drawcalls_vs_instance_pointer.h>
#include <drawcalls_vs_pointer.h>
#else
#include <drawcalls_vs_instance.h>
#include <drawcalls_vs_push.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace nab::vk {

	namespace {

		enum class DrawVariant : uint8_t {
			PUSH,
			BASE_INSTANCE,
			INDIRECT,
		};

		struct Drawcalls final : Test {
			Context* context = nullptr;
			drawcalls::Config config;
			Frames frames;
			Buffer vertices;
			Buffer indices;
			Buffer objects;
			Buffer indirect;
			vk::Image target;
			VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
			VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
			VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
			VkDeviceAddress objects_address = 0;
			VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
			VkPipeline pipeline = VK_NULL_HANDLE;
			DrawVariant variant = DrawVariant::PUSH;

			~Drawcalls() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static DrawVariant select_variant(const drawcalls::Config& config, const Context& context);
	static void init_buffers(Drawcalls& test);
#if !NAB_VK14
	static void init_object_descriptors(Drawcalls& test);
#endif
	static void init_pipeline(Drawcalls& test);
	static void record_draws(const Drawcalls& test, VkCommandBuffer command_buffer);
	static void validate_invariants(const Drawcalls& test);

	std::unique_ptr<Test> create_drawcalls(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<Drawcalls>();
		test->context = &context;
		test->config = drawcalls::parse(params);
		test->variant = select_variant(test->config, context);
		test->frames = create_frames(context);
		init_buffers(*test);
		init_pipeline(*test);
		test->target = create_render_target(context, test->config.width, test->config.height, VK_FORMAT_R8G8B8A8_UNORM);

		validate_invariants(*test);
		return test;
	}

	namespace {

		Drawcalls::~Drawcalls() {
			if (context == nullptr || context->device == VK_NULL_HANDLE) { return; }
			const VkDevice device = context->device;
			(void)vkDeviceWaitIdle(device);
			destroy_frames(frames);
			vkDestroyPipeline(device, pipeline, nullptr);
			vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
			vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
			vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
			destroy_image(*context, target);
			destroy_buffer(*context, vertices);
			destroy_buffer(*context, indices);
			destroy_buffer(*context, objects);
			destroy_buffer(*context, indirect);
		}

		FrameResult Drawcalls::frame(uint64_t index) {
			validate_invariants(*this);

			FrameResult result;
			if (const std::optional<GpuSample> sample = acquire_frame(frames, index); sample.has_value()) { result.gpu.push_back(*sample); }
			const auto start_time = std::chrono::steady_clock::now();

			const VkCommandBuffer command_buffer = begin_frame(frames);
			image_barrier(command_buffer, target.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			begin_rendering(command_buffer, target.view, config.width, config.height, LoadAction::CLEAR);
			vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
#if NAB_VK14
			if (variant != DrawVariant::PUSH) { vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(VkDeviceAddress), &objects_address); }
#else
			vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);
#endif
			const VkDeviceSize zero_offset = 0;
			vkCmdBindVertexBuffers(command_buffer, 0, 1, &vertices.buffer, &zero_offset);
			vkCmdBindIndexBuffer(command_buffer, indices.buffer, 0, VK_INDEX_TYPE_UINT32);
			record_draws(*this, command_buffer);
			vkCmdEndRendering(command_buffer);
			submit_frame(frames);

			result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

			NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
			return result;
		}

		std::vector<GpuSample> Drawcalls::drain() {
			validate_invariants(*this);

			return drain_frames(frames);
		}

		nab::Image Drawcalls::readback() {
			validate_invariants(*this);

			NAB_VK(vkDeviceWaitIdle(context->device));
			const nab::Image image = read_image(*context, target);

			NAB_ASSERT(image.width == config.width, "readback image width must match target width");
			NAB_ASSERT(image.height == config.height, "readback image height must match target height");
			return image;
		}

	} // namespace

	// --- helpers ---

	static DrawVariant select_variant(const drawcalls::Config& config, const Context& context) {
		validate_invariants(context);
		NAB_ASSERT(config.draws > 0, "drawcalls draw count must be positive");

		// Raw Vulkan uses push constants as its idiomatic per-draw data path.
		DrawVariant variant = DrawVariant::INDIRECT;
		if (config.variant == "push" || config.variant == "native") {
			variant = DrawVariant::PUSH;
		} else if (config.variant == "baseinstance") {
			variant = DrawVariant::BASE_INSTANCE;
		}

		if (variant == DrawVariant::INDIRECT && context.features.multiDrawIndirect == VK_FALSE) { throw Unsupported("device lacks multiDrawIndirect"); }
		if (variant == DrawVariant::INDIRECT && context.features.drawIndirectFirstInstance == VK_FALSE) { throw Unsupported("device lacks drawIndirectFirstInstance"); }
		return variant;
	}

	static void init_buffers(Drawcalls& test) {
		NAB_ASSERT(test.context != nullptr, "drawcalls test must reference a live context");
		NAB_ASSERT(test.config.draws > 0, "drawcalls draw count must be positive");

		const std::vector<float> vertex_data = drawcalls::make_vertices(test.config);
		const std::vector<uint32_t> index_data = drawcalls::make_indices();
		const std::vector<drawcalls::Object> object_data = drawcalls::make_objects(test.config);
		test.vertices = upload_buffer(*test.context, vertex_data.data(), vertex_data.size() * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
		test.indices = upload_buffer(*test.context, index_data.data(), index_data.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
#if NAB_VK14
		test.objects = upload_buffer(*test.context, object_data.data(), object_data.size() * sizeof(drawcalls::Object), VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
		test.objects_address = buffer_address(*test.context, test.objects);
#else
		test.objects = upload_buffer(*test.context, object_data.data(), object_data.size() * sizeof(drawcalls::Object), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
#endif
		if (test.variant == DrawVariant::INDIRECT) {
			const std::vector<drawcalls::DrawIndexedIndirect> commands = drawcalls::make_indirect(test.config);
			test.indirect = upload_buffer(*test.context, commands.data(), commands.size() * sizeof(drawcalls::DrawIndexedIndirect), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
		}

		validate_invariants(test.vertices);
		validate_invariants(test.indices);
		validate_invariants(test.objects);
	}

#if !NAB_VK14
	static void init_object_descriptors(Drawcalls& test) {
		NAB_ASSERT(test.context != nullptr, "drawcalls test must reference a live context");
		validate_invariants(test.objects);

		const VkDescriptorSetLayoutBinding binding {
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
		};
		const VkDescriptorSetLayoutCreateInfo set_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = 1,
			.pBindings = &binding,
		};
		NAB_VK(vkCreateDescriptorSetLayout(test.context->device, &set_info, nullptr, &test.set_layout));

		const VkDescriptorPoolSize pool_size { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
		const VkDescriptorPoolCreateInfo pool_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = 1,
			.poolSizeCount = 1,
			.pPoolSizes = &pool_size,
		};
		NAB_VK(vkCreateDescriptorPool(test.context->device, &pool_info, nullptr, &test.descriptor_pool));

		const VkDescriptorSetAllocateInfo allocate_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = test.descriptor_pool,
			.descriptorSetCount = 1,
			.pSetLayouts = &test.set_layout,
		};
		NAB_VK(vkAllocateDescriptorSets(test.context->device, &allocate_info, &test.descriptor_set));

		const VkDescriptorBufferInfo buffer_info { test.objects.buffer, 0, VK_WHOLE_SIZE };
		const VkWriteDescriptorSet write {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = test.descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &buffer_info,
		};
		vkUpdateDescriptorSets(test.context->device, 1, &write, 0, nullptr);

		NAB_ASSERT(test.set_layout != VK_NULL_HANDLE, "drawcalls descriptor set layout must be non-null");
		NAB_ASSERT(test.descriptor_set != VK_NULL_HANDLE, "drawcalls descriptor set must be non-null");
	}
#endif

	static void init_pipeline(Drawcalls& test) {
		NAB_ASSERT(test.context != nullptr, "drawcalls test must reference a live context");
		validate_invariants(test.objects);

#if NAB_VK14
		const VkPushConstantRange push_range { VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(VkDeviceAddress) };
		const VkPipelineLayoutCreateInfo layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push_range,
		};
		NAB_VK(vkCreatePipelineLayout(test.context->device, &layout_info, nullptr, &test.pipeline_layout));
		const Spirv vertex_shader = test.variant == DrawVariant::PUSH ? NAB_SPIRV(drawcalls_vs_pointer) : NAB_SPIRV(drawcalls_vs_instance_pointer);
#else
		init_object_descriptors(test);
		const VkPushConstantRange push_range { VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t) };
		const VkPipelineLayoutCreateInfo layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &test.set_layout,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push_range,
		};
		NAB_VK(vkCreatePipelineLayout(test.context->device, &layout_info, nullptr, &test.pipeline_layout));
		const Spirv vertex_shader = test.variant == DrawVariant::PUSH ? NAB_SPIRV(drawcalls_vs_push) : NAB_SPIRV(drawcalls_vs_instance);
#endif
		test.pipeline = create_graphics_pipeline(*test.context,
			{
				.layout = test.pipeline_layout,
				.vertex_shader = vertex_shader,
				.fragment_shader = NAB_SPIRV(drawcalls_fs),
				.vertex_layout = VertexLayout::FLOAT2,
			});

		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "drawcalls pipeline layout must be non-null");
		NAB_ASSERT(test.pipeline != VK_NULL_HANDLE, "drawcalls pipeline must be non-null");
	}

	static void record_draws(const Drawcalls& test, VkCommandBuffer command_buffer) {
		validate_invariants(test);
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "draw recording requires a non-null command buffer");

		const uint32_t draw_count = test.config.draws;
		// clang-format off
		switch (test.variant) {
		break; case DrawVariant::PUSH:
			for (uint32_t i = 0; i < draw_count; ++i) {
#if NAB_VK14
				const VkDeviceAddress object_address = test.objects_address + static_cast<VkDeviceSize>(i) * sizeof(drawcalls::Object);
				vkCmdPushConstants(command_buffer, test.pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(object_address), &object_address);
#else
				vkCmdPushConstants(command_buffer, test.pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &i);
#endif
				vkCmdDrawIndexed(command_buffer, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), 0);
			}
		break; case DrawVariant::BASE_INSTANCE:
			for (uint32_t i = 0; i < draw_count; ++i) { vkCmdDrawIndexed(command_buffer, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), i); }
		break; case DrawVariant::INDIRECT: {
			// Split large indirect draws into chunks capped by maxDrawIndirectCount.
			const uint32_t chunk_limit = std::max<uint32_t>(1, test.context->properties.limits.maxDrawIndirectCount);
			for (uint32_t first = 0; first < draw_count; first += chunk_limit) {
				const uint32_t count = std::min(chunk_limit, draw_count - first);
				vkCmdDrawIndexedIndirect(command_buffer, test.indirect.buffer, static_cast<VkDeviceSize>(first) * sizeof(drawcalls::DrawIndexedIndirect), count, sizeof(drawcalls::DrawIndexedIndirect));
			}
		}
		}
		// clang-format on
	}

	static void validate_invariants(const Drawcalls& test) {
		NAB_ASSERT(test.context != nullptr, "drawcalls test must reference a live context");
		vk::validate_invariants(*test.context);
		vk::validate_invariants(test.frames);
		vk::validate_invariants(test.vertices);
		vk::validate_invariants(test.indices);
		vk::validate_invariants(test.objects);
		vk::validate_invariants(test.target);
		NAB_ASSERT(test.config.draws > 0, "drawcalls draw count must be positive");
		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "drawcalls pipeline layout must be non-null");
		NAB_ASSERT(test.pipeline != VK_NULL_HANDLE, "drawcalls pipeline must be non-null");
#if NAB_VK14
		NAB_ASSERT(test.objects_address != 0, "Vulkan 1.4 drawcalls requires a non-zero object buffer address");
#else
		NAB_ASSERT(test.descriptor_set != VK_NULL_HANDLE, "Vulkan 1.3 drawcalls requires a descriptor set");
#endif
		if (test.variant == DrawVariant::INDIRECT) { vk::validate_invariants(test.indirect); }
	}

} // namespace nab::vk
