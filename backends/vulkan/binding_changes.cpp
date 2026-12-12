/// Raw Vulkan binding_changes: the drawcalls scene with a pipeline and/or texture switch per draw.
///
/// On Vulkan 1.3, each texture owns a descriptor set in set 1 rebound via vkCmdBindDescriptorSets, and pipelines specialize one shader per index switched via vkCmdBindPipeline.
/// On nab-vulkan-1.4 (NAB_VK14), one bindless set holds every texture array and sampler bound once, while push constants carry each draw's object device address and texture index.

#include "frames.h"
#include "pipelines.h"
#include "tests.h"

#include <nab/tests/binding_changes.h>

#if NAB_VK14
#include <binding_changes_fs_bindless.h>
#include <binding_changes_vs_bindless.h>
#else
#include <binding_changes_fs.h>
#include <binding_changes_vs.h>
#endif

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace nab::vk {

	namespace {

#if NAB_VK14
		// Layout matching BindlessPush in shaders/binding_changes.slang.
		struct BindlessPush {
			VkDeviceAddress object = 0;
			uint32_t texture = 0;
		};
#endif

		struct BindingChanges final : Test {
			Context* context = nullptr;
			binding_changes::Config config;
			Frames frames;
			Buffer vertices;
			Buffer indices;
			Buffer objects;
			std::vector<vk::Image> textures;
			vk::Image target;
			VkSampler sampler = VK_NULL_HANDLE;
			std::array<VkDescriptorSetLayout, 2> set_layouts { };
			VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
			VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
			VkDescriptorSet object_set = VK_NULL_HANDLE;
			VkDescriptorSet bindless_set = VK_NULL_HANDLE;
			VkDeviceAddress objects_address = 0;
			std::vector<VkDescriptorSet> texture_sets;
			std::vector<VkPipeline> pipelines;

			~BindingChanges() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	static void init_resources(BindingChanges& test);
	static void init_descriptors(BindingChanges& test);
	static void init_pipelines(BindingChanges& test);
	static void record_draws(const BindingChanges& test, VkCommandBuffer command_buffer);
	static void validate_invariants(const BindingChanges& test);

	std::unique_ptr<Test> create_binding_changes(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<BindingChanges>();
		test->context = &context;
		test->config = binding_changes::parse(params);
		test->frames = create_frames(context);
		init_resources(*test);
		init_descriptors(*test);
		init_pipelines(*test);

		validate_invariants(*test);
		return test;
	}

	namespace {

		BindingChanges::~BindingChanges() {
			if (context == nullptr || context->device == VK_NULL_HANDLE) { return; }
			const VkDevice device = context->device;
			(void)vkDeviceWaitIdle(device);
			destroy_frames(frames);
			for (const VkPipeline pipeline : pipelines) { vkDestroyPipeline(device, pipeline, nullptr); }
			vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
			vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
			for (const VkDescriptorSetLayout layout : set_layouts) { vkDestroyDescriptorSetLayout(device, layout, nullptr); }
			vkDestroySampler(device, sampler, nullptr);
			for (vk::Image& texture : textures) { destroy_image(*context, texture); }
			destroy_image(*context, target);
			destroy_buffer(*context, vertices);
			destroy_buffer(*context, indices);
			destroy_buffer(*context, objects);
		}

		FrameResult BindingChanges::frame(uint64_t index) {
			validate_invariants(*this);

			FrameResult result;
			if (const std::optional<GpuSample> sample = acquire_frame(frames, index); sample.has_value()) { result.gpu.push_back(*sample); }
			const auto start_time = std::chrono::steady_clock::now();

			const VkCommandBuffer command_buffer = begin_frame(frames);
			image_barrier(command_buffer, target.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			begin_rendering(command_buffer, target.view, config.grid.width, config.grid.height, LoadAction::CLEAR);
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

		std::vector<GpuSample> BindingChanges::drain() {
			validate_invariants(*this);

			return drain_frames(frames);
		}

		nab::Image BindingChanges::readback() {
			validate_invariants(*this);

			NAB_VK(vkDeviceWaitIdle(context->device));
			const nab::Image image = read_image(*context, target);

			NAB_ASSERT(image.width == config.grid.width, "readback image width must match target width");
			NAB_ASSERT(image.height == config.grid.height, "readback image height must match target height");
			return image;
		}

	} // namespace

	// --- helpers ---

	[[nodiscard]] static VkDescriptorSet allocate_descriptor_set(const Context& context, VkDescriptorPool pool, VkDescriptorSetLayout layout) {
		validate_invariants(context);
		NAB_ASSERT(pool != VK_NULL_HANDLE, "descriptor pool must be non-null");
		NAB_ASSERT(layout != VK_NULL_HANDLE, "descriptor set layout must be non-null");

		const VkDescriptorSetAllocateInfo allocate_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = pool,
			.descriptorSetCount = 1,
			.pSetLayouts = &layout,
		};
		VkDescriptorSet set = VK_NULL_HANDLE;
		NAB_VK(vkAllocateDescriptorSets(context.device, &allocate_info, &set));

		NAB_ASSERT(set != VK_NULL_HANDLE, "allocated descriptor set must be non-null");
		return set;
	}

	static void init_resources(BindingChanges& test) {
		NAB_ASSERT(test.context != nullptr, "binding_changes test must reference a live context");
		NAB_ASSERT(test.config.distinct > 0, "distinct resource count must be positive");

		const drawcalls::Config& grid = test.config.grid;
		const std::vector<float> vertex_data = drawcalls::make_vertices(grid);
		const std::vector<uint32_t> index_data = drawcalls::make_indices();
		const std::vector<drawcalls::Object> object_data = drawcalls::make_objects(grid);
		test.vertices = upload_buffer(*test.context, vertex_data.data(), vertex_data.size() * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
		test.indices = upload_buffer(*test.context, index_data.data(), index_data.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
#if NAB_VK14
		test.objects = upload_buffer(*test.context, object_data.data(), object_data.size() * sizeof(drawcalls::Object), VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
		test.objects_address = buffer_address(*test.context, test.objects);
#else
		test.objects = upload_buffer(*test.context, object_data.data(), object_data.size() * sizeof(drawcalls::Object), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
#endif
		test.textures.reserve(test.config.distinct);
		for (uint32_t texture_index = 0; texture_index < test.config.distinct; ++texture_index) {
			const vk::Image image = create_image(*test.context, binding_changes::kTextureSize, binding_changes::kTextureSize, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
			const std::vector<uint32_t> pixels = binding_changes::make_texture(texture_index);
			upload_image(*test.context, image, pixels.data(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			test.textures.push_back(image);
		}
		test.sampler = create_nearest_sampler(*test.context);
		test.target = create_render_target(*test.context, grid.width, grid.height, VK_FORMAT_R8G8B8A8_UNORM);

		NAB_ASSERT(test.textures.size() == test.config.distinct, "created texture count must match distinct count");
		NAB_ASSERT(test.sampler != VK_NULL_HANDLE, "nearest sampler must be non-null");
	}

#if NAB_VK14
	static void init_descriptors(BindingChanges& test) {
		NAB_ASSERT(test.context != nullptr, "binding_changes test must reference a live context");
		NAB_ASSERT(test.sampler != VK_NULL_HANDLE, "sampler must be created before descriptor layouts");

		const VkDevice device = test.context->device;
		// Set 0 holds all sampled images in binding 0 and the immutable sampler in binding 1.
		const std::array<VkDescriptorSetLayoutBinding, 2> bindings { {
			{ 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, test.config.distinct, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &test.sampler },
		} };
		const VkDescriptorSetLayoutCreateInfo set_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = static_cast<uint32_t>(bindings.size()),
			.pBindings = bindings.data(),
		};
		NAB_VK(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &test.set_layouts[0]));

		const VkPushConstantRange push_range { VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(BindlessPush) };
		const VkPipelineLayoutCreateInfo layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = test.set_layouts.data(),
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push_range,
		};
		NAB_VK(vkCreatePipelineLayout(device, &layout_info, nullptr, &test.pipeline_layout));

		const std::array<VkDescriptorPoolSize, 2> pool_sizes { {
			{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, test.config.distinct },
			{ VK_DESCRIPTOR_TYPE_SAMPLER, 1 },
		} };
		const VkDescriptorPoolCreateInfo pool_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = 1,
			.poolSizeCount = static_cast<uint32_t>(pool_sizes.size()),
			.pPoolSizes = pool_sizes.data(),
		};
		NAB_VK(vkCreateDescriptorPool(device, &pool_info, nullptr, &test.descriptor_pool));
		test.bindless_set = allocate_descriptor_set(*test.context, test.descriptor_pool, test.set_layouts[0]);

		std::vector<VkDescriptorImageInfo> image_infos;
		image_infos.reserve(test.textures.size());
		for (const vk::Image& texture : test.textures) { image_infos.push_back({ .imageView = texture.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }); }
		const VkWriteDescriptorSet write {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = test.bindless_set,
			.dstBinding = 0,
			.descriptorCount = test.config.distinct,
			.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
			.pImageInfo = image_infos.data(),
		};
		vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "binding_changes pipeline layout must be non-null");
		NAB_ASSERT(test.bindless_set != VK_NULL_HANDLE, "bindless descriptor set must be non-null");
	}
#else
	static void init_descriptor_sets(BindingChanges& test) {
		NAB_ASSERT(test.context != nullptr, "binding_changes test must reference a live context");
		NAB_ASSERT(test.descriptor_pool != VK_NULL_HANDLE, "descriptor pool must exist before allocating sets");

		const VkDevice device = test.context->device;
		test.object_set = allocate_descriptor_set(*test.context, test.descriptor_pool, test.set_layouts[0]);
		const VkDescriptorBufferInfo object_buffer { test.objects.buffer, 0, VK_WHOLE_SIZE };
		const VkWriteDescriptorSet object_write {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = test.object_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &object_buffer,
		};
		vkUpdateDescriptorSets(device, 1, &object_write, 0, nullptr);

		test.texture_sets.reserve(test.textures.size());
		for (const vk::Image& texture : test.textures) {
			const VkDescriptorSet set = allocate_descriptor_set(*test.context, test.descriptor_pool, test.set_layouts[1]);
			const VkDescriptorImageInfo image_info {
				.imageView = texture.view,
				.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			};
			const VkWriteDescriptorSet write {
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = set,
				.dstBinding = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
				.pImageInfo = &image_info,
			};
			vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
			test.texture_sets.push_back(set);
		}

		NAB_ASSERT(test.object_set != VK_NULL_HANDLE, "object descriptor set must be non-null");
		NAB_ASSERT(test.texture_sets.size() == test.textures.size(), "texture descriptor set count must match textures");
	}

	static void init_descriptors(BindingChanges& test) {
		NAB_ASSERT(test.context != nullptr, "binding_changes test must reference a live context");
		NAB_ASSERT(test.sampler != VK_NULL_HANDLE, "sampler must be created before descriptor layouts");

		const VkDevice device = test.context->device;
		const VkDescriptorSetLayoutBinding object_binding { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT };
		const VkDescriptorSetLayoutCreateInfo object_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = 1,
			.pBindings = &object_binding,
		};
		NAB_VK(vkCreateDescriptorSetLayout(device, &object_info, nullptr, &test.set_layouts[0]));

		const std::array<VkDescriptorSetLayoutBinding, 2> texture_bindings { {
			{ 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &test.sampler },
		} };
		const VkDescriptorSetLayoutCreateInfo texture_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = static_cast<uint32_t>(texture_bindings.size()),
			.pBindings = texture_bindings.data(),
		};
		NAB_VK(vkCreateDescriptorSetLayout(device, &texture_info, nullptr, &test.set_layouts[1]));

		const VkPushConstantRange push_range { VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t) };
		const VkPipelineLayoutCreateInfo layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = static_cast<uint32_t>(test.set_layouts.size()),
			.pSetLayouts = test.set_layouts.data(),
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push_range,
		};
		NAB_VK(vkCreatePipelineLayout(device, &layout_info, nullptr, &test.pipeline_layout));

		const std::array<VkDescriptorPoolSize, 3> pool_sizes { {
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 },
			{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, test.config.distinct },
			{ VK_DESCRIPTOR_TYPE_SAMPLER, test.config.distinct },
		} };
		const VkDescriptorPoolCreateInfo pool_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = 1 + test.config.distinct,
			.poolSizeCount = static_cast<uint32_t>(pool_sizes.size()),
			.pPoolSizes = pool_sizes.data(),
		};
		NAB_VK(vkCreateDescriptorPool(device, &pool_info, nullptr, &test.descriptor_pool));
		init_descriptor_sets(test);

		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "binding_changes pipeline layout must be non-null");
		NAB_ASSERT(test.descriptor_pool != VK_NULL_HANDLE, "binding_changes descriptor pool must be non-null");
	}
#endif

	static void init_pipelines(BindingChanges& test) {
		NAB_ASSERT(test.context != nullptr, "binding_changes test must reference a live context");
		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "pipeline layout must exist before creating pipelines");

		test.pipelines.reserve(test.config.distinct);
		for (uint32_t pipeline_index = 0; pipeline_index < test.config.distinct; ++pipeline_index) {
			const GraphicsPipelineConfig pipeline_config {
				.layout = test.pipeline_layout,
#if NAB_VK14
				.vertex_shader = NAB_SPIRV(binding_changes_vs_bindless),
				.fragment_shader = NAB_SPIRV(binding_changes_fs_bindless),
#else
				.vertex_shader = NAB_SPIRV(binding_changes_vs),
				.fragment_shader = NAB_SPIRV(binding_changes_fs),
#endif
				.fragment_specialization = &pipeline_index,
				.vertex_layout = VertexLayout::FLOAT2,
			};
			test.pipelines.push_back(create_graphics_pipeline(*test.context, pipeline_config));
		}

		NAB_ASSERT(test.pipelines.size() == test.config.distinct, "created pipeline count must match distinct count");
	}

#if NAB_VK14
	static void record_draws(const BindingChanges& test, VkCommandBuffer command_buffer) {
		validate_invariants(test);
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "draw recording requires a non-null command buffer");

		const uint32_t draw_count = test.config.grid.draws;
		uint32_t bound_pipeline = UINT32_MAX;
		for (uint32_t i = 0; i < draw_count; ++i) {
			const uint32_t pipeline_index = binding_changes::pipeline_of(test.config, i);
			if (pipeline_index != bound_pipeline) {
				vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.pipelines[pipeline_index]);
				if (bound_pipeline == UINT32_MAX) { vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.pipeline_layout, 0, 1, &test.bindless_set, 0, nullptr); }
				bound_pipeline = pipeline_index;
			}
			const BindlessPush push {
				.object = test.objects_address + static_cast<VkDeviceSize>(i) * sizeof(drawcalls::Object),
				.texture = binding_changes::texture_of(test.config, i),
			};
			vkCmdPushConstants(command_buffer, test.pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
			vkCmdDrawIndexed(command_buffer, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), 0);
		}
	}
#else
	static void record_draws(const BindingChanges& test, VkCommandBuffer command_buffer) {
		validate_invariants(test);
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "draw recording requires a non-null command buffer");

		const uint32_t draw_count = test.config.grid.draws;
		uint32_t bound_pipeline = UINT32_MAX;
		uint32_t bound_texture = UINT32_MAX;
		for (uint32_t i = 0; i < draw_count; ++i) {
			const uint32_t pipeline_index = binding_changes::pipeline_of(test.config, i);
			const uint32_t texture_index = binding_changes::texture_of(test.config, i);
			if (pipeline_index != bound_pipeline) {
				vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.pipelines[pipeline_index]);
				if (bound_pipeline == UINT32_MAX) { vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.pipeline_layout, 0, 1, &test.object_set, 0, nullptr); }
				bound_pipeline = pipeline_index;
			}
			if (texture_index != bound_texture) {
				vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.pipeline_layout, 1, 1, &test.texture_sets[texture_index], 0, nullptr);
				bound_texture = texture_index;
			}
			vkCmdPushConstants(command_buffer, test.pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &i);
			vkCmdDrawIndexed(command_buffer, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), 0);
		}
	}
#endif

	static void validate_invariants(const BindingChanges& test) {
		NAB_ASSERT(test.context != nullptr, "binding_changes test must reference a live context");
		vk::validate_invariants(*test.context);
		vk::validate_invariants(test.frames);
		vk::validate_invariants(test.vertices);
		vk::validate_invariants(test.indices);
		vk::validate_invariants(test.objects);
		vk::validate_invariants(test.target);
		NAB_ASSERT(test.config.distinct > 0, "distinct resource count must be positive");
		NAB_ASSERT(test.textures.size() == test.config.distinct, "texture count must match distinct count");
		NAB_ASSERT(test.pipelines.size() == test.config.distinct, "pipeline count must match distinct count");
		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "pipeline layout must be non-null");
#if NAB_VK14
		NAB_ASSERT(test.bindless_set != VK_NULL_HANDLE, "Vulkan 1.4 binding_changes requires a bindless descriptor set");
		NAB_ASSERT(test.objects_address != 0, "Vulkan 1.4 binding_changes requires an object device address");
#else
		NAB_ASSERT(test.object_set != VK_NULL_HANDLE, "Vulkan 1.3 binding_changes requires an object descriptor set");
		NAB_ASSERT(test.texture_sets.size() == test.config.distinct, "texture descriptor set count must match distinct count");
#endif
	}

} // namespace nab::vk
