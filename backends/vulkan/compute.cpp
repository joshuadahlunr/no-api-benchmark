/// Raw Vulkan compute tests: dispatch_chain and kernels (reduce, scan, sort, sgemm, cornell, gpt2) driven from nab/tests/compute_plan.h.
///
/// On Vulkan 1.3, each active slot mask gets a compact storage-buffer descriptor set layout with prebuilt descriptor sets per distinct (mask, slots) and 16-byte push constants.
/// On nab-vulkan-1.4 (NAB_VK14), zero descriptor sets are bound and a 48-byte push constant block carries buffer device addresses alongside the four shader parameters.

#include "frames.h"
#include "pipelines.h"
#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/compute_plan.h>

#if NAB_VK14
#include <kernel_chainDependentBda.h>
#include <kernel_chainIndependentBda.h>
#include <kernel_gptAttentionBda.h>
#include <kernel_gptEmbedBda.h>
#include <kernel_gptLayerNormBda.h>
#include <kernel_gptLogitsBda.h>
#include <kernel_gptMatmulBda.h>
#include <kernel_gptMatvecBda.h>
#include <kernel_pathTraceBda.h>
#include <kernel_reduceFinalBda.h>
#include <kernel_reducePartialBda.h>
#include <kernel_scanAddBda.h>
#include <kernel_scanBlockBda.h>
#include <kernel_scanBlockInPlaceBda.h>
#include <kernel_scanSumsBda.h>
#include <kernel_sgemmBda.h>
#include <kernel_sortHistogramBda.h>
#include <kernel_sortScatterBda.h>
#else
#include <kernel_chainDependent.h>
#include <kernel_chainIndependent.h>
#include <kernel_gptAttention.h>
#include <kernel_gptEmbed.h>
#include <kernel_gptLayerNorm.h>
#include <kernel_gptLogits.h>
#include <kernel_gptMatmul.h>
#include <kernel_gptMatvec.h>
#include <kernel_pathTrace.h>
#include <kernel_reduceFinal.h>
#include <kernel_reducePartial.h>
#include <kernel_scanAdd.h>
#include <kernel_scanBlock.h>
#include <kernel_scanBlockInPlace.h>
#include <kernel_scanSums.h>
#include <kernel_sgemm.h>
#include <kernel_sortHistogram.h>
#include <kernel_sortScatter.h>
#endif

#include <array>
#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace nab::vk {

	namespace {

#if NAB_VK14
		struct KernelPush {
			std::array<VkDeviceAddress, compute::kSlots> slots { };
			std::array<uint32_t, 4> params { };
		};
		static_assert(sizeof(KernelPush) == 48);

		constexpr VkBufferUsageFlags kStorageUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
#else
		using SlotMask = std::array<bool, compute::kSlots>;

		struct MaskLayouts {
			VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
			VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
		};

		struct DescriptorSetKey {
			SlotMask mask { };
			std::array<int, compute::kSlots> slots { };

			auto operator<=>(const DescriptorSetKey&) const = default;
		};

		constexpr VkBufferUsageFlags kStorageUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
#endif

		struct Compute final : Test {
			Context* context = nullptr;
			compute::Plan plan;
			Frames frames;
			std::vector<Buffer> buffers;
			std::array<VkPipeline, compute::kKernelCount> pipelines { };
#if NAB_VK14
			VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
			std::vector<KernelPush> step_push;
#else
			std::vector<VkDescriptorSetLayout> set_layouts;
			std::vector<VkPipelineLayout> pipeline_layouts;
			std::array<VkPipelineLayout, compute::kKernelCount> kernel_layouts { };
			VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
			std::vector<VkDescriptorSet> step_sets;
#endif

			~Compute() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	static void init_buffers(Compute& test);
	static void init_pipelines_and_bindings(Compute& test);
	static void record_steps(const Compute& test, VkCommandBuffer command_buffer);
	static void validate_invariants(const Compute& test);

	std::unique_ptr<Test> create_compute(Context& context, const std::string& test_name, const Params& params) {
		validate_invariants(context);
		NAB_ASSERT(!test_name.empty(), "compute test name must be non-empty");

		auto test = std::make_unique<Compute>();
		test->context = &context;
		test->plan = compute::plan(test_name, params);
		test->frames = create_frames(context);
		init_buffers(*test);
		init_pipelines_and_bindings(*test);

		validate_invariants(*test);
		return test;
	}

	namespace {

		Compute::~Compute() {
			if (context == nullptr || context->device == VK_NULL_HANDLE) { return; }
			const VkDevice device = context->device;
			(void)vkDeviceWaitIdle(device);
			destroy_frames(frames);
			for (const VkPipeline pipeline : pipelines) {
				if (pipeline != VK_NULL_HANDLE) { vkDestroyPipeline(device, pipeline, nullptr); }
			}
#if NAB_VK14
			vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
#else
			for (const VkPipelineLayout layout : pipeline_layouts) { vkDestroyPipelineLayout(device, layout, nullptr); }
			vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
			for (const VkDescriptorSetLayout layout : set_layouts) { vkDestroyDescriptorSetLayout(device, layout, nullptr); }
#endif
			for (Buffer& buffer : buffers) { destroy_buffer(*context, buffer); }
		}

		FrameResult Compute::frame(uint64_t index) {
			validate_invariants(*this);

			FrameResult result;
			if (const std::optional<GpuSample> sample = acquire_frame(frames, index); sample.has_value()) { result.gpu.push_back(*sample); }
			const auto start_time = std::chrono::steady_clock::now();

			const VkCommandBuffer command_buffer = begin_frame(frames);
			compute_barrier(command_buffer); // order against the previous frame writing the same buffers
			record_steps(*this, command_buffer);
			submit_frame(frames);

			result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

			NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
			return result;
		}

		std::vector<GpuSample> Compute::drain() {
			validate_invariants(*this);

			return drain_frames(frames);
		}

		nab::Image Compute::readback() {
			validate_invariants(*this);

			NAB_VK(vkDeviceWaitIdle(context->device));
			const auto result_index = static_cast<size_t>(plan.result);
			const std::vector<uint8_t> bytes = read_buffer(*context, buffers[result_index], plan.result_bytes);
			const nab::Image image = words_image(bytes.data(), bytes.size());

			NAB_ASSERT(bytes.size() == static_cast<size_t>(plan.result_bytes), "readback bytes must match plan result size");
			return image;
		}

	} // namespace

	// --- helpers ---

#if NAB_VK14
#define NAB_KERNEL_SPV(symbol) \
	Spirv { kernel_##symbol##Bda, sizeof(kernel_##symbol##Bda) }
#else
#define NAB_KERNEL_SPV(symbol) \
	Spirv { kernel_##symbol, sizeof(kernel_##symbol) }
#endif

	static constexpr std::array<Spirv, compute::kKernelCount> kKernelSpirv { {
		NAB_KERNEL_SPV(chainDependent),
		NAB_KERNEL_SPV(chainIndependent),
		NAB_KERNEL_SPV(reducePartial),
		NAB_KERNEL_SPV(reduceFinal),
		NAB_KERNEL_SPV(scanBlock),
		NAB_KERNEL_SPV(scanBlockInPlace),
		NAB_KERNEL_SPV(scanSums),
		NAB_KERNEL_SPV(scanAdd),
		NAB_KERNEL_SPV(sortHistogram),
		NAB_KERNEL_SPV(sortScatter),
		NAB_KERNEL_SPV(sgemm),
		NAB_KERNEL_SPV(pathTrace),
		NAB_KERNEL_SPV(gptEmbed),
		NAB_KERNEL_SPV(gptLayerNorm),
		NAB_KERNEL_SPV(gptMatmul),
		NAB_KERNEL_SPV(gptMatvec),
		NAB_KERNEL_SPV(gptAttention),
		NAB_KERNEL_SPV(gptLogits),
	} };
	static_assert(static_cast<size_t>(compute::Kernel::ChainDependent) == 0);
	static_assert(static_cast<size_t>(compute::Kernel::GptLogits) == 17);
	static_assert(kKernelSpirv.size() == compute::kKernelCount);

	[[nodiscard]] static Spirv kernel_spirv(compute::Kernel kernel) {
		const auto index = static_cast<size_t>(kernel);
		NAB_ASSERT(index < kKernelSpirv.size(), "compute kernel index out of range");

		const Spirv spirv = kKernelSpirv[index];

		NAB_ASSERT(spirv.data != nullptr, "kernel SPIR-V bytecode must be non-null");
		NAB_ASSERT(spirv.size_bytes > 0, "kernel SPIR-V size must be positive");
		return spirv;
	}

#if !NAB_VK14
	static constexpr std::array<SlotMask, compute::kKernelCount> kKernelMasks { {
		{ true, false, false, false }, // ChainDependent
		{ true, false, false, false }, // ChainIndependent
		{ true, true, false, false }, // ReducePartial
		{ false, true, true, false }, // ReduceFinal
		{ true, true, true, false }, // ScanBlock
		{ false, true, true, false }, // ScanBlockInPlace
		{ false, false, true, false }, // ScanSums
		{ false, true, true, false }, // ScanAdd
		{ true, true, false, false }, // SortHistogram
		{ true, true, false, true }, // SortScatter
		{ true, true, true, false }, // Sgemm
		{ true, true, true, false }, // PathTrace
		{ true, true, true, true }, // GptEmbed
		{ true, true, true, true }, // GptLayerNorm
		{ true, true, true, true }, // GptMatmul
		{ true, true, true, true }, // GptMatvec
		{ true, true, false, false }, // GptAttention
		{ true, true, true, false }, // GptLogits
	} };
	static_assert(kKernelMasks.size() == compute::kKernelCount);

	[[nodiscard]] static SlotMask kernel_mask(compute::Kernel kernel) {
		const auto index = static_cast<size_t>(kernel);
		NAB_ASSERT(index < kKernelMasks.size(), "compute kernel index out of range");

		return kKernelMasks[index];
	}
#endif

	static void init_buffers(Compute& test) {
		NAB_ASSERT(test.context != nullptr, "compute test must reference a live context");
		NAB_ASSERT(!test.plan.buffers.empty(), "compute plan must declare at least one buffer");

		test.buffers.reserve(test.plan.buffers.size());
		for (const compute::Buffer& spec : test.plan.buffers) {
			if (spec.init.empty()) {
				test.buffers.push_back(device_buffer(*test.context, spec.bytes, kStorageUsage));
			} else {
				test.buffers.push_back(upload_buffer(*test.context, spec.init.data(), spec.bytes, kStorageUsage));
			}
		}

		NAB_ASSERT(test.buffers.size() == test.plan.buffers.size(), "created buffer count must match compute plan");
	}

#if NAB_VK14
	static void init_pipelines_and_bindings(Compute& test) {
		NAB_ASSERT(test.context != nullptr, "compute test must reference a live context");
		NAB_ASSERT(!test.buffers.empty(), "compute buffers must exist before resolving device addresses");

		std::vector<VkDeviceAddress> addresses;
		addresses.reserve(test.buffers.size());
		for (const Buffer& buffer : test.buffers) { addresses.push_back(buffer_address(*test.context, buffer)); }

		const VkPushConstantRange push_range { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(KernelPush) };
		const VkPipelineLayoutCreateInfo layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push_range,
		};
		NAB_VK(vkCreatePipelineLayout(test.context->device, &layout_info, nullptr, &test.pipeline_layout));

		for (const compute::Kernel kernel : test.plan.kernels) {
			const Spirv spirv = kernel_spirv(kernel);
			test.pipelines[static_cast<size_t>(kernel)] = create_compute_pipeline(*test.context, test.pipeline_layout, spirv.data, spirv.size_bytes);
		}

		test.step_push.reserve(test.plan.steps.size());
		for (const compute::Step& step : test.plan.steps) {
			KernelPush push;
			for (uint32_t i = 0; i < compute::kSlots; ++i) { push.slots[i] = step.slots[i] >= 0 ? addresses[static_cast<size_t>(step.slots[i])] : 0; }
			push.params = step.params;
			test.step_push.push_back(push);
		}

		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "compute pipeline layout must be non-null");
		NAB_ASSERT(test.step_push.size() == test.plan.steps.size(), "push constant array must match dispatch step count");
	}
#else
	[[nodiscard]] static MaskLayouts find_or_create_mask_layouts(Compute& test, std::map<SlotMask, MaskLayouts>& layouts, const SlotMask& mask) {
		NAB_ASSERT(test.context != nullptr, "compute test must reference a live context");

		MaskLayouts& entry = layouts[mask];
		if (entry.set_layout != VK_NULL_HANDLE) { return entry; }
		std::array<VkDescriptorSetLayoutBinding, compute::kSlots> bindings { };
		uint32_t binding_count = 0;
		for (uint32_t i = 0; i < compute::kSlots; ++i) {
			if (mask[i]) {
				bindings[binding_count++] = {
					.binding = i,
					.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
					.descriptorCount = 1,
					.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
				};
			}
		}
		const VkDescriptorSetLayoutCreateInfo set_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = binding_count,
			.pBindings = bindings.data(),
		};
		NAB_VK(vkCreateDescriptorSetLayout(test.context->device, &set_info, nullptr, &entry.set_layout));

		const VkPushConstantRange push_range { VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 * sizeof(uint32_t) };
		const VkPipelineLayoutCreateInfo layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &entry.set_layout,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push_range,
		};
		NAB_VK(vkCreatePipelineLayout(test.context->device, &layout_info, nullptr, &entry.pipeline_layout));
		test.set_layouts.push_back(entry.set_layout);
		test.pipeline_layouts.push_back(entry.pipeline_layout);

		NAB_ASSERT(entry.set_layout != VK_NULL_HANDLE, "created mask descriptor set layout must be non-null");
		NAB_ASSERT(entry.pipeline_layout != VK_NULL_HANDLE, "created mask pipeline layout must be non-null");
		return entry;
	}

	static void init_descriptor_sets(Compute& test, const std::map<SlotMask, MaskLayouts>& layouts) {
		NAB_ASSERT(test.context != nullptr, "compute test must reference a live context");
		NAB_ASSERT(!test.plan.steps.empty(), "compute plan must have at least one dispatch step");

		// Allocate one descriptor set per distinct (active mask, buffer slots) combination.
		std::map<DescriptorSetKey, VkDescriptorSet> sets;
		uint32_t total_descriptors = 0;
		for (const compute::Step& step : test.plan.steps) {
			const SlotMask mask = kernel_mask(step.kernel);
			const auto [iterator, inserted] = sets.emplace(DescriptorSetKey { mask, step.slots }, VK_NULL_HANDLE);
			(void)iterator;
			if (inserted) {
				for (const bool active : mask) {
					if (active) { ++total_descriptors; }
				}
			}
		}

		const VkDescriptorPoolSize pool_size { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total_descriptors };
		const VkDescriptorPoolCreateInfo pool_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = static_cast<uint32_t>(sets.size()),
			.poolSizeCount = 1,
			.pPoolSizes = &pool_size,
		};
		NAB_VK(vkCreateDescriptorPool(test.context->device, &pool_info, nullptr, &test.descriptor_pool));

		for (auto& [key, set] : sets) {
			const VkDescriptorSetLayout set_layout = layouts.at(key.mask).set_layout;
			const VkDescriptorSetAllocateInfo allocate_info {
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = test.descriptor_pool,
				.descriptorSetCount = 1,
				.pSetLayouts = &set_layout,
			};
			NAB_VK(vkAllocateDescriptorSets(test.context->device, &allocate_info, &set));
			std::array<VkDescriptorBufferInfo, compute::kSlots> buffer_infos { };
			std::array<VkWriteDescriptorSet, compute::kSlots> writes { };
			uint32_t write_count = 0;
			for (uint32_t i = 0; i < compute::kSlots; ++i) {
				if (!key.mask[i]) { continue; }
				const auto buffer_index = static_cast<size_t>(key.slots[i]);
				buffer_infos[write_count] = { test.buffers[buffer_index].buffer, 0, VK_WHOLE_SIZE };
				writes[write_count] = {
					.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
					.dstSet = set,
					.dstBinding = i,
					.descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
					.pBufferInfo = &buffer_infos[write_count],
				};
				++write_count;
			}
			vkUpdateDescriptorSets(test.context->device, write_count, writes.data(), 0, nullptr);
		}

		test.step_sets.reserve(test.plan.steps.size());
		for (const compute::Step& step : test.plan.steps) { test.step_sets.push_back(sets.at(DescriptorSetKey { kernel_mask(step.kernel), step.slots })); }

		NAB_ASSERT(test.descriptor_pool != VK_NULL_HANDLE, "compute descriptor pool must be non-null");
		NAB_ASSERT(test.step_sets.size() == test.plan.steps.size(), "descriptor set array must match dispatch step count");
	}

	static void init_pipelines_and_bindings(Compute& test) {
		NAB_ASSERT(test.context != nullptr, "compute test must reference a live context");
		NAB_ASSERT(!test.plan.kernels.empty(), "compute plan must reference at least one kernel");

		std::map<SlotMask, MaskLayouts> layouts;
		for (const compute::Kernel kernel : test.plan.kernels) {
			const MaskLayouts mask_layouts = find_or_create_mask_layouts(test, layouts, kernel_mask(kernel));
			const Spirv spirv = kernel_spirv(kernel);
			const auto kernel_index = static_cast<size_t>(kernel);
			test.pipelines[kernel_index] = create_compute_pipeline(*test.context, mask_layouts.pipeline_layout, spirv.data, spirv.size_bytes);
			test.kernel_layouts[kernel_index] = mask_layouts.pipeline_layout;
		}
		init_descriptor_sets(test, layouts);
	}
#endif

	static void record_steps(const Compute& test, VkCommandBuffer command_buffer) {
		validate_invariants(test);
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "step recording requires a non-null command buffer");

		VkPipeline bound_pipeline = VK_NULL_HANDLE;
#if !NAB_VK14
		VkDescriptorSet bound_set = VK_NULL_HANDLE;
#endif
		for (size_t i = 0; i < test.plan.steps.size(); ++i) {
			const compute::Step& step = test.plan.steps[i];
			if (step.barrier_before) { compute_barrier(command_buffer); }
			const auto kernel_index = static_cast<size_t>(step.kernel);
			const VkPipeline pipeline = test.pipelines[kernel_index];
			if (pipeline != bound_pipeline) {
				vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
				bound_pipeline = pipeline;
			}
#if NAB_VK14
			vkCmdPushConstants(command_buffer, test.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(KernelPush), &test.step_push[i]);
#else
			const VkPipelineLayout layout = test.kernel_layouts[kernel_index];
			if (test.step_sets[i] != bound_set) {
				vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &test.step_sets[i], 0, nullptr);
				bound_set = test.step_sets[i];
			}
			vkCmdPushConstants(command_buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, static_cast<uint32_t>(sizeof(step.params)), step.params.data());
#endif
			vkCmdDispatch(command_buffer, step.groups_x, step.groups_y, 1);
		}
	}

	static void validate_invariants(const Compute& test) {
		NAB_ASSERT(test.context != nullptr, "compute test must reference a live context");
		vk::validate_invariants(*test.context);
		vk::validate_invariants(test.frames);
		NAB_ASSERT(test.buffers.size() == test.plan.buffers.size(), "compute buffer count must match plan");
		NAB_ASSERT(test.plan.result >= 0, "compute result buffer index must be non-negative");
		NAB_ASSERT(static_cast<size_t>(test.plan.result) < test.buffers.size(), "compute result buffer index out of range");
		for (const compute::Kernel kernel : test.plan.kernels) { NAB_ASSERT(test.pipelines[static_cast<size_t>(kernel)] != VK_NULL_HANDLE, "used compute kernel must have a pipeline"); }
#if NAB_VK14
		NAB_ASSERT(test.pipeline_layout != VK_NULL_HANDLE, "Vulkan 1.4 compute requires a pipeline layout");
		NAB_ASSERT(test.step_push.size() == test.plan.steps.size(), "push constants count must match step count");
#else
		NAB_ASSERT(test.descriptor_pool != VK_NULL_HANDLE, "Vulkan 1.3 compute requires a descriptor pool");
		NAB_ASSERT(test.step_sets.size() == test.plan.steps.size(), "descriptor set count must match step count");
#endif
	}

} // namespace nab::vk
