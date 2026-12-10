// Raw Vulkan compute tests: dispatch_chain and the kernels (reduce, scan, sort, sgemm, cornell,
// gpt2), run from the shared dispatch list in nab/tests/compute_plan.h.
//
// nab-vulkan (1.3): per-slot-mask descriptor set layouts containing only the active storage buffers
// (StructuredBuffer/NonWritable for inputs, RWStructuredBuffer for outputs; no dummy buffers),
// prebuilt descriptor sets per distinct (mask, slots), and 16-byte push constants.
// nab-vulkan-1.4 (NAB_VK14): zero descriptor sets; buffer device addresses and the four parameters
// are passed together in a 48-byte push constant block per dispatch.

#include "frames.h"
#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/compute_plan.h>

#if NAB_VK14
#include <kernel_chainDependentBda.h>
#include <kernel_chainIndependentBda.h>
#include <kernel_reduceFinalBda.h>
#include <kernel_reducePartialBda.h>
#include <kernel_scanAddBda.h>
#include <kernel_scanBlockBda.h>
#include <kernel_scanBlockInPlaceBda.h>
#include <kernel_scanSumsBda.h>
#include <kernel_sgemmBda.h>
#include <kernel_pathTraceBda.h>
#include <kernel_gptEmbedBda.h>
#include <kernel_gptLayerNormBda.h>
#include <kernel_gptMatmulBda.h>
#include <kernel_gptMatvecBda.h>
#include <kernel_gptAttentionBda.h>
#include <kernel_gptLogitsBda.h>
#include <kernel_sortHistogramBda.h>
#include <kernel_sortScatterBda.h>
#else
#include <kernel_chainDependent.h>
#include <kernel_chainIndependent.h>
#include <kernel_reduceFinal.h>
#include <kernel_reducePartial.h>
#include <kernel_scanAdd.h>
#include <kernel_scanBlock.h>
#include <kernel_scanBlockInPlace.h>
#include <kernel_scanSums.h>
#include <kernel_sgemm.h>
#include <kernel_pathTrace.h>
#include <kernel_gptEmbed.h>
#include <kernel_gptLayerNorm.h>
#include <kernel_gptMatmul.h>
#include <kernel_gptMatvec.h>
#include <kernel_gptAttention.h>
#include <kernel_gptLogits.h>
#include <kernel_sortHistogram.h>
#include <kernel_sortScatter.h>
#endif

#include <chrono>
#include <map>
#include <utility>

namespace nab::vk {

namespace {

struct Spirv {
	const unsigned char* data;
	size_t size;
};

#if NAB_VK14
#define NAB_KERNEL_SPV(name) {kernel_##name##Bda, sizeof kernel_##name##Bda}
#else
#define NAB_KERNEL_SPV(name) {kernel_##name, sizeof kernel_##name}
#endif

Spirv kernel_spirv(compute::Kernel k) {
	using K = compute::Kernel;
	switch(k) {
	case K::ChainDependent: return NAB_KERNEL_SPV(chainDependent);
	case K::ChainIndependent: return NAB_KERNEL_SPV(chainIndependent);
	case K::ReducePartial: return NAB_KERNEL_SPV(reducePartial);
	case K::ReduceFinal: return NAB_KERNEL_SPV(reduceFinal);
	case K::ScanBlock: return NAB_KERNEL_SPV(scanBlock);
	case K::ScanBlockInPlace: return NAB_KERNEL_SPV(scanBlockInPlace);
	case K::ScanSums: return NAB_KERNEL_SPV(scanSums);
	case K::ScanAdd: return NAB_KERNEL_SPV(scanAdd);
	case K::SortHistogram: return NAB_KERNEL_SPV(sortHistogram);
	case K::SortScatter: return NAB_KERNEL_SPV(sortScatter);
	case K::Sgemm: return NAB_KERNEL_SPV(sgemm);
	case K::PathTrace: return NAB_KERNEL_SPV(pathTrace);
	case K::GptEmbed: return NAB_KERNEL_SPV(gptEmbed);
	case K::GptLayerNorm: return NAB_KERNEL_SPV(gptLayerNorm);
	case K::GptMatmul: return NAB_KERNEL_SPV(gptMatmul);
	case K::GptMatvec: return NAB_KERNEL_SPV(gptMatvec);
	case K::GptAttention: return NAB_KERNEL_SPV(gptAttention);
	case K::GptLogits: return NAB_KERNEL_SPV(gptLogits);
	}
	throw std::logic_error("unknown kernel");
}

#if NAB_VK14
struct KernelPush {
	VkDeviceAddress slots[compute::kSlots]{};
	uint32_t params[4]{};
};
static_assert(sizeof(KernelPush) == 48);

constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
	| VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
#else
using SlotMask = std::array<bool, compute::kSlots>;

SlotMask kernel_mask(compute::Kernel k) {
	using K = compute::Kernel;
	switch(k) {
	case K::ChainDependent:
	case K::ChainIndependent: return {true, false, false, false};
	case K::ReducePartial:
	case K::SortHistogram:
	case K::GptAttention: return {true, true, false, false};
	case K::ReduceFinal:
	case K::ScanBlockInPlace:
	case K::ScanAdd: return {false, true, true, false};
	case K::ScanSums: return {false, false, true, false};
	case K::ScanBlock:
	case K::Sgemm:
	case K::PathTrace:
	case K::GptLogits: return {true, true, true, false};
	case K::SortScatter: return {true, true, false, true};
	case K::GptEmbed:
	case K::GptLayerNorm:
	case K::GptMatmul:
	case K::GptMatvec: return {true, true, true, true};
	}
	throw std::logic_error("unknown kernel");
}

constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
#endif

class Compute final : public Test {
public:
	Compute(Context& ctx, const std::string& test, const Params& params) : ctx_(ctx), plan_(compute::plan(test, params)), frames_(ctx) {
		for(auto& b: plan_.buffers)
			buffers_.push_back(b.init.empty() ? ctx_.device_buffer(b.bytes, kStorage)
				: ctx_.upload_buffer(b.init.data(), b.bytes, kStorage));

#if NAB_VK14
		std::vector<VkDeviceAddress> addrs;
		addrs.reserve(buffers_.size());
		for(auto& b: buffers_) addrs.push_back(ctx_.address(b));

		VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(KernelPush)};
		VkPipelineLayoutCreateInfo layout_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push,
		};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &layout_));
		for(auto k: plan_.kernels) {
			auto spirv = kernel_spirv(k);
			pipelines_[(int)k] = ctx_.create_compute_pipeline(layout_, spirv.data, spirv.size);
		}
		step_push_.reserve(plan_.steps.size());
		for(auto& s: plan_.steps) {
			KernelPush p;
			for(uint32_t i = 0; i < compute::kSlots; ++i) p.slots[i] = s.slots[i] >= 0 ? addrs[s.slots[i]] : 0;
			for(uint32_t i = 0; i < 4; ++i) p.params[i] = s.params[i];
			step_push_.push_back(p);
		}
#else
		std::map<SlotMask, std::pair<VkDescriptorSetLayout, VkPipelineLayout>> layouts;
		auto layout_for = [&](const SlotMask& mask) {
			auto& pair = layouts[mask];
			if(pair.first) return pair;
			VkDescriptorSetLayoutBinding bindings[compute::kSlots];
			uint32_t count = 0;
			for(uint32_t i = 0; i < compute::kSlots; ++i)
				if(mask[i]) bindings[count++] = {.binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
			VkDescriptorSetLayoutCreateInfo set_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = count, .pBindings = bindings};
			NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &set_info, nullptr, &pair.first));
			VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 * sizeof(uint32_t)};
			VkPipelineLayoutCreateInfo layout_info{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				.setLayoutCount = 1,
				.pSetLayouts = &pair.first,
				.pushConstantRangeCount = 1,
				.pPushConstantRanges = &push,
			};
			NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &pair.second));
			set_layouts_.push_back(pair.first);
			pipeline_layouts_.push_back(pair.second);
			return pair;
		};

		for(auto k: plan_.kernels) {
			auto [set_layout, pl] = layout_for(kernel_mask(k));
			auto spirv = kernel_spirv(k);
			pipelines_[(int)k] = ctx_.create_compute_pipeline(pl, spirv.data, spirv.size);
			kernel_layouts_[(int)k] = pl;
		}

		// One descriptor set per distinct (active mask, buffer slots)
		std::map<std::pair<SlotMask, std::array<int, compute::kSlots>>, VkDescriptorSet> sets;
		uint32_t total_descriptors = 0;
		for(auto& s: plan_.steps) {
			const SlotMask mask = kernel_mask(s.kernel);
			auto [it, inserted] = sets.emplace(std::pair{mask, s.slots}, VK_NULL_HANDLE);
			if(inserted)
				for(bool active: mask)
					if(active) ++total_descriptors;
		}
		VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total_descriptors};
		VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = (uint32_t)sets.size(), .poolSizeCount = 1, .pPoolSizes = &pool_size};
		NAB_VK(vkCreateDescriptorPool(ctx_.device, &pool_info, nullptr, &pool_));
		for(auto& [key, set]: sets) {
			const auto& [mask, slots] = key;
			VkDescriptorSetLayout dsl = layouts.at(mask).first;
			VkDescriptorSetAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool_, .descriptorSetCount = 1, .pSetLayouts = &dsl};
			NAB_VK(vkAllocateDescriptorSets(ctx_.device, &alloc, &set));
			VkDescriptorBufferInfo infos[compute::kSlots];
			VkWriteDescriptorSet writes[compute::kSlots];
			uint32_t count = 0;
			for(uint32_t i = 0; i < compute::kSlots; ++i) {
				if(!mask[i]) continue;
				infos[count] = {buffers_[slots[i]].buffer, 0, VK_WHOLE_SIZE};
				writes[count] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = i, .descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &infos[count]};
				++count;
			}
			vkUpdateDescriptorSets(ctx_.device, count, writes, 0, nullptr);
		}
		for(auto& s: plan_.steps) step_sets_.push_back(sets.at({kernel_mask(s.kernel), s.slots}));
#endif
	}

	~Compute() override {
		vkDeviceWaitIdle(ctx_.device);
		for(auto p: pipelines_)
			if(p) vkDestroyPipeline(ctx_.device, p, nullptr);
#if NAB_VK14
		vkDestroyPipelineLayout(ctx_.device, layout_, nullptr);
#else
		for(auto l: pipeline_layouts_) vkDestroyPipelineLayout(ctx_.device, l, nullptr);
		vkDestroyDescriptorPool(ctx_.device, pool_, nullptr);
		for(auto l: set_layouts_) vkDestroyDescriptorSetLayout(ctx_.device, l, nullptr);
#endif
		for(auto& b: buffers_) ctx_.destroy(b);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		VkCommandBuffer cmd = frames_.begin();
		compute_barrier(cmd);  // against the previous frame, which wrote the same buffers
		VkPipeline bound_pipeline = VK_NULL_HANDLE;
#if !NAB_VK14
		VkDescriptorSet bound_set = VK_NULL_HANDLE;
#endif
		for(size_t i = 0; i < plan_.steps.size(); ++i) {
			const auto& s = plan_.steps[i];
			if(s.barrier_before) compute_barrier(cmd);
			VkPipeline p = pipelines_[(int)s.kernel];
			if(p != bound_pipeline) {
				vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
				bound_pipeline = p;
			}
#if NAB_VK14
			vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(KernelPush), &step_push_[i]);
#else
			VkPipelineLayout pl = kernel_layouts_[(int)s.kernel];
			if(step_sets_[i] != bound_set) {
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &step_sets_[i], 0, nullptr);
				bound_set = step_sets_[i];
			}
			vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof s.params, s.params.data());
#endif
			vkCmdDispatch(cmd, s.groups_x, s.groups_y, 1);
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override {
		vkDeviceWaitIdle(ctx_.device);
		auto bytes = ctx_.read_buffer(buffers_[plan_.result], plan_.result_bytes);
		return words_image(bytes.data(), bytes.size());
	}

private:
	Context& ctx_;
	compute::Plan plan_;
	Frames frames_;
	std::vector<Buffer> buffers_;
	std::array<VkPipeline, compute::kKernelCount> pipelines_{};
#if NAB_VK14
	VkPipelineLayout layout_ = VK_NULL_HANDLE;
	std::vector<KernelPush> step_push_;
#else
	std::vector<VkDescriptorSetLayout> set_layouts_;
	std::vector<VkPipelineLayout> pipeline_layouts_;
	std::array<VkPipelineLayout, compute::kKernelCount> kernel_layouts_{};
	VkDescriptorPool pool_ = VK_NULL_HANDLE;
	std::vector<VkDescriptorSet> step_sets_;
#endif
};

}  // namespace

std::unique_ptr<Test> create_compute(Context& ctx, const std::string& test, const Params& params) {
	return std::make_unique<Compute>(ctx, test, params);
}

}  // namespace nab::vk
