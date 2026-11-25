// Raw Vulkan compute tests: dispatch_chain and the kernels (reduce, scan, sort, sgemm), both run
// from the shared dispatch list in nab/tests/compute_plan.h.
//
// Written the way a Vulkan compute pipeline usually is: one descriptor set layout of four storage
// buffers, a descriptor set per distinct binding configuration built at setup, parameters as push
// constants, a pipeline per kernel, and a global memory barrier wherever a dispatch depends on the
// one before it.

#include "frames.h"
#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/compute_plan.h>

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

#include <chrono>
#include <map>

namespace nab::vk {

namespace {

struct Spirv {
	const unsigned char* data;
	size_t size;
};

Spirv kernel_spirv(compute::Kernel k) {
	using K = compute::Kernel;
	switch(k) {
	case K::ChainDependent: return {kernel_chainDependent, sizeof kernel_chainDependent};
	case K::ChainIndependent: return {kernel_chainIndependent, sizeof kernel_chainIndependent};
	case K::ReducePartial: return {kernel_reducePartial, sizeof kernel_reducePartial};
	case K::ReduceFinal: return {kernel_reduceFinal, sizeof kernel_reduceFinal};
	case K::ScanBlock: return {kernel_scanBlock, sizeof kernel_scanBlock};
	case K::ScanBlockInPlace: return {kernel_scanBlockInPlace, sizeof kernel_scanBlockInPlace};
	case K::ScanSums: return {kernel_scanSums, sizeof kernel_scanSums};
	case K::ScanAdd: return {kernel_scanAdd, sizeof kernel_scanAdd};
	case K::SortHistogram: return {kernel_sortHistogram, sizeof kernel_sortHistogram};
	case K::SortScatter: return {kernel_sortScatter, sizeof kernel_sortScatter};
	case K::Sgemm: return {kernel_sgemm, sizeof kernel_sgemm};
	case K::PathTrace: return {kernel_pathTrace, sizeof kernel_pathTrace};
	case K::GptEmbed: return {kernel_gptEmbed, sizeof kernel_gptEmbed};
	case K::GptLayerNorm: return {kernel_gptLayerNorm, sizeof kernel_gptLayerNorm};
	case K::GptMatmul: return {kernel_gptMatmul, sizeof kernel_gptMatmul};
	case K::GptMatvec: return {kernel_gptMatvec, sizeof kernel_gptMatvec};
	case K::GptAttention: return {kernel_gptAttention, sizeof kernel_gptAttention};
	case K::GptLogits: return {kernel_gptLogits, sizeof kernel_gptLogits};
	}
	throw std::logic_error("unknown kernel");
}

constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

class Compute final : public Test {
public:
	Compute(Context& ctx, const std::string& test, const Params& params) : ctx_(ctx), plan_(compute::plan(test, params)), frames_(ctx) {
		for(auto& b: plan_.buffers)
			buffers_.push_back(b.init.empty() ? ctx_.device_buffer(b.bytes, kStorage)
				: ctx_.upload_buffer(b.init.data(), b.bytes, kStorage));
		for(auto& d: dummies_) d = ctx_.device_buffer(256, kStorage);

		VkDescriptorSetLayoutBinding bindings[compute::kSlots];
		for(uint32_t i = 0; i < compute::kSlots; ++i)
			bindings[i] = {.binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
		VkDescriptorSetLayoutCreateInfo set_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = compute::kSlots, .pBindings = bindings};
		NAB_VK(vkCreateDescriptorSetLayout(ctx_.device, &set_info, nullptr, &set_layout_));
		VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 * sizeof(uint32_t)};
		VkPipelineLayoutCreateInfo layout_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &set_layout_,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push,
		};
		NAB_VK(vkCreatePipelineLayout(ctx_.device, &layout_info, nullptr, &layout_));

		for(auto k: plan_.kernels) {
			auto spirv = kernel_spirv(k);
			pipelines_[(int)k] = ctx_.create_compute_pipeline(layout_, spirv.data, spirv.size);
		}

		// One descriptor set per distinct slot assignment
		std::map<std::array<int, compute::kSlots>, VkDescriptorSet> sets;
		for(auto& s: plan_.steps) sets[s.slots] = VK_NULL_HANDLE;
		VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)sets.size() * compute::kSlots};
		VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = (uint32_t)sets.size(), .poolSizeCount = 1, .pPoolSizes = &pool_size};
		NAB_VK(vkCreateDescriptorPool(ctx_.device, &pool_info, nullptr, &pool_));
		for(auto& [slots, set]: sets) {
			VkDescriptorSetAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool_, .descriptorSetCount = 1, .pSetLayouts = &set_layout_};
			NAB_VK(vkAllocateDescriptorSets(ctx_.device, &alloc, &set));
			VkDescriptorBufferInfo infos[compute::kSlots];
			VkWriteDescriptorSet writes[compute::kSlots];
			for(uint32_t i = 0; i < compute::kSlots; ++i) {
				infos[i] = {slots[i] >= 0 ? buffers_[slots[i]].buffer : dummies_[i].buffer, 0, VK_WHOLE_SIZE};
				writes[i] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = i, .descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &infos[i]};
			}
			vkUpdateDescriptorSets(ctx_.device, compute::kSlots, writes, 0, nullptr);
		}
		for(auto& s: plan_.steps) step_sets_.push_back(sets[s.slots]);
	}

	~Compute() override {
		vkDeviceWaitIdle(ctx_.device);
		for(auto p: pipelines_)
			if(p) vkDestroyPipeline(ctx_.device, p, nullptr);
		vkDestroyPipelineLayout(ctx_.device, layout_, nullptr);
		vkDestroyDescriptorPool(ctx_.device, pool_, nullptr);
		vkDestroyDescriptorSetLayout(ctx_.device, set_layout_, nullptr);
		for(auto& b: buffers_) ctx_.destroy(b);
		for(auto& b: dummies_) ctx_.destroy(b);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		VkCommandBuffer cmd = frames_.begin();
		compute_barrier(cmd);  // against the previous frame, which wrote the same buffers
		VkPipeline bound_pipeline = VK_NULL_HANDLE;
		VkDescriptorSet bound_set = VK_NULL_HANDLE;
		for(size_t i = 0; i < plan_.steps.size(); ++i) {
			const auto& s = plan_.steps[i];
			if(s.barrier_before) compute_barrier(cmd);
			VkPipeline p = pipelines_[(int)s.kernel];
			if(p != bound_pipeline) {
				vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
				bound_pipeline = p;
			}
			if(step_sets_[i] != bound_set) {
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &step_sets_[i], 0, nullptr);
				bound_set = step_sets_[i];
			}
			vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof s.params, s.params.data());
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
	std::array<Buffer, compute::kSlots> dummies_;
	VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
	VkPipelineLayout layout_ = VK_NULL_HANDLE;
	VkDescriptorPool pool_ = VK_NULL_HANDLE;
	std::array<VkPipeline, compute::kKernelCount> pipelines_{};
	std::vector<VkDescriptorSet> step_sets_;
};

}  // namespace

std::unique_ptr<Test> create_compute(Context& ctx, const std::string& test, const Params& params) {
	return std::make_unique<Compute>(ctx, test, params);
}

}  // namespace nab::vk
