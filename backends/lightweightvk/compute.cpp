// LightweightVK compute tests: dispatch_chain and the kernels, run from the shared dispatch list in
// nab/tests/compute_plan.h. The way lvk's compute samples work: a pipeline per kernel, the buffers as
// device addresses in a push constant block with the parameters, and Dependencies naming the buffers a
// dispatch reads where it depends on the dispatch before (lvk turns that into buffer barriers).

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

namespace nab::lvkb {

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

struct KernelPush {
	uint64_t slots[compute::kSlots];
	uint32_t params[4];
};

class Compute final : public Test {
public:
	Compute(Context& ctx, const std::string& test, const Params& params) : ctx_(ctx), plan_(compute::plan(test, params)), frames_(ctx) {
		for(auto& b: plan_.buffers)
			buffers_.push_back(ctx_.device_buffer(b.bytes, b.init.empty() ? nullptr : b.init.data()));
		for(auto k: plan_.kernels) {
			auto spirv = kernel_spirv(k);
			modules_[(int)k] = ctx_.shader(spirv.data, spirv.size, lvk::Stage_Comp);
			lvk::Result result;
			pipelines_[(int)k] = ctx_.ctx->createComputePipeline({.smComp = modules_[(int)k]}, &result);
			check(result, "createComputePipeline");
		}
		for(auto& s: plan_.steps) {
			KernelPush push{};
			std::vector<lvk::BufferHandle> deps;
			for(uint32_t i = 0; i < compute::kSlots; ++i)
				if(s.slots[i] >= 0) {
					push.slots[i] = ctx_.ctx->gpuAddress(buffers_[s.slots[i]]);
					deps.push_back(buffers_[s.slots[i]]);
				}
			std::copy(s.params.begin(), s.params.end(), push.params);
			pushes_.push_back(push);
			deps_.push_back(std::move(deps));
		}
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		auto& cmd = frames_.begin();
		lvk::ComputePipelineHandle bound;
		for(size_t i = 0; i < plan_.steps.size(); ++i) {
			const auto& s = plan_.steps[i];
			lvk::ComputePipelineHandle p = pipelines_[(int)s.kernel];
			if(p != bound) {
				cmd.cmdBindComputePipeline(p);
				bound = p;
			}
			cmd.cmdPushConstants(pushes_[i]);
			// The first step also orders against the previous frame, which wrote the same buffers
			lvk::Dependencies deps;
			if(s.barrier_before || i == 0) deps.buffers = {deps_[i].data(), deps_[i].size()};
			cmd.cmdDispatch({s.groups_x, s.groups_y, 1}, deps);
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override {
		auto bytes = ctx_.read_buffer(buffers_[plan_.result], plan_.result_bytes);
		return words_image(bytes.data(), bytes.size());
	}

private:
	Context& ctx_;
	compute::Plan plan_;
	Frames frames_;
	std::vector<lvk::Holder<lvk::BufferHandle>> buffers_;
	std::array<lvk::Holder<lvk::ShaderModuleHandle>, compute::kKernelCount> modules_;
	std::array<lvk::Holder<lvk::ComputePipelineHandle>, compute::kKernelCount> pipelines_;
	std::vector<KernelPush> pushes_;
	std::vector<std::vector<lvk::BufferHandle>> deps_;
};

}  // namespace

std::unique_ptr<Test> create_compute(Context& ctx, const std::string& test, const Params& params) {
	return std::make_unique<Compute>(ctx, test, params);
}

}  // namespace nab::lvkb
