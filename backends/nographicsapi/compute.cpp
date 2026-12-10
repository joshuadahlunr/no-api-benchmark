// NoGraphicsAPI compute tests: dispatch_chain, the kernels, cornell and gpt2, run from the shared
// dispatch list in nab/tests/compute_plan.h. The way its examples dispatch: a compute PSO per kernel,
// each step's root (its four buffers as GPU pointers and its parameters) written once into a
// cpu_visible heap, and a compute -> compute barrier where a step depends on the one before. The
// buffers are suballocated from one gpu_only heap.

#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/compute_plan.h>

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

#include <chrono>
#include <stdexcept>

namespace nab::nga {

namespace {

std::span<const unsigned char> kernel_spirv(compute::Kernel k) {
	using K = compute::Kernel;
	switch(k) {
	case K::ChainDependent: return NAB_SPIRV(kernel_chainDependent);
	case K::ChainIndependent: return NAB_SPIRV(kernel_chainIndependent);
	case K::ReducePartial: return NAB_SPIRV(kernel_reducePartial);
	case K::ReduceFinal: return NAB_SPIRV(kernel_reduceFinal);
	case K::ScanBlock: return NAB_SPIRV(kernel_scanBlock);
	case K::ScanBlockInPlace: return NAB_SPIRV(kernel_scanBlockInPlace);
	case K::ScanSums: return NAB_SPIRV(kernel_scanSums);
	case K::ScanAdd: return NAB_SPIRV(kernel_scanAdd);
	case K::SortHistogram: return NAB_SPIRV(kernel_sortHistogram);
	case K::SortScatter: return NAB_SPIRV(kernel_sortScatter);
	case K::Sgemm: return NAB_SPIRV(kernel_sgemm);
	case K::PathTrace: return NAB_SPIRV(kernel_pathTrace);
	case K::GptEmbed: return NAB_SPIRV(kernel_gptEmbed);
	case K::GptLayerNorm: return NAB_SPIRV(kernel_gptLayerNorm);
	case K::GptMatmul: return NAB_SPIRV(kernel_gptMatmul);
	case K::GptMatvec: return NAB_SPIRV(kernel_gptMatvec);
	case K::GptAttention: return NAB_SPIRV(kernel_gptAttention);
	case K::GptLogits: return NAB_SPIRV(kernel_gptLogits);
	}
	throw std::logic_error("unknown kernel");
}

// Must match KernelRoot (and PathTraceRoot, GptRoot, the same layout) in shaders/kernels.slang
struct KernelRoot {
	void* slots[compute::kSlots];
	uint32_t params[4];
};
static_assert(sizeof(KernelRoot) == 48);

class Compute final : public Test {
public:
	Compute(Context& ctx, const std::string& test, const Params& params)
		: ctx_(ctx), plan_(compute::plan(test, params)), frames_(ctx), gpu_(ctx.device, gpu::MemoryType::gpu_only), cpu_(ctx.device, gpu::MemoryType::cpu_visible) {
		bool any_init = false;
		for(auto& b: plan_.buffers) {
			auto r = gpu_.allocate(b.bytes);
			buffers_.push_back({r.gpu, b.bytes});
			if(!b.init.empty()) any_init = true;
		}
		if(any_init) {
			Uploader up(ctx_, 32ull << 20);
			for(size_t i = 0; i < plan_.buffers.size(); ++i)
				if(!plan_.buffers[i].init.empty())
					up.buffer(buffers_[i], plan_.buffers[i].init.data(), plan_.buffers[i].init.size() * 4);
			up.finish();
		}
		pipelines_.fill(nullptr);
		for(auto k: plan_.kernels) pipelines_[(int)k] = ctx_.compute_pso(kernel_spirv(k), compute::entry_name(k));
		auto roots = cpu_.allocate(plan_.steps.size() * sizeof(KernelRoot), 16);
		auto* r = reinterpret_cast<KernelRoot*>(roots.cpu);
		for(size_t i = 0; i < plan_.steps.size(); ++i) {
			const auto& s = plan_.steps[i];
			r[i] = {};
			for(uint32_t k = 0; k < compute::kSlots; ++k)
				if(s.slots[k] >= 0) r[i].slots[k] = buffers_[s.slots[k]].gpu;
			std::copy(s.params.begin(), s.params.end(), r[i].params);
		}
		roots_ = reinterpret_cast<const KernelRoot*>(roots.gpu);
		check_errors("compute setup");
	}

	~Compute() override {
		ctx_.finish();
		for(auto* p: pipelines_)
			if(p) gpu::destroy_pso(p);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		gpu::CommandBuffer* c = frames_.begin();
		const gpu::PSO* bound = nullptr;
		for(size_t i = 0; i < plan_.steps.size(); ++i) {
			const auto& s = plan_.steps[i];
			// The first step also orders against the previous frame, which wrote the same buffers
			if(s.barrier_before || i == 0) barrier_compute(c);
			const gpu::PSO* p = pipelines_[(int)s.kernel];
			if(p != bound) {
				gpu::bind_pso(c, p);
				bound = p;
			}
			gpu::dispatch(c, roots_ + i, {s.groups_x, s.groups_y, 1});
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override {
		auto bytes = ctx_.read({buffers_[plan_.result].gpu, plan_.result_bytes});
		return words_image(bytes.data(), bytes.size());
	}

private:
	Context& ctx_;
	compute::Plan plan_;
	Frames frames_;
	HeapPool gpu_, cpu_;
	std::vector<gpu::GpuRange> buffers_;
	std::array<gpu::PSO*, compute::kKernelCount> pipelines_{};
	const KernelRoot* roots_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_compute(Context& ctx, const std::string& test, const Params& params) {
	return std::make_unique<Compute>(ctx, test, params);
}

}  // namespace nab::nga
