// no-api compute tests: dispatch_chain and the kernels, from the shared dispatch list in
// nab/tests/compute_plan.h, shared by no-api/Vulkan and no-api/WebGPU.
//
// Written the way no-api's samples compute: buffers are MEMORY_GPU allocations, each dispatch gets
// a root pointer to a small struct of buffer pointers and parameters (written once at setup, in
// MEMORY_DEFAULT), and a stage-only gpuBarrier wherever a dispatch depends on the one before it.
// There is nothing else to bind.

#include "common.h"

#include <nab/tests/common.h>
#include <nab/tests/compute_plan.h>

#include <kernels_common_src.h>
#include <kernels_noapi_src.h>
#include <nab_common_src.h>

#include <chrono>
#include <format>
#include <stdexcept>

namespace nab::noapi {

namespace {

// Must match KernelRoot in shaders/kernels_noapi.slang
struct KernelRoot {
	gpu* slots[compute::kSlots];
	uint32_t params[4];
};
static_assert(sizeof(KernelRoot) == 48);

class Compute final : public Test {
public:
	Compute(Context& ctx, const std::string& test, const Params& params) : ctx_(ctx), q_(ctx.queue), plan_(compute::plan(test, params)), frames_(ctx) {
		UploadBatch batch(q_);
		for(auto& b: plan_.buffers) buffers_.push_back(batch.add_buffer(b.init.empty() ? nullptr : b.init.data(), b.bytes));

		std::vector<KernelRoot> roots(plan_.steps.size());
		for(size_t i = 0; i < plan_.steps.size(); ++i) {
			const auto& s = plan_.steps[i];
			for(uint32_t k = 0; k < compute::kSlots; ++k) roots[i].slots[k] = s.slots[k] >= 0 ? buffers_[s.slots[k]] : nullptr;
			for(uint32_t k = 0; k < 4; ++k) roots[i].params[k] = s.params[k];
		}
		roots_ = batch.add_buffer(roots.data(), roots.size() * sizeof(KernelRoot));
		batch.flush();

		add_module("nab_common", embedded(nab_common_src));
		add_module("kernels_common", embedded(kernels_common_src));
		add_module("kernels_noapi", embedded(kernels_noapi_src));
		for(auto k: plan_.kernels) {
			const bool gpt = k >= compute::Kernel::GptEmbed && k <= compute::Kernel::GptLogits;
			const char* io = k == compute::Kernel::PathTrace ? "RootPathTraceIO" : gpt ? "RootGptIO" : "RootIO";
			auto source = std::format(
				"import noapi;\nimport kernels_noapi;\n[shader(\"compute\")] [numthreads({})]\n"
				"void main(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) {{ {} io = {}(); {}Kernel(io, t, g); }}\n",
				compute::is_2d(k) ? "16, 16, 1" : "256, 1, 1", io, io, compute::entry_name(k));
			pipelines_[(int)k] = gpuCreateComputePipeline(q_, slang_bytes(source));
			if(!pipelines_[(int)k]) throw std::runtime_error(std::string("gpuCreateComputePipeline failed for ") + compute::entry_name(k));
		}
		check_errors(ctx_);
	}

	~Compute() override {
		gpuWaitIdleEXT(q_);
		for(auto p: pipelines_)
			if(p) gpuFreePipeline(q_, p);
		for(gpu* b: buffers_) gpuFree(q_, b);
		if(roots_) gpuFree(q_, roots_);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		GpuCommandBuffer* cmd = frames_.begin();
		gpuBarrier(cmd, STAGE_COMPUTE, STAGE_COMPUTE);  // against the previous frame, which wrote the same buffers
		const GpuPipeline* bound = nullptr;
		for(size_t i = 0; i < plan_.steps.size(); ++i) {
			const auto& s = plan_.steps[i];
			if(s.barrier_before) gpuBarrier(cmd, STAGE_COMPUTE, STAGE_COMPUTE);
			const GpuPipeline* p = pipelines_[(int)s.kernel];
			if(p != bound) {
				gpuSetPipeline(cmd, p);
				bound = p;
			}
			gpuDispatch(cmd, roots_ + i * sizeof(KernelRoot), {s.groups_x, s.groups_y, 1});
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		frames_.submitted();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override {
		auto bytes = read_memory(ctx_, buffers_[plan_.result], plan_.result_bytes);
		return words_image(bytes.data(), bytes.size());
	}

private:
	Context& ctx_;
	GpuQueue* q_;
	compute::Plan plan_;
	Frames frames_;
	std::vector<gpu*> buffers_;
	gpu* roots_ = nullptr;
	std::array<GpuPipeline*, compute::kKernelCount> pipelines_{};
};

}  // namespace

std::unique_ptr<Test> create_compute(Context& ctx, const std::string& test, const Params& params) {
	return std::make_unique<Compute>(ctx, test, params);
}

}  // namespace nab::noapi
