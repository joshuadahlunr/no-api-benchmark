/// Compute benchmarks for no-api (dispatch_chain, kernels, cornell, and gpt2), built from nab/tests/compute_plan.h and shared by no-api/Vulkan and no-api/WebGPU.
///
/// Buffers live in MEMORY_GPU and each dispatch reads a root pointer to its buffer pointers and parameters.
/// Stage-only gpuBarrier calls separate dependent dispatches without extra binding state.

#include "common.h"

#include <nab/tests/common.h>
#include <nab/tests/compute_plan.h>

#include <kernels_common_src.h>
#include <kernels_noapi_src.h>
#include <nab_common_src.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::noapi {

	namespace {

		// Must match KernelRoot in shaders/kernels_noapi.slang.
		struct KernelRoot {
			gpu* slots[compute::kSlots];
			uint32_t params[4];
		};
		static_assert(sizeof(KernelRoot) == 48);

		struct Compute final : Test {
			Context& context;
			GpuQueue* queue = nullptr;
			compute::Plan plan;
			Frames frames;
			std::vector<gpu*> buffers;
			gpu* roots = nullptr;
			std::array<GpuPipeline*, compute::kKernelCount> pipelines { };

			Compute(Context& owner_context, const std::string& test, const Params& params);
			~Compute() override;

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			Image readback() override;
		};

	} // namespace

	static void upload_plan_buffers(Compute& state);
	static void compile_plan_pipelines(Compute& state);
	[[nodiscard]] static const char* kernel_io_type(compute::Kernel kernel);
	static void release_compute_resources(Compute& state);
	static void validate_invariants(const Compute& state);

	std::unique_ptr<Test> create_compute(Context& context, const std::string& test, const Params& params) {
		validate_invariants(context);
		NAB_ASSERT(!test.empty(), "compute test name must be non-empty");

		auto instance = std::make_unique<Compute>(context, test, params);

		NAB_ASSERT(instance != nullptr, "created compute test must be non-null");
		return instance;
	}

	Compute::Compute(Context& owner_context, const std::string& test, const Params& params) : context(owner_context), queue(owner_context.queue), plan(compute::plan(test, params)), frames(owner_context) {
		validate_invariants(context);
		NAB_ASSERT(!plan.steps.empty(), "compute plan must contain at least one step");
		NAB_ASSERT(!plan.kernels.empty(), "compute plan must name at least one kernel");

		bool committed = false;
		NAB_DEFER(if (!committed) { release_compute_resources(*this); });

		upload_plan_buffers(*this);
		compile_plan_pipelines(*this);
		check_errors(context);
		committed = true;

		validate_invariants(*this);
	}

	Compute::~Compute() {
		validate_invariants(*this);

		release_compute_resources(*this);
	}

	FrameResult Compute::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		result.gpu = acquire_frame(frames, index);
		const auto start_time = std::chrono::steady_clock::now();

		GpuCommandBuffer* command_buffer = begin_frame(frames);
		// Synchronize against the previous frame writing the same buffers.
		gpuBarrier(command_buffer, STAGE_COMPUTE, STAGE_COMPUTE);
		const GpuPipeline* bound = nullptr;
		for (size_t i = 0; i < plan.steps.size(); ++i) {
			const compute::Step& step = plan.steps[i];
			if (step.barrier_before) { gpuBarrier(command_buffer, STAGE_COMPUTE, STAGE_COMPUTE); }
			const GpuPipeline* pipeline = pipelines[static_cast<size_t>(step.kernel)];
			if (pipeline != bound) {
				gpuSetPipeline(command_buffer, pipeline);
				bound = pipeline;
			}
			gpuDispatch(command_buffer, roots + i * sizeof(KernelRoot), { step.groups_x, step.groups_y, 1 });
		}
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();
		mark_frame_submitted(frames);

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Compute::drain() {
		validate_invariants(*this);

		return drain_frames(frames);
	}

	Image Compute::readback() {
		validate_invariants(*this);

		const auto result_index = static_cast<size_t>(plan.result);
		const std::vector<uint8_t> bytes = read_memory(context, buffers[result_index], plan.result_bytes);

		NAB_ASSERT(bytes.size() == plan.result_bytes, "compute readback size must match plan result bytes");
		return words_image(bytes.data(), bytes.size());
	}

	// --- helpers ---

	static void upload_plan_buffers(Compute& state) {
		NAB_ASSERT(state.queue != nullptr, "compute queue must be non-null");
		NAB_ASSERT(!state.plan.buffers.empty(), "compute plan must declare at least one buffer");
		NAB_ASSERT(!state.plan.steps.empty(), "compute plan must declare at least one step");

		UploadBatch batch { .queue = state.queue };
		state.buffers.reserve(state.plan.buffers.size());
		for (const compute::Buffer& buffer : state.plan.buffers) {
			const void* init_data = buffer.init.empty() ? nullptr : buffer.init.data();
			state.buffers.push_back(batch_add_buffer(batch, init_data, buffer.bytes));
		}

		std::vector<KernelRoot> host_roots(state.plan.steps.size());
		for (size_t i = 0; i < state.plan.steps.size(); ++i) {
			const compute::Step& step = state.plan.steps[i];
			for (uint32_t k = 0; k < compute::kSlots; ++k) { host_roots[i].slots[k] = step.slots[k] >= 0 ? state.buffers[static_cast<size_t>(step.slots[k])] : nullptr; }
			for (uint32_t k = 0; k < 4; ++k) { host_roots[i].params[k] = step.params[k]; }
		}
		state.roots = batch_add_buffer(batch, host_roots.data(), host_roots.size() * sizeof(KernelRoot));
		batch_flush(batch);

		NAB_ASSERT(state.buffers.size() == state.plan.buffers.size(), "uploaded buffer count must match compute plan");
		NAB_ASSERT(state.roots != nullptr, "uploaded kernel roots buffer must be non-null");
	}

	static void compile_plan_pipelines(Compute& state) {
		NAB_ASSERT(state.queue != nullptr, "compute queue must be non-null");
		NAB_ASSERT(!state.plan.kernels.empty(), "compute plan must list at least one kernel");

		add_module("nab_common", embedded(nab_common_src));
		add_module("kernels_common", embedded(kernels_common_src));
		add_module("kernels_noapi", embedded(kernels_noapi_src));
		for (const compute::Kernel kernel : state.plan.kernels) {
			const char* workgroup_size = compute::is_2d(kernel) ? "16, 16, 1" : "256, 1, 1";
			const char* io_type = kernel_io_type(kernel);
			const std::string source = std::format("import noapi;\nimport kernels_noapi;\n[shader(\"compute\")] [numthreads({})]\n"
												   "void main(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) {{ {} io = {}(); {}Kernel(io, t, g); }}\n",
				workgroup_size, io_type, io_type, compute::entry_name(kernel));
			const auto slot = static_cast<size_t>(kernel);
			state.pipelines[slot] = gpuCreateComputePipeline(state.queue, slang_bytes(source));
			if (state.pipelines[slot] == nullptr) { throw std::runtime_error(std::string("gpuCreateComputePipeline failed for ") + compute::entry_name(kernel)); }
		}

		for (const compute::Kernel kernel : state.plan.kernels) { NAB_ASSERT(state.pipelines[static_cast<size_t>(kernel)] != nullptr, "every kernel in compute plan must have a compiled pipeline"); }
	}

	static const char* kernel_io_type(compute::Kernel kernel) {
		NAB_ASSERT(static_cast<uint32_t>(kernel) < compute::kKernelCount, "kernel enum value out of range");

		if (kernel == compute::Kernel::PathTrace) { return "RootPathTraceIO"; }
		const bool is_gpt = kernel >= compute::Kernel::GptEmbed && kernel <= compute::Kernel::GptLogits;
		const char* io_type = is_gpt ? "RootGptIO" : "RootIO";

		NAB_ASSERT(io_type != nullptr, "kernel IO type name must be non-null");
		return io_type;
	}

	static void release_compute_resources(Compute& state) {
		NAB_ASSERT(state.queue != nullptr, "compute queue must be non-null during teardown");

		gpuWaitIdleEXT(state.queue);
		for (GpuPipeline*& pipeline : state.pipelines) {
			if (pipeline != nullptr) {
				gpuFreePipeline(state.queue, pipeline);
				pipeline = nullptr;
			}
		}
		for (gpu* buffer : state.buffers) {
			if (buffer != nullptr) { gpuFree(state.queue, buffer); }
		}
		state.buffers.clear();
		if (state.roots != nullptr) {
			gpuFree(state.queue, state.roots);
			state.roots = nullptr;
		}

		NAB_ASSERT(state.buffers.empty(), "released compute buffer list must be empty");
		NAB_ASSERT(state.roots == nullptr, "released compute roots pointer must be null");
	}

	static void validate_invariants(const Compute& state) {
		noapi::validate_invariants(state.context);
		noapi::validate_invariants(state.frames);
		NAB_ASSERT(state.queue == state.context.queue, "compute queue must match context queue");
		NAB_ASSERT(state.buffers.size() == state.plan.buffers.size(), "buffer count must match compute plan");
		NAB_ASSERT(state.roots != nullptr, "kernel roots buffer must be allocated");
		NAB_ASSERT(state.plan.result >= 0, "compute plan result buffer index must be non-negative");
		NAB_ASSERT(static_cast<size_t>(state.plan.result) < state.buffers.size(), "compute plan result buffer index out of range");
	}

} // namespace nab::noapi
