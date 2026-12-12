/// NoGraphicsAPI compute tests: dispatch_chain, kernels, cornell, and gpt2 driven by nab/tests/compute_plan.h.
///
/// Setup creates one compute PSO per used kernel, writes every step's root (four GPU buffer pointers and four parameters) once into a cpu_visible heap, and suballocates all storage buffers from one gpu_only heap.
/// Each frame inserts a compute-to-compute barrier whenever a step depends on earlier writes.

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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::nga {

	// Must match KernelRoot (and PathTraceRoot, GptRoot) in shaders/kernels.slang.
	struct KernelRoot {
		void* slots[compute::kSlots];
		uint32_t params[4];
	};
	static_assert(sizeof(KernelRoot) == 48);

	struct SpirvBlob {
		const unsigned char* data;
		size_t size;
	};

	struct Compute final : Test {
		Context& context;
		compute::Plan plan { };
		Frames frames { };
		HeapPool gpu_pool { };
		HeapPool cpu_pool { };
		std::vector<gpu::GpuRange> buffers;
		std::array<gpu::PSO*, compute::kKernelCount> pipelines { };
		const gpu::byte* roots_gpu = nullptr;

		explicit Compute(Context& owner_context) : context(owner_context) { }
		~Compute() override;
		FrameResult frame(uint64_t index) override;
		std::vector<GpuSample> drain() override;
		nab::Image readback() override;
	};

	static void destroy_compute(Compute& state);
	static void validate_invariants(const Compute& state);
	[[nodiscard]] static std::span<const unsigned char> kernel_spirv(compute::Kernel kernel);
	static void allocate_and_upload_buffers(Compute& state);
	static void create_step_roots(Compute& state);

	std::unique_ptr<Test> create_compute(Context& context, const std::string& test, const Params& params) {
		validate_invariants(context);
		NAB_ASSERT(!test.empty(), "compute test name must be non-empty");

		auto instance = std::make_unique<Compute>(context);
		instance->plan = compute::plan(test, params);
		instance->frames = create_frames(context);
		instance->gpu_pool = create_heap_pool(context.device, gpu::MemoryType::gpu_only);
		instance->cpu_pool = create_heap_pool(context.device, gpu::MemoryType::cpu_visible);

		allocate_and_upload_buffers(*instance);
		instance->pipelines.fill(nullptr);
		for (const compute::Kernel kernel : instance->plan.kernels) {
			const auto kernel_index = static_cast<size_t>(kernel);
			instance->pipelines[kernel_index] = create_compute_pso(context, kernel_spirv(kernel), compute::entry_name(kernel));
		}
		create_step_roots(*instance);
		check_errors("compute setup");

		validate_invariants(*instance);
		return instance;
	}

	Compute::~Compute() { destroy_compute(*this); }

	FrameResult Compute::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> sample = acquire_frame(frames, index)) { result.gpu.push_back(*sample); }
		const auto start_time = std::chrono::steady_clock::now();

		gpu::CommandBuffer* const commands = begin_frame(frames);
		const gpu::PSO* bound_pipeline = nullptr;
		for (size_t i = 0; i < plan.steps.size(); ++i) {
			const compute::Step& step = plan.steps[i];
			// The first step also orders against the previous frame, which wrote the same buffers.
			if (step.barrier_before || i == 0) { barrier_compute(commands); }
			const gpu::PSO* const pipeline = pipelines[static_cast<size_t>(step.kernel)];
			if (pipeline != bound_pipeline) {
				gpu::bind_pso(commands, pipeline);
				bound_pipeline = pipeline;
			}
			gpu::dispatch(commands, roots_gpu + i * sizeof(KernelRoot), { step.groups_x, step.groups_y, 1 });
		}
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured compute frame CPU time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Compute::drain() {
		validate_invariants(*this);

		return drain_frames(frames);
	}

	nab::Image Compute::readback() {
		validate_invariants(*this);

		const auto result_index = static_cast<size_t>(plan.result);
		const std::vector<uint8_t> bytes = read_buffer(context, { buffers[result_index].gpu, plan.result_bytes });
		return words_image(bytes.data(), bytes.size());
	}

	// --- helpers ---

	static constexpr std::array<SpirvBlob, compute::kKernelCount> kKernelSpirv = { {
		{ kernel_chainDependent, sizeof(kernel_chainDependent) },
		{ kernel_chainIndependent, sizeof(kernel_chainIndependent) },
		{ kernel_reducePartial, sizeof(kernel_reducePartial) },
		{ kernel_reduceFinal, sizeof(kernel_reduceFinal) },
		{ kernel_scanBlock, sizeof(kernel_scanBlock) },
		{ kernel_scanBlockInPlace, sizeof(kernel_scanBlockInPlace) },
		{ kernel_scanSums, sizeof(kernel_scanSums) },
		{ kernel_scanAdd, sizeof(kernel_scanAdd) },
		{ kernel_sortHistogram, sizeof(kernel_sortHistogram) },
		{ kernel_sortScatter, sizeof(kernel_sortScatter) },
		{ kernel_sgemm, sizeof(kernel_sgemm) },
		{ kernel_pathTrace, sizeof(kernel_pathTrace) },
		{ kernel_gptEmbed, sizeof(kernel_gptEmbed) },
		{ kernel_gptLayerNorm, sizeof(kernel_gptLayerNorm) },
		{ kernel_gptMatmul, sizeof(kernel_gptMatmul) },
		{ kernel_gptMatvec, sizeof(kernel_gptMatvec) },
		{ kernel_gptAttention, sizeof(kernel_gptAttention) },
		{ kernel_gptLogits, sizeof(kernel_gptLogits) },
	} };
	static_assert(static_cast<size_t>(compute::Kernel::ChainDependent) == 0);
	static_assert(static_cast<size_t>(compute::Kernel::ChainIndependent) == 1);
	static_assert(static_cast<size_t>(compute::Kernel::ReducePartial) == 2);
	static_assert(static_cast<size_t>(compute::Kernel::ReduceFinal) == 3);
	static_assert(static_cast<size_t>(compute::Kernel::ScanBlock) == 4);
	static_assert(static_cast<size_t>(compute::Kernel::ScanBlockInPlace) == 5);
	static_assert(static_cast<size_t>(compute::Kernel::ScanSums) == 6);
	static_assert(static_cast<size_t>(compute::Kernel::ScanAdd) == 7);
	static_assert(static_cast<size_t>(compute::Kernel::SortHistogram) == 8);
	static_assert(static_cast<size_t>(compute::Kernel::SortScatter) == 9);
	static_assert(static_cast<size_t>(compute::Kernel::Sgemm) == 10);
	static_assert(static_cast<size_t>(compute::Kernel::PathTrace) == 11);
	static_assert(static_cast<size_t>(compute::Kernel::GptEmbed) == 12);
	static_assert(static_cast<size_t>(compute::Kernel::GptLayerNorm) == 13);
	static_assert(static_cast<size_t>(compute::Kernel::GptMatmul) == 14);
	static_assert(static_cast<size_t>(compute::Kernel::GptMatvec) == 15);
	static_assert(static_cast<size_t>(compute::Kernel::GptAttention) == 16);
	static_assert(static_cast<size_t>(compute::Kernel::GptLogits) == 17);
	static_assert(kKernelSpirv.size() == compute::kKernelCount);

	static void destroy_compute(Compute& state) {
		finish_context(state.context);
		for (gpu::PSO*& pipeline : state.pipelines) {
			if (pipeline != nullptr) {
				gpu::destroy_pso(pipeline);
				pipeline = nullptr;
			}
		}
		destroy_heap_pool(state.cpu_pool);
		destroy_heap_pool(state.gpu_pool);
		destroy_frames(state.frames);

		for (const gpu::PSO* pipeline : state.pipelines) { NAB_ASSERT(pipeline == nullptr, "destroyed compute pipelines must be null"); }
	}

	static void validate_invariants(const Compute& state) {
		nga::validate_invariants(state.context);
		nga::validate_invariants(state.frames);
		nga::validate_invariants(state.gpu_pool);
		nga::validate_invariants(state.cpu_pool);
		NAB_ASSERT(!state.plan.steps.empty(), "compute plan must have at least one step");
		NAB_ASSERT(state.buffers.size() == state.plan.buffers.size(), "allocated buffer count must match plan");
		NAB_ASSERT(state.plan.result >= 0, "compute result buffer index must be non-negative");
		NAB_ASSERT(static_cast<size_t>(state.plan.result) < state.buffers.size(), "compute result index out of range");
		NAB_ASSERT(state.plan.result_bytes > 0, "compute result readback bytes must be positive");
		NAB_ASSERT(state.roots_gpu != nullptr, "compute step roots GPU base must be non-null");
	}

	static std::span<const unsigned char> kernel_spirv(compute::Kernel kernel) {
		const auto index = static_cast<size_t>(kernel);
		if (index >= kKernelSpirv.size()) { throw std::logic_error("unknown kernel"); }
		const SpirvBlob& blob = kKernelSpirv[index];

		NAB_ASSERT(blob.data != nullptr, "kernel SPIR-V data pointer must be non-null");
		NAB_ASSERT(blob.size > 0, "kernel SPIR-V bytecode must be non-empty");
		return { blob.data, blob.size };
	}

	static void allocate_and_upload_buffers(Compute& state) {
		NAB_ASSERT(!state.plan.buffers.empty(), "compute plan must declare buffers");

		bool any_init = false;
		state.buffers.reserve(state.plan.buffers.size());
		for (const compute::Buffer& buffer_spec : state.plan.buffers) {
			const gpu::GpuCpuRange<gpu::byte> range = allocate_heap(state.gpu_pool, buffer_spec.bytes);
			state.buffers.push_back({ range.gpu, buffer_spec.bytes });
			if (!buffer_spec.init.empty()) { any_init = true; }
		}
		if (any_init) {
			Uploader uploader = create_uploader(state.context, 32ull << 20);
			NAB_DEFER(destroy_uploader(uploader));
			for (size_t i = 0; i < state.plan.buffers.size(); ++i) {
				const std::vector<uint32_t>& initial_words = state.plan.buffers[i].init;
				if (!initial_words.empty()) { enqueue_buffer_upload(uploader, state.buffers[i], initial_words.data(), initial_words.size() * sizeof(uint32_t)); }
			}
			finish_uploader(uploader);
		}

		NAB_ASSERT(state.buffers.size() == state.plan.buffers.size(), "all planned compute buffers must be allocated");
	}

	static void create_step_roots(Compute& state) {
		NAB_ASSERT(!state.plan.steps.empty(), "compute plan must have steps for root allocation");

		const gpu::GpuCpuRange<gpu::byte> roots_range = allocate_heap(state.cpu_pool, state.plan.steps.size() * sizeof(KernelRoot), 16);
		for (size_t i = 0; i < state.plan.steps.size(); ++i) {
			const compute::Step& step = state.plan.steps[i];
			KernelRoot root { };
			for (uint32_t k = 0; k < compute::kSlots; ++k) {
				if (step.slots[k] >= 0) { root.slots[k] = state.buffers[static_cast<size_t>(step.slots[k])].gpu; }
			}
			std::copy(step.params.begin(), step.params.end(), root.params);
			std::memcpy(roots_range.cpu + i * sizeof(KernelRoot), &root, sizeof(KernelRoot));
		}
		state.roots_gpu = roots_range.gpu;

		NAB_ASSERT(state.roots_gpu != nullptr, "step roots GPU base must be non-null");
	}

} // namespace nab::nga
