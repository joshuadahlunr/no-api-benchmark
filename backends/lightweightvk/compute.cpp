/// LightweightVK compute tests covering dispatch_chain and the kernel workloads from nab/tests/compute_plan.h.
///
/// Each kernel compiles into a compute pipeline whose buffers pass as device addresses in a push constant block alongside dispatch parameters.
/// Barriers between dependent dispatches use explicit compute-to-compute cmdBarrier calls.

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
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::lvkb {

	namespace {

		struct SpirvBlob {
			const unsigned char* data = nullptr;
			size_t size_bytes = 0;
		};

		struct KernelPush {
			uint64_t slots[compute::kSlots];
			uint32_t params[4];
		};
		static_assert(sizeof(KernelPush) == 48);

		struct ComputeTest final : Test {
			Context& context;
			compute::Plan plan;
			Frames frames;
			std::vector<lvk::Holder<lvk::BufferHandle>> buffers;
			std::array<lvk::Holder<lvk::ShaderModuleHandle>, compute::kKernelCount> modules;
			std::array<lvk::Holder<lvk::ComputePipelineHandle>, compute::kKernelCount> pipelines;
			std::vector<KernelPush> pushes;

			ComputeTest(Context& owner_context, const std::string& test, const Params& params);

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static SpirvBlob kernel_spirv(compute::Kernel kernel);
	static void validate_invariants(const ComputeTest& test);

	std::unique_ptr<Test> create_compute(Context& context, const std::string& test, const Params& params) {
		validate_invariants(context);
		NAB_ASSERT(!test.empty(), "compute test name must be non-empty");

		std::unique_ptr<Test> created = std::make_unique<ComputeTest>(context, test, params);

		NAB_ASSERT(created != nullptr, "created compute test must be non-null");
		return created;
	}

	ComputeTest::ComputeTest(Context& owner_context, const std::string& test, const Params& params) : context(owner_context), plan(compute::plan(test, params)), frames(owner_context) {
		validate_invariants(context);
		NAB_ASSERT(!plan.buffers.empty(), "compute plan must declare at least one buffer");
		NAB_ASSERT(!plan.steps.empty(), "compute plan must declare at least one dispatch step");

		for (const compute::Buffer& buffer_spec : plan.buffers) {
			const void* const initial_data = buffer_spec.init.empty() ? nullptr : buffer_spec.init.data();
			buffers.push_back(create_device_buffer(context, buffer_spec.bytes, initial_data));
		}
		for (const compute::Kernel kernel : plan.kernels) {
			const SpirvBlob spirv = kernel_spirv(kernel);
			const auto kernel_index = static_cast<size_t>(kernel);
			modules[kernel_index] = create_shader(context, spirv.data, spirv.size_bytes, lvk::Stage_Comp);
			lvk::Result result;
			pipelines[kernel_index] = context.lvk_context->createComputePipeline({ .smComp = modules[kernel_index] }, &result);
			check_result(result, "createComputePipeline");
		}
		pushes.reserve(plan.steps.size());
		for (const compute::Step& step : plan.steps) {
			KernelPush push { };
			for (uint32_t i = 0; i < compute::kSlots; ++i) {
				const int slot_buffer = step.slots[i];
				if (slot_buffer >= 0) {
					NAB_ASSERT(static_cast<size_t>(slot_buffer) < buffers.size(), "step buffer slot index out of range");
					push.slots[i] = context.lvk_context->gpuAddress(buffers[static_cast<size_t>(slot_buffer)]);
				}
			}
			std::copy(step.params.begin(), step.params.end(), push.params);
			pushes.push_back(push);
		}

		validate_invariants(*this);
	}

	FrameResult ComputeTest::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> sample = acquire_frame(frames, index)) { result.gpu.push_back(*sample); }
		const auto start_time = std::chrono::steady_clock::now();

		lvk::ICommandBuffer& command_buffer = begin_frame(frames);
		lvk::ComputePipelineHandle bound_pipeline;
		const lvk::Barrier compute_barrier {
			.srcStages = lvk::PipelineStageBits_Compute,
			.srcAccess = lvk::AccessBits_ShaderWrite,
			.dstStages = lvk::PipelineStageBits_Compute,
			.dstAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_ShaderWrite,
		};
		for (size_t i = 0; i < plan.steps.size(); ++i) {
			const compute::Step& step = plan.steps[i];
			if (step.barrier_before || i == 0) { command_buffer.cmdBarrier(compute_barrier); }
			const lvk::ComputePipelineHandle pipeline = pipelines[static_cast<size_t>(step.kernel)];
			if (pipeline != bound_pipeline) {
				command_buffer.cmdBindComputePipeline(pipeline);
				bound_pipeline = pipeline;
			}
			command_buffer.cmdPushConstants(pushes[i]);
			command_buffer.cmdDispatch({ step.groups_x, step.groups_y, 1 });
		}
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		validate_invariants(*this);
		return result;
	}

	std::vector<GpuSample> ComputeTest::drain() {
		validate_invariants(*this);

		std::vector<GpuSample> samples = drain_frames(frames);

		validate_invariants(*this);
		return samples;
	}

	nab::Image ComputeTest::readback() {
		validate_invariants(*this);

		const std::vector<uint8_t> bytes = read_buffer(context, buffers[static_cast<size_t>(plan.result)], plan.result_bytes);
		nab::Image image = words_image(bytes.data(), bytes.size());

		NAB_ASSERT(!image.rgba.empty(), "compute readback image must be non-empty");
		return image;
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

	static SpirvBlob kernel_spirv(compute::Kernel kernel) {
		const auto kernel_index = static_cast<size_t>(kernel);
		if (kernel_index >= kKernelSpirv.size()) { throw std::logic_error("unknown kernel"); }
		const SpirvBlob blob = kKernelSpirv[kernel_index];

		NAB_ASSERT(blob.data != nullptr, "kernel SPIR-V byte pointer must be non-null");
		NAB_ASSERT(blob.size_bytes > 0, "kernel SPIR-V byte size must be positive");
		return blob;
	}

	static void validate_invariants(const ComputeTest& test) {
		lvkb::validate_invariants(test.frames);
		NAB_ASSERT(test.buffers.size() == test.plan.buffers.size(), "allocated buffer count must match plan buffer count");
		NAB_ASSERT(test.pushes.size() == test.plan.steps.size(), "push constant count must match plan step count");
		NAB_ASSERT(test.plan.result >= 0, "compute plan result buffer index must be non-negative");
		NAB_ASSERT(static_cast<size_t>(test.plan.result) < test.buffers.size(), "compute plan result buffer index must be in range");
		NAB_ASSERT(test.plan.result_bytes > 0, "compute plan readback byte count must be positive");
		for (const compute::Kernel kernel : test.plan.kernels) { NAB_ASSERT(test.pipelines[static_cast<size_t>(kernel)].valid(), "every kernel referenced by compute plan must have a compiled pipeline"); }
	}

} // namespace nab::lvkb
