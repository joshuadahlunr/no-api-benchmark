#pragma once
/// Shared dispatch list for compute tests (dispatch_chain, kernels, cornell, and gpt2) so every backend executes the same sequence.
/// Each backend creates the buffers, one pipeline per used kernel, and per-dispatch bindings at setup, then records steps in order each frame.
///
/// Each step names a kernel in shaders/common/kernels_common.slang, four buffer slots, four uint parameters, and a workgroup grid.
/// `barrier_before` requests a compute-to-compute memory barrier after the previous step.
/// Every frame also starts with a barrier against the previous frame.

#include <nab/harness.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace nab::compute {

	enum class Kernel {
		ChainDependent,
		ChainIndependent,
		ReducePartial,
		ReduceFinal,
		ScanBlock,
		ScanBlockInPlace,
		ScanSums,
		ScanAdd,
		SortHistogram,
		SortScatter,
		Sgemm,
		PathTrace,
		GptEmbed,
		GptLayerNorm,
		GptMatmul,
		GptMatvec,
		GptAttention,
		GptLogits,
	};
	inline constexpr uint32_t kKernelCount = static_cast<uint32_t>(Kernel::GptLogits) + 1;

	// Slang entry point name matching kernels_common.slang.
	[[nodiscard]] const char* entry_name(Kernel kernel);
	// True for 16x16x1 workgroups (sgemm, pathTrace, gptMatmul); false for 256x1x1.
	[[nodiscard]] bool is_2d(Kernel kernel);

	inline constexpr uint32_t kSlots = 4;

	struct Buffer {
		uint64_t bytes = 0;
		std::vector<uint32_t> init; // uploaded once at setup; empty leaves the buffer uninitialized
	};

	struct Step {
		Kernel kernel = Kernel::ChainDependent;
		std::array<int, kSlots> slots { -1, -1, -1, -1 }; // buffer index per slot, -1 for unused
		std::array<uint32_t, 4> params { };
		uint32_t groups_x = 1;
		uint32_t groups_y = 1;
		bool barrier_before = false;
	};

	struct Plan {
		std::vector<Buffer> buffers;
		std::vector<Step> steps;
		std::vector<Kernel> kernels; // the distinct kernels the steps use
		int result = 0; // buffer readback() returns
		uint64_t result_bytes = 0; // from its start
	};

	[[nodiscard]] bool is_compute(const std::string& test);
	// Builds the compute plan; throws std::invalid_argument on bad parameters.
	[[nodiscard]] Plan plan(const std::string& test, const Params& params);

} // namespace nab::compute
