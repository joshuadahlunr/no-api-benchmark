#pragma once
// The compute tests (dispatch_chain, the kernels in nab/tests/kernels.h, the cornell path tracer and gpt2) as a list of dispatches,
// built once here so every backend runs exactly the same sequence. A backend creates the buffers,
// one pipeline per kernel used, and whatever per-dispatch binding state its API needs, all at setup;
// a frame then records the steps in order.
//
// Each step names a kernel (an entry point in the backend's shader, written against
// shaders/common/kernels_common.slang), which buffer sits in each of its four slots, four uint
// parameters and the workgroup grid. barrier_before asks for a compute -> compute memory barrier
// between the previous step and this one. Every frame also starts with one, against the previous
// frame, which writes the same buffers.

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
inline constexpr uint32_t kKernelCount = (uint32_t)Kernel::GptLogits + 1;

// The Slang entry point name, which is also the function name in kernels_common.slang
const char* entry_name(Kernel kernel);
// Workgroup shape the entry point declares: 256 x 1 x 1, or 16 x 16 x 1 for sgemm, pathTrace and gptMatmul
bool is_2d(Kernel kernel);

inline constexpr uint32_t kSlots = 4;

struct Buffer {
	uint64_t bytes = 0;
	std::vector<uint32_t> init;  // uploaded once at setup; empty leaves the buffer uninitialized
};

struct Step {
	Kernel kernel;
	std::array<int, kSlots> slots{-1, -1, -1, -1};  // buffer index per slot, -1 for unused
	std::array<uint32_t, 4> params{};
	uint32_t groups_x = 1, groups_y = 1;
	bool barrier_before = false;
};

struct Plan {
	std::vector<Buffer> buffers;
	std::vector<Step> steps;
	std::vector<Kernel> kernels;  // the distinct kernels the steps use
	int result = 0;               // buffer readback() returns
	uint64_t result_bytes = 0;    // from its start
};

bool is_compute(const std::string& test);
// Throws std::invalid_argument for bad parameters, like each test's parse()
Plan plan(const std::string& test, const Params& params);

}  // namespace nab::compute
