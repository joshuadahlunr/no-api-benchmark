#include <nab/tests/compute_plan.h>

#include <nab/tests/cornell.h>
#include <nab/tests/dispatch_chain.h>
#include <nab/tests/gpt2.h>
#include <nab/tests/kernels.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace nab::compute {

	struct KernelInfo {
		Kernel kernel;
		const char* entry;
		bool two_dimensional;
	};

	constexpr std::array<KernelInfo, kKernelCount> kKernelTable = { {
		{ Kernel::ChainDependent, "chainDependent", false },
		{ Kernel::ChainIndependent, "chainIndependent", false },
		{ Kernel::ReducePartial, "reducePartial", false },
		{ Kernel::ReduceFinal, "reduceFinal", false },
		{ Kernel::ScanBlock, "scanBlock", false },
		{ Kernel::ScanBlockInPlace, "scanBlockInPlace", false },
		{ Kernel::ScanSums, "scanSums", false },
		{ Kernel::ScanAdd, "scanAdd", false },
		{ Kernel::SortHistogram, "sortHistogram", false },
		{ Kernel::SortScatter, "sortScatter", false },
		{ Kernel::Sgemm, "sgemm", true },
		{ Kernel::PathTrace, "pathTrace", true },
		{ Kernel::GptEmbed, "gptEmbed", false },
		{ Kernel::GptLayerNorm, "gptLayerNorm", false },
		{ Kernel::GptMatmul, "gptMatmul", true },
		{ Kernel::GptMatvec, "gptMatvec", false },
		{ Kernel::GptAttention, "gptAttention", false },
		{ Kernel::GptLogits, "gptLogits", false },
	} };
	static_assert(kKernelTable.size() == kKernelCount);
	static_assert([]() constexpr {
		for (size_t i = 0; i < kKernelTable.size(); ++i) {
			if (static_cast<size_t>(kKernelTable[i].kernel) != i) { return false; }
		}
		return true;
	}());

	enum class BarrierMode {
		NONE,
		BEFORE,
	};

	static Plan build_dispatch_chain_plan(const Params& params);
	static Plan build_cornell_plan(const Params& params);
	static Plan build_kernel_plan(const std::string& test, const Params& params);
	static Plan build_sort_plan(const kernels::Config& config);
	static void append_scan(Plan& compute_plan, int data_slot, int sums_slot, uint32_t count, BarrierMode barrier_mode);
	static std::vector<uint32_t> floats_to_words(const std::vector<float>& values);
	static void validate_invariants(const Plan& compute_plan);

	const char* entry_name(Kernel kernel) {
		const auto index = static_cast<uint32_t>(kernel);
		NAB_ASSERT(index < kKernelTable.size(), "kernel index must be within kernel table bounds");

		if (index >= kKernelTable.size()) { return "unknown"; }

		NAB_ASSERT(kKernelTable[index].kernel == kernel, "kernel table slot must match enum value");
		return kKernelTable[index].entry;
	}

	bool is_2d(Kernel kernel) {
		const auto index = static_cast<uint32_t>(kernel);
		NAB_ASSERT(index < kKernelTable.size(), "kernel index must be within kernel table bounds");

		if (index >= kKernelTable.size()) { return false; }

		NAB_ASSERT(kKernelTable[index].kernel == kernel, "kernel table slot must match enum value");
		return kKernelTable[index].two_dimensional;
	}

	bool is_compute(const std::string& test) {
		NAB_ASSERT(!test.empty(), "test name must not be empty");

		return test == dispatch_chain::kName || kernels::is_kernel(test) || test == cornell::kName || test == gpt2::kName;
	}

	Plan plan(const std::string& test, const Params& params) {
		NAB_ASSERT(!test.empty(), "test name must not be empty");

		Plan compute_plan;
		if (test == dispatch_chain::kName) {
			compute_plan = build_dispatch_chain_plan(params);
		} else if (test == gpt2::kName) {
			compute_plan = gpt2::plan(gpt2::parse(params));
		} else if (test == cornell::kName) {
			compute_plan = build_cornell_plan(params);
		} else {
			compute_plan = build_kernel_plan(test, params);
		}

		for (const Step& step : compute_plan.steps) {
			if (std::find(compute_plan.kernels.begin(), compute_plan.kernels.end(), step.kernel) == compute_plan.kernels.end()) { compute_plan.kernels.push_back(step.kernel); }
		}

		validate_invariants(compute_plan);
		return compute_plan;
	}

	// --- helpers ---

	static Plan build_dispatch_chain_plan(const Params& params) {
		const dispatch_chain::Config config = dispatch_chain::parse(params);
		Plan compute_plan;
		const uint64_t buffer_bytes = static_cast<uint64_t>(dispatch_chain::result_words(config)) * 4;
		compute_plan.buffers.push_back({ buffer_bytes, { } });
		const Kernel step_kernel = config.dependent ? Kernel::ChainDependent : Kernel::ChainIndependent;
		for (uint32_t i = 0; i < config.dispatches; ++i) {
			const bool barrier_before = config.dependent && i > 0;
			compute_plan.steps.push_back({ step_kernel, { 0, -1, -1, -1 }, { i }, 1, 1, barrier_before });
		}
		compute_plan.result = 0;
		compute_plan.result_bytes = buffer_bytes;

		NAB_ASSERT(compute_plan.steps.size() == config.dispatches, "dispatch chain step count must match dispatch count");
		NAB_ASSERT(compute_plan.result_bytes > 0, "dispatch chain result byte count must be positive");
		return compute_plan;
	}

	static Plan build_cornell_plan(const Params& params) {
		const cornell::Config config = cornell::parse(params);
		const cornell::Scene scene = cornell::build(config.detail);
		const uint64_t pixels = static_cast<uint64_t>(config.size) * config.size;
		Plan compute_plan;
		compute_plan.buffers = {
			{ scene.nodes.size() * 4, scene.nodes },
			{ scene.triangles.size() * 4, scene.triangles },
			{ pixels * 4, { } },
		};
		const uint32_t groups = config.size / 16;
		compute_plan.steps.push_back({ Kernel::PathTrace, { 0, 1, 2, -1 }, { config.size, config.spp, config.bounces }, groups, groups, false });
		compute_plan.result = 2;
		compute_plan.result_bytes = pixels * 4;

		NAB_ASSERT(groups > 0, "cornell workgroup grid dimension must be positive");
		NAB_ASSERT(compute_plan.buffers.size() == 3, "cornell plan must allocate three buffers");
		return compute_plan;
	}

	static Plan build_kernel_plan(const std::string& test, const Params& params) {
		const kernels::Config config = kernels::parse(test, params);
		const uint32_t element_count = config.n;
		if (config.kernel == kernels::kSort) { return build_sort_plan(config); }

		Plan compute_plan;
		if (config.kernel == kernels::kReduce) {
			const uint32_t partials = kernels::ceil_div(element_count, kernels::kReduceTile);
			compute_plan.buffers = {
				{ static_cast<uint64_t>(element_count) * 4, kernels::make_input(config) },
				{ static_cast<uint64_t>(partials) * 4, { } },
				{ 256, { } },
			};
			compute_plan.steps.push_back({ Kernel::ReducePartial, { 0, 1, -1, -1 }, { element_count }, partials, 1, false });
			compute_plan.steps.push_back({ Kernel::ReduceFinal, { -1, 1, 2, -1 }, { partials }, 1, 1, true });
			compute_plan.result = 2;
		} else if (config.kernel == kernels::kScan) {
			const uint32_t blocks = kernels::ceil_div(element_count, kernels::kScanBlock);
			const uint64_t sums_bytes = static_cast<uint64_t>(std::max(blocks, 64u)) * 4;
			compute_plan.buffers = {
				{ static_cast<uint64_t>(element_count) * 4, kernels::make_input(config) },
				{ static_cast<uint64_t>(element_count) * 4, { } },
				{ sums_bytes, { } },
			};
			compute_plan.steps.push_back({ Kernel::ScanBlock, { 0, 1, 2, -1 }, { element_count }, blocks, 1, false });
			compute_plan.steps.push_back({ Kernel::ScanSums, { -1, -1, 2, -1 }, { blocks }, 1, 1, true });
			compute_plan.steps.push_back({ Kernel::ScanAdd, { -1, 1, 2, -1 }, { element_count }, blocks, 1, true });
			compute_plan.result = 1;
		} else {
			const uint32_t tiles = element_count / kernels::kSgemmTile;
			const uint64_t matrix_bytes = static_cast<uint64_t>(element_count) * element_count * 4;
			compute_plan.buffers = {
				{ matrix_bytes, floats_to_words(kernels::make_matrix(config, 0)) },
				{ matrix_bytes, floats_to_words(kernels::make_matrix(config, 1)) },
				{ matrix_bytes, { } },
			};
			compute_plan.steps.push_back({ Kernel::Sgemm, { 0, 1, 2, -1 }, { element_count }, tiles, tiles, false });
			compute_plan.result = 2;
		}
		compute_plan.result_bytes = static_cast<uint64_t>(kernels::result_words(config)) * 4;

		NAB_ASSERT(!compute_plan.steps.empty(), "kernel plan must contain at least one dispatch step");
		NAB_ASSERT(compute_plan.result_bytes > 0, "kernel plan result byte count must be positive");
		return compute_plan;
	}

	static Plan build_sort_plan(const kernels::Config& config) {
		NAB_ASSERT(config.kernel == kernels::kSort, "sort plan builder requires sort kernel config");
		NAB_ASSERT(config.n % kernels::kSortTile == 0, "sort key count must be divisible by tile size");

		const uint32_t element_count = config.n;
		const uint32_t tiles = element_count / kernels::kSortTile;
		const uint32_t histogram_words = tiles * kernels::kSortDigits;
		const uint32_t blocks = kernels::ceil_div(histogram_words, kernels::kScanBlock);
		if (blocks > kernels::kScanBlock) { throw std::invalid_argument("sort: too many keys for a two-level histogram scan"); }

		// Buffers: 0 input keys, 1 and 2 ping-pong keys, 3 histograms, and 4 block sums.
		const uint64_t keys_bytes = static_cast<uint64_t>(element_count) * 4;
		const uint64_t sums_bytes = static_cast<uint64_t>(std::max(blocks, 64u)) * 4;
		Plan compute_plan;
		compute_plan.buffers = {
			{ keys_bytes, kernels::make_input(config) },
			{ keys_bytes, { } },
			{ keys_bytes, { } },
			{ static_cast<uint64_t>(histogram_words) * 4, { } },
			{ sums_bytes, { } },
		};
		for (uint32_t pass = 0; pass < kernels::kSortPasses; ++pass) {
			const int input_slot = pass == 0 ? 0 : 1 + static_cast<int>((pass - 1) % 2);
			const int output_slot = 1 + static_cast<int>(pass % 2);
			const uint32_t shift = pass * kernels::kSortBits;
			compute_plan.steps.push_back({ Kernel::SortHistogram, { input_slot, 3, -1, -1 }, { element_count, shift, tiles }, tiles, 1, pass > 0 });
			append_scan(compute_plan, 3, 4, histogram_words, BarrierMode::BEFORE);
			compute_plan.steps.push_back({ Kernel::SortScatter, { input_slot, 3, -1, output_slot }, { element_count, shift, tiles }, tiles, 1, true });
		}
		compute_plan.result = 1 + static_cast<int>((kernels::kSortPasses - 1) % 2);
		compute_plan.result_bytes = static_cast<uint64_t>(kernels::result_words(config)) * 4;

		NAB_ASSERT(compute_plan.steps.size() == kernels::kSortPasses * 5, "sort plan must emit five steps per radix pass");
		return compute_plan;
	}

	/// Exclusive scan of `count` words in buffer `data_slot` (slot 1), in place, with `sums_slot` (slot 2) holding block sums.
	/// Appends the three scan passes.
	static void append_scan(Plan& compute_plan, int data_slot, int sums_slot, uint32_t count, BarrierMode barrier_mode) {
		NAB_ASSERT(data_slot >= 0, "scan data buffer slot must be non-negative");
		NAB_ASSERT(sums_slot >= 0, "scan sums buffer slot must be non-negative");
		NAB_ASSERT(count > 0, "scan word count must be positive");

		const uint32_t blocks = kernels::ceil_div(count, kernels::kScanBlock);
		const bool barrier_before = barrier_mode == BarrierMode::BEFORE;
		compute_plan.steps.push_back({ Kernel::ScanBlockInPlace, { -1, data_slot, sums_slot, -1 }, { count }, blocks, 1, barrier_before });
		compute_plan.steps.push_back({ Kernel::ScanSums, { -1, -1, sums_slot, -1 }, { blocks }, 1, 1, true });
		compute_plan.steps.push_back({ Kernel::ScanAdd, { -1, data_slot, sums_slot, -1 }, { count }, blocks, 1, true });
	}

	static std::vector<uint32_t> floats_to_words(const std::vector<float>& values) {
		std::vector<uint32_t> words(values.size());
		if (!values.empty()) { std::memcpy(words.data(), values.data(), values.size() * 4); }

		NAB_ASSERT(words.size() == values.size(), "word vector length must match float vector length");
		return words;
	}

	static void validate_invariants(const Plan& compute_plan) {
		NAB_ASSERT(!compute_plan.buffers.empty(), "compute plan must allocate at least one buffer");
		NAB_ASSERT(!compute_plan.steps.empty(), "compute plan must contain at least one step");
		NAB_ASSERT(!compute_plan.kernels.empty(), "compute plan must list at least one kernel");
		NAB_ASSERT(compute_plan.result >= 0, "compute plan result slot must be non-negative");
		const auto result_index = static_cast<size_t>(compute_plan.result);
		NAB_ASSERT(result_index < compute_plan.buffers.size(), "compute plan result slot must reference a buffer");
		NAB_ASSERT(compute_plan.result_bytes > 0, "compute plan result byte count must be positive");
		NAB_ASSERT(compute_plan.result_bytes <= compute_plan.buffers[result_index].bytes, "compute plan result bytes must fit within result buffer");
		for (const Buffer& buffer : compute_plan.buffers) {
			NAB_ASSERT(buffer.bytes > 0, "compute plan buffer byte size must be positive");
			NAB_ASSERT(buffer.init.size() * 4 <= buffer.bytes, "buffer initial payload must fit within buffer bytes");
		}
		for (const Step& step : compute_plan.steps) {
			NAB_ASSERT(step.groups_x > 0, "step x workgroup count must be positive");
			NAB_ASSERT(step.groups_y > 0, "step y workgroup count must be positive");
			for (const int slot : step.slots) {
				NAB_ASSERT(slot >= -1, "step buffer slot index must be -1 or non-negative");
				NAB_ASSERT(slot < static_cast<int>(compute_plan.buffers.size()), "step buffer slot must reference an allocated buffer");
			}
		}
	}

} // namespace nab::compute
