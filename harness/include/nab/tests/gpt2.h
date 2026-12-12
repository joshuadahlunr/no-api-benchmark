#pragma once
/// GPT-2 124M fp32 inference as compute dispatches from the shared dispatch list (nab/tests/compute_plan.h).
/// Kernels are the gpt* functions in shaders/common/kernels_common.slang.
///
/// Each frame runs prefill over `tokens` prompt tokens followed by one decode step against the filled KV cache.
/// Both stages execute 12 transformer layers plus final layernorm and tied LM head, writing 2 x kVocab float logits.
/// Weights come from assets/fetch.py gpt2, prompt tokens from tests/reference/gpt2.json, and reference logits from tests/reference/gpt2-<tokens>.f32.

#include <nab/tests/common.h>
#include <nab/tests/compute_plan.h>

namespace nab::gpt2 {

	inline constexpr const char* kName = "gpt2";

	// GPT-2 124M dimensions built into the kernels.
	inline constexpr uint32_t kLayers = 12;
	inline constexpr uint32_t kEmbed = 768;
	inline constexpr uint32_t kHeads = 12;
	inline constexpr uint32_t kVocab = 50257;
	inline constexpr uint32_t kMaxKeys = 256; // attention kernel assigns one thread per key

	struct Config {
		uint32_t tokens = 0; // prefill length, a multiple of 32; decode runs at position `tokens`
	};

	// Reads tokens (default 64).
	[[nodiscard]] Config parse(const Params& params);

	// Loads weights and prompt; throws std::runtime_error if the asset is missing.
	[[nodiscard]] compute::Plan plan(const Config& config);

} // namespace nab::gpt2
