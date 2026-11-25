#pragma once
// GPT-2 124M inference, fp32, as compute dispatches from the shared dispatch list
// (nab/tests/compute_plan.h). The kernels are the gpt* functions in shaders/common/kernels_common.slang.
//
// One frame is what a chat turn costs at its two extremes: a prefill of `tokens` prompt tokens
// (batched matrix multiplies, causal attention over the prompt), then one decode step for the next
// token against the KV cache that prefill filled (matrix-vector multiplies, attention over the cache).
// Each is 12 layers of layernorm, QKV projection, attention, output projection with the residual,
// layernorm and the GELU MLP with the residual, then the final layernorm and the tied LM head. Both
// steps produce logits for one position, the last prompt token and the decoded one; every frame
// recomputes everything, so frames are identical.
//
// The weights are the pinned Hugging Face checkpoint (assets/fetch.py gpt2), one buffer per tensor.
// The prompt is the token ids in tests/reference/gpt2.json, and the verifier compares the two rows of
// logits with tests/reference/gpt2-<tokens>.f32, which Hugging Face transformers produced from the
// same weights (scripts/gpt2_reference.py).
//
// Result buffer: 2 x kVocab float logits, row 0 after prefill and row 1 after the decode step.

#include <nab/tests/common.h>
#include <nab/tests/compute_plan.h>

namespace nab::gpt2 {

inline constexpr const char* kName = "gpt2";

// GPT-2 124M; the kernels have these built in
inline constexpr uint32_t kLayers = 12;
inline constexpr uint32_t kEmbed = 768;
inline constexpr uint32_t kHeads = 12;
inline constexpr uint32_t kVocab = 50257;
inline constexpr uint32_t kMaxKeys = 256;  // the attention kernel gives each key a thread

struct Config {
	uint32_t tokens = 0;  // prefill length, a multiple of 32; the decode step is position `tokens`
};

// tokens (default 64)
Config parse(const Params& params);

// Loads the weights and the prompt (throws std::runtime_error if the asset is missing)
compute::Plan plan(const Config& c);

}  // namespace nab::gpt2
