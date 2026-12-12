#pragma once
/// Chains of tiny compute dispatches measuring per-dispatch recording, submission, and barrier overhead.
///
/// Every dispatch runs one workgroup of kThreads threads so GPU work stays negligible.
/// - `dependent`: dispatch i reads dispatch i - 1 with a compute-to-compute barrier between pairs (`data[t] = i == 0 ? t : data[t] * 3 + i`).
/// - `independent`: every dispatch writes its own slice (`out[i * kThreads + t] = hash32(i * kThreads + t)`) with no barrier needed.
/// Each dispatch receives its index i through the API's per-dispatch parameter path.

#include <nab/tests/common.h>

namespace nab::dispatch_chain {

	inline constexpr const char* kName = "dispatch_chain";
	inline constexpr uint32_t kThreads = 256;

	struct Config {
		uint32_t dispatches = 0;
		bool dependent = true;
	};

	// Reads dispatches (default 100) and variant (dependent default or independent).
	[[nodiscard]] Config parse(const Params& params);

	// Word count of the output buffer.
	[[nodiscard]] inline uint32_t result_words(const Config& config) { return config.dependent ? kThreads : config.dispatches * kThreads; }

} // namespace nab::dispatch_chain
