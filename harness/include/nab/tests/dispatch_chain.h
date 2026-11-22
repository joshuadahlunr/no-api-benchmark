#pragma once
// Chains of tiny compute dispatches: the per-dispatch cost of the API, and the cost of the barriers
// between them.
//
// Every dispatch is one workgroup of kThreads threads, so the GPU work is negligible and what is
// measured is recording, submission and the synchronization between dispatches.
//   dependent    dispatch i reads what dispatch i-1 wrote, with a compute->compute barrier between
//                every pair: data[t] = i == 0 ? t : data[t] * 3 + i
//   independent  every dispatch writes its own slice and needs no barrier: out[i * kThreads + t] =
//                hash32(i * kThreads + t). An API that cannot tell the two apart pays for barriers
//                here too.
// Each dispatch gets its index i through the API's per-dispatch data path (push constant, dynamic
// offset, root pointer).

#include <nab/tests/common.h>

namespace nab::dispatch_chain {

inline constexpr const char* kName = "dispatch_chain";
inline constexpr uint32_t kThreads = 256;

struct Config {
	uint32_t dispatches = 0;
	bool dependent = true;
};

// dispatches (default 100), variant dependent|independent (default dependent)
Config parse(const Params& params);

// Size in words of the buffer the test leaves its result in
inline uint32_t result_words(const Config& c) { return c.dependent ? kThreads : c.dispatches * kThreads; }

}  // namespace nab::dispatch_chain
