#pragma once

#include <nab/assert.h>

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace nab {

	/// Calls `process(i)` for every i below count, striding the indices over at most workers_max threads.
	/// Callbacks must not throw, and they run serially in browser builds without pthreads.
	template <typename Callback> void parallel_for(size_t count, unsigned workers_max, const Callback& process) {
		NAB_ASSERT(workers_max > 0, "worker limit must be positive");

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
		for (size_t i = 0; i < count; ++i) { process(i); }
#else
		const unsigned workers = std::max(1u, std::min(workers_max, std::thread::hardware_concurrency()));
		if (workers == 1) {
			for (size_t i = 0; i < count; ++i) { process(i); }
			return;
		}
		std::vector<std::thread> threads;
		threads.reserve(workers);
		for (unsigned worker = 0; worker < workers; ++worker) {
			threads.emplace_back([&process, count, worker, workers] {
				for (size_t i = worker; i < count; i += workers) { process(i); }
			});
		}
		for (std::thread& thread : threads) { thread.join(); }
#endif
	}

} // namespace nab
