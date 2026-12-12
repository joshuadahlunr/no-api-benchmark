#pragma once
/// CPU-to-GPU and GPU-to-CPU memory transfers, measuring one complete transfer per frame.
/// - `upload`: host array to GPU-private buffer via staging and copy.
/// - `readback`: GPU-private buffer to host array via copy, wait, and host read.
/// Each frame waits for completion (no GPU timestamps); verification checks hash32(i) in every 32-bit word.

#include <nab/tests/common.h>

namespace nab::transfer {

	inline constexpr const char* kName = "transfer";

	struct Config {
		uint64_t bytes = 0;
		bool upload = true;
	};

	// Reads direction (upload default or readback) and bytes (default 1048576, multiple of 256).
	[[nodiscard]] Config parse(const Params& params);

	[[nodiscard]] std::vector<uint32_t> pattern(const Config& config);

} // namespace nab::transfer
