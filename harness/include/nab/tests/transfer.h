#pragma once
// Moving data between the CPU and GPU-private memory, one complete transfer per frame.
//   upload    host array -> GPU-private buffer: whatever staging the API needs, then the copy
//   readback  GPU-private buffer -> host array: the copy, the wait, and the read into host memory
// Each frame waits for its transfer, so the reported CPU time is the wall time of one complete
// transfer, start to data in place; no GPU timestamps are taken. The buffer holds hash32(i) in word
// i, which verification checks: on the GPU buffer after an upload, on the host array after a readback.

#include <nab/tests/common.h>

namespace nab::transfer {

inline constexpr const char* kName = "transfer";

struct Config {
	bool upload = true;
	uint64_t bytes = 0;
};

// direction upload|readback (default upload), bytes (default 1048576, a multiple of 256)
Config parse(const Params& params);

std::vector<uint32_t> pattern(const Config& c);

}  // namespace nab::transfer
