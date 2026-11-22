#pragma once
// Compute kernels: reduction, prefix scan, radix sort and SGEMM. The kernels are the same Slang code
// on every backend (shaders/common/kernels_common.slang); only how they reach their buffers and
// parameters differs. Each frame runs the whole algorithm on the same input, so the GPU time is the
// kernel's and the CPU time is recording its chain of dispatches and barriers.
//
//   reduce  sum of n uint32 (wrapping). Pass 1: each workgroup sums kReduceTile elements into a
//           partial; pass 2: one workgroup sums the partials.
//   scan    exclusive prefix sum of n uint32. Scan within blocks of kScanBlock, scan of the block
//           sums in one workgroup, add the block offsets back. n <= kScanBlock^2.
//   sort    LSD radix sort of n uint32 keys, kSortBits bits per pass: per-tile digit histograms, a
//           scan of them (the scan above), and a stable scatter. n / kSortTile * 16 <= kScanBlock^2.
//   sgemm   C = A * B for n x n row-major float matrices, 16x16 shared-memory tiles. A and B hold
//           small integers, so every sum is exact and the result can be compared bit for bit.
//
// Every kernel uses 256 threads per workgroup and 4 buffer slots plus 4 uint parameters; the slot
// and parameter assignment of each dispatch is listed in kernels_common.slang.

#include <nab/tests/common.h>

namespace nab::kernels {

inline constexpr const char* kReduce = "reduce";
inline constexpr const char* kScan = "scan";
inline constexpr const char* kSort = "sort";
inline constexpr const char* kSgemm = "sgemm";

inline constexpr uint32_t kReduceTile = 4096;  // elements per workgroup in reduce pass 1
inline constexpr uint32_t kScanBlock = 1024;   // elements per workgroup in scan
inline constexpr uint32_t kSortTile = 256;     // keys per workgroup in sort
inline constexpr uint32_t kSortBits = 4;
inline constexpr uint32_t kSortPasses = 32 / kSortBits;
inline constexpr uint32_t kSortDigits = 1u << kSortBits;
inline constexpr uint32_t kSgemmTile = 16;

bool is_kernel(const std::string& test);

struct Config {
	std::string kernel;
	uint32_t n = 0;
};

// n: reduce default 1<<20, scan 1<<20, sort 1<<18, sgemm 512
Config parse(const std::string& test, const Params& params);

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// Inputs, deterministic in n
std::vector<uint32_t> make_input(const Config& c);             // reduce, scan, sort
std::vector<float> make_matrix(const Config& c, uint32_t which);  // sgemm: 0 = A, 1 = B

// Words the result occupies: reduce 1, scan and sort n, sgemm n * n
uint32_t result_words(const Config& c);

}  // namespace nab::kernels
