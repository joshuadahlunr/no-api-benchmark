#pragma once
/// Compute kernels: reduction, prefix scan, radix sort, and SGEMM sharing shaders/common/kernels_common.slang across backends.
/// Each frame executes the full algorithm on identical input so GPU time reflects kernel execution and CPU time reflects dispatch and barrier recording.
///
/// - `reduce`: wrapping sum of n uint32 values in two passes (partial sums per kReduceTile, then final reduction).
/// - `scan`: exclusive prefix sum of n uint32 values (per-block scan, block-sum scan, offset addition; n <= kScanBlock^2).
/// - `sort`: LSD radix sort of n uint32 keys, kSortBits per pass (tile histograms, scan, stable scatter).
/// - `sgemm`: C = A * B for n x n row-major integer-valued float matrices in 16x16 shared-memory tiles for bit-exact verification.
/// Every kernel uses 256 threads per workgroup, 4 buffer slots, and 4 uint parameters.

#include <nab/tests/common.h>

namespace nab::kernels {

	inline constexpr const char* kReduce = "reduce";
	inline constexpr const char* kScan = "scan";
	inline constexpr const char* kSort = "sort";
	inline constexpr const char* kSgemm = "sgemm";

	inline constexpr uint32_t kReduceTile = 4096; // elements per workgroup in reduce pass 1
	inline constexpr uint32_t kScanBlock = 1024; // elements per workgroup in scan
	inline constexpr uint32_t kSortTile = 256; // keys per workgroup in sort
	inline constexpr uint32_t kSortBits = 4;
	inline constexpr uint32_t kSortPasses = 32 / kSortBits;
	inline constexpr uint32_t kSortDigits = 1u << kSortBits;
	inline constexpr uint32_t kSgemmTile = 16;

	[[nodiscard]] bool is_kernel(const std::string& test);

	struct Config {
		std::string kernel;
		uint32_t n = 0;
	};

	// Reads n (defaults: reduce 1<<20, scan 1<<20, sort 1<<18, sgemm 512).
	[[nodiscard]] Config parse(const std::string& test, const Params& params);

	[[nodiscard]] inline uint32_t ceil_div(uint32_t numerator, uint32_t denominator) {
		NAB_ASSERT(denominator > 0, "divisor must be positive");

		return (numerator + denominator - 1) / denominator;
	}

	// Deterministic inputs keyed by n.
	[[nodiscard]] std::vector<uint32_t> make_input(const Config& config); // reduce, scan, sort
	[[nodiscard]] std::vector<float> make_matrix(const Config& config, uint32_t which); // sgemm: 0 = A, 1 = B

	// Result word count: reduce 1, scan and sort n, sgemm n * n.
	[[nodiscard]] uint32_t result_words(const Config& config);

} // namespace nab::kernels
