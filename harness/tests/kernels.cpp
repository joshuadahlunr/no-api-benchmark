#include <nab/tests/kernels.h>

#include "verify.h"

#include <algorithm>
#include <bit>
#include <format>
#include <stdexcept>

namespace nab {

	static void validate_invariants(const kernels::Config& config);
	static VerifyResult verify_sgemm(const kernels::Config& config, const std::vector<uint32_t>& actual_words);
	static std::vector<uint32_t> expected_integer_result(const kernels::Config& config);

	namespace kernels {

		bool is_kernel(const std::string& test) {
			NAB_ASSERT(!test.empty(), "test name must not be empty");

			return test == kReduce || test == kScan || test == kSort || test == kSgemm;
		}

		Config parse(const std::string& test, const Params& params) {
			NAB_ASSERT(!test.empty(), "test name must not be empty");

			Config config;
			config.kernel = test;
			if (test == kReduce) {
				config.n = static_cast<uint32_t>(param_range(params, "n", 1 << 20, 1, static_cast<int64_t>(kReduceTile) * 65535));
				if (ceil_div(config.n, kReduceTile) > 256 * 64) { throw std::invalid_argument("reduce: n / kReduceTile partials must fit the final pass"); }
			} else if (test == kScan) {
				config.n = static_cast<uint32_t>(param_range(params, "n", 1 << 20, 1, static_cast<int64_t>(kScanBlock) * kScanBlock));
			} else if (test == kSort) {
				config.n = static_cast<uint32_t>(param_range(params, "n", 1 << 18, kSortTile, 1 << 24));
				if (config.n % kSortTile != 0) { throw std::invalid_argument("sort: n must be a multiple of 256"); }
			} else if (test == kSgemm) {
				config.n = static_cast<uint32_t>(param_range(params, "n", 512, kSgemmTile, 4096));
				if (config.n % kSgemmTile != 0) { throw std::invalid_argument("sgemm: n must be a multiple of 16"); }
			} else {
				throw std::invalid_argument("not a kernel test: " + test);
			}

			validate_invariants(config);
			return config;
		}

		std::vector<uint32_t> make_input(const Config& config) {
			validate_invariants(config);

			std::vector<uint32_t> values(config.n);
			for (uint32_t i = 0; i < config.n; ++i) {
				const uint32_t hashed = hash32(i ^ 0x13570000u);
				// Small values keep prefix sums meaningful while sort uses full 32-bit keys.
				values[i] = config.kernel == kSort ? hashed : (hashed & 0xffu);
			}

			NAB_ASSERT(values.size() == config.n, "input length must match configured element count");
			return values;
		}

		std::vector<float> make_matrix(const Config& config, uint32_t which) {
			validate_invariants(config);
			NAB_ASSERT(config.kernel == kSgemm, "matrix generation applies only to sgemm");
			NAB_ASSERT(which <= 1, "matrix selector must be 0 or 1");

			std::vector<float> matrix(static_cast<size_t>(config.n) * config.n);
			for (size_t i = 0; i < matrix.size(); ++i) {
				const int entry = static_cast<int>(hash32(static_cast<uint32_t>(i) * 2 + which) % 5u) - 2; // -2..2: sums stay exact
				matrix[i] = static_cast<float>(entry);
			}

			NAB_ASSERT(matrix.size() == static_cast<size_t>(config.n) * config.n, "matrix size must equal n squared");
			return matrix;
		}

		uint32_t result_words(const Config& config) {
			validate_invariants(config);

			if (config.kernel == kReduce) { return 1; }
			if (config.kernel == kSgemm) { return config.n * config.n; }
			return config.n;
		}

	} // namespace kernels

	VerifyResult verify_kernel(const std::string& test, const Params& params, const Image& image) {
		NAB_ASSERT(!test.empty(), "test name must not be empty");

		const kernels::Config config = kernels::parse(test, params);
		const std::vector<uint32_t> actual_words = image_words(image);
		const uint32_t expected_count = kernels::result_words(config);
		if (actual_words.size() != expected_count) { return { false, std::format("result has {} words, expected {}", actual_words.size(), expected_count) }; }

		if (config.kernel == kernels::kSgemm) { return verify_sgemm(config, actual_words); }

		const std::vector<uint32_t> expected = expected_integer_result(config);
		NAB_ASSERT(expected.size() == actual_words.size(), "reference word count must match result word count");
		uint64_t mismatches = 0;
		std::string first_mismatch;
		for (size_t i = 0; i < expected.size(); ++i) {
			if (actual_words[i] != expected[i]) {
				if (mismatches == 0) { first_mismatch = std::format("first at {}: got {}, expected {}", i, actual_words[i], expected[i]); }
				++mismatches;
			}
		}
		if (mismatches > 0) { return { false, std::format("{} of {} words wrong; {}", mismatches, expected.size(), first_mismatch) }; }
		return { true, std::format("all {} words match", expected.size()) };
	}

	// --- helpers ---

	static void validate_invariants(const kernels::Config& config) {
		NAB_ASSERT(kernels::is_kernel(config.kernel), "kernel name must be a known kernel test");
		NAB_ASSERT(config.n > 0, "kernel element count must be positive");
	}

	static VerifyResult verify_sgemm(const kernels::Config& config, const std::vector<uint32_t>& actual_words) {
		validate_invariants(config);
		NAB_ASSERT(actual_words.size() == static_cast<size_t>(config.n) * config.n, "sgemm word count must equal n squared");

		// Check every 7th row so CPU verification stays fast while catching any kernel error.
		const std::vector<float> matrix_a = kernels::make_matrix(config, 0);
		const std::vector<float> matrix_b = kernels::make_matrix(config, 1);
		const uint32_t dimension = config.n;
		uint64_t mismatches = 0;
		uint64_t checked = 0;
		std::string first_mismatch;
		std::vector<float> row_values(dimension);
		for (uint32_t row = 0; row < dimension; row += 7) {
			std::fill(row_values.begin(), row_values.end(), 0.0f);
			for (uint32_t k = 0; k < dimension; ++k) {
				const float a_value = matrix_a[static_cast<size_t>(row) * dimension + k];
				const float* b_row = &matrix_b[static_cast<size_t>(k) * dimension];
				for (uint32_t column = 0; column < dimension; ++column) { row_values[column] += a_value * b_row[column]; }
			}
			for (uint32_t column = 0; column < dimension; ++column) {
				const float actual = std::bit_cast<float>(actual_words[static_cast<size_t>(row) * dimension + column]);
				++checked;
				if (actual != row_values[column]) {
					if (mismatches == 0) { first_mismatch = std::format("first at ({}, {}): got {}, expected {}", row, column, actual, row_values[column]); }
					++mismatches;
				}
			}
		}
		if (mismatches > 0) { return { false, std::format("{} of {} checked elements wrong; {}", mismatches, checked, first_mismatch) }; }
		return { true, std::format("{} elements (every 7th row) match", checked) };
	}

	static std::vector<uint32_t> expected_integer_result(const kernels::Config& config) {
		validate_invariants(config);

		const std::vector<uint32_t> input = kernels::make_input(config);
		if (config.kernel == kernels::kReduce) {
			uint32_t sum = 0;
			for (const uint32_t value : input) { sum += value; }
			return { sum };
		}
		if (config.kernel == kernels::kScan) {
			std::vector<uint32_t> expected(config.n);
			uint32_t sum = 0;
			for (uint32_t i = 0; i < config.n; ++i) {
				expected[i] = sum;
				sum += input[i];
			}
			return expected;
		}
		std::vector<uint32_t> expected = input;
		std::sort(expected.begin(), expected.end());

		NAB_ASSERT(expected.size() == config.n, "sorted output length must equal input length");
		return expected;
	}

} // namespace nab
