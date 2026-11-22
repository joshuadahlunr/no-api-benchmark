#include <nab/tests/kernels.h>

#include "../src/verify.h"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace nab {

namespace kernels {

bool is_kernel(const std::string& test) {
	return test == kReduce || test == kScan || test == kSort || test == kSgemm;
}

Config parse(const std::string& test, const Params& params) {
	Config c;
	c.kernel = test;
	if(test == kReduce) {
		c.n = (uint32_t)param_range(params, "n", 1 << 20, 1, (int64_t)kReduceTile * 65535);
		if(ceil_div(c.n, kReduceTile) > 256 * 64)
			throw std::invalid_argument("reduce: n / kReduceTile partials must fit the final pass");
	} else if(test == kScan) {
		c.n = (uint32_t)param_range(params, "n", 1 << 20, 1, (int64_t)kScanBlock * kScanBlock);
	} else if(test == kSort) {
		c.n = (uint32_t)param_range(params, "n", 1 << 18, kSortTile, 1 << 24);
		if(c.n % kSortTile) throw std::invalid_argument("sort: n must be a multiple of 256");
	} else if(test == kSgemm) {
		c.n = (uint32_t)param_range(params, "n", 512, kSgemmTile, 4096);
		if(c.n % kSgemmTile) throw std::invalid_argument("sgemm: n must be a multiple of 16");
	} else {
		throw std::invalid_argument("not a kernel test: " + test);
	}
	return c;
}

std::vector<uint32_t> make_input(const Config& c) {
	std::vector<uint32_t> out(c.n);
	for(uint32_t i = 0; i < c.n; ++i) {
		uint32_t h = hash32(i ^ 0x13570000u);
		// Small values for the sums, so a scan's prefix sums stay meaningful; full 32-bit keys to sort
		out[i] = c.kernel == kSort ? h : (h & 0xffu);
	}
	return out;
}

std::vector<float> make_matrix(const Config& c, uint32_t which) {
	std::vector<float> out((size_t)c.n * c.n);
	for(size_t i = 0; i < out.size(); ++i)
		out[i] = (float)((int)(hash32((uint32_t)i * 2 + which) % 5u) - 2);  // -2..2: sums stay exact
	return out;
}

uint32_t result_words(const Config& c) {
	if(c.kernel == kReduce) return 1;
	if(c.kernel == kSgemm) return c.n * c.n;
	return c.n;
}

}  // namespace kernels

VerifyResult verify_kernel(const std::string& test, const Params& params, const Image& image) {
	auto c = kernels::parse(test, params);
	auto got = image_words(image);
	if(got.size() != kernels::result_words(c))
		return {false, std::format("result has {} words, expected {}", got.size(), kernels::result_words(c))};

	if(c.kernel == kernels::kSgemm) {
		// Every 7th row: a full check is n^3 on the CPU, and a wrong kernel is wrong everywhere
		auto a = kernels::make_matrix(c, 0), b = kernels::make_matrix(c, 1);
		const uint32_t n = c.n;
		uint64_t wrong = 0, checked = 0;
		std::string first;
		std::vector<float> row(n);
		for(uint32_t r = 0; r < n; r += 7) {
			std::fill(row.begin(), row.end(), 0.0f);
			for(uint32_t k = 0; k < n; ++k) {
				float av = a[(size_t)r * n + k];
				const float* brow = &b[(size_t)k * n];
				for(uint32_t col = 0; col < n; ++col) row[col] += av * brow[col];
			}
			for(uint32_t col = 0; col < n; ++col) {
				float g;
				std::memcpy(&g, &got[(size_t)r * n + col], 4);
				++checked;
				if(g != row[col] && wrong++ == 0) first = std::format("first at ({}, {}): got {}, expected {}", r, col, g, row[col]);
			}
		}
		if(wrong) return {false, std::format("{} of {} checked elements wrong; {}", wrong, checked, first)};
		return {true, std::format("{} elements (every 7th row) match", checked)};
	}

	auto input = kernels::make_input(c);
	std::vector<uint32_t> expected;
	if(c.kernel == kernels::kReduce) {
		uint32_t sum = 0;
		for(uint32_t v: input) sum += v;
		expected = {sum};
	} else if(c.kernel == kernels::kScan) {
		expected.resize(c.n);
		uint32_t sum = 0;
		for(uint32_t i = 0; i < c.n; ++i) { expected[i] = sum; sum += input[i]; }
	} else {
		expected = input;
		std::sort(expected.begin(), expected.end());
	}
	uint64_t wrong = 0;
	std::string first;
	for(size_t i = 0; i < expected.size(); ++i)
		if(got[i] != expected[i] && wrong++ == 0)
			first = std::format("first at {}: got {}, expected {}", i, got[i], expected[i]);
	if(wrong) return {false, std::format("{} of {} words wrong; {}", wrong, expected.size(), first)};
	return {true, std::format("all {} words match", expected.size())};
}

}  // namespace nab
