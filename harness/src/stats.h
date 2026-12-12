#pragma once

#include <nab/assert.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace nab {

	struct Stats {
		size_t count = 0;
		double mean = 0.0;
		double stddev = 0.0;
		double min = 0.0;
		double max = 0.0;
		double median = 0.0;
		double p5 = 0.0;
		double p95 = 0.0;
		double p99 = 0.0;
	};

	inline void validate_invariants(const Stats& stats) {
		if (stats.count == 0) { return; }
		NAB_ASSERT(stats.min <= stats.p5, "minimum must not exceed p5");
		NAB_ASSERT(stats.p5 <= stats.median, "p5 must not exceed median");
		NAB_ASSERT(stats.median <= stats.p95, "median must not exceed p95");
		NAB_ASSERT(stats.p95 <= stats.p99, "p95 must not exceed p99");
		NAB_ASSERT(stats.p99 <= stats.max, "p99 must not exceed maximum");
		NAB_ASSERT(stats.stddev >= 0.0, "standard deviation must be non-negative");
	}

	// Linearly interpolates between closest ranks on sorted input.
	[[nodiscard]] inline double percentile(const std::vector<double>& sorted, double fraction) {
		NAB_ASSERT(fraction >= 0.0, "percentile fraction must be at least 0");
		NAB_ASSERT(fraction <= 1.0, "percentile fraction must be at most 1");

		if (sorted.empty()) { return 0.0; }
		const double rank = fraction * static_cast<double>(sorted.size() - 1);
		const auto lo = static_cast<size_t>(std::floor(rank));
		const auto hi = static_cast<size_t>(std::ceil(rank));

		NAB_ASSERT(lo <= hi, "lower rank index must not exceed upper rank index");
		NAB_ASSERT(hi < sorted.size(), "upper rank index must be within sample bounds");

		const double weight = rank - static_cast<double>(lo);
		return sorted[lo] + (sorted[hi] - sorted[lo]) * weight;
	}

	[[nodiscard]] inline Stats compute_stats(std::vector<double> samples) {
		Stats stats;
		stats.count = samples.size();
		if (samples.empty()) { return stats; }
		std::sort(samples.begin(), samples.end());
		double sum = 0.0;
		for (const double sample : samples) { sum += sample; }
		stats.mean = sum / static_cast<double>(samples.size());
		double variance_sum = 0.0;
		for (const double sample : samples) {
			const double delta = sample - stats.mean;
			variance_sum += delta * delta;
		}
		stats.stddev = samples.size() > 1 ? std::sqrt(variance_sum / static_cast<double>(samples.size() - 1)) : 0.0;
		stats.min = samples.front();
		stats.max = samples.back();
		stats.median = percentile(samples, 0.5);
		stats.p5 = percentile(samples, 0.05);
		stats.p95 = percentile(samples, 0.95);
		stats.p99 = percentile(samples, 0.99);

		validate_invariants(stats);
		return stats;
	}

} // namespace nab
