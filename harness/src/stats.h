#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace nab {

struct Stats {
	size_t n = 0;
	double mean = 0, stddev = 0, min = 0, max = 0;
	double median = 0, p5 = 0, p95 = 0, p99 = 0;
};

// Linear interpolation between closest ranks, on sorted input
inline double percentile(const std::vector<double>& sorted, double p) {
	if(sorted.empty()) return 0;
	double rank = p * (double)(sorted.size() - 1);
	size_t lo = (size_t)std::floor(rank), hi = (size_t)std::ceil(rank);
	double t = rank - (double)lo;
	return sorted[lo] + (sorted[hi] - sorted[lo]) * t;
}

inline Stats compute_stats(std::vector<double> v) {
	Stats s;
	s.n = v.size();
	if(v.empty()) return s;
	std::sort(v.begin(), v.end());
	double sum = 0;
	for(double x: v) sum += x;
	s.mean = sum / (double)v.size();
	double var = 0;
	for(double x: v) var += (x - s.mean) * (x - s.mean);
	s.stddev = v.size() > 1 ? std::sqrt(var / (double)(v.size() - 1)) : 0;
	s.min = v.front();
	s.max = v.back();
	s.median = percentile(v, 0.5);
	s.p5 = percentile(v, 0.05);
	s.p95 = percentile(v, 0.95);
	s.p99 = percentile(v, 0.99);
	return s;
}

}  // namespace nab
