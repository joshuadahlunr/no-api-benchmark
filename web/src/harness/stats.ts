// Statistics computation matching harness/src/stats.h identically.

export interface Stats {
	n: number;
	mean: number;
	stddev: number;
	min: number;
	p5: number;
	median: number;
	p95: number;
	p99: number;
	max: number;
}

function percentile(sorted: number[], fraction: number): number {
	if (sorted.length === 0) {
		return 0;
	}
	const rank = fraction * (sorted.length - 1);
	const lo = Math.floor(rank);
	const hi = Math.ceil(rank);
	const weight = rank - lo;
	return sorted[lo] + (sorted[hi] - sorted[lo]) * weight;
}

export function computeStats(values: number[]): Stats {
	const count = values.length;
	if (count === 0) {
		return { n: 0, mean: 0, stddev: 0, min: 0, p5: 0, median: 0, p95: 0, p99: 0, max: 0 };
	}
	const sorted = values.slice().sort((a, b) => a - b);
	let sum = 0;
	for (let i = 0; i < count; i++) {
		sum += sorted[i];
	}
	const mean = sum / count;
	let variance = 0;
	for (let i = 0; i < count; i++) {
		const delta = sorted[i] - mean;
		variance += delta * delta;
	}
	const stddev = count > 1 ? Math.sqrt(variance / (count - 1)) : 0;
	return {
		n: count,
		mean,
		stddev,
		min: sorted[0],
		p5: percentile(sorted, 0.05),
		median: percentile(sorted, 0.5),
		p95: percentile(sorted, 0.95),
		p99: percentile(sorted, 0.99),
		max: sorted[count - 1],
	};
}
