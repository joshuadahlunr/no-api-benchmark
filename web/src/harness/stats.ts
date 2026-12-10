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

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const rank = p * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  const t = rank - lo;
  return sorted[lo] + (sorted[hi] - sorted[lo]) * t;
}

export function computeStats(values: number[]): Stats {
  const n = values.length;
  if (n === 0) {
    return { n: 0, mean: 0, stddev: 0, min: 0, p5: 0, median: 0, p95: 0, p99: 0, max: 0 };
  }
  const sorted = values.slice().sort((a, b) => a - b);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += sorted[i];
  const mean = sum / n;
  let variance = 0;
  for (let i = 0; i < n; i++) {
    const d = sorted[i] - mean;
    variance += d * d;
  }
  const stddev = n > 1 ? Math.sqrt(variance / (n - 1)) : 0;
  return {
    n,
    mean,
    stddev,
    min: sorted[0],
    p5: percentile(sorted, 0.05),
    median: percentile(sorted, 0.5),
    p95: percentile(sorted, 0.95),
    p99: percentile(sorted, 0.99),
    max: sorted[n - 1],
  };
}
