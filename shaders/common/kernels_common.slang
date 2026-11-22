// The compute kernels every backend runs (harness/include/nab/tests/compute_plan.h). Each is
// written against IKernelIO, the four buffer slots and four parameters a dispatch is given, so the
// only thing that differs between frameworks is how a dispatch reaches its buffers -- descriptor
// sets, bind groups or root pointers -- which each backend's shader supplies as an IKernelIO.
//
// Slots and parameters per kernel:
//   chainDependent     slot 0 data                         p0 dispatch index
//   chainIndependent   slot 0 output                       p0 dispatch index
//   reducePartial      slot 0 input, 1 partials            p0 n
//   reduceFinal        slot 1 partials, 2 result           p0 partial count
//   scanBlock          slot 0 input, 1 output, 2 sums      p0 n
//   scanBlockInPlace   slot 1 data, 2 sums                 p0 n
//   scanSums           slot 2 sums (<= 1024)               p0 count
//   scanAdd            slot 1 data, 2 sums                 p0 n
//   sortHistogram      slot 0 keys, 1 histograms           p0 n, p1 shift, p2 tiles
//   sortScatter        slot 0 keys in, 1 scanned hist, 3 keys out    as sortHistogram
//   sgemm              slot 0 A, 1 B, 2 C                  p0 n

import nab_common;

interface IKernelIO {
	uint load(uint slot, uint index);
	void store(uint slot, uint index, uint value);
	uint param(uint k);
}

static const uint kGroup = 256;

groupshared uint gsU[256];
groupshared uint gsCounts[8 * 256];
groupshared float gsA[16][16];
groupshared float gsB[16][16];
groupshared uint gsN;

// ---------------------------------------------------------------------------
// dispatch_chain
// ---------------------------------------------------------------------------

void chainDependentKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) {
	let i = io.param(0);
	let t = thread.x;
	io.store(0, t, i == 0 ? t : io.load(0, t) * 3u + i);
}

void chainIndependentKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) {
	let index = io.param(0) * kGroup + thread.x;
	io.store(0, index, nabHash(index));
}

// ---------------------------------------------------------------------------
// Reduction
// ---------------------------------------------------------------------------

// Sums gsU[0..255] into gsU[0]; gsU must be written and synchronized
void reduceShared(uint t) {
	for(uint stride = kGroup / 2; stride > 0; stride >>= 1) {
		if(t < stride) gsU[t] += gsU[t + stride];
		GroupMemoryBarrierWithGroupSync();
	}
}

void reducePartialKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) {
	let n = io.param(0);
	let t = thread.x;
	let base = group.x * 4096u;
	uint sum = 0;
	for(uint k = 0; k < 16; ++k) {
		let i = base + k * kGroup + t;
		if(i < n) sum += io.load(0, i);
	}
	gsU[t] = sum;
	GroupMemoryBarrierWithGroupSync();
	reduceShared(t);
	if(t == 0) io.store(1, group.x, gsU[0]);
}

void reduceFinalKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) {
	let count = io.param(0);
	let t = thread.x;
	uint sum = 0;
	for(uint i = t; i < count; i += kGroup) sum += io.load(1, i);
	gsU[t] = sum;
	GroupMemoryBarrierWithGroupSync();
	reduceShared(t);
	if(t == 0) io.store(2, 0, gsU[0]);
}

// ---------------------------------------------------------------------------
// Scan
// ---------------------------------------------------------------------------

// Exclusive scan of one value per thread across the workgroup (Hillis-Steele in gsU)
uint workgroupExclusiveScan(uint t, uint value, out uint total) {
	gsU[t] = value;
	GroupMemoryBarrierWithGroupSync();
	for(uint offset = 1; offset < kGroup; offset <<= 1) {
		let add = t >= offset ? gsU[t - offset] : 0u;
		GroupMemoryBarrierWithGroupSync();
		gsU[t] += add;
		GroupMemoryBarrierWithGroupSync();
	}
	total = gsU[kGroup - 1];
	let result = gsU[t] - value;
	GroupMemoryBarrierWithGroupSync();
	return result;
}

// One block of 1024: four consecutive elements per thread. Every thread reads its four before any
// writes, so in == out is fine.
void scanBlockImpl<IO : IKernelIO>(IO io, uint in_slot, uint out_slot, bool write_sum, uint t, uint block) {
	let n = io.param(0);
	let base = block * 1024u + t * 4u;
	uint values[4];
	uint local = 0;
	for(uint k = 0; k < 4; ++k) {
		let i = base + k;
		values[k] = i < n ? io.load(in_slot, i) : 0u;
		local += values[k];
	}
	uint total;
	uint prefix = workgroupExclusiveScan(t, local, total);
	for(uint k = 0; k < 4; ++k) {
		let i = base + k;
		if(i < n) io.store(out_slot, i, prefix);
		prefix += values[k];
	}
	if(write_sum && t == 0) io.store(2, block, total);
}

void scanBlockKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) { scanBlockImpl(io, 0, 1, true, thread.x, group.x); }
void scanBlockInPlaceKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) { scanBlockImpl(io, 1, 1, true, thread.x, group.x); }
void scanSumsKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) { scanBlockImpl(io, 2, 2, false, thread.x, 0); }

void scanAddKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) {
	let n = io.param(0);
	let offset = io.load(2, group.x);
	let base = group.x * 1024u + thread.x * 4u;
	for(uint k = 0; k < 4; ++k) {
		let i = base + k;
		if(i < n) io.store(1, i, io.load(1, i) + offset);
	}
}

// ---------------------------------------------------------------------------
// Radix sort: 4 bits per pass, one key per thread, 256 keys per tile
// ---------------------------------------------------------------------------

void sortHistogramKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) {
	let shift = io.param(1);
	let tiles = io.param(2);
	let t = thread.x;
	let tile = group.x;
	gsU[t] = (io.load(0, tile * kGroup + t) >> shift) & 15u;
	GroupMemoryBarrierWithGroupSync();
	if(t < 16) {
		uint count = 0;
		for(uint i = 0; i < kGroup; ++i) count += gsU[i] == t ? 1u : 0u;
		// Digit-major, so the scan of this array is every (digit, tile)'s global offset
		io.store(1, t * tiles + tile, count);
	}
}

void sortScatterKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) {
	let shift = io.param(1);
	let tiles = io.param(2);
	let t = thread.x;
	let tile = group.x;
	let key = io.load(0, tile * kGroup + t);
	let digit = (key >> shift) & 15u;
	let word = digit >> 1;
	let half = (digit & 1u) * 16u;

	// Inclusive scan of one-hot digit vectors: 16 counters, two to a word
	for(uint w = 0; w < 8; ++w) gsCounts[w * kGroup + t] = w == word ? (1u << half) : 0u;
	GroupMemoryBarrierWithGroupSync();
	for(uint offset = 1; offset < kGroup; offset <<= 1) {
		uint add[8];
		for(uint w = 0; w < 8; ++w) add[w] = t >= offset ? gsCounts[w * kGroup + t - offset] : 0u;
		GroupMemoryBarrierWithGroupSync();
		for(uint w = 0; w < 8; ++w) gsCounts[w * kGroup + t] += add[w];
		GroupMemoryBarrierWithGroupSync();
	}
	// Keys before this one in the tile with the same digit: a stable rank
	let rank = ((gsCounts[word * kGroup + t] >> half) & 0xffffu) - 1u;
	io.store(3, io.load(1, digit * tiles + tile) + rank, key);
}

// ---------------------------------------------------------------------------
// SGEMM: 16x16 threads, one output element each
// ---------------------------------------------------------------------------

void sgemmKernel<IO : IKernelIO>(IO io, uint3 thread, uint3 group) {
	// The loop below has barriers in it, so its bound must be provably uniform (WGSL rejects it
	// otherwise when the parameter comes from storage memory, as no-api's root data does)
	uint n;
	__target_switch {
	case wgsl:
		if(thread.x == 0 && thread.y == 0) gsN = io.param(0);
		n = workgroupUniformLoad(gsN);
	default:
		// Slang's SPIR-V for workgroupUniformLoad hangs the GPU (Mesa anv); SPIR-V has no such rule anyway
		n = io.param(0);
	}
	let row = group.y * 16u + thread.y;
	let col = group.x * 16u + thread.x;
	float acc = 0.0;
	for(uint k0 = 0; k0 < n; k0 += 16u) {
		gsA[thread.y][thread.x] = asfloat(io.load(0, row * n + k0 + thread.x));
		gsB[thread.y][thread.x] = asfloat(io.load(1, (k0 + thread.y) * n + col));
		GroupMemoryBarrierWithGroupSync();
		for(uint k = 0; k < 16; ++k) acc += gsA[thread.y][k] * gsB[k][thread.x];
		GroupMemoryBarrierWithGroupSync();
	}
	io.store(2, row * n + col, asuint(acc));
}
