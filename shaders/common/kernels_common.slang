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

// ---------------------------------------------------------------------------
// Cornell box path tracer (harness/include/nab/tests/cornell.h)
//   pathTrace   slot 0 BVH nodes, 1 triangles, 2 output    p0 size, p1 spp, p2 bounces
// A copy of this runs on the CPU as the verifier's reference (harness/tests/cornell.cpp): keep the
// two in step, operation for operation.
//
// Unlike the kernels above, which move single words, a path tracer reads whole BVH nodes and
// triangles, so it gets an interface of its own that hands those back as structs. Each backend
// fetches them the way its API normally reads a struct (a typed storage buffer, a typed device
// pointer, a GpuPtr), which is what lets the compiler turn a node into one wide load.
// ---------------------------------------------------------------------------

// BVH node (cornell.h): lo.xyz bmin, lo.w the first child or triangle; hi.xyz bmax, hi.w the count
struct PtNode {
	float4 lo;
	float4 hi;
}

// Triangle: v0.xyz with the material in v0.w; e1 and e2 the edges from v0
struct PtTri {
	float4 v0;
	float4 e1;
	float4 e2;
}

interface IPathTraceIO {
	PtNode node(uint index);
	PtTri tri(uint index);
	void store(uint index, uint value);
	uint param(uint k);
}

static const uint kPtStack = 32;
static const uint kPtNone = 0xffffffffu;
static const uint kPtLight = 3;
static const float kPtMiss = 1e30;
static const float kPtPi = 3.14159265358979;
static const float kPtLightX0 = 0.4, kPtLightX1 = 0.6, kPtLightZ0 = 0.4, kPtLightZ1 = 0.6, kPtLightY = 0.998;
static const float kPtLightArea = (0.6 - 0.4) * (0.6 - 0.4);
static const float3 kPtLightEmission = float3(17.0, 12.0, 4.0);
static const float kPtCamZ = 2.0, kPtTanHalf = 0.5;

float3 ptAlbedo(uint m) {
	switch(m) {
	case 1: return float3(0.63, 0.065, 0.05);
	case 2: return float3(0.14, 0.45, 0.091);
	case 4: return float3(0.25, 0.35, 0.7);
	default: return float3(0.725, 0.71, 0.68);
	}
}

float ptRand(inout uint s) {
	s = nabHash(s);
	return float(s >> 8) * (1.0 / 16777216.0);
}

float ptSafe1(float v) { return abs(v) < 1e-7 ? (v < 0.0 ? -1e-7 : 1e-7) : v; }
float3 ptSafe(float3 d) { return float3(ptSafe1(d.x), ptSafe1(d.y), ptSafe1(d.z)); }

float ptNodeBox<IO : IPathTraceIO>(IO io, uint index, float3 o, float3 inv, float tmax) {
	let node = io.node(index);
	let t0 = (node.lo.xyz - o) * inv;
	let t1 = (node.hi.xyz - o) * inv;
	let lo = min(t0, t1);
	let hi = max(t0, t1);
	let tn = max(max(lo.x, lo.y), max(lo.z, 0.0));
	let tf = min(min(hi.x, hi.y), min(hi.z, tmax));
	return tn <= tf ? tn : kPtMiss;
}

float ptTriangle(float3 o, float3 d, float3 v0, float3 e1, float3 e2) {
	let p = cross(d, e2);
	let det = dot(e1, p);
	if(abs(det) < 1e-12) return kPtMiss;
	let inv = 1.0 / det;
	let s = o - v0;
	let u = dot(s, p) * inv;
	if(u < 0.0 || u > 1.0) return kPtMiss;
	let q = cross(s, e1);
	let v = dot(d, q) * inv;
	if(v < 0.0 || u + v > 1.0) return kPtMiss;
	let t = dot(e2, q) * inv;
	return t > 1e-5 ? t : kPtMiss;
}

// Closest hit (or any, for shadow rays) before tmax: the triangle, or kPtNone; its distance in tHit
uint ptTrace<IO : IPathTraceIO>(IO io, float3 o, float3 d, float tmax, bool any, out float tHit) {
	let inv = 1.0 / d;
	uint stack[kPtStack];
	uint sp = 0, node = 0, hit = kPtNone;
	float best = tmax;
	while(true) {
		let n = io.node(node);
		let a = asuint(n.lo.w);
		let count = asuint(n.hi.w);
		if(count > 0) {
			for(uint i = 0; i < count; ++i) {
				let tri = io.tri(a + i);
				let t = ptTriangle(o, d, tri.v0.xyz, tri.e1.xyz, tri.e2.xyz);
				if(t < best) {
					best = t;
					hit = a + i;
					if(any) { tHit = best; return hit; }
				}
			}
		} else {
			float tl = ptNodeBox(io, a, o, inv, best);
			float tr = ptNodeBox(io, a + 1, o, inv, best);
			uint nearer = a, farther = a + 1;
			if(tr < tl) {
				let tt = tl; tl = tr; tr = tt;
				nearer = a + 1; farther = a;
			}
			if(tl < kPtMiss) {
				if(tr < kPtMiss && sp < kPtStack) { stack[sp] = farther; sp += 1; }
				node = nearer;
				continue;
			}
		}
		if(sp == 0) break;
		sp -= 1;
		node = stack[sp];
	}
	tHit = best;
	return hit;
}

float3 ptSample<IO : IPathTraceIO>(IO io, uint x, uint y, uint size, uint bounces, inout uint rng) {
	let px = (float(x) + ptRand(rng)) / float(size);
	let py = (float(y) + ptRand(rng)) / float(size);
	float3 o = float3(0.5, 0.5, kPtCamZ);
	float3 d = normalize(float3((px * 2.0 - 1.0) * kPtTanHalf, (1.0 - py * 2.0) * kPtTanHalf, -1.0));
	float3 thr = float3(1.0), rad = float3(0.0);
	for(uint b = 0; b <= bounces; ++b) {
		d = ptSafe(d);
		float t = 0.0;
		let tri = ptTrace(io, o, d, kPtMiss, false, t);
		if(tri == kPtNone) break;
		let hitTri = io.tri(tri);
		let e1 = hitTri.e1.xyz;
		let e2 = hitTri.e2.xyz;
		let mat = asuint(hitTri.v0.w);
		if(mat == kPtLight) {
			if(b == 0) rad += thr * kPtLightEmission;
			break;
		}
		float3 n = normalize(cross(e1, e2));
		if(dot(n, d) > 0.0) n = -n;
		let p = o + d * t + n * 1e-4;
		let alb = ptAlbedo(mat);

		let lu = ptRand(rng);
		let lv = ptRand(rng);
		let lp = float3(kPtLightX0 + (kPtLightX1 - kPtLightX0) * lu, kPtLightY, kPtLightZ0 + (kPtLightZ1 - kPtLightZ0) * lv);
		let l = lp - p;
		let dist2 = dot(l, l);
		let dist = sqrt(dist2);
		let wi = l / dist;
		let cs = dot(n, wi);
		let cl = wi.y;
		if(cs > 0.0 && cl > 0.0) {
			float ts = 0.0;
			if(ptTrace(io, p, ptSafe(wi), dist * 0.999, true, ts) == kPtNone)
				rad += thr * alb * kPtLightEmission * (cs * cl * kPtLightArea / (dist2 * kPtPi));
		}
		if(b == bounces) break;
		thr *= alb;

		let r1 = ptRand(rng);
		let r2 = ptRand(rng);
		let phi = 2.0 * kPtPi * r1;
		let r = sqrt(r2);
		let sgn = n.z >= 0.0 ? 1.0 : -1.0;
		let ka = -1.0 / (sgn + n.z);
		let kb = n.x * n.y * ka;
		let tx = float3(1.0 + sgn * n.x * n.x * ka, sgn * kb, -sgn * n.x);
		let ty = float3(kb, sgn + n.y * n.y * ka, -n.y);
		d = normalize(tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - r2)));
		o = p;
	}
	return rad;
}

void pathTraceKernel<IO : IPathTraceIO>(IO io, uint3 thread, uint3 group) {
	let size = io.param(0);
	let spp = io.param(1);
	let bounces = io.param(2);
	let x = group.x * 16u + thread.x;
	let y = group.y * 16u + thread.y;
	if(x >= size || y >= size) return;
	uint rng = nabHash(y * size + x);
	float3 sum = float3(0.0);
	for(uint s = 0; s < spp; ++s) sum += ptSample(io, x, y, size, bounces, rng);
	let m = sum / float(spp);
	io.store(y * size + x, nabPackColor(float4(sqrt(saturate(m)), 1.0)));
}

// ---------------------------------------------------------------------------
// GPT-2 124M inference (harness/include/nab/tests/gpt2.h), fp32
//   gptEmbed      slot 0 token ids, 1 wte, 2 wpe, 3 x            p0 first row; a group per row
//   gptLayerNorm  slot 0 in, 1 gain, 2 bias, 3 out               p0 first row; a group per row
//   gptMatmul     slot 0 in [M x K], 1 W [K x N], 2 bias, 3 out  p0 K, p1 N, p2 flags; 16x16 groups of 16 rows x 64 columns
//   gptMatvec     as gptMatmul, for the one row p3               p0 K, p1 N, p2 flags, p3 row; a group per 64 columns
//   gptAttention  slot 0 QKV rows, 1 out                         p0 first query row; groups (queries, heads)
//   gptLogits     slot 0 h, 1 wte, 2 logits                      p0 row of h, p1 row of logits; a group per 8 tokens
// Flags: 1 applies GELU, 2 adds the result to what out holds (the residual).
//
// Activations are row major with a row per position; QKV rows are [q | k | v], 768 each, the
// heads 64 apart within each, and the K and V of every position so far are the KV cache.
//
// Every tensor is read and written as float4s where its layout allows, which is how these kernels
// are normally written, so the interface is float4 first. Each slot is only ever read one way within
// a kernel, which lets a backend give each view of a buffer its own type.
// ---------------------------------------------------------------------------

interface IGptIO {
	float4 load4(uint slot, uint index);  // index in float4s
	void store4(uint slot, uint index, float4 value);
	float load(uint slot, uint index);
	void store(uint slot, uint index, float value);
	uint param(uint k);
}

static const uint kGptC = 768;
static const uint kGptC4 = kGptC / 4;
static const uint kGptQkv4 = 3 * kGptC4;
static const uint kGptVocab = 50257;
static const uint kGptGelu = 1;
static const uint kGptAccumulate = 2;

groupshared float gsGptF[256];
groupshared float4 gsGptF4[256];
groupshared float gsGptA[16][16];
groupshared float4 gsGptB[16][16];
groupshared float4 gsGptQ[16];
groupshared float gsGptP[256];
groupshared uint gsGptK;

float gptSum(uint t, float v) {
	gsGptF[t] = v;
	GroupMemoryBarrierWithGroupSync();
	for(uint stride = 128; stride > 0; stride >>= 1) {
		if(t < stride) gsGptF[t] += gsGptF[t + stride];
		GroupMemoryBarrierWithGroupSync();
	}
	let r = gsGptF[0];
	GroupMemoryBarrierWithGroupSync();
	return r;
}

float gptMax(uint t, float v) {
	gsGptF[t] = v;
	GroupMemoryBarrierWithGroupSync();
	for(uint stride = 128; stride > 0; stride >>= 1) {
		if(t < stride) gsGptF[t] = max(gsGptF[t], gsGptF[t + stride]);
		GroupMemoryBarrierWithGroupSync();
	}
	let r = gsGptF[0];
	GroupMemoryBarrierWithGroupSync();
	return r;
}

// GPT-2's tanh approximation ("gelu_new"), with tanh written out so that large inputs can't overflow
float4 gptGelu(float4 x) {
	let u = clamp(0.7978845608028654 * (x + 0.044715 * x * x * x), -15.0, 15.0);
	let th = 1.0 - 2.0 / (exp(2.0 * u) + 1.0);
	return 0.5 * x * (1.0 + th);
}

float4 gptFinish<IO : IGptIO>(IO io, float4 acc, uint col4, uint out, uint flags) {
	acc += io.load4(2, col4);
	if((flags & kGptGelu) != 0) acc = gptGelu(acc);
	if((flags & kGptAccumulate) != 0) acc += io.load4(3, out);
	return acc;
}

void gptEmbedKernel<IO : IGptIO>(IO io, uint3 thread, uint3 group) {
	let row = io.param(0) + group.x;
	let t = thread.x;
	if(t >= kGptC4) return;
	let token = asuint(io.load(0, row));
	io.store4(3, row * kGptC4 + t, io.load4(1, token * kGptC4 + t) + io.load4(2, row * kGptC4 + t));
}

void gptLayerNormKernel<IO : IGptIO>(IO io, uint3 thread, uint3 group) {
	let row = io.param(0) + group.x;
	let t = thread.x;
	let active = t < kGptC4;
	let v = active ? io.load4(0, row * kGptC4 + t) : float4(0.0);
	let mean = gptSum(t, v.x + v.y + v.z + v.w) / float(kGptC);
	let d = active ? v - mean : float4(0.0);
	let variance = gptSum(t, dot(d, d)) / float(kGptC);
	if(active) io.store4(3, row * kGptC4 + t, d * rsqrt(variance + 1e-5) * io.load4(1, t) + io.load4(2, t));
}

// A 16 x 64 tile of out per group, each thread 4 neighbouring columns of one row
void gptMatmulKernel<IO : IGptIO>(IO io, uint3 thread, uint3 group) {
	// As in sgemm, the loop holding barriers needs a bound WGSL can prove uniform
	uint k;
	__target_switch {
	case wgsl:
		if(thread.x == 0 && thread.y == 0) gsGptK = io.param(0);
		k = workgroupUniformLoad(gsGptK);
	default:
		k = io.param(0);
	}
	let n4 = io.param(1) / 4u;
	let flags = io.param(2);
	let k4 = k / 4u;
	let id = thread.y * 16u + thread.x;
	let row = group.y * 16u + thread.y;
	let col4 = group.x * 16u + thread.x;
	float4 acc = float4(0.0);
	for(uint k0 = 0; k0 < k; k0 += 16u) {
		if(id < 64u) {
			let r = id / 4u;
			let q = id % 4u;
			let a = io.load4(0, (group.y * 16u + r) * k4 + k0 / 4u + q);
			gsGptA[r][q * 4u] = a.x;
			gsGptA[r][q * 4u + 1u] = a.y;
			gsGptA[r][q * 4u + 2u] = a.z;
			gsGptA[r][q * 4u + 3u] = a.w;
		}
		gsGptB[thread.y][thread.x] = io.load4(1, (k0 + thread.y) * n4 + col4);
		GroupMemoryBarrierWithGroupSync();
		for(uint j = 0; j < 16u; ++j) acc += gsGptA[thread.y][j] * gsGptB[j][thread.x];
		GroupMemoryBarrierWithGroupSync();
	}
	let out = row * n4 + col4;
	io.store4(3, out, gptFinish(io, acc, col4, out, flags));
}

// 64 columns per group: 16 threads across them, 4 each, and 16 slices of K, summed at the end
void gptMatvecKernel<IO : IGptIO>(IO io, uint3 thread, uint3 group) {
	let k = io.param(0);
	let n4 = io.param(1) / 4u;
	let flags = io.param(2);
	let row = io.param(3);
	let t = thread.x;
	let q = t & 15u;
	let slice = t >> 4u;
	let col4 = group.x * 16u + q;
	float4 acc = float4(0.0);
	for(uint i = slice; i < k; i += 16u) acc += io.load(0, row * k + i) * io.load4(1, i * n4 + col4);
	gsGptF4[t] = acc;
	GroupMemoryBarrierWithGroupSync();
	if(slice != 0) return;
	float4 sum = float4(0.0);
	for(uint s = 0; s < 16u; ++s) sum += gsGptF4[s * 16u + q];
	let out = row * n4 + col4;
	io.store4(3, out, gptFinish(io, sum, col4, out, flags));
}

// One query position and head per group: a thread per key for the scores and their softmax, then
// 16 threads across the head's 64 dimensions times 16 slices of the keys for the weighted sum
void gptAttentionKernel<IO : IGptIO>(IO io, uint3 thread, uint3 group) {
	let query = io.param(0) + group.x;
	let head4 = group.y * 16u;
	let t = thread.x;
	if(t < 16u) gsGptQ[t] = io.load4(0, query * kGptQkv4 + head4 + t);
	GroupMemoryBarrierWithGroupSync();
	float score = -1e30;
	if(t <= query) {
		float s = 0.0;
		for(uint d = 0; d < 16u; ++d) s += dot(gsGptQ[d], io.load4(0, t * kGptQkv4 + kGptC4 + head4 + d));
		score = s * 0.125;  // 1 / sqrt(64)
	}
	let top = gptMax(t, score);
	let e = t <= query ? exp(score - top) : 0.0;
	let total = gptSum(t, e);
	gsGptP[t] = e / total;
	GroupMemoryBarrierWithGroupSync();
	let d = t & 15u;
	let slice = t >> 4u;
	float4 acc = float4(0.0);
	for(uint key = slice; key <= query; key += 16u) acc += gsGptP[key] * io.load4(0, key * kGptQkv4 + 2u * kGptC4 + head4 + d);
	gsGptF4[t] = acc;
	GroupMemoryBarrierWithGroupSync();
	if(slice != 0) return;
	float4 sum = float4(0.0);
	for(uint s = 0; s < 16u; ++s) sum += gsGptF4[s * 16u + d];
	io.store4(1, query * kGptC4 + head4 + d, sum);
}

// The tied LM head: logits = h . wte[token], 32 threads per token
void gptLogitsKernel<IO : IGptIO>(IO io, uint3 thread, uint3 group) {
	let row = io.param(0);
	let outRow = io.param(1);
	let t = thread.x;
	let lane = t & 31u;
	let token = group.x * 8u + (t >> 5u);
	float acc = 0.0;
	if(token < kGptVocab)
		for(uint j = lane; j < kGptC4; j += 32u) acc += dot(io.load4(0, row * kGptC4 + j), io.load4(1, token * kGptC4 + j));
	gsGptF[t] = acc;
	GroupMemoryBarrierWithGroupSync();
	for(uint stride = 16; stride > 0; stride >>= 1) {
		if(lane < stride) gsGptF[t] += gsGptF[t + stride];
		GroupMemoryBarrierWithGroupSync();
	}
	if(lane == 0 && token < kGptVocab) io.store(2, outRow * kGptVocab + token, gsGptF[t]);
}
