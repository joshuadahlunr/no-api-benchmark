// no-api's side of the compute kernels: a dispatch's root pointer points at a KernelRoot holding
// a pointer per buffer slot and the four parameters. Registered as the module "kernels_noapi"; each
// kernel's entry point is a two-line source the test generates around it.

import noapi;
__exported import kernels_common;

// Must match KernelRoot in backends/noapi/compute.cpp (48 bytes)
struct KernelRoot : IGpuLoadable {
	GpuPtr<uint> s0;
	GpuPtr<uint> s1;
	GpuPtr<uint> s2;
	GpuPtr<uint> s3;
	uint4 params;

	static const uint gpuStride = 48;
	static KernelRoot gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		KernelRoot r;
		r.s0 = from.next<GpuPtr<uint> >();
		r.s1 = from.next<GpuPtr<uint> >();
		r.s2 = from.next<GpuPtr<uint> >();
		r.s3 = from.next<GpuPtr<uint> >();
		r.params = from.next<uint4>();
		return r;
	}
}

struct RootIO : IKernelIO {
	KernelRoot root;

	__init() { root = *gpuComputeData<KernelRoot>(); }

	uint load(uint slot, uint index) {
		switch(slot) {
		case 0: return root.s0[int(index)];
		case 1: return root.s1[int(index)];
		case 2: return root.s2[int(index)];
		default: return root.s3[int(index)];
		}
	}
	void store(uint slot, uint index, uint value) {
		switch(slot) {
		case 0: root.s0[int(index)] = value; break;
		case 1: root.s1[int(index)] = value; break;
		case 2: root.s2[int(index)] = value; break;
		default: root.s3[int(index)] = value; break;
		}
	}
	uint param(uint k) { return root.params[k]; }
}

// The path tracer reads whole nodes and triangles (IPathTraceIO): its first two slots are pointers
// to those, read through GpuPtr like any struct a no-api shader points at.
struct PtNodeRef : IGpuLoadable {
	PtNode v;

	static const uint gpuStride = 32;
	static PtNodeRef gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		PtNodeRef r;
		r.v.lo = from.next<float4>();
		r.v.hi = from.next<float4>();
		return r;
	}
}

struct PtTriRef : IGpuLoadable {
	PtTri v;

	static const uint gpuStride = 48;
	static PtTriRef gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		PtTriRef r;
		r.v.v0 = from.next<float4>();
		r.v.e1 = from.next<float4>();
		r.v.e2 = from.next<float4>();
		return r;
	}
}

struct RootPathTraceIO : IPathTraceIO {
	GpuPtr<PtNodeRef> nodes;
	GpuPtr<PtTriRef> tris;
	KernelRoot root;

	__init() {
		root = *gpuComputeData<KernelRoot>();
		nodes = root.s0.cast<PtNodeRef>();
		tris = root.s1.cast<PtTriRef>();
	}

	PtNode node(uint index) { return nodes[int(index)].v; }
	PtTri tri(uint index) { return tris[int(index)].v; }
	void store(uint index, uint value) { root.s2[int(index)] = value; }
	uint param(uint k) { return root.params[k]; }
}

// GPT-2 reads and writes float4s and floats (IGptIO): the slot pointers, cast to those
struct RootGptIO : IGptIO {
	KernelRoot root;

	__init() { root = *gpuComputeData<KernelRoot>(); }

	GpuPtr<uint> ptr(uint slot) {
		switch(slot) {
		case 0: return root.s0;
		case 1: return root.s1;
		case 2: return root.s2;
		default: return root.s3;
		}
	}
	float4 load4(uint slot, uint index) { return ptr(slot).cast<float4>()[int(index)]; }
	void store4(uint slot, uint index, float4 value) { ptr(slot).cast<float4>()[int(index)] = value; }
	float load(uint slot, uint index) { return ptr(slot).cast<float>()[int(index)]; }
	void store(uint slot, uint index, float value) { ptr(slot).cast<float>()[int(index)] = value; }
	uint param(uint k) { return root.params[k]; }
}
