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
