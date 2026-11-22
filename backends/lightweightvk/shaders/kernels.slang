// LightweightVK side of the compute kernels (shaders/common/kernels_common.slang): the four slots as
// buffer device addresses and the four parameters, all in one push constant block per dispatch.

import kernels_common;

struct KernelPush {
	uint* slot0;
	uint* slot1;
	uint* slot2;
	uint* slot3;
	uint4 p;
}
[[vk::push_constant]] ConstantBuffer<KernelPush> pc;

struct PointerIO : IKernelIO {
	uint load(uint slot, uint index) {
		switch(slot) {
		case 0: return pc.slot0[index];
		case 1: return pc.slot1[index];
		case 2: return pc.slot2[index];
		default: return pc.slot3[index];
		}
	}
	void store(uint slot, uint index, uint value) {
		switch(slot) {
		case 0: pc.slot0[index] = value; break;
		case 1: pc.slot1[index] = value; break;
		case 2: pc.slot2[index] = value; break;
		default: pc.slot3[index] = value; break;
		}
	}
	uint param(uint k) { return pc.p[k]; }
}

[shader("compute")] [numthreads(256, 1, 1)]
void chainDependent(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; chainDependentKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void chainIndependent(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; chainIndependentKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void reducePartial(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; reducePartialKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void reduceFinal(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; reduceFinalKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanBlock(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; scanBlockKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanBlockInPlace(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; scanBlockInPlaceKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanSums(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; scanSumsKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanAdd(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; scanAddKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void sortHistogram(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; sortHistogramKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void sortScatter(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; sortScatterKernel(io, t, g); }

[shader("compute")] [numthreads(16, 16, 1)]
void sgemm(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerIO io; sgemmKernel(io, t, g); }
