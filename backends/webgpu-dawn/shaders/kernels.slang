// Raw WebGPU side of the compute kernels (shaders/common/kernels_common.slang): four storage
// buffers in group 0, a bind group per binding configuration, and the four parameters in a uniform
// buffer at a dynamic offset per dispatch (group 1): core WebGPU has no push constants.

import kernels_common;

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> slot0;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> slot1;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> slot2;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> slot3;

struct KernelParams {
	uint4 p;
}
[[vk::binding(0, 1)]] ConstantBuffer<KernelParams> params;

struct BoundIO : IKernelIO {
	uint load(uint slot, uint index) {
		switch(slot) {
		case 0: return slot0[index];
		case 1: return slot1[index];
		case 2: return slot2[index];
		default: return slot3[index];
		}
	}
	void store(uint slot, uint index, uint value) {
		switch(slot) {
		case 0: slot0[index] = value; break;
		case 1: slot1[index] = value; break;
		case 2: slot2[index] = value; break;
		default: slot3[index] = value; break;
		}
	}
	uint param(uint k) { return params.p[k]; }
}

[shader("compute")] [numthreads(256, 1, 1)]
void chainDependent(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; chainDependentKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void chainIndependent(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; chainIndependentKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void reducePartial(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; reducePartialKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void reduceFinal(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; reduceFinalKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanBlock(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; scanBlockKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanBlockInPlace(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; scanBlockInPlaceKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanSums(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; scanSumsKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanAdd(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; scanAddKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void sortHistogram(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; sortHistogramKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void sortScatter(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; sortScatterKernel(io, t, g); }

[shader("compute")] [numthreads(16, 16, 1)]
void sgemm(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundIO io; sgemmKernel(io, t, g); }
