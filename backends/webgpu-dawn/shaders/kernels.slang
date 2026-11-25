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

// The path tracer reads whole nodes and triangles (IPathTraceIO), so its first two slots are also
// declared as buffers of those structs; only the pathTrace entry point uses these.
[[vk::binding(0, 0)]] RWStructuredBuffer<PtNode> ptNodes;
[[vk::binding(1, 0)]] RWStructuredBuffer<PtTri> ptTris;

struct BoundPathTraceIO : IPathTraceIO {
	PtNode node(uint index) { return ptNodes[index]; }
	PtTri tri(uint index) { return ptTris[index]; }
	void store(uint index, uint value) { slot2[index] = value; }
	uint param(uint k) { return params.p[k]; }
}

[shader("compute")] [numthreads(16, 16, 1)]
void pathTrace(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundPathTraceIO io; pathTraceKernel(io, t, g); }

// GPT-2 reads and writes float4s and floats (IGptIO), so each slot is also declared as a buffer of
// float4s; only the gpt* entry points use these. WGSL lets an entry point reach a binding through one
// variable only, so the odd scalar access is a component of one of those.
[[vk::binding(0, 0)]] RWStructuredBuffer<float4> gptV0;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> gptV1;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> gptV2;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> gptV3;

struct BoundGptIO : IGptIO {
	float4 load4(uint slot, uint index) {
		switch(slot) {
		case 0: return gptV0[index];
		case 1: return gptV1[index];
		case 2: return gptV2[index];
		default: return gptV3[index];
		}
	}
	void store4(uint slot, uint index, float4 value) {
		switch(slot) {
		case 0: gptV0[index] = value; break;
		case 1: gptV1[index] = value; break;
		case 2: gptV2[index] = value; break;
		default: gptV3[index] = value; break;
		}
	}
	float load(uint slot, uint index) {
		switch(slot) {
		case 0: return gptV0[index >> 2][index & 3];
		case 1: return gptV1[index >> 2][index & 3];
		case 2: return gptV2[index >> 2][index & 3];
		default: return gptV3[index >> 2][index & 3];
		}
	}
	void store(uint slot, uint index, float value) {
		switch(slot) {
		case 0: gptV0[index >> 2][index & 3] = value; break;
		case 1: gptV1[index >> 2][index & 3] = value; break;
		case 2: gptV2[index >> 2][index & 3] = value; break;
		default: gptV3[index >> 2][index & 3] = value; break;
		}
	}
	uint param(uint k) { return params.p[k]; }
}

[shader("compute")] [numthreads(256, 1, 1)]
void gptEmbed(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundGptIO io; gptEmbedKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptLayerNorm(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundGptIO io; gptLayerNormKernel(io, t, g); }

[shader("compute")] [numthreads(16, 16, 1)]
void gptMatmul(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundGptIO io; gptMatmulKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptMatvec(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundGptIO io; gptMatvecKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptAttention(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundGptIO io; gptAttentionKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptLogits(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundGptIO io; gptLogitsKernel(io, t, g); }
