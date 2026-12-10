// Raw Vulkan side of the compute kernels (shaders/common/kernels_common.slang):
//   nab-vulkan (1.3): each kernel binds only the storage slots it touches in set 0 --
//     StructuredBuffer (NonWritable) for read-only inputs and RWStructuredBuffer for outputs -- and
//     receives its four parameters as push constants.
//   nab-vulkan-1.4 (NAB_VK14, *Bda entry points): no descriptor sets; all buffer device addresses
//     and the four parameters travel together in a 48-byte push constant block.

import kernels_common;

// ---------------------------------------------------------------------------
// Vulkan 1.3 descriptor-set entry points
// ---------------------------------------------------------------------------

[[vk::binding(0, 0)]] StructuredBuffer<uint> ro0;
[[vk::binding(1, 0)]] StructuredBuffer<uint> ro1;
[[vk::binding(2, 0)]] StructuredBuffer<uint> ro2;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> rw0;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> rw1;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> rw2;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> rw3;

struct KernelParams {
	uint4 p;
}
[[vk::push_constant]] ConstantBuffer<KernelParams> params;

struct IO_RW0 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return rw0[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw0[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct IO_R0_W1 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return ro0[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw1[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct IO_R1_W2 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return ro1[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct IO_R0_W12 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return ro0[index]; }
	[ForceInline] void store(uint slot, uint index, uint value) { if(slot == 1) rw1[index] = value; else rw2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct IO_W12 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return rw1[index]; }
	[ForceInline] void store(uint slot, uint index, uint value) { if(slot == 1) rw1[index] = value; else rw2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct IO_W2 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return rw2[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct IO_W1_R2 : IKernelIO {
	[ForceInline] uint load(uint slot, uint index) { return slot == 1 ? rw1[index] : ro2[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw1[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct IO_R01_W3 : IKernelIO {
	[ForceInline] uint load(uint slot, uint index) { return slot == 0 ? ro0[index] : ro1[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw3[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct IO_R01_W2 : IKernelIO {
	[ForceInline] uint load(uint slot, uint index) { return slot == 0 ? ro0[index] : ro1[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

[shader("compute")] [numthreads(256, 1, 1)]
void chainDependent(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_RW0 io; chainDependentKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void chainIndependent(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_RW0 io; chainIndependentKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void reducePartial(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_R0_W1 io; reducePartialKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void reduceFinal(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_R1_W2 io; reduceFinalKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanBlock(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_R0_W12 io; scanBlockKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanBlockInPlace(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_W12 io; scanBlockInPlaceKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanSums(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_W2 io; scanSumsKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanAdd(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_W1_R2 io; scanAddKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void sortHistogram(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_R0_W1 io; sortHistogramKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void sortScatter(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_R01_W3 io; sortScatterKernel(io, t, g); }

[shader("compute")] [numthreads(16, 16, 1)]
void sgemm(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { IO_R01_W2 io; sgemmKernel(io, t, g); }

// Cornell path tracer: read-only BVH nodes (0) and triangles (1), read-write output pixels (2)
[[vk::binding(0, 0)]] StructuredBuffer<PtNode> ptNodes;
[[vk::binding(1, 0)]] StructuredBuffer<PtTri> ptTris;

struct BoundPathTraceIO : IPathTraceIO {
	[ForceInline] PtNode node(uint index) { return ptNodes[index]; }
	[ForceInline] PtTri tri(uint index) { return ptTris[index]; }
	[ForceInline] void store(uint index, uint value) { rw2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

[shader("compute")] [numthreads(16, 16, 1)]
void pathTrace(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BoundPathTraceIO io; pathTraceKernel(io, t, g); }

// GPT-2: read-only inputs/weights and read-write outputs, typed per slot (float4 or float)
[[vk::binding(0, 0)]] StructuredBuffer<float4> gptRoV0;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gptRoV1;
[[vk::binding(2, 0)]] StructuredBuffer<float4> gptRoV2;
[[vk::binding(0, 0)]] StructuredBuffer<float> gptRoS0;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> gptRwV1;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gptRwS2;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> gptRwV3;

struct GptIO_S0_V12_W3 : IGptIO {
	[ForceInline] float4 load4(uint slot, uint index) {
		if(slot == 1) return gptRoV1[index];
		if(slot == 2) return gptRoV2[index];
		return gptRwV3[index];
	}
	[ForceInline] void store4(uint, uint index, float4 value) { gptRwV3[index] = value; }
	[ForceInline] float load(uint, uint index) { return gptRoS0[index]; }
	[ForceInline] void store(uint, uint, float) {}
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct GptIO_V012_W3 : IGptIO {
	[ForceInline] float4 load4(uint slot, uint index) {
		if(slot == 0) return gptRoV0[index];
		if(slot == 1) return gptRoV1[index];
		if(slot == 2) return gptRoV2[index];
		return gptRwV3[index];
	}
	[ForceInline] void store4(uint, uint index, float4 value) { gptRwV3[index] = value; }
	[ForceInline] float load(uint, uint) { return 0.0; }
	[ForceInline] void store(uint, uint, float) {}
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct GptIO_V0_W1 : IGptIO {
	[ForceInline] float4 load4(uint, uint index) { return gptRoV0[index]; }
	[ForceInline] void store4(uint, uint index, float4 value) { gptRwV1[index] = value; }
	[ForceInline] float load(uint, uint) { return 0.0; }
	[ForceInline] void store(uint, uint, float) {}
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

struct GptIO_V01_WS2 : IGptIO {
	[ForceInline] float4 load4(uint slot, uint index) { return slot == 0 ? gptRoV0[index] : gptRoV1[index]; }
	[ForceInline] void store4(uint, uint, float4) {}
	[ForceInline] float load(uint, uint) { return 0.0; }
	[ForceInline] void store(uint, uint index, float value) { gptRwS2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

[shader("compute")] [numthreads(256, 1, 1)]
void gptEmbed(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { GptIO_S0_V12_W3 io; gptEmbedKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptLayerNorm(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { GptIO_V012_W3 io; gptLayerNormKernel(io, t, g); }

[shader("compute")] [numthreads(16, 16, 1)]
void gptMatmul(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { GptIO_V012_W3 io; gptMatmulKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptMatvec(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { GptIO_S0_V12_W3 io; gptMatvecKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptAttention(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { GptIO_V0_W1 io; gptAttentionKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptLogits(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { GptIO_V01_WS2 io; gptLogitsKernel(io, t, g); }

// ---------------------------------------------------------------------------
// Vulkan 1.4 (NAB_VK14) BDA push-constant entry points (48 bytes: 4 pointers + uint4)
// ---------------------------------------------------------------------------

struct BdaUintPush {
	uint* s0;
	uint* s1;
	uint* s2;
	uint* s3;
	uint4 p;
}
[[vk::push_constant]] ConstantBuffer<BdaUintPush> bdaU;

struct BdaIO : IKernelIO {
	[ForceInline] uint load(uint slot, uint index) {
		switch(slot) {
		case 0: return bdaU.s0[index];
		case 1: return bdaU.s1[index];
		case 2: return bdaU.s2[index];
		default: return bdaU.s3[index];
		}
	}
	[ForceInline] void store(uint slot, uint index, uint value) {
		switch(slot) {
		case 0: bdaU.s0[index] = value; break;
		case 1: bdaU.s1[index] = value; break;
		case 2: bdaU.s2[index] = value; break;
		default: bdaU.s3[index] = value; break;
		}
	}
	[ForceInline] uint param(uint k) { return bdaU.p[k]; }
}

[shader("compute")] [numthreads(256, 1, 1)]
void chainDependentBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; chainDependentKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void chainIndependentBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; chainIndependentKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void reducePartialBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; reducePartialKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void reduceFinalBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; reduceFinalKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanBlockBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; scanBlockKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanBlockInPlaceBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; scanBlockInPlaceKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanSumsBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; scanSumsKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void scanAddBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; scanAddKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void sortHistogramBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; sortHistogramKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void sortScatterBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; sortScatterKernel(io, t, g); }

[shader("compute")] [numthreads(16, 16, 1)]
void sgemmBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaIO io; sgemmKernel(io, t, g); }

struct BdaPathTracePush {
	PtNode* nodes;
	PtTri* tris;
	uint* output;
	uint* unused;
	uint4 p;
}
[[vk::push_constant]] ConstantBuffer<BdaPathTracePush> bdaPt;

struct BdaPathTraceIO : IPathTraceIO {
	[ForceInline] PtNode node(uint index) { return bdaPt.nodes[index]; }
	[ForceInline] PtTri tri(uint index) { return bdaPt.tris[index]; }
	[ForceInline] void store(uint index, uint value) { bdaPt.output[index] = value; }
	[ForceInline] uint param(uint k) { return bdaPt.p[k]; }
}

[shader("compute")] [numthreads(16, 16, 1)]
void pathTraceBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaPathTraceIO io; pathTraceKernel(io, t, g); }

struct BdaGptS0V123Push {
	float* s0;
	float4* v1;
	float4* v2;
	float4* v3;
	uint4 p;
}
[[vk::push_constant]] ConstantBuffer<BdaGptS0V123Push> bdaGptS0;

struct BdaGptIO_S0 : IGptIO {
	[ForceInline] float4 load4(uint slot, uint index) {
		if(slot == 1) return bdaGptS0.v1[index];
		if(slot == 2) return bdaGptS0.v2[index];
		return bdaGptS0.v3[index];
	}
	[ForceInline] void store4(uint, uint index, float4 value) { bdaGptS0.v3[index] = value; }
	[ForceInline] float load(uint, uint index) { return bdaGptS0.s0[index]; }
	[ForceInline] void store(uint, uint, float) {}
	[ForceInline] uint param(uint k) { return bdaGptS0.p[k]; }
}

struct BdaGptV0123Push {
	float4* v0;
	float4* v1;
	float4* v2;
	float4* v3;
	uint4 p;
}
[[vk::push_constant]] ConstantBuffer<BdaGptV0123Push> bdaGptV;

struct BdaGptIO_V : IGptIO {
	[ForceInline] float4 load4(uint slot, uint index) {
		switch(slot) {
		case 0: return bdaGptV.v0[index];
		case 1: return bdaGptV.v1[index];
		case 2: return bdaGptV.v2[index];
		default: return bdaGptV.v3[index];
		}
	}
	[ForceInline] void store4(uint slot, uint index, float4 value) {
		if(slot == 1) bdaGptV.v1[index] = value;
		else bdaGptV.v3[index] = value;
	}
	[ForceInline] float load(uint, uint) { return 0.0; }
	[ForceInline] void store(uint, uint, float) {}
	[ForceInline] uint param(uint k) { return bdaGptV.p[k]; }
}

struct BdaGptLogitsPush {
	float4* v0;
	float4* v1;
	float* s2;
	float* unused;
	uint4 p;
}
[[vk::push_constant]] ConstantBuffer<BdaGptLogitsPush> bdaGptL;

struct BdaGptIO_Logits : IGptIO {
	[ForceInline] float4 load4(uint slot, uint index) { return slot == 0 ? bdaGptL.v0[index] : bdaGptL.v1[index]; }
	[ForceInline] void store4(uint, uint, float4) {}
	[ForceInline] float load(uint, uint) { return 0.0; }
	[ForceInline] void store(uint, uint index, float value) { bdaGptL.s2[index] = value; }
	[ForceInline] uint param(uint k) { return bdaGptL.p[k]; }
}

[shader("compute")] [numthreads(256, 1, 1)]
void gptEmbedBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaGptIO_S0 io; gptEmbedKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptLayerNormBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaGptIO_V io; gptLayerNormKernel(io, t, g); }

[shader("compute")] [numthreads(16, 16, 1)]
void gptMatmulBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaGptIO_V io; gptMatmulKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptMatvecBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaGptIO_S0 io; gptMatvecKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptAttentionBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaGptIO_V io; gptAttentionKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptLogitsBda(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { BdaGptIO_Logits io; gptLogitsKernel(io, t, g); }
