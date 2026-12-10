// Raw WebGPU side of the compute kernels (shaders/common/kernels_common.slang): each kernel binds
// only the storage slots it actually touches in group 0 -- StructuredBuffer (read-only) for inputs
// and RWStructuredBuffer (read-write) for outputs/in-place buffers, with no dummy bindings -- and
// its four parameters in a uniform buffer at a dynamic offset in group 1 (core WebGPU has no push
// constants).

import kernels_common;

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
[[vk::binding(0, 1)]] ConstantBuffer<KernelParams> params;

// Slot 0 RW (chainDependent, chainIndependent)
struct IO_RW0 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return rw0[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw0[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

// Slot 0 RO, 1 RW (reducePartial, sortHistogram)
struct IO_R0_W1 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return ro0[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw1[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

// Slot 1 RO, 2 RW (reduceFinal)
struct IO_R1_W2 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return ro1[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

// Slot 0 RO, 1 RW, 2 RW (scanBlock)
struct IO_R0_W12 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return ro0[index]; }
	[ForceInline] void store(uint slot, uint index, uint value) { if(slot == 1) rw1[index] = value; else rw2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

// Slot 1 RW, 2 RW (scanBlockInPlace)
struct IO_W12 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return rw1[index]; }
	[ForceInline] void store(uint slot, uint index, uint value) { if(slot == 1) rw1[index] = value; else rw2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

// Slot 2 RW (scanSums)
struct IO_W2 : IKernelIO {
	[ForceInline] uint load(uint, uint index) { return rw2[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw2[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

// Slot 1 RW, 2 RO (scanAdd)
struct IO_W1_R2 : IKernelIO {
	[ForceInline] uint load(uint slot, uint index) { return slot == 1 ? rw1[index] : ro2[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw1[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

// Slot 0 RO, 1 RO, 3 RW (sortScatter)
struct IO_R01_W3 : IKernelIO {
	[ForceInline] uint load(uint slot, uint index) { return slot == 0 ? ro0[index] : ro1[index]; }
	[ForceInline] void store(uint, uint index, uint value) { rw3[index] = value; }
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

// Slot 0 RO, 1 RO, 2 RW (sgemm)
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

// Slot 0 RO float, 1 RO float4, 2 RO float4, 3 RW float4 (gptEmbed, gptMatvec)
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

// Slot 0 RO float4, 1 RO float4, 2 RO float4, 3 RW float4 (gptLayerNorm, gptMatmul)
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

// Slot 0 RO float4, 1 RW float4 (gptAttention)
struct GptIO_V0_W1 : IGptIO {
	[ForceInline] float4 load4(uint, uint index) { return gptRoV0[index]; }
	[ForceInline] void store4(uint, uint index, float4 value) { gptRwV1[index] = value; }
	[ForceInline] float load(uint, uint) { return 0.0; }
	[ForceInline] void store(uint, uint, float) {}
	[ForceInline] uint param(uint k) { return params.p[k]; }
}

// Slot 0 RO float4, 1 RO float4, 2 RW float (gptLogits)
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
