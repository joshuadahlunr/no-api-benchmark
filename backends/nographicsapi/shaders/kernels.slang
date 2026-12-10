// NoGraphicsAPI side of the compute kernels (shaders/common/kernels_common.slang): the four slots as
// GPU pointers and the four parameters in each dispatch's root (GPU_ROOT, a 48-byte record per step).

#include <NoGraphicsAPI/shader.slang>
import kernels_common;

struct KernelRoot {
	uint* slot0;
	uint* slot1;
	uint* slot2;
	uint* slot3;
	uint4 p;
}
GPU_ROOT(KernelRoot, pc);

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

// The path tracer reads whole nodes and triangles (IPathTraceIO), so its root types the
// first two pointers as those structs; only the pathTrace entry point uses this root.
struct PathTraceRoot {
	PtNode* nodes;
	PtTri* tris;
	uint* output;
	uint* unused;
	uint4 p;
}
GPU_ROOT(PathTraceRoot, ptPc);

struct PointerPathTraceIO : IPathTraceIO {
	PtNode node(uint index) { return loadAligned<16>(GPU_ADDRESS(ptPc.nodes[index])); }
	PtTri tri(uint index) { return loadAligned<16>(GPU_ADDRESS(ptPc.tris[index])); }
	void store(uint index, uint value) { ptPc.output[index] = value; }
	uint param(uint k) { return ptPc.p[k]; }
}

[shader("compute")] [numthreads(16, 16, 1)]
void pathTrace(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerPathTraceIO io; pathTraceKernel(io, t, g); }

// GPT-2 reads and writes float4s and floats (IGptIO): the same four pointers, typed float4, with
// the scalar accesses cast from them; only the gpt* entry points use this root.
struct GptRoot {
	float4* slot0;
	float4* slot1;
	float4* slot2;
	float4* slot3;
	uint4 p;
}
GPU_ROOT(GptRoot, gptPc);

struct PointerGptIO : IGptIO {
	float4* ptr(uint slot) {
		switch(slot) {
		case 0: return gptPc.slot0;
		case 1: return gptPc.slot1;
		case 2: return gptPc.slot2;
		default: return gptPc.slot3;
		}
	}
	float4 load4(uint slot, uint index) { return loadAligned<16>(GPU_ADDRESS(ptr(slot)[index])); }
	void store4(uint slot, uint index, float4 value) { storeAligned<16>(GPU_ADDRESS(ptr(slot)[index]), value); }
	float load(uint slot, uint index) { return ((float*)ptr(slot))[index]; }
	void store(uint slot, uint index, float value) { ((float*)ptr(slot))[index] = value; }
	uint param(uint k) { return gptPc.p[k]; }
}

[shader("compute")] [numthreads(256, 1, 1)]
void gptEmbed(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerGptIO io; gptEmbedKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptLayerNorm(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerGptIO io; gptLayerNormKernel(io, t, g); }

[shader("compute")] [numthreads(16, 16, 1)]
void gptMatmul(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerGptIO io; gptMatmulKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptMatvec(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerGptIO io; gptMatvecKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptAttention(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerGptIO io; gptAttentionKernel(io, t, g); }

[shader("compute")] [numthreads(256, 1, 1)]
void gptLogits(uint3 t : SV_GroupThreadID, uint3 g : SV_GroupID) { PointerGptIO io; gptLogitsKernel(io, t, g); }
