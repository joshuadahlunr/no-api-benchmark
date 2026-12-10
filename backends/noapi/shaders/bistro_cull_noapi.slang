// no-api's side of the GPU-driven bistro variant's culling (shaders/common/bistro_common.slang): the
// dispatch's root points at a CullRoot. A module of its own, apart from bistro_noapi, because a
// compute stage can't compile the draw stages' gpuVertexData / gpuFragmentData.
// Registered as the module "bistro_cull_noapi".

import noapi;
__exported import scene_noapi;
__exported import bistro_common;

extension CullDraw : IGpuLoadable {
	static const uint gpuStride = 48;
	static CullDraw gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		CullDraw d;
		d.bmin = from.next<float3>();
		d.indexCount = from.next<uint>();
		d.bmax = from.next<float3>();
		d.firstIndex = from.next<uint>();
		d.vertexOffset = from.next<int>();
		d.material = from.next<uint>();
		d.mainSlot = from.next<uint>();
		d.masked = from.next<uint>();
		return d;
	}
}

// Must match CullRoot in backends/noapi/sponza.cpp (48 bytes). The arguments are written a word at
// a time, five words to a draw.
struct CullRoot : IGpuLoadable {
	GpuPtr<SceneFrame> frame;
	GpuPtr<CullDraw> draws;
	GpuPtr<uint> shadowArgs;
	GpuPtr<uint> opaqueArgs;
	GpuPtr<uint> maskedArgs;
	uint drawCount;

	static const uint gpuStride = 48;
	static CullRoot gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		CullRoot r;
		r.frame = from.next<GpuPtr<SceneFrame> >();
		r.draws = from.next<GpuPtr<CullDraw> >();
		r.shadowArgs = from.next<GpuPtr<uint> >();
		r.opaqueArgs = from.next<GpuPtr<uint> >();
		r.maskedArgs = from.next<GpuPtr<uint> >();
		r.drawCount = from.next<uint>();
		return r;
	}
}

void bistroStoreArgs(GpuPtr<uint> args, uint slot, DrawArgs a) {
	let at = int(slot * 5);
	args[at] = a.indexCount;
	args[at + 1] = a.instanceCount;
	args[at + 2] = a.firstIndex;
	args[at + 3] = uint(a.vertexOffset);
	args[at + 4] = a.firstInstance;
}

void bistroCull(uint index) {
	let root = *gpuComputeData<CullRoot>();
	if(index >= root.drawCount) return;
	let frame = loadCullMatrices(root.frame);
	let d = root.draws[int(index)];
	bistroStoreArgs(root.shadowArgs, index, bistroShadowArgs(frame, d, index));
	bistroStoreArgs(d.masked != 0 ? root.maskedArgs : root.opaqueArgs, d.mainSlot, bistroMainArgs(frame, d, index));
}
