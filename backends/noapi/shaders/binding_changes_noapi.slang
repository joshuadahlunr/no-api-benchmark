// no-api's side of binding_changes: a draw's root data holds its vertices, its object and the heap
// index of its texture, so switching textures is writing a different index, not a binding call.
// Registered as the module "binding_changes_noapi"; the fragment shader of pipeline k is a short
// source the test generates with kPipeline = k, since no-api has no specialization constants.

import noapi;
__exported import drawcalls_noapi;
import nab_common;

// Must match BindingRoot in backends/noapi/binding_changes.cpp (24 bytes)
struct BindingRoot : IGpuLoadable {
	GpuPtr<float2> vertices;
	GpuPtr<Object> objects;
	uint texture;

	static const uint gpuStride = 24;
	static BindingRoot gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		BindingRoot r;
		r.vertices = from.next<GpuPtr<float2> >();
		r.objects = from.next<GpuPtr<Object> >();
		r.texture = from.next<uint>();
		return r;
	}
}

GpuSamplerDesc nearestSampler() {
	return GpuSamplerDesc(ADDRESS_MODE_CLAMP, ADDRESS_MODE_CLAMP, ADDRESS_MODE_CLAMP, FILTER_NEAREST, FILTER_NEAREST, FILTER_NEAREST);
}

float4 bindingChangesColor(uint object_color, uint texture, uint pipeline) {
	let texel = nabPackColor(gpuSample2D(texture, gpuGetSamplerIndex(nearestSampler()), float2(0.5, 0.5))) & 0x00ffffffu;
	let pipe = nabHash(0x91000000u + pipeline) & 0x00ffffffu;
	return nabUnpackColor(object_color ^ texel ^ pipe);
}
