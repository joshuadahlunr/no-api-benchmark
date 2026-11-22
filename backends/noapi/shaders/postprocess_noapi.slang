// no-api's side of postprocess: a pass's fragment root data holds the heap index of the target it
// samples. Registered as the module "postprocess_noapi".

import noapi;
__exported import postprocess_common;

// Must match PostRoot in backends/noapi/postprocess.cpp (16 bytes)
struct PostRoot : IGpuLoadable {
	uint source;
	uint width;
	uint height;

	static const uint gpuStride = 16;
	static PostRoot gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		PostRoot r;
		r.source = from.next<uint>();
		r.width = from.next<uint>();
		r.height = from.next<uint>();
		return r;
	}
}

GpuSamplerDesc nearestSampler() {
	return GpuSamplerDesc(ADDRESS_MODE_CLAMP, ADDRESS_MODE_CLAMP, ADDRESS_MODE_CLAMP, FILTER_NEAREST, FILTER_NEAREST, FILTER_NEAREST);
}

float4 postSampleStep(float4 position) {
	let root = *gpuFragmentData<PostRoot>();
	let uv = postUV(position, float2(float(root.width), float(root.height)));
	return postStep(gpuSample2D(root.source, gpuGetSamplerIndex(nearestSampler()), uv));
}
