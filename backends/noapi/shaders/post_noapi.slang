// no-api's side of the passes after sponza's and bistro's main pass (shaders/common/post_common.slang):
// a pass's root pointer points at a PostRoot naming its four inputs by heap index, with its parameters.
// Registered as the module "post_noapi"; the entry points are short sources sponza.cpp builds.

import noapi;
__exported import scene_noapi;
__exported import post_common;

// Must match PostRoot in backends/noapi/sponza.cpp (48 bytes)
struct PostRoot : IGpuLoadable {
	GpuPtr<SceneFrame> frame;
	uint4 inputs;
	float4 params;

	static const uint gpuStride = 48;
	static PostRoot gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		PostRoot r;
		r.frame = from.next<GpuPtr<SceneFrame> >();
		from.skip(8);  // padding, so the vectors below sit 16 bytes apart as in C++
		r.inputs = from.next<uint4>();
		r.params = from.next<float4>();
		return r;
	}
}

GpuSamplerDesc linearClampSampler() {
	return GpuSamplerDesc(ADDRESS_MODE_CLAMP, ADDRESS_MODE_CLAMP, ADDRESS_MODE_CLAMP, FILTER_LINEAR, FILTER_LINEAR, FILTER_NEAREST);
}

struct HeapPostInputs : IPostInputs {
	PostRoot root;
	float4 sample(uint which, float2 uv) { return gpuSample2D(root.inputs[which], gpuGetSamplerIndex(linearClampSampler()), uv); }
	float4 params() { return root.params; }
}

HeapPostInputs postInputs() {
	HeapPostInputs p;
	p.root = *gpuFragmentData<PostRoot>();
	return p;
}

float4 postGtaoPass(float2 ndc) { let p = postInputs(); return postGtao(p, loadPostFrame(p.root.frame), sceneTextureUv(ndc)); }
float4 postBloomDownPass(float2 ndc) { let p = postInputs(); return postBloomDown(p, sceneTextureUv(ndc)); }
float4 postBloomUpPass(float2 ndc) { let p = postInputs(); return postBloomUp(p, sceneTextureUv(ndc)); }
float4 postCompositePass(float2 ndc) { let p = postInputs(); return postComposite(p, loadPostFrame(p.root.frame), sceneTextureUv(ndc)); }
