// no-api's side of sponza (shaders/common/scene_common.slang): a draw's root pointer points at its
// SponzaRoot, which points at the draw's first vertex, the frame's constants and its material; the
// material names its textures by their heap index, and the shadow map is one more heap entry.
// Registered as the module "sponza_noapi"; the entry points are short sources sponza.cpp builds.

import noapi;
__exported import scene_noapi;

// Must match SponzaRoot in backends/noapi/sponza.cpp (32 bytes). The sky's draw uses it too, reading
// frame and skyTexture.
struct SponzaRoot : IGpuLoadable {
	GpuPtr<SceneVertex> vertices;
	GpuPtr<SceneFrame> frame;
	GpuPtr<SceneMaterial> material;
	uint shadowMap;
	uint skyTexture;

	static const uint gpuStride = 32;
	static SponzaRoot gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		SponzaRoot r;
		r.vertices = from.next<GpuPtr<SceneVertex> >();
		r.frame = from.next<GpuPtr<SceneFrame> >();
		r.material = from.next<GpuPtr<SceneMaterial> >();
		r.shadowMap = from.next<uint>();
		r.skyTexture = from.next<uint>();
		return r;
	}
}

GpuSamplerDesc materialSampler() {
	return GpuSamplerDesc(ADDRESS_MODE_REPEAT, ADDRESS_MODE_REPEAT, ADDRESS_MODE_REPEAT, FILTER_LINEAR, FILTER_LINEAR, FILTER_LINEAR, 4u);  // sponza::kMaxAnisotropy
}
GpuSamplerDesc shadowSampler() {
	return GpuSamplerDesc(ADDRESS_MODE_CLAMP, ADDRESS_MODE_CLAMP, ADDRESS_MODE_CLAMP, FILTER_NEAREST, FILTER_NEAREST, FILTER_NEAREST);
}

struct HeapSurface : ISceneSurface {
	SceneMaterial material;
	uint shadowMap;
	uint skyTexture;

	float4 sample(uint which, float2 uv, float2 ddx, float2 ddy) {
		let texture = which == kSceneBaseColor ? material.baseTexture : which == kSceneNormal ? material.normalTexture
			: which == kSceneEmissive ? material.emissiveTexture : material.metalRoughTexture;
		return gpuSample2DGrad(texture, gpuGetSamplerIndex(materialSampler()), uv, ddx, ddy);
	}
	float4 shadow(float2 uv) { return gpuSample(shadowMap, gpuGetSamplerIndex(shadowSampler()), float3(uv, 0.0), 0u, 0.0); }
	float4 environment(float2 uv, float lod) { return gpuSample(skyTexture, gpuGetSamplerIndex(materialSampler()), float3(uv, 0.0), 0u, lod); }
}

SceneVaryings sponzaVertex(uint vertex) {
	let root = *gpuVertexData<SponzaRoot>();
	return sceneVertex(*root.frame, root.vertices[int(vertex)]);
}

float4 sponzaShadowVertex(uint vertex) {
	let root = *gpuVertexData<SponzaRoot>();
	return sceneShadowVertex(*root.frame, root.vertices[int(vertex)].position);  // the unread fields' loads are dead code
}

SceneOutput sponzaFragment(SceneVaryings v, bool alphaMask) {
	let grad = sceneUvGrad(v.uv);
	let root = *gpuFragmentData<SponzaRoot>();
	HeapSurface s;
	s.material = *root.material;
	s.shadowMap = root.shadowMap;
	s.skyTexture = root.skyTexture;
	return sceneShade(s, GpuSceneFrame(root.frame), s.material, v, grad, alphaMask);
}

SceneOutput sponzaSky(float2 ndc) {
	let root = *gpuFragmentData<SponzaRoot>();
	HeapSurface s;
	s.skyTexture = root.skyTexture;
	return sceneSky(s, GpuSceneFrame(root.frame), ndc);
}
