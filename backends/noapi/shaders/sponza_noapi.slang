// no-api's side of sponza (shaders/common/scene_common.slang): a draw's root pointer points at its
// SponzaRoot, which points at the draw's first vertex, the frame's constants and its material; the
// material names its textures by their heap index, and the shadow map is one more heap entry.
// Registered as the module "sponza_noapi"; the entry points are short sources sponza.cpp builds.

import noapi;
__exported import scene_common;

// The memory layouts of the shared structs, as the harness writes them (scene.h, sponza.h)
extension SceneVertex : IGpuLoadable {
	static const uint gpuStride = 48;
	static SceneVertex gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		SceneVertex v;
		v.position = from.next<float3>();
		v.normal = from.next<float3>();
		v.tangent = from.next<float4>();
		v.uv = from.next<float2>();
		return v;
	}
}

extension SceneMaterial : IGpuLoadable {
	static const uint gpuStride = 48;
	static SceneMaterial gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		SceneMaterial m;
		m.baseColor = from.next<float4>();
		m.baseTexture = from.next<uint>();
		m.normalTexture = from.next<uint>();
		m.metalRoughTexture = from.next<uint>();
		m.metallic = from.next<float>();
		m.roughness = from.next<float>();
		m.alphaCutoff = from.next<float>();
		m.flags = from.next<uint>();
		m.textureLog2Size = from.next<uint>();
		return m;
	}
}

extension SceneFrame : IGpuLoadable {
	static const uint gpuStride = 192;
	static SceneFrame gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		SceneFrame f;
		[ForceUnroll] for(int r = 0; r < 4; ++r) f.viewProj[r] = from.next<float4>();
		[ForceUnroll] for(int r = 0; r < 4; ++r) f.lightViewProj[r] = from.next<float4>();
		f.cameraPos = from.next<float4>();
		f.sunDir = from.next<float4>();
		f.sunColor = from.next<float4>();
		f.ambient = from.next<float4>();
		return f;
	}
}

// Must match SponzaRoot in backends/noapi/sponza.cpp (32 bytes)
struct SponzaRoot : IGpuLoadable {
	GpuPtr<SceneVertex> vertices;
	GpuPtr<SceneFrame> frame;
	GpuPtr<SceneMaterial> material;
	uint shadowMap;

	static const uint gpuStride = 32;
	static SponzaRoot gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		SponzaRoot r;
		r.vertices = from.next<GpuPtr<SceneVertex> >();
		r.frame = from.next<GpuPtr<SceneFrame> >();
		r.material = from.next<GpuPtr<SceneMaterial> >();
		r.shadowMap = from.next<uint>();
		return r;
	}
}

GpuSamplerDesc materialSampler() {
	return GpuSamplerDesc(ADDRESS_MODE_REPEAT, ADDRESS_MODE_REPEAT, ADDRESS_MODE_REPEAT, FILTER_LINEAR, FILTER_LINEAR, FILTER_LINEAR);
}
GpuSamplerDesc shadowSampler() {
	return GpuSamplerDesc(ADDRESS_MODE_CLAMP, ADDRESS_MODE_CLAMP, ADDRESS_MODE_CLAMP, FILTER_NEAREST, FILTER_NEAREST, FILTER_NEAREST);
}

struct HeapSurface : ISceneSurface {
	SceneMaterial material;
	uint shadowMap;

	float4 sample(uint which, float2 uv, float lod) {
		let texture = which == kSceneBaseColor ? material.baseTexture : which == kSceneNormal ? material.normalTexture : material.metalRoughTexture;
		return gpuSample(texture, gpuGetSamplerIndex(materialSampler()), float3(uv, 0.0), 0u, lod);
	}
	float4 shadow(float2 uv) { return gpuSample(shadowMap, gpuGetSamplerIndex(shadowSampler()), float3(uv, 0.0), 0u, 0.0); }
}

SceneVaryings sponzaVertex(uint vertex) {
	let root = *gpuVertexData<SponzaRoot>();
	return sceneVertex(*root.frame, root.vertices[int(vertex)]);
}

float4 sponzaShadowVertex(uint vertex) {
	let root = *gpuVertexData<SponzaRoot>();
	return sceneShadowVertex(*root.frame, root.vertices[int(vertex)].position);  // the unread fields' loads are dead code
}

float4 sponzaFragment(SceneVaryings v, bool alphaMask) {
	let lod = sceneUvLod(v.uv);
	let root = *gpuFragmentData<SponzaRoot>();
	HeapSurface s;
	s.material = *root.material;
	s.shadowMap = root.shadowMap;
	return sceneShade(s, *root.frame, s.material, v, lod, alphaMask);
}
