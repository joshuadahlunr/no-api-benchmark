// The memory layouts no-api loads the shared scene structs with (scene.h, sponza.h), for every
// stage: sponza_noapi's draws and bistro_cull_noapi's culling dispatch both read them.
// Registered as the module "scene_noapi".

import noapi;
__exported import scene_common;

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
	static const uint gpuStride = 64;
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
		m.emissiveTexture = from.next<uint>();
		m.emissive = from.next<float3>();
		m.padding = from.next<uint>();
		return m;
	}
}

extension SceneFrame : IGpuLoadable {
	static const uint gpuStride = 512;
	static SceneFrame gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		SceneFrame f;
		[ForceUnroll] for(int r = 0; r < 4; ++r) f.viewProj[r] = from.next<float4>();
		[ForceUnroll] for(int r = 0; r < 4; ++r) f.lightViewProj[r] = from.next<float4>();
		f.cameraPos = from.next<float4>();
		f.sunDir = from.next<float4>();
		f.sunColor = from.next<float4>();
		f.ambient = from.next<float4>();
		[ForceUnroll] for(int r = 0; r < 4; ++r) f.invViewProj[r] = from.next<float4>();
		[ForceUnroll] for(int r = 0; r < 4; ++r) f.view[r] = from.next<float4>();
		[ForceUnroll] for(int i = 0; i < 9; ++i) f.sh[i] = from.next<float4>();
		f.lighting = from.next<float4>();
		f.projection = from.next<float4>();
		f.effects = from.next<float4>();
		return f;
	}
}

// Loads each SceneFrame field on demand from its GpuAddress instead of materializing all 512 bytes
// up front, keeping live register pressure low enough for SIMD16 fragment shading.
struct GpuSceneFrame : ISceneFrame {
	GpuAddress at;
	__init(GpuPtr<SceneFrame> p) { at = p.address; }
	float4 getLightViewProj(int r) { return asfloat(at.offset(64 + r * 16).loadU32x4()); }
	float4 getCameraPos() { return asfloat(at.offset(128).loadU32x4()); }
	float4 getSunDir() { return asfloat(at.offset(144).loadU32x4()); }
	float4 getSunColor() { return asfloat(at.offset(160).loadU32x4()); }
	float4 getAmbient() { return asfloat(at.offset(176).loadU32x4()); }
	float4 getInvViewProj(int r) { return asfloat(at.offset(192 + r * 16).loadU32x4()); }
	float4 getViewRow(int r) { return asfloat(at.offset(256 + r * 16).loadU32x4()); }
	float4 getSh(int i) { return asfloat(at.offset(320 + i * 16).loadU32x4()); }
	float4 getLighting() { return asfloat(at.offset(464).loadU32x4()); }
	float4 getProjection() { return asfloat(at.offset(480).loadU32x4()); }
	float4 getEffects() { return asfloat(at.offset(496).loadU32x4()); }
}

// Targeted partial loaders so vertex, cull and post passes do not materialize all 512 bytes of SceneFrame
SceneFrame loadViewProjOnly(GpuPtr<SceneFrame> p) {
	SceneFrame f = {};
	[ForceUnroll] for(int r = 0; r < 4; ++r) f.viewProj[r] = asfloat(p.address.offset(r * 16).loadU32x4());
	return f;
}

SceneFrame loadLightViewProjOnly(GpuPtr<SceneFrame> p) {
	SceneFrame f = {};
	[ForceUnroll] for(int r = 0; r < 4; ++r) f.lightViewProj[r] = asfloat(p.address.offset(64 + r * 16).loadU32x4());
	return f;
}

SceneFrame loadCullMatrices(GpuPtr<SceneFrame> p) {
	SceneFrame f = {};
	[ForceUnroll] for(int r = 0; r < 4; ++r) f.viewProj[r] = asfloat(p.address.offset(r * 16).loadU32x4());
	[ForceUnroll] for(int r = 0; r < 4; ++r) f.lightViewProj[r] = asfloat(p.address.offset(64 + r * 16).loadU32x4());
	return f;
}

SceneFrame loadPostFrame(GpuPtr<SceneFrame> p) {
	SceneFrame f = {};
	f.lighting = asfloat(p.address.offset(464).loadU32x4());
	f.projection = asfloat(p.address.offset(480).loadU32x4());
	f.effects = asfloat(p.address.offset(496).loadU32x4());
	return f;
}
