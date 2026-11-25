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
