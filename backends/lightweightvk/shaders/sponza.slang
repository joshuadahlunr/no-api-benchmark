// LightweightVK bindings for sponza (shaders/common/scene_common.slang): vertices through vertex
// input, and per draw a push constant block holding the frame constants' and the materials' device
// addresses, the draw's material index, and the bindless indices of the shadow map, samplers and sky.
// The material names its textures by bindless index (lvk's texture handles' index()).

import scene_common;
import bindless;

struct PushData {
	SceneFrame* frame;
	SceneMaterial* materials;
	uint material;
	uint shadowMap;
	uint materialSampler;
	uint shadowSampler;
	uint sky;
	uint padding;
}
[[vk::push_constant]] ConstantBuffer<PushData> pc;

struct VertexIn {
	float3 position : POSITION;
	float3 normal : NORMAL;
	float4 tangent : TANGENT;
	float2 uv : TEXCOORD0;
}

struct BindlessSurface : ISceneSurface {
	SceneMaterial material;

	float4 sample(uint which, float2 uv, float2 ddx, float2 ddy) {
		let texture = which == kSceneBaseColor ? material.baseTexture : which == kSceneNormal ? material.normalTexture
			: which == kSceneEmissive ? material.emissiveTexture : material.metalRoughTexture;
		return kTextures2D[texture].SampleGrad(kSamplers[pc.materialSampler], uv, ddx, ddy);
	}
	float4 shadow(float2 uv) { return kTextures2D[pc.shadowMap].SampleLevel(kSamplers[pc.shadowSampler], uv, 0.0); }
	float4 environment(float2 uv, float lod) { return kTextures2D[pc.sky].SampleLevel(kSamplers[pc.materialSampler], uv, lod); }
}

[shader("vertex")]
SceneVaryings vsMain(VertexIn v) {
	SceneVertex sv;
	sv.position = v.position;
	sv.normal = v.normal;
	sv.tangent = v.tangent;
	sv.uv = v.uv;
	return sceneVertex(*pc.frame, sv);
}

[shader("vertex")]
float4 vsShadow(float3 position : POSITION) : SV_Position { return sceneShadowVertex(*pc.frame, position); }

[shader("fragment")]
float4 fsShadow(float4 position : SV_Position) : SV_Target { return scenePackDepth(position.z); }

SceneOutput shade(SceneVaryings v, bool alphaMask) {
	let grad = sceneUvGrad(v.uv);
	BindlessSurface s;
	s.material = pc.materials[pc.material];
	return sceneShade(s, *pc.frame, s.material, v, grad, alphaMask);
}

[shader("fragment")]
SceneOutput fsOpaque(SceneVaryings v) { return shade(v, false); }

[shader("fragment")]
SceneOutput fsMasked(SceneVaryings v) { return shade(v, true); }

// The sky, a fullscreen triangle drawn last in the main pass, where the scene left the depth at 1
[shader("vertex")]
SceneFullscreen vsFullscreen(uint vertex : SV_VulkanVertexID) { return sceneFullscreenVertex(vertex); }

[shader("fragment")]
SceneOutput fsSky(SceneFullscreen v) {
	BindlessSurface s;
	return sceneSky(s, *pc.frame, v.ndc);
}
