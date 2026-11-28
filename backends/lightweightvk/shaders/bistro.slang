// LightweightVK bindings for bistro's gpu variant's draws (shaders/common/bistro_common.slang): lvk's
// bindless textures need nothing per draw, so one push constant block serves every indirect draw:
// the frame constants', materials' and draws' materials' device addresses and the bindless indices of
// the shadow map, samplers and sky. The shadow and sky passes reuse sponza's pipelines (shaders/sponza.slang).

import bistro_common;
import bindless;

struct PushData {
	SceneFrame* frame;
	SceneMaterial* materials;
	uint* drawMaterials;
	uint shadowMap;
	uint materialSampler;
	uint shadowSampler;
	uint sky;
}
[[vk::push_constant]] ConstantBuffer<PushData> pc;

struct VertexIn {
	float3 position : POSITION;
	float3 normal : NORMAL;
	float4 tangent : TANGENT;
	float2 uv : TEXCOORD0;
}

// The draw's textures, by an index that varies across the draws of one indirect call
struct BindlessSurface : ISceneSurface {
	SceneMaterial material;

	float4 sample(uint which, float2 uv, float2 ddx, float2 ddy) {
		let texture = which == kSceneBaseColor ? material.baseTexture : which == kSceneNormal ? material.normalTexture
			: which == kSceneEmissive ? material.emissiveTexture : material.metalRoughTexture;
		return kTextures2D[NonUniformResourceIndex(texture)].SampleGrad(kSamplers[pc.materialSampler], uv, ddx, ddy);
	}
	float4 shadow(float2 uv) { return kTextures2D[pc.shadowMap].SampleLevel(kSamplers[pc.shadowSampler], uv, 0.0); }
	float4 environment(float2 uv, float lod) { return kTextures2D[pc.sky].SampleLevel(kSamplers[pc.materialSampler], uv, lod); }
}

[shader("vertex")]
BistroVaryings vsMain(VertexIn v, uint instance : SV_VulkanInstanceID) {
	SceneVertex sv;
	sv.position = v.position;
	sv.normal = v.normal;
	sv.tangent = v.tangent;
	sv.uv = v.uv;
	return bistroVertex(*pc.frame, sv, instance);
}

SceneOutput shade(ScenePoint p, uint draw, bool alphaMask) {
	BindlessSurface s;
	s.material = pc.materials[pc.drawMaterials[draw]];
	return sceneShadePoint(s, *pc.frame, s.material, p, sceneUvGrad(p.uv), alphaMask);
}

[shader("fragment")]
SceneOutput fsOpaque(float4 position : SV_Position, float3 world : WORLDPOS, float3 normal : NORMAL, float4 tangent : TANGENT, float2 uv : TEXCOORD0,
	nointerpolation uint draw : TEXCOORD1) {
	return shade(bistroPoint(position, world, normal, tangent, uv), draw, false);
}

[shader("fragment")]
SceneOutput fsMasked(float4 position : SV_Position, float3 world : WORLDPOS, float3 normal : NORMAL, float4 tangent : TANGENT, float2 uv : TEXCOORD0,
	nointerpolation uint draw : TEXCOORD1) {
	return shade(bistroPoint(position, world, normal, tangent, uv), draw, true);
}

