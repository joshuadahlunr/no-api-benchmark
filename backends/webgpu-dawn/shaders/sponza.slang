// Raw WebGPU bindings for sponza (shaders/common/scene_common.slang): vertices through vertex
// buffers, the frame constants, shadow map, samplers and sky in group 0, and a bind group per material
// in group 1 holding its constants (a slice of one uniform buffer) and its four textures. Core
// WebGPU has no push constants.

import scene_common;

[[vk::binding(0, 0)]] ConstantBuffer<SceneFrame> frame;
[[vk::binding(1, 0)]] Texture2D<float4> shadowMap;
[[vk::binding(2, 0)]] SamplerState shadowSampler;    // nearest, clamped
[[vk::binding(3, 0)]] SamplerState materialSampler;  // linear, repeat
[[vk::binding(4, 0)]] Texture2D<float4> skyTexture;
[[vk::binding(0, 1)]] ConstantBuffer<SceneMaterial> material;
[[vk::binding(1, 1)]] Texture2D<float4> baseColorTexture;
[[vk::binding(2, 1)]] Texture2D<float4> normalTexture;
[[vk::binding(3, 1)]] Texture2D<float4> metalRoughTexture;
[[vk::binding(4, 1)]] Texture2D<float4> emissiveTexture;

struct VertexIn {
	float3 position : POSITION;
	float3 normal : NORMAL;
	float4 tangent : TANGENT;
	float2 uv : TEXCOORD0;
}

struct Surface : ISceneSurface {
	float4 sample(uint which, float2 uv, float2 ddx, float2 ddy) {
		switch(which) {
		case kSceneBaseColor: return baseColorTexture.SampleGrad(materialSampler, uv, ddx, ddy);
		case kSceneNormal: return normalTexture.SampleGrad(materialSampler, uv, ddx, ddy);
		case kSceneEmissive: return emissiveTexture.SampleGrad(materialSampler, uv, ddx, ddy);
		default: return metalRoughTexture.SampleGrad(materialSampler, uv, ddx, ddy);
		}
	}
	float4 shadow(float2 uv) { return shadowMap.SampleLevel(shadowSampler, uv, 0.0); }
	float4 environment(float2 uv, float lod) { return skyTexture.SampleLevel(materialSampler, uv, lod); }
}

[shader("vertex")]
SceneVaryings vsMain(VertexIn v) {
	SceneVertex sv;
	sv.position = v.position;
	sv.normal = v.normal;
	sv.tangent = v.tangent;
	sv.uv = v.uv;
	return sceneVertex(frame, sv);
}

[shader("vertex")]
float4 vsShadow(float3 position : POSITION) : SV_Position { return sceneShadowVertex(frame, position); }

[shader("fragment")]
float4 fsShadow(float4 position : SV_Position) : SV_Target { return scenePackDepth(position.z); }

[shader("fragment")]
SceneOutput fsOpaque(SceneVaryings v) {
	let grad = sceneUvGrad(v.uv);
	Surface s;
	return sceneShade(s, frame, material, v, grad, false);
}

[shader("fragment")]
SceneOutput fsMasked(SceneVaryings v) {
	let grad = sceneUvGrad(v.uv);
	Surface s;
	return sceneShade(s, frame, material, v, grad, true);
}

// The sky, a fullscreen triangle drawn last in the main pass, where the scene left the depth at 1.
// It reads group 0 only.
[shader("vertex")]
SceneFullscreen vsFullscreen(uint vertex : SV_VulkanVertexID) { return sceneFullscreenVertex(vertex); }

[shader("fragment")]
SceneOutput fsSky(SceneFullscreen v) {
	Surface s;
	return sceneSky(s, frame, v.ndc);
}
