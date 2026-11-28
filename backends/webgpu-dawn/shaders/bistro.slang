// Raw WebGPU bindings for bistro's gpu variant's draws (shaders/common/bistro_common.slang). Core
// WebGPU has no bindless textures, so the usual stand-in: the textures grouped by shape and format,
// each group a texture_2d_array, and a texture named by its group and layer (textureSlots, packed
// group << 16 | layer); a switch picks the group. Everything else is in storage buffers. All of it
// sits in group 0, since nothing changes per draw (the sky last, at 19). The shadow and sky passes
// reuse sponza's pipelines.

import bistro_common;

static const uint kBistroBuckets = 12;  // backends/webgpu-dawn/sponza.cpp's kBuckets

[[vk::binding(0, 0)]] ConstantBuffer<SceneFrame> frame;
[[vk::binding(1, 0)]] Texture2D<float4> shadowMap;
[[vk::binding(2, 0)]] SamplerState shadowSampler;    // nearest, clamped
[[vk::binding(3, 0)]] SamplerState materialSampler;  // linear, repeat
[[vk::binding(4, 0)]] StructuredBuffer<SceneMaterial> materials;
[[vk::binding(5, 0)]] StructuredBuffer<uint> drawMaterials;
[[vk::binding(6, 0)]] StructuredBuffer<uint> textureSlots;
[[vk::binding(7, 0)]] Texture2DArray<float4> bucket0;
[[vk::binding(8, 0)]] Texture2DArray<float4> bucket1;
[[vk::binding(9, 0)]] Texture2DArray<float4> bucket2;
[[vk::binding(10, 0)]] Texture2DArray<float4> bucket3;
[[vk::binding(11, 0)]] Texture2DArray<float4> bucket4;
[[vk::binding(12, 0)]] Texture2DArray<float4> bucket5;
[[vk::binding(13, 0)]] Texture2DArray<float4> bucket6;
[[vk::binding(14, 0)]] Texture2DArray<float4> bucket7;
[[vk::binding(15, 0)]] Texture2DArray<float4> bucket8;
[[vk::binding(16, 0)]] Texture2DArray<float4> bucket9;
[[vk::binding(17, 0)]] Texture2DArray<float4> bucket10;
[[vk::binding(18, 0)]] Texture2DArray<float4> bucket11;
[[vk::binding(19, 0)]] Texture2D<float4> skyTexture;

struct VertexIn {
	float3 position : POSITION;
	float3 normal : NORMAL;
	float4 tangent : TANGENT;
	float2 uv : TEXCOORD0;
}

float4 sampleSlot(uint slot, float2 uv, float2 ddx, float2 ddy) {
	let at = float3(uv, float(slot & 0xffffu));
	switch(slot >> 16) {
		case 0: return bucket0.SampleGrad(materialSampler, at, ddx, ddy);
		case 1: return bucket1.SampleGrad(materialSampler, at, ddx, ddy);
		case 2: return bucket2.SampleGrad(materialSampler, at, ddx, ddy);
		case 3: return bucket3.SampleGrad(materialSampler, at, ddx, ddy);
		case 4: return bucket4.SampleGrad(materialSampler, at, ddx, ddy);
		case 5: return bucket5.SampleGrad(materialSampler, at, ddx, ddy);
		case 6: return bucket6.SampleGrad(materialSampler, at, ddx, ddy);
		case 7: return bucket7.SampleGrad(materialSampler, at, ddx, ddy);
		case 8: return bucket8.SampleGrad(materialSampler, at, ddx, ddy);
		case 9: return bucket9.SampleGrad(materialSampler, at, ddx, ddy);
		case 10: return bucket10.SampleGrad(materialSampler, at, ddx, ddy);
		default: return bucket11.SampleGrad(materialSampler, at, ddx, ddy);
	}
}

struct BucketSurface : ISceneSurface {
	SceneMaterial material;

	float4 sample(uint which, float2 uv, float2 ddx, float2 ddy) {
		let texture = which == kSceneBaseColor ? material.baseTexture : which == kSceneNormal ? material.normalTexture
			: which == kSceneEmissive ? material.emissiveTexture : material.metalRoughTexture;
		return sampleSlot(textureSlots[texture], uv, ddx, ddy);
	}
	float4 shadow(float2 uv) { return shadowMap.SampleLevel(shadowSampler, uv, 0.0); }
	float4 environment(float2 uv, float lod) { return skyTexture.SampleLevel(materialSampler, uv, lod); }
}

[shader("vertex")]
BistroVaryings vsMain(VertexIn v, uint instance : SV_VulkanInstanceID) {
	SceneVertex sv;
	sv.position = v.position;
	sv.normal = v.normal;
	sv.tangent = v.tangent;
	sv.uv = v.uv;
	return bistroVertex(frame, sv, instance);
}

SceneOutput shade(ScenePoint p, uint draw, bool alphaMask) {
	BucketSurface s;
	s.material = materials[drawMaterials[draw]];
	return sceneShadePoint(s, frame, s.material, p, sceneUvGrad(p.uv), alphaMask);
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
