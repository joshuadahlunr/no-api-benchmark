// Raw Vulkan bindings for bistro's gpu variant (shaders/common/bistro_common.slang), the way a
// Vulkan renderer usually goes GPU driven: descriptor indexing for the textures, one runtime array of
// sampled images every material indexes into, and storage buffers for the materials and the draws.
// The draws are vkCmdDrawIndexedIndirect over a buffer the culling compute shader writes; the shadow
// pass reuses sponza's pipeline (shaders/sponza.slang), which reads no material.
//
// Draw set 0: frame constants, shadow map, samplers, every texture, the materials, the draws' materials, the sky (11).
// Cull set 0: frame constants (0), the draws (7), the three argument arrays (8-10); the draw count as a push constant.

import bistro_common;

[[vk::binding(0, 0)]] ConstantBuffer<SceneFrame> frame;
[[vk::binding(1, 0)]] Texture2D<float4> shadowMap;
[[vk::binding(2, 0)]] SamplerState shadowSampler;    // nearest, clamped
[[vk::binding(3, 0)]] SamplerState materialSampler;  // linear, repeat
[[vk::binding(4, 0)]] Texture2D<float4> textures[];
[[vk::binding(5, 0)]] StructuredBuffer<SceneMaterial> materials;
[[vk::binding(6, 0)]] StructuredBuffer<uint> drawMaterials;
[[vk::binding(11, 0)]] Texture2D<float4> skyTexture;

[[vk::binding(7, 0)]] StructuredBuffer<CullDraw> cullDraws;
[[vk::binding(8, 0)]] RWStructuredBuffer<DrawArgs> shadowArgs;
[[vk::binding(9, 0)]] RWStructuredBuffer<DrawArgs> opaqueArgs;
[[vk::binding(10, 0)]] RWStructuredBuffer<DrawArgs> maskedArgs;
[[vk::push_constant]] ConstantBuffer<CullParams> cull;

struct VertexIn {
	float3 position : POSITION;
	float3 normal : NORMAL;
	float4 tangent : TANGENT;
	float2 uv : TEXCOORD0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csCull(uint3 id : SV_DispatchThreadID) {
	let index = id.x;
	if(index >= cull.drawCount) return;
	let d = cullDraws[index];
	shadowArgs[index] = bistroShadowArgs(frame, d, index);
	if(d.masked != 0) maskedArgs[d.mainSlot] = bistroMainArgs(frame, d, index);
	else opaqueArgs[d.mainSlot] = bistroMainArgs(frame, d, index);
}

// The draw's textures, indexed by a value that varies across the draws of one indirect call
struct IndexedSurface : ISceneSurface {
	SceneMaterial material;

	float4 sample(uint which, float2 uv, float2 ddx, float2 ddy) {
		let texture = which == kSceneBaseColor ? material.baseTexture : which == kSceneNormal ? material.normalTexture
			: which == kSceneEmissive ? material.emissiveTexture : material.metalRoughTexture;
		return textures[NonUniformResourceIndex(texture)].SampleGrad(materialSampler, uv, ddx, ddy);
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
	IndexedSurface s;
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

