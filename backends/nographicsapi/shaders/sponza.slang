// NoGraphicsAPI bindings for sponza and bistro (shaders/common/scene_common.slang, bistro_common.slang).
// No vertex input: vertices are read through the root's pointer at SV_VulkanVertexID, which includes
// the draw's vertexOffset. Textures and samplers are descriptor heap slots.
//   SceneRoot   one per material, built once (sponza and bistro's cpu variant): the vertices, frame
//               constants, the material, and the shadow map, samplers and sky slots. The shadow pass
//               and the sky use one with no material.
//   BistroRoot  bistro's gpu variant: one for every indirect draw, the material found through the
//               draw's index (firstInstance) in an array of material indices.
//   CullRoot    the culling dispatch.
// SceneRoot and BistroRoot start alike (vertices, frame), so the shadow vertex shader takes either.

#include <NoGraphicsAPI/shader.slang>
import bistro_common;

// Must match SceneRoot in backends/nographicsapi/sponza.cpp (48 bytes)
struct SceneRoot {
	SceneVertex* vertices;
	SceneFrame* frame;
	SceneMaterial* material;
	uint shadowMap;
	uint materialSampler;
	uint shadowSampler;
	uint sky;
	uint2 padding;
}

// Must match BistroRoot (48 bytes)
struct BistroRoot {
	SceneVertex* vertices;
	SceneFrame* frame;
	SceneMaterial* materials;
	uint* drawMaterials;
	uint shadowMap;
	uint materialSampler;
	uint shadowSampler;
	uint sky;
}

// Must match CullRoot (48 bytes)
struct CullRoot {
	SceneFrame* frame;
	CullDraw* draws;
	DrawArgs* shadowArgs;
	DrawArgs* opaqueArgs;
	DrawArgs* maskedArgs;
	uint drawCount;
	uint padding;
}

GPU_ROOT(SceneRoot, root);
GPU_ROOT(BistroRoot, bistro);
GPU_ROOT(CullRoot, cull);

struct HeapSurface : ISceneSurface {
	SceneMaterial material;
	uint shadowMap, materialSampler, shadowSampler, sky;
	bool nonUniform;

	float4 sample(uint which, float2 uv, float2 ddx, float2 ddy) {
		let slot = which == kSceneBaseColor ? material.baseTexture : which == kSceneNormal ? material.normalTexture
			: which == kSceneEmissive ? material.emissiveTexture : material.metalRoughTexture;
		let texture = gpu_texture<Texture2D<float4> >(nonUniform ? gpu_nonuniform_index(slot) : slot);
		return texture.SampleGrad(gpu_sampler(materialSampler), uv, ddx, ddy);
	}
	float4 shadow(float2 uv) { return gpu_texture<Texture2D<float4> >(shadowMap).SampleLevel(gpu_sampler(shadowSampler), uv, 0.0); }
	float4 environment(float2 uv, float lod) { return gpu_texture<Texture2D<float4> >(sky).SampleLevel(gpu_sampler(materialSampler), uv, lod); }
}

HeapSurface sceneSurface() {
	HeapSurface s;
	s.material = root.material[0];
	s.shadowMap = root.shadowMap;
	s.materialSampler = root.materialSampler;
	s.shadowSampler = root.shadowSampler;
	s.sky = root.sky;
	s.nonUniform = false;
	return s;
}

// --- sponza, and bistro's cpu variant: a root per material

[shader("vertex")]
SceneVaryings vsMain(uint vertex : SV_VulkanVertexID) { return sceneVertex(*root.frame, root.vertices[vertex]); }

[shader("vertex")]
float4 vsShadow(uint vertex : SV_VulkanVertexID) : SV_Position { return sceneShadowVertex(*root.frame, root.vertices[vertex].position); }

[shader("fragment")]
float4 fsShadow(float4 position : SV_Position) : SV_Target { return scenePackDepth(position.z); }

SceneOutput shade(SceneVaryings v, bool alphaMask) {
	let grad = sceneUvGrad(v.uv);
	let s = sceneSurface();
	return sceneShade(s, *root.frame, s.material, v, grad, alphaMask);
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
	HeapSurface s;
	s.shadowMap = root.shadowMap;
	s.materialSampler = root.materialSampler;
	s.shadowSampler = root.shadowSampler;
	s.sky = root.sky;
	s.nonUniform = false;
	return sceneSky(s, *root.frame, v.ndc);
}

// --- bistro's gpu variant

[shader("compute")]
[numthreads(64, 1, 1)]
void csCull(uint3 id : SV_DispatchThreadID) {
	let index = id.x;
	if(index >= cull.drawCount) return;
	let d = cull.draws[index];
	cull.shadowArgs[index] = bistroShadowArgs(*cull.frame, d, index);
	if(d.masked != 0) cull.maskedArgs[d.mainSlot] = bistroMainArgs(*cull.frame, d, index);
	else cull.opaqueArgs[d.mainSlot] = bistroMainArgs(*cull.frame, d, index);
}

[shader("vertex")]
BistroVaryings vsBistro(uint vertex : SV_VulkanVertexID, uint instance : SV_VulkanInstanceID) {
	return bistroVertex(*bistro.frame, bistro.vertices[vertex], instance);
}

HeapSurface bistroSurface(uint draw) {
	HeapSurface s;
	s.material = bistro.materials[bistro.drawMaterials[draw]];
	s.shadowMap = bistro.shadowMap;
	s.materialSampler = bistro.materialSampler;
	s.shadowSampler = bistro.shadowSampler;
	s.sky = bistro.sky;
	s.nonUniform = true;
	return s;
}

SceneOutput shadeBistro(ScenePoint p, uint draw, bool alphaMask) {
	let grad = sceneUvGrad(p.uv);
	let s = bistroSurface(draw);
	return sceneShadePoint(s, *bistro.frame, s.material, p, grad, alphaMask);
}

[shader("fragment")]
SceneOutput fsBistroOpaque(float4 position : SV_Position, float3 world : WORLDPOS, float3 normal : NORMAL, float4 tangent : TANGENT, float2 uv : TEXCOORD0,
	nointerpolation uint draw : TEXCOORD1) {
	return shadeBistro(bistroPoint(position, world, normal, tangent, uv), draw, false);
}

[shader("fragment")]
SceneOutput fsBistroMasked(float4 position : SV_Position, float3 world : WORLDPOS, float3 normal : NORMAL, float4 tangent : TANGENT, float2 uv : TEXCOORD0,
	nointerpolation uint draw : TEXCOORD1) {
	return shadeBistro(bistroPoint(position, world, normal, tangent, uv), draw, true);
}

