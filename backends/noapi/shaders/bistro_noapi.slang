// no-api's side of the GPU-driven bistro variant's draws (shaders/common/bistro_common.slang). Every
// indirect draw shares one BistroRoot, telling draws apart by the vertexOffset and firstInstance in
// their arguments (SV_VulkanVertexID and SV_VulkanInstanceID include those bases). The fragment
// shader finds its material through the draw's entry in an array of material indices. Registered as the module "bistro_noapi"; the entry
// points are short sources sponza.cpp builds.

import noapi;
__exported import sponza_noapi;
__exported import bistro_common;

// Must match BistroRoot in backends/noapi/sponza.cpp (48 bytes)
struct BistroRoot : IGpuLoadable {
	GpuPtr<SceneVertex> vertices;
	GpuPtr<SceneFrame> frame;
	GpuPtr<SceneMaterial> materials;
	GpuPtr<uint> drawMaterials;
	uint shadowMap;
	uint skyTexture;

	static const uint gpuStride = 48;
	static BistroRoot gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		BistroRoot r;
		r.vertices = from.next<GpuPtr<SceneVertex> >();
		r.frame = from.next<GpuPtr<SceneFrame> >();
		r.materials = from.next<GpuPtr<SceneMaterial> >();
		r.drawMaterials = from.next<GpuPtr<uint> >();
		r.shadowMap = from.next<uint>();
		r.skyTexture = from.next<uint>();
		return r;
	}
}

BistroVaryings bistroDrawVertex(uint vertex, uint instance) {
	let root = *gpuVertexData<BistroRoot>();
	return bistroVertex(loadViewProjOnly(root.frame), root.vertices[int(vertex)], instance);
}

float4 bistroShadowDrawVertex(uint vertex) {
	let root = *gpuVertexData<BistroRoot>();
	return sceneShadowVertex(loadLightViewProjOnly(root.frame), root.vertices[int(vertex)].position);
}

SceneOutput bistroFragment(ScenePoint v, uint draw, bool alphaMask) {
	let grad = sceneUvGrad(v.uv);
	let root = *gpuFragmentData<BistroRoot>();
	HeapSurface s;
	s.material = root.materials[int(root.drawMaterials[int(draw)])];
	s.shadowMap = root.shadowMap;
	s.skyTexture = root.skyTexture;
	return sceneShadePoint(s, GpuSceneFrame(root.frame), s.material, v, grad, alphaMask);
}
