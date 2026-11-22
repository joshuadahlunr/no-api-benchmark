// The multi-draw-indirect path: one gpuDrawIndexedInstancedIndirect covers every draw, so all of
// them share one root pointer and are told apart by the vertexOffset and firstInstance in their
// argument structs. SV_VulkanVertexID / SV_VulkanInstanceID include those bases (gl_VertexIndex,
// gl_InstanceIndex); the HLSL-style SV_VertexID / SV_InstanceID would subtract them again.

import noapi;
import drawcalls_noapi;

[shader("vertex")]
DrawcallsVaryings vertexMain(uint vertex : SV_VulkanVertexID, uint instance : SV_VulkanInstanceID) {
	let root = *gpuVertexData<DrawRoot>();
	return drawcallsVertex(root.objects[int(instance)], root.vertices[int(vertex)]);
}
