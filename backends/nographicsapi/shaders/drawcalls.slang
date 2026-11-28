// NoGraphicsAPI bindings for the drawcalls test: no vertex input (NoGraphicsAPI has none), so the
// vertex shader reads its corner through a pointer, the way its samples read vertices. Every draw
// takes a root: its own (native, one root per draw, pointing at that draw's object) or one shared
// root with the object index as firstInstance (indirect).

#include <NoGraphicsAPI/shader.slang>
import drawcalls_common;

// Must match DrawRoot in backends/nographicsapi/drawcalls.cpp
struct DrawRoot {
	float2* vertices;
	Object* objects;
}
GPU_ROOT(DrawRoot, root);

// Native: the root's object pointer is the draw's own object
[shader("vertex")]
DrawcallsVaryings vsNative(uint vertex : SV_VulkanVertexID) {
	return drawcallsVertex(root.objects[0], root.vertices[vertex]);
}

// Indirect: one root for every draw, the object index as firstInstance (SV_VulkanInstanceID includes it)
[shader("vertex")]
DrawcallsVaryings vsInstance(uint vertex : SV_VulkanVertexID, uint instance : SV_VulkanInstanceID) {
	return drawcallsVertex(root.objects[instance], root.vertices[vertex]);
}

[shader("fragment")]
float4 fsMain(DrawcallsVaryings v) : SV_Target {
	return drawcallsUnpackColor(v.color);
}
