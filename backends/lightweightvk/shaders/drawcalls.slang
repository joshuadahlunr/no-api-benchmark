// LightweightVK bindings for the drawcalls test. lvk has no buffer descriptors: buffers are reached
// by device address, handed over in push constants, as its samples do. The object index travels in
// the same push constant (vsPush) or as the instance index, which includes firstInstance (vsInstance).

import drawcalls_common;

struct PushData {
	Object* objects;
	uint object;
	uint pad;
}
[[vk::push_constant]] ConstantBuffer<PushData> pc;

[shader("vertex")]
DrawcallsVaryings vsPush(float2 corner : POSITION) {
	return drawcallsVertex(pc.objects[pc.object], corner);
}

[shader("vertex")]
DrawcallsVaryings vsInstance(float2 corner : POSITION, uint instance : SV_VulkanInstanceID) {
	return drawcallsVertex(pc.objects[instance], corner);
}

[shader("fragment")]
float4 fsMain(DrawcallsVaryings v) : SV_Target {
	return drawcallsUnpackColor(v.color);
}
