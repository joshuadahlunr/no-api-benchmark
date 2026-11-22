// Raw WebGPU bindings for the drawcalls test. Core WebGPU has no push constants, so a draw finds
// its object one of two ways:
//   vsDynamic   a uniform buffer bound with a dynamic offset per draw (@group(0) @binding(1)):
//               WebGPU's idiomatic per-draw data, the "native" variant
//   vsInstance  the object buffer at @group(0) @binding(0), indexed by the instance index, which
//               in WebGPU includes the draw's firstInstance

import drawcalls_common;

[[vk::binding(0, 0)]]
StructuredBuffer<Object> objects;

[[vk::binding(1, 0)]]
ConstantBuffer<Object> object;

[shader("vertex")]
DrawcallsVaryings vsDynamic(float2 corner : POSITION) {
	return drawcallsVertex(object, corner);
}

[shader("vertex")]
DrawcallsVaryings vsInstance(float2 corner : POSITION, uint instance : SV_VulkanInstanceID) {
	return drawcallsVertex(objects[instance], corner);
}

[shader("fragment")]
float4 fsMain(DrawcallsVaryings v) : SV_Target {
	return drawcallsUnpackColor(v.color);
}
