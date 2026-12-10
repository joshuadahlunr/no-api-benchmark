// Raw WebGPU bindings for binding_changes: the object buffer in group 0 (bound once, indexed by
// firstInstance via instance_index -- core WebGPU's zero-rebind per-draw object lookup), a bind
// group per texture in group 1, and the pipeline's index as override constant 0.

import drawcalls_common;
import nab_common;

[[vk::binding(0, 0)]] StructuredBuffer<Object> objects;
[[vk::binding(0, 1)]] Texture2D<float4> tex;
[[vk::binding(1, 1)]] SamplerState samp;
[vk::constant_id(0)] const uint kPipeline = 0;

[shader("vertex")]
DrawcallsVaryings vsMain(float2 corner : POSITION, uint instance : SV_VulkanInstanceID) {
	return drawcallsVertex(objects[instance], corner);
}

[shader("fragment")]
float4 fsMain(DrawcallsVaryings v) : SV_Target {
	let texel = nabPackColor(tex.Sample(samp, float2(0.5, 0.5))) & 0x00ffffffu;
	let pipe = nabHash(0x91000000u + kPipeline) & 0x00ffffffu;
	return nabUnpackColor(v.color ^ texel ^ pipe);
}
