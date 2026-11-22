// Raw WebGPU bindings for binding_changes: the object as a uniform at a dynamic offset per draw
// (drawcalls' native path, @group(0) @binding(1)), a bind group per texture in group 1, and the
// pipeline's index as override constant 0.

import drawcalls_common;
import nab_common;

[[vk::binding(1, 0)]] ConstantBuffer<Object> object;
[[vk::binding(0, 1)]] Texture2D<float4> tex;
[[vk::binding(1, 1)]] SamplerState samp;
[vk::constant_id(0)] const uint kPipeline = 0;

[shader("vertex")]
DrawcallsVaryings vsMain(float2 corner : POSITION) {
	return drawcallsVertex(object, corner);
}

[shader("fragment")]
float4 fsMain(DrawcallsVaryings v) : SV_Target {
	let texel = nabPackColor(tex.Sample(samp, float2(0.5, 0.5))) & 0x00ffffffu;
	let pipe = nabHash(0x91000000u + kPipeline) & 0x00ffffffu;
	return nabUnpackColor(v.color ^ texel ^ pipe);
}
