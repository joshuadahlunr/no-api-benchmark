// Raw Vulkan bindings for binding_changes: the object buffer in set 0 and the object index as a push
// constant (as drawcalls' native path), one descriptor set per texture in set 1, and the pipeline's
// index as specialization constant 0.

import drawcalls_common;
import nab_common;

[[vk::binding(0, 0)]] StructuredBuffer<Object> objects;
[[vk::binding(0, 1)]] Texture2D<float4> tex;
[[vk::binding(1, 1)]] SamplerState samp;
[vk::constant_id(0)] const uint kPipeline = 0;

struct PushData {
	uint object;
}
[[vk::push_constant]] ConstantBuffer<PushData> push;

[shader("vertex")]
DrawcallsVaryings vsMain(float2 corner : POSITION) {
	return drawcallsVertex(objects[push.object], corner);
}

[shader("fragment")]
float4 fsMain(DrawcallsVaryings v) : SV_Target {
	let texel = nabPackColor(tex.Sample(samp, float2(0.5, 0.5))) & 0x00ffffffu;
	let pipe = nabHash(0x91000000u + kPipeline) & 0x00ffffffu;
	return nabUnpackColor(v.color ^ texel ^ pipe);
}

// nab-vulkan-1.4 (NAB_VK14): every texture in one array in set 0, bound once; the draw's
// object as a buffer device address and its texture as an index, both in the push constants, so a
// texture switch binds nothing.
[[vk::binding(0, 0)]] Texture2D<float4> bindlessTextures[];
[[vk::binding(1, 0)]] SamplerState bindlessSampler;

struct BindlessPush {
	Object* object;
	uint texture;
}
[[vk::push_constant]] ConstantBuffer<BindlessPush> bindlessPush;

[shader("vertex")]
DrawcallsVaryings vsBindless(float2 corner : POSITION) {
	return drawcallsVertex(*bindlessPush.object, corner);
}

[shader("fragment")]
float4 fsBindless(DrawcallsVaryings v) : SV_Target {
	let texel = nabPackColor(bindlessTextures[bindlessPush.texture].Sample(bindlessSampler, float2(0.5, 0.5))) & 0x00ffffffu;
	let pipe = nabHash(0x91000000u + kPipeline) & 0x00ffffffu;
	return nabUnpackColor(v.color ^ texel ^ pipe);
}
