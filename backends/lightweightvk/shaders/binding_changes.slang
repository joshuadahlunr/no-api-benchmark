// LightweightVK bindings for binding_changes: the object buffer by device address and the object
// index in a push constant (drawcalls' path), the texture as a bindless index in the same push
// constant, and the pipeline's index as specialization constant 0.

import drawcalls_common;
import nab_common;
import bindless;

[vk::constant_id(0)] const uint kPipeline = 0;

struct PushData {
	Object* objects;
	uint object;
	uint texture;
	uint sampler;
	uint pad;
}
[[vk::push_constant]] ConstantBuffer<PushData> pc;

[shader("vertex")]
DrawcallsVaryings vsMain(float2 corner : POSITION) {
	return drawcallsVertex(pc.objects[pc.object], corner);
}

[shader("fragment")]
float4 fsMain(DrawcallsVaryings v) : SV_Target {
	let texel = nabPackColor(kTextures2D[pc.texture].Sample(kSamplers[pc.sampler], float2(0.5, 0.5))) & 0x00ffffffu;
	let pipe = nabHash(0x91000000u + kPipeline) & 0x00ffffffu;
	return nabUnpackColor(v.color ^ texel ^ pipe);
}
