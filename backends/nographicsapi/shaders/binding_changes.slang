// NoGraphicsAPI bindings for binding_changes: drawcalls' vertex pulling, a root per draw pointing at
// the draw's object, and the texture and sampler as descriptor heap slots in the same root. The
// pipeline's index is specialization constant 0; NoGraphicsAPI takes no specialization data, so each
// pipeline is the module with that constant's default set (backends/nographicsapi/specialize.cpp).

#include <NoGraphicsAPI/shader.slang>
import drawcalls_common;
import nab_common;

[vk::constant_id(0)] const uint kPipeline = 0;

// Must match DrawRoot in backends/nographicsapi/binding_changes.cpp
struct DrawRoot {
	float2* vertices;
	Object* object;
	uint texture;
	uint sampler;
	uint2 padding;
}
GPU_ROOT(DrawRoot, root);

[shader("vertex")]
DrawcallsVaryings vsMain(uint vertex : SV_VulkanVertexID) {
	return drawcallsVertex(root.object[0], root.vertices[vertex]);
}

[shader("fragment")]
float4 fsMain(DrawcallsVaryings v) : SV_Target {
	let texture = gpu_texture<Texture2D<float4> >(root.texture);
	let texel = nabPackColor(texture.Sample(gpu_sampler(root.sampler), float2(0.5, 0.5))) & 0x00ffffffu;
	let pipe = nabHash(0x91000000u + kPipeline) & 0x00ffffffu;
	return nabUnpackColor(v.color ^ texel ^ pipe);
}
