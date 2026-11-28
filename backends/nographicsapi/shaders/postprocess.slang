// NoGraphicsAPI bindings for postprocess: the previous pass's target and a nearest sampler as
// descriptor heap slots in the pass's root.

#include <NoGraphicsAPI/shader.slang>
import postprocess_common;

// Must match PassRoot in backends/nographicsapi/postprocess.cpp
struct PassRoot {
	uint texture;
	uint sampler;
	uint2 padding;
}
GPU_ROOT(PassRoot, root);

[shader("vertex")]
FullscreenVaryings vsFullscreen(uint vertex : SV_VulkanVertexID) { return fullscreenVertex(vertex); }

[shader("fragment")]
float4 fsPattern(FullscreenVaryings v) : SV_Target { return postPattern(v.position); }

[shader("fragment")]
float4 fsStep(FullscreenVaryings v) : SV_Target {
	let texture = gpu_texture<Texture2D<float4> >(root.texture);
	uint w, h;
	texture.GetDimensions(w, h);
	return postStep(texture.Sample(gpu_sampler(root.sampler), postUV(v.position, float2(w, h))));
}
