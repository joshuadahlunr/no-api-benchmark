// LightweightVK bindings for postprocess: the previous pass's target and a nearest sampler as bindless
// indices in a push constant.

import postprocess_common;
import bindless;

struct PushData {
	uint texture;
	uint sampler;
}
[[vk::push_constant]] ConstantBuffer<PushData> pc;

[shader("vertex")]
FullscreenVaryings vsFullscreen(uint vertex : SV_VulkanVertexID) { return fullscreenVertex(vertex); }

[shader("fragment")]
float4 fsPattern(FullscreenVaryings v) : SV_Target { return postPattern(v.position); }

[shader("fragment")]
float4 fsStep(FullscreenVaryings v) : SV_Target {
	uint w, h;
	kTextures2D[pc.texture].GetDimensions(w, h);
	return postStep(kTextures2D[pc.texture].Sample(kSamplers[pc.sampler], postUV(v.position, float2(w, h))));
}
