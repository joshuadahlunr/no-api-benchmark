// Raw Vulkan bindings for postprocess: the previous pass's target and a nearest sampler in set 0, one
// descriptor set per source target.

import postprocess_common;

[[vk::binding(0, 0)]] Texture2D<float4> previous;
[[vk::binding(1, 0)]] SamplerState samp;

[shader("vertex")]
FullscreenVaryings vsFullscreen(uint vertex : SV_VulkanVertexID) { return fullscreenVertex(vertex); }

[shader("fragment")]
float4 fsPattern(FullscreenVaryings v) : SV_Target { return postPattern(v.position); }

[shader("fragment")]
float4 fsStep(FullscreenVaryings v) : SV_Target {
	uint w, h;
	previous.GetDimensions(w, h);
	return postStep(previous.Sample(samp, postUV(v.position, float2(w, h))));
}
