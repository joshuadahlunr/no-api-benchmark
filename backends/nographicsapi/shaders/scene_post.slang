// NoGraphicsAPI bindings for the passes after sponza's and bistro's main pass (shaders/common/
// post_common.slang), each a fullscreen triangle with a root holding the frame constants' pointer,
// the descriptor heap slots of its four inputs and its sampler, and its parameters; plus the
// downsampling pass that builds the RGBA8 textures' mips (NoGraphicsAPI has no blit).

#include <NoGraphicsAPI/shader.slang>
import post_common;

// Must match PostRoot in backends/nographicsapi/sponza.cpp (64 bytes)
struct PostRoot {
	SceneFrame* frame;
	uint2 padding;
	uint4 inputs;
	uint linearSampler;
	uint padding2, padding3, padding4;
	float4 params;
}
GPU_ROOT(PostRoot, root);

struct Inputs : IPostInputs {
	float4 sample(uint which, float2 uv) { return gpu_texture<Texture2D<float4> >(root.inputs[which]).SampleLevel(gpu_sampler(root.linearSampler), uv, 0.0); }
	float4 params() { return root.params; }
}

[shader("vertex")]
SceneFullscreen vsFullscreen(uint vertex : SV_VulkanVertexID) { return sceneFullscreenVertex(vertex); }

[shader("fragment")]
float4 fsGtao(SceneFullscreen v) : SV_Target { Inputs p; return postGtao(p, *root.frame, sceneTextureUv(v.ndc)); }

[shader("fragment")]
float4 fsBloomDown(SceneFullscreen v) : SV_Target { Inputs p; return postBloomDown(p, sceneTextureUv(v.ndc)); }

[shader("fragment")]
float4 fsBloomUp(SceneFullscreen v) : SV_Target { Inputs p; return postBloomUp(p, sceneTextureUv(v.ndc)); }

[shader("fragment")]
float4 fsComposite(SceneFullscreen v) : SV_Target { Inputs p; return postComposite(p, *root.frame, sceneTextureUv(v.ndc)); }

// One mip from the one above (inputs.x, a descriptor of that level alone), the linear sampler at the
// texel's center averaging the 2x2 below it, as a linear blit does
[shader("fragment")]
float4 fsDownsample(SceneFullscreen v) : SV_Target {
	return gpu_texture<Texture2D<float4> >(root.inputs.x).SampleLevel(gpu_sampler(root.linearSampler), sceneTextureUv(v.ndc), 0.0);
}
