// LightweightVK bindings for the passes after sponza's and bistro's main pass (shaders/common/
// post_common.slang), each a fullscreen triangle: a push constant block with the frame constants'
// device address, the bindless indices of the pass's four inputs and its sampler, and its parameters.

import post_common;
import bindless;

struct PostPush {
	SceneFrame* frame;
	uint2 padding;
	uint4 inputs;
	uint linearSampler;
	uint padding2, padding3, padding4;  // not a uint3, which would align to 16 bytes and move params
	float4 params;
}
[[vk::push_constant]] ConstantBuffer<PostPush> pc;

struct Inputs : IPostInputs {
	float4 sample(uint which, float2 uv) { return kTextures2D[pc.inputs[which]].SampleLevel(kSamplers[pc.linearSampler], uv, 0.0); }
	float4 params() { return pc.params; }
}

[shader("vertex")]
SceneFullscreen vsFullscreen(uint vertex : SV_VulkanVertexID) { return sceneFullscreenVertex(vertex); }

[shader("fragment")]
float4 fsGtao(SceneFullscreen v) : SV_Target { Inputs p; return postGtao(p, *pc.frame, sceneTextureUv(v.ndc)); }

[shader("fragment")]
float4 fsBloomDown(SceneFullscreen v) : SV_Target { Inputs p; return postBloomDown(p, sceneTextureUv(v.ndc)); }

[shader("fragment")]
float4 fsBloomUp(SceneFullscreen v) : SV_Target { Inputs p; return postBloomUp(p, sceneTextureUv(v.ndc)); }

[shader("fragment")]
float4 fsComposite(SceneFullscreen v) : SV_Target { Inputs p; return postComposite(p, *pc.frame, sceneTextureUv(v.ndc)); }
