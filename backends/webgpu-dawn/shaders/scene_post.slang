// Raw WebGPU bindings for the passes after sponza's and bistro's main pass (shaders/common/
// post_common.slang), each a fullscreen triangle with a bind group of its own: the frame constants,
// its four input textures, a linear clamped sampler and its float4 of parameters (a uniform; core
// WebGPU has no push constants).

import post_common;

[[vk::binding(0, 0)]] ConstantBuffer<SceneFrame> frame;
[[vk::binding(1, 0)]] Texture2D<float4> input0;
[[vk::binding(2, 0)]] Texture2D<float4> input1;
[[vk::binding(3, 0)]] Texture2D<float4> input2;
[[vk::binding(4, 0)]] Texture2D<float4> input3;
[[vk::binding(5, 0)]] SamplerState linearSampler;
[[vk::binding(6, 0)]] ConstantBuffer<float4> parameters;

struct Inputs : IPostInputs {
	float4 sample(uint which, float2 uv) {
		switch(which) {
		case 0: return input0.SampleLevel(linearSampler, uv, 0.0);
		case 1: return input1.SampleLevel(linearSampler, uv, 0.0);
		case 2: return input2.SampleLevel(linearSampler, uv, 0.0);
		default: return input3.SampleLevel(linearSampler, uv, 0.0);
		}
	}
	float4 params() { return parameters; }
}

[shader("vertex")]
SceneFullscreen vsFullscreen(uint vertex : SV_VulkanVertexID) { return sceneFullscreenVertex(vertex); }

[shader("fragment")]
float4 fsGtao(SceneFullscreen v) : SV_Target { Inputs p; return postGtao(p, frame, sceneTextureUv(v.ndc)); }

[shader("fragment")]
float4 fsBloomDown(SceneFullscreen v) : SV_Target { Inputs p; return postBloomDown(p, sceneTextureUv(v.ndc)); }

[shader("fragment")]
float4 fsBloomUp(SceneFullscreen v) : SV_Target { Inputs p; return postBloomUp(p, sceneTextureUv(v.ndc)); }

[shader("fragment")]
float4 fsComposite(SceneFullscreen v) : SV_Target { Inputs p; return postComposite(p, frame, sceneTextureUv(v.ndc)); }
