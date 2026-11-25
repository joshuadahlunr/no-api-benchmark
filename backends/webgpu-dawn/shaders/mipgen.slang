// Mip chain generation for raw WebGPU, which has no blit: each level is a render pass drawing one
// full-screen triangle that samples the level above with a linear filter, at the center of each
// destination texel (an average of the 2x2 texels under it).

[[vk::binding(0, 0)]] Texture2D<float4> source;
[[vk::binding(1, 0)]] SamplerState linearClamp;

struct Varyings {
	float4 position : SV_Position;
	float2 uv : TEXCOORD0;
}

[shader("vertex")]
Varyings vsFullscreen(uint index : SV_VertexID) {
	let uv = float2(float((index << 1) & 2u), float(index & 2u));
	Varyings v;
	v.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
	v.uv = uv;
	return v;
}

[shader("fragment")]
float4 fsDownsample(Varyings v) : SV_Target { return source.SampleLevel(linearClamp, v.uv, 0.0); }
